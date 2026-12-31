"""Read the private 20261214 PriFT-Prob candidate. No GPU or network required for the check.
Run python sft_data.py DATA_DIR [TRUSTED_SHA256_OF_SHA256SUMS] to verify both schedules.
Each train/replay manifest maps a trajectory key to (offset, length, target spans).
The cache uses little-endian uint32 token IDs. Each .pt has two columns per label,
frozen P(target | history) and a PriFT-Mass bit. The precomputed spans determine
supervision: masked history and tool results remain visible as input.
Each yielded tuple contains a single causal sequence. A batch may contain many.
"""

import sys, hashlib, json, math
from pathlib import Path
import torch, numpy as np

EXPECTED = {"3ec46b0b7f2385726a14ae4d3686ddc64ea8f399651627c50eae96f9269aee1d"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Candidate:
    def __init__(self, root, width=16, manifest_sha256=None):
        self.d = d = Path(root)
        if not __debug__:
            raise RuntimeError("Run with assertions enabled")
        assert width in (16, 32)
        m = d / "SHA256SUMS"
        assert sha(m) in (
            {manifest_sha256} if manifest_sha256 else EXPECTED
        ), "Check the pinned SHA256SUMS digest"
        self.digest = {t[66:]: t[:64] for t in m.read_text().splitlines()}

        def read(name):
            assert sha(d / name) == self.digest[name]
            return json.loads((d / name).read_bytes())

        self.report = read("report.json")
        self.primary = dict(read("train.json"))
        self.aux = dict(read("replay.json"))
        assert self.primary.keys().isdisjoint(self.aux)
        self.parts = {**self.primary, **self.aux}
        self.schedule = read(f"schedule{width}.json")
        self.batches = self.schedule["batches"]

    def slices(self, step, rank, world=16, reduction="SUM", objective="prift-prob"):
        """The manifest has 16 virtual lanes. RAW leaves normalization to the trainer."""
        assert objective in ("prift-prob", "prift-mass", "ce")
        assert (
            reduction == "RAW" or objective == "prift-prob"
        ), "Schedule coefficients are specific to PriFT-Prob"
        assert (
            1 <= step <= len(self.batches)
            and world == 16
            and 0 <= rank < world
            and reduction in ("SUM", "MEAN", "RAW")
        )
        b = self.batches[step - 1]
        for key in b["ranks"][rank]:
            name = f"cache/{key}.bin"
            path = self.d / name
            assert sha(path) == self.digest[name]
            arr = np.fromfile(path, dtype="<u4")
            source = int(key in self.aux)
            coeff = b["global_sum_coefficients"][source] * (
                world if reduction == "MEAN" else 1
            )
            for j, (offset, n, spans) in enumerate(self.parts[key]):
                ids = torch.from_numpy(arr[offset : offset + n].astype(np.int64))
                assert (
                    ids.numel() == n <= 262144
                    and ids.max() < 248320
                    and spans[-1][1] == n
                )
                assert ids[-1].item() == 248046
                assert all(
                    0 < a < z <= n
                    and (
                        ids[z - 1].item() == 248046
                        or (z < n and ids[z].item() == 248058)
                    )
                    for a, z in spans
                )
                assert all(
                    ids[z - 1].item() == 248046 or ids[next_a - 1].item() == 248059
                    for (a, z), (next_a, _) in zip(spans, spans[1:])
                )
                pos = torch.cat(
                    [torch.arange(a, z, dtype=torch.long) for a, z in spans]
                )
                assert bool((pos[1:] > pos[:-1]).all())
                name = f"priors/{key}-{j}.pt"
                path = self.d / name
                assert sha(path) == self.digest[name]
                prior = torch.load(path, map_location="cpu", weights_only=True)
                assert prior.shape == (pos.numel(), 2) and torch.isfinite(prior).all()
                assert (
                    (prior[:, 0] >= 0).all()
                    and (prior[:, 0] <= 1).all()
                    and math.isfinite(coeff)
                    and coeff >= 0
                )
                if objective == "ce":
                    w = torch.ones(len(pos))
                else:
                    w = prior[:, int(objective == "prift-mass")].float()
                    assert (w >= 0).all() and (w <= 1).all()
                if reduction != "RAW":
                    w = w * coeff
                yield ids, pos - 1, ids[pos], w, source


if __name__ == "__main__":
    torch.set_num_threads(1)
    summary = {}
    for width in [16, 32]:
        d = Candidate(sys.argv[1], width, sys.argv[2] if len(sys.argv) > 2 else None)
        steps = len(d.batches)
        total = seq = 0
        err = 0
        for s in range(1, steps + 1):
            b = d.batches[s - 1]
            w = [0.0, 0.0]
            labels = 0
            for r in range(16):
                nonempty = False
                for ids, loc, y, weights, src in d.slices(s, r):
                    assert torch.equal(ids[loc + 1], y)
                    labels += y.numel()
                    w[src] += weights.double().sum().item()
                    seq += 1
                    nonempty = True
                assert nonempty
            assert labels == b["labels"]
            total += labels
            assert total == b["labels_so_far"]
            err = max(err, abs(w[1] / sum(w) - 0.05))
        assert (
            total == d.report["all_targets"]
            and seq == d.report["sequences"]
            and err < 1e-7
        )
        from collections import Counter

        assert Counter(
            k for bb in d.batches for lane in bb["ranks"] for k in lane
        ) == Counter(list(d.parts))
        assert len(d.primary) == d.report["main"] and len(d.aux) > 0
        summary[width] = dict(
            steps=steps, labels=total, sequences=seq, absolute_replay_share_error=err
        )
    print(json.dumps(summary, indent=2))

"""Stage 1. Full-parameter training on the prepared LAMBDA and replay pack.

Review implementation using the original loader, schedule and PriFT weighting.
Run python sft_data.py DATA_DIR first. --width selects one of two precomputed
global schedules, independent of how many GPUs are used. Each step consumes
all 16 virtual lanes exactly once. Output projection chunks never cut context.
Each scheduled evaluation boundary exports an HF model for separate evaluation.

Example (set LR explicitly after calibration):
torchrun --standalone --nproc-per-node=8 train_sft.py --model /path/to/Qwen3.5-9B \
    --data /path/to/expanded --output /path/to/new-run --width 16 --lr "$LR"
Use --objective ce for ordinary full-parameter CE with the same 95:5 mixture.
Training uses text and actions from precomputed spans. No adapters are loaded.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from sft_data import Candidate
from training import Example, Runtime, add_common


def learning_rate(peak, progress, warmup, floor):
    if warmup and progress < warmup:
        return peak * progress / warmup
    phase = (progress - warmup) / (1 - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * phase)))


def local_examples(pack, step, rank, world, objective):
    """Keep the virtual assignment with 16 ranks. Re-bin lanes on smaller jobs."""
    rows = []
    batch = pack.batches[step - 1]
    lanes = len(batch["ranks"])
    if lanes != 16 or world > lanes:
        raise ValueError("Expected 16 virtual lanes, use at most 16 ranks")
    for lane in range(rank, lanes, world):
        for ids, loc, y, w, source in pack.slices(
            step, lane, reduction="RAW", objective=objective
        ):
            rows.append((Example(ids, loc, y, w), source))
    return rows


def normalize(rows, stats, batch, objective):
    """Preserve average loss scale per label and 95:5 LAMBDA/replay weight mass."""
    main, replay, labels = stats
    if labels != batch["labels"] or min(main, replay) <= 0:
        raise ValueError("Coverage mismatch or empty source")
    scale = (main + replay) / labels
    coeff = [0.95 * scale / main, 0.05 * scale / replay]
    if objective == "prift-prob":
        planned = batch["global_sum_coefficients"]
        if not all(
            math.isclose(a, b, rel_tol=1e-5)
            for a, b in zip(planned, coeff, strict=True)
        ):
            raise ValueError("PriFT weights differ from the verified schedule")
        coeff = planned
    for ex, source in rows:
        ex.weights = ex.weights * coeff[source]
    return [ex for ex, _ in rows]


def local_stats(rows):
    return [
        sum(ex.weights.double().sum().item() for ex, src in rows if src == s)
        for s in (0, 1)
    ] + [sum(len(ex.labels) for ex, _ in rows)]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common(p)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--manifest-sha256", help="Trusted digest for a different pack")
    p.add_argument("--width", choices=[16, 32], default=16, type=int)
    p.add_argument(
        "--objective", choices=["prift-prob", "prift-mass", "ce"], default="prift-prob"
    )
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument(
        "--lr-floor", type=float, default=0.1, help="Final LR as a fraction of peak"
    )
    p.add_argument(
        "--max-steps", type=int, help="Stop early after this many complete updates"
    )
    args = p.parse_args()
    if not 0 <= args.warmup < 1 or not 0 <= args.lr_floor <= 1:
        p.error("Invalid warmup or LR floor")
    pack = Candidate(args.data, args.width, args.manifest_sha256)
    end = args.max_steps if args.max_steps is not None else len(pack.batches)
    if not 1 <= end <= len(pack.batches):
        p.error("Choose a positive step count within the schedule")
    checkpoints = set(pack.schedule["eval_after"]) | {end}
    torch.set_num_threads(1)
    run = Runtime(args)
    try:
        for step, b in enumerate(pack.batches[:end], 1):
            rows = local_examples(pack, step, run.rank, run.world, args.objective)
            stats = run.reduce(
                torch.tensor(local_stats(rows), device=run.device, dtype=torch.float64)
            ).tolist()
            examples = normalize(rows, stats, b, args.objective)
            progress = b["labels_so_far"] / pack.report["all_targets"]
            lr = learning_rate(args.lr, progress, args.warmup, args.lr_floor)
            run.step(
                examples,
                lr,
                step,
                objective=args.objective,
                supervised_tokens=b["labels"],
                labels_so_far=b["labels_so_far"],
                epoch_fraction=progress,
            )
            del examples, rows
            if step in checkpoints:
                run.export(step)
    finally:
        run.close()


if __name__ == "__main__":
    main()

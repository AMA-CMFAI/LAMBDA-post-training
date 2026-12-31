"""Write only numeric events locally. A separate process exports each stream to SwanLab.
Training never imports the network client. Use a fresh output root per experiment.
"""

import json, os, math, time, re, argparse, hashlib
from pathlib import Path

allowed = set(
    "epoch tokens labels progress loss original_loss replay_loss replay_share lr grad_norm clip_rate optimizer_step step_seconds cuda_gb tokens_s labels_s max_rank_seconds min_rank_seconds nccl_seconds p2p_pairs pdf_rate normal_finish tool_error repeat3 xelatex_error timeout steps calls words pages figures tables words_per_pdf pages_per_pdf figures_per_pdf tables_per_pdf preference_win_rate accuracy numeric_correct qrdata ifeval bfcl ds1000 dseval dabench paired_n completed expected queue_depth eta_seconds gpu_util rank_gap bad_labels clip_fraction kl reward group_std active_groups latency_seconds".split()
)


def emit(root, stream, step, metrics):
    assert (
        stream in ("train", "dev", "system", "rl", "guard")
        and type(step) is int
        and step >= 0
        and metrics
        and set(metrics) <= allowed
    )
    if not all(type(v) in (float, int) and math.isfinite(v) for v in metrics.values()):
        raise ValueError("non-finite or nonnumeric event")
    d = Path(root) / stream
    d.mkdir(exist_ok=True, parents=True, mode=0o700)
    p = d / f"{step:08}.json"
    if p.exists():
        if json.loads(p.read_bytes())["metrics"] != metrics:
            raise ValueError("step conflict")
        return p
    t = d / f".{step}.{os.getpid()}.tmp"
    with t.open("x") as f:
        json.dump(
            dict(step=step, metrics=metrics, ts=time.time()),
            f,
            sort_keys=True,
            allow_nan=False,
        )
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(t, p)
    finally:
        t.unlink(missing_ok=True)
    return p


def events(d):
    for p in sorted(d.glob("[0-9]*.json")):
        a = json.loads(p.read_bytes())
        if (
            a["step"] != int(p.stem)
            or set(a["metrics"]) - allowed
            or not all(
                type(v) in (float, int) and math.isfinite(v)
                for v in a["metrics"].values()
            )
        ):
            raise ValueError("bad event")
        yield a


def status(root):
    now = time.time()
    out = {}
    for s in ("train", "system", "dev", "guard", "rl"):
        e = list(events(Path(root) / s))
        if e:
            out[s] = dict(
                count=len(e),
                latest=e[-1]["step"],
                age_s=round(now - max(a["ts"] for a in e)),
                metrics=e[-1]["metrics"],
            )
    if "system" in out:
        out["stale_heartbeat"] = out["system"]["age_s"] > 180
    else:
        out["stale_heartbeat"] = True
    return out


def export(root, stream, mode, run_key, watch):
    # One producer per stream. Evaluation may be delayed, keep its steps ordered by checkpoint.
    import swanlab

    assert re.fullmatch("[a-zA-Z0-9_-]+", run_key)
    id_ = hashlib.sha256((run_key + "/" + stream).encode()).hexdigest()[:16]
    dest = Path(root) / "swan" / mode / stream
    dest.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        project="LAMBDA-Readiness",
        name=run_key + "-" + stream,
        mode=mode,
        logdir=str(dest.resolve()),
        public=False,
    )
    if mode == "online":
        cfg.update(id=id_, resume="allow", on_online_error="raise")
    run = swanlab.init(**cfg)
    seen = set()
    try:
        while True:
            for a in events(Path(root) / stream):
                step = a["step"]
                if step in seen:
                    continue
                if seen and step < max(seen):
                    raise ValueError(
                        "received a late evaluation, replay the completed stream in a fresh run"
                    )
                run.log(
                    {stream + "/" + k: v for k, v in a["metrics"].items()}, step=step
                )
                seen.add(step)
            if not watch:
                break
            time.sleep(10)
    finally:
        run.finish()
    return len(seen)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--export", choices=["local", "offline", "online"])
    p.add_argument(
        "--stream", default="train", choices=["train", "dev", "guard", "system", "rl"]
    )
    p.add_argument("--name", default="cpu-smoke")
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    if a.smoke:
        assert a.export != "online"
        for i in (1, 2):
            emit(a.root, "train", i, dict(labels=8 * i, loss=1 / i, optimizer_step=i))
        emit(a.root, "train", 2, dict(labels=16, loss=0.5, optimizer_step=2))
        try:
            emit(a.root, "train", 2, dict(loss=0.8))
        except ValueError:
            pass
        else:
            raise AssertionError
        assert len(list(events(a.root / "train"))) == 2
        try:
            emit(a.root, "train", 3, dict(loss=float("nan")))
        except ValueError:
            pass
        else:
            raise AssertionError
    if a.export:
        print("written", a.export, export(a.root, a.stream, a.export, a.name, a.watch))
    print(json.dumps(status(a.root)))

"""Repeated training batches and held-out PDF evaluation for the four-dataset control."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

from infra.matched_eval import (
    REPORT_METRICS,
    TASK_COUNT,
    confirmed_reward_urls,
    evaluation_identity,
    paired_metrics,
    validate_trials,
)


EVAL_SEED = 20261202
REWARD_CHECKPOINT = "checkpoint-510"


def validate_tasks(rows):
    if (
        len(rows) != TASK_COUNT
        or len({row["id"] for row in rows}) != TASK_COUNT
        or len({row["dataset_id"] for row in rows}) != TASK_COUNT
        or any("prompt" in row or not row.get("data_paths") for row in rows)
    ):
        raise ValueError("Expected four distinct dataset-only tasks")


def training_batches(args, train):
    rounds = args.fixed_dataset_rounds
    if rounds == 0:
        return None
    if rounds < 1 or not args.autonomous:
        raise ValueError("Dataset repetition requires autonomous mode and a positive round count")
    validate_tasks(train)
    return [list(train) for _ in range(rounds)]


def evaluation_tasks(data):
    train = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines() if line.strip()]
    evaluate = [json.loads(line) for line in (data / "eval.jsonl").read_text().splitlines() if line.strip()]
    for tasks in (train, evaluate):
        validate_tasks(tasks)
    if {task["dataset_id"] for task in train} & {task["dataset_id"] for task in evaluate}:
        raise ValueError("Fixed-four training and evaluation datasets overlap")
    return evaluate


def prior_policy_win_rates(run_path, evaluated_steps, version_offset):
    """Compare each finished eval with earlier trained policies in its cache."""
    rates = {}
    seen_steps = set()
    for baseline in sorted((run_path / "fixed-four-eval").glob("*/base.json")):
        identity = json.loads(baseline.read_text())["identity"]
        earlier = {}
        for step in sorted(evaluated_steps - {0}):
            version = f"step-{step + version_offset:06d}"
            path = baseline.with_name(f"{version}.json")
            if not path.is_file():
                continue
            saved = json.loads(path.read_text())
            if saved["version"] != version or saved["identity"] != identity or step in seen_steps:
                raise ValueError(f"Ambiguous fixed-four evaluation cache for policy step {step}")
            rows = saved["rows"]
            validate_trials(rows, identity)
            versus = {
                f"vs_step_{old_step}_win_rate": paired_metrics(rows, old_rows)["win_rate"]
                for old_step, old_rows in earlier.items()
            }
            if versus:
                rates[step] = {**versus, "vs_previous_win_rate": mean(versus.values())}
            earlier[step] = rows
            seen_steps.add(step)
    return rates


def evaluate_fixed_four(args, version, run_path, *, collect, json_request):
    """Evaluate the already-active policy on the fixed four held-out datasets."""
    from trainer.recovery import write_text

    if version != "base" and re.fullmatch(r"step-[0-9]{6}", version) is None:
        raise ValueError(f"Invalid fixed-four policy version: {version}")
    tasks = evaluation_tasks(Path(args.data))
    identity = evaluation_identity(args, tasks, {"seed": EVAL_SEED, "reward_checkpoint": REWARD_CHECKPOINT})
    # Keep the same tasks and sampling key when a dispatcher moves to another host.
    if version != "base":
        candidates = []
        for baseline_path in (run_path / "fixed-four-eval").glob("*/base.json"):
            saved = json.loads(baseline_path.read_text())["identity"]
            if {**saved, "rollout": identity["rollout"]} == identity:
                candidates.append(saved)
        if identity not in candidates and len(candidates) == 1:
            identity = candidates[0]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    work = run_path / "fixed-four-eval" / digest
    work.mkdir(parents=True, exist_ok=True)

    def read_cache(tag):
        saved = json.loads((work / f"{tag}.json").read_text())
        if saved["identity"] != identity or saved["version"] != tag:
            raise ValueError("Fixed-four evaluation cache differs from the requested tasks or policy")
        validate_trials(saved["rows"], identity)
        return saved

    baseline = None if version == "base" else read_cache("base")
    cache = work / f"{version}.json"
    if cache.is_file():
        result = read_cache(version)
    else:
        opts = argparse.Namespace(**vars(args))
        opts.seed = EVAL_SEED
        opts.parallel_groups = TASK_COUNT
        opts.matched_eval_sampling_key = f"{args.run_name}-fixed-four-{digest}"
        opts.matched_eval_reward_checkpoint = identity["reward_checkpoint"]
        opts.matched_eval_reward_mode = identity["reward_mode"]
        opts.matched_eval_reward_urls = confirmed_reward_urls(args, identity, json_request)
        rows, summary = collect(opts, tasks, version, f"eval-fixed-four-{digest}", False, work)
        validate_trials(rows, identity)
        result = {
            "identity": identity,
            "version": version,
            "rollout_endpoint": args.rollout,
            "rows": [{key: value for key, value in row.items() if key != "turns"} for row in rows],
            "summary": {key: summary.get(key) for key in ("reward", *REPORT_METRICS)},
        }
        write_text(cache, json.dumps(result, indent=2, allow_nan=False) + "\n")

    metrics = {
        **result["summary"],
        "matched_tasks": TASK_COUNT,
        "matched_trajectories": len(result["rows"]),
    }
    if baseline is not None:
        metrics.update({f"vs_base_{key}": value for key, value in paired_metrics(
            result["rows"], baseline["rows"]
        ).items()})
    return metrics

"""Periodic, task-matched PDF evaluation for the autonomous GRPO run."""

import argparse
from collections import Counter
import hashlib
from http.client import HTTPException
import json
import math
from pathlib import Path
import statistics


TRAJECTORIES_PER_TASK = 4
TASK_COUNT = 4
REPORT_METRICS = (
    "pdf_rate", "report_reward", "pages", "words", "figures", "tables",
    "pages_per_pdf", "words_per_pdf", "figures_per_pdf", "tables_per_pdf",
    "figures_subplots", "figures_subplots_per_pdf", "subplot_count_coverage",
    "figure_captions", "figure_captions_per_pdf",
    "episode_timeout_rate", "mean_episode_duration_seconds",
)


def schedule(history, step, config):
    every = config.get("every", 5)
    first = config.get("min_optimizer_updates", 15)
    start_after = config.get("min_training_step", 16)
    anchor = config.get("anchor_step", 10)
    if (
        type(every) is not int or every < 1
        or type(first) is not int or first < every
        or type(start_after) is not int or start_after < 1
        or type(anchor) is not int or anchor < 1
    ):
        raise ValueError("Invalid matched evaluation schedule")
    if step < start_after:
        return []
    updates = sorted({
        row["step"] for row in history
        if row["phase"] == "train" and row.get("optimizer_updated", 1) and row["step"] <= step
    })
    logged = {row["step"] for row in history if row["phase"] == "eval"}
    due = []
    for completed in range(every, len(updates) + 1, every):
        policy_step = updates[completed - 1]
        if completed < first or policy_step in logged:
            continue
        if anchor >= policy_step:
            raise ValueError("The evaluation anchor must precede the evaluation step")
        references = {"anchor": anchor}
        older = [updates[i - 1] for i in range(every, completed, every)]
        different = [reference for reference in older if reference != anchor]
        if different:
            label = "previous" if older[-1] == different[-1] else "early"
            references[label] = different[-1]
        due.append((completed, policy_step, references))
    return due


def evaluation_tasks(train, config):
    by_id = {task["id"]: task for task in train}
    task_ids = config["task_ids"]
    if (
        not isinstance(task_ids, list) or len(task_ids) != TASK_COUNT
        or any(not isinstance(task_id, str) or task_id not in by_id for task_id in task_ids)
        or len(set(task_ids)) != TASK_COUNT
    ):
        raise ValueError("Matched evaluation needs four distinct training task IDs")
    return [by_id[task_id] for task_id in task_ids]


def evaluation_identity(args, tasks, config):
    seed = config["seed"]
    if type(seed) is not int or not 0 <= seed < 2**63 - 17 * TASK_COUNT:
        raise ValueError("Invalid matched evaluation seed")
    checkpoint = config.get("reward_checkpoint", "checkpoint-510")
    if not isinstance(checkpoint, str) or not checkpoint:
        raise ValueError("Invalid matched evaluation reward checkpoint")
    fingerprints = []
    for task in tasks:
        files = []
        for filename in task["data_paths"]:
            path = Path(filename)
            files.append([path.name, hashlib.sha256(path.read_bytes()).hexdigest()])
        fingerprints.append({"id": task["id"], "files": files})
    return {
        "schema": 1,
        "run": args.run_name,
        "rollout": args.rollout,
        "one_trajectory_per_actor": bool(getattr(args, "one_trajectory_per_actor", False)),
        "tasks": fingerprints,
        "seed": seed,
        "reward_checkpoint": checkpoint,
        "reward_mode": "whole_report",
        "trajectories_per_task": TRAJECTORIES_PER_TASK,
    }


def confirmed_reward_urls(args, identity, json_request):
    config = Path("run/reward_replicas.json")
    replicas = json.loads(config.read_text()) if config.is_file() else []
    token = Path.home() / ".config/dsarena_grpo/reward_token"
    accepted = []
    for url in dict.fromkeys([*replicas, args.reward]):
        try:
            status = json_request(url + "/health", None, token, timeout=5)
        except (OSError, HTTPException, ValueError):
            continue
        if (
            status.get("status") == "ready"
            and status.get("checkpoint") == identity["reward_checkpoint"]
            and status.get("whole_report") is True
            and status.get("reward_mode") == identity["reward_mode"]
            and status.get("learned_head_verified") is True
        ):
            accepted.append(url)
    if not accepted:
        raise RuntimeError("No healthy endpoint serves the frozen matched evaluation reward model")
    return accepted


def validate_trials(rows, identity):
    task_ids = [task["id"] for task in identity["tasks"] for _ in range(TRAJECTORIES_PER_TASK)]
    if [row["task"] for row in rows] != task_ids:
        raise ValueError("Matched evaluation rows differ from the fixed task and repeat order")
    ids = [row["trajectory"] for row in rows]
    if len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("Matched evaluation needs distinct completed trajectory records")
    for row in rows:
        metric = row["metrics"]
        if metric["pdf_available"] and (
            metric.get("reward_checkpoint") != identity["reward_checkpoint"]
            or metric.get("reward_mode") != identity["reward_mode"]
            or not math.isfinite(metric["reward"])
        ):
            raise ValueError("A matched PDF was not scored by the frozen reward model")


def paired_metrics(new_rows, old_rows):
    count = len(new_rows)
    if not count or count != len(old_rows):
        raise ValueError("Matched policy evaluations need an equal, nonzero number of trials")
    outcomes = Counter()
    matched_scores = []
    for new, old in zip(new_rows, old_rows):
        if new["task"] != old["task"]:
            raise ValueError("Matched evaluation requires the same task order")
        a, b = new["metrics"], old["metrics"]
        delivered_a, delivered_b = a["pdf_available"], b["pdf_available"]
        if delivered_a != delivered_b:
            outcome = int(delivered_a) - int(delivered_b)
        elif delivered_a:
            delta = a["reward"] - b["reward"]
            matched_scores.append(delta)
            outcome = (delta > 0) - (delta < 0)
        else:
            outcome = 0
        outcomes[outcome] += 1
    return {
        "matched_pdf_pairs": len(matched_scores),
        "matched_pdf_reward_delta": statistics.mean(matched_scores) if matched_scores else None,
        "pdf_rate_delta": (
            sum(row["metrics"]["pdf_available"] for row in new_rows)
            - sum(row["metrics"]["pdf_available"] for row in old_rows)
        ) / count,
        "win_rate": (outcomes[1] + 0.5 * outcomes[0]) / count,
        "wins": outcomes[1],
        "ties": outcomes[0],
        "losses": outcomes[-1],
    }


def maybe_evaluate(args, train, history, step, version, output, run_path, *,
                   collect, activate_policy, json_request, write_text):
    """Yield evaluation steps and metrics after a commit on the learner's rank zero."""
    path = run_path / "matched-eval.json"
    if not args.autonomous or not path.is_file():
        return
    config = json.loads(path.read_text())
    planned = schedule(history, step, config)
    if not planned:
        return

    tasks = evaluation_tasks(train, config)
    identity = evaluation_identity(args, tasks, config)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    work = run_path / "matched-eval" / digest
    work.mkdir(parents=True, exist_ok=True)
    opts = argparse.Namespace(**vars(args))
    opts.seed = identity["seed"]
    opts.parallel_groups = len(tasks)
    opts.matched_eval_sampling_key = f"{args.run_name}-matched-{digest}"
    opts.matched_eval_reward_checkpoint = identity["reward_checkpoint"]
    opts.matched_eval_reward_mode = identity["reward_mode"]
    offset = int(version.removeprefix("step-")) - step

    def evaluate(policy_step):
        tag = f"step-{offset + policy_step:06d}"
        cache = work / f"{tag}.json"
        if cache.is_file():
            saved = json.loads(cache.read_text())
            if saved["identity"] != identity or saved["policy_step"] != policy_step:
                raise ValueError("Matched evaluation cache differs from its requested policy or settings")
            validate_trials(saved["rows"], identity)
            return saved

        opts.matched_eval_reward_urls = confirmed_reward_urls(args, identity, json_request)
        weights = output.parent / tag
        marker = weights / ".run-name"
        if not marker.is_file() or marker.read_text().strip() != args.run_name:
            raise ValueError(f"No exported evaluation checkpoint for {tag}")
        if not any(weights.glob("*.safetensors")):
            raise ValueError(f"No model weights in evaluation checkpoint {tag}")
        activate_policy(tag, weights, args.rollout)
        rows, summary = collect(opts, tasks, tag, f"eval-matched-{digest}", False, work)
        validate_trials(rows, identity)
        saved = {
            "identity": identity,
            "policy_step": policy_step,
            "version": tag,
            "rows": [{key: value for key, value in row.items() if key != "turns"} for row in rows],
            "summary": {key: summary.get(key) for key in REPORT_METRICS},
        }
        write_text(cache, json.dumps(saved, indent=2, allow_nan=False) + "\n")
        return saved

    for updates, evaluated_step, references in planned:
        print(
            f"Matched evaluation at update {updates}: policy {evaluated_step}, references {references}",
            flush=True,
        )
        try:
            old = {label: evaluate(ref) for label, ref in references.items()}
            current = evaluate(evaluated_step)
        finally:
            activate_policy(version, output, args.rollout)

        metrics = {
            **current["summary"],
            "optimizer_updates": updates,
            "matched_tasks": len(tasks),
            "matched_trajectories": len(current["rows"]),
            "reward": current["summary"]["report_reward"],
        }
        comparisons = []
        for label, reference in old.items():
            metrics[f"{label}_policy_step"] = reference["policy_step"]
            metrics.update({f"{label}_{key}": value for key, value in reference["summary"].items()})
            result = paired_metrics(current["rows"], reference["rows"])
            metrics.update({f"vs_{label}_{key}": value for key, value in result.items()})
            comparisons.append(result)
        for key in REPORT_METRICS:
            values = [reference["summary"][key] for reference in old.values()
                      if reference["summary"][key] is not None]
            if values:
                metrics[f"old_mean_{key}"] = statistics.mean(values)
        for key in ("matched_pdf_reward_delta", "pdf_rate_delta", "win_rate"):
            values = [result[key] for result in comparisons if result[key] is not None]
            if values:
                metrics[f"vs_old_mean_{key}"] = statistics.mean(values)
        yield evaluated_step, metrics

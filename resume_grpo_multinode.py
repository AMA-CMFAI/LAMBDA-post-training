"""Full-parameter, on-policy GRPO for LAMBDA. Run from the repository root.

Port of the research runner. Dependencies include PyTorch FSDP2, Transformers
with Qwen3.5 support, verl (core_algos), NumPy and the private LAMBDA runtime.
Start the policy, rollout and optional whole-report reward services separately.
Use python -m infra.cluster, python -m rollout.worker and python -m rollout.dispatcher
with --help for service flags. Set DSARENA_HEAD_HOST and DSARENA_ACTORS (a JSON
mapping of hosts to GPU indices) and provision run/actor.key, run/rollout.signing
privately. Only use a trusted network. W&B requires LAMBDA_ENABLE_WANDB=1.

Multi-node continuation variant. Assumes compatible sharded checkpoints,
data and policy versions on each node. The legacy partial-gradient recovery
path requires LAMBDA_LEGACY_SOURCE pointing at the original runner to verify
its fingerprint. Use train_grpo.py to start a new single-node experiment.
"""

import argparse
from array import array
import ctypes
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import base64
import hashlib
from http.client import HTTPException
from itertools import count
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForImageTextToText

from infra.cluster import ACTORS, DESIRED, park_actors, publish, request
from rollout import DEFAULT_EPISODE_TIMEOUT_SECONDS
from rollout.auth import load_signing_key, sign_headers
from trainer.recovery import latest_checkpoint, restore_checkpoint, save_checkpoint, sync_directory, write_text
from trainer.shared_prefix import plan_prefix_segments
from trainer.grpo_partial_backward import load_partial
from trainer.grpo_replica_sync import create_replica_group, sum_replica_gradients
from trainer.grpo_three_node_state import (choose_legacy_prefix, combine_node_batches,
                                           load_common_progress, save_common_progress,
                                           watch_host_memory)
from trainer.grpo_decoder_recompute_offload import (checkpoint_decoder_block,
                                                  enable_decoder_recompute_offload)
from trainer.grpo_streaming_gdn import enable_streaming_gdn


AUTONOMOUS_REWARD_CONTEXT = "The user uploaded data for autonomous exploratory analysis."


class ObjectiveConfig(dict):
    clip_ratio = 0.2
    clip_ratio_low = None
    clip_ratio_high = None
    global_batch_info = {}


def json_request(url, data, token_file, timeout=2200):
    headers = {"Authorization": "Bearer " + token_file.read_text().strip()}
    if data is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(data, separators=(",", ":")).encode()
    with urlopen(Request(url, data=data, headers=headers), timeout=timeout) as response:
        return json.load(response)


class RolloutUnavailable(RuntimeError):
    pass


class RolloutFailed(RuntimeError):
    pass


class RewardUnavailable(RuntimeError):
    pass


def retry_stage(label, operation, errors=(OSError, HTTPException)):
    for attempt in count(1):
        try:
            return operation()
        except errors as exc:
            delay = min(60, 5 * attempt)
            print(f"Retrying {label} in {delay}s (attempt {attempt}): {exc}", flush=True)
            time.sleep(delay)


def rollout_request(endpoint, payload, asynchronous):
    body = json.dumps(payload, ensure_ascii=False).encode()
    key = load_signing_key(Path("run/rollout.signing"))
    # Leave time for sandbox cleanup and returning the archived result.
    wait_seconds = DEFAULT_EPISODE_TIMEOUT_SECONDS + 600
    deadline = time.monotonic() + wait_seconds

    def fetch(path, data=None, timeout=45):
        method = "POST" if data is not None else "GET"
        while time.monotonic() < deadline:
            headers = sign_headers(key, method, path, data or b"")
            if data is not None:
                headers["Content-Type"] = "application/json"
            try:
                with urlopen(Request(endpoint + path, data=data, headers=headers), timeout=timeout) as response:
                    return json.load(response)
            except HTTPError as exc:
                if exc.code not in {408, 425, 429, 500, 502, 503, 504}:
                    raise
                if not asynchronous:
                    raise RolloutUnavailable(f"Dispatcher returned HTTP {exc.code}") from exc
            except (OSError, HTTPException, ValueError) as exc:
                if not asynchronous:
                    raise RolloutUnavailable(str(exc)) from exc
            time.sleep(6)
        raise RolloutUnavailable(f"No dispatcher response for {path} before the deadline")

    if not asynchronous:
        return fetch("/group", body, timeout=wait_seconds)
    status = fetch("/submit", body, timeout=30)
    path = f"/jobs/{status['job_id']}"
    while status["status"] == "running" and time.monotonic() < deadline:
        time.sleep(12)
        status = fetch(path, timeout=15)
    if status["status"] == "running":
        raise RolloutUnavailable(f"Dispatcher still has an active job for {payload['id']}")
    if status["status"] != "completed":
        raise RolloutFailed(status.get("error", status["status"]))
    return fetch(path + "/result", timeout=90)


def archived_rollout(endpoint, identifier, jobs=None):
    job_id = hashlib.sha256(identifier.encode()).hexdigest()
    if jobs is not None:
        result = jobs / job_id / "result.json"
        if not result.is_file():
            raise RolloutUnavailable(f"No completed archived request for {identifier}")
        return json.loads(result.read_bytes())
    path = f"/jobs/{job_id}/result"
    key = load_signing_key(Path("run/rollout.signing"))
    for attempt in range(3):
        try:
            req = Request(endpoint + path, headers=sign_headers(key, "GET", path))
            with urlopen(req, timeout=90) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code in {404, 409}:
                raise RolloutUnavailable(f"No completed archived request for {identifier}") from exc
            if exc.code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                raise
        except (OSError, HTTPException):
            if attempt == 2:
                raise
        except ValueError as exc:
            if attempt == 2:
                raise OSError("Invalid archived rollout response") from exc
        time.sleep(3)


def wait_for_dispatcher_idle(endpoint):
    key = load_signing_key(Path("run/rollout.signing"))
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        headers = sign_headers(key, "GET", "/health")
        try:
            with urlopen(Request(endpoint + "/health", headers=headers), timeout=5) as response:
                if json.load(response)["pending_groups"] == 0:
                    return
        except (OSError, HTTPException, ValueError, KeyError):
            pass
        time.sleep(5)
    raise TimeoutError("Rollout workers still have an in-flight group")


def wait_for_policy(version, *, parked=False):
    urls = [f"http://{ip}:{18240 + device}/policy" for ip, devices in ACTORS.items() for device in devices]
    forward_config = Path(os.getenv("DSARENA_POLICY_URLS", "run/policy_urls.json"))
    if forward_config.is_file():
        urls = json.loads(forward_config.read_text())
        if len(urls) != sum(map(len, ACTORS.values())):
            raise ValueError("Policy readiness URL count differs from the actor topology")
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        ready = 0
        for url in urls:
            try:
                with request(url, timeout=2) as response:
                    state = json.load(response)
                    ready += state["version"] == version and (not parked or state.get("parked") is True)
            except (OSError, HTTPException, ValueError, KeyError):
                continue
        if ready == len(urls):
            status = "parked" if parked else version
            print(f"Policy {status} verified against {ready} replicas", flush=True)
            return
        time.sleep(6)
    raise TimeoutError(f"{ready}/{len(urls)} replicas loaded {version}")


def file_payload(paths):
    return [{"filename": Path(p).name, "content_b64": base64.b64encode(Path(p).read_bytes()).decode()} for p in paths]


def episode_score_item(task, episode, group):
    return {
        "group_id": group,
        "prompt": task.get("prompt", AUTONOMOUS_REWARD_CONTEXT),
        "final_answer": episode.get("final_response") or "",
        "input_file_names": [Path(p).name for p in task["data_paths"]],
        "generated_file_names": ["report.pdf"] if episode.get("pdf_base64") else [],
        "pdf_b64": episode.get("pdf_base64"),
        "duration_seconds": episode.get("wall_time_seconds", 0),
        "llm_turns": len(episode.get("turns", [])),
        "tool_steps": episode.get("tool_steps", 0),
        "total_tokens": episode.get("total_tokens"),
        "trajectory_events": episode.get("trajectory_events", []),
    }


def usable_turn(turn):
    ids, action, old = (turn.get(key, []) for key in ("prompt_ids", "action_ids", "old_logprobs"))
    return ids and action and len(action) == len(old) and all(math.isfinite(x) and x <= 1e-4 for x in old)


def has_exact_trace(episode):
    turns = episode.get("turns")
    return episode.get("trainable") and turns and all(usable_turn(t) for t in turns)


def episode_budget_exhausted(episode):
    # Native LAMBDA may return canceled, or the wrapper may return timeout.
    # Transport timeouts and policy-version errors must be retried instead.
    errors = episode.get("capture_errors", [])
    return (episode.get("status") in {"canceled", "cancelled", "timeout"}
            and all("CancelledError" in error for error in errors))


def cached_batch_metrics(path, groups, checkpoint):
    rows = json.loads(path.read_bytes())
    expected = [(task["id"], group, episode["trajectory_id"])
                for task, episodes, group in groups for episode in episodes]
    if [(row["task"], row["group"], row["trajectory"]) for row in rows] != expected:
        return None
    scores = [row["metrics"] for row in rows]
    if all(row.get("reward_checkpoint") == checkpoint and row.get("reward_mode") == "whole_report"
           for row in scores):
        return scores
    return None


def collect(args, tasks, version, phase, capture, run_path, archived_run=None, archived_jobs=None):
    print(f"{version} {phase} rollout groups 0/{len(tasks)}", flush=True)
    rule_based = getattr(args, "rule_based_reward", False)
    reward_token = Path(os.environ.get("DSARENA_REWARD_TOKEN_FILE", Path.home() / ".config/dsarena_grpo/reward_token"))
    group_width = 1 if not capture and getattr(args, "shared_gpu_rollout", False) else 4
    sampling_key = getattr(args, "matched_eval_sampling_key", None)
    eval_checkpoint = getattr(args, "matched_eval_reward_checkpoint", None)
    requested_checkpoint = getattr(args, "reward_checkpoint", None)
    fixed_checkpoint = bool(getattr(args, "fixed_dataset_rounds", 0) and capture)
    if version == "base" and phase == "train-step-000001":
        archived_run = getattr(args, "reuse_first_step_from", None)

    def make_group(task_and_index):
        task, index = task_and_index
        identifier = f"{archived_run or args.run_name}-{version}-{phase}-{index:04d}"
        payload = {
            "id": identifier, "files": file_payload(task["data_paths"]),
            "group_size": 4, "seed": args.seed + index * 17, "policy_version": version,
        }
        sampling_id = f"{sampling_key}-{index:04d}" if sampling_key else identifier
        if sampling_key:
            payload["sampling_id"] = sampling_id
        if not args.autonomous:
            payload["prompt"] = task["prompt"]

        def sample(trial):
            if archived_run:
                archive_endpoint = getattr(args, "resume_batch_endpoint", None) or args.rollout
                return retry_stage("sampling archive " + trial["id"],
                                   lambda: archived_rollout(archive_endpoint, trial["id"], archived_jobs))
            # Transport retry uses the same idempotency key. Only a terminal
            # failure or a rejected trace advances the sampling attempt.
            if sampling_key:
                return rollout_request(args.rollout, trial, args.async_rollout)
            return retry_stage("sampling " + trial["id"],
                               lambda: rollout_request(args.rollout, trial, args.async_rollout),
                               (OSError, HTTPException, RolloutUnavailable))

        def pause_before_resampling(trial, retry, reason):
            print(trial["id"], reason, "retrying trajectory", flush=True)
            if not archived_run:
                time.sleep(min(60, 6 * (retry + 1)))

        if getattr(args, "one_trajectory_per_actor", False):
            def sample_repeat(repeat):
                for retry in (range(3) if archived_run or sampling_key else count()):
                    trial = {
                        **payload, "repeats": [repeat], "sampling_id": sampling_id,
                        "id": f"{identifier}-episode{repeat}-try{retry}",
                        "seed": payload["seed"] + (0 if sampling_key else retry * 1_000_000),
                    }
                    try:
                        response = sample(trial)
                    except (RolloutFailed, RolloutUnavailable, OSError) as exc:
                        pause_before_resampling(trial, retry, str(exc))
                        continue
                    records = response.get("episodes", [])
                    if len(records) == 1 and response.get("policy_version") == version:
                        episode = records[0]
                        if (episode.get("policy_version") == version and episode.get("repeat") == repeat
                            and (sampling_key or has_exact_trace(episode)
                                 or (not capture and episode_budget_exhausted(episode)))):
                            print(trial["id"], "accepted", flush=True)
                            return episode
                    pause_before_resampling(trial, retry, "incomplete token trace")
                raise RuntimeError(f"No complete trace for {task['id']} trajectory {repeat}")

            with ThreadPoolExecutor(max_workers=group_width) as replicas:
                episodes = list(replicas.map(sample_repeat, range(group_width)))
            return task, episodes, identifier
        for retry in (range(3) if archived_run or sampling_key else count()):
            if retry:
                payload["id"] = identifier + f"-retry{retry}"
            try:
                response = sample(payload)
            except (RolloutFailed, RolloutUnavailable, OSError) as exc:
                pause_before_resampling(payload, retry, str(exc))
                continue
            episodes = response.get("episodes", [])
            if (len(episodes) != 4 or response.get("policy_version") != version
                or any(e.get("policy_version") != version for e in episodes)):
                pause_before_resampling(payload, retry, "incomplete group or wrong policy")
                continue
            if not sampling_key and not all(
                has_exact_trace(e) or (not capture and episode_budget_exhausted(e)) for e in episodes
            ):
                pause_before_resampling(payload, retry, "incomplete token trace")
                continue
            return task, episodes, payload["id"]
        raise RuntimeError(f"No complete group of four trajectories for {task['id']}")

    groups = []
    if args.smoke_traces is not None:
        for file in args.smoke_traces:
            stored = json.loads(file.read_text())
            task, response = stored["task"], stored["response"]
            episodes = response["episodes"]
            if (response.get("policy_version") != version or len(episodes) != 4
                or not all(e.get("policy_version") == version and has_exact_trace(e) for e in episodes)):
                raise ValueError(f"Saved smoke group does not contain four complete {version} traces: {file}")
            groups.append((task, episodes, response["id"]))
        print(f"Loaded {len(groups)} previously captured smoke groups", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=min(args.parallel_groups, len(tasks))) as workers:
            for item in workers.map(make_group, zip(tasks, range(len(tasks)))):
                groups.append(item)
                print(f"{version} {phase} rollout groups {len(groups)}/{len(tasks)}", flush=True)

    target = run_path / f"{version}-{phase}-scores.json"
    scores = None
    if rule_based:
        from reward.rule_based import score_episode

        with ThreadPoolExecutor(max_workers=4) as workers:
            scores = list(workers.map(score_episode, (episode for _, episodes, _ in groups for episode in episodes)))
    elif fixed_checkpoint:
        from infra.fixed_four import REWARD_CHECKPOINT

        if archived_jobs is not None and target.is_file():
            scores = cached_batch_metrics(target, groups, REWARD_CHECKPOINT)
            if scores is not None:
                print(f"Reusing {len(scores)} archived {REWARD_CHECKPOINT} scores", flush=True)

    if scores is None:
        score_rows = [episode_score_item(task, e, group) for task, episodes, group in groups for e in episodes]
        replica_config = Path("run/reward_replicas.json")
        reward_urls = json.loads(replica_config.read_text()) if replica_config.is_file() else []
        if eval_checkpoint:
            reward_urls = list(args.matched_eval_reward_urls)
        elif fixed_checkpoint:
            from infra.matched_eval import confirmed_reward_urls

            reward_urls = confirmed_reward_urls(
                args, {"reward_checkpoint": REWARD_CHECKPOINT, "reward_mode": "whole_report"}, json_request,
            )
        elif args.reward not in reward_urls:
            reward_urls.append(args.reward)

    def score_group(group_index):
        begin = group_index * group_width
        candidates = score_rows[begin:begin + group_width]
        reports = [row for row in candidates if row["pdf_b64"]]
        missing = {"pdf_available": False, "reward": None, "pages": 0, "words": 0,
                   "figures": 0, "tables": 0}
        if not reports:
            return [missing] * len(candidates)
        server = reward_urls[group_index % len(reward_urls)]

        def fetch_scores(replica, items):
            try:
                rows = json_request(replica + "/score", {"items": items}, reward_token, timeout=600)["results"]
                if len(rows) != len(items) or not all(
                    math.isfinite(float(row["reward"])) and type(row["pdf_available"]) is bool for row in rows
                ):
                    raise ValueError("Missing or non-finite output")
            except (ValueError, TypeError, KeyError) as exc:
                raise RewardUnavailable(f"Invalid scoring response from {replica}") from exc
            required_checkpoint = eval_checkpoint or (REWARD_CHECKPOINT if fixed_checkpoint else requested_checkpoint)
            if required_checkpoint and any(
                row.get("reward_checkpoint") != required_checkpoint
                or row.get("reward_mode") != "whole_report"
                for row in rows
            ):
                raise RuntimeError(f"Unexpected reward model on {replica} during matched evaluation")
            return rows

        def score_with_failover():
            failures = []
            for replica in [server, *(url for url in reward_urls if url != server)]:
                try:
                    try:
                        return fetch_scores(replica, candidates)
                    except HTTPError as error:
                        if error.code not in {413, 422} or len(reports) == len(candidates):
                            raise
                        # An overlong response without a PDF needs no RM score.
                        scores = iter(fetch_scores(replica, reports))
                        return [next(scores) if row["pdf_b64"] else missing for row in candidates]
                except (OSError, HTTPException, RewardUnavailable) as exc:
                    failures.append(f"{replica}: {exc}")
            raise RewardUnavailable("; ".join(failures))

        if eval_checkpoint:
            return score_with_failover()
        return retry_stage(f"reward {version} {phase} group {group_index}", score_with_failover, (RewardUnavailable,))

    def count_figures(endpoint):
        from trainer.report_figures import count_reports

        return count_reports(
            [base64.b64decode(item["pdf_b64"]) if item["pdf_b64"] else None for item in score_rows],
            endpoint,
        )

    endpoint = None if rule_based else os.getenv("DSARENA_FIGURE_ENDPOINT")
    if scores is None:
        scores = []
        with ThreadPoolExecutor(max_workers=len(reward_urls) + bool(endpoint)) as workers:
            figures = workers.submit(count_figures, endpoint) if endpoint else None
            for rows in workers.map(score_group, range(len(groups))):
                scores.extend(rows)
        if figures is not None:
            for row, subplot_total in zip(scores, figures.result(), strict=True):
                if row["pdf_available"]:
                    row["figures_subplots"] = subplot_total

    valid = [row for row in scores if row.get("pdf_available")]
    counted_figures = None
    if endpoint:
        counted_figures = [row["figures_subplots"] for row in valid if row.get("figures_subplots") is not None]

    payloads, shaped = [], []
    missing_groups = 0
    for i, (task, episodes, group) in enumerate(groups):
        metrics = scores[group_width*i:group_width*(i+1)]
        valid_rewards = [float(m["reward"]) for m in metrics if m["pdf_available"]]
        missing_groups += not valid_rewards
        if rule_based:
            rewards = [float(m["reward"]) for m in metrics]
            shaped.extend(rewards)
        else:
            failure_reward = min(valid_rewards) - args.missing_margin if valid_rewards else 0.0
            rewards = [float(m["reward"]) if m["pdf_available"] else failure_reward for m in metrics]
            if valid_rewards:
                shaped.extend(rewards)
        if group_width == 4:
            from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
            advantage, _ = compute_grpo_outcome_advantage(
                torch.tensor(rewards).unsqueeze(-1), torch.ones(group_width, 1), np.zeros(group_width, dtype=np.int64)
            )
            advantages = advantage[:, 0].tolist()
        else:
            advantages = [0.0] * len(episodes)
        for e, m, a in zip(episodes, metrics, advantages, strict=True):
            payloads.append({
                "task": task["id"], "group": group, "trajectory": e.get("trajectory_id"),
                "policy_version": e.get("policy_version"),
                "artifact": e.get("pdf_path"), "status": e.get("status"),
                "metrics": m, "advantage": a, "wall_time_seconds": e.get("wall_time_seconds"),
                "turns": e["turns"] if capture else [],
            })
    trajectory_count = len(scores)
    summary = {
        "reward": statistics.mean(shaped) if shaped else None,
        "all_missing_pdf_group_rate": missing_groups / len(groups),
        "trajectories": trajectory_count,
        "episode_timeout_rate": sum(episode_budget_exhausted(e) for _, es, _ in groups for e in es) / trajectory_count,
        "pdf_rate": len(valid) / trajectory_count,
        "report_reward": statistics.mean(float(row["reward"]) for row in valid) if valid else None,
        "raw_reward_all_trajectories": (statistics.mean(float(row["reward"]) for row in scores)
                                        if all(row["reward"] is not None for row in scores) else None),
        "mean_episode_duration_seconds": statistics.mean(float(r["wall_time_seconds"] or 0) for r in payloads),
    }
    if rule_based:
        summary.update(reward_rule_version=2, reward_uncapped=summary["reward"],
                       report_reward_uncapped=summary["report_reward"])
    for field in ("pages", "words", "figures", "tables"):
        summary[field] = statistics.mean(float(r.get(field) or 0) for r in scores)
        summary[field + "_per_pdf"] = statistics.mean(float(row.get(field) or 0) for row in valid) if valid else 0.0
    if counted_figures is not None:
        summary["subplot_count_coverage"] = len(counted_figures) / len(valid) if valid else 0.0
        if len(counted_figures) == len(valid):
            summary["figures_subplots"] = sum(counted_figures) / trajectory_count
            summary["figures_subplots_per_pdf"] = statistics.mean(counted_figures) if valid else 0.0
    if getattr(args, "subplot_figures", False):
        for suffix in ("", "_per_pdf"):
            summary[f"figure_captions{suffix}"] = summary.pop(f"figures{suffix}")
            subplot_key = f"figures_subplots{suffix}"
            if subplot_key in summary:
                summary[f"figures{suffix}"] = summary[subplot_key]
        for row in scores:
            row["figure_captions"] = row.pop("figures", 0)
            row["figures"] = row.get("figures_subplots") if row["pdf_available"] else 0
    rendered = json.dumps([{k: v for k, v in x.items() if k != "turns"} for x in payloads], indent=2)
    retry_stage(f"writing scores {target.name}", lambda: write_text(target, rendered))
    return payloads, summary


class Policy(torch.nn.Module):
    def __init__(self, model, loss_chunk_tokens=256):
        super().__init__()
        self.model = model
        self.config = ObjectiveConfig()
        self.loss_chunk_tokens = loss_chunk_tokens

    def forward(self, input_ids, actions, old, advantage, action_positions=None):
        if action_positions is None:
            action_positions = slice(len(input_ids) - 1, len(input_ids) + len(actions) - 1)
            input_ids = torch.cat((input_ids, actions))
        ids = input_ids.unsqueeze(0)
        output = self.model.model(input_ids=ids, use_cache=False, return_dict=True)
        hidden = output.last_hidden_state[0, action_positions, :]

        def part(features, labels, old_lp):
            logits = self.model.lm_head(features)
            lp = -F.cross_entropy(logits.float(), labels, reduction="none").unsqueeze(0)
            old_lp = old_lp.unsqueeze(0)
            from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
            loss, _ = compute_policy_loss_vanilla(
                old_lp, lp, torch.full_like(lp, advantage), torch.ones_like(lp),
                config=self.config,
            )
            mismatch = (lp.detach() - old_lp).abs().sum()
            return loss * len(labels), mismatch

        loss = torch.zeros((), device=ids.device, dtype=torch.float32)
        drift = torch.zeros_like(loss)
        parts = (tensor.split(self.loss_chunk_tokens) for tensor in (hidden, actions, old))
        for features, labels, old_lp in zip(*parts, strict=True):
            value, discrepancy = checkpoint(part, features, labels, old_lp, use_reentrant=False)
            loss = loss + value
            drift = drift + discrepancy
        return loss, drift


LONG_CONTEXT_TOKENS = 32768


def checkpoint_token_chunks(module, tokens_per_chunk, *, token_axis=-2, min_tokens=None,
                            offload_above=LONG_CONTEXT_TOKENS):
    forward = module.forward
    unchunked_limit = tokens_per_chunk if min_tokens is None else min_tokens

    def chunked_forward(hidden_states, *aligned):
        length = hidden_states.shape[token_axis]
        if length <= unchunked_limit:
            return forward(hidden_states, *aligned)
        chunks = zip(*(tensor.split(tokens_per_chunk, dim=token_axis)
                       for tensor in (hidden_states, *aligned)), strict=True)
        parts = (checkpoint_decoder_block(forward, *block, use_reentrant=False) for block in chunks)
        if hidden_states.is_cuda and offload_above is not None and length > offload_above:
            # Bound live device storage; both copies remain visible to autograd.
            return torch.cat([part.to("cpu") for part in parts], dim=token_axis).to(hidden_states.device)
        return torch.cat(list(parts), dim=token_axis)

    module.forward = chunked_forward


def chunk_long_attention(layer):
    if layer.layer_type == "full_attention":
        attention = layer.self_attn
        for projection in (attention.q_proj, attention.k_proj, attention.v_proj):
            checkpoint_token_chunks(projection, 8192, min_tokens=LONG_CONTEXT_TOKENS)
        for norm in (attention.q_norm, attention.k_norm):
            checkpoint_token_chunks(norm, 2048, token_axis=1, min_tokens=LONG_CONTEXT_TOKENS)
        checkpoint_token_chunks(attention.o_proj, 2048, min_tokens=LONG_CONTEXT_TOKENS)
    elif layer.layer_type == "linear_attention":
        attention = layer.linear_attn
        for projection in (attention.in_proj_qkv, attention.in_proj_z):
            checkpoint_token_chunks(projection, 8192, min_tokens=LONG_CONTEXT_TOKENS)
        # Gated RMSNorm receives [tokens * value_heads, head_dim] plus its gate.
        flat_limit = LONG_CONTEXT_TOKENS * attention.num_v_heads
        checkpoint_token_chunks(attention.norm, 16384, min_tokens=flat_limit, offload_above=flat_limit)
        checkpoint_token_chunks(attention.out_proj, 2048, min_tokens=LONG_CONTEXT_TOKENS)


def make_model(path, cpu_offload=False, mlp_chunk_tokens=0, loss_chunk_tokens=256, *,
               mesh=None, delta_chunk_tokens=0, separate_input_shards=False):
    model = AutoModelForImageTextToText.from_pretrained(
        path, torch_dtype=torch.float32, device_map=None, attn_implementation="sdpa",
        local_files_only=True,
    )
    layer_offload = int(os.getenv("DSARENA_GANG_GENERATION", "0")) >= 2
    if layer_offload:
        enable_decoder_recompute_offload(model)
        if dist.get_rank() == 0:
            print("Using layer-by-layer GRPO recomputation with CPU saved tensors", flush=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    policy = Policy(model, loss_chunk_tokens)
    language_model = model.model.language_model
    layers = language_model.layers
    precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    sharding = {"mp_policy": precision}
    if mesh is not None:
        sharding["mesh"] = mesh
    if cpu_offload:
        sharding["offload_policy"] = CPUOffloadPolicy(pin_memory=False)
    if delta_chunk_tokens:
        from trainer.delta_chunks import split_delta_rule

        checkpoint_token_chunks(language_model.norm, delta_chunk_tokens)
    for layer in layers:
        chunk_long_attention(layer)
        if layer.layer_type == "linear_attention":
            enable_streaming_gdn(layer.linear_attn, block_tokens=2048, min_tokens=32768,
                                 checkpoint_block=checkpoint_decoder_block)
        if mlp_chunk_tokens:
            checkpoint_token_chunks(layer.mlp, mlp_chunk_tokens)
        if delta_chunk_tokens:
            checkpoint_token_chunks(layer.input_layernorm, delta_chunk_tokens)
            checkpoint_token_chunks(layer.post_attention_layernorm, delta_chunk_tokens)
        if delta_chunk_tokens and layer.layer_type == "linear_attention":
            attention = layer.linear_attn
            if hasattr(attention, "chunk_gated_delta_rule"):
                attention.chunk_gated_delta_rule = split_delta_rule(
                    attention.chunk_gated_delta_rule, delta_chunk_tokens, offload_outputs_above=LONG_CONTEXT_TOKENS,
                    checkpoint_block=checkpoint_decoder_block)
            else:
                module = sys.modules[type(attention).__module__]
                rule = module.torch_chunk_gated_delta_rule
                if not getattr(rule, "dsarena_chunked", False):
                    module.torch_chunk_gated_delta_rule = split_delta_rule(
                        rule, delta_chunk_tokens, offload_outputs_above=LONG_CONTEXT_TOKENS,
                        checkpoint_block=checkpoint_decoder_block)
                    module.torch_chunk_gated_delta_rule.dsarena_chunked = True
        fully_shard(layer, **sharding)
    if separate_input_shards:
        # A text-only forward never needs to materialize the vision tower.
        fully_shard(model.model.visual, **sharding)
        embeddings = model.get_input_embeddings()
        if embeddings.weight is not model.get_output_embeddings().weight:
            fully_shard(embeddings, **sharding)
    fully_shard(policy, **sharding)
    policy.train()
    return policy


def context_tokens(record):
    sequence = record[0]
    if "input_ids" in sequence:
        return len(sequence["input_ids"])
    return len(sequence["prompt_ids"]) + len(sequence["action_ids"])


def pack_context_batches(records, world, budget):
    """Use complete real sequences and charge padding against the budget too."""
    pending = sorted(((context_tokens(record), record) for record in records),
                     key=lambda entry: entry[0], reverse=True)
    shortest, smallest_record = pending[-1]
    dummy = (smallest_record[0], 0.0, 0.0)
    if pending[0][0] + (world - 1) * shortest > budget:
        raise ValueError("Microbatch context budget cannot hold the longest sequence plus padding")
    packed = []
    totals = []
    while pending:
        batch = []
        deferred = []
        # Every FSDP rank must run the same collectives, even with a zero-weight dummy.
        used = world * shortest
        for length, record in pending:
            extra = length - shortest
            if len(batch) < world and used + extra <= budget:
                batch.append(record)
                used += extra
            else:
                deferred.append((length, record))
        packed.extend(batch)
        packed.extend([dummy] * (world - len(batch)))
        totals.append(used)
        pending = deferred
    return packed, totals


def partial_identity(records, checkpoint_identity, world, *, source=None):
    digest = hashlib.sha256(checkpoint_identity.encode())
    digest.update(hashlib.sha256((source or Path(__file__)).read_bytes()).digest())
    digest.update(f"{world}/{len(records)}".encode())
    for sequence, advantage, weight in records:
        digest.update(array("d", (advantage, weight)).tobytes())
        for name in ("input_ids", "prompt_ids", "action_positions", "action_ids", "old_logprobs"):
            values = sequence.get(name, ())
            digest.update(len(values).to_bytes(8, "little"))
            digest.update(array("d" if name == "old_logprobs" else "I", values).tobytes())
    return digest.hexdigest()


def available_host_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("Cannot read available host memory")


def apply_update(policy, optimizer, trajectories, rank, world, device, cpu_offload=False, *,
                 merge_prefixes=False, hybrid=None, release_cuda_cache=False, microbatch_context_budget=0,
                 partial_root, checkpoint_identity, partial_group, replica_group, legacy_root=None):
    local_world = hybrid.mesh.size(1)
    records = []
    for trajectory in trajectories:
        if trajectory["advantage"] == 0:
            continue
        turns = trajectory["turns"]
        tokens = sum(len(t["action_ids"]) for t in turns)
        weight = local_world / (len(trajectories) * tokens)
        if merge_prefixes:
            for segment in plan_prefix_segments(turns, merge=True):
                records.append(({"input_ids": segment.input_ids, "action_positions": segment.action_positions,
                                 "action_ids": segment.action_ids, "old_logprobs": segment.old_logprobs},
                                trajectory["advantage"], weight))
        else:
            for turn in turns:
                records.append((turn, trajectory["advantage"], weight))
    if not records:
        raise RuntimeError("No GRPO tokens")
    # Pair lengths across ranks and check the heaviest turn first when offloading.
    if merge_prefixes:
        records.sort(key=lambda v: len(v[0]["input_ids"]), reverse=cpu_offload)
        if rank == 0:
            active_turns = sum(len(t["turns"]) for t in trajectories if t["advantage"] != 0)
            print(f"Shared prefixes: {active_turns} turns in {len(records)} causal sequences", flush=True)
    else:
        records.sort(key=lambda v: len(v[0]["prompt_ids"]) + len(v[0]["action_ids"]), reverse=cpu_offload)
    legacy_receipt = legacy_key = None
    if legacy_root is not None:
        legacy_source = Path(os.environ["LAMBDA_LEGACY_SOURCE"])
        old_packed, _ = pack_context_batches(records, local_world, microbatch_context_budget)
        legacy_key = partial_identity(old_packed, checkpoint_identity, local_world, source=legacy_source)
        legacy_receipt, done = choose_legacy_prefix(
            legacy_root, legacy_key, old_packed, local_world, rank, partial_group)
        records = [entry for entry in records if id(entry) not in done]
        checkpoint_identity += "/" + legacy_receipt["generation"]
        if rank == 0:
            print(f"Keeping {legacy_receipt['completed']} one-node microbatches ({len(done)} real sequences)", flush=True)
        del old_packed, done
    records, context_by_batch = combine_node_batches(
        records, local_world, hybrid.replicas, microbatch_context_budget, pack_context_batches, context_tokens)
    microbatches = len(records) // world
    if rank == 0:
        print(f"Three-node backward plan: {microbatches} waves, "
              f"at most {microbatch_context_budget:,} context tokens per host per wave", flush=True)
    free_bytes = torch.tensor([torch.cuda.mem_get_info(device)[0]], device=device, dtype=torch.int64)
    free_by_rank = torch.empty(world, device=device, dtype=torch.int64)
    dist.all_gather_into_tensor(free_by_rank, free_bytes)
    available = free_by_rank.tolist()
    node_start = rank - hybrid.local_rank
    placement = sorted(range(node_start, node_start + local_world), key=available.__getitem__, reverse=True)
    node_order = sorted(range(hybrid.replicas),
                        key=lambda node: max(available[node * local_world:(node + 1) * local_world]), reverse=True)
    slot = node_order.index(node_start // local_world) * local_world + placement.index(rank)
    (policy if optimizer is None else optimizer).zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    key = partial_identity(records, checkpoint_identity, world)
    completed, objective, total_drift, compared = load_common_progress(
        partial_root, policy, hybrid, key, device, partial_group)
    if not 0 <= completed <= microbatches:
        raise ValueError("Saved three-node backward progress exceeds the verified sequence plan")
    if not completed and legacy_receipt is not None and node_start == 0:
        prior, objective, total_drift, compared = load_partial(
            legacy_root, policy, hybrid.local_rank, local_world, legacy_key, device, receipt=legacy_receipt)
        if prior != legacy_receipt["completed"]:
            raise RuntimeError("Saved legacy gradient prefix was not restored")
    dist.barrier(group=partial_group)
    if rank == 0:
        print(f"FSDP backward {completed}/{microbatches}", flush=True)
        if completed:
            print(f"Recovered all three nodes after {completed} completed waves", flush=True)
    final_backward = 0.0
    libc = ctypes.CDLL(None) if cpu_offload else None
    for i, (t, advantage, weight) in enumerate(records[slot::world][completed:], start=completed):
        last = i + 1 == microbatches
        args = [
            torch.tensor(t["input_ids"] if merge_prefixes else t["prompt_ids"], device=device, dtype=torch.long),
            torch.tensor(t["action_ids"], device=device, dtype=torch.long),
            torch.tensor(t["old_logprobs"], device=device, dtype=torch.float32),
        ]
        saved_tensors = (torch.autograd.graph.save_on_cpu(pin_memory=not microbatch_context_budget)
                         if cpu_offload else nullcontext())
        positions = torch.tensor(t["action_positions"], device=device, dtype=torch.long) if merge_prefixes else None
        with saved_tensors:
            loss, drift = policy(*args, advantage, positions)
        if weight:
            total_drift += float(drift)
            compared += len(t["action_ids"])
        scaled = loss * weight
        if release_cuda_cache:
            # Triton's kernel launch also needs memory outside PyTorch's allocator.
            torch.cuda.empty_cache()
        try:
            scaled.backward()
        except torch.OutOfMemoryError:
            print(f"GRPO backward OOM: rank={rank} wave={i+1}/{microbatches} "
                  f"context={context_tokens((t, advantage, weight))} actions={len(t['action_ids'])}", flush=True)
            raise
        objective += float(scaled.detach())
        del args, positions, loss, drift, scaled, saved_tensors
        if libc is not None:
            torch.cuda.synchronize(device)
            libc.malloc_trim(0)
        if i == 0 or (i + 1) % 2 == 0 or last:
            save_common_progress(partial_root, policy, hybrid, key, i + 1,
                                 objective, total_drift, compared, device, partial_group)
        if rank == 0:
            context = f"; {sum(context_by_batch[i]):,} context tokens"
            print(f"FSDP backward {i+1}/{microbatches}{context}", flush=True)
            print(f"GRPO host available {available_host_gib():.1f} GiB", flush=True)
    stats = torch.tensor([objective, total_drift, compared], dtype=torch.float64, device=device)
    dist.all_reduce(stats)
    average_drift = float(stats[1] / stats[2])
    if not math.isfinite(average_drift) or average_drift > 0.35:
        raise RuntimeError(f"Policy/rollout logprob mismatch {average_drift:.5f}; aborted before optimizer step")
    if rank == 0:
        print("Synchronizing corresponding gradient shards between the three nodes", flush=True)
    final_started = time.perf_counter()
    sum_replica_gradients(policy, replica_group)
    final_backward = time.perf_counter() - final_started
    squared = torch.zeros((), device=device)
    for param in policy.parameters():
        if param.grad is not None:
            local = param.grad.to_local() if hasattr(param.grad, "to_local") else param.grad
            squared += torch.linalg.vector_norm(local.float()).square().to(device)
    dist.all_reduce(squared)
    if hybrid is not None:
        # Each parameter shard is counted once per identical node replica.
        squared.div_(hybrid.replicas)
    norm = squared.sqrt()
    if not torch.isfinite(norm) or norm.item() == 0:
        raise RuntimeError(f"No finite nonzero policy gradient: {float(norm)}")
    hybrid_metrics = {}
    if hybrid is not None:
        final_time = torch.tensor(final_backward, dtype=torch.float64, device=device)
        dist.all_reduce(final_time, op=dist.ReduceOp.MAX)
        hybrid_metrics = {
            "learner_nodes": hybrid.replicas,
            "learner_gpus": world,
            "cross_node_gradient_sync_seconds": float(final_time),
        }
    if optimizer is None:
        peak = torch.tensor(torch.cuda.max_memory_allocated(device) / 2**30, device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        return {"actor_loss": float(stats[0]/local_world), "grad_norm": float(norm),
                "logprob_abs_delta": average_drift, "peak_allocated_gib": float(peak),
                "action_tokens": int(stats[2]), "microbatches": microbatches, **hybrid_metrics}
    factor = min(1.0, 1.0 / float(norm))
    for param in policy.parameters():
        if param.grad is not None:
            param.grad.mul_(factor)
    probe = next(p for p in reversed(list(policy.parameters())) if p.grad is not None)
    local_probe = probe.to_local() if hasattr(probe, "to_local") else probe
    local_grad = probe.grad.to_local() if hasattr(probe.grad, "to_local") else probe.grad
    pick = local_grad.detach().abs().reshape(-1).argmax()
    sample = local_probe.detach().reshape(-1)[pick].clone()
    optimizer.step()
    updated = local_probe.detach().reshape(-1)[pick]
    parameter_delta = (updated - sample).abs().to(device)
    dist.all_reduce(parameter_delta, op=dist.ReduceOp.MAX)
    if not torch.isfinite(parameter_delta) or parameter_delta.item() == 0:
        raise RuntimeError("Could not verify a changed policy parameter")
    optimizer.zero_grad(set_to_none=True)
    peak = torch.tensor(torch.cuda.max_memory_allocated(device) / 2**30, device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    return {"actor_loss": float(stats[0]/local_world), "grad_norm": float(norm),
            "logprob_abs_delta": average_drift, "parameter_delta": float(parameter_delta),
            "peak_allocated_gib": float(peak), **hybrid_metrics}


def weights_complete(path):
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
    else:
        shards = {"model.safetensors"}
    return bool(shards) and all((path / file).is_file() and (path / file).stat().st_size > 0 for file in shards)


def export_checkpoint(policy, version, base, run_name, rank, control_group, *, hybrid=None):
    out = Path("checkpoints") / version
    exists = (hybrid.local_export_exists(out) if hybrid is not None
              else broadcast(out.exists(), rank, control_group))
    if exists:
        marker = out / ".run-name"
        if not marker.is_file() or marker.read_text().strip() != run_name or not weights_complete(out):
            raise ValueError(f"Existing export does not match {run_name}: {out}")
        if hybrid is not None:
            dist.barrier(group=control_group)
        return out

    if hybrid is not None:
        state = hybrid.gather_model_state(policy.model)
        writer = hybrid.local_rank == 0
    else:
        state = get_model_state_dict(policy.model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        writer = rank == 0
    if writer:
        staged = out.with_name(f".{version}.partial")
        cast = {k: t.to(torch.bfloat16) if t.is_floating_point() else t for k, t in state.items()}

        def write_export():
            if staged.exists():
                shutil.rmtree(staged)
            staged.mkdir()
            policy.model.save_pretrained(staged, state_dict=cast, safe_serialization=True, max_shard_size="5GB")
            for src in base.iterdir():
                if (src.name.endswith((".json", ".jinja", ".model", ".txt")) and
                    src.name not in {"config.json", "generation_config.json", "model.safetensors.index.json"}):
                    shutil.copy2(src, staged / src.name)
            if not weights_complete(staged):
                raise ValueError(f"Incomplete export for {version}")
            for src in staged.iterdir():
                if src.is_file():
                    with src.open("rb") as stream:
                        os.fsync(stream.fileno())
            write_text(staged / ".run-name", run_name + "\n")
            staged.replace(out)
            sync_directory(out.parent)

        print(f"Exporting {version} for rollout", flush=True)
        retry_stage("checkpoint export " + version, write_export)
    dist.barrier(group=control_group)
    return out


def activate_policy(version, path, rollout, *, local_only=False):
    def publish_when_idle():
        if DESIRED.is_file():
            state = json.loads(DESIRED.read_text())
            if (state["version"] == version and not state.get("parked")
                    and bool(state.get("local_only")) == local_only):
                return
        wait_for_dispatcher_idle(rollout)
        probe = Path("run/parallel_probe_endpoint.txt")
        if probe.is_file():
            wait_for_dispatcher_idle(probe.read_text().strip())
        publish(version, path, local_only=local_only)

    retry_stage("publishing policy " + version, publish_when_idle)
    retry_stage("policy replicas " + version, lambda: wait_for_policy(version))


def pause_rollout(rollout):
    wait_for_dispatcher_idle(rollout)
    probe = Path("run/parallel_probe_endpoint.txt")
    if probe.is_file():
        wait_for_dispatcher_idle(probe.read_text().strip())
    park_actors()
    wait_for_policy(None, parked=True)


def read_tasks(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def broadcast(value, rank, control_group):
    message = [value if rank == 0 else None]
    dist.broadcast_object_list(message, src=0, group=control_group)
    return message[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rollout", default=os.getenv("LAMBDA_ROLLOUT_URL", "http://127.0.0.1:18210"))
    p.add_argument("--reward", default=os.getenv("LAMBDA_REWARD_URL", "http://127.0.0.1:18220"))
    p.add_argument("--base", type=Path, default=Path("checkpoints/base"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--run-name", required=True)
    p.add_argument("--autonomous", action="store_true", help="Train on 500 uploaded datasets with no user prompt or evaluation split")
    p.add_argument("--policy-version-offset", type=int, default=0,
                   help="Use a disjoint numeric range for actor snapshots while keeping training steps numbered from one")
    p.add_argument("--groups-per-step", type=int, default=16)
    p.add_argument("--first-step-groups", type=int)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--parallel-groups", type=int, default=7)
    p.add_argument("--one-trajectory-per-actor", action="store_true")
    p.add_argument("--cpu-offload", action="store_true")
    p.add_argument("--shared-gpu-rollout", action="store_true",
                   help="Alternate local rollout and single-node learning on shared GPUs")
    p.add_argument("--remote-rollouts", action="store_true",
                   help="Continue the shared-GPU rule protocol with dedicated remote rollout actors")
    reward_mode = p.add_mutually_exclusive_group()
    reward_mode.add_argument("--reward-checkpoint", help="Require this whole-report reward checkpoint on scored PDFs")
    reward_mode.add_argument("--rule-based-reward", action="store_true",
                             help="Score report delivery and PDF statistics locally")
    p.add_argument("--hybrid-gradient-sync", action="store_true",
                   help="Shard within each learner node and synchronize accumulated gradient shards across nodes")
    p.add_argument("--resume-shard-count", type=int,
                   help="Also accept checkpoints saved with this many shards per learner node")
    p.add_argument("--subplot-figures", action="store_true",
                   help="Use counts of independent subplots for the report figures metric")
    p.add_argument("--fixed-dataset-rounds", type=int, default=0,
                   help="Repeat four autonomous datasets with a separate fixed four-task evaluation")
    p.add_argument("--separate-input-shards", action="store_true",
                   help="Shard vision and untied input embeddings outside the root FSDP group")
    p.add_argument("--microbatch-context-budget", type=int, default=0,
                   help="Limit the total context tokens across learner ranks per microbatch")
    p.add_argument("--mlp-chunk-tokens", type=int, default=0)
    p.add_argument("--delta-chunk-tokens", type=int, default=0,
                   help="Apply the gated delta rule in causal blocks while retaining recurrent gradients")
    p.add_argument("--loss-chunk-tokens", type=int, default=256)
    p.add_argument("--merge-prefixes", action="store_true",
                   help="Reuse exact shared token prefixes within each rollout trajectory")
    p.add_argument("--reuse-first-step-from")
    p.add_argument("--resume-step", type=int, default=0,
                   help="Fallback export to load if the run has no committed training state")
    p.add_argument("--replay-resumed-batch", action="store_true",
                   help="Reuse archived trajectories for the first batch after the resume checkpoint")
    p.add_argument("--resume-batch-jobs", type=Path, help="Local completed rollout jobs for the resumed batch")
    p.add_argument("--resume-batch-endpoint", help="Read completed jobs from the previous dispatcher")
    p.add_argument("--interim-eval-size", type=int)
    p.add_argument("--learning-rate", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=27)
    p.add_argument("--missing-margin", type=float, default=1.0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--async-rollout", action="store_true")
    p.add_argument("--smoke-traces", type=Path, nargs="+")
    baseline = p.add_mutually_exclusive_group()
    baseline.add_argument("--baseline-only", type=Path, help="Write baseline scores without starting a GPU trainer")
    baseline.add_argument("--baseline-summary", type=Path, help="Use the completed baseline metrics for W&B step 0")
    baseline.add_argument("--baseline-parallel", type=int, help="Collect base evaluation concurrently with the first update")
    baseline.add_argument("--baseline-after-first-update", action="store_true",
                          help="Evaluate the still-loaded base policy before publishing the first updated weights")
    args = p.parse_args()
    if args.remote_rollouts and not (args.shared_gpu_rollout and args.rule_based_reward and args.resume_step):
        p.error("Remote rule rollouts require --shared-gpu-rollout, --rule-based-reward and --resume-step")
    local_shared_rollout = args.shared_gpu_rollout and not args.remote_rollouts
    requested_resume_step = args.resume_step
    if args.fixed_dataset_rounds < 0 or (args.fixed_dataset_rounds and not args.autonomous):
        p.error("Fixed-dataset rounds require autonomous training")
    if not (args.hybrid_gradient_sync and args.remote_rollouts and args.shared_gpu_rollout
            and args.rule_based_reward and args.cpu_offload and args.microbatch_context_budget):
        p.error("Three-node rule GRPO requires remote rollout reuse, CPU offload and a context budget")
    if args.resume_shard_count is not None and (args.resume_shard_count < 1 or not args.hybrid_gradient_sync):
        p.error("Checkpoint resharding requires hybrid training and a positive previous shard count")
    if args.subplot_figures and args.rule_based_reward:
        p.error("The rule reward already counts identifiable subplots")
    if args.subplot_figures and not os.getenv("DSARENA_FIGURE_ENDPOINT"):
        p.error("Subplot metrics require DSARENA_FIGURE_ENDPOINT")
    if args.shared_gpu_rollout and (not args.cpu_offload or not args.autonomous or not args.one_trajectory_per_actor
                                    or args.fixed_dataset_rounds
                                    or not (args.reward_checkpoint or args.rule_based_reward) or args.groups_per_step != 8
                                    or args.first_step_groups not in (None, 8)):
        p.error("Shared GPUs require autonomous 8×4 rollouts, CPU offload and an explicit reward mode")
    if args.autonomous:
        if (args.smoke or args.interim_eval_size is not None or args.baseline_only or args.baseline_summary
                or args.baseline_parallel or args.baseline_after_first_update or args.reuse_first_step_from
                or (args.replay_resumed_batch and not (
                    args.fixed_dataset_rounds or (args.shared_gpu_rollout and args.rule_based_reward)))):
            p.error("Autonomous training requires a fresh dataset-only schedule and no held-out evaluation or archived rollouts")
        if not 0 < args.policy_version_offset <= 999499:
            p.error("Autonomous training requires a distinct six-digit policy version range")
    elif args.policy_version_offset:
        p.error("Use a distinct policy version range only for autonomous training")
    if args.microbatch_context_budget < 0 or (args.microbatch_context_budget and not args.cpu_offload):
        p.error("A positive microbatch context budget requires CPU offload")
    if args.mlp_chunk_tokens < 0:
        p.error("MLP chunk length cannot be negative")
    if args.delta_chunk_tokens < 0:
        p.error("Gated delta chunk length cannot be negative")
    if args.loss_chunk_tokens < 1:
        p.error("Loss chunk length must be positive")
    if args.reuse_first_step_from and not args.one_trajectory_per_actor:
        p.error("Archived first-step replay requires individual trajectory requests")
    if args.replay_resumed_batch and not (args.resume_step and args.one_trajectory_per_actor):
        p.error("Replaying an interrupted batch requires --resume-step and individual trajectory requests")
    if (args.resume_batch_jobs or args.resume_batch_endpoint) and not args.replay_resumed_batch:
        p.error("A rollout archive requires --replay-resumed-batch")
    if args.resume_batch_jobs and args.resume_batch_endpoint:
        p.error("Specify one source for the completed rollout archive")
    if args.smoke_traces and not args.smoke:
        p.error("Saved smoke traces cannot be used in the training run")
    if args.smoke and (args.baseline_only or args.baseline_summary or args.baseline_after_first_update):
        p.error("Held-out baseline options cannot be used with --smoke")
    if args.resume_step < 0 or (args.resume_step and (args.smoke or args.baseline_only or args.baseline_parallel)):
        p.error("Use a positive --resume-step to continue a training run")
    if args.resume_step and args.baseline_after_first_update and not args.one_trajectory_per_actor:
        p.error("Replaying the saved baseline requires individual trajectory requests")
    if args.baseline_only:
        evaluate = read_tasks(args.data / "eval.jsonl")
        assert len(evaluate) == 50
        args.baseline_only.parent.mkdir(parents=True, exist_ok=True)
        publish("base", args.base)
        wait_for_policy("base")
        _, metrics = collect(args, evaluate, "base", "eval", False, args.baseline_only.parent)
        staged = args.baseline_only.with_suffix(".next.json")
        staged.write_text(json.dumps(metrics, indent=2) + "\n")
        staged.replace(args.baseline_only)
        print("eval", 0, json.dumps(metrics), flush=True)
        return
    from datetime import timedelta
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    free_memory, total_memory = torch.cuda.mem_get_info(device)
    reserve = 1152 * 2**20
    fraction = min(0.965, (free_memory - reserve) / total_memory)
    if fraction <= 0:
        raise RuntimeError("Insufficient memory for this learner rank")
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    print(f"CUDA memory allocation ceiling rank {rank}: {fraction * total_memory / 2**30:.2f} GiB", flush=True)
    dist.init_process_group("nccl", timeout=timedelta(hours=3))
    # Collection and step evaluation run on rank 0 while the other ranks wait
    # for new trajectories. Keep that wait off the GPU collective process group.
    control_group = dist.new_group(backend="gloo", timeout=timedelta(hours=24))
    hybrid = None
    if args.hybrid_gradient_sync:
        from trainer.hybrid_parallel import HybridParallel

        hybrid = HybridParallel.create(control_group)
        if hybrid.replicas != 3 or hybrid.mesh.size(1) != 8:
            raise ValueError("Expected three learners with eight local ranks each")
        replica_group = create_replica_group(hybrid.mesh.size(1), hybrid.local_rank)
        if hybrid.local_rank == 0:
            watch_host_memory(available_host_gib)
        if rank == 0:
            print("Verified learner topology: 3 nodes × 8 GPUs", flush=True)
    torch.manual_seed(args.seed)
    run_path = Path("runs") / args.run_name
    train = read_tasks(args.data / ("smoke.jsonl" if args.smoke else "train.jsonl"))
    evaluate = [] if args.smoke or (args.autonomous and not args.shared_gpu_rollout) else read_tasks(args.data / "eval.jsonl")
    if args.fixed_dataset_rounds:
        from infra.fixed_four import evaluate_fixed_four, evaluation_tasks, training_batches

        heldout = evaluation_tasks(args.data)
    elif args.autonomous:
        expected = 480 if args.shared_gpu_rollout else 500
        train_ids = {row["dataset_id"] for row in train}
        evaluation_ids = {row["dataset_id"] for row in evaluate}
        if len(train) != expected or len(train_ids) != expected:
            p.error(f"Autonomous training requires exactly {expected} distinct datasets")
        if args.shared_gpu_rollout and (len(evaluate) != 20 or len(evaluation_ids) != 20 or evaluation_ids & train_ids):
            p.error("Shared GPU evaluation requires 20 distinct datasets held out from training")
        if any("prompt" in row or not row.get("data_paths") for row in train + evaluate):
            p.error("Autonomous training rows must contain data files and no prompt field")
    elif not args.smoke:
        assert len(train) == 450 and len(evaluate) == 50
        assert not ({x["dataset_id"] for x in train} & {x["dataset_id"] for x in evaluate})
    interim_evaluation = evaluate
    if args.interim_eval_size:
        if not 1 <= args.interim_eval_size <= len(evaluate):
            p.error("Interim evaluation must be a subset of the held-out tasks")
        interim_evaluation = random.Random(args.seed).sample(evaluate, args.interim_eval_size)
    if not args.shared_gpu_rollout:
        random.Random(args.seed).shuffle(train)
    if args.smoke:
        train = train[:2]
    first_step_size = args.first_step_groups or args.groups_per_step
    if first_step_size < 1 or args.groups_per_step < 1:
        p.error("Each update must have at least one task group")
    if args.fixed_dataset_rounds:
        batches = training_batches(args, train)
    else:
        batches = [train[:first_step_size]]
        batches.extend(train[start:start+args.groups_per_step]
                       for start in range(first_step_size, len(train), args.groups_per_step))
    policy_version = "base"
    initial_weights = args.base
    baseline_logged = False
    checkpoint = record = None
    history_path = run_path / "metrics.jsonl"
    history = read_tasks(history_path) if (hybrid is None or rank == 0) and history_path.is_file() else []
    if hybrid is not None:
        history = broadcast(history, rank, control_group)
        logged_step = max((row["step"] for row in history if row["phase"] == "train"), default=0)
        checkpoint, record = hybrid.committed_state(
            run_path, control_group, args.resume_step, logged_step, prior_shard_count=args.resume_shard_count,
        )
        args.resume_step = record["step"] if record else 0
        if hybrid.local_rank == 0:
            run_path.mkdir(parents=True, exist_ok=True)
        dist.barrier(group=control_group)
    logged = {(row["step"], row["phase"]) for row in history}
    if args.resume_step:
        if hybrid is None:
            checkpoint, record = latest_checkpoint(run_path)
        if record:
            if record["step"] < args.resume_step:
                p.error("The committed training state is older than the requested fallback checkpoint")
            args.resume_step = record["step"]
            if args.resume_batch_jobs is not None and args.resume_step != requested_resume_step:
                args.resume_batch_jobs = None
            version = f"step-{args.resume_step + args.policy_version_offset:06d}"
            score_path = run_path / f"{version}-train-step-{args.resume_step + 1:06d}-scores.json"
            use_archive = score_path.is_file() if rank == 0 else None
            use_archive = broadcast(use_archive, rank, control_group)
            args.replay_resumed_batch = bool(
                args.replay_resumed_batch and (args.resume_batch_jobs is not None or use_archive))
        if args.resume_step > len(batches) or (not record and args.resume_step == len(batches)):
            p.error("The resume checkpoint is outside the remaining training schedule")
        policy_version = f"step-{args.resume_step + args.policy_version_offset:06d}"
        logged_step = max((step for step, phase in logged if phase == "train"), default=0)
        if record:
            if logged_step not in {args.resume_step - 1, args.resume_step}:
                p.error("Training metrics are out of sequence with the committed checkpoint")
        else:
            if args.remote_rollouts:
                p.error("Remote rollout continuation requires a committed model and optimizer checkpoint")
            initial_weights = Path("checkpoints") / policy_version
            if not weights_complete(initial_weights):
                p.error(f"Checkpoint {policy_version} is incomplete")
            if logged_step != args.resume_step:
                p.error("The last completed update in this run must match --resume-step")
        baseline_logged = (0, "eval") in logged
        if evaluate and not args.shared_gpu_rollout and not (baseline_logged or args.baseline_summary or args.baseline_after_first_update):
            p.error("Resume requires saved baseline metrics or --baseline-after-first-update to score the archived baseline")
    tracker = None
    if rank == 0:
        if not args.resume_step and hybrid is None:
            if args.autonomous and (history or latest_checkpoint(run_path)[1] is not None):
                p.error("An existing autonomous training state requires resume")
            run_path.mkdir(parents=True, exist_ok=args.autonomous)
        tracking_config = {
            "actor": "Qwen3.5-9B", "full_parameter": True, "group_size": 4, "framework": "verl",
            "optimizer_shards": world if hybrid is None else hybrid.mesh.size(1),
            "learner_nodes": 1 if hybrid is None else hybrid.replicas,
            "eval_every": args.eval_every if evaluate else None,
            "train_datasets": len(train), "autonomous_exploration": args.autonomous,
            "heldout_datasets": len(evaluate), "lr": args.learning_rate,
            "rollout_replicas": sum(map(len, ACTORS.values())),
            "missing_pdf_margin": None if args.rule_based_reward else args.missing_margin, "smoke": args.smoke,
            "first_step_groups": first_step_size, "base_eval_parallel": args.baseline_parallel,
            "one_trajectory_per_actor": args.one_trajectory_per_actor,
            "cpu_offload": args.cpu_offload, "first_step_source": args.reuse_first_step_from,
            "mlp_chunk_tokens": args.mlp_chunk_tokens,
            "delta_chunk_tokens": args.delta_chunk_tokens,
            "loss_chunk_tokens": args.loss_chunk_tokens,
            "interim_evaluation_datasets": [
                row["dataset_id"] for row in (heldout if args.fixed_dataset_rounds else interim_evaluation)
            ],
        }
        if args.rule_based_reward:
            from reward.rule_based import RULE_ID, RULE_SHA256

            tracking_config.update(reward_mode="rule_pdf_stats", reward_rule=RULE_ID, reward_rule_sha256=RULE_SHA256)
        if args.shared_gpu_rollout:
            write_text(run_path / "tracking_config.json", json.dumps(tracking_config, indent=2))
            events = run_path / "metrics"
            events.mkdir(exist_ok=True)
            write_text(events / "setup.json", json.dumps({"round": 0, "metrics": {
                "config/train_datasets": len(train), "config/held_out_datasets": len(evaluate),
                "config/trajectories_per_round": 4 * args.groups_per_step,
                "config/eval_every_rounds": args.eval_every}}))
        elif os.environ.get("LAMBDA_ENABLE_WANDB") == "1":
            try:
                import wandb
                tracker = wandb.init(project="dsarena-agentic-grpo", name=args.run_name, config=tracking_config,
                                     settings=wandb.Settings(console="off"))
                tracker.define_metric("policy_step")
                tracker.define_metric("train/*", step_metric="policy_step")
                tracker.define_metric("eval/*", step_metric="policy_step")
                print("wandb", tracker.url, flush=True)
            except Exception as exc:
                print(f"W&B initialization failed; metrics will be recorded locally: {exc}", flush=True)
                tracker = None
        if not args.resume_step and hybrid is None and not args.shared_gpu_rollout:
            activate_policy("base", initial_weights, args.rollout)
    share_gpus = hybrid is not None or local_shared_rollout
    if share_gpus:
        if rank == 0:
            if DESIRED.is_file():
                pause_rollout(args.rollout)
        dist.barrier(group=control_group)
    policy = make_model(initial_weights, args.cpu_offload, args.mlp_chunk_tokens, args.loss_chunk_tokens,
                        mesh=hybrid.mesh["shard"],
                        delta_chunk_tokens=args.delta_chunk_tokens,
                        separate_input_shards=args.separate_input_shards)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, foreach=False, weight_decay=0.0)
    if record:
        if rank == 0:
            print(f"Resuming after {policy_version} with saved model, AdamW and RNG state", flush=True)
        restore_checkpoint(checkpoint, record, policy, optimizer,
                           hybrid.local_rank if hybrid is not None else rank,
                           hybrid.checkpoint_group if hybrid is not None else control_group, device)
    if share_gpus:
        torch.cuda.empty_cache()
        dist.barrier(group=control_group)
        if rank == 0 and not args.resume_step:
            activate_policy("base", initial_weights, args.rollout, local_only=args.shared_gpu_rollout)

    def log(phase, data, step):
        key = (step, phase)
        if rank != 0 or key in logged:
            return
        row = {"step": step, "phase": phase, **data}
        lines = "".join(json.dumps(item, allow_nan=False) + "\n" for item in [*history, row])
        retry_stage("writing training metrics", lambda: write_text(history_path, lines))
        history.append(row)
        logged.add(key)
        if args.shared_gpu_rollout:
            events = run_path / "metrics"
            events.mkdir(exist_ok=True)
            write_text(events / f"{phase}-{step:04d}.json", json.dumps({"round": step,
                       "metrics": {f"{phase}/{k}": v for k, v in data.items()
                                   if v is None or type(v) in (int, float)}}))
        print(phase, step, json.dumps(data), flush=True)
        if tracker is not None:
            try:
                tracker.log({**{f"{phase}/{k}": v for k, v in data.items()}, "policy_step": step})
            except Exception as exc:
                print(f"W&B metric still available locally: {exc}", flush=True)

    baseline_worker = None
    base_evaluation = None
    if evaluate and rank == 0 and not baseline_logged and not args.shared_gpu_rollout:
        if args.baseline_summary:
            metrics = json.loads(args.baseline_summary.read_text())
            if metrics["trajectories"] != 4 * len(interim_evaluation):
                raise ValueError("Baseline metrics do not cover the configured evaluation trajectories")
            log("eval", metrics, 0)
        elif args.resume_step:
            _, metrics = collect(args, interim_evaluation, "base", "eval", False, run_path,
                                 archived_run=args.run_name)
            log("eval", metrics, 0)
        elif args.baseline_parallel:
            eval_options = argparse.Namespace(**vars(args))
            eval_options.parallel_groups = args.baseline_parallel
            baseline_worker = ThreadPoolExecutor(max_workers=1)
            base_evaluation = baseline_worker.submit(collect, eval_options, interim_evaluation, "base", "eval", False, run_path)
        elif not args.baseline_after_first_update:
            _, metrics = collect(args, interim_evaluation, "base", "eval", False, run_path)
            log("eval", metrics, 0)

    def finish_base_eval():
        if (0, "eval") in logged:
            return
        if args.baseline_after_first_update:
            _, metrics = collect(args, interim_evaluation, "base", "eval", False, run_path)
            log("eval", metrics, 0)
        elif base_evaluation is not None:
            try:
                _, metrics = base_evaluation.result()
                log("eval", metrics, 0)
            finally:
                baseline_worker.shutdown()

    total = len(batches)

    def fixed_evaluation(step, version):
        if (step, "eval") in logged:
            return
        print(f"Evaluating {version} on four held-out datasets", flush=True)
        result = evaluate_fixed_four(
            args, version, run_path, collect=collect, json_request=json_request,
        )
        log("eval", result, step)

    if args.fixed_dataset_rounds and rank == 0 and not args.resume_step:
        fixed_evaluation(0, "base")

    def finish_step(step, version, metrics, *, round_started=None):
        export_started = time.perf_counter()
        output = export_checkpoint(policy, version, args.base, args.run_name, rank, control_group, hybrid=hybrid)
        if hybrid is not None:
            torch.cuda.empty_cache()
            dist.barrier(group=control_group)
        if rank != 0:
            return
        if hybrid is not None:
            export_seconds = time.perf_counter() - export_started
            reload_started = time.perf_counter()
            activate_policy(version, output, args.rollout, local_only=True)
            if round_started is not None:
                metrics = {
                    **metrics, "local_export_seconds": export_seconds,
                    "actor_reload_seconds": time.perf_counter() - reload_started,
                    "round_wall_seconds": time.perf_counter() - round_started,
                }
        if step == 1 and evaluate and not args.shared_gpu_rollout:
            finish_base_eval()
        log("train", metrics, step)
        if args.autonomous and not args.rule_based_reward and (run_path / "matched-eval.json").is_file():
            from infra.matched_eval import maybe_evaluate

            try:
                for eval_step, eval_metrics in maybe_evaluate(
                    args, train, history, step, version, output, run_path,
                    collect=collect, activate_policy=activate_policy, json_request=json_request, write_text=write_text,
                ):
                    log("eval", eval_metrics, eval_step)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                print(f"Matched evaluation deferred after training step {step}: {error}", flush=True)
        if hybrid is None:
            activate_policy(version, output, args.rollout, local_only=local_shared_rollout)
        if args.fixed_dataset_rounds and (step == total or step % args.eval_every == 0):
            fixed_evaluation(step, version)
        final_step = step == total
        run_eval = (not (run_path / "skip-final-eval").is_file()
                    if final_step else step % args.eval_every == 0)
        if evaluate and run_eval and (step, "eval") not in logged:
            tasks = evaluate if final_step else interim_evaluation
            opts = args
            if args.shared_gpu_rollout:
                opts = argparse.Namespace(**vars(args))
                opts.matched_eval_sampling_key = f"{args.run_name}-heldout"
            _, eval_metrics = collect(opts, tasks, version, "eval", False, run_path)
            log("eval", eval_metrics, step)

    replay_while_parked = (
        (hybrid is not None or (record and args.shared_gpu_rollout and args.rule_based_reward))
        and args.replay_resumed_batch
        and (args.resume_step, "train") in logged
        and args.resume_step < total
        and (args.resume_step % args.eval_every != 0 or (args.resume_step, 'eval') in logged)
        and not (run_path / "matched-eval.json").is_file()
    )
    if replay_while_parked:
        if rank == 0:
            actor_state = " with actors parked" if share_gpus else ""
            print(f"Replaying archived trajectories from {policy_version}{actor_state}", flush=True)
    elif record:
        finish_step(args.resume_step, policy_version, record["metrics"])
    elif args.resume_step and rank == 0:
        print(f"Resuming after {policy_version} with a fresh optimizer", flush=True)
        activate_policy(policy_version, initial_weights, args.rollout, local_only=args.shared_gpu_rollout)

    for step, batch in enumerate(batches[args.resume_step:], args.resume_step + 1):
        round_started = time.perf_counter()
        if rank == 0:
            archive = args.run_name if args.replay_resumed_batch and step == args.resume_step + 1 else None
            payloads, summary = collect(args, batch, policy_version, f"train-step-{step:06d}", True, run_path,
                                        archived_run=archive, archived_jobs=args.resume_batch_jobs if archive else None)
            if args.fixed_dataset_rounds:
                timing_key = "archive_replay_seconds" if archive else "rollout_and_reward_seconds"
                summary[timing_key] = time.perf_counter() - round_started
            if args.fixed_dataset_rounds or args.shared_gpu_rollout:
                summary["rollout_policy_step"] = step - 1
        else:
            payloads = None
        trajectories = broadcast(payloads, rank, control_group)
        if share_gpus:
            if rank == 0:
                pause_rollout(args.rollout)
            dist.barrier(group=control_group)
        if any(row["advantage"] != 0 for row in trajectories):
            started = time.perf_counter()
            update = apply_update(policy, optimizer, trajectories, rank, world, device,
                                  args.cpu_offload, merge_prefixes=args.merge_prefixes, hybrid=hybrid,
                                  release_cuda_cache=bool(args.delta_chunk_tokens),
                                  microbatch_context_budget=args.microbatch_context_budget,
                                  partial_root=run_path / "partial-three-node",
                                  checkpoint_identity=f"{args.run_name}/{policy_version}/{step}",
                                  partial_group=control_group, replica_group=replica_group,
                                  legacy_root=run_path / "partial-backward" if args.resume_step == 8 and step == 9 else None)
            update["optimizer_updated"] = 1
            if args.merge_prefixes or hybrid is not None:
                update["update_wall_seconds"] = time.perf_counter() - started
        else:
            update = {"optimizer_updated": 0}
            if rank == 0:
                print(f"Step {step}: zero advantage for all trajectories; no optimizer update", flush=True)
        if args.shared_gpu_rollout:
            torch.cuda.empty_cache()
        policy_version = f"{'smoke' if args.smoke else 'step'}-{step + args.policy_version_offset:06d}"
        metrics = {**summary, **update} if rank == 0 else None
        if not args.smoke:
            if rank == 0:
                print(f"Saving training state {policy_version}", flush=True)
            if hybrid is None:
                save_checkpoint(run_path, step, metrics, policy, optimizer, rank, control_group, device)
            else:
                metrics = broadcast(metrics, rank, control_group)
                save_checkpoint(run_path, step, metrics, policy, optimizer,
                                hybrid.local_rank, hybrid.checkpoint_group, device)
                dist.barrier(group=control_group)
        finish_step(step, policy_version, metrics, round_started=round_started)
    if rank == 0:
        done = run_path / "training-complete.json"
        retry_stage("writing completion status",
                    lambda: write_text(done, json.dumps({"step": total, "version": policy_version}) + "\n"))
        if tracker is not None:
            try:
                tracker.finish()
            except Exception as exc:
                print(f"W&B finish failed; run is marked complete locally: {exc}", flush=True)
        print("Finished", flush=True)
    if hybrid is not None:
        dist.destroy_process_group(hybrid.checkpoint_group)
    dist.destroy_process_group(control_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

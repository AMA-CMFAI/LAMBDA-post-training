"""Stage 2. On-policy self-distillation with privileged guidance (review implementation).

Start the independent LAMBDA actor and dispatcher services described in
train_grpo.py. Use the dispatcher's --autonomous-exploration and
--one-trajectory-per-worker modes. Start the snapshot service from this working
directory, with its own run/ and checkpoints/ and no concurrent policy publisher.
Allocate a fresh version range. Use --rollout only with a trusted endpoint.

Input is a private JSONL manifest with one task per line. Required fields are
data_paths (a list of local table paths) and guidance (a vetted expert hint,
without chat markup, private user data or credentials). Build a candidate index
using python -m sdft.candidates and review/attach the hints separately. Only
files go to the student. The teacher sees a hint in its system message. This
runner does not infer expert quality or perform automatic reward gating.

torchrun --standalone --nproc-per-node=8 train_sdft.py --model /path/to/sft-export \
    --tasks /path/to/tasks.jsonl --output /path/to/new-run --lr "$LR" \
    --rollout "$LAMBDA_ROLLOUT_URL" --version-offset 200000 --tasks-per-step 2

Each step collects fresh student trajectories, uses every captured assistant
token, including tool calls, and exports the updated student. Budget disk for
one full HF export per step and the private token batches. No action truncation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import secrets

import torch

from trainer.shared_prefix import plan_prefix_segments
from training import Example, Runtime, add_common


def build_example(segment, guidance_ids, insert_at, limit, vocab_size, vision_ids=()):
    """Insert guidance before any target. Both branches condition on the same actions."""
    ids = segment.input_ids
    loc = segment.action_positions
    if not loc or not guidance_ids or not 0 < insert_at <= min(loc):
        raise ValueError("Guidance insertion would cross the action boundary")
    if len(ids) + len(guidance_ids) > limit:
        raise ValueError(
            "Context too long. Shorten the expert hint or review this task offline."
        )
    teacher_ids = ids[:insert_at] + guidance_ids + ids[insert_at:]
    if any(
        type(v) is not int or not 0 <= v < vocab_size or v in vision_ids
        for v in teacher_ids
    ):
        raise ValueError(
            "Invalid or unsupported multimodal token in a text-only trajectory"
        )
    if [ids[i + 1] for i in loc] != segment.action_ids:
        raise ValueError("The captured actions are not aligned with their prefixes")
    idx = torch.tensor(loc, dtype=torch.long)
    return Example(
        torch.tensor(ids),
        idx,
        torch.tensor(segment.action_ids),
        torch.ones(len(loc)),
        torch.tensor(teacher_ids),
        idx + len(guidance_ids),
    )


def validate_episode(reply, version, repeat):
    episodes = reply.get("episodes", [])
    if reply.get("policy_version") != version or len(episodes) != 1:
        raise ValueError("Invalid dispatcher response or stale policy")
    episode = episodes[0]
    if (
        episode.get("policy_version") != version
        or episode.get("repeat") != repeat
        or not episode.get("trainable")
        or episode.get("capture_errors")
        or not episode.get("turns")
    ):
        raise ValueError("Policy mismatch or incomplete student trace")
    return episode["turns"]


def tokenize_guidance(tokenizer, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Each task requires a nonempty reviewed hint")
    ids = tokenizer.encode(
        "\nExpert guidance for this analysis:\n" + text.strip() + "\n",
        add_special_tokens=False,
    )
    if set(tokenizer.all_special_ids).intersection(ids):
        raise ValueError("Chat markup is forbidden in guidance")
    return ids


def collect(args, model_dir, version, tasks, tokenizer, config, batch_path):
    # Local imports also allow offline CPU tests without the cluster runtime.
    from train_grpo import activate_policy, file_payload, rollout_request
    from infra.cluster import DESIRED

    snapshot = Path("checkpoints") / version
    if DESIRED.exists() and json.loads(DESIRED.read_text())["version"] == version:
        raise ValueError("Version already published. Allocate a fresh version range.")
    snapshot.parent.mkdir(exist_ok=True)
    snapshot.symlink_to(model_dir.resolve(strict=True), target_is_directory=True)
    activate_policy(version, snapshot, args.rollout)
    run_id = secrets.token_hex(12)
    start = tokenizer.encode("<|im_start|>system\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    vision = {
        getattr(config, key, None) for key in ("image_token_id", "video_token_id")
    }
    text_config = config.text_config
    limit = min(args.max_context, text_config.max_position_embeddings)

    def sample(job):
        idx, task, repeat = job
        hint = tokenize_guidance(tokenizer, task["guidance"])
        request = dict(
            id=f"sdft-{run_id}-{idx}-{repeat}",
            sampling_id=f"sdft-{run_id}-{idx}",
            group_size=4,
            seed=args.seed + idx * 17,
            policy_version=version,
            files=file_payload(task["data_paths"]),
            repeats=[repeat],
        )
        reply = rollout_request(args.rollout, request, True)
        turns = validate_episode(reply, version, repeat)
        result = []
        for seg in plan_prefix_segments(turns, merge=True):
            if seg.input_ids[: len(start)] != start:
                raise ValueError("Unrecognized system-message template")
            at = seg.input_ids.index(end, len(start))
            result.append(
                build_example(seg, hint, at, limit, text_config.vocab_size, vision)
            )
        return result

    jobs = [(i, t, r) for i, t in enumerate(tasks) for r in range(args.samples)]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        examples = [x for seq in pool.map(sample, jobs) for x in seq]
    count = sum(len(ex.labels) for ex in examples)
    if not count:
        raise ValueError("No supervised action tokens")
    # Longest first. Store one private shard per worker, consumed once for this version.
    world = args.world
    work = [[] for _ in range(world)]
    costs = [0] * world
    for ex in sorted(examples, key=lambda ex: len(ex.teacher_ids), reverse=True):
        rank = costs.index(min(costs))
        ex.weights.div_(count)
        work[rank].append(vars(ex))
        costs[rank] += len(ex.teacher_ids) ** 2 + len(ex.ids) ** 2
    batch_path.mkdir()
    for rank, rows in enumerate(work):
        torch.save(
            dict(version=version, rows=rows, count=count), batch_path / f"{rank}.pt"
        )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common(p)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--rollout", required=True, help="Trusted dispatcher URL")
    p.add_argument("--version-offset", type=int, required=True)
    p.add_argument("--tasks-per-step", type=int, default=1)
    p.add_argument("--samples", type=int, choices=range(1, 5), default=4)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--max-context", type=int, default=262144)
    p.add_argument("--direction", choices=["forward", "reverse"], default="forward")
    p.add_argument("--ema", type=float, default=0.99)
    p.add_argument("--temperature", type=float, default=1.0)
    args = p.parse_args()
    if (
        not 0 <= args.ema <= 1
        or not 0 < args.temperature < math.inf
        or min(
            args.tasks_per_step, args.parallel, args.max_context, args.version_offset
        )
        < 1
    ):
        p.error("Invalid EMA, temperature, version range or batch size")
    tasks = [
        json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()
    ]
    if (
        not tasks
        or args.version_offset + math.ceil(len(tasks) / args.tasks_per_step) > 999999
    ):
        p.error("Provide tasks and a valid policy version range")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    for task in tasks:
        if (
            not isinstance(task["data_paths"], list)
            or not task["data_paths"]
            or "prompt" in task
        ):
            raise ValueError("Expected autonomous tasks with data_paths and no prompt")
        tokenize_guidance(tokenizer, task["guidance"])
    run = Runtime(args, distill=True)
    args.world = run.world
    current = args.model
    try:
        for step, i in enumerate(range(0, len(tasks), args.tasks_per_step), 1):
            group = tasks[i : i + args.tasks_per_step]
            version = f"step-{args.version_offset+step:06d}"
            path = args.output / ("rollout-" + version)
            if run.rank == 0:
                collect(
                    args,
                    current,
                    version,
                    group,
                    tokenizer,
                    run.net.student.config,
                    path,
                )
            run.barrier()
            data = torch.load(
                path / f"{run.rank}.pt", weights_only=True, map_location="cpu"
            )
            if data["version"] != version:
                raise RuntimeError("Policy version mismatch")
            rows = [Example(**r) for r in data["rows"]]
            count = run.reduce(
                torch.tensor(sum(len(r.labels) for r in rows), device=run.device)
            ).item()
            if data["count"] != count:
                raise RuntimeError("Global action count mismatch")
            run.step(
                rows,
                args.lr,
                step,
                policy=version,
                direction=args.direction,
                supervised_tokens=count,
                trajectories=args.samples * len(group),
            )
            current = run.export(step)
    finally:
        run.close()


if __name__ == "__main__":
    main()

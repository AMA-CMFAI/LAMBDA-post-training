"""Atomically save the sharded policy and AdamW states needed to resume GRPO."""

import json
import os
import shutil

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_model_state_dict


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_text(path, value):
    staged = path.with_name(f".{path.name}.partial")
    with staged.open("w") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    staged.replace(path)
    sync_directory(path.parent)


def complete_checkpoints(run_path):
    return sorted(
        path for path in (run_path / "restart").glob("step-[0-9][0-9][0-9][0-9][0-9][0-9]")
        if (path / "commit.json").is_file()
    )


def latest_checkpoint(run_path):
    checkpoints = complete_checkpoints(run_path)
    if not checkpoints:
        return None, None
    path = checkpoints[-1]
    record = json.loads((path / "commit.json").read_text())
    if path.name != f"step-{record['step']:06d}" or not (path / ".metadata").is_file():
        raise ValueError(f"Invalid committed training state in {path}")
    return path, record


def save_checkpoint(run_path, step, metrics, policy, optimizer, rank, group, device):
    parent = run_path / "restart"
    output = parent / f"step-{step:06d}"
    staged = parent / f".{output.name}.partial"
    if rank == 0:
        parent.mkdir(exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        if staged.exists():
            shutil.rmtree(staged)
        staged.mkdir()
    dist.barrier(group=group)

    has_optimizer = bool(optimizer.state)
    model_state, optimizer_state = get_state_dict(policy, optimizer if has_optimizer else ())
    state = {"model": model_state}
    if has_optimizer:
        state["optimizer"] = optimizer_state
    dcp.save(state, checkpoint_id=staged, process_group=group)

    rng = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(device)
    with (staged / f"rng-{rank}.pt").open("wb") as stream:
        torch.save(rng, stream)
        stream.flush()
        os.fsync(stream.fileno())
    dist.barrier(group=group)
    if rank == 0:
        record = {
            "step": step,
            "world_size": dist.get_world_size(group),
            "metrics": metrics,
            "optimizer_parameters": sorted(optimizer_state["state"]) if has_optimizer else [],
        }
        write_text(staged / "commit.json", json.dumps(record, allow_nan=False) + "\n")
        staged.replace(output)
        sync_directory(parent)
        for old in complete_checkpoints(run_path)[:-2]:
            try:
                shutil.rmtree(old)
            except OSError as exc:
                print(f"Could not prune old training state {old}: {exc}", flush=True)
    dist.barrier(group=group)


def restore_checkpoint(path, record, policy, optimizer, rank, group, device):
    saved_world_size = record["world_size"]
    world_size = dist.get_world_size(group)
    saved_names = set(record["optimizer_parameters"])
    # AdamW only creates slots for parameters that received gradients. In
    # particular, the text-only actor leaves its vision parameters untouched.
    if saved_names:
        parameters = dict(policy.named_parameters())
        for name in saved_names:
            param = parameters[name]
            optimizer.state[param] = {
                "step": torch.zeros((), dtype=torch.float32),
                "exp_avg": torch.empty_like(param),
                "exp_avg_sq": torch.empty_like(param),
            }
    model_state, optimizer_state = get_state_dict(policy, optimizer if saved_names else ())
    state = {"model": model_state}
    if saved_names:
        if set(optimizer_state["state"]) != saved_names:
            raise ValueError("AdamW parameters in the training state differ from the current model")
        expected_group_names = [list(group["params"]) for group in optimizer_state["param_groups"]]
        state["optimizer"] = optimizer_state
    dcp.load(state, checkpoint_id=path, process_group=group)
    set_model_state_dict(policy, state["model"])
    if saved_names:
        saved_optimizer = state["optimizer"]
        current_groups = optimizer.state_dict()["param_groups"]
        restored = {"state": {}, "param_groups": []}
        # PyTorch 2.6's set_optimizer_state_dict expects a slot for every
        # parameter. Restore the saved sparse slots with the native loader.
        for saved, names, current in zip(saved_optimizer["param_groups"], expected_group_names,
                                         current_groups, strict=True):
            if saved["params"] != names:
                raise ValueError("AdamW parameter order differs from the saved checkpoint")
            for name, index in zip(names, current["params"], strict=True):
                if name in saved_names:
                    restored["state"][index] = saved_optimizer["state"][name]
            restored["param_groups"].append({**saved, "params": current["params"]})
        optimizer.load_state_dict(restored)
    if rank < saved_world_size:
        rng = torch.load(path / f"rng-{rank}.pt", weights_only=True, map_location="cpu")
        torch.set_rng_state(rng["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], device)
    else:
        # DCP reshards model and optimizer tensors. A new rank has no saved RNG stream.
        seed = (torch.initial_seed() + rank) % (2**64)
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        if device.type == "cuda":
            generator = torch.Generator(device=device).manual_seed(seed)
            torch.cuda.set_rng_state(generator.get_state(), device)
    if rank == 0 and world_size != saved_world_size:
        print(f"Restored distributed training state from {saved_world_size} to {world_size} ranks", flush=True)

"""Commit and restore local gradient shards within an unfinished GRPO update."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from uuid import uuid4

import torch
import torch.distributed as dist

from .recovery import sync_directory, write_text

try:
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor


LATEST = "latest.json"
GENERATION = re.compile(r"generation-[0-9a-f]{32}\Z")
STAGE = re.compile(r"\.generation-[0-9a-f]{32}\.partial\Z")
ZERO_PROGRESS = (0, 0.0, 0.0, 0)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def local_tensor(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def distributed_gradient(tensor, parameter):
    if tensor.device.type == parameter.device_mesh.device_type:
        return DTensor.from_local(tensor, parameter.device_mesh, parameter.placements, run_check=False,
                                  shape=parameter.shape, stride=parameter.stride())
    # from_local would move a CPU-offloaded tensor to the CUDA mesh's device type.
    return DTensor(tensor, parameter._spec, requires_grad=False)


def layout_digest(parameters):
    layout = []
    for name, param in parameters.items():
        mesh = None
        if isinstance(param, DTensor):
            mesh = (param.device_mesh.device_type, param.device_mesh.mesh.tolist(), tuple(map(str, param.placements)))
        layout.append((name, tuple(param.shape), tuple(param.stride()), tuple(local_tensor(param).shape), str(param.dtype), mesh))
    return digest(layout)


def progress(completed, objective, total_drift, compared):
    if (type(completed) is not int or completed < 1 or type(compared) is not int or compared < 0
            or not math.isfinite(objective) or not math.isfinite(total_drift) or total_drift < 0):
        raise ValueError("Invalid partial backward progress")
    return completed, float(objective), float(total_drift), compared


class HashWriter:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def write(self, data):
        result = self.stream.write(data)
        self.hash.update(data)
        return result

    def flush(self):
        self.stream.flush()


def file_sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b""):
            value.update(block)
    return value.hexdigest()


def read_latest(root):
    try:
        return json.loads((root / LATEST).read_text())
    except FileNotFoundError:
        return None


def load_partial(root, policy, rank, world, key, device, *, receipt=None):
    """Read a coherent generation, or return zeros if it belongs to another update."""
    root = Path(root)
    receipt = read_latest(root) if receipt is None else receipt
    if receipt is None or receipt.get("key") != digest(key):
        return ZERO_PROGRESS
    generation = receipt.get("generation", "")
    files = receipt.get("files", ())
    if (receipt.get("schema") != 1 or not GENERATION.fullmatch(generation)
            or receipt.get("world") != world or len(files) != world or not 0 <= rank < world):
        raise ValueError("Invalid partial backward checkpoint manifest")
    for index, entry in enumerate(files):
        path = root / generation / f"rank-{index:03d}.pt"
        if entry.get("rank") != index or path.stat().st_size != entry["bytes"]:
            raise ValueError("Incomplete partial backward gradient shards")

    parameters = dict(policy.named_parameters())
    path = root / generation / f"rank-{rank:03d}.pt"
    if file_sha256(path) != files[rank]["sha256"]:
        raise ValueError("Partial backward gradient shard checksum mismatch")
    saved = torch.load(os.fspath(path), weights_only=True, mmap=True, map_location="cpu")
    if (saved["rank"] != rank or saved["key"] != receipt["key"] or saved["world"] != world
            or saved["layout"] != layout_digest(parameters)):
        raise ValueError("Partial backward gradient shard does not match current FSDP layout")
    resumed = progress(*saved["progress"])
    if resumed[0] != receipt["completed"]:
        raise ValueError("Partial backward progress does not match the committed generation")

    device = torch.device(device)
    rng_names = ("cpu_rng", "cuda_rng") if device.type == "cuda" else ("cpu_rng",)
    for name in rng_names:
        rng = saved[name]
        if not isinstance(rng, torch.Tensor) or rng.layout != torch.strided or rng.dtype != torch.uint8 or rng.ndim != 1:
            raise ValueError("Invalid partial backward RNG state")

    gradients = {}
    for name, tensor in saved["gradients"].items():
        param = parameters[name]
        local = local_tensor(param)
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.shape != local.shape or tensor.dtype != local.dtype:
            raise ValueError(f"Invalid partial backward gradient for {name}")
        tensor = tensor.to(local.device)
        gradients[name] = distributed_gradient(tensor, param) if isinstance(param, DTensor) else tensor
    torch.set_rng_state(saved["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
    for name, param in parameters.items():
        param.grad = gradients.get(name)
    return resumed


def share(value, world, group):
    if world != 1:
        message = [value]
        source = dist.get_global_rank(group, 0) if group is not None else 0
        dist.broadcast_object_list(message, src=source, group=group)
        return message[0]
    return value


def save_partial(root, policy, rank, world, key, completed, objective, total_drift, compared, device,
                 group=None, *, retain_previous=False):
    """Persist a partial update only after every rank's local shard is durable."""
    if not 0 <= rank < world:
        raise ValueError("Partial backward shard rank is outside the learner world")
    root, device = Path(root), torch.device(device)
    identity = digest(key)
    generation = share(f"generation-{uuid4().hex}" if rank == 0 else None, world, group)
    stage = root / f".{generation}.partial"
    name = f"rank-{rank:03d}.pt"
    completed_path = stage / name

    try:
        counters = progress(completed, objective, total_drift, compared)
        parameters = dict(policy.named_parameters())
        state = {"rank": rank, "world": world, "key": identity, "layout": layout_digest(parameters),
                 "progress": counters, "cpu_rng": torch.get_rng_state(),
                 "gradients": {name: local_tensor(param.grad).detach().cpu()
                               for name, param in parameters.items() if param.grad is not None}}
        if device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(device)
        stage.mkdir(parents=True, exist_ok=True)
        temporary = stage / f".{name}.partial"
        with temporary.open("xb") as stream:
            writer = HashWriter(stream)
            torch.save(state, writer)
            writer.flush()
            os.fsync(stream.fileno())
        temporary.replace(completed_path)
        result = {"rank": rank, "completed": completed, "key": identity,
                  "bytes": completed_path.stat().st_size, "sha256": writer.hash.hexdigest()}
        del state
    except Exception as error:
        result = {"rank": rank, "error": f"{type(error).__name__}: {error}"}

    results = [result] if world == 1 else [None] * world
    if world != 1:
        dist.all_gather_object(results, result, group=group)
    failure = None
    if rank == 0:
        try:
            if any(item.get("rank") != index or item.get("completed") != completed or item.get("key") != identity
                   for index, item in enumerate(results)):
                raise ValueError(f"Incomplete or mismatched partial backward save: {results}")
            sync_directory(stage)
            stage.replace(root / generation)
            sync_directory(root)
            receipt = {"schema": 1, "key": identity, "world": world, "completed": completed,
                       "generation": generation, "files": results}
            keep = {generation}
            previous = read_latest(root) if retain_previous else None
            if previous and GENERATION.fullmatch(previous.get("generation", "")):
                keep.add(previous["generation"])
                write_text(root / "previous.json", json.dumps(previous, allow_nan=False) + "\n")
            write_text(root / LATEST, json.dumps(receipt, allow_nan=False) + "\n")
            # The root is dedicated to one learner. Remove prior attempts only after publishing.
            for old in root.iterdir():
                if (old.name not in keep and (GENERATION.fullmatch(old.name) or STAGE.fullmatch(old.name))
                        and not old.is_symlink() and old.is_dir()):
                    shutil.rmtree(old, ignore_errors=True)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
    failure = share(failure, world, group)
    if failure is not None:
        raise RuntimeError(failure)

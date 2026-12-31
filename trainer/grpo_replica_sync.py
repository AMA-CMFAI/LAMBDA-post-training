"""Sum corresponding CPU gradient shards across independent local FSDP groups."""

from collections import defaultdict
from datetime import timedelta

import torch
import torch.distributed as dist

from .grpo_partial_backward import DTensor, digest, distributed_gradient, local_tensor


def create_replica_group(local_world: int, local_rank: int):
    """Create all Gloo columns in the same order, returning the caller's column."""
    world, rank = dist.get_world_size(), dist.get_rank()
    if (local_world < 1 or world % local_world or world < 2 * local_world
            or local_rank != rank % local_world):
        raise ValueError("Replica sync requires equally sized, contiguous learner nodes")
    replica_group = None
    for column in range(local_world):
        ranks = list(range(column, world, local_world))
        group = dist.new_group(ranks=ranks, backend="gloo", timeout=timedelta(hours=3))
        if column == local_rank:
            replica_group = group
    if dist.get_world_size(replica_group) != world // local_world:
        raise ValueError("Unexpected learner replica column size")
    return replica_group


def inspect_gradients(policy):
    entries, layout = [], []
    for name, parameter in sorted(policy.named_parameters(), key=lambda item: item[0]):
        local = local_tensor(parameter)
        gradient = parameter.grad
        distributed = isinstance(parameter, DTensor)
        placement = None
        if distributed:
            placement = (tuple(parameter.device_mesh.shape), parameter.device_mesh.get_coordinate(),
                         tuple(map(str, parameter.placements)))
        layout.append((name, tuple(parameter.shape), tuple(local.shape), str(local.dtype), placement))
        if local.device.type != "cpu" or local.layout != torch.strided:
            raise ValueError(f"Expected a dense CPU parameter shard for {name}")
        if gradient is not None:
            if isinstance(gradient, DTensor) != distributed or (distributed and (
                    gradient.placements != parameter.placements or gradient.device_mesh != parameter.device_mesh)):
                raise ValueError(f"Gradient distribution differs from the parameter for {name}")
            gradient = local_tensor(gradient)
            if (gradient.device.type != "cpu" or gradient.layout != torch.strided
                    or gradient.dtype != local.dtype or gradient.shape != local.shape or not gradient.is_contiguous()):
                raise ValueError(f"Expected a matching contiguous CPU gradient shard for {name}")
        entries.append((parameter, local, gradient))
    return entries, layout


def reduce_buckets(group, entries, buffer_bytes):
    elements = min(sum(destination.numel() for destination, _ in entries), buffer_bytes // entries[0][0].element_size())
    if elements == 0:
        return
    buffer = torch.empty(elements, dtype=entries[0][0].dtype, device="cpu")
    used = 0
    outputs = []

    def flush():
        dist.all_reduce(buffer[:used], op=dist.ReduceOp.SUM, group=group)
        for destination, start in outputs:
            destination.copy_(buffer[start:start + destination.numel()])

    for destination, present in entries:
        offset = 0
        while offset < destination.numel():
            size = min(elements - used, destination.numel() - offset)
            target = destination[offset:offset + size]
            part = buffer[used:used + size]
            if present:
                part.copy_(target)
            else:
                part.zero_()
            outputs.append((target, used))
            offset += size
            used += size
            if used == elements:
                flush()
                used = 0
                outputs.clear()
    if used:
        flush()


@torch.no_grad()
def sum_replica_gradients(policy, group, *, buffer_bytes=64 << 20):
    """SUM dense CPU shards in-place after all ranks have accumulated local gradients."""
    if dist.get_backend(group) != "gloo":
        raise ValueError("Replica gradient SUM requires a Gloo group for CPU tensors")
    try:
        if type(buffer_bytes) is not int or buffer_bytes < 1:
            raise ValueError("Replica gradient buffer must be a positive byte count")
        entries, layout = inspect_gradients(policy)
        local = {"layout": digest((buffer_bytes, layout)),
                 "present": [gradient is not None for _, _, gradient in entries]}
    except Exception as error:
        local = {"error": f"{type(error).__name__}: {error}"}
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, local, group=group)
    if errors := [report["error"] for report in reports if "error" in report]:
        raise ValueError(f"Invalid replica gradient shards: {'; '.join(errors)}")
    if any(report["layout"] != local["layout"] for report in reports):
        raise ValueError("Replica parameter names, shard layouts, or buffer sizes differ")

    active = [any(shard) for shard in zip(*(report["present"] for report in reports), strict=True)]
    by_dtype = defaultdict(list)
    for (parameter, local_parameter, gradient), needed in zip(entries, active, strict=True):
        if not needed:
            continue
        if buffer_bytes < local_parameter.element_size():
            raise ValueError("Replica gradient buffer is smaller than an active tensor element")
        present = gradient is not None
        if not present:
            gradient = torch.empty_like(local_parameter, memory_format=torch.contiguous_format)
            parameter.grad = distributed_gradient(gradient, parameter) if isinstance(parameter, DTensor) else gradient
        by_dtype[gradient.dtype].append((gradient.view(-1), present))
    for gradients in by_dtype.values():
        reduce_buckets(group, gradients, buffer_bytes)

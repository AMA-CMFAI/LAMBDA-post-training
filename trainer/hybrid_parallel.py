"""Keep parameter shards and checkpoint writes local to each learner node."""

from dataclasses import dataclass
from datetime import timedelta
import json
import os
import socket
import time

import torch
import torch.distributed as dist
from torch.distributed._state_dict_utils import _gather_state_dict
from torch.distributed.checkpoint.state_dict import get_model_state_dict
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from trainer.recovery import complete_checkpoints, sync_directory


def _patch_dcp_subgroup_ranks():
    # PyTorch 2.6 and 2.7 use a group-local coordinator as the global
    # object-collective source. On 2.8+ DCP translates this itself.
    if tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 8):
        return
    from torch.distributed.checkpoint.utils import _DistWrapper

    init = _DistWrapper.__init__

    def set_coordinator(wrapper, group, use_dist, coordinator_rank):
        init(wrapper, group, use_dist, coordinator_rank)
        if use_dist and group is not None:
            wrapper.coordinator_rank = dist.get_global_rank(group, coordinator_rank)

    _DistWrapper.__init__ = set_coordinator


@dataclass(frozen=True)
class HybridParallel:
    mesh: DeviceMesh
    checkpoint_group: dist.ProcessGroup
    local_rank: int
    replicas: int

    @classmethod
    def create(cls, control_group):
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_world = int(os.environ["LOCAL_WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        replicas, remainder = divmod(world, local_world)
        if replicas < 2 or remainder or local_rank != rank % local_world:
            raise ValueError("Hybrid gradient sync needs equally sized torchrun nodes")
        hosts = [None] * world
        dist.all_gather_object(hosts, socket.gethostname(), group=control_group)
        leaders = hosts[::local_world]
        if len(set(leaders)) != replicas or hosts != [
            host for host in leaders for _ in range(local_world)
        ]:
            raise ValueError("Hybrid gradient sync needs one contiguous rank block per node")
        mesh = init_device_mesh(
            "cuda", (replicas, local_world), mesh_dim_names=("replicate", "shard"),
        )
        for leader in range(0, world, local_world):
            ranks = list(range(leader, leader + local_world))
            group = dist.new_group(ranks, backend="gloo", timeout=timedelta(hours=24))
            if rank in ranks:
                checkpoint_group = group
        _patch_dcp_subgroup_ranks()
        return cls(mesh, checkpoint_group, local_rank, replicas)

    def local_export_exists(self, path):
        value = [path.exists() if self.local_rank == 0 else None]
        leader = dist.get_global_rank(self.checkpoint_group, 0)
        dist.broadcast_object_list(value, src=leader, group=self.checkpoint_group)
        return value[0]

    def gather_model_state(self, model):
        # Replication is already synchronized; the DTensor gather only
        # changes the shard dimension and stays on this node.
        return _gather_state_dict(
            get_model_state_dict(model), pg=self.mesh["shard"].get_group(),
            ranks_only=(0,), cpu_offload=True,
        )

    def committed_state(self, run_path, control_group, minimum_step, logged_step, *, prior_shard_count=None):
        allowed_shard_counts = {self.mesh.size(1)}
        if prior_shard_count is not None:
            allowed_shard_counts.add(prior_shard_count)
        local_states, failure = {}, None
        if self.local_rank == 0:
            try:
                for directory in complete_checkpoints(run_path):
                    record = json.loads((directory / "commit.json").read_text())
                    if (directory.name != f"step-{record['step']:06d}"
                            or not (directory / ".metadata").is_file()
                            or record["world_size"] not in allowed_shard_counts):
                        raise ValueError(f"Invalid local checkpoint {directory}")
                    local_states[record["step"]] = record
            except (OSError, ValueError, KeyError, TypeError) as error:
                failure = str(error)
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(
            reports, (local_states, failure) if self.local_rank == 0 else None,
            group=control_group,
        )
        leaders = reports[::self.mesh.size(1)]
        if errors := [error for _, error in leaders if error]:
            raise ValueError("Hybrid checkpoint validation failed: " + "; ".join(errors))
        all_states = [states for states, _ in leaders]
        common = set.intersection(*(set(states) for states in all_states))
        step = max(common, default=0)
        if step < max(minimum_step, logged_step):
            raise ValueError(f"No common hybrid checkpoint for required step {max(minimum_step, logged_step)}")
        record = all_states[0].get(step)
        if any(states.get(step) != record for states in all_states):
            raise ValueError(f"Learners disagree about the committed metrics at step {step}")

        # A crash can leave one node ahead of the common commit. Preserve
        # that state while allowing the interrupted step to be written again.
        for newer in sorted(local_states):
            if newer <= step:
                continue
            path = run_path / "restart" / f"step-{newer:06d}"
            path.rename(path.with_name(f".interrupted-{path.name}-{time.time_ns()}"))
            sync_directory(path.parent)
        dist.barrier(group=control_group)
        if record is None:
            return None, None
        return run_path / "restart" / f"step-{step:06d}", record

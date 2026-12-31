"""Coordinate exact mid-update recovery across node-local FSDP learners."""

import json
import os
import threading
import time

import torch.distributed as dist

from trainer.grpo_partial_backward import digest, load_partial, save_partial


def watch_host_memory(available, *, reserve_gib=150):
    def monitor():
        while True:
            value = available()
            if value < reserve_gib:
                print(f"GRPO host memory guard stopping this worker with {value:.1f} GiB available", flush=True)
                # The distributed launcher will tear down this attempt on all nodes.
                os._exit(86)
            time.sleep(5)

    threading.Thread(target=monitor, name="grpo-host-memory", daemon=True).start()


def recoverable_receipts(root, key):
    result = {}
    for name in ("previous.json", "latest.json"):
        try:
            record = json.loads((root / name).read_text())
        except FileNotFoundError:
            continue
        if record.get("key") == digest(key):
            result[record["completed"]] = record
    return result


def load_common_progress(root, policy, hybrid, key, device, control_group):
    local = recoverable_receipts(root, key)
    counts = [None] * dist.get_world_size(control_group)
    dist.all_gather_object(counts, sorted(local), group=control_group)
    common = set.intersection(*(set(value) for value in counts))
    if not common:
        if all(counts):
            raise RuntimeError("GRPO nodes have no common saved backward progress")
        return 0, 0.0, 0.0, 0
    receipt = local[max(common)]
    return load_partial(root, policy, hybrid.local_rank, hybrid.mesh.size(1), key, device, receipt=receipt)


def save_common_progress(root, policy, hybrid, key, completed, objective, drift, compared, device, control_group):
    save_partial(root, policy, hybrid.local_rank, hybrid.mesh.size(1), key, completed, objective, drift,
                 compared, device, group=hybrid.checkpoint_group, retain_previous=True)
    dist.barrier(group=control_group)


def combine_node_batches(records, local_world, replicas, budget, pack, tokens):
    if not records:
        return [], []
    packed, totals = pack(records, local_world, budget)
    shortest = min(records, key=tokens)
    dummy = (shortest[0], 0.0, 0.0)
    for _ in range(-len(totals) % replicas):
        packed.extend([dummy] * local_world)
        totals.append(tokens(dummy) * local_world)
    return packed, [totals[i:i + replicas] for i in range(0, len(totals), replicas)]


def choose_legacy_prefix(root, key, packed, local_world, rank, control_group):
    result = [None]
    if rank == 0:
        try:
            record = json.loads((root / "latest.json").read_text())
            if (record["key"] != digest(key) or record["world"] != local_world
                    or not 1 <= record["completed"] <= len(packed) // local_world):
                raise ValueError("Single-node partial checkpoint does not match the replayed records")
            result[0] = (record, None)
        except (OSError, KeyError, TypeError, ValueError) as error:
            result[0] = (None, str(error))
    dist.broadcast_object_list(result, src=0, group=control_group)
    receipt, failure = result[0]
    if failure:
        raise RuntimeError(f"Cannot convert the saved single-node gradients: {failure}")
    return receipt, {id(record) for record in packed[:receipt["completed"] * local_world] if record[2]}

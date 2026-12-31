"""Read-only task grouping audit. Run from export root or supply the root as argv[1].

Uses only the manifest and report_pairs prompt metadata. Never prints source names,
text, individual identifiers, hashes or credentials. No model, GPU or output files.
"""

import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).digest()


def rows(root):
    records = {}
    with (root / "manifests/agent_trajectories.jsonl").open("rb") as lines:
        for m in map(json.loads, lines):
            tid = m["trajectory_id"]
            if tid in records or not m["inputs"]:
                raise ValueError("Duplicate trajectory or empty inputs")
            records[tid] = m
    with gzip.open(root / "sft/report_pairs.jsonl.gz", "rb") as lines:
        for p in map(json.loads, lines):
            m = records.pop(p["trajectory_id"], None)
            if m is None or p["model"] != m["model"]:
                raise ValueError("Unmatched or repeated trajectory")
            msg = p["prompt_messages"]
            user = [s["content"] for s in msg if s["role"] == "user"]
            if not user or not all(isinstance(text, str) for text in user):
                raise ValueError("Unexpected user message format")
            inputs = tuple(sorted(obj["sha256"] for obj in m["inputs"]))
            if inputs != tuple(sorted(obj["sha256"] for obj in p["inputs"])):
                raise ValueError("Source object mismatch")
            yield dict(
                tid=m["trajectory_id"],
                inputs=inputs,
                model=m["model"],
                conv=m["conversation_id"],
                arena=(m.get("dsarena") or {}).get("eval_id"),
                direct=(
                    m["source_origin"] == "input_files"
                    and [s["role"] for s in msg] == ["system", "user"]
                ),
                auto="autonomous exploration mode" in user[0][:32].lower(),
                goal=signature(user),
                full=signature(msg),
            )
    if records:
        raise ValueError("Manifest rows without report pairs")


def summarize(data, keys):
    groups = defaultdict(list)
    for r in data:
        groups[tuple(r[key] for key in keys)].append(r["model"])
    many = [v for v in groups.values() if len(set(v)) >= 2]
    families = [{model.split("-")[0] for model in v} for v in many]
    return {
        "rows": len(data),
        "groups": len(groups),
        "multi_model_groups": len(many),
        "multi_model_rows": sum(map(len, many)),
        "model_counts_per_multi_group": dict(
            sorted(Counter(len(set(v)) for v in many).items())
        ),
        "at_least_3_models": sum(len(set(v)) >= 3 for v in many),
        "at_least_2_families": sum(len(v) >= 2 for v in families),
        "at_least_3_families": sum(len(v) >= 3 for v in families),
        "claude_gpt_gemini_groups": sum(
            {"claude", "gpt", "gemini"} <= v for v in families
        ),
    }


def components(data):
    # Link before any filtering. Single shared attachments suffice for a leakage edge.
    parent = list(range(len(data)))
    seen = {}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, r in enumerate(data):
        tags = [("source", sha) for sha in r["inputs"]]
        tags.extend(
            (k, r[k]) for k in ("conv", "arena") if r[k] is not None and r[k] != ""
        )
        for tag in tags:
            parent[find(i)] = find(seen.setdefault(tag, i))
    return [find(i) for i in range(len(data))]


def audit(root):
    data = list(rows(root))
    comp = components(data)
    sizes = Counter(comp)
    direct = [r for r in data if r["direct"]]
    auto = [r for r in direct if r["auto"]]
    arena = [r for r in data if r["arena"]]
    match = ("inputs", "goal")
    return {
        "all_rows": len(data),
        "distinct_source_sets": len({frozenset(r["inputs"]) for r in data}),
        "distinct_conversations": len({r["conv"] for r in data}),
        "distinct_arena_evals": len({r["arena"] for r in arena}),
        "components": len(sizes),
        "largest_components": sorted(sizes.values(), reverse=True)[:5],
        "direct_files_exact_user": summarize(direct, match),
        "direct_files_exact_user_auto_marker": summarize(auto, match),
        "direct_files_exact_messages": summarize(direct, ("inputs", "full")),
        "arena_files_exact_user_and_eval_id": summarize(arena, match + ("arena",)),
        "direct_arena_files_exact_user_and_eval_id": summarize(
            [r for r in arena if r["direct"]], match + ("arena",)
        ),
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1] if len(sys.argv) > 1 else ".")), indent=2))

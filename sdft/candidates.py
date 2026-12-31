"""Run python -m sdft.candidates EXPORT_ROOT DESTINATION.jsonl to build the private index. Index does not select a winner, assign a split or retain user text."""

import os, sys, collections, hashlib, json, gzip, re
from pathlib import Path
from .groups import rows, components

try:
    from orjson import loads
except ImportError:
    from json import loads


def hh(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def safe(k):
    return (
        k
        if isinstance(k, str) and re.fullmatch(r"[a-zA-Z0-9._-]{1,90}", k)
        else "<other>"
    )


def main():
    root = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    data = list(rows(root))
    comps = components(data)
    members = collections.defaultdict(list)
    for i, g in enumerate(comps):
        members[g].append(data[i]["tid"])
    cids = {i: hh(sorted(m)) for i, m in members.items()}
    bytask = collections.defaultdict(list)
    for r, c in zip(data, comps):
        if r["auto"] and r["direct"]:
            key = hh([r["inputs"], r["goal"].hex()])
            bytask[key].append((r["tid"], r["model"], cids[c]))
    tasks = {k: v for k, v in bytask.items() if len({r[1] for r in v}) >= 2}
    needed = {p[0] for v in tasks.values() for p in v}
    byid = {}
    totals = collections.Counter()
    for line in gzip.open(root / "trajectories/episodes.jsonl.gz", "rb"):
        obj = loads(line)
        calls = collections.Counter()
        sl = set()
        for t in obj["turns"]:
            for tc in t["assistant"].get("tool_calls") or []:
                fn = tc.get("function", {})
                name = safe(fn.get("name"))
                calls[name] += 1
                if name == "load_skill":
                    arg = fn.get("arguments")
                    if isinstance(arg, str):
                        arg = loads(arg)
                    sl.add(safe(arg.get("skill_id")))
        totals.update(calls.keys())
        if obj["trajectory_id"] in needed:
            byid[obj["trajectory_id"]] = dict(tools=sorted(calls), skills=sorted(sl))
    assert set(byid) == needed
    known = set(
        "read_file write_file edit_file execute_shell load_skill search_skills display_files glob_files grep_files sync_files update_todo export_notebook".split()
    )
    counts = collections.Counter()
    usable = collections.Counter()
    output = []
    support_groups = set()
    for k, v in sorted(tasks.items()):
        assert len({t[2] for t in v}) == 1
        group = v[0][2]
        support_groups.add(group)
        refs = []
        ok = set()
        for tid, model, _ in sorted(v):
            details = byid[tid]
            counts.update(details["tools"])
            missing = sorted(set(details["tools"]) - known)
            if not missing:
                ok.add(model)
            refs.append(
                dict(
                    trajectory_id=tid,
                    model=model,
                    **details,
                    outside_worker_allowlist=missing
                )
            )
        usable["with_two_models_in_worker_name_list"] += int(len(ok) >= 2)
        output.append(dict(task_key=k, split_component=group, demonstrations=refs))

    with dest.open("x", encoding="utf8") as f:
        for row in output:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            dict(
                candidate_groups=len(tasks),
                demonstrations=len(needed),
                linked_components=len(support_groups),
                **usable,
                trajectories_using_tool=dict(totals),
                candidate_trajectories_using_tool=dict(counts)
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    main()

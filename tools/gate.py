"""Conservative screen of paired development outcomes, no automatic publication or test access.
Input: one JSON document per checkpoint. {step,protocol,split:"dev",sets:{metric:{taskId: score}}}.
Higher is better. Same task keys, evidence graders and seeds on every checkpoint.
"""

import json, math, statistics

MANDATORY = (
    "pdf",
    "numeric",
    "evidence",
    "qrdata",
    "dabench",
    "ds1000",
    "dseval",
    "ifeval",
    "bfcl",
    "table",
    "method",
    "general_zh",
    "general_en",
)


def compare(base, ck):
    if not (
        base.get("split") == ck.get("split") == "dev"
        and base.get("protocol")
        and base["protocol"] == ck.get("protocol")
        and base["step"] == 0
        and type(ck.get("step")) is int
        and ck["step"] > 0
    ):
        raise ValueError("incomparable protocol")
    scores = {}
    for name in MANDATORY:
        a, b = base["sets"][name], ck["sets"][name]
        if not a or a.keys() != b.keys():
            raise ValueError("task mismatch in " + name)
        if not all(
            type(x) in (int, float) and 0 <= x <= 1 and math.isfinite(x)
            for x in [*a.values(), *b.values()]
        ):
            raise ValueError("invalid score")
        if name in ("numeric", "pdf", "evidence") and (
            len(a) != 40 or a.keys() != base["sets"]["pdf"].keys()
        ):
            raise ValueError("need same 40 core dev tasks")
        d = [b[k] - a[k] for k in a]
        scores[name] = dict(
            n=len(a),
            delta_pp=round(100 * statistics.mean(d), 6),
            wins=sum(i > 0 for i in d),
            losses=sum(i < 0 for i in d),
            ties=d.count(0),
        )
    bad = [k for k, v in scores.items() if v["losses"] and v["delta_pp"] < 0]
    return dict(
        step=ck["step"], regressions=bad, metrics=scores, eligible_for_review=not bad
    )


def choose(base, tests):
    if not tests:
        raise ValueError("no checkpoints")
    reports = [compare(base, t) for t in tests]
    pool = [r for r in reports if r["eligible_for_review"]]

    def order(r):
        return tuple(
            r["metrics"][m]["delta_pp"] for m in ("numeric", "evidence", "pdf")
        ) + (-r["step"],)

    best = max(pool, key=order) if pool else None
    return dict(
        candidate=best["step"] if best and order(best)[:3] > (0, 0, 0) else 0,
        checks=reports,
        note="Point estimates on dev only. 0 keeps the original model. Reliability and uncertainty require review.",
    )


if __name__ == "__main__":
    import sys

    def read(p):
        with open(p) as f:
            return json.load(f)

    print(
        json.dumps(choose(read(sys.argv[1]), [read(p) for p in sys.argv[2:]]), indent=2)
    )

"""E XA tracking QC with pre-existing frozen evaluation pairs."""

import importlib
import json
from collections import Counter

import numpy as np


def control(s):
    from tools import rca_e_s5_control as tool

    tool = importlib.reload(tool)
    rows = [tool.control(f["score"]) for f in s["seq"][1]]
    counts = Counter(q["reason"] for q in rows)
    stable = [q for q in rows if q["stable"]]

    def med(field):
        return (
            round(float(np.median([q[field] for q in stable])), 3) if stable else None
        )

    result = dict(
        reasons=dict(counts),
        stable=len(stable),
        total=len(rows),
        median_fraction=med("coverage"),
        median_p95_px=med("p95_px"),
    )
    print("S5 core", result, flush=True)
    s["controls"] = rows
    s["core_stats"] = result
    old = json.loads((s["artifacts"] / "rca_e_time_01/summary.json").read_bytes())
    if (
        old["dtw"]["jointly_supported"] != [list(q) for q in s["robust"]]
        or old["tracking"] != s["track_summary"]
    ):
        raise ValueError("Baseline changed")
    s["old"] = old
    print(
        "Test frame controls",
        sum(rows[b - 1]["stable"] for _, b in s["robust"]),
        flush=True,
    )


def run(s, cmd):
    if cmd == "control":
        control(s)
    elif cmd == "refine":
        import rca_e_s5_refine as ref

        importlib.reload(ref).run(s)
    elif cmd == "compare":
        import rca_e_s5_eval as test

        importlib.reload(test).run(s)
    elif cmd == "publish":
        import rca_e_s5_report as report

        importlib.reload(report).publish(s)

"""Transient XA and CTA cross checks. Only scalar diagnostics leave this module."""

import importlib

import numpy as np
import rca_e_projection as p
from scipy.spatial import cKDTree

ANCHOR = (17, 20)
CANDIDATES = ((17, 25), (12, 20))


def agreement(a, b):
    """Bidirectional p95 discrepancy of the observed support in both segmentations."""

    def half(x, y):
        return np.percentile(cKDTree(x).query(y)[0], 95)

    return float(max(max(half(x, y), half(y, x)) for x, y in zip(a, b, strict=True)))


def track(s):
    import rca_e_seq_track as tracker

    data = importlib.reload(tracker).track(s["seq"], s["frames"])
    summary = {}
    for i, (rows, ref) in enumerate(zip(data, ANCHOR)):
        direct = s["seq"][i]
        ok = [(j, r) for j, r in enumerate(rows, 1) if r["ok"] and j != ref]
        comparable = [
            agreement(row["lines"], direct[j - 1]["lines"])
            for j, row in ok
            if direct[j - 1]["lines"]
        ]
        verified = [r for r in direct if r["stable"]]
        entry = dict(
            count=len(rows),
            direct=sum(bool(r["lines"]) for r in direct),
            stable=len(verified),
            track_ok=len(ok),
            track_tested=len(rows) - 1,
            overlapping=len(comparable),
            agree=sum(z <= 6 for z in comparable),
            fork_frames=sum(
                any(a["votes"] == 3 and not a["terminal"] for a in r["forks"])
                for r in direct
            ),
            reference_stable=bool(direct[ref - 1]["stable"]),
            median_p80_preview_px=round(
                float(np.median([r["cycle_px"] for j, r in ok])), 3
            )
            if ok
            else None,
        )
        for j, r in enumerate(rows, 1):
            r["native"] = [p.native(x) for x in r["lines"]]
            d = direct[j - 1]
            r["direct_error"] = (
                agreement(r["lines"], d["lines"]) if r["lines"] and d["lines"] else None
            )
            r["forks"] = d["forks"]
        summary[f"S{i + 4}"] = entry
        print(i + 4, entry, flush=True)
    consistent = set.intersection(*map(set, s["pairs"]))
    valid = [
        pair
        for pair in s["pairs"][0]
        if all(data[i][j - 1]["ok"] for i, j in enumerate(pair))
    ]
    robust = [pair for pair in valid if pair in consistent]
    print(
        "DTW / robust / tracked / both",
        len(s["pairs"][0]),
        len(consistent),
        len(valid),
        len(robust),
        flush=True,
    )
    print("Jointly supported frame numbers", robust, flush=True)
    for pair in CANDIDATES:
        print(
            pair,
            [
                (r["ok"], round(r["support"], 2), r["cycle_px"])
                for r in (data[i][j - 1] for i, j in enumerate(pair))
            ],
            flush=True,
        )
    s.update(
        tracks=data,
        track_summary=summary,
        robust=robust,
        valid=valid,
        consistent=consistent,
    )


def run(s, cmd):
    if cmd == "track":
        track(s)
    else:
        import rca_e_time_fit as fit

        importlib.reload(fit).run(s, cmd)

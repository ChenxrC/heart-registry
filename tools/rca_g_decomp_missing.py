"""Targeted signal ablation with the previously selected path held fixed.

Input frame ids, previous segmentation and path are shared. This is not a
leak-free holdout of upstream tracking or a test of external validity.
"""

from pathlib import Path
import argparse

import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from .rca_g_decomp_clock import ClockFit, run
else:
    from rca_g_decomp_clock import ClockFit, run


def remove_s3(pairs, all_rows, hidden):
    """Keep the S2 weight constant despite the per-step view normalization."""
    rows = []
    for k, c in zip(pairs, all_rows, strict=True):
        if k[1] in hidden:
            line, score, weight = c[0]
            rows.append({0: (line, score, weight / len(c))})
        else:
            rows.append(c)
    return rows


def ablate(root, scale):
    x, modes, fn, _, pairs, all_rows, _, _ = run.read(root)
    hidden = (14, 15)
    rows = remove_s3(pairs, all_rows, hidden)
    pr = run.d.Problem(x, modes, fn, rows)
    for a in (pr.prior, pr.vel, pr.acc):
        a *= scale
    trial = ClockFit(pr, pairs, [(12, 19), (13, 20), (14, 21), (15, 22)])
    if any((1, t) in trial.keys for t in hidden) or len(trial.keys) != 61:
        raise ValueError("Exposure not withheld")
    for (view, t), (_, _, w, _, _) in zip(trial.keys, trial.pr.obs, strict=True):
        expected = sum(
            c[view][2] / len(c)
            for k, c in zip(pairs, all_rows, strict=True)
            if k[view] == t
        )
        np.testing.assert_allclose(w, expected, rtol=0, atol=1e-12)
    start = None
    control = {}
    for name in ("mid", "refined"):
        start, sol = trial.solve(start)
        results = []
        for t in hidden:
            xy = fn(sol["knots"][t - 1])[1]
            q = run.fit.score(xy, all_rows[t - 1][1][0])
            results.append(dict(frame=t, p=run.fit.preview(xy).round(5), **q))
        print(
            "No S3 14+15",
            scale,
            name,
            np.round([item["mean"] for item in results], 3),
            flush=True,
        )
        control[name] = dict(
            steps=results, iterations=sol["nit"], motion_limits=sol["hits"].sum()
        )
    run.json_out(root / f"rca_g_decomp_01/missing_{scale}.json", control)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
        nargs="?",
    )
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for s in (1, 2, 4):
            ablate(args.root.resolve(), s)

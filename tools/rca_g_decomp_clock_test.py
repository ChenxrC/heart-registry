"""Synthetic continuous-time check. S3 is fixed. No case files are read."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_decomp_synthetic as s
    from .rca_g_decomp_clock import ClockFit
    from .rca_g_decomp_sensitivity import SCALES, scaled_problem
else:
    import rca_g_decomp_synthetic as s
    from rca_g_decomp_clock import ClockFit
    from rca_g_decomp_sensitivity import SCALES, scaled_problem


def evaluate(x, modes, truth, cases, scale, offset):
    n = len(truth)
    problem = scaled_problem(scale)(x, modes, s.project, cases)
    clock = ClockFit(problem, [(j, j) for j in range(1, n + 1)], [])
    assert clock.free == list(range(1, n - 1))
    rows = {}
    start = None
    for name in ("mid", "refined"):
        start, r = clock.solve(start)
        delta = r["delta"][:n]
        np.testing.assert_allclose(delta[[0, -1]], 0.0)
        np.testing.assert_allclose(r["delta"][n:], 0.0)
        err = delta[clock.free] - offset[clock.free]
        mm = r["knots"] - truth
        rows[name] = dict(
            delta=delta.tolist(),
            mae_steps=float(np.abs(err).mean()),
            rms_mm=float(np.sqrt(np.mean(np.sum(mm**2, axis=2)))),
            n_delta_bounds=int(np.sum(abs(delta) >= 0.4499)),
            iterations=int(r["nit"]),
            cost=float(r["obj"]),
        )
        print(
            scale,
            name,
            "time MAE, 3D RMS",
            round(rows[name]["mae_steps"], 4),
            round(rows[name]["rms_mm"], 4),
            flush=True,
        )
    if rows["refined"]["cost"] > rows["mid"]["cost"] + 1e-7:
        raise ValueError("Refinement worsened the objective")
    return rows


def run():
    x, modes, truth, _ = s.trajectory("mixed")
    n = len(truth)
    base = s.observations(truth)
    # Evaluate the independent analytic generator at hundredths of a step.
    # No fitted spline enters the noninteger observation generation.
    _, _, dense, _ = s.trajectory("mixed", n * 100)
    np.testing.assert_allclose(dense[::100], truth, atol=1e-10)
    wave = np.sin(np.linspace(0, 2 * np.pi, n))
    shift = np.rint(wave * 30 / np.max(abs(wave))).astype(int)
    result = dict(
        protocol="Eight known mixed-motion knots. S3 observes integer steps. S2 observes t + delta with fixed endpoints, identical tracking noise. No repeated frames or other anchors.",
        metrics="MAE in S3 steps on six free S2 offsets, XYZ Euclidean RMS in mm on all eight knots and 193 material points.",
        limitations="One analytic trajectory at 24 degrees, known cameras, no patient data. Improvement in image fit alone cannot establish clock accuracy.",
    )
    for tag, d in (("zero", np.zeros(n, int)), ("shifted", shift)):
        print(tag, d / 100, flush=True)
        shifted = s.observations(dense[100 * np.arange(n) + d])
        cases = [{0: a[0], 1: b[1]} for a, b in zip(shifted, base, strict=True)]
        result[tag] = dict(
            true_delta=(d / 100).tolist(),
            scales={
                str(k): evaluate(x, modes, truth, cases, k, d / 100) for k in SCALES
            },
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "root",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    out = p.parse_args().root / "rca_g_decomp_01" / "synthetic_clock.json"
    with threadpool_limits(limits=1):
        result = run()
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )

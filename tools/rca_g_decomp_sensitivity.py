"""Sensitivity of the decomposition to broadening regularization scales.

Only the fitted parameter, first difference and second difference standard
deviations change. Do not use the held observations to select a setting.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_decomp as model
    from . import rca_g_decomp_synthetic as synthetic
    from . import rca_g_decomp_validate as validation
else:
    import rca_g_decomp as model
    import rca_g_decomp_synthetic as synthetic
    import rca_g_decomp_validate as validation


SCALES = (1, 2, 4)
NAMES = ("rigid", "rigid_phase", "joint")


def scaled_problem(factor):
    if factor not in SCALES:
        raise ValueError("Unexpected sensitivity scale")

    class ScaledProblem(model.Problem):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.prior *= factor
            self.vel *= factor
            self.acc *= factor

    return ScaledProblem


def synthetic_check(problem, scenario):
    x, modes, pts, truth = synthetic.trajectory(scenario)
    cases = synthetic.observations(pts, scenario == "mixed_async")
    fit = problem(x, modes, synthetic.project, cases)
    out = {}
    for name in NAMES:
        result = fit.solve(name)
        out[name] = dict(
            synthetic.compare(result, pts, truth),
            steps_at_bound=int(np.any(result["hits"], axis=1).sum()),
        )
    return out


def calculate(factor, root, review):
    with threadpool_limits(limits=1):
        make_problem = scaled_problem(factor)
        held = validation.evaluate(root, review, make_problem)
        table = {}
        for name in NAMES:
            m = held["models"][name]
            table[name] = {k: v for k, v in m.items() if k != "rows"}
            print(
                "scale",
                factor,
                name,
                "held target/fork",
                round(m["target_mean_px"], 3),
                round(m["fork_mean_px"], 3),
                "converged",
                m["n_targets_converged"],
                "/",
                m["n_targets"],
                flush=True,
            )
        sims = {}
        for scenario in synthetic.SCENARIOS:
            sims[scenario] = synthetic_check(make_problem, scenario)
            print(
                "scale",
                factor,
                scenario,
                "synthetic RMS mm",
                *[round(sims[scenario][k]["rms_mm"], 3) for k in NAMES],
                flush=True,
            )
        return dict(validation=table, folds=held["folds"], synthetic=sims)


def run(root, review, workers=1):
    if workers == 1:
        batches = {str(scale): calculate(scale, root, review) for scale in SCALES}
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(SCALES))) as pool:
            tasks = {
                str(scale): pool.submit(calculate, scale, root, review)
                for scale in SCALES
            }
            batches = {key: t.result() for key, t in tasks.items()}
    for batch in batches.values():
        if batch["folds"] != batches["1"]["folds"]:
            raise ValueError("Different calibration splits or convergence")
    return dict(
        scales=batches,
        models=list(NAMES),
        varied="Common multiplier for prior, velocity and acceleration standard deviations. Penalty weights scale as inverse square.",
        unchanged="Nominal cameras, training-only calibration, temporal pairing, data likelihood, single-view depth, strain and parameter bounds.",
        validation="Known-pair two-block source-to-target prediction using the isolated folds in rca_g_decomp_validate. 8 target frames, 16 directed fork transfers from just 4 paired times. 512-grid detector pixels.",
        synthetic="Known 3D material point RMS in mm on the rca_g_decomp_synthetic trajectories. mixed_async scores relative to the first view clock.",
        limitations=[
            "Descriptive sensitivity only. The same held observations are inspected at each setting, so the comparison is not unbiased for tuning.",
            "Synthetic geometry and synchronized visibility do not establish patient 3D accuracy. The mispaired control has no common ground truth.",
            "Two-step held prediction has no second difference. It does not test long-run acceleration regularization.",
            "The difficult pair 10/15 has no held manual fork observations.",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifacts",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    parser.add_argument(
        "--review", type=Path, default=Path.home() / "Downloads/rca_g_fork_review.json"
    )
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    root = args.artifacts.resolve()
    summary = run(root, args.review, args.workers)
    out = root / "rca_g_decomp_01" / "sensitivity.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )

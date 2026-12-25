"""Independent geometric control for the RCA motion decomposition.

A material curve is bent with analytic tangent perturbations, projected by two
pinhole cameras, re-sampled by *image* arc length and measured with small
correlated subpixel errors. The inverse model only sees the reference curve,
the two endpoint displacements, cameras and image observations. No clinical
inputs, learned parameters, stored projections or solver basis generate truth.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits


METHODS = ("fixed", "rigid", "phase", "local", "joint")
SCENARIOS = ("rigid", "phase", "local", "mixed", "mixed_async")
SEED = 13495
NOISE_PX = 0.22
ANGLE_DEG = 24.0
N = 193
SENSOR = 61.5 + (np.arange(240) + 0.5) * 388 / 240
GRID = np.stack(np.meshgrid(SENSOR, SENSOR), axis=-1).reshape(-1, 2)


def _sample(points, count=N):
    length = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    target = np.linspace(0.0, length[-1], count)
    return np.column_stack([np.interp(target, length, dim) for dim in points.T])


def reference():
    theta = np.linspace(-1.82, 2.74, 4001)
    points = np.column_stack(
        [
            27 * np.cos(theta) + 2 * np.cos(2.5 * theta),
            23 * np.sin(theta) + 3 * np.cos(1.5 * theta),
            6 * np.cos(1.75 * theta + 0.5) + 4 * np.sin(0.8 * theta),
        ]
    )
    x = _sample(points)
    return x - x.mean(0)


def bend(x, phase, local):
    """Independent generator. Coefficients are dimensionless, -1 through 1."""
    u = np.linspace(0.0, 1.0, len(x))

    def bump(mu, width):
        return np.exp(-0.5 * ((u - mu) / width) ** 2)[:, None]

    # The nonlinear transient is deliberately absent at all three CTA anchors.
    linear = bump(0.23, 0.14) * [1.7, 2.6, -2.8] - bump(0.77, 0.16) * [3.1, -2.7, 1.5]
    second = bump(0.46, 0.20) * [0.2, 1.9, -2.0] - bump(0.88, 0.10) * [0.3, 2.6, 1.6]
    transient = bump(0.32, 0.09) * [-0.6, 0.75, 0.8]
    side = (bump(0.49, 0.077) - 0.62 * bump(0.63, 0.065) - 0.48 * bump(0.36, 0.068)) * [
        0.0,
        3.0,
        1.0,
    ]
    raw = (
        x
        + phase * linear
        + phase**2 * second
        + phase * (1 - phase**2) * transient
        + local * side
    )
    d = np.diff(raw, axis=0)
    scale = np.linalg.norm(np.diff(x, axis=0), axis=1) / np.linalg.norm(d, axis=1)
    y = np.vstack([np.zeros(3), np.cumsum(d * scale[:, None], axis=0)])
    y -= y.mean(0)
    # Remove rigid displacement introduced by tangent integration. Do not remove
    # overlap between the two types of bend; it is an actual source of ambiguity.
    a, _, bt = np.linalg.svd(y.T @ x)
    y = y @ (a @ np.diag([1.0, 1.0, np.linalg.det(a @ bt)]) @ bt)
    return y


def trajectory(scenario, n=8):
    if scenario not in SCENARIOS or n < 4:
        raise ValueError("Unknown synthetic motion or too few samples")
    x = reference()
    modes = np.stack([bend(x, p, 0) - x for p in (-1.0, 1.0)])
    # All exposures are synchronous except the explicitly labelled negative control.
    clock = 2 * np.pi * np.arange(n) / n
    mixed = scenario.startswith("mixed")
    phase = np.sin(clock) * float(mixed or scenario == "phase")
    local = np.cos(clock + 0.38) * float(mixed or scenario == "local")
    r = float(mixed or scenario == "rigid")
    tr = r * np.column_stack(
        [2.15 * np.sin(clock + 0.3), -2.5 * np.cos(clock), 1.9 * np.sin(clock - 0.8)]
    )
    angles = r * np.column_stack(
        [1.8 * np.cos(clock - 0.5), 2.0 * np.sin(clock), -2.5 * np.cos(clock + 0.3)]
    )
    rotation = Rotation.from_rotvec(angles, degrees=True)
    neutral = np.stack([bend(x, p, 0.0) for p in phase])
    active = np.stack([bend(x, p, amp) for p, amp in zip(phase, local, strict=True)])
    pts = active @ rotation.as_matrix().transpose(0, 2, 1) + tr[:, None]
    truth = dict(
        phase=57 + 12 * phase,
        local=np.sqrt(np.mean(np.sum((active - neutral) ** 2, axis=-1), axis=1)),
        shift=np.linalg.norm(tr, axis=1),
        angle=np.rad2deg(rotation.magnitude()),
    )
    return x, modes, pts, truth


def project(x):
    views = []
    for sign in [-1.0, 1.0]:
        r = Rotation.from_euler("y", sign * 0.5 * ANGLE_DEG, degrees=True).as_matrix()
        p = x @ r.T
        if np.any(p[:, 2] + 800 <= 0):
            raise ValueError("Negative depth")
        views.append(255.5 + 3280.0 * p[:, :2] / (800.0 + p[:, 2:]))
    return np.stack(views)


def observations(pts, asynchronous=False):
    """Same random offsets across all runs; covariance never depends on solver."""
    rng = np.random.default_rng(SEED)
    acquisitions = []
    for curve in pts:
        row = {}
        for view, line in enumerate(project(curve)):
            noise = rng.normal(0.0, NOISE_PX, size=(17, 2))
            obs = _sample(line) + np.column_stack(
                [
                    np.interp(
                        np.linspace(0.0, 1.0, len(curve)),
                        np.linspace(0.0, 1.0, len(noise)),
                        a,
                    )
                    for a in noise.T
                ]
            )
            if obs.min() < SENSOR.min() or obs.max() > SENSOR.max():
                raise ValueError("Control outside the preview crop")
            # Render soft confidence by 2D distances, independently from the
            # calibrated 3D line-integral model used for fitting.
            d = cKDTree(_sample(obs, 1200)).query(GRID, distance_upper_bound=25.0)[0]
            soft = np.exp(-0.5 * (d / 4.2) ** 2).reshape(240, 240)
            row[view] = (obs, soft, 1.0)
        acquisitions.append(row)
    if asynchronous:
        return [
            {0: r[0], 1: acquisitions[(i + 1) % len(pts)][1]}
            for i, r in enumerate(acquisitions)
        ]
    return acquisitions


def compare(result, pts, truth):
    """3D error by material point. Async reference is explicitly the first clock."""
    y = np.asarray(result["points"])
    if y.shape != pts.shape or not np.isfinite(y).all():
        raise ValueError("Expected one 3D material curve per time step")
    norm = np.linalg.norm(y - pts, axis=-1)

    def rms(values):
        return float(np.sqrt(np.mean(np.square(values))))

    def mae(key):
        a = np.asarray(result[key])
        if a.shape != truth[key].shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid scalar estimates for {key}")
        return float(np.abs(a - truth[key]).mean())

    return dict(
        rms_mm=rms(norm),
        p95_mm=float(np.percentile(norm, 95)),
        centroid_rms_mm=rms(np.linalg.norm(y.mean(1) - pts.mean(1), axis=-1)),
        phase_mae_pp=mae("phase"),
        shift_norm_mae_mm=mae("shift"),
        angle_norm_mae_deg=mae("angle"),
        local_rms_mae_mm=mae("local"),
        success=bool(result["success"]),
    )


def evaluate(scenario):
    if __package__:
        from . import rca_g_decomp as inverse
    else:
        import rca_g_decomp as inverse
    x, modes, pts, truth = trajectory(scenario)
    cases = observations(pts, scenario == "mixed_async")
    problem = inverse.Problem(x, modes, project, cases)
    models = {}
    for name in METHODS:
        models[name] = compare(problem.solve(name), pts, truth)
        print(
            scenario,
            name,
            round(models[name]["rms_mm"], 4),
            models[name]["success"],
            flush=True,
        )
    singles = ["rigid", "phase", "local"]
    return dict(
        synchronous=scenario != "mixed_async",
        truth_ranges={k: [float(a.min()), float(a.max())] for k, a in truth.items()},
        models=models,
        best_single_by_3d_rms=min(singles, key=lambda name: models[name]["rms_mm"]),
        best_by_3d_rms=min(METHODS, key=lambda name: models[name]["rms_mm"]),
    )


def mode_overlap():
    """Absolute cosine between the two pure local bends and CTA endpoints."""
    x = reference()
    columns = np.stack(
        [bend(x, p, q) - x for p, q in ((-1, 0), (1, 0), (0, -1), (0, 1))]
    ).reshape(4, -1)
    columns /= np.linalg.norm(columns, axis=1)[:, None]
    return float(np.max(np.abs(columns[:2] @ columns[2:].T)))


def run():
    with threadpool_limits(limits=1):
        return dict(
            seed=SEED,
            camera_angle_deg=ANGLE_DEG,
            native_noise_knot_sd_px=NOISE_PX,
            points=N,
            frames_per_scenario=8,
            models=list(METHODS),
            max_local_CTA_absolute_cosine=mode_overlap(),
            metric="3D Euclidean RMS over corresponding material samples and frames (mm)",
            limitations=[
                "Analytic synchronized synthetic motion, known cameras, full visibility, no patient evidence.",
                "Phase is a synthetic shape parameter in percentage points, not an ECG measurement.",
                "Local magnitude is material RMS after the same-phase reference is subtracted.",
                "Scalar angle and shift errors compare magnitudes; material RMS also penalizes direction.",
                "mixed_async pairs the first exposure at t with the second at t+1 (wraparound). No common truth exists; errors use the first clock.",
                "The best single component uses known 3D truth and cannot be chosen this way on patient data.",
            ],
            scenarios={key: evaluate(key) for key in SCENARIOS},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "artifacts",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    out = parser.parse_args().artifacts / "rca_g_decomp_01"
    report = run()
    out.mkdir(exist_ok=True, parents=True)
    (out / "synthetic.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )

"""Can a translation estimated from P2 improve the P1 projection?

All offsets are in native detector pixels, positive right/down. The third
view supplies P2 to the fit, so P1 is held out by landmark, not by view.
"""

from itertools import product

import numpy as np

from .paired_vessel import midpoint
from .three_view_landmark import predict, project, reflect


def _reprojection(inputs, target, marks):
    fit = predict(inputs, marks[:2])
    projected = project(target, fit["xyz_model_mm"])[0]
    return {
        "observed": marks[2].tolist(),
        "predicted": projected.tolist(),
        "gap_mm": fit["gap_model_mm"],
        "ray_angle_deg": fit["rays_deg"],
    }, projected - marks[2]


def _stress(inputs, target, marks, baseline):
    # Each branch contributes 3 views x 2 axes. Cross the two 729-point
    # residual grids, preserving the same perturbed P1 for before and after.
    step = 2.0 * 388.0 / 240.0
    grid = np.array(list(product((-step, 0.0, step), repeat=6))).reshape(-1, 3, 2)
    errors = []
    for clicks, expected in zip(marks, baseline, strict=True):
        trial = clicks + grid
        first, second = reflect(trial[:, :2]).transpose(1, 0, 2)
        centers, _ = midpoint(*inputs, first, second)
        delta = project(target, centers) - trial[:, 2]
        if not np.allclose(delta[len(grid)//2], expected, atol=1e-7, rtol=0):
            raise ValueError("Invalid stress test origin")
        errors.append(delta)
    a, b = errors
    before = np.linalg.norm(a, axis=1)[:, None]
    after = np.linalg.norm(a[:, None] - b[None, :], axis=-1)
    gain = before - after
    observed = marks[1, 2] - marks[0, 2] + grid[None, :, 2] - grid[:, None, 2]
    predicted = observed + b[None, :] - a[:, None]
    ox, oy = np.moveaxis(observed, -1, 0)
    px, py = np.moveaxis(predicted, -1, 0)
    angles = np.degrees(np.arctan2(ox*py-oy*px, ox*px+oy*py))

    def bounds(x):
        return [float(x.min()), float(x.max())]

    return dict(
        preview_step_px=2, native_step_px=step,
        count=after.size, improved=int(np.count_nonzero(gain > 0)),
        before_range_px=bounds(before), after_range_px=bounds(after),
        gain_range_px=bounds(gain), angle_range_deg=bounds(angles),
    )


def translation_test(cameras, p1, p2, pair, target, *, stress=True):
    """Triangulate separately in the frozen pair. Only P2 determines the shift."""
    keys = [*pair, target]
    if len(keys) != 3 or len(set(keys)) != 3 or any(
        set(d) != set(keys) for d in (cameras, p1, p2)
    ):
        raise ValueError("Three distinct views required for each point")
    marks = np.asarray([[p[k] for k in keys] for p in (p1, p2)], dtype=float)
    if marks.shape != (2, 3, 2) or not np.isfinite(marks).all():
        raise ValueError("Invalid paired observations")
    if np.any(np.linalg.norm(marks[0] - marks[1], axis=1) < 1e-8):
        raise ValueError("Repeated branch")
    inputs = [cameras[k] for k in pair]
    third = cameras[target]
    original, e1 = _reprojection(inputs, third, marks[0])
    anchor, e2 = _reprojection(inputs, third, marks[1])
    before = float(np.linalg.norm(e1))
    residual = e1 - e2
    after = float(np.linalg.norm(residual))
    obs = marks[1, 2] - marks[0, 2]
    pred = np.subtract(anchor["predicted"], original["predicted"])
    length = float(np.linalg.norm(pred))
    cross = obs[0] * pred[1] - obs[1] * pred[0]
    angle = float(np.degrees(np.arctan2(cross, obs @ pred))) if length > 1e-8 else None
    result = dict(
        p1=original, p2=anchor,
        p1_delta_xy=e1.tolist(), p2_delta_xy=e2.tolist(), shift_xy=(-e2).tolist(),
        after_xy=(marks[0, 2] + residual).tolist(), after_delta_xy=residual.tolist(),
        before_px=before, after_px=after, gain_px=before-after,
        reduction_pct=100.0 * (before-after) / before if before > 1e-8 else None,
        observed_length_px=float(np.linalg.norm(obs)), predicted_length_px=length,
        angle_deg=angle, angle_abs_deg=abs(angle) if angle is not None else None,
        # A single shift preserves the distance between the error vectors.
        # Centering them hence attains the smallest possible maximum error.
        two_point_minimax_px=after/2,
    )
    if stress:
        result["stress"] = _stress(inputs, third, marks, [e1, e2])
    return result

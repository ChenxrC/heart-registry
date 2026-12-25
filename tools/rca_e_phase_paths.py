"""E CTA phase candidates for projection. Only the scalar summary can be saved.

The tracked trunk and arm use point correspondences established from 74%.
The 67/81 midpoint check omits 74 from interpolation but not from tracking.
It tests internal consistency, not independent phase or target accuracy.
"""

import numpy as np

KNOTS = (67, 74, 81)
MIN_EDGE_RATIO = 0.5  # flag severe local shortening relative to both endpoints


def _validate(lines):
    shape = lines[74].shape
    if len(shape) != 2 or shape[1] != 3 or shape[0] < 2:
        raise ValueError("Expected 3-D centreline samples")
    for line in lines.values():
        if line.shape != shape or not np.isfinite(line).all():
            raise ValueError("Invalid corresponding CTA paths")
        if np.any(np.linalg.norm(np.diff(line, axis=0), axis=1) < 1.0e-8):
            raise ValueError("Repeated CTA samples")


def _blend(a, b, t):
    return a + t * (b - a)


def _grid(lines):
    # No extrapolation. Displacements between adjacent tracked knots only.
    result = {}
    for a, b in zip(KNOTS, KNOTS[1:]):
        result[a] = lines[a].copy()
        for p in range(a + 1, b):
            result[p] = _blend(lines[a], lines[b], (p - a) / (b - a))
    result[KNOTS[-1]] = lines[KNOTS[-1]].copy()
    return result


def _midpoint(lines):
    """Mean and tail errors over corresponding points, in mm."""

    def errors(x):
        return np.linalg.norm(x - lines[74], axis=1)

    d = errors(_blend(lines[67], lines[81], 0.5))
    left, right = (errors(lines[p]).mean() for p in (67, 81))
    return dict(
        mean_mm=round(float(d.mean()), 5),
        median_mm=round(float(np.median(d)), 5),
        p95_mm=round(float(np.percentile(d, 95)), 5),
        hold_67_mean_mm=round(float(left), 5),
        hold_81_mean_mm=round(float(right), 5),
        beats_both_endpoints=bool(d.mean() < min(left, right) - 1.0e-9),
        no_worse_than_either=bool(d.mean() <= min(left, right) + 1.0e-9),
    )


def _geometry(lines):
    """Check edge shortening continuously, including between sampled phases."""
    minimum = 1.0
    lengths = {}
    for p, line in lines.items():
        lengths[p] = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    for a, b in zip(KNOTS, KNOTS[1:]):
        u, v = (np.diff(lines[p], axis=0) for p in (a, b))
        delta = v - u
        # Minimise |u + t (v-u)| on the entire closed interval [0, 1].
        denom = (delta * delta).sum(axis=1)
        t = np.divide(
            -(u * delta).sum(axis=1), denom, out=np.zeros_like(denom), where=denom > 0
        ).clip(0.0, 1.0)
        d = np.linalg.norm(u + t[:, None] * delta, axis=1)
        base = np.minimum(np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1))
        minimum = min(minimum, float(np.min(d / base)))
    return dict(
        min_edge_ratio=round(minimum, 5),
        max_relative_length_change_vs_74=round(
            float(max(abs(x / lengths[74] - 1.0) for x in lengths.values())), 5
        ),
        edge_check_passed=bool(minimum >= MIN_EDGE_RATIO),
    )


def build(s):
    """After prepare(args) and series(s), return centred XYZ mm and aggregate QC.

    A single trunk index must be the branch attachment at all three phases.
    Never switch it to a nearer point at a crossing. Do not change observed
    knots to accommodate an inconsistent attachment.
    """
    origin = np.asarray(s["origin"], dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Invalid reference origin")
    trunk = {p: np.asarray(s["xyz"][p], dtype=float) for p in KNOTS}
    side = {p: np.asarray(s["side"][p], dtype=float) for p in KNOTS}
    _validate(trunk)
    _validate(side)
    arm = {p: (side[p] - origin)[:, ::-1] for p in KNOTS}
    root = int(np.linalg.norm(trunk[74] - arm[74][0], axis=1).argmin())
    gap = max(np.linalg.norm(trunk[p][root] - arm[p][0]) for p in KNOTS)
    if gap > 1.0e-6:
        raise ValueError("CTA side branch attachment not preserved across knots")

    paths, arms = _grid(trunk), _grid(arm)
    for p in paths:
        if p not in KNOTS:
            arms[p][0] = paths[p][root]  # remove only floating-point roundoff
    midpoint = dict(
        trunk=_midpoint(trunk),
        arm=_midpoint(arm),
        root_mm=round(
            float(np.linalg.norm(_blend(arm[67][0], arm[81][0], 0.5) - arm[74][0])), 5
        ),
    )
    geometry = dict(
        trunk=_geometry(paths),
        arm=_geometry(arms),
        min_allowed_edge_ratio=MIN_EDGE_RATIO,
        max_join_gap_mm=round(float(gap), 8),
    )
    ok = all(geometry[k]["edge_check_passed"] for k in ("trunk", "arm"))
    summary = dict(
        method="piecewise_linear_corresponding_points",
        step_pct=1,
        measured_count=len(KNOTS),
        interpolated_count=len(paths) - len(KNOTS),
        independent_midpoint=False,
        midpoint=midpoint,
        geometry=geometry,
        geometry_ok=ok,
        linear_supported=ok
        and all(midpoint[k]["no_worse_than_either"] for k in ("trunk", "arm")),
    )
    return paths, arms, summary

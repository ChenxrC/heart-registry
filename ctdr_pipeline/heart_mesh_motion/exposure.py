"""Single-axis inter-exposure displacement with fixed bone cameras.

For a given t, the observed points are X - h/2 and X + h/2. The reference
is the symmetric midpoint. No claim about which exposure moved, or why.
"""

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from . import fixed_vessel as fv
from . import paired_vessel as pv
from .geometry import project_lps


def axis(cams):
    vec = np.cross(cams[0].n_lps, cams[1].n_lps)
    if np.linalg.norm(vec) < 0.15:
        raise ValueError("Narrow angle")
    return vec / np.linalg.norm(vec)


def residual(cams, xy):
    rays = [pv.rays(c, x) for c, x in zip(cams, xy, strict=True)]
    normal = np.cross(*rays)
    denom = normal @ axis(cams)
    if (denom < 0.15).any():
        raise ValueError("Epipolar degeneracy")
    return (normal @ (cams[1].source_lps_mm - cams[0].source_lps_mm)) / denom


def infer(cams, xy, *, omit=None, window=(0.38, 0.54), degree=1):
    """Learn a short-window bias on the central turn of the trunk, excluding both roots."""
    y = residual(cams, xy)
    if y.ndim != 2 or not (0 <= window[0] < window[1] <= 1):
        raise ValueError("Invalid training interval")
    t = np.linspace(-1, 1, y.shape[0])
    mask = np.ones(len(t), bool)
    if omit is not None:
        mask[omit] = False
    if mask.sum() < 3 or degree not in [0, 1]:
        raise ValueError("Short window")
    stations = np.linspace(0, 1, y.shape[1])
    keep = (stations >= window[0]) & (stations <= window[1])
    if not keep.any():
        raise ValueError("Empty training interval")
    q = np.median(y[:, keep], axis=1)
    design = np.vander(t, degree + 1, increasing=True)

    def obj(beta):
        return np.r_[(design[mask] @ beta - q[mask]), beta / 5]

    result = least_squares(obj, np.zeros(degree + 1), loss="soft_l1", f_scale=1.5)
    if not result.success:
        raise ValueError("Drift fit")
    return (design @ result.x)[:, None] * axis(cams), q


def observed(reference, delta):
    return np.asarray([reference - 0.5 * delta[..., None, :], reference + 0.5 * delta[..., None, :]])


def effective(cams, delta):
    """Algebraic ray origins for triangulation only. No change to measured cameras."""
    return [
        replace(
            c,
            source_lps_mm=c.source_lps_mm - sign * delta,
            detector_center_lps_mm=c.detector_center_lps_mm - sign * delta,
        )
        for c, sign in zip(cams, (-0.5, 0.5), strict=True)
    ]


def refit(cams, curves, shift, **kw):
    rows = [
        fv.correspond(effective(cams, off), row, **kw) for row, off in zip(curves, shift, strict=True)
    ]
    xy = np.stack([z[0] for z in rows], axis=1)
    mid = np.array([z[1] for z in rows])
    gaps = np.stack([z[2] for z in rows])
    return mid, xy, gaps


def score(cams, paths, delta, traces):
    rows = [
        fv.summarize(effective(cams, x), p[None], [row])
        for x, p, row in zip(delta, paths, traces, strict=True)
    ]
    errors = np.vstack([v[2] for v in rows])
    projections = np.vstack([v[1] for v in rows])
    again = np.stack(
        [
            [project_lps(p, c)[0] for p, c in zip(row, cams)]
            for row in observed(paths, delta).transpose(1, 0, 2, 3)
        ]
    )
    np.testing.assert_allclose(again, projections, atol=1e-7, rtol=0)
    lengths = np.array([pv.arclength(p)[-1] for p in paths])
    return (
        dict(
            mean_px=errors.mean((0, 2)).tolist(),
            p95_px=np.percentile(errors, 95, axis=(0, 2)).tolist(),
            reverse_px=np.mean([r[0]["reverse_px"] for r in rows], axis=0).tolist(),
            lengths_mm=lengths.tolist(),
            per_frame_mean_px=errors.mean(-1).tolist(),
        ),
        projections,
        errors,
    )

"""Monotone epipolar correspondence with fixed projection matrices."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import joint_cine as jc
from . import paired_vessel as pv
from .geometry import project_lps


def pixels(x, reverse):
    """Involution mapping native to right handed detector coordinates or back."""
    p = np.asarray(x, dtype=float).copy()
    if reverse:
        p[..., 0] = 511.0 - p[..., 0]
    return p


def resample(points, n):
    s = pv.arclength(points)
    if np.any(np.diff(s) <= 0) or not np.isfinite(s).all():
        raise ValueError("Invalid path")
    return np.array([np.interp(np.linspace(0, s[-1], n), s, v) for v in np.asarray(points).T]).T


def correspond(cams, traces, n=161, samples=501):
    """Order and ray distance only. No manual bifurcation coordinates or heart priors."""
    if n < 16 or samples < 16 or len(cams) != 2 or len(traces) != 2:
        raise ValueError("two curves required")
    a, b = [resample(t, n) for t in traces]
    left, right = pv.rays(cams[0], a), pv.rays(cams[1], b)
    normal = np.cross(left[:, None], right[None])
    norm = np.linalg.norm(normal, axis=-1)
    if norm.min() < 0.15:
        raise ValueError("Inadequate angular separation")
    gap = np.abs(normal @ (cams[1].source_lps_mm - cams[0].source_lps_mm)) / norm
    u = np.linspace(0, 1, n)
    cost = 2 * (np.sqrt(1 + gap**2) - 1) + ((u[:, None] - u[None, :]) / 0.13) ** 2
    # Shortest path on a grid. Slopes of 1:2, 1:1 and 2:1 preserve order.
    total = np.full((n + 2, n + 2), np.inf)
    total[2, 2] = cost[0, 0]
    link = np.zeros((n, n), np.int8)
    for z in range(2, 2 * n - 1):
        i = np.arange(max(1, z - n + 1), min(n, z))
        j = z - i
        base = cost[i, j]
        opts = np.array(
            [
                total[i + 1, j + 1] + base,
                total[i, j + 1] + 1.5 * base + 0.32,
                total[i + 1, j] + 1.5 * base + 0.32,
            ]
        )
        link[i, j] = np.argmin(opts, axis=0)
        total[i + 2, j + 2] = np.min(opts, axis=0)
    i = j = n - 1
    path = []
    while i > 0 and j > 0:
        path.append([i, j])
        code = link[i, j]
        i -= 2 if code == 1 else 1
        j -= 2 if code == 2 else 1
    if i or j:
        raise ValueError("Broken alignment")
    path = np.array(path + [[0, 0]])[::-1]
    axis = path.mean(1)
    match = PchipInterpolator(axis, path, axis=0)(np.linspace(0, n - 1, samples))
    smooth = gaussian_filter1d(match[:, 0] - match[:, 1], 7, mode="nearest")
    smooth -= np.linspace(smooth[0], smooth[-1], samples)
    knots = np.linspace(0, n - 1, samples)[:, None] + smooth[:, None] * [0.5, -0.5]
    if np.any(np.diff(knots, axis=0) <= 0):
        raise ValueError("Non-monotone correspondence")
    xy = np.array([PchipInterpolator(np.arange(n), v, axis=0)(idx) for v, idx in zip((a, b), knots.T)])
    mid, gap = pv.midpoint(*cams, *xy)
    return xy, mid, gap


def fit_window(cameras, frames):
    rows = [correspond(cameras, curves) for curves in frames]
    xy = np.stack([o[0] for o in rows], axis=1)
    mid = np.array([o[1] for o in rows])
    initial = gaussian_filter1d(mid.mean(0), 9, axis=0, mode="nearest")
    paths = jc.solve_window(
        cameras,
        xy,
        initial,
        [{} for _ in rows],
        prior=0.002,
        temporal=0.007,
        along=0.55,
        length_weight=0.6,
    )
    return paths, xy, np.stack([o[2] for o in rows])


def summarize(cams, paths, frames):
    direct, reverse, paired = [], [], []
    for path, row in zip(paths, frames, strict=True):
        uv = [project_lps(path, c)[0] for c in cams]
        a = [cKDTree(trace).query(p)[0] for trace, p in zip(row, uv)]
        b = [cKDTree(p).query(trace)[0] for trace, p in zip(row, uv)]
        direct.append(a)
        reverse.append([x.mean() for x in b])
        paired.append(uv)
    direct = np.asarray(direct)
    return (
        dict(
            mean_px=direct.mean((0, 2)).tolist(),
            p95_px=np.percentile(direct, 95, axis=(0, 2)).tolist(),
            reverse_px=np.mean(reverse, 0).tolist(),
            per_frame_mean_px=direct.mean(2).tolist(),
            length_mm=[float(pv.arclength(x)[-1]) for x in paths],
        ),
        np.array(paired),
        direct,
    )

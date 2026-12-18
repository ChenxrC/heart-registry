"""Observed single-plane motion on a dual-view reference, with fixed ray depths."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .geometry import project_lps
from .paired_vessel import focal


def lift_motion(points, camera, reference, current, sigma=8.0):
    """Match ordered traces by arc fraction and lift the observed 2D displacement.

    Depth along the selected optical axis is inherited independently at every
    sample. No data from a different acquisition time enters this update.
    """
    uv, depth = project_lps(points, camera)
    if not np.isfinite(sigma) or sigma <= 0 or len(points) < 3:
        raise ValueError("Invalid motion sampling")
    for trace in (reference, current):
        s = trace["s"]
        if (
            len(s) < 3
            or s[0] != 0
            or not np.all(np.diff(s) > 0)
            or trace["smoothed"].shape != (len(s), 2)
            or trace["xy"].shape != (len(s), 2)
            or not np.isfinite(trace["smoothed"]).all()
        ):
            raise ValueError("Invalid ordered trace")
    _, idx = cKDTree(reference["xy"]).query(uv)
    progress = reference["s"][idx]
    # Permit pixel-scale quantization at bends, never fold the correspondence.
    ordered = np.maximum.accumulate(progress)
    if np.max(ordered - progress) > 4 or np.ptp(ordered) < 0.9 * reference["s"][-1]:
        raise ValueError("Reference curve reverses or has incomplete coverage")
    fraction = ordered / reference["s"][-1]

    def sample(trace):
        s = trace["s"]
        return np.column_stack([np.interp(fraction * s[-1], s, x) for x in trace["smoothed"].T])

    offset = gaussian_filter1d(sample(current) - sample(reference), sigma, axis=0, mode="nearest")
    basis = np.stack([camera.u_lps, camera.v_lps])
    moved = points + (offset * depth[:, None] / focal(camera)) @ basis
    projected, new_depth = project_lps(moved, camera)
    if (
        not np.allclose(new_depth, depth, rtol=0, atol=1e-6)
        or not np.allclose(projected, uv + offset, rtol=0, atol=1e-5)
        or np.any(projected < 0)
        or np.any(projected > np.array(camera.image_hw[::-1]) - 1)
    ):
        raise ValueError("Invalid fixed-depth projection")
    return moved, projected


def fit_metrics(projected, trace):
    """In-sample pixel distances, never an independent 3D validation."""
    distance, idx = cKDTree(trace["xy"]).query(projected)
    reverse = cKDTree(projected).query(trace["xy"])[0]
    progress = trace["s"][idx]
    return dict(
        mean_px=float(distance.mean()),
        p95_px=float(np.percentile(distance, 95)),
        reverse_mean_px=float(reverse.mean()),
        max_reverse_progress_px=float(np.max(np.maximum.accumulate(progress) - progress)),
    )


def motion_spline(indices, paths, camera):
    """Return a Hermite curve in native frame units for one contiguous view.

    Limit slopes in detector XY. Applying a limiter to LPS coordinates
    separately could create a depth change that was never observed.
    """
    t = np.asarray(indices, dtype=float)
    paths = np.asarray(paths, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.all(np.diff(t) == 1)
        or not np.all(t == np.floor(t))
        or paths.ndim != 3
        or paths.shape[0] != len(t)
        or paths.shape[1] < 3
        or paths.shape[2] != 3
        or not np.isfinite(paths).all()
    ):
        raise ValueError("Expected consecutive native frames and ordered 3D curves")
    uv, depth = map(np.asarray, zip(*(project_lps(p, camera) for p in paths)))
    if not np.allclose(depth, depth[0], rtol=0, atol=1e-6):
        raise ValueError("Motion interpolation requires fixed per-point depth")
    slopes = PchipInterpolator(t, uv, axis=0).derivative()(t)
    # A reflected playback must turn around with zero speed at both ends.
    slopes[[0, -1]] = 0
    basis = np.stack([camera.u_lps, camera.v_lps])
    velocity = (slopes * depth[0, :, None] / focal(camera)) @ basis
    return CubicHermiteSpline(t, paths, velocity, axis=0, extrapolate=False)

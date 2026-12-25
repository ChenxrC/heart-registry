"""Frozen-camera, root-attached transfer of candidate branches. No XA branch fitting."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d


def transfer(reference, fields, weights, elastic, roots):
    """Blend spatial differences and preserve reference edge lengths exactly."""
    reference = np.asarray(reference, float)
    roots = np.asarray(roots, float)
    fields, weights, elastic = (
        np.asarray(a, float) for a in (fields, weights, elastic)
    )
    if roots.ndim != 2 or roots.shape[1] != 3 or not len(roots):
        raise ValueError("Expected moving 3D roots")
    if reference.ndim != 2 or len(reference) < 2 or reference.shape[1] != 3:
        raise ValueError("Invalid reference path")
    if (
        fields.shape != (2, *reference.shape)
        or weights.shape != (len(roots), 2)
        or elastic.shape != (len(roots), *reference.shape)
    ):
        raise ValueError("Different curve grids")
    if (
        np.min(weights) < 0
        or np.max(weights.sum(1)) > 1.000001
        or not all(
            np.isfinite(a).all() for a in (reference, fields, weights, elastic, roots)
        )
    ):
        raise ValueError("Invalid motion")
    lengths = np.linalg.norm(np.diff(reference, axis=0), axis=1)
    if lengths.min() < 1.0e-6:
        raise ValueError("Degenerate curve edge")
    disp = np.einsum("ti,ink->tnk", weights, fields) + elastic
    disp = gaussian_filter1d(disp, 1.6, axis=1, mode="nearest")
    vectors = np.diff(reference[None] + disp, axis=1)
    norm = np.linalg.norm(vectors, axis=2)
    if np.min(norm / lengths) < 0.15:
        raise ValueError("Collapsed transported edge")
    increments = vectors * (lengths / norm)[:, :, None]
    motion = np.zeros((len(roots), len(reference), 3))
    motion[:, 1:] = np.cumsum(increments, axis=1)
    motion += roots[:, None, :]
    return motion


def predict(s, arm):
    e, traj, steps, times, curves, mains = s["motion"]
    p = arm["line"]
    reference = (p - s["line"].mean(0))[:, ::-1]
    root = arm["root"]
    np.testing.assert_allclose(reference[0], e.x[root], atol=1.0e-4)
    fields = np.stack([s["warp"][ph](p)[:, ::-1] for ph in (45, 69)])
    w = np.stack([traj.at(t)[1] for t in times])
    solid = e.solid
    rbf = np.exp(-0.5 * cdist(reference, solid.sites, "sqeuclidean") / solid.radius**2)
    c = (traj.spline(times)[:, 5:] @ solid.coeff.T).reshape(len(times), -1, 3)
    elastic = np.einsum("nm,tmk->tnk", rbf, c)
    y = transfer(reference, fields, w, elastic, curves[:, root])
    projected = np.stack([traj.project(x) for x in y])
    np.testing.assert_allclose(projected[:, :, 0], mains[:, :, root], atol=1.0e-6)
    np.testing.assert_allclose(y[:, 0], curves[:, root], atol=1.0e-8)
    disp = e.geo.display_delta(y) + e.geo.centers.mean(0)
    static = e.geo.display_delta(reference) + e.geo.centers.mean(0)
    geometry = dict(
        tip_max_shift_mm=float(np.linalg.norm(y[:, -1] - reference[-1], axis=1).max()),
        tip_step_max_mm=float(
            np.max(np.linalg.norm(np.diff(y[::8, -1], axis=0), axis=1))
        ),
        root_error_mm=float(np.max(np.linalg.norm(y[:, 0] - curves[:, root], axis=1))),
        max_length_error_mm=float(
            np.max(
                np.abs(
                    np.linalg.norm(np.diff(y, axis=1), axis=2).sum(1)
                    - np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
                )
            )
        ),
    )
    return y, projected, disp, static, geometry

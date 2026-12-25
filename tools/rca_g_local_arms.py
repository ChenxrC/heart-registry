"""Rigid side-track transport under a prescribed CTA trunk deformation.

XYZ units are millimetres. Only geometry() returns reportable scalar diagnostics.
The side track inherits the local change in trunk direction. A tangent alone
cannot determine torsion or independent motion of a daughter vessel.
"""

import numpy as np


def _polyline(points):
    path = np.asarray(points, dtype=float)
    if (
        path.ndim != 2
        or path.shape[1] != 3
        or len(path) < 2
        or not np.isfinite(path).all()
    ):
        raise ValueError("Expected a finite 3-D polyline")
    edges = np.diff(path, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths < 1.0e-8):
        raise ValueError("Repeated polyline samples")
    return path, edges / lengths[:, None], lengths


def _pair(curve, warped):
    a, b = _polyline(curve), _polyline(warped)
    if a[0].shape != b[0].shape:
        raise ValueError("Expected one-to-one trunk correspondence")
    return a, b


def _tangent(directions, i):
    if i == 0:
        return directions[0]
    if i == len(directions):
        return directions[-1]
    # Give both incident directions the same influence regardless of edge lengths.
    t = directions[i - 1] + directions[i]
    norm = np.linalg.norm(t)
    if norm < 1.0e-8:
        raise ValueError("Undefined tangent at a reversing cusp")
    return t / norm


def _rotate(points, source, target):
    axis = np.cross(source, target)
    sine = np.linalg.norm(axis)
    cosine = np.clip(source @ target, -1.0, 1.0)
    if sine < 1.0e-12:
        if cosine >= 0:
            return points
        # Antipodal tangents have infinitely many shortest rotations. Fix an
        # orthogonal axis deterministically without consulting arm geometry.
        axis = np.cross(source, np.eye(3)[np.argmin(abs(source))])
        axis /= np.linalg.norm(axis)
        return 2.0 * (points @ axis)[:, None] * axis - points
    axis /= sine
    return (
        cosine * points
        + sine * np.cross(axis, points)
        + (1.0 - cosine) * (points @ axis)[:, None] * axis
    )


def transport(curve, warped, arm, root_index):
    """Move one arm about the same trunk index by the minimum tangent rotation."""
    (p, u, _), (q, v, _) = _pair(curve, warped)
    a, _, _ = _polyline(arm)
    if (
        isinstance(root_index, (bool, np.bool_))
        or not isinstance(root_index, (int, np.integer))
        or not 0 <= root_index < len(p)
    ):
        raise ValueError("Invalid trunk root index")
    i = int(root_index)
    if np.linalg.norm(a[0] - p[i]) > 1.0e-6:
        raise ValueError("Detached side track")
    moved = _rotate(a - a[0], _tangent(u, i), _tangent(v, i)) + q[i]
    moved[0] = q[i]
    return moved


def geometry(curve, warped):
    """Return signed total length change and absolute per-edge strain in percent.

    Tangent change is the largest angle between corresponding directed edges.
    Nonrigid RMS removes the best proper rigid motion, with equal point weights.
    """
    (p, u, before), (q, v, after) = _pair(curve, warped)
    strain = 100.0 * np.abs(after / before - 1.0)
    angles = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.sum(u * v, axis=1))
    x, y = p - p.mean(axis=0), q - q.mean(axis=0)
    # Row-vector Kabsch. In a rank-deficient fit the rotation may be ambiguous,
    # but its residual on the measured samples remains defined.
    left, _, right_t = np.linalg.svd(x.T @ y)
    if np.linalg.det(left @ right_t) < 0:
        left[:, -1] *= -1
    residual = x @ (left @ right_t) - y
    return dict(
        max_mm=float(np.linalg.norm(q - p, axis=1).max()),
        length_change_pct=float((after.sum() / before.sum() - 1.0) * 100.0),
        strain_p95_pct=float(np.percentile(strain, 95)),
        strain_max_pct=float(strain.max()),
        max_tangent_deg=float(np.degrees(angles.max())),
        nonrigid_rms_mm=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
    )

"""Single-view overlap risk for a moving, rooted coronary tree.

The score measures a fraction of the 3D trunk arc, not a pixel area. Each
sample represents half of each neighbouring edge. A sample is flagged if
its projected display disc touches a nonlocal projected disc. Discs are
sampled only at the supplied vertices. The approximation assumes dense
centreline sampling, small tubes and nearly square detector pixels.
Perspective overlap does not imply physical intersection or loss of contrast.
"""

import numpy as np
from scipy.spatial.distance import cdist

if __package__:
    from .rca_g_forest import radius
else:
    from rca_g_forest import radius


SELF_GAP_MM = 20.0
LOCAL_RADII = 3.0


def _arc(x):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]


def _layout(ref, roots, curves):
    if "M" not in ref or set(curves) != set(ref) or set(roots) != set(ref) - {"M"}:
        raise ValueError("Expected M and direct branches with matching attachments")
    names = ["M", *roots]
    x = {k: np.asarray(ref[k], float) for k in names}
    y = {k: np.asarray(curves[k], float) for k in names}
    frames = len(y["M"]) if y["M"].ndim == 3 else 0
    for k in names:
        if (
            not frames
            or x[k].ndim != 2
            or x[k].shape[1] != 3
            or len(x[k]) < 2
            or y[k].shape != (frames, *x[k].shape)
            or not np.isfinite(x[k]).all()
            or not np.isfinite(y[k]).all()
            or _arc(x[k])[-1] <= 0
        ):
            raise ValueError(
                f"Expected finite reference and matching time samples for {k}"
            )
    s = _arc(x["M"])
    trunk_gap = np.abs(s[:, None] - s)
    gaps = [trunk_gap]
    for k, j in roots.items():
        if not isinstance(j, (int, np.integer)) or not 0 <= j < len(s):
            raise ValueError(f"Invalid attachment for {k}")
        if (
            np.linalg.norm(x[k][0] - x["M"][j]) > 0.01
            or np.linalg.norm(y[k][:, 0] - y["M"][:, j], axis=1).max() > 0.01
        ):
            raise ValueError(f"Detached branch {k}")
        # Unique tree path from each trunk sample through the shared root.
        gaps.append(trunk_gap[:, j : j + 1] + _arc(x[k])[None])
    radii = np.concatenate([np.full(len(x[k]), radius(k)) for k in names])
    nonlocal_pairs = np.hstack(gaps) > LOCAL_RADII * (radius("M") + radii)
    return (
        np.concatenate([y[k] for k in names], axis=1),
        radii,
        trunk_gap,
        nonlocal_pairs,
    )


def _camera(matrix):
    p = np.asarray(matrix, float)
    if (
        p.shape != (3, 4)
        or not np.isfinite(p).all()
        or np.linalg.matrix_rank(p[:, :3]) != 3
    ):
        raise ValueError("Expected a finite 3x4 pinhole matrix")
    p = p / np.linalg.norm(p[2, :3])
    # Remove principal point and skew without imposing a handedness convention.
    horizontal = np.cross(p[1, :3], p[2, :3])
    fx = abs(p[0, :3] @ horizontal) / np.linalg.norm(horizontal)
    return p, fx


def measure(ref, roots, curves, matrix):
    """Return JSON-friendly per-frame arrays for one projection in preview pixels.

    ref[k] is (N,3) in centred CTA mm, curves[k] is (T,N,3). The main self
    test uses a >20 mm *reference* arc gap. The branch test excludes samples
    closer along the reference tree than three times the sum of display
    radii. any_fraction is the union, so a multiply covered point counts once.
    The two *_near_fraction results use the shorter three-radii rule for
    the trunk as well, to show sensitivity to neighbouring foreshortening.

    foreshortening divides total projected arc by the 3D arc weighted with
    local detector scale fx/depth. The ratio can slightly exceed one under
    perspective or anisotropy. No clipping to a finite image window is applied.
    """
    p, fx = _camera(matrix)
    points, radii, trunk_gap, nonlocal_pairs = _layout(ref, roots, curves)
    n = len(trunk_gap)
    homogeneous = points @ p[:, :3].T + p[:, 3]
    depth = homogeneous[..., 2]
    if np.min(depth) <= 0:
        raise ValueError("Expected positive camera depth")
    xy = homogeneous[..., :2] / depth[..., None]
    scale = fx / depth
    projected_radii = scale * radii
    edges = np.linalg.norm(np.diff(points[:, :n], axis=1), axis=-1)
    length = edges.sum(1)
    if np.any(length <= 0):
        raise ValueError("Collapsed trunk")
    weights = np.zeros((len(points), n))
    weights[:, 1:] += edges * 0.5
    weights[:, :-1] += edges * 0.5
    projected_length = np.linalg.norm(np.diff(xy[:, :n], axis=1), axis=-1).sum(1)
    ratio = projected_length / np.sum(weights * scale[:, :n], axis=1)
    weights /= length[:, None]
    far = trunk_gap > SELF_GAP_MM
    scores = []
    for u, r, w in zip(xy, projected_radii, weights, strict=True):
        contacts = cdist(u[:n], u, metric="sqeuclidean") <= (r[:n, None] + r) ** 2
        trunk = (contacts[:, :n] & far).any(1)
        contacts &= nonlocal_pairs
        shorter_gap = contacts[:, :n].any(1)
        branch = contacts[:, n:].any(1)
        scores.append(
            np.stack([trunk, branch, trunk | branch, shorter_gap, shorter_gap | branch])
            @ w
        )
    keys = (
        "self_fraction",
        "branch_fraction",
        "any_fraction",
        "self_near_fraction",
        "any_near_fraction",
    )
    return {
        **{
            name: values.tolist()
            for name, values in zip(keys, np.clip(scores, 0.0, 1.0).T, strict=True)
        },
        "projected_length_px": projected_length.tolist(),
        "foreshortening": ratio.tolist(),
    }

"""Relative detector motion on open hand-drawn arcs and projected triangles."""

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares

from . import attachment as at
from . import fixed_vessel as fv
from . import fused_motion as fm
from . import surface_motion as sm
from .geometry import project_lps


def fan(uv, segments, center, directions, depth=None):
    """Outermost ray hit. Never bridge the gap between the endpoints of an arc."""
    x, y = (np.asarray(uv) - center).T
    i, j = np.asarray(segments).T
    rad = np.full(len(directions), np.nan)
    indices = []
    weights = []
    rows = []
    for r, (dx, dy) in enumerate(directions):
        h = y * dx - x * dy
        keep = ((h[i] <= 0) & (h[j] > 0)) | ((h[j] <= 0) & (h[i] > 0))
        a, b = i[keep], j[keep]
        if not len(a):
            continue
        t = h[a] / (h[a] - h[b])
        p = x * dx + y * dy
        q = (1 - t) * p[a] + t * p[b]
        k = np.argmax(q)
        if q[k] <= 0:
            continue
        rad[r] = q[k]
        if depth is not None:
            pair = [a[k], b[k]]
            w = np.array([1 - t[k], t[k]]) / np.asarray(depth)[pair]
            indices.extend(pair)
            weights.extend(w / w.sum())
            rows.extend([r, r])
    return rad, sparse.csr_matrix((weights, (rows, indices)), shape=(len(rad), len(uv)))


def radial_motion(ref, faces, cam, arcs, reverse, n=48):
    uv, depth = project_lps(ref, cam)
    center = fv.pixels(uv, reverse).mean(0)
    t = np.arange(n) * 2 * np.pi / n
    rays = np.column_stack((np.cos(t), np.sin(t)))
    segments = np.column_stack((faces.ravel(), np.roll(faces, 1, axis=1).ravel()))

    def silhouette(x):
        v, z = project_lps(x, cam)
        return fan(fv.pixels(v, reverse), segments, center, rays, z)

    base, M = silhouette(ref)
    measurements = np.stack(
        [
            fan(arc, np.column_stack((np.arange(len(arc) - 1), np.arange(1, len(arc)))), center, rays)[
                0
            ]
            for arc in arcs
        ]
    )
    ok = (np.isfinite(measurements).sum(0) >= len(arcs) - 1) & np.isfinite(base)
    if ok.sum() < n // 2:
        raise ValueError("Insufficient observed radial sectors")
    M = M[ok]
    obs = measurements[:, ok]
    Y = obs - np.nanmean(obs, axis=0)
    # No unconstrained displacement along the beam. In-plane radial observations only.
    U = fm.local_modes(ref, M, width=32.0, scale=3.0)
    normal = np.asarray(cam.n_lps)
    U -= np.einsum("mni,i->mn", U, normal)[:, :, None] * normal
    jac = fm.detector_jacobian(M @ ref, cam)
    if reverse:
        jac[:, 0] *= -1
    J = np.einsum("ij,ijk->ik", rays[ok], jac)
    A = np.stack([np.sum(J * (M @ u), axis=1) for u in U], axis=1)
    coef = fm.solve(A, Y, np.full(Y.shape[1], 3.0), prior=1.0, temporal=0.7)
    shift = np.einsum("tm,mij->tij", coef, U)
    for scale in [1.0, 0.75, 0.5, 0.25, 0.125]:
        samples = ref + scale * shift
        try:
            quality = [sm.mesh_quality(ref, x, faces) for x in samples]
            break
        except ValueError:
            pass
    else:
        raise ValueError("Unusable S7 displacement")
    pred = np.stack([silhouette(x)[0][ok] for x in samples])
    if not np.isfinite(pred).all():
        raise ValueError("Missing predicted radii")

    def avg(a):
        return float(np.nanmean(np.abs(a)))

    stats = dict(
        center=center.tolist(),
        sectors=int(ok.sum()),
        available=int(np.isfinite(obs).sum()),
        scale=scale,
        area_ratio=quality,
        static_absolute_px=avg(obs - base[ok]),
        fit_absolute_px=avg(obs - pred),
        static_motion_px=avg(Y),
        fit_motion_px=avg(Y - (pred - pred.mean(0))),
        reference_difference_mm=float(np.max(np.abs(samples.mean(0) - ref))),
    )
    # Fixed detector-coordinate quadrants. No filtering or reselection by residuals.
    quadrant = (np.floor((t[ok] + np.pi / 4) / (np.pi / 2)).astype(int)) % 4
    stats["by_direction"] = {}
    for j, name in enumerate(("right", "lower", "left", "upper")):
        part = quadrant == j
        if part.any():
            stats["by_direction"][name] = dict(
                n=int(np.isfinite(obs[:, part]).sum()),
                static_absolute_px=avg((obs - base[ok])[:, part]),
                fit_absolute_px=avg((obs - pred)[:, part]),
                fit_motion_px=avg((Y - (pred - pred.mean(0)))[:, part]),
            )
    return samples, stats


def surface_trial(ref, faces, cam, paths, edge, ys, reverse):
    """Diagnostic only. The vessel and cameras are not fit to the heart."""
    query = at.Surface(ref, faces).query
    points = paths[:, ::20].reshape(-1, 3)

    def residual(delta):
        uv = fv.pixels(project_lps(ref + delta, cam)[0], reverse)
        edge_err = sm.left_contour(uv, faces, ys) - np.nanmean(edge, axis=0)
        return np.r_[(query(points - delta)[0] - 1.5) / 3, edge_err / 4, delta / 5]

    result = least_squares(
        residual,
        np.zeros(3),
        loss="soft_l1",
        bounds=(-15, 15),
        max_nfev=40,
        jac="3-point",
        diff_step=0.0001,
    )
    if not result.success:
        raise ValueError("Contact diagnostic failed")
    return result.x

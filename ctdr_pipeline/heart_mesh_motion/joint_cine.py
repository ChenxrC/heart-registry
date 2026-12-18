"""Conditional, asynchronous two-view reconstruction. Units are model mm and native pixels."""

import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.sparse.linalg import factorized, spsolve
from scipy.spatial import cKDTree

from . import paired_vessel as pv
from .branch_phase import correlation
from .geometry import project_lps


def time_map(x, y, check1, check2):
    """Register a selected pair of short windows. Endpoints and order are fixed."""
    x, y, check1, check2 = map(lambda v: np.asarray(v, float), (x, y, check1, check2))
    if (
        x.ndim != 1
        or len(x) < 6
        or any(
            v.shape != x.shape or not np.isfinite(v).all() or v.std() < 1e-7
            for v in (x, y, check1, check2)
        )
    ):
        raise ValueError("Need equal, varying signals for at least six frames")
    t = np.arange(len(x), dtype=float)
    standard = (x - x.mean()) / x.std()
    f = PchipInterpolator(t, (y - y.mean()) / y.std(), extrapolate=False)

    def solve(skip=-1):
        def loss(interior):
            d = np.r_[0.0, interior, 0.0]
            residual = standard - f(t + d)
            return (
                np.sum(residual[t != skip] ** 2)
                + 0.2 * (d @ d)
                + 0.45 * np.sum(np.diff(d) ** 2)
                + 0.25 * np.sum(np.diff(d, 2) ** 2)
            )

        fit = minimize(
            loss,
            np.zeros(len(t) - 2),
            method="SLSQP",
            bounds=[(-0.65, 0.65)] * (len(t) - 2),
            constraints={"type": "ineq", "fun": lambda d: 0.45 - np.abs(np.diff(np.r_[0.0, d, 0.0]))},
            options={"ftol": 1e-10, "maxiter": 100},
        )
        out = t + np.r_[0.0, fit.x, 0.0]
        if not fit.success or not np.all(np.isfinite(out)) or np.min(np.diff(out)) < 0.549999:
            raise ValueError("Non-monotone or unsuccessful time fit")
        return out

    mapped = solve()
    omitted = np.array([solve(i)[i] for i in range(len(t))])
    metrics = dict(
        fixed_r=correlation(x, y),
        warped_r=correlation(x, f(mapped)),
        fixed_check_r=correlation(check1, check2),
        warped_check_r=correlation(check1, PchipInterpolator(t, check2)(mapped)),
        omitted_term_r=correlation(x, f(omitted)),
        shift_frames=(mapped - t).tolist(),
        max_shift_frames=float(np.max(np.abs(mapped - t))),
    )
    # Only recommend the correction when both diagnostics move in the same direction.
    metrics["prefer_warp"] = bool(
        metrics["omitted_term_r"] > metrics["fixed_r"]
        and metrics["warped_check_r"] > metrics["fixed_check_r"]
    )
    return mapped, metrics


def ordered_xy(trace, guide):
    """Use the previous view fit solely to recover order along the native skeleton."""
    trace, guide = np.asarray(trace, float), np.asarray(guide, float)
    s = pv.arclength(trace)
    u = s[cKDTree(trace).query(guide)[1]]
    if np.max(np.maximum.accumulate(u) - u) > 5 or np.ptp(u) < 0.9 * s[-1]:
        raise ValueError("Insufficient or reversed skeleton coverage")
    u = np.maximum.accumulate(u)
    u[[0, -1]] = [0.0, s[-1]]
    xy = np.column_stack([np.interp(u, s, v) for v in trace.T])
    return gaussian_filter1d(xy, 3.0, axis=0, mode="nearest")


def screen_contact(cameras, curves, xy, supported):
    """Only accept a contact supported in both views and close in ray space and order."""
    if not supported or any(x is None for x in xy):
        return dict(used=False, reason="missing_side_support")
    pts = np.asarray(xy, float)
    index = [int(cKDTree(tr).query(pt)[1]) for tr, pt in zip(curves, pts)]
    _, gap = pv.midpoint(*cameras, pts[:1], pts[1:])
    mismatch = abs(index[0] - index[1]) / (len(curves[0]) - 1)
    reason = "ray_gap" if gap[0] > 4 else "order" if mismatch > 0.05 else "supported"
    return dict(
        used=reason == "supported",
        reason=reason,
        indices=index,
        index=int(round(np.mean(index))),
        xy=pts.tolist(),
        order_difference=mismatch,
        ray_gap_mm=float(gap[0]),
    )


def _d2(n):
    return sparse.diags(
        [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n), format="csr"
    )


def solve_window(
    cameras, observed, reference, anchors, *, prior=0.005, temporal=0.016, along=0.25, length_weight=0.0
):
    """Simultaneously solve for all 3D displacements around a static reference.

    Minimize point-to-ray distances in both cameras. A sample can slide more
    easily along the observed trunk than across it, except at endpoints.
    Second differences act on displacements, leaving the base curvature intact.
    """
    observed = np.asarray(observed, float)
    reference = np.asarray(reference, float)
    if (
        len(cameras) != 2
        or observed.ndim != 4
        or observed.shape[0] != 2
        or observed.shape[-1] != 2
        or not np.isfinite(observed).all()
        or not np.isfinite(reference).all()
        or reference.shape != (observed.shape[2], 3)
        or len(anchors) != observed.shape[1]
        or prior < 0
        or temporal < 0
        or not 0 < along <= 1
        or not np.isfinite(length_weight)
        or length_weight < 0
    ):
        raise ValueError("Invalid joint motion inputs")
    _, frames, n, _ = observed.shape
    if frames < 3 or n < 5:
        raise ValueError("Insufficient samples")
    data = np.zeros((frames, n, 3, 3))
    rhs = np.zeros((frames, n, 3))
    all_rays = []
    for k, cam in enumerate(cameras):
        origin = cam.source_lps_mm

        def projectors(xy):
            direction = pv.rays(cam, xy)
            direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
            return direction, np.eye(3) - direction[..., :, None] * direction[..., None, :]

        dirs, block = projectors(observed[k])
        all_rays.append(dirs)
        tangent = np.gradient(gaussian_filter1d(dirs, 7, axis=1), axis=1)
        tangent -= np.sum(tangent * dirs, axis=2, keepdims=True) * dirs
        tangent /= np.maximum(1e-9, np.linalg.norm(tangent, axis=2, keepdims=True))
        tangent[:, [0, -1]] = 0
        block -= (1 - along) * tangent[..., :, None] * tangent[..., None, :]
        for f, contacts in enumerate(anchors):
            for mark in contacts.values():
                if mark["used"]:
                    _, extra = projectors(np.asarray(mark["xy"][k], float))
                    block[f, mark["index"]] += 3.0 * extra
        data += block
        rhs += np.einsum("tnij,nj->tni", block, origin - reference)
    if np.linalg.norm(np.cross(*all_rays), axis=-1).min() < 0.15:
        raise ValueError("Inadequate angular separation")
    ids = np.arange(frames * n)
    H = sparse.bsr_matrix(
        (data.reshape(-1, 3, 3), ids, np.arange(len(ids) + 1)), shape=(3 * len(ids),) * 2
    )
    ds, dt = _d2(n), _d2(frames)
    smooth = (
        2200 * sparse.kron(sparse.eye(frames), ds.T @ ds)
        + temporal * sparse.kron(dt.T @ dt, sparse.eye(n))
        + prior * sparse.eye(n * frames)
    )
    system = (H + sparse.kron(smooth, sparse.eye(3))).tocsc()
    delta = spsolve(system, rhs.ravel()).reshape(frames, n, 3)
    if length_weight:
        # Local/global iteration. Penalize changes in segment length but allow
        # each segment to rotate. The zero-weight path above is the original fit.
        d = sparse.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n))
        D = sparse.kron(sparse.kron(sparse.eye(frames), d), sparse.eye(3), format="csr")
        solve = factorized((system + length_weight * (D.T @ D)).tocsc())
        rest = np.diff(reference, axis=0)
        lengths = np.linalg.norm(rest, axis=-1, keepdims=True)
        for _ in range(30):
            edges = rest + np.diff(delta, axis=1)
            target = edges * lengths / np.maximum(1e-10, np.linalg.norm(edges, axis=-1, keepdims=True))
            update = solve(rhs.ravel() + length_weight * (D.T @ (target - rest).ravel())).reshape(
                delta.shape
            )
            change = np.max(np.abs(update - delta))
            delta = update
            if change < 1e-5:
                break
    paths = reference + delta
    if not np.isfinite(paths).all():
        raise ValueError("Nonfinite 3D joint solution")
    for cam in cameras:
        depth = project_lps(paths.reshape(-1, 3), cam)[1]
        if (
            depth.min() <= 0
            or depth.max() >= (cam.detector_center_lps_mm - cam.source_lps_mm) @ cam.n_lps
        ):
            raise ValueError("Joint solution outside imaging volume")
    return paths

"""S7 surface motion subspace and asynchronous RCA-conditioned soft constraints."""

import numpy as np
from scipy import sparse
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import paired_vessel as pv
from .geometry import project_lps


def motion_prior(samples, energy=0.95):
    """Spatial modes in model mm per training standard deviation. No shared clock."""
    x = np.asarray(samples, float)
    if x.ndim != 3 or x.shape[0] < 3 or x.shape[-1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected at least three corresponding surfaces")
    ref = x.mean(0)
    centered = (x - ref).reshape(len(x), -1)
    values, q = np.linalg.eigh(centered @ centered.T)
    values = np.maximum(0, values[::-1])
    if values[0] < 1e-10 or not 0 < energy <= 1:
        raise ValueError("No usable motion or invalid energy")
    ratio = values / values.sum()
    count = min(1 + int(np.searchsorted(np.cumsum(ratio), energy)), int((ratio > 1e-9).sum()))
    basis = q[:, ::-1][:, :count].T @ centered / np.sqrt(len(x) - 1)
    return ref, basis.reshape(count, *ref.shape), ratio


def detector_jacobian(x, cam):
    """Derivative of projection including magnification changes along the ray."""
    uv, z = project_lps(x, cam)
    return (
        pv.focal(cam)[None, :, None] * np.stack((cam.u_lps, cam.v_lps))[None, :, :]
        - (uv - cam.principal_xy_px)[:, :, None] * cam.n_lps
    ) / z[:, None, None]


def arc_support(base, faces, cam, ys, *, right=False):
    """Outer mesh intersection per detector row, as a 3D edge interpolant."""
    uv, z = project_lps(base, cam)
    i, j = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    x, y = uv.T
    lo, hi = np.minimum(y[i], y[j]), np.maximum(y[i], y[j])
    rows, cols, weights = [], [], []
    for r, yy in enumerate(ys):
        mask = (lo <= yy) & (hi > yy)
        a, b = i[mask], j[mask]
        if not len(a):
            raise ValueError("Reference row outside silhouette")
        u = (yy - y[a]) / (y[b] - y[a])
        k = (np.argmax if right else np.argmin)(x[a] + u * (x[b] - x[a]))
        # Perspective-correct barycentric weights.
        w = np.array([(1 - u[k]) / z[a[k]], u[k] / z[b[k]]])
        rows.extend([r, r])
        cols.extend([a[k], b[k]])
        weights.extend(w / w.sum())
    return sparse.csr_matrix((weights, (rows, cols)), shape=(len(ys), len(base)))


def smooth_spline(frames):
    t = np.arange(len(frames))
    vel = PchipInterpolator(t, frames, axis=0)(t, 1)
    vel[[0, -1]] = 0.0
    return CubicHermiteSpline(t, frames, vel, axis=0), vel


def observations(ref, faces, cams, paths, xy, edge, ys, train, *, right=False):
    """Only near-surface RCA locations get soft motion links, never a static snap."""
    distance, nearest = cKDTree(ref).query(paths[train].mean(0))
    keep = np.where((distance <= 6.0) & (np.arange(len(distance)) % 8 == 0))[0]
    if len(keep) < 12:
        raise ValueError("Too few local RCA supports")
    support = arc_support(ref, faces, cams[0], ys, right=right)
    indices = nearest[keep]
    select = sparse.csr_matrix(
        (np.ones(len(keep)), (np.arange(len(keep)), indices)), shape=(len(keep), len(ref))
    )
    M = sparse.vstack((select, support), format="csr")
    # Native S1 and S2 data are translated to their own stationary backgrounds.
    delta = xy[:, :, keep] - xy[:, train][:, :, keep].mean(axis=1, keepdims=True)
    edge = edge - np.nanmean(edge[train], axis=0)
    target = np.concatenate((delta.transpose(1, 2, 0, 3).reshape(len(paths), -1), edge), axis=1)
    weights = np.exp(-0.5 * (distance[keep] / 5.0) ** 2)
    scale = np.r_[np.repeat(weights, 4), np.ones(len(ys)) * 2.0]
    jac = np.concatenate([detector_jacobian(ref[indices], cam) for cam in cams], axis=1)
    arc_jac = detector_jacobian(support @ ref, cams[0])[:, 0, :]
    return M, target, scale, jac, arc_jac, keep, distance


def design(modes, M, jac, arc_jac):
    v = (M @ modes.transpose(1, 2, 0).reshape(M.shape[1], -1)).reshape(M.shape[0], 3, -1)
    A = np.einsum("ijk,ikp->ijp", jac, v[: len(jac)]).reshape(-1, len(modes))
    return np.vstack((A, np.einsum("ik,ikp->ip", arc_jac, v[len(jac) :])))


def local_modes(ref, M, width=28.0, scale=2.0):
    centers = []
    for p in M @ ref:
        if not centers or np.min(np.linalg.norm(np.asarray(centers) - p, axis=1)) > 18.0:
            centers.append(p)
    g = np.exp(-0.5 * (cdist(centers, ref) / width) ** 2)
    g /= np.maximum(1.0, np.linalg.norm(g, axis=0))
    return (scale * g[:, None, :, None] * np.eye(3)[None, :, None, :]).reshape(-1, len(ref), 3)


def solve(A, targets, weights, prior=3.0, temporal=0.65):
    """Robust detector-space fit with a zero-mean temporal trajectory."""
    n, p = len(targets), A.shape[1]
    if (
        not np.isfinite(A).all()
        or n < 3
        or prior <= 0
        or temporal < 0
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.any(weights > 0)
    ):
        raise ValueError("Invalid motion solve")
    valid = np.isfinite(targets)
    y = np.where(valid, targets, 0.0)
    if not (valid & (weights > 0)).any():
        raise ValueError("No usable observations")
    # Each frame can be withheld from both fitting and centering.
    dt = np.diff(np.eye(n), 2, axis=0)
    reg = np.kron(prior * np.eye(n) + temporal * (dt.T @ dt), np.eye(p))
    coefficient = np.zeros((n, p))
    for _ in range(6):
        residual = (coefficient @ A.T - y) / 7.0
        w = valid * weights / (1.0 + residual**2) ** 0.5 / 49.0
        normal = reg.copy()
        for i, row in enumerate(w):
            sl = slice(i * p, (i + 1) * p)
            normal[sl, sl] += A.T @ (A * row[:, None])
        rhs = (y * w) @ A
        coefficient = np.linalg.solve(normal, rhs.ravel()).reshape(n, p)
        coefficient -= coefficient[valid.any(axis=1)].mean(axis=0)
    return coefficient


def actual_motion(points, support, ref, cams, n, train):
    """Project the deformed samples nonlinearly before measuring discrepancies."""
    adapted = np.stack([support @ x for x in points])
    native = np.array([np.stack([project_lps(x, cam)[0] for cam in cams]) for x in adapted])
    relative = native - native[train].mean(axis=0)
    main = relative[:, :, :n].transpose(0, 2, 1, 3).reshape(len(points), -1)
    return np.column_stack((main, relative[:, 0, n:, 0]))


def residuals(error, rows):
    # Distances of surface motion from apparent vessel motion, NOT lumen TRE.
    delta = error[:, :-rows].reshape(len(error), -1, 2, 2)
    return dict(
        near_rca_px=np.linalg.norm(delta, axis=-1).mean(axis=(0, 1)).tolist(),
        edge_sample_x_px=float(np.nanmean(np.abs(error[:, -rows:]))),
    )


def fit_series(samples, faces, cams, paths, xy, edge, ys, *, right=False, fold_paths=None):
    """No S7 time alignment. XA-only control uses the same static template."""
    ref, basis, ratio = motion_prior(samples)
    if (
        xy.shape != (2, len(paths), paths.shape[1], 2)
        or not np.isfinite(xy).all()
        or edge.shape != (len(paths), len(ys))
        or np.min(np.isfinite(edge).sum(0)) < 2
    ):
        raise ValueError("Insufficient or incompatible XA measurements")
    series = {}
    report = dict(
        mode_fraction=ratio.tolist(),
        count=len(basis),
        explained=float(ratio[: len(basis)].sum()),
        weight=3.0,
        acceleration=0.65,
    )
    names = ["static", "xa", "joint"]
    held = {key: [] for key in names}
    report["full"] = {}
    for omit in [-1, *range(1, len(paths) - 1)]:
        train = np.arange(len(paths)) != omit
        # When provided, each support path is triangulated without temporal smoothing.
        links = paths if omit < 0 or fold_paths is None else fold_paths
        M, Y, w, J, Je, keep, distance = observations(
            ref, faces, cams, links, xy, edge, ys, train, right=right
        )
        local = local_modes(ref, M)
        if omit < 0:
            report.update(
                indices=keep.tolist(),
                distance_mm=distance[keep].tolist(),
                max_nearest_mm=float(distance.max()),
                local_modes=len(local),
            )
        for name in names:
            if name == "static":
                points = np.broadcast_to(ref, (len(paths), *ref.shape))
                coef = np.empty((len(paths), 0))
            else:
                U = local if name == "xa" else np.concatenate((basis, local))
                A = design(U, M, J, Je)
                used = Y.copy()
                used[~train] = np.nan
                coef = solve(A, used, w)
                points = ref + np.einsum("tm,mij->tij", coef, U)
            prediction = actual_motion(points, M, ref, cams, len(keep), train)
            if omit >= 0:
                held[name].append(
                    dict(s1=18 + omit, links=len(keep), **residuals((prediction - Y)[[omit]], len(ys)))
                )
                continue
            series[name] = points
            report["full"][name] = dict(
                coefficients=coef.tolist(), **residuals(prediction - Y, len(ys))
            )
            if name == "joint":
                component = np.einsum("tm,mij->tij", coef[:, : len(basis)], basis)
                report["prior_component_rms_mm"] = float(np.sqrt(np.mean((component**2).sum(-1))))
    report["omitted"] = held
    report["internal_frame_means"] = {
        name: {
            k: np.mean([x[k] for x in rows], axis=0).tolist()
            for k in ["near_rca_px", "edge_sample_x_px"]
        }
        for name, rows in held.items()
    }
    report["xa_joint_rms_difference_mm"] = float(
        np.sqrt(np.mean(((series["xa"] - series["joint"]) ** 2).sum(-1)))
    )
    return ref, series, report

"""Single-view CTA centreline deformation. All coordinates stay in memory.

The same robust image loss and 3-D displacement priors apply to translation,
rigid motion, and local splines. No held image or landmark is needed by fit().
"""

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def _segments(path):
    """Clip to the preview in detector coordinates and retain endpoint weights."""
    a = path[:-1]
    v = np.diff(path, axis=0)
    lower, upper = 62.0, np.nextafter(450.0, 0.0)
    parallel = v == 0
    invalid = np.any(parallel & ((a < lower) | (a > upper)), axis=1)
    den = np.where(parallel, 1.0, v)
    x, y = (lower - a) / den, (upper - a) / den
    start = np.maximum(0.0, np.where(parallel, -np.inf, np.minimum(x, y)).max(axis=1))
    end = np.minimum(1.0, np.where(parallel, np.inf, np.maximum(x, y)).min(axis=1))
    length = (end - start) * np.linalg.norm(v, axis=1)
    ids = np.flatnonzero(~invalid & (length > 1.0e-7))
    length = length[ids]
    if not len(ids):
        raise ValueError("No visible samples")
    low, high = start[ids, None], end[ids, None]
    p = a[ids] + v[ids] * low
    q = a[ids] + v[ids] * high
    d = np.r_[0.0, length.cumsum()]
    # Sample without connecting disconnected portions of the detector crop.
    n = max(2, int(np.ceil(d[-1] / 2.5)))
    t = (np.arange(n) + 0.5) * d[-1] / n
    j = np.minimum(np.searchsorted(d, t, side="right") - 1, len(ids) - 1)
    h = ((t - d[j]) / length[j])[:, None]
    weight = (
        (0.25 + 0.75 * np.minimum(np.minimum(t, d[-1] - t) / 12.0, 1.0)) * d[-1] / n
    )
    return p, q, ids, low, high, j, h, weight


def _matches(points, a, b, weights):
    """Exact nearest segment distances, pseudo-Huber loss and point gradients."""
    v = b - a
    dx = points[:, 0, None] - a[:, 0]
    dy = points[:, 1, None] - a[:, 1]
    u = (dx * v[:, 0] + dy * v[:, 1]) / np.maximum(np.sum(v * v, axis=1), 1.0e-16)
    np.clip(u, 0.0, 1.0, out=u)
    dx -= u * v[:, 0]
    dy -= u * v[:, 1]
    ix = np.argmin(dx * dx + dy * dy, axis=1)
    h = u[np.arange(len(points)), ix, None]
    residual = points - (a[ix] + h * v[ix])
    scale = np.sqrt(1.0 + np.sum(residual**2, axis=1) / 36.0)
    loss = (scale - 1.0) @ weights
    grad = residual * (weights / (36.0 * scale))[:, None]
    return loss, grad, ix, h


def _image_loss(initial, observations):
    # Freeze the visible model interval. A proposal cannot reduce the
    # objective merely by moving a poorly fitted segment out of the crop.
    _, _, ids, low, high, j, h, w = _segments(initial)
    w = 0.5 * w / w.sum()
    forward = low[j] + (high[j] - low[j]) * h
    pieces = []
    for line in observations:
        line = np.asarray(line, dtype=float)
        if (
            line.ndim != 2
            or line.shape[1] != 2
            or len(line) < 2
            or not np.isfinite(line).all()
        ):
            raise ValueError("Expected one list of planar polylines")
        a, b, _, _, _, ix, m, r = _segments(line)
        pieces.append((a, b, a[ix] + m * (b[ix] - a[ix]), r))
    if not pieces:
        raise ValueError("Empty observation")
    a, b, observed, weights = [np.concatenate(v) for v in zip(*pieces, strict=True)]
    weights = 0.5 * weights / weights.sum()

    def loss(xy):
        p = xy[ids]
        v = xy[ids + 1] - p
        samples = p[j] + forward * v[j]
        value, g, _, _ = _matches(samples, a, b, w)
        reverse, rg, k, u = _matches(observed, p + low * v, p + high * v, weights)
        # At the closest point, the derivative along an interior segment
        # vanishes. Only the two endpoint contributions are needed.
        back = low[k] + (high[k] - low[k]) * u
        grad = np.zeros_like(xy)
        np.add.at(grad, ids[j], g * (1.0 - forward))
        np.add.at(grad, ids[j] + 1, g * forward)
        np.add.at(grad, ids[k], -rg * (1.0 - back))
        np.add.at(grad, ids[k] + 1, -rg * back)
        return value + reverse, grad

    return loss


def _projection(project, x):
    def view(points):
        p = np.asarray(project(points), float)
        if p.shape != (len(points), 2) or not np.isfinite(p).all():
            raise ValueError("Expected a single finite detector view")
        return p

    eps = 1.0e-4
    # A common translation in one coordinate gives all pointwise camera
    # derivatives in one call because pinhole projection acts pointwise.
    p = view(x)
    jac = np.stack([(view(x + step) - p) / eps for step in eps * np.eye(3)], axis=-1)
    return p, jac


def _model(x, mode):
    if mode == "shift":

        def move(z):
            return x + z, lambda g: g.sum(axis=0)

        return np.full(3, 5.0), move
    if mode == "rigid":
        centre = x.mean(axis=0)
        relative = x - centre
        radius = max(1.0, float(np.sqrt(np.mean(np.sum(relative**2, axis=1)))))

        def move(z):
            def rotate(r):
                return Rotation.from_rotvec(r / radius).apply(relative)

            part = rotate(z[3:])

            def backward(g):
                deriv = [
                    np.sum(g * (rotate(z[3:] + e) - part)) / 1.0e-5
                    for e in 1.0e-5 * np.eye(3)
                ]
                return np.r_[g.sum(axis=0), deriv]

            return centre + part + z[:3], backward

        return np.r_[np.full(3, 5.0), np.full(3, 0.08 * radius)], move
    if mode != "local":
        raise ValueError("Unknown mode")
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    # The five Helmert contrasts remove the constant translation degree.
    knots = np.r_[np.zeros(4), 1.0 / 3.0, 2.0 / 3.0, np.ones(4)]
    shape = BSpline(knots, np.eye(6), 3)(arc / arc[-1]) @ helmert(6).T
    design = np.column_stack([np.ones(len(x)), shape])

    def move(z):
        return x + design @ z.reshape(6, 3), lambda g: (design.T @ g).ravel()

    return np.r_[np.full(3, 5.0), np.full(15, 4.0)], move


def _objective(x, project, observations, mode):
    xy, jac = _projection(project, x)
    rays = np.cross(jac[:, 0], jac[:, 1])
    lengths = np.linalg.norm(rays, axis=1, keepdims=True)
    if np.any(lengths < 1.0e-8):
        raise ValueError("No view depth axis")
    rays /= lengths
    data = _image_loss(xy, observations)
    limits, move = _model(x, mode)
    ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
    weights = (np.r_[0.0, ds] + np.r_[ds, 0.0])[:, None] / (2.0 * ds.sum())
    bending = np.diff(helmert(6).T, n=2, axis=0)

    def cost(z):
        y, backward = move(z)
        q, dq = _projection(project, y)
        val, grad = data(q)
        gy = np.einsum("nij,ni->nj", dq, grad)
        diff = y - x
        depth = np.sum(diff * rays, axis=1, keepdims=True)
        norm = np.linalg.norm(diff, axis=1, keepdims=True)
        excess = np.maximum(0.0, norm - 6.0)
        val += 0.5 * np.sum(
            weights * ((norm / 3.0) ** 2 + (depth / 0.75) ** 2 + (excess / 0.5) ** 2)
        )
        gy += weights * (
            diff / 9.0
            + depth * rays / 0.75**2
            + diff * excess / (np.maximum(norm, 1.0e-8) * 0.5**2)
        )
        val += 0.5 * 0.25 * np.sum((diff[0] / 4.0) ** 2)
        gy[0] += 0.25 * diff[0] / 16.0
        if mode == "local":
            edges = np.diff(y, axis=0)
            length = np.maximum(np.linalg.norm(edges, axis=1), 1.0e-9)
            strain = length / ds - 1.0
            val += 0.5 * np.dot(ds, strain**2) / (0.04**2 * ds.sum())
            strain_grad = edges * (strain / (length * 0.04**2 * ds.sum()))[:, None]
            gy[1:] += strain_grad
            gy[:-1] -= strain_grad
        gz = backward(gy)
        if mode == "local":
            # Mean squared second differences of the six control vectors.
            curvature = bending @ z[3:].reshape(5, 3)
            val += 0.5 * np.sum(curvature**2) / (4.0 * 4.0**2)
            gz[3:] += (bending.T @ curvature).ravel() / (4.0 * 4.0**2)
        return val, gz

    return limits, move, cost


def fit(curve, project, observations, mode="local"):
    """Fit one view and return private XYZ mm plus a coordinate-free status.

    project accepts N x 3 mm and returns N x 2 native pixels. observations
    is a list of polylines from that view. Any failure retains the input.
    """
    info = dict(
        status="invalid_input",
        converged=False,
        at_bound=False,
        max_mm=0.0,
        length_change_pct=0.0,
        strain_p95_pct=0.0,
    )
    try:
        x = np.asarray(curve, float).copy()
    except (TypeError, ValueError):
        return curve, info
    try:
        if x.ndim != 2 or x.shape[1] != 3 or len(x) < 4 or not np.isfinite(x).all():
            return x, info
        ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
        if np.min(ds) < 1.0e-8:
            return x, info
        limits, move, objective = _objective(x, project, observations, mode)
        result = minimize(
            objective,
            np.zeros_like(limits),
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(-limits, limits, strict=True)),
            options=dict(maxiter=120, gtol=1.0e-6, ftol=1.0e-10),
        )
        info["at_bound"] = bool(np.any(np.abs(result.x) >= 0.985 * limits))
        if not result.success or not np.isfinite(result.fun):
            info["status"] = "not_converged"
            return x, info
        y, _ = move(result.x)
        lengths = np.linalg.norm(np.diff(y, axis=0), axis=1)
        shift = np.linalg.norm(y - x, axis=1).max()
        if not np.isfinite(y).all() or lengths.min() < 1.0e-8 or shift > 8.0:
            info["status"] = "rejected"
            return x, info
        info.update(
            status="ok",
            converged=True,
            max_mm=float(shift),
            length_change_pct=float(100.0 * (lengths.sum() / ds.sum() - 1.0)),
            strain_p95_pct=float(np.percentile(np.abs(lengths / ds - 1.0) * 100.0, 95)),
        )
        return y, info
    except (
        ValueError,
        TypeError,
        FloatingPointError,
        OverflowError,
        np.linalg.LinAlgError,
    ):
        return x, info

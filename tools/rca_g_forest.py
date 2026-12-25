"""Constrained dynamic vessel tree. Geometry in centred CTA mm, detectors in native px."""

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates, label, find_objects
from scipy.optimize import minimize

if __package__:
    from . import rca_g_cine_fit as fit
else:
    import rca_g_cine_fit as fit


def radius(k):
    return dict(M=1.25, D1=0.90).get(k, 0.65)


def arc(x):
    return np.r_[0.0, np.linalg.norm(np.diff(x, axis=0), axis=1).cumsum()]


def base_tree(ref, main, rot, roots):
    """Carry the common 3D rotation and the matching moving root to each side."""
    curves = {"M": main}
    for k, r in roots.items():
        rel = ref[k] - ref[k][0]
        curves[k] = main[:, r : r + 1] + rel @ rot.transpose(0, 2, 1)
    return curves


def basis(q):
    a = arc(q)
    if a[-1] < 1 or np.any(np.diff(a) < 1e-6):
        raise ValueError("Degenerate edge")
    count = max(1, int(np.round(a[-1] / 13.0)))
    breaks = np.linspace(0, 1, count + 1)[1:-1]
    return BSpline(np.r_[np.zeros(4), breaks, np.ones(4)], np.eye(count + 3), 3)(
        a / a[-1]
    )


class Layout:
    """A shared trunk spline plus clamped residual splines with zero branch-root offset."""

    def __init__(self, ref, roots):
        if set(ref) - {"M"} != set(roots):
            raise ValueError("Incorrect roots")
        self.ids = ["M", *roots]
        self.roots = dict(roots)
        block = {k: basis(ref[k]) for k in self.ids}
        size = sum(len(ref[k]) for k in self.ids)
        dim = sum(q.shape[1] for q in block.values()) - len(roots)
        self.B = np.zeros((size, dim))
        self.index = {}
        self.cols = {}
        i = j = 0
        left = []
        for k in self.ids:
            n = len(ref[k])
            self.index[k] = ix = slice(i, i + n)
            b = block[k]
            if k != "M":
                np.testing.assert_allclose(ref[k][0], ref["M"][roots[k]], atol=1.0e-4)
                self.B[ix] = self.B[roots[k]]
                b = b[:, 1:]
            self.cols[k] = slice(j, j + b.shape[1])
            self.B[ix, self.cols[k]] = b
            left.extend(range(i, i + n - 1))
            i += n
            j += b.shape[1]
        self.x = np.concatenate([ref[k] for k in self.ids])
        self.left = np.asarray(left)
        self.length = np.linalg.norm(np.diff(self.x, axis=0)[self.left], axis=1)

    def nearby(self, seed):
        """Broad phase for soft contact. Ignore adjacent rings at the same junction."""
        trunk = arc(self.x[self.index["M"]])
        axial, branch, radii, ids = [], [], [], []
        for i, k in enumerate(self.ids):
            u = arc(self.x[self.index[k]])
            axial.append(u if k == "M" else np.full(len(u), trunk[self.roots[k]]))
            branch.append(u * 0 if k == "M" else u)
            radii.append(np.full(len(u), radius(k)))
            ids.append(np.full(len(u), i))
        a, b, r, labels = map(np.concatenate, (axial, branch, radii, ids))
        j, k = np.triu_indices(len(a), 1)
        geo = np.abs(a[j] - a[k]) + np.where(
            labels[j] == labels[k], np.abs(b[j] - b[k]), b[j] + b[k]
        )
        total = r[j] + r[k]
        # Retain approaching pairs; the independent mesh QC scans all pairs again.
        initial = np.linalg.norm(self.x[j] - self.x[k], axis=1)
        keep = (geo > 3 * total) & (initial < total + 6.0)
        j, k, total, initial = [v[keep] for v in (j, k, total, initial)]
        close = np.linalg.norm(seed[:, j] - seed[:, k], axis=2).min(0) < total + 2.5
        return j[close], k[close], np.minimum(initial, total + 0.16)[close]

    def join(self, curves):
        return np.concatenate([curves[k] for k in self.ids], axis=1)

    def split(self, array):
        return {k: array[:, ix] for k, ix in self.index.items()}


def project(p, x):
    h = x @ p[:, :3].T + p[:, 3]
    if np.any(h[..., 2] <= 0.0):
        raise ValueError("Projection behind detector")
    return h[..., :2] / h[..., 2:]


def directions(x):
    g = np.gradient(x, axis=0)
    return (
        g[:, ::-1]
        * [-1, 1]
        / np.maximum(1e-8, np.linalg.norm(g, axis=1, keepdims=True))
    )


def associate(k, curve, obs, score, exclusion=None):
    """Freeze associations before the graph fit. Do not count every bright crossing."""
    if obs is None:
        return None
    if k == "M":
        target = fit.proj.dense(obs, 0.65)
        dist, idx = cKDTree(target).query(curve)
        good = (
            (dist < 26) & (idx > 1) & (idx < len(target) - 2) & fit.proj.visible(curve)
        )
        if good.sum() < 8:
            return None
        ix = np.flatnonzero(good)
        return ix, target[idx[ix]], directions(target)[idx[ix]]
    n = directions(curve)
    h = np.arange(-11.0, 12.0)
    probes = curve[:, None] + n[:, None] * h[None, :, None]
    pix = fit.preview(probes)
    response = map_coordinates(score, pix.transpose(2, 0, 1)[::-1], order=1)
    ok = np.all((pix >= 0) & (pix <= 239), axis=(1, 2))
    pick = 4 + np.argmax(response[:, 4:-4], axis=1)
    rows = np.arange(len(curve))
    peak = response[rows, pick]
    # Centre the ridge inside a local lobe. Reject ambiguous competing peaks and sheets.
    grid = h[None, :] - h[pick, None]
    weights = np.where(np.abs(grid) <= 4, np.maximum(0, response - 0.18) ** 2, 0.0)
    offset = (weights @ h) / np.maximum(1.0e-7, weights.sum(1))
    target = curve + offset[:, None] * n
    outside = np.where(np.abs(grid) >= 7, response, 0.0)
    ok &= (peak >= 0.4) & (peak - outside.max(1) > 0.17) & (np.abs(offset) <= 6.75)
    ok &= (arc(curve) > 8) & (np.linalg.norm(n, axis=1) > 0.99)
    if exclusion is not None:
        ok &= (exclusion.query(target)[0] >= 7.0) & (exclusion.query(curve)[0] >= 7.0)
    keep = np.zeros(len(curve), bool)
    for (sl,) in find_objects(label(ok)[0]):
        if sl.stop - sl.start >= 4 and arc(curve[sl])[-1] >= 5:
            keep[sl] = True
    if keep.sum() < 4:
        return None
    ix = np.flatnonzero(keep)
    return ix, target[ix], n[ix]


def traces(layout, seed, cameras, clocks, signals):
    """Build one set of fixed normal matches per exposure and side."""
    initial = layout.join(seed)
    points = (clocks @ initial.reshape(len(initial), -1)).reshape(len(clocks), -1, 3)
    groups = {}
    for e, (v, t, line, score) in enumerate(signals):
        if line is None:
            continue
        uv = project(cameras[v], points[e])
        for k, sl in layout.index.items():
            tree = None
            if k != "M":
                exclusions = [uv[: sl.start], uv[sl.stop :], line]
                tree = cKDTree(np.concatenate(exclusions))
            result = associate(k, uv[sl], line, score, tree)
            if result is None:
                continue
            idx, tgt, normal = result
            groups[e, k] = (idx + sl.start, tgt, normal)
    return groups


class TreeFit:
    """Coupled space/time optimization with exact junctions and fixed XA normals.

    A common residual at each attachment moves both incident paths. The nonlinear
    cone-beam mapping and segment lengths are re-evaluated at every iteration.
    """

    def __init__(self, layout, seed, cameras, clocks, signals, groups, guarded=False):
        # An ignored third residual could still change the opposite-view
        # support weights. Accept only already separated fitting exposures.
        if len(cameras) > 2 or any(
            s[0] not in (0, 1) or s[0] >= len(cameras) for s in signals
        ):
            raise ValueError("TreeFit supports only local views 0 and 1")
        if len(clocks) != len(signals) or any(
            not 0 <= e < len(signals) for e, _ in groups
        ):
            raise ValueError("TreeFit exposure indices must match the fitting split")
        self.layout = layout
        self.seed = layout.join(seed)
        self.nt = len(self.seed)
        self.shape = (self.nt, layout.B.shape[1], 3)
        self.cameras = np.asarray(cameras)
        self.clocks = clocks
        self.signals = signals
        self.groups = groups
        self.guarded = guarded
        self.contacts = layout.nearby(self.seed) if guarded else None
        self.ne = len(clocks)
        self.prior = np.ones(layout.B.shape[1]) * 1.12
        self.prior[layout.cols["M"]] = 0.76
        self.data = []
        stamp = clocks @ np.arange(self.nt, dtype=float)
        support = np.zeros((len(signals), len(layout.x)), dtype=bool)
        for (e, k), (idx, _, _) in groups.items():
            support[e, idx] = True
        side = np.asarray([s[0] for s in signals])
        for v in (0, 1):
            pack = []
            for (e, k), (idx, tgt, normal) in groups.items():
                if signals[e][0] != v:
                    continue
                w = (42.0 if k == "M" else 9.0) / max(len(idx), 9)
                if k != "M" and len(set(s[0] for s in signals)) == 1:
                    w *= 0.7
                weight = np.full(len(idx), w)
                if guarded:
                    opposite = (side != v) & (abs(stamp - stamp[e]) <= 0.80)
                    # Per material sample. A match elsewhere on the arm is insufficient.
                    common = support[opposite][:, idx].any(0)
                    weight[~common] *= 0.25
                pack.append((np.full(len(idx), e), idx, tgt, normal, weight))
            if pack:
                self.data.append((v, *[np.concatenate(col) for col in zip(*pack)]))
        self.base_edges = np.diff(self.seed, axis=1)[:, layout.left]
        self.base_lengths = np.linalg.norm(self.base_edges, axis=2)
        if np.min(self.base_lengths) < 1.0e-6:
            raise ValueError("Invalid seed edge")
        self.db = np.diff(layout.B, axis=0)[layout.left]
        # Tangent-change penalty is measured on the reference sampling grid.
        self.D = self.db / layout.length[:, None]
        self.K = self.D.T @ self.D * 0.21

    def points(self, z):
        return self.seed + self.layout.B @ z

    def exposures(self, points):
        return (self.clocks @ points.reshape(self.nt, -1)).reshape(
            self.ne, len(self.layout.x), 3
        )

    def objective(self, flat):
        z = flat.reshape(self.shape)
        grad = z / (self.prior[None, :, None] ** 2)
        cost = 0.5 * np.sum(grad * z)
        for order, sd in [(1, 1.35), (2, 1.6)]:
            diff = np.diff(z, n=order, axis=0)
            cost += 0.5 * np.sum(diff**2) / sd**2
            for j, w in enumerate((-1, 1) if order == 1 else (1, -2, 1)):
                grad[j : j + len(diff)] += diff * (w / sd**2)
        smooth = self.K @ z
        cost += 0.5 * np.sum(smooth * z)
        grad += smooth
        # Reference arc lengths, including any strain introduced by the trunk initializer.
        edge = self.base_edges + self.db @ z
        norm = np.maximum(np.linalg.norm(edge, axis=2), 1.0e-8)
        ratio = norm / self.layout.length
        stretch = ratio - 1.0
        activity = 0.035 / 0.05**2
        cost += 0.5 * activity * np.sum(stretch**2)
        grad += self.db.T @ (
            edge * (activity * stretch / (self.layout.length * norm))[:, :, None]
        )
        points = self.points(z)
        if self.guarded:
            j, k, limit = self.contacts
            sep = points[:, j] - points[:, k]
            length = np.maximum(np.linalg.norm(sep, axis=2), 1.0e-8)
            violation = np.minimum(length - limit, 0.0)
            stiffness = 1.0 / 0.06**2
            cost += 0.5 * stiffness * np.sum(violation**2)
            grad += (self.layout.B[j] - self.layout.B[k]).T @ (
                sep * (stiffness * violation / length)[:, :, None]
            )
        obs = self.exposures(points)
        gradient = np.zeros_like(obs)
        for v, e, idx, tgt, normal, w in self.data:
            p = self.cameras[v]
            h = obs[e, idx] @ p[:, :3].T + p[:, 3]
            xy = h[:, :2] / h[:, 2:]
            r = np.sum((xy - tgt) * normal, axis=1)
            scale = np.sqrt(1 + (r / 3.5) ** 2)
            cost += np.sum(w * (scale - 1.0))
            g = (w * r / (scale * 3.5**2))[:, None] * normal
            # e,idx is unique per observation by construction.
            gradient[e, idx] += (
                np.column_stack([g, -np.sum(g * xy, axis=1)]) / h[:, 2:]
            ) @ p[:, :3]
        gy = (
            self.clocks.T @ gradient.reshape(self.ne, 3 * len(self.layout.x))
        ).reshape(self.seed.shape)
        grad += self.layout.B.T @ gy
        return float(cost), grad.ravel()

    def solve(self):
        start = np.zeros(int(np.prod(self.shape)))
        initial = self.objective(start)[0]
        result = minimize(
            self.objective,
            start,
            method="L-BFGS-B",
            jac=True,
            bounds=[(-1.8, 1.8)] * len(start),
            options=dict(maxiter=270, ftol=1e-9, gtol=3e-5, maxls=32),
        )
        if not result.success or result.fun > initial + 1.0e-7:
            raise ValueError(str(result.message))
        z = result.x.reshape(self.shape)
        pts = self.points(z)
        return self.layout.split(pts), dict(
            iterations=int(result.nit),
            initial=initial,
            final=float(result.fun),
            bound_controls=int(np.sum(np.abs(z) > 1.7999)),
        )

    def metrics(self, curves, groups=None):
        samples = self.exposures(self.layout.join(curves))
        result = {}
        for (e, k), (idx, tgt, normal) in (
            self.groups if groups is None else groups
        ).items():
            v = self.signals[e][0]
            uv = project(self.cameras[v], samples[e, idx])
            r = np.abs(((uv - tgt) * normal).sum(1))
            result[e, k] = dict(
                n=len(idx), px=float(r.mean()), p95=float(np.percentile(r, 95))
            )
        return result

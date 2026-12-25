"""Factorial XA fit in a fixed CTA frame. All spatial arrays are in memory, in mm."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

if __package__:
    from . import rca_g_4d_fit as base
else:
    import rca_g_4d_fit as base

fit = base.fit
drr = base.drr
GROUPS = {
    "fixed": (),
    "rigid": ("rigid",),
    "phase": ("phase",),
    "local": ("local",),
    "rigid_phase": ("rigid", "phase"),
    "rigid_local": ("rigid", "local"),
    "phase_local": ("phase", "local"),
    "joint": ("rigid", "phase", "local"),
}
LEVER = 35.0


def align_shape(x, q):
    """Best proper rigid alignment to the reference with equal centreline weights."""
    u, _, v = np.linalg.svd((q - q.mean(0)).T @ (x - x.mean(0)))
    rot = u @ np.diag([1.0, 1.0, np.linalg.det(u @ v)]) @ v
    return (q - q.mean(0)) @ rot + x.mean(0)


def span(a):
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    return u[:, s > max(1e-9, s[0] * 1e-8)]


def components(x, modes):
    n = len(x)
    rigid = span(
        np.stack(
            [np.broadcast_to(a, x.shape) for a in np.eye(3)]
            + [np.cross(a, x) for a in np.eye(3)],
            axis=-1,
        ).reshape(n * 3, 6)
    )
    m = np.stack([align_shape(x, x + q) - x for q in modes]).reshape(2, -1)
    m -= (m @ rigid) @ rigid.T
    occupied = span(np.column_stack([rigid, m.T]))
    raw = np.kron(base.shape_basis(x), np.eye(3))
    residual = raw - occupied @ (occupied.T @ raw)
    u, s, _ = np.linalg.svd(residual, full_matrices=False)
    # Do not magnify near-null remnants of rigid rotations.
    cols = u[:, s > 0.07 * np.sqrt(n)] * np.sqrt(n)
    if not cols.shape[1]:
        raise ValueError("Insufficient local basis")
    return m.reshape(2, n, 3), cols.T.reshape(-1, n, 3), rigid


def interpolate(a, modes):
    """Natural cubic through aligned 45, 57 and 69%, with a in [-1,1]."""
    a = a[:, None, None]
    u = (modes[1] - modes[0]) * 0.5
    v = (modes[1] + modes[0]) * 0.5
    return a * u + (1.5 - 0.5 * np.abs(a)) * a * a * v, u + (
        3 - 1.5 * np.abs(a)
    ) * a * v


def rotate(q, r):
    """Return rotated points and the SO(3) left Jacobian for the rotation vector."""
    w = r / LEVER
    theta = np.linalg.norm(w, axis=1)[:, None, None]
    mat = Rotation.from_rotvec(w).as_matrix()
    skew = np.cross(w[:, None, :], np.eye(3)[None]).transpose(0, 2, 1)
    safe = np.maximum(theta, 1e-4)
    a = np.where(theta < 1e-4, 0.5 - theta**2 / 24, (1 - np.cos(safe)) / safe**2)
    b = np.where(theta < 1e-4, 1 / 6 - theta**2 / 120, (safe - np.sin(safe)) / safe**3)
    return (
        q @ mat.transpose(0, 2, 1),
        mat,
        (np.eye(3) + a * skew + b * (skew @ skew)) / LEVER,
    )


class WholeSignal:
    """Weak frames have soft contrast only, without inferred centreline evidence."""

    def __init__(self, grid, score):
        self.grid = grid
        a = score.astype(float).reshape(80, 3, 80, 3).mean((1, 3)).ravel()
        self.target = a / max(np.linalg.norm(a), 1e-10)

    def __call__(self, y):
        im, back = self.grid.forward(y)
        norm = np.sqrt(im @ im + 1e-12)
        unit = im / norm
        cosine = unit @ self.target
        return 1.0 - cosine, back((unit * cosine - self.target) / norm)


class Problem:
    """One common camera pair. The same evidence and objective for each subset.

    cases is a sequence of mappings from view 0/1 to (native line or None,
    240x240 probability map, positive scalar weight). No unseen target data.
    """

    def __init__(self, x, modes, fn, cases):
        self.x = np.asarray(x, float)
        self.n = len(cases)
        if (
            self.x.ndim != 2
            or self.x.shape[1] != 3
            or np.shape(modes) != (2, *self.x.shape)
            or not self.n
        ):
            raise ValueError("Bad decomposition inputs")
        self.center = self.x.mean(0)
        self.ct, self.basis, self.rigid = components(self.x, np.asarray(modes, float))
        self.dim = 7 + len(self.basis)
        self.ranges = {
            "rigid": list(range(6)),
            "phase": [6],
            "local": list(range(7, self.dim)),
        }
        self.length = np.linalg.norm(np.diff(self.x, axis=0), axis=1)
        if self.length.min() < 1e-7:
            raise ValueError("Degenerate reference")
        self.p = np.stack([drr._matrix(fn, v, self.x) for v in (0, 1)])
        self.obs = []
        cache = {}
        self.rays = None
        views = set().union(*(set(c) for c in cases))
        if not views or not views <= {0, 1}:
            raise ValueError("Invalid view")
        if len(views) == 1:
            p = self.p[next(iter(views))]
            src = np.linalg.solve(p[:, :3], -p[:, 3])
            rays = self.x - src
            self.rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        for i, c in enumerate(cases):
            if not c:
                raise ValueError("Expected at least one observation per step")
            for v, (line, score, weight) in c.items():
                if not (np.isfinite(weight) and weight > 0):
                    raise ValueError("Bad weight")
                key = (v, id(line), id(score))
                if key not in cache:
                    if line is None:
                        loss = None
                        sig = WholeSignal(drr._Grid(self.p[v], self.x, 80), score)
                    else:
                        loss = fit.local._image_loss(fn(self.x)[v], [line])
                        sig = drr.build(self.x, fn, v, score, line)
                    cache[key] = (loss, sig)
                self.obs.append((i, v, weight / len(c), *cache[key]))
        self.bound = np.r_[[10.0] * 3, [5.0] * 3, 1.0, [1.7] * len(self.basis)]
        # mm or rad*35 mm for G; normalized CTA coordinate; mm RMS for L.
        self.prior = np.r_[[7.0] * 3, [4.0] * 3, 2.5, [2.0] * len(self.basis)]
        self.vel = np.r_[[6.0] * 3, [4.0] * 3, 1.6, [1.7] * len(self.basis)]
        self.acc = np.r_[[5.0] * 3, [3.0] * 3, 1.2, [1.5] * len(self.basis)]

    def evaluate(self, z):
        phase, tangent = interpolate(z[:, 6], self.ct)
        local = (z[:, 7:] @ self.basis.reshape(len(self.basis), -1)).reshape(
            self.n, -1, 3
        )
        q = self.x - self.center + phase + local
        rotated, rot, J = rotate(q, z[:, 3:6])
        y = rotated + self.center + z[:, None, :3]
        return y, rotated, rot, J, tangent

    def objective(self, z, clock=None):
        y, rotated, rot, J, tangent = self.evaluate(z)
        gz = z / self.prior**2
        value = 0.5 * np.sum(z * gz)
        for order, scale in ((1, self.vel), (2, self.acc)):
            u = np.diff(z, n=order, axis=0)
            value += 0.5 * np.sum((u / scale) ** 2)
            g = u / scale**2
            for j, alpha in enumerate((-1, 1) if order == 1 else (1, -2, 1)):
                gz[j : j + len(u)] += alpha * g
        # Strain is invariant to whole-vessel rigid motion.
        edges = np.diff(y, axis=1)
        le = np.maximum(np.linalg.norm(edges, axis=2), 1e-9)
        strain = le / self.length - 1.0
        coeff = 0.22 / (0.05**2 * self.length.sum())
        value += 0.5 * coeff * np.sum(strain**2 * self.length)
        de = edges * (coeff * strain / le)[:, :, None]
        gy = np.zeros_like(y)
        gy[:, 1:] += de
        gy[:, :-1] -= de
        if self.rays is not None:
            depth = ((y - self.x) * self.rays).sum(2)
            value += 0.5 * np.sum(depth**2) / (len(self.x) * 1.5**2)
            gy += depth[:, :, None] * self.rays / (len(self.x) * 1.5**2)
        if clock is None:
            sampled, spatial_grad = y, gy
        else:
            # Evaluate observations exactly once at their fractional acquisition times.
            matrix, slope = clock
            sampled = (matrix @ y.reshape(self.n, -1)).reshape(-1, *self.x.shape)
            spatial_grad = np.zeros_like(sampled)
        for i, v, w, geo, sig in self.obs:
            p = self.p[v]
            h = sampled[i] @ p[:, :3].T + p[:, 3]
            if geo is not None:
                uv = h[:, :2] / h[:, 2:]
                val, d = geo(uv)
                value += w * val
                g = np.column_stack([d, -(d * uv).sum(1)]) / h[:, 2:]
                spatial_grad[i] += w * (g @ p[:, :3])
            # Line-search proposals outside DRR support get a quadratic barrier.
            grid = sig._opt if geo is not None else sig.grid
            delta = h[:, 2] - grid.z_min
            if delta.min() < 0:
                excess = np.minimum(delta, 0) / np.linalg.norm(p[2, :3])
                value += 1.0e3 + 1.0e3 * (excess @ excess)
                spatial_grad[i] += (
                    2.0e3 * excess[:, None] * p[2, :3] / np.linalg.norm(p[2, :3])
                )
                continue
            val, g = sig(sampled[i])
            spatial_grad[i] += 0.65 * w * g
            value += 0.65 * w * val
        if clock is not None:
            flat = spatial_grad.reshape(len(sampled), -1)
            time_gradient = (flat * (slope @ y.reshape(self.n, -1))).sum(1)
            gy += (matrix.T @ flat).reshape(y.shape)
        gz[:, :3] += gy.sum(1)
        gz[:, 3:6] += np.einsum("ni,nij->nj", np.cross(rotated, gy).sum(1), J)
        back = gy @ rot
        gz[:, 6] += np.sum(back * tangent, axis=(1, 2))
        gz[:, 7:] += (
            back.reshape(self.n, -1) @ self.basis.reshape(len(self.basis), -1).T
        )
        if clock is not None:
            return value, gz, time_gradient
        return value, gz

    def solve(self, name):
        ids = [j for grp in GROUPS[name] for j in self.ranges[grp]]

        def unpack(a):
            z = np.zeros((self.n, self.dim))
            if ids:
                z[:, ids] = a.reshape(self.n, len(ids))
            return z

        def obj(a):
            cost, grad = self.objective(unpack(a))
            return cost, grad[:, ids].ravel()

        bound = np.tile(self.bound[ids], self.n)
        if ids:
            result = minimize(
                obj,
                np.zeros(len(bound)),
                method="L-BFGS-B",
                jac=True,
                bounds=list(zip(-bound, bound)),
                options=dict(maxiter=420, ftol=1e-8, gtol=5e-5, maxls=36),
            )
            z = unpack(result.x)
            success = bool(result.success)
            n_iter = int(result.nit)
            cost = float(result.fun)
        else:
            z = unpack(None)
            n_iter = 0
            success = True
            cost = float(self.objective(z)[0])
        y = self.evaluate(z)[0]
        for i, v, _, geo, sig in self.obs:
            grid = sig._opt if geo is not None else sig.grid
            if (y[i] @ self.p[v, 2, :3] + self.p[v, 2, 3]).min() < grid.z_min:
                raise ValueError("Solution outside calibrated support")
        return dict(
            points=y,
            success=success,
            iterations=n_iter,
            cost=cost,
            params=z,
            shift=np.linalg.norm(z[:, :3], axis=1),
            angle=np.rad2deg(np.linalg.norm(z[:, 3:6], axis=1) / LEVER),
            phase=57 + 12 * z[:, 6],
            local=np.linalg.norm(z[:, 7:], axis=1),
            hits=np.abs(z) >= self.bound * 0.999,
        )

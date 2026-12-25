"""Local G XA evidence and controlled motion increments on the existing 3D tree."""

from dataclasses import dataclass
from pathlib import Path
import base64
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, gaussian_filter1d, label, find_objects
from scipy.optimize import minimize

if __package__:
    from . import (
        rca_g_forest as graph,
        rca_g_forest_run as forest,
        rca_g_forest_view as view,
    )
else:
    import rca_g_forest as graph
    import rca_g_forest_run as forest
    import rca_g_forest_view as view

ROOT = Path(__file__).resolve().parents[2] / "artifacts"
fit = forest.src.fit
PEAKS = (6, 10, 14, 18, 22)


def sample(a, q):
    return map_coordinates(
        a.astype(float), q.transpose(2, 0, 1)[::-1], order=1, cval=np.nan
    )


@dataclass
class Trace:
    key: tuple
    kind: str
    q: np.ndarray
    normal: np.ndarray
    ids: np.ndarray
    line: list
    weight: np.ndarray


def trace(v, t, xa, z):
    """Retain visible pieces. Reject border-clipped profiles and short isolated responses."""
    prefix = f"s{v}_f{t}_"
    p = z[prefix + "full"].astype(float)
    s = z[prefix + "score"]
    ok = bool(z[prefix + "ok"])
    normal = graph.directions(gaussian_filter1d(p, 1.45, axis=0))
    offsets = np.arange(-9.0, 10.0)
    probes = p[:, None, :] + normal[:, None, :] * offsets[None, :, None]
    prob = sample(s, probes)
    img = sample(xa, probes)
    # Contrast uses the stored, independent single-view template, not the model projection.
    dark = np.minimum(img[:, :3].mean(1), img[:, -3:].mean(1)) - img[:, 8:11].mean(1)
    width = np.sum(prob[:, 5:14] > 0.30, axis=1)
    central = prob[:, 7:12].mean(1)
    good = (dark >= 6.0) & (central >= 0.30) & (width >= 3) & (prob[:, 9] >= 0.30)
    good &= (np.arange(len(p)) >= 3) & (np.arange(len(p)) < 177)
    # On rejected frames, never cross the weak tail of the main bolus.
    if not ok:
        if (v == 2 and t not in (4, 5, 6)) or (v == 3 and t not in (6, 7, 10)):
            return None
        good &= np.arange(len(p)) < (
            {(3, 6): 127, (3, 7): 135, (3, 10): 168}.get((v, t), 149)
        )
    # Subpixel centre of a locally supported single lobe.
    a = np.nan_to_num(np.maximum(prob[:, 5:14] - 0.24, 0))
    shift = (a @ offsets[5:14]) / np.maximum(a.sum(1), 1e-9)
    good &= np.abs(shift) < 1.85
    q = fit.proj.native(p + shift[:, None] * normal)
    pieces = [
        np.arange(sl.start, sl.stop)
        for (sl,) in find_objects(label(good)[0])
        if sl.stop - sl.start >= 5
    ]
    if not pieces:
        return None
    indices = np.concatenate(pieces)
    if len(indices) < 24:
        return None
    weight = np.clip(central[indices], 0.3, 1.0) * np.clip(
        dark[indices] / 26.0, 0.42, 1.0
    )
    # Keep the estimated normal stable near edges of short visible pieces.
    normal = graph.directions(gaussian_filter1d(q, 1.7, axis=0))
    return Trace(
        (v, t),
        "regular" if ok else "partial",
        q[indices],
        normal[indices],
        indices,
        [q[ix].tolist() for ix in pieces],
        weight,
    )


def correspondence(uv, obs, normal=False):
    """Closest point on the matching arc, or first normal crossing in the same arc.
    Use a bounded arc window so a different limb cannot be substituted.
    """
    j = np.arange(len(uv) - 1)
    d = uv[1:] - uv[:-1]
    rel = obs.q[:, None] - uv[None, :-1]
    den = np.maximum(np.sum(d * d, axis=1), 1.0e-10)
    u = np.clip(np.einsum("ijk,jk->ij", rel, d) / den, 0.0, 1.0)
    err = rel - u[:, :, None] * d
    cost = np.einsum("ijk,ijk->ij", err, err)
    region = np.abs(obs.ids[:, None] - j) <= 45
    cost = np.where(region, cost, np.inf)
    hits = np.zeros(len(obs.q), bool)
    if normal:
        tang = obs.normal[:, ::-1] * np.array([1.0, -1.0])
        dot = tang @ d.T
        frac = np.einsum("ijk,ik->ij", rel, tang) / np.where(dot > 1.0e-8, dot, 1.0)
        valid = region & (dot > 0.35 * np.sqrt(den)) & (frac >= 0) & (frac <= 1)
        hits = valid.any(1)
        err = rel - frac[:, :, None] * d
        sq = np.einsum("ijk,ijk->ij", err, err)
        cost[hits] = np.where(valid, sq, np.inf)[hits]
        u[hits] = frac[hits]
    left = np.argmin(cost, axis=1)
    ix = np.arange(len(left))
    return left, u[ix, left], np.sqrt(cost[ix, left]), hits


def measure(uv, obs):
    j, a, dist, hits = correspondence(uv, obs, True)
    # The measured arc is only the accepted contiguous local trace, never its hidden tail.
    return dict(
        px=float(dist.mean()),
        p95=float(np.percentile(dist, 95)),
        hits=int(hits.sum()),
        count=len(dist),
        ix=np.unique(j + (a >= 0.5)).tolist(),
    )


def observe(W, y):
    return (W @ y.reshape(len(y), -1)).reshape(len(W), *y.shape[1:])


class Study:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        source = self.root / "rca_g_forest_01"
        self.ref, self.roots = forest.reference(self.root)
        geo = forest.load_geometry(self.root / "rca_route_01")
        body = view._read(source / "cine.html")[1]
        self.prior = {}

        def array(field, dim):
            return np.frombuffer(base64.b64decode(field), "<f4").reshape(36, -1, dim)

        for b in body["branches"]:
            self.prior[b["id"]] = geo.physical_delta(
                array(b["xyz"], 3) - geo.centers.mean(0)
            )
        for k, r in self.roots.items():
            np.testing.assert_allclose(
                self.prior[k][:, 0], self.prior["M"][:, r], atol=0.0001
            )
            self.prior[k][:, 0] = self.prior["M"][:, r]
        self.y = self.prior["M"]
        x, _, fn, _, pairs, cases, _, _ = forest.src.read(root)
        self.P = np.stack([forest.src.d.drr._matrix(fn, v, x) for v in (0, 1)])
        self.pairs = np.array(pairs)
        self.times = np.array([[row["t2"], row["t3"]] for row in body["frames"]])
        self.keys = sorted({(v + 2, t) for pair in pairs for v, t in enumerate(pair)})
        self.index = np.array(
            [
                [self.keys.index((v + 2, t)) for v, t in enumerate(pair)]
                for pair in pairs
            ]
        )
        self.clock = np.array(
            [
                np.unique(self.times[self.index == e]).item()
                for e in range(len(self.keys))
            ]
        )
        self.W = CubicSpline(np.arange(1, 37), np.eye(36), bc_type="natural")(
            self.clock
        )
        self.old_obs = {
            (v + 2, t): c[v][0]
            for p, c in zip(pairs, cases, strict=True)
            for v, t in enumerate(p)
        }
        self.old = self.projections(self.y)
        m = next(b for b in body["branches"] if b["id"] == "M")
        for v in range(2):
            np.testing.assert_allclose(
                np.array([self.old[v + 2, t] for t in self.pairs[:, v]]),
                fit.proj.native(array(m[f"p{v + 2}"], 2)),
                atol=0.0001,
            )
        self.obs = {}
        cine = root / "rca_g_cine_01"
        with (
            np.load(cine / "segments/segments.npz", allow_pickle=False) as seg,
            np.load(cine / "input/xa.npz", allow_pickle=False) as img,
        ):
            for v, t in self.keys:
                item = trace(v, t, img[f"s{v}"][t - 1], seg)
                if item is not None:
                    self.obs[v, t] = item

    def projections(self, y):
        return {
            key: graph.project(self.P[key[0] - 2], x)
            for key, x in zip(self.keys, observe(self.W, y), strict=True)
        }

    def scores(self, y):
        pred = self.projections(y)
        return {k: measure(pred[k], q) for k, q in self.obs.items()}

    def move(self, delta):
        # Each arm inherits its exact root increment. Do not infer a new distal bend.
        curves = {"M": self.y + delta}
        for k, r in self.roots.items():
            curves[k] = self.prior[k] + delta[:, r : r + 1]
        return curves


def schedule(n, events):
    w = np.zeros(n)
    for t in events:
        w += np.exp(-0.5 * ((np.arange(1, n + 1) - t) / 0.68) ** 2)
    return w


class Correction:
    """Space-time re-fit. All terms are on the 3D trajectory, not screen displacements."""

    def __init__(self, study, uniform=False, periodic=True, omit=(), boost=True):
        self.s = study
        self.nt = len(study.y)
        self.keys = [
            k
            for k in study.obs
            if k not in omit and study.clock[study.keys.index(k)] <= 23.6
        ]
        self.B = (
            np.ones((len(study.ref["M"]), 1))
            if uniform
            else graph.basis(study.ref["M"])
        )
        self.shape = (self.nt, self.B.shape[1], 3)
        self.active = (np.arange(1, self.nt + 1) >= 4) & (
            np.arange(1, self.nt + 1) <= 23
        )
        self.D = np.diff(self.B, axis=0)
        self.ref_len = np.linalg.norm(np.diff(study.ref["M"], axis=0), axis=1)
        self.base_edges = np.diff(study.y, axis=1)
        self.rough = self.D / self.ref_len[:, None]
        self.K = 5.0 * (self.rough.T @ self.rough)
        peak = schedule(self.nt, PEAKS) if periodic else np.zeros(self.nt)
        self.sd = 2.0 + 3.0 * peak
        self.vel = 1.2 + 2.65 * np.maximum(peak[1:], peak[:-1])
        self.acc = 1.35 + 4.0 * np.maximum.reduce((peak[:-2], peak[1:-1], peak[2:]))
        self.scale = 1.0 if not uniform else 10.0
        self.y0 = study.y
        self.P = study.P
        self.W = study.W
        self.periodic = periodic
        self.boost = boost
        self.pairs = np.arange(5, 22, 4) if periodic else np.array([], int)
        self.build_contacts()

    def build_contacts(self):
        layout = graph.Layout(self.s.ref, self.s.roots)
        y = layout.join(self.s.prior)
        i, j, limits = layout.nearby(y)
        idx = np.concatenate(
            [np.arange(len(self.s.ref["M"]))]
            + [np.full(len(self.s.ref[k]), r) for k, r in self.s.roots.items()]
        )
        keep = idx[i] != idx[j]
        i, j = i[keep], j[keep]
        self.separation = y[:, i] - y[:, j]
        self.contact = self.B[idx[i]] - self.B[idx[j]]
        self.limits = limits[keep]

    def associate(self, z):
        pred = self.s.projections(self.y0 + self.B @ z)
        self.matches = []
        for v in (2, 3):
            pack = []
            for key in self.keys:
                if key[0] != v:
                    continue
                obs = self.s.obs[key]
                j, u, *_ = correspondence(pred[key], obs)
                n = len(j)
                w = obs.weight * (1.0 if obs.kind == "regular" else 0.85)
                if self.boost:
                    # User-selected sensitivity experiment. These frames are in-sample.
                    w *= {(3, 6): 6.0, (3, 10): 6.0, (2, 4): 3.0, (2, 7): 3.0}.get(
                        key, 1.0
                    )
                pack.append((np.full(n, self.s.keys.index(key)), j, u, obs.q, w))
            if pack:
                self.matches.append(
                    (self.P[v - 2], *[np.concatenate(c) for c in zip(*pack)])
                )

    def objective(self, flat):
        z = flat.reshape(self.shape)
        grad = self.scale * z / self.sd[:, None, None] ** 2
        cost = 0.5 * np.sum(z * grad)
        for order, sd, factor in [(1, self.vel, [-1, 1]), (2, self.acc, [1, -2, 1])]:
            diff = np.diff(z, n=order, axis=0)
            g = self.scale * diff / sd[:, None, None] ** 2
            cost += 0.5 * np.sum(diff * g)
            for i, f in enumerate(factor):
                grad[i : i + len(g)] += f * g
        if len(self.pairs):
            # Soft agreement of the *change from the two neighbors*. No absolute pose replay.
            ii = self.pairs
            y = z[:, ::2]
            pulse = y[ii] - 0.5 * (y[ii - 1] + y[ii + 1])
            error = np.diff(pulse, axis=0)
            g = error * (self.scale / 4.0**2)
            cost += 0.5 * np.sum(error * g)
            for offset, mult in [(-1, -0.5), (0, 1.0), (1, -0.5)]:
                grad[ii[1:] + offset, ::2] += mult * g
                grad[ii[:-1] + offset, ::2] -= mult * g
        g = self.K @ z
        grad += g
        cost += 0.5 * np.sum(g * z)
        edge = self.base_edges + self.D @ z
        length = np.maximum(np.linalg.norm(edge, axis=-1), 1.0e-8)
        strain = length / self.ref_len - 1.0
        stiffness = 0.32 / 0.045**2
        cost += 0.5 * stiffness * np.sum(strain**2)
        grad += self.D.T @ (
            edge * (stiffness * strain / (self.ref_len * length))[:, :, None]
        )
        sep = self.separation + self.contact @ z
        length = np.maximum(np.linalg.norm(sep, axis=-1), 1.0e-8)
        gap = np.minimum(length - self.limits, 0.0)
        cost += 0.5 * np.sum(gap**2) / 0.045**2
        grad += self.contact.T @ (sep * (gap / (0.045**2 * length))[:, :, None])
        y = observe(self.W, self.y0 + self.B @ z)
        gy = np.zeros_like(y)
        for P, e, j, u, q, w in self.matches:
            # Bind point to a real 3D edge and project at that exposure time.
            pts = y[e, j] * (1.0 - u[:, None]) + y[e, j + 1] * u[:, None]
            h = pts @ P[:, :3].T + P[:, 3]
            xy = h[:, :2] / h[:, 2:]
            r = xy - q
            scale = np.sqrt(1.0 + (r * r).sum(1) / 6.0**2)
            cost += np.sum(w * (scale - 1.0))
            g = w[:, None] * r / (36.0 * scale[:, None])
            back = (np.column_stack([g, -np.sum(g * xy, axis=1)]) / h[:, 2:]) @ P[:, :3]
            np.add.at(gy, (e, j), back * (1.0 - u[:, None]))
            np.add.at(gy, (e, j + 1), back * u[:, None])
        grad += self.B.T @ observe(self.W.T, gy)
        return float(cost), grad.ravel()

    def solve(self, rounds, init=None):
        z = np.zeros(self.shape)
        if init is not None:
            z[:] = init
        bound = np.broadcast_to((self.active * 11.0)[:, None, None], self.shape).ravel()
        log = []
        z[~self.active] = 0.0
        for i in range(rounds):
            self.associate(z)
            res = minimize(
                self.objective,
                z.ravel(),
                method="L-BFGS-B",
                jac=True,
                bounds=list(zip(-bound, bound)),
                options=dict(ftol=3.0e-8, gtol=8.0e-5, maxiter=240, maxls=36),
            )
            if not res.success:
                raise ValueError(str(res.message))
            log.append(dict(round=i + 1, nit=int(res.nit), loss=float(res.fun)))
            z = res.x.reshape(self.shape)
        return self.B @ z, z, log

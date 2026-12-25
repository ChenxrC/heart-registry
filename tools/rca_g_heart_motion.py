"""Motion of the seven G surfaces in the current S3 clock, in CTA XYZ mm.

The two sources are correlated. This is motion transfer from a fitted artery,
not a time-resolved observation of the myocardium or a measured ECG phase.
"""

from dataclasses import dataclass
import json

import numpy as np
from scipy.interpolate import PchipInterpolator

if __package__:
    from . import rca_g_orbit as orbit, rca_g_heart_raster as raster
else:
    import rca_g_orbit as orbit
    import rca_g_heart_raster as raster


def weights(shape_pct, steps):
    """Shape-preserving time interpolation followed by a convex blend of fields."""
    pct = np.asarray(shape_pct, float)
    t = np.asarray(steps, float)
    if (
        pct.shape != (36,)
        or t.ndim != 1
        or len(t) < 1
        or not np.isfinite(t).all()
        or not np.isfinite(pct).all()
        or np.min(t) < 1
        or np.max(t) > 36
        or np.any(np.diff(t) <= 0)
        or np.min(pct) < 45
        or np.max(pct) > 69
    ):
        raise ValueError("Expected the 36-step phase shape fit and ordered S3 samples")
    label = PchipInterpolator(np.arange(1, 37), pct, extrapolate=False)(t)
    a = (np.clip(label, 45, 69) - 57) / 12
    return np.stack([np.maximum(-a, 0), 1 - np.abs(a), np.maximum(a, 0)], axis=-1)


def common_shift(reference, moving, *, scale=2.5, smoothing=1.0):
    """IRLS pseudo-Huber position estimator with a temporal second-difference penalty.

    Shared translation only. The penalty acts at 1/4-frame increments. No looping,
    independent branch offsets or extrapolation beyond the displayed clip.
    """
    ref = np.asarray(reference, float)
    m = np.asarray(moving, float)
    if (
        ref.shape != m.shape
        or ref.ndim != 3
        or ref.shape[-1] != 3
        or len(ref) < 3
        or ref.shape[1] < 2
        or not np.isfinite([scale, smoothing]).all()
        or scale <= 0
        or smoothing < 0
        or not np.isfinite(ref).all()
        or not np.isfinite(m).all()
    ):
        raise ValueError("Expected matched finite CTA and moving samples")
    delta = m - ref
    d2 = np.diff(np.eye(len(m)), n=2, axis=0)
    reg = smoothing * d2.T @ d2
    shift = np.median(delta, axis=1)
    for _ in range(32):
        diff = delta - shift[:, None, :]
        w = (1 + np.sum(diff * diff, axis=-1) / scale**2) ** (-0.5)
        lhs = reg + np.diag(np.mean(w, axis=1))
        rhs = np.mean(delta * w[..., None], axis=1)
        new = np.linalg.solve(lhs, rhs)
        if np.abs(new - shift).max() < 1.0e-7:
            return new
        shift = new
    raise ValueError("Robust shift failed to converge")


@dataclass
class Surface:
    name: str
    xyz: np.ndarray
    faces: np.ndarray
    modes: np.ndarray

    def shape(self, w):
        return self.xyz + w[0] * self.modes[0] + w[2] * self.modes[1]


@dataclass
class Motion:
    parts: list
    mix: np.ndarray
    shift: np.ndarray

    def at(self, i):
        if i is None:
            return [(s.xyz, s.faces) for s in self.parts]
        return [(s.shape(self.mix[i]) + self.shift[i], s.faces) for s in self.parts]


def distance_stats(a):
    v = np.linalg.norm(a, axis=-1)
    return dict(
        mean=float(v.mean()), p95=float(np.percentile(v, 95)), max=float(v.max())
    )


def stabilize(surface, mix):
    """Repair near-collinear elements of a decimated mesh in displacement space.

    Only for triangles at risk of inverting in the requested time interval,
    interpolate the middle vertex displacement along its long edge. Use the
    same linear operator for both modes so that the reference never changes.
    """
    v, f = surface.xyz, surface.faces
    a, b, c = (v[ix] for ix in f.T)
    n = np.cross(b - a, c - a)
    area = (n * n).sum(1)
    if area.min() < 1.0e-14:
        raise ValueError("Degenerate source mesh")
    original = surface.modes.copy()
    for _ in range(4):
        bad = np.zeros(len(f), bool)
        for k in (0, 2):
            # Oriented area along either one-mode blend is quadratic. Test the
            # minimum on the whole occupied interval, including between times.
            x, y, z = (surface.modes[k // 2, ix] for ix in f.T)
            low = ((np.cross(y - x, c - a) + np.cross(b - a, z - x)) * n).sum(1) / area
            high = (np.cross(y - x, z - x) * n).sum(1) / area
            stop = float(mix[:, k].max())
            u = np.where(
                high > 0, np.clip(-low / (2 * np.maximum(high, 1.0e-12)), 0, stop), 0
            )
            bad |= (
                np.minimum(1 + low * u + high * u * u, 1 + low * stop + high * stop**2)
                < 0.18
            )
        if not bad.any():
            amount = np.linalg.norm(surface.modes - original, axis=-1).max(0)
            return dict(
                vertices=int(np.count_nonzero(amount > 1.0e-10)),
                max_mode_adjustment_mm=float(amount.max()),
            )
        for tri in f[bad]:
            i, j, k = np.roll(
                tri, -np.argmax(np.linalg.norm(v[tri] - v[np.roll(tri, -1)], axis=1))
            )
            e = v[j] - v[i]
            t = np.clip((v[k] - v[i]) @ e / (e @ e), 0, 1)
            surface.modes[:, k] = (1 - t) * surface.modes[:, i] + t * surface.modes[
                :, j
            ]
    raise ValueError("Unstable surface interpolation")


def check(motion):
    metrics = {}
    for s in motion.parts:
        correction = stabilize(s, motion.mix)
        topo = raster.topology(s.xyz, s.faces)
        if (
            not topo["watertight"]
            or not topo["consistent_winding"]
            or topo["degenerate_faces"]
        ):
            raise ValueError("Open or degenerate reference")

        def normals(x):
            a, b, c = (x[ix] for ix in s.faces.T)
            return np.cross(b - a, c - a)

        base = normals(s.xyz)
        vol = []
        flips = 0
        relative = []
        sizes = []
        for w in motion.mix:
            x = s.shape(w)
            n = normals(x)
            flips += int((np.sum(n * base, axis=1) <= 0).sum())
            vol.append(float(np.sum((x[s.faces[:, 0]] - x.mean(0)) * n) / 6000.0))
            du = x - s.xyz
            relative.append(du - du.mean(0))
            sizes.append(np.ptp(x, axis=0))
        if min(vol) <= 0 or flips or not np.isfinite(vol).all():
            raise ValueError(
                f"Check transferred surface {s.name}: {flips} reversed normals"
            )
        metrics[s.name] = dict(
            components=topo["components"],
            faces=topo["faces"],
            flips=flips,
            correction=correction,
            volume_ml=[min(vol), max(vol)],
            span_change_mm=np.ptp(sizes, axis=0).tolist(),
            nontranslation_mm=distance_stats(relative),
        )
    return metrics


def load(root, curves):
    r = orbit.r
    folder = root / "rca_g_4d_01"
    g = r.p.forest.load_geometry(root / "rca_route_01")
    qc = json.loads((folder / "anatomy.json").read_bytes())
    if not qc["mixture"]["simplex_certified"]:
        raise ValueError("Unverified three-phase blend")
    clock = json.loads((root / "rca_g_forest_01/summary.json").read_bytes())["clock"]
    w = weights(clock["shape_pct"], r.STEPS)
    parts = []
    with np.load(folder / "modes.npz", allow_pickle=False) as pack:
        for item in g.parts[:7]:
            name = item["name"]
            v = g.physical_delta(
                np.asarray(item["v"]).reshape(-1, 3) - g.centers.mean(0)
            )
            f = np.asarray(item["f"], dtype=np.int32).reshape(-1, 3)
            modes = g.physical_delta(pack["organ" + str(item["id"])])
            if modes.shape != (2, *v.shape) or not np.isfinite(modes).all():
                raise ValueError("Incompatible modes")
            parts.append(Surface(name, v, f, modes))
        # Re-centred RCA supplies a correspondence model; its local corrections
        # are not applied to the chamber surfaces.
        q = g.xyz_mm[None] + np.einsum(
            "tk,kij->tij", w[:, [0, 2]], g.physical_delta(pack["rca"])
        )
    shift = common_shift(q, curves["M"])
    motion = Motion(parts, w, shift)
    shape = w @ np.array([45.0, 57.0, 69.0])
    stats = dict(
        shape_range=[float(shape.min()), float(shape.max())],
        shift_mm=distance_stats(shift),
        quarter_step_change_mm=distance_stats(np.diff(shift, axis=0)),
        gap_before_mm=distance_stats(q - curves["M"]),
        gap_after_mm=distance_stats(q + shift[:, None] - curves["M"]),
        gap_definition="RCA correspondence residual on the fitted models only; no independent anatomical or ECG validation",
        surfaces=check(motion),
    )
    return motion, stats

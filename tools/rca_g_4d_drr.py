"""Differentiable vessel-only projection for the G cine.

The observed signal is a gated DeepSA confidence map. This is a surrogate
for the contrast-enhanced vessel component, not raw X-ray photometry or a
full CT DRR. Each 3D spherical Gaussian has a closed-form line integral on a
cone-beam ray. Calibration is frozen for the lifetime of one loss object.

World coordinates are relative CTA XYZ mm, calibrated points are native
detector XY pixels, and the stored previews cover [61.5,449.5] on both axes.
"""

import numpy as np
from scipy.spatial import cKDTree


_FULL = 240
_OPT = 80
_EDGE = 61.5
_SIZE = 388.0
_SIGMA = 1.05  # mm, a fixed spatial smoothing scale, not a lumen estimate


def _points(a, d):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != d or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite polyline with {d} columns")
    return a


def _matrix(fn, view, x):
    """Re-express a *known* projective mapping using artificial 3D probes.

    Fix the homogeneous denominator to one at the reference centroid.
    These probes query only the calibrated function, never observed XA points.
    """
    if view not in (0, 1):
        raise ValueError("View must be 0 (S2) or 1 (S3)")
    center = x.mean(0)
    probes = np.indices((3, 3, 3)).reshape(3, -1).T * 32.0 - 32.0
    q = _points(fn(probes + center)[view], 2)
    u = np.column_stack([probes, np.ones(len(probes))])
    zeros = np.zeros_like(u)
    a = np.block([[u, zeros, -q[:, :1] * probes], [zeros, u, -q[:, 1:] * probes]])
    z, _, rank, _ = np.linalg.lstsq(a, q.T.ravel(), rcond=None)
    if rank != 11:
        raise ValueError("Degenerate calibrated projection")
    p = np.r_[z, 1.0].reshape(3, 4)
    p[:, 3] -= p[:, :3] @ center
    y = x @ p[:, :3].T + p[:, 3]
    if np.min(y[:, 2]) < 0.5 or not np.allclose(
        y[:, :2] / y[:, 2:], fn(x)[view], rtol=0, atol=1.0e-4
    ):
        raise ValueError("Expected a fixed calibrated pinhole projection")
    return p


def _grid(n):
    a = _EDGE + (np.arange(n) + 0.5) * (_SIZE / n)
    return np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2)


def _target(score, observed):
    """Gate the segmentation to the selected trunk and taper truncated ends."""
    obs = _points(observed, 2)
    ds = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(obs, axis=0), axis=1))]
    if ds[-1] < 2:
        raise ValueError("Degenerate observed path")
    d = np.linspace(0.0, ds[-1], int(ds[-1]) + 2)
    dense = np.stack([np.interp(d, ds, col) for col in obs.T], axis=1)
    dist, idx = cKDTree(dense).query(_grid(_FULL))
    provisional = np.exp(-0.5 * (dist / 5.5) ** 2)
    if score is None:
        target = provisional
    else:
        a = np.asarray(score, dtype=float)
        if (
            a.shape != (_FULL, _FULL)
            or not np.isfinite(a).all()
            or a.min() < 0
            or a.max() > 1
        ):
            raise ValueError("Expected a 240x240 probability map")
        # Downweight side branches before they can compete with the trunk.
        target = a.ravel() * np.exp(-0.5 * (dist / 9.0) ** 2)
    # Avoid treating invisible continuation of a cut vessel as background.
    beyond = (idx == 0) | (idx == len(dense) - 1)
    confidence = np.where(beyond, np.exp(-0.5 * (dist / 7.0) ** 2), 1.0)
    return target.reshape(_FULL, _FULL), confidence.reshape(_FULL, _FULL)


class _Grid:
    """Pixel rays in the fixed projection, precomputed once per detector."""

    def __init__(self, p, x, n):
        self.n = n
        self.p = p
        uv = _grid(n)
        self.u, self.v = uv.T.copy()
        # For a pixel (u,v), the two homogeneous projection rows minus
        # u or v times row 3 define planes intersecting along its ray.
        # Distance^2 to the ray is e^T (A A^T)^-1 e, where A contains
        # the two plane normals and e the two (unnormalized) residuals.
        a = p[0, :3] - uv[:, :1] * p[2, :3]
        b = p[1, :3] - uv[:, 1:] * p[2, :3]
        aa, ab, bb = [np.sum(v, axis=1) for v in (a * a, a * b, b * b)]
        det = aa * bb - ab * ab
        if np.any(det <= 1.0e-12):
            raise ValueError("Degenerate detector rays")
        self.g00, self.g01, self.g11 = bb / det, -ab / det, aa / det
        # Fixed mass from the reference arc lengths. Gaussian peak times
        # sigma*sqrt(2*pi) simplifies to this per-node opacity coefficient.
        ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
        if np.any(ds <= 1.0e-8):
            raise ValueError("Degenerate reference samples")
        self.mass = (np.r_[0.0, ds] + np.r_[ds, 0.0])[:, None] / (
            2 * _SIGMA * np.sqrt(2 * np.pi)
        )
        scale = np.sqrt(np.max(0.5 * (aa + bb + np.sqrt((aa - bb) ** 2 + 4 * ab * ab))))
        self.z_min = np.min(x @ p[2, :3] + p[2, 3]) - 25.0 * np.linalg.norm(p[2, :3])
        if self.z_min < 0.1:
            raise ValueError("Invalid camera distance")
        # At least five sigmas from the projected centre throughout the
        # supported fitting range, with a smooth radial cutoff below.
        r = int(np.ceil(5 * _SIGMA * scale / self.z_min * n / _SIZE))
        h = np.arange(-r, r + 1)
        self.i = (np.repeat(h, len(h)) * n + np.tile(h, len(h)))[None, :]
        self.h = h

    def forward(self, x):
        n, p = self.n, self.p
        y = x @ p[:, :3].T + p[:, 3]
        if np.min(y[:, 2]) < self.z_min:
            raise ValueError("Vessel outside calibrated depth support")
        uv = np.floor((y[:, :2] / y[:, 2:] - _EDGE) * (n / _SIZE)).astype(np.int64)
        index = (uv[:, 1] * n + uv[:, 0])[:, None] + self.i
        ux = uv[:, 0, None] + self.h
        vy = uv[:, 1, None] + self.h
        valid = (
            ((vy >= 0) & (vy < n))[:, :, None] & ((ux >= 0) & (ux < n))[:, None, :]
        ).reshape(index.shape)
        index[~valid] = 0
        u, v = self.u[index], self.v[index]
        ex = y[:, 0, None] - u * y[:, 2, None]
        ey = y[:, 1, None] - v * y[:, 2, None]
        cross = self.g01[index]
        wx = self.g00[index] * ex + cross * ey
        wy = cross * ex + self.g11[index] * ey
        r2 = (ex * wx + ey * wy) / (_SIGMA * _SIGMA)
        # C1 zero at 5 sigma prevents detector-window changes from making
        # the objective discontinuous at subpixel shifts.
        a = np.clip((25.0 - r2) / 9.0, 0.0, 1.0)
        window = a * a * (3.0 - 2.0 * a)
        uncut = self.mass * np.exp(-0.5 * r2) * valid
        tau = np.bincount(
            index.ravel(), weights=(uncut * window).ravel(), minlength=n * n
        )
        dmass = -uncut * (window + 4.0 / 3.0 * a * (1.0 - a)) / (_SIGMA * _SIGMA)
        attenuation = -np.expm1(-tau)

        def backward(grad):
            per_node = ((1.0 - attenuation) * grad)[index] * dmass
            dx = per_node * wx
            dy = per_node * wy
            # Sum A^T (A A^T)^-1 e, factored into the three camera rows.
            return (
                np.stack([dx.sum(1), dy.sum(1), -(dx * u + dy * v).sum(1)], axis=1)
                @ p[:, :3]
            )

        return attenuation, backward


class ProjectionLoss:
    """One view of an exposure. The same loss object can be reused at every solver iteration."""

    def __init__(self, reference_xyz, fn, view_index, score, observed_native):
        self.reference = _points(reference_xyz, 3).copy()
        self._p = _matrix(fn, view_index, self.reference)
        self.target, confidence = _target(score, observed_native)
        self._opt = _Grid(self._p, self.reference, _OPT)
        self._render = None

        def down(a):
            h = _FULL // _OPT
            return a.reshape(_OPT, h, _OPT, h).mean(axis=(1, 3)).ravel()

        self._weights = down(confidence)
        target = down(self.target)
        norm = np.sqrt(np.sum(self._weights * target * target))
        if norm <= 1.0e-8:
            raise ValueError("No XA contrast on the observed trunk")
        self._direction = (self._weights * target) / norm

    def _validate(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape != self.reference.shape or not np.isfinite(x).all():
            raise ValueError("Invalid centre positions")
        return x

    def _cost(self, image):
        norm = np.sqrt(np.sum(self._weights * image * image) + 1.0e-12)
        similarity = np.sum(self._direction * image) / norm
        grad = (similarity * self._weights * image / norm - self._direction) / norm
        return float(1.0 - similarity), grad

    def __call__(self, xyz):
        """Return one minus weighted cosine similarity and its gradient in mm^-1."""
        image, backward = self._opt.forward(self._validate(xyz))
        value, grad = self._cost(image)
        return value, backward(grad)

    def exposed(self, xyz_samples):
        """Equal-duration subexposures [T,N,3]. Average intensities before scoring."""
        samples = np.asarray(xyz_samples, dtype=float)
        if samples.ndim != 3 or len(samples) == 0:
            raise ValueError("Expected at least one 3-D sample")
        images, backs = zip(
            *(self._opt.forward(self._validate(x)) for x in samples), strict=True
        )
        value, grad = self._cost(np.mean(images, axis=0))
        return value, np.stack([back(grad / len(backs)) for back in backs])

    def render(self, xyz):
        """Positive 1-exp(-tau) in [0,1] on the native 240x240 review crop."""
        if self._render is None:
            self._render = _Grid(self._p, self.reference, _FULL)
        return (
            self._render.forward(self._validate(xyz))[0]
            .reshape(_FULL, _FULL)
            .astype(np.float32)
        )


def build(reference_xyz, fn, view_index, score, observed_native):
    """Build a fixed-view loss from one training image only, in native 512 XY."""
    return ProjectionLoss(reference_xyz, fn, view_index, score, observed_native)

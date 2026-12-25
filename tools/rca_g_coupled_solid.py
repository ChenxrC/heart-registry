"""Spatial transfer of the XA residual, in centered reference CTA physical mm.

The segmented chambers and myocardium are proxy surfaces, not an epicardium.
The small-strain Galerkin solid is a regularizer, not a patient material fit.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d

if __package__:
    from .rca_g_4d_fit import shape_basis
else:
    from rca_g_4d_fit import shape_basis


def energy(points, sites, radius):
    """Volume-averaged isotropic Lamé form 2 ||sym Du||² + 2 div(u)² plus decay."""
    f = np.exp(-0.5 * cdist(points, sites, "sqeuclidean") / radius**2)
    df = (sites[None, :, :] - points[:, None, :]) * f[:, :, None] / radius**2
    # Vector coefficients ordered site-major; F_ab = du_a/dx_b.
    m = len(sites)
    mat = np.zeros((m, 3, m, 3))
    base = sum(df[:, :, k].T @ df[:, :, k] for k in range(3)) + (f.T @ f) / (36.0**2)
    for i in range(3):
        for j in range(3):
            a = df[:, :, i].T @ df[:, :, j]
            mat[:, i, :, j] = a.T + 2 * a + (base if i == j else 0.0)
    return mat.reshape(3 * m, 3 * m) / len(points)


def solve_transfer(source, normal, basis, sites, grid, radius):
    """Eliminate all 3D field parameters with the normal equations.

    Source is the proxy wall, not the vessel. Preserve the reference separation.
    """
    n = len(source)
    f = np.exp(-0.5 * cdist(source, sites, "sqeuclidean") / radius**2)
    phi = np.kron(f, np.eye(3))
    target = np.kron(basis, np.eye(3))
    # Tangential sliding is less expensive than normal separation.
    metric = (0.42 * np.eye(3) + 0.58 * normal[:, :, None] * normal[:, None, :]) / n

    def weighted(a):
        return (metric @ a.reshape(n, 3, -1)).reshape(a.shape)

    stiffness = energy(grid, sites, radius) * 14.0**2 + np.eye(phi.shape[1]) * 2.0e-5
    mat = phi.T @ weighted(phi) + stiffness
    transfer = np.linalg.solve(mat, phi.T @ weighted(target))
    diff = target - phi @ transfer
    h = diff.T @ weighted(diff) + transfer.T @ stiffness @ transfer
    return transfer, (h + h.T) * 0.5, diff


@dataclass
class Field:
    points: list
    source: np.ndarray
    indices: np.ndarray
    sites: np.ndarray
    radius: float
    coeff: np.ndarray
    h: np.ndarray
    gap: np.ndarray
    modes: dict
    probes: list
    qc: dict

    def jacobian_samples(self, zz):
        """Residual only, evaluated on reference organ vertices and coupling locations."""
        pts = np.vstack([*self.points, self.source])
        # D u before temporal composition. Batches limit peak memory.
        coeff = (zz @ self.coeff.T).reshape(len(zz), -1, 3)
        low = np.inf
        high = -np.inf
        for i in range(0, len(pts), 1536):
            p = pts[i : i + 1536]
            f = np.exp(-0.5 * cdist(p, self.sites, "sqeuclidean") / self.radius**2)
            df = (self.sites[None] - p[:, None]) * f[:, :, None] / self.radius**2
            for a in coeff:
                du = df.transpose(0, 2, 1) @ a
                det = np.linalg.det(np.eye(3) + du)
                low = min(low, float(det.min()))
                high = max(high, float(det.max()))
        return dict(minimum=low, maximum=high, points=len(pts), times=len(zz))


def build(e):
    g = e.geo
    points = [
        g.physical_delta(np.asarray(p["v"]).reshape(-1, 3) - g.centers.mean(0))
        for p in g.parts[:7]
    ]
    tree = cKDTree(np.vstack(points[:5]))
    dist, index = tree.query(e.x)
    source = tree.data[index]
    normal = gaussian_filter1d(e.x - source, 2.0, axis=0, mode="nearest")
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1.0e-5)
    # Points every ~9 mm, at 2 length scales in depth. No absolute CT origin.
    loc = np.linspace(0, len(source) - 1, 17).round().astype(int)
    sites = np.vstack([source[loc], source[loc] - 13.0 * normal[loc]])
    radius = 14.0
    axes = [
        np.arange(a - 18.0, b + 19.0, 5.0) for a, b in zip(source.min(0), source.max(0))
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[
        (tree.query(grid)[0] <= 13.0) & (cKDTree(source).query(grid)[0] <= 36.0)
    ]
    coeff, h, diff = solve_transfer(
        source, normal, shape_basis(e.x), sites, grid, radius
    )
    field = {}
    for i, p in enumerate(points, 1):
        fn = np.exp(-0.5 * cdist(p, sites, "sqeuclidean") / radius**2)
        u = (
            (fn @ coeff.reshape(len(sites), -1))
            .reshape(len(p), 3, 15)
            .transpose(2, 0, 1)
        )
        field[str(i)] = g.display_delta(u)
    probes = []
    limits = np.r_[0, np.cumsum([len(p) for p in points[:5]])]
    ids = np.searchsorted(limits[1:], index, side="right")
    for ix in np.linspace(0, len(source) - 1, 13).round().astype(int):
        probes.append([int(ids[ix]) + 1, int(index[ix] - limits[ids[ix]])])
    qc = dict(
        median_proxy_mm=np.median(dist),
        p95_proxy_mm=np.percentile(dist, 95),
        myocardium_median_mm=np.median(cKDTree(points[0]).query(e.x)[0]),
        near_counts=np.bincount(ids, minlength=5).tolist(),
        quadrature=len(grid),
        sites=len(sites),
        radius_mm=radius,
        ev_min=np.linalg.eigvalsh(h).min(),
    )
    return Field(
        points, source, index, sites, radius, coeff, h, diff, field, probes, qc
    )

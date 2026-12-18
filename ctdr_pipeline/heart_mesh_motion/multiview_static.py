"""Research-only static translation of one CT template. No cross-view point IDs."""

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .bone_local_match import build_edge_field
from .reviewed_static_pose import model_edge


def outer_edge(mask):
    """Exclude enclosed background islands in projection. Never alter the CT mesh."""
    return model_edge(ndimage.binary_fill_holes(np.asarray(mask, bool)))


def edge_xy(mask):
    y, x = np.where(outer_edge(mask))
    return np.column_stack((x, y)).astype(float)


def weak_samples(image, mask, exclude, radius=24):
    """Image ridges near the initial outer silhouette. Deliberately unverified."""
    image = np.asarray(image, float)
    if not (image.shape == mask.shape == exclude.shape) or not 0 < radius <= 32:
        raise ValueError("Invalid native grid or search band")
    valid = ndimage.binary_fill_holes(image > 0) & ~exclude
    mask = ndimage.binary_fill_holes(mask)
    if not valid.any() or not model_edge(mask).any():
        return np.empty((0, 2))
    field = build_edge_field(ndimage.gaussian_filter(image, 2), valid, quantile=0.80)
    # Approximate model normals from a smoothed mask, avoiding the crop line.
    edge = model_edge(mask)
    dist, pos = ndimage.distance_transform_edt(~edge, return_indices=True)
    y, x = field["xy"][:, ::-1].astype(int).T
    gy, gx = np.gradient(ndimage.gaussian_filter(mask.astype(float), 4))
    v, u = pos[:, y, x]
    normals = np.c_[gx[v, u], gy[v, u]]
    cos = np.abs((normals * field["directions"]).sum(1)) / np.maximum(
        np.linalg.norm(normals, axis=1), 1e-8
    )
    keep = (dist[y, x] <= radius) & (cos >= 0.87)
    # Thin to one sample per four-pixel cell. Do not connect across gaps.
    samples = field["xy"][keep]
    _, index = np.unique(samples.astype(int) // 4, axis=0, return_index=True)
    return samples[index]


def distance_stats(mask, observed):
    edge = edge_xy(mask)
    if not len(observed) or not len(edge):
        return None
    values = cKDTree(edge).query(observed)[0]
    return dict(
        mean_px=float(values.mean()),
        p95_px=float(np.percentile(values, 95)),
        n=len(values),
        beyond24_pct=float(100 * np.mean(values > 24)),
    )


def make_view(cam, mask, xy, centre, weight=1.0):
    xy = np.asarray(xy, float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or len(xy) < 12
        or not np.isfinite(xy).all()
        or np.any(xy < 0)
        or np.any(xy > np.asarray(cam.image_hw)[::-1] - 1)
        or mask.shape != cam.image_hw
        or not np.isfinite(weight)
        or weight <= 0
    ):
        raise ValueError("Insufficient samples, invalid coordinates or invalid view weight")
    edge = outer_edge(mask)
    if edge.sum() < 12:
        raise ValueError("Insufficient projected contour")
    sid = (cam.detector_center_lps_mm - cam.source_lps_mm) @ cam.n_lps
    depth = (np.asarray(centre) - cam.source_lps_mm) @ cam.n_lps
    if not 0 < depth < sid:
        raise ValueError("Invalid reference depth")
    mm = cam.spacing_row_col_mm[::-1] * depth / sid
    plane = np.stack((cam.u_lps, cam.v_lps))
    distance = ndimage.distance_transform_edt(~edge, sampling=mm[::-1])
    return dict(xy=xy, plane=plane, linear=plane / mm[:, None], field=distance, weight=weight)


def estimate(views):
    """Common LPS translation with a first-order image shift at reference depth.

    The caller must rerasterize the actual translated vertices for evaluation.
    A single camera fits only its two in-plane coordinates. Multiple cameras
    constrain a shared 3-vector. No free per-camera residual translations.
    """
    if not views:
        raise ValueError("Missing views")
    if (
        len(views) > 1
        and np.linalg.svd(np.vstack([v["plane"] for v in views]), compute_uv=False)[-1] < 0.1
    ):
        raise ValueError("No adequate independent angular baseline")
    basis = np.eye(3) if len(views) > 1 else views[0]["plane"]

    def cost(parameters):
        delta = parameters @ basis
        energy = 0.0
        for view in views:
            query = view["xy"] - view["linear"] @ delta
            clipped = np.clip(query, 0, np.array(view["field"].shape)[::-1] - 1)
            d = ndimage.map_coordinates(view["field"], clipped.T[::-1], order=1, mode="nearest")
            d += np.linalg.norm((query - clipped) / np.linalg.norm(view["linear"], axis=1), axis=1)
            energy += view["weight"] * (np.hypot(2.0, d) - 2.0).mean()
        return float(energy + 0.004 * (delta @ delta))

    zero = np.zeros(len(basis))
    best = minimize(
        cost,
        zero,
        method="Powell",
        bounds=[(-8, 8)] * len(zero),
        options=dict(maxfev=400, xtol=0.01, ftol=0.00001),
    )
    if not np.isfinite(best.fun) or best.fun > cost(zero):
        raise ValueError("No usable translation")
    return dict(
        delta_lps_mm=(best.x @ basis).tolist(),
        initial_proxy=cost(zero),
        final_proxy=float(best.fun),
        converged=bool(best.success),
        at_bound=bool(np.max(np.abs(best.x)) >= 7.92),
        geometry_accepted=False,
        independent_accuracy=False,
    )

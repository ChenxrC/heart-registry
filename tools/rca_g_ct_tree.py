"""CTA-only first-order side tracks. Only summary is suitable for persistence."""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric


STEP = 0.45  # isotropic search grid, mm
LIMIT = 19.0  # consider only the proximal portion of each side track


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def _sample(path, arc, at):
    return np.stack([np.interp(at, arc, axis) for axis in path.T], axis=-1)


def _grid(vol, pitch, segment):
    # Common lattice origin for overlapping tiles. Do not replicate intensities
    # across the boundary of the cardiac crop.
    margin = LIMIT + 4
    lo = np.maximum(0, np.floor((segment.min(0) - margin) / STEP))
    hi = np.minimum(
        np.floor((np.array(vol.shape) - 1) * pitch / STEP),
        np.ceil((segment.max(0) + margin) / STEP),
    )
    shape = tuple((hi - lo + 1).astype(int))
    scale = STEP / pitch
    hu = ndi.affine_transform(
        vol,
        np.diag(scale),
        lo * scale,
        output_shape=shape,
        output=np.float32,
        order=1,
        cval=-1024,
    )
    return ndi.gaussian_filter(hu, 0.5), lo * STEP


def _solver(hu, seeds, cut):
    # Exclude broad pools *locally* before looking for connectivity. Rejecting
    # the entire connected component would also remove a narrow attached arm.
    mask = hu >= cut
    filled = ndi.uniform_filter(mask, 11, mode="constant", output=np.float32) > 0.76
    # A thick portion of the known trunk can fill this window too. It is not
    # evidence of a chamber unless the bulk continues away from the trunk.
    trunk = np.zeros_like(mask)
    trunk[tuple(seeds.T)] = True
    filled &= ~ndi.maximum_filter(trunk, 9, mode="constant")
    mask &= ~ndi.maximum_filter(filled, 13, mode="constant")
    seeds = seeds[mask[tuple(seeds.T)]]
    if not len(seeds):
        return None
    labels, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    keep = np.zeros(n + 1, bool)
    keep[labels[tuple(seeds.T)]] = True
    take = keep[labels]
    indices = np.nonzero(take)
    lo = np.maximum(0, np.array([a.min() for a in indices]) - 1)
    hi = np.minimum(hu.shape, np.array([a.max() for a in indices]) + 2)
    box = tuple(map(slice, lo, hi))
    support = take[box]
    depth = ndi.distance_transform_edt(support) * STEP
    penalty = 1 + 0.70 / (0.20 + np.minimum(2.0, depth))
    solver = MCP_Geometric(np.where(support, penalty, np.inf), sampling=(STEP,) * 3)
    distance, _ = solver.find_costs([tuple(x) for x in seeds - lo])
    # Prefer a central tip over a side-wall voxel with a slightly longer walk.
    # Truncate *before* finding maxima so an oblique arm that leaves the
    # search region still has a reachable endpoint inside the tile.
    valid = distance <= LIMIT * 2.5
    quality = np.where(valid, distance + 1.9 * depth, -np.inf)
    peaks = (quality == ndi.maximum_filter(quality, 7)) & (distance >= 5.5) & valid
    return solver, np.argwhere(peaks), lo


def _tube(vol, pitch, path, cut):
    # Transverse contrast must surround the distal arm. A bright wall or chamber
    # rim cannot earn support solely by staying above the core intensity cut.
    center = ndi.map_coordinates(
        vol, (path / pitch).T, order=1, output=float, cval=-1024
    )
    if np.percentile(center, 10) < cut - 18 or center.min() < cut - 52:
        return False
    tangent = np.gradient(path, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
    u = np.cross(tangent, np.eye(3)[np.argmin(abs(tangent), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(tangent, u)
    a = np.arange(16) * np.pi / 8
    ring = path[:, None, :] + 2.55 * (
        u[:, None, :] * np.cos(a[:, None]) + v[:, None, :] * np.sin(a[:, None])
    )
    around = ndi.map_coordinates(
        vol, (ring / pitch).transpose(2, 0, 1), order=1, output=float, cval=4096
    )
    away = _arc(path) >= 2.75
    isolated = around[away] < np.minimum(cut + 25, center[away, None] - 35)
    return np.mean(isolated.mean(1) >= 0.625) >= 0.60


def _trace(raw, line, arc, root, tree):
    path = ndi.gaussian_filter1d(raw, 0.85, axis=0, mode="nearest")
    path[0] = line[root]
    d = _arc(path)
    if d[-1] < 5.0:
        return None
    end = min(LIMIT, d[-1])
    path = _sample(path, d, np.linspace(0, end, 1 + int(np.ceil(end / 0.4))))
    path[0] = line[root]
    if _arc(path)[-1] < 5.0 or tree.query(path[-1])[0] < 3.0:
        return None
    # A continuation of an incompletely traced main is not a side track.
    if min(arc[root], arc[-1] - arc[root]) < 2.0:
        start = arc[root] < arc[-1] - arc[root]
        p = _sample(line, arc, 3.0 if start else arc[-1] - 3.0)
        t = (line[0] if start else line[-1]) - p
        e = path[10] - path[0]
        if e @ t > 0.78 * np.linalg.norm(t) * np.linalg.norm(e):
            return None
    return path


def _attach(path, line, arc, root):
    # A multi-source distance transform joins an oblique tube at the nearest
    # *wall*, downstream of its actual takeoff. Intersect the proximal axis
    # with the main only if it is straight and the intercept is well supported.
    d = _arc(path)
    region = path[(d >= min(4.0, d[-1] * 0.46)) & (d <= 10.0)]
    center = region.mean(0)
    _, singular, v = np.linalg.svd(region - center, full_matrices=False)
    if singular[0] < 1.0 or singular[1] > 0.30 * singular[0]:
        return root, path
    direction = v[0] if v[0] @ (region[-1] - region[0]) > 0 else -v[0]
    ds = arc - arc[root]
    delta = center - line
    length = delta @ direction
    radial = np.linalg.norm(delta - length[:, None] * direction, axis=1)
    good = (abs(ds) <= 5.5) & (length >= 2.2) & (length <= 12.0) & (radial <= 1.0)
    if not good.any():
        return root, path
    idx = int(np.argmin(np.where(good, radial**2 + 0.035 * ds**2, np.inf)))
    if idx == root:
        return root, path
    adjusted = path + (line[idx] - path[0]) * np.clip(1 - d[:, None] / 4.0, 0, 1)
    adjusted[0] = line[idx]
    s = _arc(adjusted)
    end = min(LIMIT, s[-1])
    if end < 5.1:
        return root, path
    return idx, _sample(adjusted, s, np.linspace(0, end, 1 + int(np.ceil(end / 0.4))))


def _proposals(vol, pitch, line, arc, cuts):
    tree = cKDTree(line)
    dense = _sample(line, arc, np.linspace(0, arc[-1], int(arc[-1] / 0.18) + 2))
    bins = np.floor(arc / 32).astype(int)
    for tile in np.unique(bins):
        hu, base = _grid(vol, pitch, line[bins == tile])
        q = np.unique(np.rint((dense - base) / STEP).astype(int), axis=0)
        seeds = q[np.all((q >= 0) & (q < hu.shape), axis=1)]
        for cut in cuts:
            result = _solver(hu, seeds, cut)
            if result is None:
                continue
            solver, peaks, lo = result
            for tip in peaks:
                raw = (np.array(solver.traceback(tuple(tip))) + lo) * STEP + base
                root = int(tree.query(raw[0])[1])
                if bins[root] != tile or tree.query(raw[-1])[0] < 3.0:
                    continue
                path = _trace(raw, line, arc, root, tree)
                if path is None:
                    continue
                new, adjusted = _attach(path, line, arc, root)
                if (
                    new != root
                    and _arc(adjusted)[-1] >= 5.0
                    and _tube(vol, pitch, adjusted, cut)
                ):
                    root, path = new, adjusted
                elif not _tube(vol, pitch, path, cut):
                    continue
                yield dict(
                    root=root, line=path, length_mm=float(_arc(path)[-1]), cut=cut
                )
            del solver, result


def _same(a, b, arc):
    # Distinct daughters can leave from the same point. Compare proximal tracks
    # rather than distal endpoints, which can split again or be cut short.
    if abs(arc[a["root"]] - arc[b["root"]]) > 4.0:
        return False
    p, q = a["line"], b["line"]
    x = _sample(p, _arc(p), [2.5, 3.5, 4.5, 5.0])
    y = _sample(q, _arc(q), [2.5, 3.5, 4.5, 5.0])
    d = np.linalg.norm(x[:, None] - y[None, :], axis=2)
    return max(d.min(0).mean(), d.min(1).mean()) < 1.85


def _merge(rows, arc):
    # One vote per distinct threshold, even if the vessel has distal daughters.
    groups = []
    for row in sorted(rows, key=lambda r: -r["length_mm"]):
        for group in groups:
            if _same(group[0], row, arc):
                group.append(row)
                break
        else:
            groups.append([row])
    items = []
    for group in groups:
        # Use the longest supported representative. Unreplicated tracks remain
        # visible as exploratory candidates, with their actual vote count.
        items.append(dict(group[0], votes=len({r["cut"] for r in group})))
    return sorted(items, key=lambda r: (-r["votes"], r["root"], -r["length_mm"]))


def extract(vol, pitch, line):
    """Input ZYX int16 HU, ZYX pitch and ZYX mm trunk. Return private tracks, QC."""
    vol, pitch, line = (
        np.asarray(vol),
        np.asarray(pitch, float),
        np.asarray(line, float),
    )
    if (
        vol.dtype != np.int16
        or vol.ndim != 3
        or min(vol.shape) < 2
        or pitch.shape != (3,)
        or not np.isfinite(pitch).all()
        or np.any(pitch <= 0)
        or line.ndim != 2
        or line.shape[1] != 3
        or len(line) < 2
        or not np.isfinite(line).all()
        or np.any(line < 0)
        or np.any(line > (np.array(vol.shape) - 1) * pitch)
    ):
        raise ValueError("Invalid CTA or trunk geometry")
    arc = _arc(line)
    if np.any(np.diff(arc) < 1e-6) or arc[-1] < 5:
        raise ValueError("Degenerate trunk")
    hu = ndi.map_coordinates(vol, (line / pitch).T, order=1, output=float)
    mid = int(np.clip(np.median(hu) * 0.32, 115, 170))
    cuts = (max(80, mid - 50), max(98, mid - 24), mid, mid + 35)
    rows = list(_proposals(vol, pitch, line, arc, cuts))
    items = _merge(rows, arc)
    stats = dict(
        thresholds=len(cuts),
        proposals=len(rows),
        candidates=len(items),
        repeated=sum(r["votes"] >= 2 for r in items),
        unanimous=sum(r["votes"] == len(cuts) for r in items),
    )
    return items, stats

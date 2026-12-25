"""Research-only distal candidate extraction, in physical ZYX mm.

Every step needs a connected thresholded CTA path, independent threshold
agreement and transverse contrast. Returned paths are private in-memory
arrays. A QC record intentionally contains no coordinates or identifiers.
"""

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

STEP = 0.45
HALF = 37
WINDOW = 13.0
MIN_NEW = 3.5
SAMPLE = 0.4


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def _at(p, d, at):
    return np.stack([np.interp(at, d, a) for a in p.T], axis=-1)


def _resample(p, end=None):
    arc = _arc(p)
    last = arc[-1] if end is None else min(end, arc[-1])
    return _at(p, arc, np.linspace(0, last, max(2, int(np.ceil(last / SAMPLE)) + 1)))


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


def near_overlap(path, other, *, skip_mm=3.0, radius_mm=1.5, min_run_mm=4.0):
    """Flag persistent proximity of one extension to another *single* path.

    Sample the candidate every <=0.15 mm, using exact point-to-segment
    distances to the comparison line. Do not concatenate independent branches.
    first_mm is the start of the first persistent run, measured along path.
    This detects potential duplicate vessel assignments, not patency.
    """
    a, b = np.asarray(path, float), np.asarray(other, float)
    if (
        not np.all(np.isfinite([skip_mm, radius_mm, min_run_mm]))
        or skip_mm < 0
        or radius_mm <= 0
        or min_run_mm <= 0
        or any(
            p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all()
            for p in (a, b)
        )
    ):
        raise ValueError("Invalid path or overlap criterion")
    arc = _arc(a)
    result = dict(overlap=False, first_mm=None, longest_mm=0.0, min_distance_mm=None)
    if arc[-1] <= skip_mm:
        return result
    sample = np.linspace(skip_mm, arc[-1], int(np.ceil((arc[-1] - skip_mm) / 0.15)) + 1)
    q = _at(a, arc, sample)
    if len(b) == 1:
        b = np.vstack([b, b])
    edge = np.diff(b, axis=0)
    length2 = np.maximum(np.sum(edge**2, axis=1), 1.0e-16)
    d = np.empty(len(q))
    for i in range(0, len(q), 120):
        diff = q[i : i + 120, None, :] - b[:-1]
        fraction = np.clip(np.einsum("ijk,jk->ij", diff, edge) / length2, 0, 1)
        dist = np.linalg.norm(diff - fraction[:, :, None] * edge, axis=2)
        d[i : i + len(dist)] = dist.min(axis=1)
    result["min_distance_mm"] = float(d.min())
    runs = ndi.find_objects(ndi.label(d <= radius_mm)[0])
    for (sl,) in runs:
        run = float(sample[sl.stop - 1] - sample[sl.start])
        result["longest_mm"] = max(result["longest_mm"], run)
        if run >= min_run_mm - 1.0e-9 and not result["overlap"]:
            result.update(overlap=True, first_mm=float(sample[sl.start]))
    return result


def _sample(vol, pitch, p):
    return ndi.map_coordinates(
        vol, np.moveaxis(p / pitch, -1, 0), order=1, output=np.float32, cval=-1024
    )


def _profile(vol, pitch, p):
    """Quality tests on original data rather than the working segmentation."""
    tang = _unit(
        np.gradient(ndi.gaussian_filter1d(p, 1.8, axis=0, mode="nearest"), axis=0)
    )
    u = _unit(np.cross(tang, np.eye(3)[np.argmin(abs(tang), axis=1)]))
    v = np.cross(tang, u)
    half = 16
    a = np.arange(2 * half) * np.pi / half
    rays = u[:, None] * np.cos(a[:, None]) + v[:, None] * np.sin(a[:, None])
    hu = _sample(vol, pitch, p)
    around = _sample(vol, pitch, p[:, None] + 2.8 * rays)
    ring = _sample(vol, pitch, p[:, None] + 3.65 * rays)
    ok = (around < np.minimum(200, hu[:, None] - 45)) | (
        ring < np.minimum(180, hu[:, None] - 60)
    )
    # A large pool edge often has an apparent contrast in one direction only.
    opposite = ok[:, :half] & ok[:, half:]
    # A thin bright sheet can be dark along most rays, but remains bright in
    # both senses of at least one transverse direction for several sections.
    inner = _sample(vol, pitch, p[:, None] + 1.6 * rays)
    broad = np.minimum(np.minimum(inner, around), ring) >= np.clip(
        hu[:, None] * 0.48, 112.0, 190.0
    )
    paired = (broad[:, :half] & broad[:, half:]).any(1)
    sheet = ndi.uniform_filter1d(paired.astype(float), 5, mode="constant") >= 0.75
    # Reject also motion along a sheet edge when broad rays repeatedly point
    # to one side only. A local crossing can create a few such sections.
    sheet |= (
        ndi.uniform_filter1d((broad.sum(1) >= 2).astype(float), 9, mode="constant")
        >= 0.87
    )
    return hu, ok.mean(1), np.where(sheet, 0.0, opposite.mean(1))


def _cost_paths(hu, cut, exclude):
    """Detect geodesic endpoints in one overlapping physical tile."""
    m = hu >= cut
    if not m[HALF, HALF, HALF]:
        return
    filled = ndi.uniform_filter(m, 11, output=np.float32, mode="constant") > 0.77
    m &= ~ndi.maximum_filter(filled, 13, mode="constant")
    m &= ~exclude
    labels, _ = ndi.label(m, structure=np.ones((3, 3, 3), bool))
    label = labels[HALF, HALF, HALF]
    if not label:
        return
    vox = np.argwhere(labels == label)
    low = np.maximum(0, vox.min(0) - 1)
    high = np.minimum(hu.shape, vox.max(0) + 2)
    tile = tuple(map(slice, low, high))
    support = labels[tile] == label
    depth = ndi.distance_transform_edt(support) * STEP
    price = (
        1.0
        + 1.0 / (0.18 + np.minimum(2.0, depth))
        + 0.45 * np.maximum(0.0, (230.0 - hu[tile]) / 130.0) ** 2
    )
    solver = MCP_Geometric(np.where(support, price, np.inf), sampling=(STEP,) * 3)
    distance, _ = solver.find_costs([tuple(HALF - low)])
    # Find the furthest accessible local section; snap towards central tips.
    rank = np.where(np.isfinite(distance), distance + 3.5 * depth, -np.inf)
    peaks = (
        (rank == ndi.maximum_filter(rank, 9)) & np.isfinite(distance) & (distance > 4.0)
    )
    tips = np.argwhere(peaks)
    if not len(tips):
        return
    for idx in np.argsort(-rank[tuple(tips.T)])[:36]:
        raw = np.asarray(solver.traceback(tuple(tips[idx]))) + low - HALF
        yield raw * STEP


def _blocked(hu, tip, prior, avoid):
    # Block return to the known line and collisions with other extracted vessels.
    mask = np.zeros(hu.shape, bool)
    prev = _resample(prior)
    points = prev[_arc(prev) < _arc(prev)[-1] - 2.5]
    for points, width in ((points, 1.7), (avoid, 2.25)):
        if points is None or not len(points):
            continue
        q = np.rint((points - tip) / STEP).astype(int) + HALF
        q = q[np.all((q >= 0) & (q < hu.shape), axis=1)]
        if len(q):
            occ = np.zeros_like(mask)
            occ[tuple(q.T)] = True
            mask |= ndi.distance_transform_edt(~occ) * STEP <= width
    return mask


@dataclass
class _Segment:
    path: np.ndarray
    length: float
    cut: int
    forward: float
    quality: float
    votes: int = 1


def _tile(vol, pitch, prior, avoid):
    tip = prior[-1]
    ds = _arc(prior)
    heading = _unit(tip - _at(prior, ds, max(0.0, ds[-1] - 3.2)))
    tail = _sample(vol, pitch, prior[ds >= ds[-1] - 4.0])
    lo = int(np.clip(0.28 * np.median(tail), 88, 120))
    cuts = (lo, lo + 28, lo + 57, lo + 96)
    scale = STEP / pitch
    hu = ndi.affine_transform(
        vol,
        np.diag(scale),
        tip / pitch - HALF * scale,
        output_shape=(2 * HALF + 1,) * 3,
        output=np.float32,
        order=1,
        cval=-1024,
    )
    hu = ndi.gaussian_filter(hu, 0.5)
    if hu[HALF, HALF, HALF] < cuts[1]:
        return [], "weak_seed"
    exclude = _blocked(hu, tip, prior, avoid)
    if exclude[HALF, HALF, HALF]:
        return [], "collision_at_seed"
    items = []
    reason = "no_connected_tube"
    for cut in cuts:
        for raw in _cost_paths(hu, cut, exclude):
            path = ndi.gaussian_filter1d(raw, 1.1, axis=0, mode="nearest")
            path[0] = 0.0
            path = _resample(path, WINDOW)
            d = _arc(path)
            if d[-1] < MIN_NEW:
                continue
            forward = float(heading @ _unit(_at(path, d, 3.0)))
            if forward < -0.12 or (path @ heading).min() < -1.3:
                reason = "turn_back"
                continue
            path += tip
            phu, ring, both = _profile(vol, pitch, path)
            # Never cross a dark gap or advance into an unbounded bright region.
            failed = (phu < max(85.0, cut - 32)) | (
                (d >= 1.8) & ((ring < 0.60) | (both < 0.25))
            )
            if failed.any():
                k = np.flatnonzero(failed)[0]
                path = path[:k]
                reason = "contrast_or_shape"
                if len(path) < 2 or d[k - 1] < MIN_NEW:
                    continue
            length = d[len(path) - 1]
            if np.linalg.norm(path[-1] - tip) < 0.62 * length:
                continue
            quality = float(
                np.mean(np.minimum(1.0, phu[: len(path)] / 300) * ring[: len(path)])
            )
            items.append(_Segment(path, float(length), int(cut), forward, quality))
    if not items:
        return [], reason
    # Require a second threshold to support the actual distal tip as well.
    for s in items:
        seen = {s.cut}
        for other in items:
            if other.cut in seen or other.length + 0.95 < s.length:
                continue
            loc = np.linspace(0, s.length, 9)
            gap = np.linalg.norm(
                _at(s.path, _arc(s.path), loc) - _at(other.path, _arc(other.path), loc),
                axis=1,
            )
            if np.percentile(gap, 90) < 1.05 and gap[-1] < 1.35:
                seen.add(other.cut)
        s.votes = len(seen)

    def rank(a):
        return a.length + 2.0 * a.forward + 2.0 * a.quality + 0.35 * a.votes

    keep = []
    for s in sorted(items, key=rank, reverse=True):
        if s.votes < 2:
            continue
        if any(cKDTree(u.path).query(s.path[-1])[0] < 2.3 for u in keep):
            continue
        keep.append(s)
    return keep, ("threshold_disagreement" if not keep else "supported")


def _validate(vol, pitch, line, avoid, limit_mm, max_paths):
    vol = np.asarray(vol)
    pitch = np.asarray(pitch, float)
    line = np.asarray(line, float)
    if (
        vol.ndim != 3
        or min(vol.shape) < 2
        or vol.dtype != np.int16
        or pitch.shape != (3,)
        or not np.isfinite(pitch).all()
        or np.any(pitch <= 0)
        or line.ndim != 2
        or line.shape[1] != 3
        or len(line) < 2
        or not np.isfinite(line).all()
        or np.any(line < 0)
        or np.any(line > (np.array(vol.shape) - 1) * pitch)
        or np.any(np.diff(_arc(line)) < 1.0e-6)
        or _arc(line)[-1] < 2.0
        or not np.isfinite(limit_mm)
        or not MIN_NEW <= limit_mm <= 100
        or not isinstance(max_paths, int)
        or not 1 <= max_paths <= 10
    ):
        raise ValueError("Invalid CTA grid, seed line or budget")
    if avoid is not None:
        avoid = np.asarray(avoid, float)
        if not avoid.size:
            avoid = None
        elif avoid.ndim != 2 or avoid.shape[1] != 3 or not np.isfinite(avoid).all():
            raise ValueError("Invalid exclusion points")
    return vol, pitch, line, avoid


def _search(vol, pitch, line, avoid, limit_mm, max_paths):
    vol, pitch, line, avoid = _validate(vol, pitch, line, avoid, limit_mm, max_paths)
    first, why = _tile(vol, pitch, line, avoid)
    if not first:
        return [], why
    output = []
    for choice in first[:max_paths]:
        path = line[-1:].copy()
        segment = choice
        votes = []
        while True:
            remaining = limit_mm - _arc(path)[-1]
            # Maintain a small lookahead on long segments; only commit the
            # last voxels when no further agreement can be found.
            commit = segment.length
            if commit > 10.5 and remaining > commit + 0.5:
                commit -= 2.0
            addition = _resample(segment.path, min(remaining, commit))
            path = np.vstack([path, addition[1:]])
            votes.append(segment.votes)
            if limit_mm - _arc(path)[-1] < 0.05:
                why = "length_budget"
                break
            rows, why = _tile(vol, pitch, np.vstack([line, path[1:]]), avoid)
            if not rows:
                if commit < segment.length:
                    path = np.vstack([path[: -len(addition) + 1], segment.path[1:]])
                break
            segment = rows[0]
        # Smooth joins without changing the attachment or unsupported tips.
        smooth = ndi.gaussian_filter1d(path, 1.15, axis=0, mode="nearest")
        smooth[[0, -1]] = path[[0, -1]]
        p = _resample(smooth, limit_mm)
        hu, ring, _ = _profile(vol, pitch, p)
        if hu.min() < 85:
            p = path
            hu, ring, _ = _profile(vol, pitch, p)
        qc = dict(
            length_mm=float(_arc(p)[-1]),
            stop=why,
            votes=int(min(votes)),
            tiles=len(votes),
            candidates=len(first),
            core_p10_hu=float(np.percentile(hu, 10)),
            core_above_150_fraction=float(np.mean(hu >= 150)),
            ring_support=float(np.mean(ring >= 0.60)),
            forward_cosine=choice.forward,
        )
        output.append((p, qc))
    return output, "supported"


def extend_many(vol, pitch, line, avoid=None, *, limit_mm=55.0, max_paths=3):
    """Return (path, QC) per distinct daughter in the first physical window."""
    return _search(vol, pitch, line, avoid, limit_mm, max_paths)[0]


def extend(vol, pitch, line, avoid=None, *, limit_mm=55.0):
    """First-supported continuation, or the unchanged terminal point and reason."""
    rows, why = _search(vol, pitch, line, avoid, limit_mm, 1)
    if rows:
        return rows[0]
    return np.asarray(line, float)[-1:].copy(), dict(
        length_mm=0.0,
        stop=why,
        votes=0,
        tiles=0,
        candidates=0,
        core_p10_hu=None,
        core_above_150_fraction=None,
        ring_support=None,
        forward_cosine=None,
    )

"""In-memory H cardiac segmentation, CT-only trunk candidates and transport.

Input volume indexing and spacing are ZYX, +Z superior, +Y posterior, +X left.
Public seed and curve arrays are XYZ voxel centres relative to this crop. No
XA geometry, XA imagery or held-out data are used. Only summary dictionaries
are for reports. Keep labels, seed lists, curves and branches in memory.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

if __package__:
    from . import rca_g_organ_inference as organs, rca_tube_probe as tube
    from . import rca_e_phase as phase, rca_g_ct_tree as tree
else:
    import rca_g_organ_inference as organs
    import rca_tube_probe as tube
    import rca_e_phase as phase
    import rca_g_ct_tree as tree


LABELS = organs.LABELS
KNOTS = (70, 78, 86)
REF = 78


def segment(ref, spacing):
    """Seven labels plus background. Audit and license checks run in the worker."""
    return organs.infer_subprocess(ref, spacing)


def _grid(ref, spacing, labels):
    d = np.asarray(spacing, float)
    if d.shape != (3,) or not np.all(np.isfinite(d) & (d > 0)):
        raise ValueError("Expected three positive ZYX spacings")
    if (
        ref.ndim != 3
        or min(ref.shape) < 8
        or ref.dtype.kind not in "iuf"
        or not np.isfinite(ref).all()
        or labels.shape != ref.shape
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() >= len(LABELS)
    ):
        raise ValueError("Missing CT data or invalid seven-label grid")
    return d


def _points(seeds, shape):
    a = np.asarray(seeds, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Expected at least two finite XYZ seeds")
    if np.any(a < 0) or np.any(a > np.subtract(shape[::-1], 1)):
        raise ValueError("Seed outside the CT crop")
    return a[:, ::-1]


def _percentile(x, p=95):
    return round(float(np.percentile(x, p)), 3)


def _line_qc(vol, d, line):
    stack = tube.sections(vol, line, d, n=49, res=0.17)
    r, c = np.ogrid[-24:25, -24:25]
    radius = np.hypot(r, c) * 0.17
    core = stack[:, radius < 0.4].mean(1)
    around = stack[:, (radius > 2.3) & (radius < 3.6)]
    contrast = core - np.median(around, axis=1)
    # Exclude truncated transverse sections. Constant padding from the section
    # sampler must not artificially improve apparent lumen contrast.
    margin = np.minimum(line, (np.subtract(vol.shape, 1) * d) - line).min(axis=1)
    supported = (core >= 150) & (contrast >= 85) & (margin >= 3.6)
    bounds = np.flatnonzero(np.diff(np.r_[False, ~supported, False])).reshape(-1, 2)
    lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
    arc = np.r_[0, lengths.cumsum()]
    edges = np.r_[0, 0.5 * (arc[:-1] + arc[1:]), arc[-1]]
    gap = max((edges[j] - edges[i] for i, j in bounds), default=0)
    return dict(
        samples=len(line),
        length_mm=round(float(arc[-1]), 3),
        median_core_hu=_percentile(core, 50),
        median_contrast_hu=_percentile(contrast, 50),
        core_above_150=int((core >= 150).sum()),
        signal_fraction=round(float((core >= 150).mean()), 4),
        border_risk_fraction=round(float((margin < 3.6).mean()), 4),
        supported_fraction=round(float(supported.mean()), 4),
        peak_over_800_fraction=round(float((core > 800).mean()), 4),
        max_gap_mm=round(float(gap), 3),
    )


def _valid_curve(line, shape, d):
    return bool(
        np.isfinite(line).all()
        and np.all(line >= 0)
        and np.all(line <= np.subtract(shape, 1) * d)
        and np.linalg.norm(np.diff(line, axis=0), axis=1).min() > 1.0e-5
    )


def _raw(ref, d, points, band):
    mm = points * d
    if np.any(np.linalg.norm(np.diff(mm, axis=0), axis=1) < 1.0):
        raise ValueError("Adjacent seeds are too close")
    rough = tube.arc(mm, step=0.45)
    if np.any(rough < 0) or np.any(rough > np.subtract(ref.shape, 1) * d):
        raise ValueError("Seed spline leaves the crop")
    return tube.ridge_path(ref, d, mm, band=band)


def trace(volumes, spacing, labels, seeds=None, *, band=4.8):
    """Return three corresponding XYZ voxel paths and scalar-only diagnostics.

    Seeds go from proximal to distal on 78%. If omitted, use the top-ranked
    image-only candidate. Identical point indices across phases describe the
    CT transport hypothesis, not independently measured fiducials.
    """
    if set(volumes) != set(KNOTS):
        raise ValueError("Expected all three H phases")
    ref = volumes[REF]
    d = _grid(ref, spacing, labels)
    for vol in volumes.values():
        if (
            vol.shape != ref.shape
            or vol.dtype.kind not in "iuf"
            or not np.isfinite(vol).all()
        ):
            raise ValueError("All phases must share the same crop")
    if not 1 <= band <= 12:
        raise ValueError("Invalid search band in mm")
    source = "seeds"
    if seeds is None:
        proposals = suggest(ref, d, labels)
        if not proposals:
            raise ValueError("No automatic candidate. Review CT and supply seeds.")
        seeds = proposals[0]
        source = "automatic_candidate"
    raw = _raw(ref, d, _points(seeds, ref.shape), band)
    p = tube.recenter(ref, d, raw)
    if not _valid_curve(p, ref.shape, d):
        raise ValueError("Reference trace outside CT or degenerate")
    curves = {REF: p}
    stats = {REF: _line_qc(ref, d, p)}
    hits = ndi.map_coordinates(labels, (p / d).T, order=0)
    stats[REF].update(
        in_pool_fraction=round(float((hits >= 2).mean()), 4),
        in_myocardium_fraction=round(float((hits == 1).mean()), 4),
        recenter_p95_mm=_percentile(np.linalg.norm(p - raw, axis=1)),
    )
    for k in KNOTS[::2]:
        # Forward and reverse mappings are fitted separately. Report cycle
        # closure on the propagated points before normal-plane recentering.
        m, cycle = phase.warp_probe(ref, volumes[k], p, d)
        if not _valid_curve(m, ref.shape, d):
            raise ValueError("Transport leaves CT crop or degenerates")
        q = tube.recenter(volumes[k], d, m)
        if not _valid_curve(q, ref.shape, d):
            raise ValueError("Refined trace outside CT or degenerate")
        curves[k] = q
        displacement = np.linalg.norm(q - p, axis=1)
        ratios = np.linalg.norm(np.diff(q, axis=0), axis=1) / np.linalg.norm(
            np.diff(p, axis=0), axis=1
        )
        stats[k] = dict(
            _line_qc(volumes[k], d, q),
            cycle_p95_mm=_percentile(cycle),
            recenter_p95_mm=_percentile(np.linalg.norm(q - m, axis=1)),
            motion_p95_mm=_percentile(displacement),
            motion_median_mm=_percentile(displacement, 50),
            step_ratio_p05=_percentile(ratios, 5),
            step_ratio_p95=_percentile(ratios, 95),
        )
    midpoint = np.linalg.norm(0.5 * (curves[70] + curves[86]) - p, axis=1)
    summary = dict(
        reference_phase=REF,
        source=source,
        phases=stats,
        midpoint_median_mm=_percentile(midpoint, 50),
        midpoint_p95_mm=_percentile(midpoint),
        independent_midpoint=False,
        requires_review=True,
    )
    return {k: (curves[k] / d)[:, ::-1].copy() for k in KNOTS}, summary


def branches(ref, spacing, curve):
    """Return exploratory side tracks on the reference grid and aggregate counts."""
    d = np.asarray(spacing, float)
    p = _points(curve, ref.shape) * d
    tracks, qc = tree.extract(ref, d, p)
    return [
        dict(
            root=int(b["root"]),
            line=(b["line"] / d)[:, ::-1].copy(),
            votes=int(b["votes"]),
            length_mm=float(b["length_mm"]),
        )
        for b in tracks
    ], qc


def _surface(mask):
    return np.argwhere(mask & ~ndi.binary_erosion(mask))


def _aortic_face(seg, h):
    """Anterior ascending aortic component per slice, right/anterior sector."""
    points = []
    for z, slab in enumerate(seg == 6):
        lab, n = ndi.label(slab)
        if not n:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        ids = np.flatnonzero(sizes * h * h > 80) + 1
        if not len(ids):
            continue
        yc, xc, part = min((*ndi.center_of_mass(slab, lab, i), i) for i in ids)
        rim = _surface(lab == part)
        y, x = (rim - [yc, xc]).T * h
        rim = rim[(x < 5) & (y < 7) & (x + y < 0)]
        if len(rim):
            points.append(np.column_stack((np.full(len(rim), z), rim)))
    if not points:
        raise ValueError("No suitable aortic root mask. Supply manual CT seeds.")
    return cKDTree(np.vstack(points) * h)


def _proposals(img, seg, contrast, h, trees, cut, root_radius_mm):
    # Broad bright basins can connect several vessels. Exclude marked pools
    # and require positive local contrast before testing connectivity.
    face, ra, rv = trees
    ridge = (img >= cut) & (contrast > 35) & (seg < 2)
    support = np.argwhere(ridge)
    if not len(support):
        return
    p = support * h
    a = ra.query(p, distance_upper_bound=34)[0]
    b = rv.query(p, distance_upper_bound=34)[0]
    near = np.minimum(a, b)
    ok = near < 26
    roots = (
        face.query(p, distance_upper_bound=root_radius_mm)[0] <= root_radius_mm
    ) & ok
    if not roots.any():
        return
    valid = np.zeros_like(ridge)
    valid[tuple(support[ok].T)] = True
    lab, _ = ndi.label(valid, np.ones((3, 3, 3), int))
    good = np.unique(lab[tuple(support[roots].T)])
    size = np.bincount(lab.ravel())
    good = good[size[good] > 30]
    if not good.size:
        return
    usable = np.isin(lab[tuple(support.T)], good)
    ix = support[usable]
    lo = ix.min(0)
    shape = ix.max(0) - lo + 1
    ix -= lo
    mask = np.zeros(tuple(shape), bool)
    mask[tuple(ix.T)] = True
    depth = ndi.distance_transform_edt(mask) * h
    q = tuple(support[usable].T)
    score = (
        np.clip((img[q] - 120) / 240, 0, 1) * 0.45
        + np.clip((contrast[q] - 30) / 180, 0, 1) * 0.55
    )
    costs = np.full(tuple(shape), np.inf)
    costs[tuple(ix.T)] = (
        1.0
        + 0.45 / np.minimum(2.0, depth[tuple(ix.T)])
        + 1.15 * (1 - score)
        + 0.015 * near[usable]
    )
    starts = ix[roots[usable]]
    solver = MCP_Geometric(costs, sampling=(h,) * 3)
    dist, _ = solver.find_costs([tuple(row) for row in starts])
    # Trace only the better separated endpoints, then score entire paths.
    reward = dist[tuple(ix.T)] + 2.4 * depth[tuple(ix.T)]
    tips = []
    for idx in np.argsort(reward)[::-1]:
        if not np.isfinite(reward[idx]):
            continue
        if reward[idx] < 20 or len(tips) >= 42:
            break
        end = ix[idx]
        if tips and np.linalg.norm(end - np.asarray(tips), axis=1).min() * h < 7.5:
            continue
        tips.append(end)
        path = np.asarray(solver.traceback(tuple(end))) + lo
        line = ndi.gaussian_filter1d(
            path.astype(float) * h, 1.0, axis=0, mode="nearest"
        )
        arc = tree._arc(line)
        if arc[-1] < 13 or arc[-1] > 230:
            continue
        leftout = face.query(line)[0]
        if np.max(leftout) < 11:
            continue
        # A descending trajectory close to the right chambers is given more
        # weight, without enforcing a fixed distal target or a fixed length.
        da = ra.query(line)[0]
        db = rv.query(line)[0]
        at = tuple(path.T)
        intensity = np.clip((img[at] - 130) / 190, 0, 1)
        edge = np.clip((contrast[at] - 40) / 160, 0, 1)
        groove = np.exp(-np.maximum(da, db) / 21.0)
        fit = 0.20 + 0.23 * intensity + 0.32 * edge + 0.25 * groove
        width = depth[tuple((path - lo).T)]
        grade = (fit * np.clip(width / 1.2, 0.42, 1)).mean() * arc[-1]
        grade += 0.24 * np.clip(line[0, 0] - line[-1, 0], -40, 40)
        grade += 0.10 * np.clip(line[0, 2] - line[:, 2].min(), 0, 35)
        grade -= 0.4 * leftout[0]
        count = 1 + int(np.ceil(arc[-1] / 5))
        yield float(grade), tree._sample(line, arc, np.linspace(0, arc[-1], count))


def suggest(ref, spacing, labels, *, limit=6, root_radius_mm=6.5):
    """Rank seed chains from aortic proximity and CT contrast alone.

    The proposals are hypotheses, not verified artery labels. An empty return
    means no connected track was found with these arterial entrance priors.
    """
    d = _grid(ref, spacing, labels)
    if not 1.0 <= root_radius_mm <= 15.0 or not isinstance(limit, int) or limit < 1:
        raise ValueError("Invalid aortic search radius or candidate count")
    h = 0.75
    # Limit the computational grid to the two right chambers plus margin.
    boxes = ndi.find_objects(labels, max_label=7)
    if any(boxes[k - 1] is None for k in (4, 5, 6)):
        raise ValueError("Need right atrium, right ventricle and aorta for proposals")
    margin = np.ceil(32 / d).astype(int)
    right = boxes[3:5]
    lo = np.maximum(0, np.min([[s.start for s in b] for b in right], axis=0) - margin)
    hi = np.minimum(
        ref.shape, np.max([[s.stop for s in b] for b in right], axis=0) + margin
    )
    shape = tuple(np.floor((hi - lo - 1) * d / h).astype(int) + 1)

    def sample(arr, order, dtype):
        return ndi.affine_transform(
            arr, np.diag(h / d), lo, output_shape=shape, order=order, output=dtype
        )

    img = sample(ref, 1, np.float32)
    seg = sample(labels, 0, np.uint8)
    trees = (
        _aortic_face(seg, h),
        cKDTree(_surface(seg == 4) * h),
        cKDTree(_surface(seg == 5) * h),
    )
    contrast = np.clip(img, -120, 720)
    contrast -= ndi.gaussian_filter(contrast, 2.45 / h)
    rows = []
    for cut in (160, 105):
        rows.extend(_proposals(img, seg, contrast, h, trees, cut, root_radius_mm))
    results = []
    for _, candidate in sorted(rows, key=lambda x: -x[0]):
        if any(cKDTree(p).query(candidate)[0].max() < 6 for p in results):
            continue
        results.append(candidate)
        if len(results) >= limit:
            break
    return [(p / d + lo)[:, ::-1].copy() for p in results]

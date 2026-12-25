"""In-memory mineral candidates in the small axial E CTA field. No XA inputs."""
import numpy as np
from scipy import ndimage as ndi


def _eb_components(hu, pitch, stride, radius):
    """Detect on a near-isotropic grid. Revisit native samples before projection."""
    nz, ny, nx = hu.shape
    sy, sx = stride[1:]
    grid = pitch * stride
    vol = hu.reshape(nz, ny // sy, sy, nx // sx, sx).mean(axis=(2, 4), dtype=np.float32)
    y = (np.arange(vol.shape[1])[:, None] - (vol.shape[1]-1)/2) * grid[1]
    x = (np.arange(vol.shape[2])[None, :] - (vol.shape[2]-1)/2) * grid[2]
    # Posterior includes the off-centre spine. Avoid the cardiac core and circular rim.
    r = np.hypot(x, y)
    wall = (y < -.51*radius) | (y > .40*radius) | ((abs(x) > .62*radius) & (r > .71*radius))
    wall &= r < radius - .8

    def window(width):
        return tuple(2*np.maximum(1, np.rint(.5*(width/grid-1)).astype(int)) + 1)

    # Veto compact, nearly filled enhanced interiors and their immediate boundaries.
    # Compute this before the wall cut so cropped chambers do not look like thin ribs.
    filled = ndi.uniform_filter((vol >= 150) & (vol < 630), size=window(6.5),
                                mode="constant", output=np.float32)
    pool = ndi.maximum_filter(filled > .86, size=window(8.5), mode="constant")
    del filled
    support = (vol >= 225) & (vol <= 1800)
    counts = dict(dense=int(support.sum()))
    support &= wall
    counts["in_wall"] = int(support.sum())
    support &= ~pool
    del pool
    counts["outside_pool"] = int(support.sum())
    # Weakly attenuating trabeculae must lie near a cortical candidate.
    support &= ndi.maximum_filter(support & (vol >= 480), size=window(5.), mode="constant")
    counts["near_cortex"] = int(support.sum())
    labels, n = ndi.label(support, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(labels[support], minlength=n+1) * grid.prod()
    del support
    reject = dict(small=0, weak=0, tubular=0, oversized=0)
    keep = np.zeros(n+1, dtype=bool)
    for k, box in enumerate(ndi.find_objects(labels), 1):
        span = np.array([sl.stop - sl.start for sl in box]) * grid
        if sizes[k] < 45. or span.max() < 11. or np.sort(span)[1] < 4.5:
            reject["small"] += 1
            continue
        if sizes[k] > 180000.:
            reject["oversized"] += 1
            continue
        local = labels[box] == k
        high = vol[box][local]
        if (np.count_nonzero(high >= 480)*grid.prod() < max(5., .055*sizes[k])
                or np.percentile(high, 99) < 530):
            reject["weak"] += 1
            continue
        coords = np.argwhere(local)*grid
        # Reject small-calibre lines even when oblique to the voxel axes. A solid
        # round, long tube is less specific than a broad or flattened cortex.
        a, b, c = np.sqrt(np.maximum(0., np.linalg.eigvalsh(np.cov(coords.T))))
        if b < 1.22 or (c > 3*b and b < 3.6 and a > .74*b and np.median(high) < 650):
            reject["tubular"] += 1
            continue
        keep[k] = True
    selected = np.flatnonzero(keep)
    stats = dict(grid_counts=counts, components=int(n), retained=len(selected), rejected=reject)
    return np.nonzero(keep[labels]), stats


def _eb_bins(xyz, weights, edge):
    """One signal-weighted centroid per occupied cubic bin, without thinning."""
    if not len(xyz):
        return xyz, weights, edge
    while True:
        bins = np.floor(xyz / edge).astype(np.int32)
        bins -= bins.min(axis=0)
        keys = np.ravel_multi_index(bins.T, bins.max(axis=0) + 1)
        ids, inv = np.unique(keys, return_inverse=True)
        if len(ids) <= 150000:
            break
        edge *= 1.25
    inv = inv.ravel()
    mass = np.bincount(inv, weights)
    centroid = np.column_stack([np.bincount(inv, weights*axis)/mass for axis in xyz.T])
    return centroid.astype(np.float32), mass.astype(np.float32), edge


def _eb_region(xyz, radius):
    x, y = xyz[:, 0], xyz[:, 1]
    return np.where(y < -.51*radius, 0, np.where((y > .40*radius) & (abs(x) < .68*radius),
                                               1, np.where(x > 0, 2, 3)))


def bone_cloud(hu, spacing):
    """Return centred LPS xyz mm, density times mm³, and coordinate-free QC.

    Input is ascending z,y,x with verified identity LPS orientation. The gates are
    heuristic and conservative. A retained region does not establish bone identity.
    """
    hu = np.asarray(hu)
    pitch = np.asarray(spacing, dtype=float)
    if (hu.ndim != 3 or hu.dtype.kind != "i" or hu.dtype.itemsize != 2 or min(hu.shape) < 8
            or pitch.shape != (3,) or not np.isfinite(pitch).all() or np.any(pitch <= 0)):
        raise ValueError("Expected an axial int16 HU volume and positive zyx spacing")
    extent = np.asarray(hu.shape) * pitch
    radius = min(extent[1:])/2
    stride = np.array([1] + [2 if s < .48 and n % 2 == 0 else 1
                             for s, n in zip(pitch[1:], hu.shape[1:])])
    cells, stats = _eb_components(hu, pitch, stride, radius)
    center = (np.array(hu.shape)-1)/2
    coords, values = [], []
    for dy in range(stride[1]):
        for dx in range(stride[2]):
            idx = (cells[0], cells[1]*stride[1]+dy, cells[2]*stride[2]+dx)
            value = hu[idx]
            valid = (value >= 225) & (value <= 1800)
            loc = np.column_stack([i[valid] for i in idx])
            coords.append(((loc - center)*pitch)[:, ::-1].astype(np.float32))
            values.append(value[valid])
    xyz = np.concatenate(coords)
    v = np.concatenate(values)
    del coords, values, cells
    w = (np.clip((v.astype(np.float32)-180.)/620., 0., 1.4) * pitch.prod()).astype(np.float32)
    raw_regions = np.bincount(_eb_region(xyz, radius), minlength=4)
    xyz, w, edge = _eb_bins(xyz, w, 1.)
    regions = _eb_region(xyz, radius)
    total = float(w.sum(dtype=float))
    breakdown = {}
    for i, name in enumerate(("anterior", "posterior", "left_wall", "right_wall")):
        part = regions == i
        fraction = float(w[part].sum(dtype=float))/total if total else 0.
        breakdown[name] = dict(points=int(part.sum()), volume_ml=round(float(raw_regions[i]*pitch.prod()/1000), 4),
                               weight_fraction=round(fraction, 4))
    z_count = int(len(np.unique(np.floor((xyz[:, 2]/extent[0]+.5)*8))))
    rim = float(np.mean(np.hypot(xyz[:, 0], xyz[:, 1]) > radius-4)) if len(xyz) else 0.
    flags = []
    if not len(xyz):
        flags.append("no_supported_candidates")
    else:
        if sum(item["weight_fraction"] >= .08 for item in breakdown.values()) < 2:
            flags.append("single_dominant_region")
        if z_count < 4:
            flags.append("short_axial_coverage")
        if rim > .65:
            flags.append("near_fov_boundary")
        if len(xyz) < 800:
            flags.append("sparse")
    stats.update(status=("empty" if not len(xyz) else "limited" if flags else "ok"),
                 warnings=flags, points=len(xyz), voxels=len(v),
                 volume_ml=round(float(len(v)*pitch.prod()/1000), 4), weight_mm3=round(total, 3),
                 regions=breakdown, axial_eighths=z_count, rim_fraction=round(rim, 4),
                 bin_mm=round(edge, 4))
    return xyz, w, stats

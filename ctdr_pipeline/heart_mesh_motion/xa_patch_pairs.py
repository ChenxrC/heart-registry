"""Dense detector texture candidates. Keep point coordinates on the server.

Uses no camera, branch, or motion parameters. Agreement of static patches
does not establish anatomical identity. Only stats are aggregate counts.
"""

import numpy as np
from scipy.ndimage import gaussian_filter as _pp_gauss


def _pp_background(frames):
    idx = np.linspace(0, len(frames)-1, min(len(frames), 9)).round().astype(int)
    f = frames[idx].astype(np.float32)
    lo, hi = np.percentile(f[:, 64:448:4, 64:448:4], [2, 98], axis=(1, 2))
    f -= lo[:, None, None]
    f /= np.maximum(hi-lo, .025)[:, None, None]
    # Bright temporal quantile suppresses short dark transits. Clip strong
    # edges before spatial filtering to limit their influence on nearby sites.
    k = int(.75*len(f))
    f.partition(k, axis=0)
    base = f[k].clip(-.25, 1.25)
    return np.stack([
        (_pp_gauss(base, 2.) - _pp_gauss(base, 9.)).clip(-.10, .10),
        (_pp_gauss(base, 4.) - _pp_gauss(base, 18.)).clip(-.18, .18)
    ])


def _pp_grid(radius, step, inner=0):
    y, x = np.mgrid[-radius:radius+1:step, -radius:radius+1:step]
    ok = np.maximum(abs(x), abs(y)) >= inner
    return np.column_stack((x[ok], y[ok]))


def _pp_describe(image, xy, offsets):
    pieces = []
    for channel, delta in zip(image, offsets):
        x, y = xy.T
        u, v = delta.T
        p = channel[y[:, None]+v, x[:, None]+u]
        p -= p.mean(axis=1, keepdims=True)
        # Very flat patches retain a small norm, reducing their score.
        energy = np.maximum(np.sum(p*p, axis=1, keepdims=True), len(delta)*.004**2)
        pieces.append(p / np.sqrt(2*energy))
    return np.concatenate(pieces, axis=1)


def _pp_dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _pp_samples(cine, offsets):
    early, late = (_pp_background(part) for part in np.array_split(cine, 2))
    avg = .5*(early+late)
    xy = _pp_grid(190, 5) + 256
    xy = xy[np.linalg.norm(xy-255.5, axis=1) <= 190]
    # Prefer genuine two-dimensional structure over the edge of a wire.
    dy, dx = np.gradient(avg[0])
    x, y = xy.T
    a, b, c = (_pp_gauss(p, 10.)[y, x] for p in (dx*dx, dy*dy, dx*dy))
    structure = (a*b-c*c > .065*(a+b)**2) & (a+b > 1.e-6)
    xy = xy[structure]
    de, dl = (_pp_describe(im, xy, offsets) for im in (early, late))
    xy = xy[_pp_dot(de, dl) > .40]
    return xy, avg, early, late


def _pp_distinct(scores, i, j, dest):
    # A nearby grid point samples the same structure. Compare to the next
    # well-separated peak anywhere else on the detector instead.
    result = np.zeros(len(i), dtype=bool)
    for start in range(0, len(i), 96):
        s = slice(start, start+96)
        d = dest[j[s]]
        near = ((d[:, 0, None]-dest[:, 0])**2 + (d[:, 1, None]-dest[:, 1])**2) < 20**2
        rows = scores[i[s]]
        rows[near] = -2.
        runner = rows.max(axis=1)
        result[s] = (runner > -2.) & (scores[i[s], j[s]] > runner+.045)
    return result


def _pp_reciprocal(a, b, offsets):
    xa, xb = a[0], b[0]
    da, db = (_pp_describe(data[1], data[0], offsets) for data in (a, b))
    scores = da @ db.T
    j = scores.argmax(axis=1)
    peak = scores[np.arange(len(xa)), j]
    i = np.flatnonzero((peak >= .52) & (peak == scores.max(axis=0)[j]))
    j = j[i]
    mutual = len(i)
    ok = _pp_distinct(scores, i, j, xb) & _pp_distinct(scores.T, j, i, xa)
    return xa[i[ok]], xb[j[ok]], mutual


def _pp_refine(a, b, xa, xb, offsets):
    # Search the quantization cell at full resolution, independently in
    # each direction. Return the best target coordinate for each source.
    delta = _pp_grid(4, 1)
    points = xb[:, None, :]+delta
    src = _pp_describe(a, xa, offsets)
    dst = _pp_describe(b, points.reshape(-1, 2), offsets)
    score = np.einsum("ij,ikj->ik", src, dst.reshape(len(xa), len(delta), -1))
    return points[np.arange(len(xa)), score.argmax(axis=1)]


def _pp_context(a, b, xa, xb):
    # A large smooth patch can correlate with many unrelated patches. Compare
    # the outer ring with alternate positions over the same view in both
    # directions. This is an empirical contrast test, not a p-value.
    offsets = (_pp_grid(54, 6, 30),)*2
    da, db = (_pp_describe(view[1], xy, offsets) for view, xy in ((a, xa), (b, xb)))

    def threshold(src, view):
        sites = view[0][::max(1, len(view[0])//1000)]
        scores = src @ _pp_describe(view[1], sites, offsets).T
        return scores.mean(axis=1) + 3.6*scores.std(axis=1)

    ring = _pp_dot(da, db)
    cut = np.maximum(threshold(da, b), threshold(db, a))
    return ring, ring > np.maximum(cut, .22)


def match_patch_pair(a, b, *, support_probe=False):
    """Return original xy pairs shaped (N, 2, 2) and JSON-safe integer counts."""
    a, b = np.asarray(a), np.asarray(b)
    for cine in (a, b):
        if cine.ndim != 3 or cine.shape[1:] != (512, 512) or len(cine) < 4:
            raise ValueError("Expected at least four 512 x 512 frames per view")
        if not np.isfinite(cine).all():
            raise ValueError("Non-finite XA input")
    offsets = (_pp_grid(16, 4), _pp_grid(24, 6))
    aa, bb = (_pp_samples(cine, offsets) for cine in (a, b))
    stats = dict(stable_a=len(aa[0]), stable_b=len(bb[0]), mutual=0, distinct=0,
                 refined=0, repeatable=0, context=0, count=0)
    empty = dict(points=np.empty((0, 2, 2)), stats=stats)
    if support_probe:
        empty["tentative"] = np.empty((0, 2, 2))
    if min(len(aa[0]), len(bb[0])) < 2:
        return empty
    xa, xb, stats["mutual"] = _pp_reciprocal(aa, bb, offsets)
    stats["distinct"] = len(xa)
    if not len(xa):
        return empty
    # A dense field may yield thousands of overlapping candidates. Only the
    # highest scoring proposals undergo pixel-level refinement.
    score = _pp_dot(_pp_describe(aa[1], xa, offsets), _pp_describe(bb[1], xb, offsets))
    ix = np.argsort(-score)[:512]
    xa, xb = xa[ix], xb[ix]
    stats["refined"] = len(xa)
    pb = _pp_refine(aa[1], bb[1], xa, xb, offsets)
    pa = _pp_refine(bb[1], aa[1], pb, xa, offsets)
    back = np.linalg.norm(pa-xa, axis=1)
    # Test early and late separately at the SAME pixels. A ring of context
    # outside both descriptor supports is evaluated only after matching.
    def agree(t, region):
        return _pp_dot(_pp_describe(aa[t], xa, region), _pp_describe(bb[t], pb, region))

    early, late = agree(2, offsets), agree(3, offsets)
    valid = (back <= 2.) & (np.minimum(early, late) > .30)
    stats["repeatable"] = int(valid.sum())
    extra = {}
    if support_probe:
        # No geometry, surrounding context or cardiac data in this sample.
        picks, mask = [], valid.copy()
        for k in np.argsort(-(early+late)):
            if mask[k]:
                picks.append([xa[k], pb[k]])
                mask &= np.sum((xa-xa[k])**2, axis=1) >= 24**2
                mask &= np.sum((pb-pb[k])**2, axis=1) >= 24**2
        extra["tentative"] = np.asarray(picks, dtype=float).reshape(-1, 2, 2)
    ring, context = _pp_context(aa, bb, xa, pb)
    valid &= context
    stats["context"] = int(valid.sum())
    # Avoid counting overlapping patches as independent evidence.
    keep = []
    for k in np.argsort(-(early+late+ring)):
        if valid[k]:
            keep.append([xa[k], pb[k]])
            valid &= np.sum((xa-xa[k])**2, axis=1) >= 24**2
            valid &= np.sum((pb-pb[k])**2, axis=1) >= 24**2
    stats["count"] = len(keep)
    return dict(points=np.asarray(keep, dtype=float).reshape(-1, 2, 2), stats=stats, **extra)

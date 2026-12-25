"""Server-side XA background candidates, independent of cameras and landmarks.

Only the integer counts in stats are for reporting. Points stay in memory.
Reproducible image texture can still come from equipment or superposed anatomy.
"""

import numpy as np
from scipy.ndimage import gaussian_filter as _sp_blur
from scipy.spatial.distance import cdist as _sp_cdist
from skimage.feature import SIFT as _sp_SIFT


def _sp_features(frames):
    # No frame, brightness normalization or feature shared between time halves.
    ix = np.linspace(0, len(frames)-1, min(len(frames), 13)).round().astype(int)
    f = frames[ix].astype(np.float32)
    lo, hi = np.percentile(f[:, 64:448:4, 64:448:4], [2, 98], axis=(1, 2))
    f -= lo[:, None, None]
    f /= np.maximum(hi-lo, .025)[:, None, None]
    # Suppress transient dark vessels, fine wires and broad exposure gradients.
    base = np.percentile(f, 78, axis=0).astype(np.float32)
    band = _sp_blur(base, 1.8) - _sp_blur(base, 9.)
    local = np.sqrt(_sp_blur(band**2, 15.) + .014**2)
    image = .5 + .48*np.tanh(band/(1.8*local))
    empty = (image, np.empty((0, 2)), np.empty((0, 128)))
    if image[64:448, 64:448].std() < .02:
        return empty
    sift = _sp_SIFT(upsampling=1, n_octaves=4, c_dog=.006)
    try:
        sift.detect_and_extract(image)
    except RuntimeError:  # skimage raises when no extrema survive.
        return empty
    xy = getattr(sift, "positions", sift.keypoints)[:, ::-1]
    # Keep descriptor support away from collimation, lettering and frame edges.
    ok = (np.linalg.norm(xy-255.5, axis=1) < 193) & (sift.sigmas <= 9)
    xy = xy[ok]
    desc = sift.descriptors[ok].astype(float)
    roots = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1.))
    return image, xy, roots


def _sp_votes(dist, xy):
    """Distinct nearest descriptor, ignoring other orientations of one peak."""
    idx = np.argmin(dist, axis=1)
    nearby = _sp_cdist(xy[idx], xy) < 8.
    runner_up = np.where(nearby, np.inf, dist).min(axis=1)
    closest = dist[np.arange(len(idx)), idx]
    # A ratio alone is unreliable for almost-identical repeated descriptors.
    return idx, (np.isfinite(runner_up) & (runner_up > .20)
                 & (closest < .9*runner_up) & (closest < .54))


def _sp_patch(image, xy):
    x, y = np.rint(xy).astype(int)
    p = image[y-24:y+25, x-24:x+25]
    return p-p.mean()


def _sp_surround(image, xy):
    # Independent context outside the central patch. Suppresses accidental
    # central similarities that can recur in two static half-sequences.
    x, y = np.rint(xy).astype(int)
    p = image[y-44:y+45:2, x-44:x+45:2].copy()
    p[10:35, 10:35] = 0.
    mean = p.sum()/(p.size-25**2)
    p[10:35, 10:35] = mean
    return p-mean


def _sp_ncc(a, b):
    return np.sum(a*b) / max(np.sqrt(np.sum(a*a)*np.sum(b*b)), 1.e-8)


def _sp_texture(p):
    # Reject a single line/edge and small isolated marks. Require texture over
    # a wider region than the SIFT peak used to propose a match.
    dy, dx = np.gradient(p)
    a, b, c = np.sum(dx*dx), np.sum(dy*dy), np.sum(dx*dy)
    if a*b-c*c < .055*(a+b)**2 or p.std() < .04:
        return False
    energy = dx*dx+dy*dy
    return np.sum(energy[14:35, 14:35]) < .70*(a+b)


def _sp_pairs(a, b):
    im_a, xa, da = a
    im_b, xb, db = b
    pairs = []
    if min(len(xa), len(xb)) < 2:
        return pairs
    dist = _sp_cdist(da, db)
    ab, va = _sp_votes(dist, xb)
    ba, vb = _sp_votes(dist.T, xa)
    for i in np.flatnonzero(va & vb[ab] & (ba[ab] == np.arange(len(ab)))):
        j = ab[i]
        pa, pb = _sp_patch(im_a, xa[i]), _sp_patch(im_b, xb[j])
        if not (_sp_texture(pa) and _sp_texture(pb)):
            continue
        ncc = _sp_ncc(pa, pb)
        if ncc >= .48 and _sp_ncc(_sp_surround(im_a, xa[i]), _sp_surround(im_b, xb[j])) >= .2:
            pairs.append((np.array([xa[i], xb[j]]), ncc-dist[i, j]))
    return pairs


def match_static_pair(a, b):
    """Match two distinct views. points[k] is [[ax, ay], [bx, by]] in pixels.

    Only appearance is tested. No epipolar distance, phase or other projection
    evidence enters candidate selection. Zero matches is a valid outcome.
    """
    a, b = np.asarray(a), np.asarray(b)
    for cine in (a, b):
        if cine.ndim != 3 or cine.shape[1:] != (512, 512) or len(cine) < 4:
            raise ValueError("Expected at least four 512 x 512 frames per view")
        if not np.isfinite(cine).all():
            raise ValueError("Non-finite XA input")
    early, late = [
        (_sp_features(u), _sp_features(v))
        for u, v in zip(np.array_split(a, 2), np.array_split(b, 2))
    ]
    first, second = _sp_pairs(*early), _sp_pairs(*late)
    stable = []
    for xy, score in first:
        for uv, quality in second:
            if np.max(np.linalg.norm(xy-uv, axis=1)) > 4.:
                continue
            mid = (xy+uv)/2
            # Compare each view at fixed detector pixels, without tracking.
            if all(_sp_ncc(_sp_patch(e[0], p), _sp_patch(l[0], p)) >= .7
                   for e, l, p in zip(early, late, mid)):
                stable.append((min(score, quality), mid))
    keep = []
    for _, pair in sorted(stable, key=lambda item: -item[0]):
        if all(np.min(np.linalg.norm(pair-other, axis=1)) >= 24. for other in keep):
            keep.append(pair)
    stats = dict(early_a=len(early[0][1]), early_b=len(early[1][1]),
                 late_a=len(late[0][1]), late_b=len(late[1][1]),
                 early_matches=len(first), late_matches=len(second), count=len(keep))
    return dict(points=np.asarray(keep, dtype=float).reshape(-1, 2, 2), stats=stats)

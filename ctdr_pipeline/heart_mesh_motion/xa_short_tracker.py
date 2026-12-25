"""Optional short-window correspondence checks, separate from timing estimation."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

if __package__:
    from .xa_landmark_tracker import _xa_ncc, _xa_support


def _short_maps(frames, times):
    # The brighter temporal reference uses all available frames. Only compute
    # the spatial filters for the requested short window.
    centered = np.median(frames[:, 64:-64:4, 64:-64:4], axis=(1, 2))[:, None, None] - frames
    k = (len(frames) - 1) // 5
    base = gaussian_filter(np.partition(centered, k, axis=0)[k], 1.35)
    base -= gaussian_filter(base, 9, truncate=3.)
    images, noise = {}, {}
    for t in times:
        band = gaussian_filter(centered[t], 1.35)
        band -= gaussian_filter(band, 9, truncate=3.)
        motion = np.maximum(band-base, 0.)
        # Require dark native contrast as well as temporal support. Compress
        # strong trunk responses so the small branch affects the alignment.
        # Prevent a stationary, high-contrast edge from amplifying shot noise.
        response = np.minimum(1.7*motion, np.sqrt(np.maximum(band, 0.) * motion))
        floor = max(.001, float(np.percentile(response[64:-64:4, 64:-64:4], 80)))
        images[t] = np.sqrt(np.maximum(response-.7*floor, 0.))
        noise[t] = np.sqrt(floor)
    return images, noise


def _short_peak(src, dst, point, search):
    """Common peak of two template radii. Allow differential local rotation."""
    x, y = np.rint(point).astype(int)
    edge = 47
    if min(x, y, 511-x, 511-y) < edge:
        return None
    left, right = max(x-search, edge), min(x+search, 511-edge)
    top, bottom = max(y-search, edge), min(y+search, 511-edge)
    angles = np.deg2rad(np.arange(-30, 31, 10))[:, None, None]
    sin, cos = np.sin(angles), np.cos(angles)
    maps = []
    for r in (18, 33):
        gy, gx = np.mgrid[-r:r+1, -r:r+1]
        templates = map_coordinates(src, [point[1]+sin*gx+cos*gy,
                                          point[0]+cos*gx-sin*gy], order=1)
        roi = dst[top-r:bottom+r+1, left-r:right+r+1]
        maps.append(_xa_ncc(roi, templates).max(axis=0))
    joint = .45*maps[0] + .55*maps[1]
    j, i = np.unravel_index(joint.argmax(), joint.shape)
    score = float(joint[j, i])
    if (i in (0, right-left) or j in (0, bottom-top) or score < .49
            or any(m[j, i] < .34 or m.max()-m[j, i] > .105 for m in maps)):
        return None

    def vertex(line):
        a, b, c = line
        return .5*(c-a) / max(2*b-c-a, 1.e-8)

    dx = vertex(joint[j, i-1:i+2])
    dy = vertex(joint[j-1:j+2, i])
    joint[max(0, j-8):j+9, max(0, i-8):i+9] = -1.
    if score - joint.max() < .024:
        return None
    return np.array([left+i+dx, top+j+dy]), score


def _short_link(images, noise, t, u, origin, search):
    """One link must match uniquely in both directions."""
    a = _xa_support(images[t], origin)
    if a < 1.45*noise[t]:
        return None
    forward = _short_peak(images[t], images[u], origin, search)
    if forward is None:
        return None
    xy, ncc = forward
    if _xa_support(images[u], xy) < max(.46*a, 1.45*noise[u]):
        return None
    reverse = _short_peak(images[u], images[t], xy, search)
    if reverse is None:
        return None
    fb = float(np.linalg.norm(reverse[0] - origin))
    if fb > 3.25:
        return None
    return dict(ok=True, xy=xy.tolist(), reason="direct", fb_px=fb, ncc=min(ncc, reverse[1]))


def short_tracks(frames, start, points):
    """Check native clicks within ±5 frames. No phase, projection or cross-view input.

    A direct return check and a second path from the nearest accepted frame
    must agree if both are available. Only one indirect link is permitted.
    """
    cine = np.asarray(frames, dtype=np.float32)
    seeds = np.asarray(points, dtype=float)
    if (cine.ndim != 3 or cine.shape[1:] != (512, 512) or len(cine) < 2
            or not np.isfinite(cine).all() or cine.min() < 0 or cine.max() > 1
            or isinstance(start, bool) or not isinstance(start, (int, np.integer))
            or not 0 <= start < len(cine) or seeds.shape != (2, 2)
            or not np.isfinite(seeds).all() or seeds.min() < 0 or seeds.max() > 511
            or np.linalg.norm(seeds[0]-seeds[1]) < 1):
        raise ValueError("Expected normalized cine, anchor index and two distinct native clicks")
    start = int(start)
    out = [[dict(ok=False, xy=None, reason="outside") for _ in seeds] for _ in cine]
    out[start] = [dict(ok=True, xy=s.tolist(), reason="manual") for s in seeds]
    times = range(max(0, start-5), min(len(cine), start+6))
    images, noise = _short_maps(cine, times)
    for k, seed in enumerate(seeds):
        for sign in (-1, 1):
            last = start
            for step in range(1, 6):
                t = start + sign*step
                if t not in times:
                    break
                direct = _short_link(images, noise, start, t, seed, 68 if step == 1 else 96)
                alt = None
                if last != start and abs(t-last) <= 2:
                    p = np.asarray(out[last][k]["xy"])
                    alt = _short_link(images, noise, last, t, p, 68)
                if direct and alt and np.linalg.norm(np.subtract(direct["xy"], alt["xy"])) > 4.:
                    out[t][k]["reason"] = "disagreement"
                elif direct:
                    out[t][k] = direct
                    last = t
                elif alt and alt["ncc"] >= .60 and alt["fb_px"] <= 2.:
                    out[t][k] = dict(alt, reason="two_step", via=int(last))
                else:
                    out[t][k]["reason"] = "unconfirmed"
    return out

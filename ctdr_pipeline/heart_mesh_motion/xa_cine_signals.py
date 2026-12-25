"""Server-only motion summaries. Frames and feature descriptors stay in memory."""
import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift
from scipy.signal import fftconvolve

if __package__:
    from .xa_background_control import _bg_surface, _bg_vote
    from .xa_landmark_tracker import _xa_dark_motion


def _drift(frames, static):
    """Disjoint alternating tiles: frame -> temporal background shift in pixels."""
    out = []
    for frame in frames:
        image = np.clip(gaussian_filter(frame, 1.3)-gaussian_filter(frame, 5.2), -.10, .10)
        votes = [[], []]
        for j, y in enumerate(range(72, 400, 64)):
            for i, x in enumerate(range(72, 400, 64)):
                v = _bg_vote(static[y:y+48, x:x+48], image[y-16:y+64, x-16:x+64], [16, 16])
                if v is not None:
                    votes[(i+j) % 2].append(v)
        a, b = votes
        xy = np.median(a, axis=0) if a else np.zeros(2)
        support = [sum(float(np.linalg.norm(xy-v)) <= 2.5 for v in vs) for vs in votes]
        ok = all(n >= max(4, .55*len(vs)) for n, vs in zip(support, votes))
        out.append(dict(ok=ok, xy=xy.round(3).tolist() if ok else None, support=support))
    return out


def motion_summary(frames, seeds, tracks):
    """Never use a landmark displacement, gap, or projection as a phase feature.

    The same exclusion mask is applied at every time. It covers a 64 px disk
    around each click and the union of 36 px disks around accepted tracks.
    """
    static = _bg_surface(frames, 1.)[0]
    drift = _drift(frames, static)
    stabilized = frames.copy()
    if sum(d["ok"] for d in drift) >= .8*len(frames):
        for t, d in enumerate(drift):
            if d["ok"]:
                stabilized[t] = nd_shift(frames[t], d["xy"][::-1], order=1, mode="nearest")
    else:
        stabilized = frames
    maps, noise = _xa_dark_motion(stabilized)
    yy, xx = np.mgrid[:512, :512]
    keep = (xx-255.5)**2+(yy-255.5)**2 < 211**2
    for x, y in seeds:
        keep &= (xx-x)**2+(yy-y)**2 > 64**2
    for row in tracks:
        for point in row:
            if point["ok"]:
                x, y = point["xy"]
                keep &= (xx-x)**2+(yy-y)**2 > 36**2
    maps = np.maximum(maps - 1.7*noise[:, None, None].astype("f"), 0)*keep[None]
    # Soft winsorization limits the contribution of a single bright edge.
    cap = max(.005, float(np.percentile(maps[:, ::3, ::3], 99.92)))
    response = np.minimum(maps[:, ::3, ::3], cap)
    flat = response.reshape(len(frames), -1).astype(float)
    power = np.linalg.norm(flat, axis=1)
    unit = flat / np.maximum(power[:, None], 1.e-8)
    similarity = unit @ unit.T
    # Frame-to-frame motion proxy and signed vertical displacement. Correlation
    # uses the central field only; extremely large peaks are not accepted.
    changes, dy, peaks = [], [], []
    for i, (a, b) in enumerate(zip(response[:-1], response[1:])):
        corr = fftconvolve(b, a[::-1, ::-1], mode="full")
        cy, cx = np.subtract(a.shape, 1)
        patch = corr[cy-22:cy+23, cx-22:cx+23]
        y, x = np.unravel_index(np.argmax(patch), patch.shape)
        peak = float(patch[y, x] / max(power[i]*power[i+1], 1.e-8))
        peaks.append(peak)
        dy.append(int(3*(y-22)) if peak >= .18 and max(abs(x-22),abs(y-22)) < 22 else None)
        changes.append(float(1-similarity[i, i+1]))
    return dict(power=power.round(5).tolist(), similarity=similarity.round(5).tolist(),
                change=np.round(changes, 5).tolist(), dy=dy, peaks=np.round(peaks, 5).tolist(),
                drift=drift, stabilized=stabilized is not frames, area=int(keep.sum())), static


def static_triplets(surfaces):
    """Three-way descriptor cycle check. No image or descriptor is exported."""
    from skimage.feature import match_descriptors
    try:
        from skimage.feature import SIFT
        def features(im):
            f = SIFT(upsampling=1, n_octaves=4, c_dog=.006)
            f.detect_and_extract(im)
            return f.keypoints, f.descriptors
        method = "SIFT"
    except ImportError:
        from skimage.feature import ORB
        def features(im):
            f = ORB(n_keypoints=450, fast_threshold=.045)
            f.detect_and_extract(im)
            return f.keypoints, f.descriptors
        method = "ORB"
    try:
        data = []
        for s in surfaces:
            pts, desc = features(np.clip(s/.14+.5, 0, 1))
            valid = ((pts-255.5)**2).sum(axis=1) < 200**2
            data.append((pts[valid], desc[valid]))
        if min(len(p) for p, _ in data) < 2:
            return dict(method=method, status="no_features", cycles=[])
        links = []
        for a, b in [(0, 1), (1, 2), (2, 0)]:
            pairs = match_descriptors(data[a][1], data[b][1], cross_check=True, max_ratio=.76)
            links.append(dict(pairs.tolist()))
        cycles = []
        for i, j in links[0].items():
            k = links[1].get(j)
            if k is not None and links[2].get(k) == i:
                cycles.append([p[u, ::-1].tolist() for (p, _), u in zip(data, (i, j, k))])
        return dict(method=method, status="scored", keypoints=[len(p) for p, _ in data],
                    matches=list(map(len, links)), cycles=cycles)
    except (RuntimeError, ValueError):
        return dict(method=method, status="no_features", cycles=[])

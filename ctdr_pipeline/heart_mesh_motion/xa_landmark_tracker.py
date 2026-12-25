"""Server-side validation only. No phase, projection or other view enters tracking."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve


def _xa_dark_motion(frames):
    """Remove slowly varying illumination, then subtract stationary dark responses."""
    dark = np.empty_like(frames)
    for i, frame in enumerate(frames):
        dark[i] = np.median(frame[64:-64:4, 64:-64:4]) - gaussian_filter(frame, 1.2)
    k = (len(frames) - 1) // 5
    base = np.partition(dark, k, axis=0)[k].copy()
    # Estimate background before spatial filtering to avoid retaining temporal
    # "ghosts" of vessel edges in frames acquired without contrast.
    dark -= base
    for image in dark:
        image -= gaussian_filter(image, 9, truncate=3.)
    np.maximum(dark, 0, out=dark)
    # Adaptive floor for residual background texture, sampled away from shutters.
    floor = np.maximum(.001, np.percentile(dark[:, 64:-64:4, 64:-64:4], 80, axis=(1, 2)))
    return dark, floor


def _xa_ncc(roi, templates):
    """Normalized cross-correlation for a bank of zero-mean square templates."""
    n = templates.shape[-1]

    def sums(x):
        total = np.pad(x.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return total[n:, n:] - total[:-n, n:] - total[n:, :-n] + total[:-n, :-n]

    roi = roi.astype(float)
    norm = np.sqrt(np.maximum(sums(roi**2) - sums(roi)**2 / n**2, 0.))
    zero_mean = templates.astype(float) - templates.mean(axis=(1, 2), dtype=float, keepdims=True)
    energy = np.linalg.norm(zero_mean, axis=(1, 2), keepdims=True)
    unit = zero_mean / np.maximum(energy, 1.e-8)
    corr = fftconvolve(roi[None], unit[:, ::-1, ::-1], mode="valid", axes=(1, 2))
    return np.clip(corr / np.maximum(norm, 1.e-6), -1., 1.)


def _xa_peak(src, dst, center):
    """Rotation bank, independent wide search and subpixel quadratic peak."""
    radius, search, edge = 32, 96, 45
    x, y = np.rint(center).astype(int)
    if min(x, y, 511-x, 511-y) < edge:
        return None
    left, top = max(edge, x-search), max(edge, y-search)
    right, bottom = min(511-edge, x+search), min(511-edge, y+search)
    roi = dst[top-radius:bottom+radius+1, left-radius:right+radius+1]
    angles = (0, -8, 8, -16, 16, -24, 24)
    radians = np.deg2rad(angles)[:, None, None]
    sine, cosine = np.sin(radians), np.cos(radians)
    gy, gx = np.mgrid[-radius:radius+1, -radius:radius+1]
    patches = map_coordinates(src, [center[1]+sine*gx+cosine*gy,
                                    center[0]+cosine*gx-sine*gy], order=1)
    scores = _xa_ncc(roi, patches)
    k, j, i = np.unravel_index(scores.argmax(), scores.shape)
    peak = float(scores[k, j, i])
    if i in (0, right-left) or j in (0, bottom-top) or not np.isfinite(peak):
        return None
    # Exclude the same feature at other rotations when measuring ambiguity.
    profile = scores.max(axis=0)
    profile[max(j-9, 0):j+10, max(i-9, 0):i+10] = -1.
    margin = peak - float(profile.max())

    def vertex(line):
        a, b, c = map(float, line)
        return .5*(c-a) / max(2*b-a-c, 1.e-8)

    dx = vertex(scores[k, j, i-1:i+2])
    dy = vertex(scores[k, j-1:j+2, i])
    return np.array([left+i+dx, top+j+dy]), peak, margin, angles[k]


def _xa_support(image, point):
    x, y = np.rint(point).astype(int)
    if min(x, y, 511-x, 511-y) < 22:
        return 0.
    patch = image[y-22:y+23, x-22:x+23]
    return min(float(patch.std()) * 3, float(patch[14:31, 14:31].max()))


def track_landmarks(frames, start, points):
    """Track two native (x, y) clicks on a 512-square XA cine, dark contrast.

    start is zero-based. Each frame gives two JSON-safe records. The original
    clicks are retained as manual observations. Automatic locations are only
    emitted after local checks. Quality cutoffs are heuristics, not probabilities.
    No interpolation across missing observations or frame-to-frame propagation.
    """
    raw = np.asarray(frames, dtype=np.float32)
    seeds = np.asarray(points, dtype=float)
    if (raw.ndim != 3 or raw.shape[1:] != (512, 512) or len(raw) < 2
            or not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1
            or isinstance(start, bool) or not isinstance(start, (int, np.integer))
            or not 0 <= start < len(raw) or seeds.shape != (2, 2)
            or not np.isfinite(seeds).all() or seeds.min() < 0 or seeds.max() > 511
            or np.linalg.norm(seeds[0] - seeds[1]) < 1):
        raise ValueError("Expected normalized cine, anchor index and two distinct native clicks")
    maps, noise = _xa_dark_motion(raw)
    anchor = maps[start]

    def at(t, seed):
        row = dict(xy=None, ok=False, reason="no_peak", ncc=None, back_ncc=None,
                   fb_px=None, margin=None, angle_deg=None, support_ratio=None)
        if t == start:
            return dict(row, xy=seed.tolist(), ok=True, reason="manual")
        ref = _xa_support(anchor, seed)
        if ref < 1.7 * noise[start]:
            return dict(row, reason="weak_anchor")
        forward = _xa_peak(anchor, maps[t], seed)
        if forward is None:
            return row
        point, score, margin, angle = forward
        support = _xa_support(maps[t], point)
        row.update(ncc=score, margin=margin, angle_deg=angle, support_ratio=support/ref)
        if support < max(.22 * ref, 1.7 * noise[t]) or score < .54:
            return dict(row, reason="weak_match")
        reverse = _xa_peak(maps[t], anchor, point)
        if reverse is None:
            return dict(row, reason="no_return")
        back, score_back, margin_back, _ = reverse
        row.update(back_ncc=score_back, margin=min(margin, margin_back),
                   fb_px=float(np.linalg.norm(back-seed)))
        if row["margin"] < .035:
            return dict(row, reason="ambiguous")
        if score_back < .50 or row["fb_px"] > 3.0:
            return dict(row, reason="inconsistent")
        return dict(row, xy=point.tolist(), ok=True, reason="ok")

    return [[at(t, p) for p in seeds] for t in range(len(raw))]

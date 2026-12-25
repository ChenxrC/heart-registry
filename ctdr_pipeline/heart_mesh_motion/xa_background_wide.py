"""Exploratory wide-field XA control. Returns no coordinates or directions."""

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.signal import fftconvolve


def _wide_features(cine):
    cine = np.asarray(cine)
    if cine.ndim != 3 or len(cine) < 4 or cine.shape[1:] != (512, 512):
        raise ValueError("Expected cine with at least four 512 x 512 frames")
    frames = cine[np.linspace(0, len(cine)-1, min(16, len(cine))).round().astype(int)].astype("f4")
    if not np.isfinite(frames).all():
        raise ValueError("Non-finite frame")
    lo, hi = np.percentile(frames[:, 64:448:3, 64:448:3], [3, 97], axis=(1, 2))
    frames -= lo[:, None, None]
    frames /= np.maximum(hi-lo, 1e-4)[:, None, None]
    halves = []
    for half in np.array_split(frames, 2):
        image = np.percentile(half, 75, axis=0).clip(-.2, 1.2)
        # Average into cells with the same center as the 512-pixel detector.
        a = image.reshape(128, 4, 128, 4).mean(axis=(1, 3))
        bands = []
        for low, high in ((.45, 1.7), (1.5, 4.5)):
            d = gaussian_filter(a, low) - gaussian_filter(a, high)
            # Bound bright edges, normalize local contrast, regularize flat areas.
            bands.append(d / (.004 + np.abs(d) + gaussian_filter(np.abs(d), 3.)))
        halves.append(np.array(bands))
    return np.array(halves)


def _wide_map(a, b, selected, valid):
    """Overlap-normalized FFT correlations at all integer lags of a 128-grid."""
    def conv(x, y):
        return fftconvolve(x, y[::-1, ::-1], mode="full")

    n = conv(selected, valid)
    divisor = np.maximum(n, 1.)
    score = 0.
    for x, y in zip(a, b):
        x, y = x * selected, y * valid
        sx, sy = conv(x, valid), conv(selected, y)
        xx = conv(x*x, valid) - sx*sx/divisor
        yy = conv(selected, y*y) - sy*sy/divisor
        xy = conv(x, y) - sx*sy/divisor
        score += .5*xy/np.sqrt(np.maximum(xx, 0.)*np.maximum(yy, 0.) + (.003*divisor)**2)
    overlap = n / selected.sum()
    score *= np.clip(overlap, 0., 1.)**.35
    score[overlap < .37] = -1
    # Up to 192 native pixels along either axis.
    return score[79:176, 79:176]


def _wide_corr(a, b):
    a = a - a.mean(axis=(-2, -1), keepdims=True)
    b = b - b.mean(axis=(-2, -1), keepdims=True)
    aa, bb, ab = [x.mean(axis=(-2, -1)) for x in (a*a, b*b, a*b)]
    return ab / np.sqrt(aa*bb + .003**2)


def _wide_fit(ref, mov, scale=1.):
    """Choose lag/scale on first-half fit tiles and test on later held tiles.

    Input scale maps moving pixels to reference pixels about detector center.
    The output magnitude is a candidate in reference pixels, even on rejection.
    This diagnostic cannot establish bone identity, camera pose or anatomy.
    """
    scale = float(scale)
    if not .7 <= scale <= 1.4:
        raise ValueError("Scale outside near-angle range")
    a, b = _wide_features(ref), _wide_features(mov)
    result = dict(status="weak_texture", magnitude_px=None, scale=scale,
                  before_ncc=None, after_ncc=None, support=0, held=0)
    yy, xx = np.indices((128, 128))
    center = np.maximum(abs(yy - 63.5), abs(xx - 63.5))
    train = ((center <= 48) & ((xx//16 + yy//16) % 2 == 0)).astype(float)
    if min(np.std(im[0, :, train > 0]) for im in (a, b)) < .065:
        return result, None

    def scaled(im, s):
        return np.array([affine_transform(c, np.eye(2)/s, offset=63.5*(1-1/s), order=1) for c in im])

    candidates = np.unique(np.round(np.r_[1., scale*np.arange(.90, 1.101, .025)], 6))
    maps = []
    for s in candidates:
        valid = (center < 52*s).astype(float)
        maps.append(_wide_map(a[0], scaled(b[0], s), train, valid))
    maps = np.array(maps)
    k, y, x = np.unravel_index(maps.argmax(), maps.shape)
    s = float(candidates[k])
    best = float(maps[k, y, x])
    maps[:, max(0, y-4):y+5, max(0, x-4):x+5] = -1
    ambiguous = best - maps.max() < .035 or max(abs(y-48), abs(x-48)) == 48
    dy, dx = y-48, x-48
    mag = float(np.hypot(dy, dx)*4)
    result.update(scale=s, magnitude_px=mag)
    transformed = np.array([scaled(im, s) for im in b])
    votes = [[], []]
    baseline, aligned = [], []
    for row in range(1, 7):
        for col in range(1, 7):
            group = (row+col) % 2
            i, j = row*16, col*16
            u, v = i-dy, j-dx
            if min(i, j, u, v) < 64-52*s or max(i, j, u, v)+16 > 64+52*s:
                continue
            if min(u, v) < 0 or max(u, v)+16 > 128:
                continue
            r = a[:, :, i:i+16, j:j+16]
            m = transformed[:, :, u:u+16, v:v+16]
            ncc = _wide_corr(r[group], m[group])
            before = float(_wide_corr(r[group], transformed[group, :, i:i+16, j:j+16]).mean())
            after = float(ncc.mean())
            if group:
                baseline.append(before)
                aligned.append(after)
            stable = min(_wide_corr(z[0], z[1]).mean() for z in (r, m)) > .15
            if stable and ncc.min() > .12 and after > .25 and after-before > (.04 if mag > 4 else -.03):
                votes[group].append((row, col))
    result.update(support=len(votes[0]), held=len(votes[1]))
    if baseline:
        result.update(before_ncc=float(np.median(baseline)), after_ncc=float(np.median(aligned)))

    def dispersed(points):
        return len(points) >= 4 and np.all(np.ptp(points, axis=0) >= 2)

    if best < .18 or not dispersed(votes[0]):
        result["status"] = "insufficient_fit"
    elif ambiguous:
        result["status"] = "ambiguous"
    elif (not dispersed(votes[1]) or len(aligned) < 5 or result["after_ncc"] < .22
          or result["after_ncc"]-result["before_ncc"] < (.04 if mag > 4 else -.03)):
        result["status"] = "held_inconsistent"
    else:
        result["status"] = "consistent"
    return result, 4.0*np.array([dx, dy])


def wide_control(ref, mov, scale=1.):
    """Expose only aggregate results of the single-direction test."""
    return _wide_fit(ref, mov, scale)[0]


def reciprocal_control(ref, mov, scale=1.):
    """Check inverse consistency without exporting displacement vectors."""
    forward, f = _wide_fit(ref, mov, scale)
    reverse, r = _wide_fit(mov, ref, 1./scale)
    passed = forward["status"] == reverse["status"] == "consistent"
    loop = float(np.linalg.norm(f+forward["scale"]*r)) if passed else None
    scale_error = abs(forward["scale"]*reverse["scale"]-1) if passed else None
    return dict(forward, reverse_status=reverse["status"], closure_px=loop,
                scale_error=scale_error, reciprocal=passed and loop <= 6 and scale_error <= .05)

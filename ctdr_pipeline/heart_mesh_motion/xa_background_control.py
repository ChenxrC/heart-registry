"""Near-angle XA background translation control. No anatomy or pose is inferred."""

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.signal import fftconvolve


def _bg_surface(cine, scale):
    cine = np.asarray(cine)
    if cine.ndim != 3 or cine.shape[1:] != (512, 512) or len(cine) < 4:
        raise ValueError("Expected at least four 512 x 512 frames")
    # Sample the whole exposure. Robustly normalize frame brightness, favour
    # brighter pixels over transient dark iodine and downweight moving edges.
    ix = np.linspace(0, len(cine)-1, min(21, len(cine))).round().astype(int)
    frames = cine[ix].astype(np.float32)
    if not np.isfinite(frames).all():
        raise ValueError("Non-finite XA input")
    lo, hi = np.percentile(frames[:, 64:448:3, 64:448:3], [2, 98], axis=(1, 2))
    frames -= lo[:, None, None]
    frames /= np.maximum(hi-lo, 1e-4)[:, None, None]
    np.clip(frames, -0.35, 1.35, out=frames)

    def band(stack):
        a = np.percentile(stack, 75, axis=0).astype(np.float32)
        if scale != 1:
            a = affine_transform(a, np.eye(2)/scale, offset=255.5*(1-1/scale), order=1)
        return np.clip(gaussian_filter(a, 1.3)-gaussian_filter(a, 5.2), -.10, .10)

    early, late = (band(part) for part in np.array_split(frames, 2))
    surface = band(frames) / (1 + ((early - late) / .05)**2)
    return surface, early, late


def _bg_ncc(a, b):
    a, b = a-a.mean(), b-b.mean()
    return float(np.clip(np.sum(a*b) / max(float(np.sqrt(np.sum(a*a)*np.sum(b*b))), 1e-9), -1, 1))


def _bg_vote(template, region, origin):
    """Local normalized correlation, with a distinct peak and subpixel location."""
    n = len(template)
    a = template-template.mean()
    if a.std() < .006 or min(region.shape) < n+12:
        return None

    def block_sum(array):
        ii = np.pad(array, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return ii[n:, n:] + ii[:-n, :-n] - ii[n:, :-n] - ii[:-n, n:]

    b = region.astype(float)
    ss = block_sum(b*b) - block_sum(b)**2 / a.size
    corr = fftconvolve(b, a[::-1, ::-1], mode="valid") / np.sqrt(np.maximum(ss, 1e-10)*np.sum(a*a))
    corr[ss < a.size*.006**2] = -1
    y, x = np.unravel_index(np.argmax(corr), corr.shape)
    score = corr[y, x]
    if score < .46 or min(y, x, corr.shape[0]-y-1, corr.shape[1]-x-1) < 1:
        return None
    d = np.array([[corr[y, x-1], corr[y, x+1]], [corr[y-1, x], corr[y+1, x]]])
    corr[max(0, y-8):y+9, max(0, x-8):x+9] = -1
    if score-corr.max() < .065:
        return None
    offset = (d[:, 1]-d[:, 0]) / np.maximum(2*(2*score-d.sum(axis=1)), 1e-9)
    return np.subtract(origin, [x, y]) - np.clip(offset, -.5, .5)


def _bg_quality(blocks, votes, shift, ref, mov, border):
    """Evaluate the same set of comparable tiles before and after translation."""
    support, scores, stable = [], [], 0
    a, a0, a1 = ref
    if shift is not None:
        b, b0, b1 = [affine_transform(v, np.eye(2), offset=-shift[::-1], order=1) for v in mov]
        for x, y in blocks:
            box = np.s_[y:y+48, x:x+48]
            if (x, y) in votes and np.linalg.norm(votes[x, y]-shift) <= 4:
                support.append((x, y))
                stable += int(min(_bg_ncc(a0[box], a1[box]), _bg_ncc(b0[box], b1[box])) >= .25)
            starts = np.array([[x, y], np.subtract([x, y], shift)])
            if starts.min() < border or starts.max()+48 > 512-border:
                continue
            if min(a[box].std(), mov[0][box].std(), b[box].std()) >= .006:
                scores.append([_bg_ncc(a[box], m[box]) for m in (mov[0], b)])
    before, after = map(float, np.median(scores, axis=0)) if scores else (None, None)
    spread = bool(support and np.all(np.ptp(support, axis=0) >= 128))
    return dict(blocks=len(blocks), votes=len(votes), support=len(support), stable=stable,
                spread=spread, scored=len(scores), before_ncc=before, after_ncc=after,
                gain_ncc=after-before if scores else None)


def background_control(ref, mov, scale=1.0):
    """Map mov to ref by 255.5 + scale*(xy-255.5) + shift_xy, x right/y down.

    Adjacent disjoint reference tiles alternate fit and holdout roles. The
    holdout never contributes to fitting. Both sets share the input cines.
    Thresholds are research heuristics. A failed control can still report its
    candidate for inspection. Do not transfer this shift to other projections.
    """
    scale = float(scale)
    if not .7 <= scale <= 1.4:
        raise ValueError("Invalid scale for near-angle control")
    a, b = _bg_surface(ref, 1.), _bg_surface(mov, scale)
    border = int(np.ceil(256 - min(200, 200*scale)))
    sets = [([], {}), ([], {})]
    for j, y in enumerate(range(72, 400, 64)):
        for i, x in enumerate(range(72, 400, 64)):
            blocks, votes = sets[(i+j) % 2]
            blocks.append((x, y))
            left, top = max(border, x-96), max(border, y-96)
            right, bottom = min(512-border, x+144), min(512-border, y+144)
            v = _bg_vote(a[0][y:y+48, x:x+48], b[0][top:bottom, left:right], [x-left, y-top])
            if v is not None:
                votes[x, y] = v

    train = np.array(list(sets[0][1].values()))
    shift = None
    if len(train) >= 4:
        close = np.linalg.norm(train[:, None]-train[None, :], axis=-1) <= 4
        cluster = close[np.argmax(close.sum(axis=1))]
        if cluster.sum() >= 4:
            shift = np.median(train[cluster], axis=0)
    fit, held = [_bg_quality(blocks, votes, shift, a, b, border) for blocks, votes in sets]
    status = "insufficient_fit"
    if shift is not None:
        status = "consistent"
        for key, part in (("fit", fit), ("held", held)):
            if not (part["support"] >= max(4, .6*part["votes"]) and part["spread"]
                    and part["stable"] >= max(3, .6*part["support"])):
                status = key+"_inconsistent"
                break
            if (part["scored"] < 5 or part["after_ncc"] < .38
                    or part["gain_ncc"] < (.05 if np.linalg.norm(shift) > 4 else -.02)):
                status = key+"_weak_score"
                break
    return dict(status=status, reliable=status == "consistent", scale=scale,
                shift_xy=shift.tolist() if shift is not None else None,
                support=fit["support"], fit=fit, held=held)

"""Post-fit checks against the manually traced dark region of native S7 images."""

import cv2
import numpy as np


# DICOM rectangular shutter columns 59 through 454, inclusive and one-based.
_FIELD = slice(58, 454)
_BAND = 15
_UPPER = 250
_MAX_GAP_FRACTION = 0.02


def _crossings(xy):
    """Count proper edge crossings, including the straight closing segment."""
    edges = np.roll(xy, -1, axis=0) - xy
    delta = xy[None, :, :] - xy[:, None, :]
    side = edges[:, None, 0] * delta[..., 1] - edges[:, None, 1] * delta[..., 0]
    opposite = (side * np.roll(side, -1, axis=1)) < -1e-6
    return int(np.triu(opposite & opposite.T).sum())


def _regions(arc, row):
    xy = np.asarray(arc, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
        row["reason"] = "invalid_xy"
        return None
    if np.any(xy < [_FIELD.start, 0]) or np.any(xy > [_FIELD.stop - 1, 511]):
        row["reason"] = "outside_s7_field"
        return None
    gap = float(np.linalg.norm(xy[-1] - xy[0]))
    length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    row.update(gap_px=gap, gap_fraction=gap / length if length else None)
    if gap > _BAND or gap > _MAX_GAP_FRACTION * length:
        row["reason"] = "open_arc"
        return None
    points = np.rint(xy).astype(np.int32)
    if cv2.contourArea(points) == 0:
        row["reason"] = "degenerate_arc"
        return None
    row["proper_crossings"] = _crossings(xy)
    mask = np.zeros((512, 512), np.uint8)
    cv2.fillPoly(mask, [points], 1)
    mask = mask[:, _FIELD]
    signed = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    signed -= cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = (signed < -_BAND) & (signed > -35)
    if not outside.any():
        row["reason"] = "empty_outside_ring"
        return None
    band = np.abs(signed) < _BAND
    upper = band & (np.arange(512)[:, None] < _UPPER)
    row.update(valid=True, area_px=int(mask.sum()), upper_band_px=int(upper.sum()))
    return mask.astype(bool), outside, band, upper


def _contrast(image, inside, outside, *, dark=False):
    a = float(image[inside].mean(dtype=np.float64))
    b = float(image[outside].mean(dtype=np.float64))
    return dict(inside=a, outside=b, contrast=b - a if dark else a - b)


def _features(image, band):
    def blur(sigma):
        return cv2.GaussianBlur(image, (0, 0), sigma)[band].astype(np.float64)

    return dict(low=blur(4), bandpass=blur(3) - blur(21))


def _ncc(x, y):
    a = x - x.mean()
    b = y - y.mean()
    norm = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / norm) if norm > 1e-8 else None


def _score(full, card, vessels, regions, target):
    inside, outside, band, upper = regions
    combined = card + vessels
    images = dict(
        full=full,
        card=card,
        vessels=vessels,
        combined=combined,
        background=full - combined,
    )
    support = {k: images[k] > 0 for k in ("card", "vessels", "combined")}
    overlap = {k: int((inside & support[k]).sum()) for k in ("card", "combined")}
    n = int(inside.sum())
    features = {k: _features(im, band) for k, im in images.items()}
    return dict(
        dice={
            k: 2 * count / (n + int(support[k].sum())) for k, count in overlap.items()
        },
        coverage={k: count / n for k, count in overlap.items()},
        upper_coverage={
            k: float(m[upper].mean()) if upper.any() else None
            for k, m in support.items()
        },
        contrast={k: _contrast(im, inside, outside) for k, im in images.items()},
        ncc={
            freq: {k: _ncc(t, f[freq]) for k, f in features.items()}
            for freq, t in target.items()
        },
    )


def _average(rows):
    if isinstance(rows[0], dict):
        return {k: _average([r[k] for r in rows]) for k in rows[0]}
    values = [v for v in rows if v is not None]
    return float(np.mean(values)) if values else None


def evaluate(arcs, raw, full, card, vessels, adjusted, adjusted_card, adjusted_vessels):
    """Compare supplied projections to S7 dark traces without optimizing any parameter.

    All images must share the native 512x512 orientation. Projection inputs are
    line integrals of clip(1 + HU/1000, 0, 2.5), before display windowing.
    """
    count = len(arcs)
    if not count:
        raise ValueError("No S7 traces")

    def field(x, *, cine):
        expected = (count, 512, 512) if cine else (512, 512)
        a = np.asarray(x, dtype=np.float32)
        if a.shape != expected or not np.isfinite(a).all():
            raise ValueError(f"Expected finite S7 images with shape {expected}")
        return np.ascontiguousarray(a[..., _FIELD])

    raw = field(raw, cine=True)
    fixed = [field(x, cine=False) for x in (full, card, vessels)]
    moving = [field(x, cine=True) for x in (adjusted, adjusted_card, adjusted_vessels)]
    frames, valid = [], []
    for i, arc in enumerate(arcs):
        row = dict(index=i, valid=False, reason=None, gap_px=None, gap_fraction=None)
        frames.append(row)
        regions = _regions(arc, row)
        if regions is None:
            continue
        target = _features(-raw[i], regions[2])
        scores = dict(
            raw=_contrast(raw[i], regions[0], regions[1], dark=True),
            fixed=_score(*fixed, regions, target),
            adjusted=_score(*(v[i] for v in moving), regions, target),
        )
        valid.append(scores)
        row.update(scores)
    protocol = dict(
        scope="Post-fit image comparison only. Manual darkness is not an anatomical contour or 3D truth.",
        field="Native S7, columns 58..453 inclusive, zero-based. Crop before filtering.",
        closure=f"Connect endpoints if gap <= {_BAND} px and <= {_MAX_GAP_FRACTION:.0%} of traced length. "
        "Round vertices and use cv2.fillPoly. Flag proper crossings without editing the trace.",
        support="Integral > 0. card = labels 1-5, vessels = 6-7, combined = 1-7. "
        "Background = full minus combined, a subtraction control without tissue replacement.",
        coverage="Fraction of the traced area within projected support. Upper coverage uses "
        f"the |distance| < {_BAND} px band restricted to y < {_UPPER}.",
        contrast="Inside vs 15 < outside distance < 35 px. Raw gray outside minus inside. "
        "Projected integrals inside minus outside.",
        ncc=f"Pearson r with negative raw gray in |distance| < {_BAND} px. "
        "Low = Gaussian sigma 4 px. Bandpass = Gaussian sigma 3 minus sigma 21 px.",
        mean="Unweighted per-frame means over valid traces, omitting undefined values (null).",
    )
    return dict(
        protocol=protocol,
        n_frames=count,
        n_valid=len(valid),
        frames=frames,
        mean=_average(valid) if valid else None,
    )

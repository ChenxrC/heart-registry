"""Exploratory recurrence of one segmented XA cine, independent of DTW and CT.

An accepted lag is a repetition of image shape, not ECG or absolute phase.
Only aggregate diagnostics are returned. All lag values are source frame units.
"""

import numpy as np


def _similarities(flat, eligible):
    # Normalize away multiplicative contrast before removing static structure.
    # The squared representation emphasizes the most confident vessel pixels.
    out = []
    for power in (1, 2):
        a = flat**power
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
        a -= a[eligible].mean(axis=0)
        size = np.linalg.norm(a, axis=1)
        unit = a / np.maximum(size[:, None], 1e-8)
        out.append((unit @ unit.T, size))
    return out


def _evidence(sim, valid, lag):
    # Always compare all three lags on the same start frames. Never bridge a
    # missing image by compressing the timeline. Retain two temporal halves.
    starts = np.arange(len(valid) - lag - 1)
    other = starts + lag
    good = valid[starts] & valid[other - 1] & valid[other] & valid[other + 1]
    i, j = starts[good], other[good]
    if len(i) < 4 or valid.sum() < 2 * lag:
        return None
    z = np.stack([sim[i, j + d] for d in (-1, 0, 1)], axis=1)

    def margin(rows):
        left, center, right = rows.mean(axis=0)
        return float(center - max(left, right))

    return dict(
        lag=lag,
        peak=float(z[:, 1].mean()),
        margin=margin(z),
        paired=len(i),
        halves=[margin(x) for x in np.array_split(z, 2)],
    )


def _strong(a):
    return a["peak"] > 0.30 and a["margin"] > 0.015 and min(a["halves"]) > 0


def _select(rows):
    # Check short aliases explicitly even though they are outside 4..12.
    if not rows:
        return None, [], None, "insufficient_pairs"
    peaks = sorted(
        (r for r in rows if _strong(r) and r["both"]),
        key=lambda r: (-r["peak"], r["lag"]),
    )
    if not peaks:
        return max(rows, key=lambda r: r["peak"]), [], None, "no_stable_peak"
    top = peaks[0]
    # Prefer the shorter fundamental only if its shape recurrence is competitive.
    fundamental = min(
        (
            r
            for r in peaks
            if top["lag"] % r["lag"] == 0 and top["peak"] - r["peak"] <= 0.05
        ),
        key=lambda r: r["lag"],
    )
    multiples = [
        r["lag"]
        for r in peaks
        if r["lag"] > fundamental["lag"] and r["lag"] % fundamental["lag"] == 0
    ]
    other = next((r for r in peaks if r["lag"] % fundamental["lag"]), None)
    if fundamental["lag"] < 4:
        return fundamental, multiples, other, "short_alias"
    if other and other["peak"] >= fundamental["peak"] - 0.05:
        return fundamental, multiples, other, "competing_peak"
    return fundamental, multiples, other, "exploratory"


def assess(scores):
    """Return a JSON-safe shape recurrence screen for one float32[frames,240,240]."""
    if (
        not isinstance(scores, np.ndarray)
        or scores.dtype != np.float32
        or scores.ndim != 3
        or scores.shape[1:] != (240, 240)
        or not len(scores)
        or not np.isfinite(scores).all()
        or scores.min() < 0
        or scores.max() > 1
    ):
        raise ValueError("Expected finite 240-grid XA probabilities")
    n = len(scores)
    out = dict(
        period=None,
        status="insufficient_signal",
        frames=n,
        eligible=0,
        peak_lag=None,
        peak=None,
        margin=None,
        paired=0,
        half_margins=[],
        motion=None,
        alternative_lag=None,
        alternative_peak=None,
        harmonics=[],
    )
    # A fixed inset reduces spurious matches from the detector edge.
    flat = (
        scores[:, 4:-4, 4:-4].reshape(n, 58, 4, 58, 4).mean(axis=(2, 4)).reshape(n, -1)
    )
    flat -= np.median(flat, axis=1, keepdims=True)
    np.maximum(flat, 0, out=flat)
    mass = np.linalg.norm(flat, axis=1)
    cutoff = max(0.35 * np.percentile(mass, 90), 0.5)
    eligible = (mass >= cutoff) & (flat.max(axis=1) >= 0.15)
    out["eligible"] = int(eligible.sum())
    if out["eligible"] < 8:
        return out
    reps = _similarities(flat, eligible)
    motion = min(float(np.median(size[eligible])) for _, size in reps)
    out["motion"] = round(motion, 5)
    if motion < 0.08:
        out["status"] = "too_little_change"
        return out
    valid = eligible & (reps[0][1] > 0.025) & (reps[1][1] > 0.025)
    rows = []
    for lag in range(2, min(12, n // 2) + 1):
        variants = [_evidence(sim, valid, lag) for sim, _ in reps]
        if any(v is None for v in variants):
            continue
        row = variants[0].copy()
        row["both"] = all(_strong(v) for v in variants)
        rows.append(row)
    best, multiples, alt, status = _select(rows)
    out["status"] = status
    if best is not None:
        out.update(
            period=best["lag"] if status == "exploratory" else None,
            peak_lag=best["lag"],
            peak=round(best["peak"], 5),
            margin=round(best["margin"], 5),
            paired=best["paired"],
            half_margins=[round(m, 5) for m in best["halves"]],
            alternative_lag=alt["lag"] if alt else None,
            alternative_peak=round(alt["peak"], 5) if alt else None,
            harmonics=multiples,
        )
    return out

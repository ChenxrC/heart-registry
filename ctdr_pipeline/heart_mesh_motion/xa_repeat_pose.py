"""Repeat-angle XA checks. All transforms are transient detector-plane maps."""
from itertools import combinations, permutations

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

if __package__:
    from .xa_background_wide import _wide_corr, _wide_features, _wide_fit


def _repeat_rms(path):
    """Composition error on a standard central field, in native detector pixels."""
    probes = np.array([[0, 0], [-128, -128], [-128, 128], [128, -128], [128, 128]])
    mapped = probes
    for scale, shift in path:
        mapped = scale * mapped + shift
    return float(np.sqrt(((mapped - probes) ** 2).sum(axis=1).mean()))


def _repeat_refine(ref, mov, nominal, coarse, lag):
    """Estimate a local scale and offset on early tiles only.

    The moving-to-reference map is specified in native centered XY. Sampling
    uses the inverse map on the 128 grid, with fixed tiles for all trials.
    """
    s = coarse["scale"]
    rows, cols = np.mgrid[1:7, 1:7].reshape(2, -1)
    tiles = np.stack([rows, cols])[:, :, None, None] * 16 + np.mgrid[:16, :16][:, None] - 63.5
    # Exclude tiles that could graze the image border at search bounds.
    valid = (np.max(abs(tiles - lag[::-1, None, None, None]/4), axis=(0, 2, 3)) + 1
             < 61 * (s - .02))
    groups = [(rows + cols) % 2 == k for k in (0, 1)]
    if min(np.count_nonzero(valid & g) for g in groups) < 5:
        return None, {}

    def scores(k):
        selected = valid & groups[k]
        field = tiles[:, selected]
        fixed = ref[k][:, (field[0]+63.5).astype(int), (field[1]+63.5).astype(int)]

        def score(scale, shift):
            coords = (field - shift[::-1, None, None, None]/4) / scale + 63.5
            moved = np.stack([map_coordinates(band, coords, order=1) for band in mov[k]])
            return _wide_corr(fixed, moved).mean(axis=0)
        return score

    train = scores(0)

    def transform(x):
        return float(s + x[2]/128), lag + x[:2]

    opt = minimize(lambda x: -train(*transform(x)).mean(), np.zeros(3), method="Powell",
                   bounds=[(-3., 3.), (-3., 3.), (-2.56, 2.56)],
                   options=dict(xtol=.015, ftol=1e-6, maxiter=20))
    if not opt.success or not np.isfinite(opt.fun):
        return None, {}
    model = transform(opt.x)
    held = scores(1)
    before = float(np.median(held(nominal, np.zeros(2))))
    raw = float(np.median(held(s, lag)))
    after = held(*model)
    median = float(np.median(after))
    mag = float(np.linalg.norm(model[1]))
    report = dict(magnitude_px=mag, scale=model[0], held=len(after),
                  before_ncc=before, coarse_ncc=raw, after_ncc=median)
    # Reject a failed refinement rather than picking a transform on held tiles.
    ok = median >= max(.22, raw - .03) and median - before >= (.04 if mag > 4 else -.03)
    return model if ok else None, report


def repeat_pose(cines, scales, check_pairs=None, check_map=None):
    """Validate all repeated angle pairs and independent directed triangle paths.

    Keys are series numbers. Input order defines the reporting direction,
    with b mapped to a. NCC baseline includes only nominal magnification.
    No patient coordinates, transform directions or frame data leave this call.
    """
    if (cines.keys() != scales.keys() or not 2 <= len(cines) <= 4
            or not all(isinstance(k, str) and k.isascii() and k.isdigit() and len(k) <= 4
                       for k in cines)
            or not all(np.isfinite(s) and s > 0 for s in scales.values())):
        raise ValueError("Expected 2-4 numbered repeat acquisitions with positive scales")
    features = {k: _wide_features(c) for k, c in cines.items()}
    maps, pairs, triangles = {}, [], []
    for a, b in combinations(cines, 2):
        nominal = scales[a] / scales[b]
        f, df = _wide_fit(cines[a], cines[b], nominal)
        r, dr = _wide_fit(cines[b], cines[a], 1./nominal)
        record = dict(a=a, b=b, forward=f["status"], reverse=r["status"], accepted=False,
                      magnitude_px=None, scale=None, before_ncc=None, coarse_ncc=None,
                      after_ncc=None, held=0, closure_px=None, scale_error=None)
        pairs.append(record)
        if f["status"] != "consistent" or r["status"] != "consistent":
            continue
        forward, metrics = _repeat_refine(features[a], features[b], nominal, f, df)
        reverse, _ = _repeat_refine(features[b], features[a], 1./nominal, r, dr)
        record.update(metrics)
        if forward is None or reverse is None:
            continue
        closure = max(_repeat_rms([forward, reverse]), _repeat_rms([reverse, forward]))
        err = abs(forward[0]*reverse[0] - 1)
        record.update(closure_px=closure, scale_error=err)
        if closure <= 6. and err <= .05:
            record["accepted"] = True
            maps[b, a], maps[a, b] = forward, reverse
            if check_map is not None and a == next(iter(cines)):
                record["replication"] = check_map(b, *forward)
            if check_pairs is not None and (a, b) in check_pairs:
                pts = check_pairs[a, b]
                xy = (pts[:, 1]-255.5)*forward[0] + forward[1] + 255.5
                errors = np.linalg.norm(pts[:, 0]-xy, axis=1)
                record.update(check_count=len(errors), agree_5px=int((errors <= 5).sum()),
                              check_median_px=float(np.median(errors)) if len(errors) else None)
    for tri in combinations(cines, 3):
        if not all(edge in maps for edge in combinations(tri, 2)):
            continue
        values = [_repeat_rms([maps[i, j], maps[j, k], maps[k, i]])
                  for i, j, k in permutations(tri)]
        triangles.append(dict(series=list(tri), rms_px=float(np.sqrt(np.mean(np.square(values)))),
                              worst_px=max(values), consistent=max(values) <= 6.))
    return dict(pairs=pairs, triangles=triangles, accepted_pairs=len(maps)//2)

"""Check short-range background shifts without CTA or vessel correspondences."""

import cv2
import numpy as np
import rca_e_frozen_eval as frozen

SCALE = 388.0 / 240


def _input(image, score):
    if image.shape != (240, 240) or score.shape != image.shape:
        raise ValueError("Expected preview grids")
    # Keep the full finest-resolution comparison patch off segmented vessels.
    keep = cv2.distanceTransform((score < 0.15).astype(np.uint8), cv2.DIST_L2, 5) > 12.0
    keep[:12] = keep[-12:] = False
    keep[:, :12] = keep[:, -12:] = False
    x = image.astype(np.float32)
    y = cv2.GaussianBlur(x, (0, 0), 0.85) - cv2.GaussianBlur(x, (0, 0), 4.0)
    return np.clip(128 + 6 * y, 0, 255).astype(np.uint8), keep


def _flow(a, b):
    src, keep = a
    dst, valid = b
    p = cv2.goodFeaturesToTrack(
        src, 380, 0.004, 6, mask=keep.astype(np.uint8), blockSize=5
    )
    if p is None:
        return np.empty((0, 2)), np.empty((0, 2))
    conf = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 0.01),
    )
    q, ok, _ = cv2.calcOpticalFlowPyrLK(src, dst, p, None, **conf)
    rev, back, _ = cv2.calcOpticalFlowPyrLK(dst, src, q, None, **conf)
    good = (
        (ok[:, 0] > 0)
        & (back[:, 0] > 0)
        & (np.linalg.norm((p - rev)[:, 0], axis=1) < 0.8)
    )
    x, y = p[good, 0], q[good, 0]
    matches = []
    for i, (u, v) in enumerate(zip(x, y)):
        if (
            not np.isfinite(v).all()
            or min(v) < 12
            or max(v) > 227
            or not valid[tuple(v.round().astype(int)[::-1])]
        ):
            continue
        patch = [
            cv2.getRectSubPix(im, (13, 13), tuple(point)).astype(float)
            for im, point in [(src, u), (dst, v)]
        ]
        m, n = [t - t.mean() for t in patch]
        ncc = (m * n).sum() / max(1.0, np.linalg.norm(m) * np.linalg.norm(n))
        if ncc >= 0.65:
            matches.append(i)
    return x[matches], y[matches]


def estimate(a, b):
    """Training and verification use different source tiles. Returned vector is private."""
    p, q = _flow(a, b)
    parity = np.floor(p / 36).sum(axis=1) % 2 == 0
    d = q - p
    summary = dict(
        passed=False, inliers=[0, 0], survived=len(p), held_p50_px=None, shift_px=None
    )
    if min(parity.sum(), (~parity).sum()) < 5:
        return summary, None
    base = np.median(d[parity], axis=0)
    support = np.linalg.norm(d - base, axis=1) <= 1.75
    if (support & parity).sum() < 5:
        return summary, None
    base = np.median(d[parity & support], axis=0)
    err = np.linalg.norm(d - base, axis=1)
    support = err <= 1.75
    counts = [int((support & part).sum()) for part in (parity, ~parity)]
    passed = all(
        n >= max(5, 0.55 * part.sum()) and min(np.ptp(p[part & support], axis=0)) >= 55
        for n, part in zip(counts, (parity, ~parity))
    )
    summary.update(
        passed=bool(passed),
        inliers=counts,
        held_p50_px=round(float(np.median(err[~parity]) * SCALE), 4),
        shift_px=round(float(np.linalg.norm(base) * SCALE), 4),
    )
    return summary, base * SCALE if passed else None


def evaluate(s, models, report, obs):
    pairs = sorted(obs)
    by_view = []
    for v, k in enumerate((2, 3)):
        features = {
            t: _input(s["frames"][k][t[v] - 1], s["scores"][k][t[v] - 1]) for t in pairs
        }
        tests = []
        before = []
        after = []
        for row in report["rows"]:
            t = row["frames"]
            j = row["fold"]
            shifts = []
            for earlier in report["folds"][j]["train"]:
                qc, shift = estimate(features[earlier], features[t])
                tests.append(qc)
                if shift is not None:
                    shifts.append(shift)
            if len(shifts) != len(report["folds"][j]["train"]):
                continue
            baseline = models[j]["shared"](s["paths"][57])[v]
            predicted = baseline + np.mean(shifts, axis=0)
            error = frozen._scores(predicted, obs[t][v])[0]["mean_px"]
            if error is not None:
                before.append(row["modes"]["shared"][v]["mean_px"])
                after.append(error)
        good = [x for x in tests if x["passed"]]
        by_view.append(
            dict(
                series=k,
                valid=len(good),
                tested=len(tests),
                median_inliers=np.median(
                    [x["inliers"] for x in tests], axis=0
                ).tolist(),
                median_shift_px=round(
                    float(np.median([x["shift_px"] for x in good])), 4
                )
                if good
                else None,
                max_shift_px=round(max(x["shift_px"] for x in good), 4)
                if good
                else None,
                held_median_px=round(
                    float(np.median([x["held_p50_px"] for x in good])), 4
                )
                if good
                else None,
                comparable=len(after),
                before_px=round(float(np.mean(before)), 4) if before else None,
                after_px=round(float(np.mean(after)), 4) if after else None,
            )
        )
    return by_view

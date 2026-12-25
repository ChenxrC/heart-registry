"""Complementary one-way test on the rest of the DTW pairs. No contour refit."""

import numpy as np
from scipy import ndimage as nd
import rca_e_projection as proj

CAP = 30.0
SCALE = 388 / 240


def field(scores, cut):
    mask = scores >= cut
    if not mask.any():
        return np.full(mask.shape, CAP)
    return np.minimum(nd.distance_transform_edt(~mask) * SCALE, CAP)


def distance(f, line):
    px = (proj.dense(line, 0.65) - 61.5) / SCALE - 0.5
    dist = nd.map_coordinates(f, px[:, ::-1].T, order=1, cval=CAP)
    return round(float(np.mean(dist)), 4)


def evaluate(s, ids, cams, train, all_pairs):
    from rca_g_transfer import predict, summarize, DOMAINS, controls

    unseen = [
        pair
        for pair in all_pairs
        if all(j not in {t[v] for t in train} for v, j in enumerate(pair))
    ]
    if not train or not unseen:
        return dict(status="unavailable")
    pooled = [[x for obs in train.values() for x in obs[v]] for v in (0, 1)]
    fn, info = proj.fit(s["paths"][57], pooled, cams, [0, 1], False)
    variants = {"reference": s["paths"], "refine": s["alternative"]}
    summaries = {}
    for threshold in (0.24, 0.30, 0.38):
        records = {k: [] for k in variants}
        weak = [0, 0]
        for pair in unseen:
            fields = []
            for v, (i, j) in enumerate(zip(ids, pair, strict=True)):
                scores = s["scores"][i]
                f = field(scores[j - 1], threshold)
                fields.append(f)
                size = np.count_nonzero(f == 0.0)
                base = np.median(
                    [np.count_nonzero(scores[t[v] - 1] >= threshold) for t in train]
                )
                weak[v] += int(size < 0.35 * base)
            for key, paths in variants.items():
                losses = {
                    p: [
                        distance(f, q)
                        for f, q in zip(fields, fn(paths[p]), strict=True)
                    ]
                    for p in DOMAINS["joint"]
                }
                records[key].append(
                    dict(modes=predict(losses), profile=list(losses.values()))
                )
        summaries[f"{threshold:.2f}"] = dict(
            small_area_count=weak,
            controls={k: controls(rows, [len(rows)]) for k, rows in records.items()},
            methods={k: summarize(rows) for k, rows in records.items()},
        )
    return dict(
        status="exploratory",
        train_count=len(train),
        held_count=len(unseen),
        held=unseen,
        cap_px=CAP,
        area_floor=0.35,
        pose=info,
        thresholds=summaries,
    )

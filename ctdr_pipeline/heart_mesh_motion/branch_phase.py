"""Short-window, image-derived timing candidates from two asynchronous XA runs.

Only relative frame offsets are identified. A projected junction can be a
crossing and similar beats can give different offsets with similar scores.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .paired_vessel import arclength


def side_contacts(trace, skeleton):
    """Find side skeletons extending away from a three-pixel trunk corridor."""
    y, x = trace[:, 1], trace[:, 0]
    if not skeleton[y, x].all():
        raise ValueError("Trunk leaves skeleton")
    off = np.ones(skeleton.shape, bool)
    off[y, x] = False
    d = ndimage.distance_transform_edt(off)
    labels, _ = ndimage.label((d > 3) & (skeleton > 0), np.ones((3, 3)))
    tree = cKDTree(trace)
    for label in np.flatnonzero(np.bincount(labels.ravel())[1:] >= 10) + 1:
        yy, xx = np.where(labels == label)
        distances = d[yy, xx]
        near = distances < 5
        if not near.any() or distances.max() < 10:
            continue
        idx = np.sort(tree.query(np.column_stack((xx[near], yy[near])))[1])
        for group in np.split(idx, np.flatnonzero(np.diff(idx) > 15) + 1):
            yield int(np.median(group))


def observe(trace, skeleton, hint):
    """A is an analyst hint snapped to the trunk. B requires a distal side trace."""
    trace = np.asarray(trace, int)
    s = arclength(trace)
    u = s / s[-1]
    error, i = cKDTree(trace).query(hint)
    if error > 6 or not 0.20 < u[i] < 0.42:
        raise ValueError("Proximal candidate is off trunk")
    contacts = list(side_contacts(trace, skeleton))
    near = [j for j in contacts if 0.20 < u[j] < 0.42]
    corroborated = any(np.linalg.norm(trace[j] - trace[i]) <= 16 for j in near)
    distal = [j for j in contacts if 0.77 < u[j] < 0.96]
    # Require a single distal takeoff. No proxy at a fixed arc fraction.
    b = trace[distal[0]] if len(distal) == 1 else None
    # Separate shape check, excluded from offset ranking.
    bend = trace[(u > 0.45) & (u < 0.66), 1].max()
    origin = trace[(u > 0.015) & (u < 0.08), 1].mean()
    return dict(
        a=trace[i].tolist(),
        b=None if b is None else b.tolist(),
        hint_xy=hint,
        proximal_side_support=bool(corroborated),
        span_px=None if b is None else float(np.linalg.norm(b - trace[i])),
        bend_height_px=float(bend - origin),
    )


def correlation(x, y):
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float) - np.mean(y)
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(scale) or scale < 1e-8:
        return None
    return float(np.clip(x @ y / scale, -1, 1))


def scan_offsets(first, second, min_pairs=6):
    """S2 index minus S1 index. Integer offsets keep both panels on real frames."""
    if min_pairs < 4:
        raise ValueError("At least four consecutive frames required")
    a = {i: r for i, r in first.items() if r["span_px"] is not None}
    b = {i: r for i, r in second.items() if r["span_px"] is not None}
    if not a or not b:
        return []
    rows = []
    for lag in range(min(b) - max(a), max(b) - min(a) + 1):
        common = np.array(sorted(i for i in a if i + lag in b), int)
        for group in np.split(common, np.flatnonzero(np.diff(common) > 1) + 1):
            if len(group) < min_pairs:
                continue
            pairs = [(a[i], b[i + lag]) for i in group]

            def values(key):
                return np.asarray([[x[key], y[key]] for x, y in pairs], float).T

            x, y = values("span_px")
            r = correlation(x, y)
            if r is None:
                continue
            delta_r = correlation(np.diff(x), np.diff(y))
            loo = [correlation(np.delete(x, i), np.delete(y, i)) for i in range(len(group))]
            rows.append(
                dict(
                    lag=int(lag),
                    first=int(group[0]),
                    last=int(group[-1]),
                    count=len(pairs),
                    r=r,
                    change_r=delta_r,
                    bend_r=correlation(*values("bend_height_px")),
                    leave_one_out_r=loo,
                    support_pairs=sum(
                        i["proximal_side_support"] and j["proximal_side_support"] for i, j in pairs
                    ),
                )
            )
    return sorted(rows, key=lambda row: (-row["r"], -row["count"], abs(row["lag"])))


def fixed_window_check(first, second, row):
    """Use the same S1 frames for both comparisons wherever S2 has both times."""
    lag = row["lag"]
    indices = [
        i
        for i in range(row["first"], row["last"] + 1)
        if i in second and second[i]["span_px"] is not None
    ]
    if len(indices) < 4:
        return None

    def score(offset):
        return {
            key: correlation(
                [first[i][key] for i in indices], [second[i + offset][key] for i in indices]
            )
            for key in ("span_px", "bend_height_px")
        }

    return dict(s1_indices=indices, equal_index_r=score(0), paired_r=score(lag))


def alignment(first, second):
    rows = scan_offsets(first, second)
    if not rows or rows[0]["r"] <= 0:
        raise ValueError("Insufficient nonconstant paired motion")
    best = rows[0]
    aliases = [
        r
        for r in rows
        if abs(r["lag"] - best["lag"]) >= 2
        and r["r"] > 0
        and all(other["r"] <= r["r"] for other in rows if abs(r["lag"] - other["lag"]) == 1)
    ]
    for row in rows:
        row["fixed_window"] = fixed_window_check(first, second, row)
    return dict(
        status="candidate_only",
        phase_sync_verified=False,
        observations=[first, second],
        candidates=rows,
        best=best,
        alternative=aliases[0] if aliases else None,
        equal_index=next((r for r in rows if r["lag"] == 0), None),
        convention="S2 index = S1 index + lag. Native frames only. Minimum six consecutive pairs.",
        fit="Pearson correlation of projected A-B distances. Ranked by correlation only.",
        check="Bend height on the same segmented trunk, excluded from ranking. Not independent evidence.",
        limits="Analyst-selected A, skeleton B, unknown anatomical identity, short overlap and beat aliasing. No ECG, no clock offset or 3D calibration inferred.",
    )

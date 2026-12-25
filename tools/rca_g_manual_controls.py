"""Leave-pair-out controls for the G two-view manual epipolar check.

Only evaluate() returns a report. fit_shift() is for private in-memory use.
The S3 correction adds to a predicted point and subtracts from a measured point.
"""

import numpy as np

if __package__:
    from . import rca_g_manual as manual
else:
    import rca_g_manual as manual


SLOTS = ("A", "B")
MODES = {
    # Training slots, held slots, prior multiplier, restrict to common normal.
    "ridge": (SLOTS, SLOTS, 1.0, False),
    "ridge_0.1x": (SLOTS, SLOTS, 0.1, False),
    "ridge_10x": (SLOTS, SLOTS, 10.0, False),
    "normal": (SLOTS, SLOTS, 1.0, True),
    "A_to_B": (("A",), ("B",), 1.0, False),
    "B_to_A": (("B",), ("A",), 1.0, False),
}


def _cameras(cams):
    if len(cams) != 2:
        raise ValueError("Expected S2 and S3 cameras in that order")
    return [manual._camera(c) for c in cams]


def _points(row, slots):
    points = np.stack([row[name] for name in slots])
    if points.shape != (len(slots), 2, 2) or not np.isfinite(points).all():
        raise ValueError("Expected finite paired roots")
    return points


def _solve(cameras, confirmed, train, mode):
    """Use equal frame weights regardless of the number of slots per frame."""
    slots, _, factor, one_dimensional = MODES[mode]
    if not train or len(set(train)) != len(train) or not set(train) < set(confirmed):
        raise ValueError("Training pairs must be a nonempty strict subset")
    matrix = np.zeros((2, 2))
    rhs = np.zeros(2)
    for pair in train:
        points = _points(confirmed[pair], slots)
        distances, normals = manual._residual(cameras, points, np.zeros(2))
        matrix += normals.T @ normals / len(slots)
        rhs += normals.T @ distances[:, 1] / len(slots)

    ridge = manual.RIDGE * factor
    values, axes = np.linalg.eigh(matrix)
    ratio = max(0.0, float(values[0] / values[1]))
    if one_dimensional:
        # The principal training axis is invariant to reversal of any normal.
        # Project the normal equations before solving, leaving zero tangential shift.
        if values[1] - values[0] <= 1e-12 * values[1]:
            raise ValueError("Training normals have no unique principal direction")
        axis = axes[:, 1]
        shift = axis * ((axis @ rhs) / (values[1] + ridge))
    else:
        shift = np.linalg.solve(matrix + ridge * np.eye(2), rhs)
    return shift, ratio


def fit_shift(cams, confirmed, train, mode):
    """Return a private XY shift in native S3 pixels for the supplied train pairs.

    confirmed must come from manual.parse. No held coordinates enter the solve.
    """
    if mode not in ("ridge", "normal"):
        raise ValueError("Expected ridge or normal")
    return _solve(_cameras(cams), confirmed, list(train), mode)[0]


def _errors(raw, held):
    before = float(np.abs(raw).mean())
    after = float(np.abs(held).mean())
    return dict(
        raw_px=round(before, 4),
        held_px=round(after, 4),
        delta_px=round(after - before, 4),
    )


def _aggregate(rows, mode, raw, held):
    """Aggregate unrounded errors, matching manual.report for the default ridge."""
    train_slots, slots, factor, _ = MODES[mode]
    stats = [row["modes"][mode] for row in rows]
    norms = [r["shift_norm_px"] for r in stats]
    delta = np.array(
        [np.abs(h).mean() - np.abs(r).mean() for h, r in zip(held, raw, strict=True)]
    )
    return dict(
        frame_count=len(rows),
        root_count=len(slots) * len(rows),
        train_roots_per_fold=len(train_slots) * (len(rows) - 1),
        ridge=manual.RIDGE * factor,
        raw=manual._summary(raw),
        held=manual._summary(held),
        delta_px=round(float(delta.mean()), 4),
        roots={
            name: _errors(np.asarray(raw)[:, i], np.asarray(held)[:, i])
            for i, name in enumerate(slots)
        },
        improved_frames=int((delta < -0.0001).sum()),
        worse_frames=int((delta > 0.0001).sum()),
        shift_norm_mean_px=round(float(np.mean(norms)), 4),
        shift_norm_max_px=round(max(norms), 4),
        min_normal_eigenvalue_ratio=min(r["normal_eigenvalue_ratio"] for r in stats),
    )


def evaluate(payload, expected_pairs, cams):
    """Evaluate identical frame folds for every mode, with no data-dependent selection.

    A and B are local UI slots. They may refer to different anatomy across frames.
    Cross-slot tests use one slot on other frames to predict the opposite held slot.
    """
    confirmed, counts = manual.parse(payload, expected_pairs)
    out = dict(
        status="unavailable",
        reason=None,
        counts=counts,
        rows=[],
        summary={},
        slot_note=(
            "A、B 是各帧独立标注的栏位，跨帧可能换位。"
            "跨栏检验只用其他帧的一个栏位预测留出帧的另一栏，不能证明跨帧分叉身份。"
        ),
    )
    if counts["same"] != 2 * counts["pairs"]:
        return dict(out, reason="incomplete_two_slot_confirmation")
    if counts["pairs"] < 2:
        return dict(out, reason="insufficient_frame_pairs")
    cameras = _cameras(cams)
    pairs = list(confirmed)
    rows = [dict(s2_frame=a, s3_frame=b, modes={}) for a, b in pairs]
    for mode, (_, slots, _, _) in MODES.items():
        raw, held = [], []
        for i, pair in enumerate(pairs):
            train = pairs[:i] + pairs[i + 1 :]
            shift, ratio = _solve(cameras, confirmed, train, mode)
            points = _points(confirmed[pair], slots)
            before = manual._residual(cameras, points, np.zeros(2))[0]
            after = manual._residual(cameras, points, shift)[0]
            raw.append(before)
            held.append(after)
            rows[i]["modes"][mode] = dict(
                **_errors(before, after),
                roots={
                    name: _errors(before[k], after[k]) for k, name in enumerate(slots)
                },
                shift_norm_px=float(np.linalg.norm(shift)),
                normal_eigenvalue_ratio=round(ratio, 8),
            )
        out["summary"][mode] = _aggregate(rows, mode, raw, held)
    for row in rows:
        for stats in row["modes"].values():
            stats["shift_norm_px"] = round(stats["shift_norm_px"], 4)
    return dict(out, status="exploratory", rows=rows)

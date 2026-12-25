"""Two-view CTA fork diagnostics for a single reviewed S2/S3 frame pair.

All inputs use native detector pixels. Directions are absolute side clicks,
not unit vectors. Only the second return value of match() is a public report.
"""

import numpy as np


SLOTS = ("A", "B")
CROSS = ("S2_to_S3", "S3_to_S2")
ROOT_PX = 15.0
ANGLE_DEG = 45.0


def _inputs(predicted, roots, directions):
    p, r, d = (np.asarray(t, dtype=float) for t in (predicted, roots, directions))
    if p.shape == (0,):
        p = p.reshape(0, 2, 2, 2)
    if (
        p.ndim != 4
        or p.shape[1:] != (2, 2, 2)
        or r.shape != (2, 2, 2)
        or d.shape != r.shape
    ):
        raise ValueError("Expected candidate/view/chord/XY and slot/view/XY arrays")
    if not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError("Non-finite projected chord or measured root")
    if not (np.isnan(d).all(axis=-1) | np.isfinite(d).all(axis=-1)).all():
        raise ValueError("Missing directions must have both components NaN")
    return p, r, d


def _unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, length, where=length > 1e-9, out=np.full_like(x, np.nan))


def _minimum(cost):
    """Never break a tie using list order or an observation from a held view."""
    finite = np.flatnonzero(np.isfinite(cost))
    if not len(finite):
        return None, False
    best = np.min(cost[finite])
    winners = finite[np.isclose(cost[finite], best, rtol=1e-12, atol=1e-12)]
    return (int(winners[0]), False) if len(winners) == 1 else (None, True)


def _assignment(valid, cost):
    """Separate the lowest-cost diagnostic from unambiguous one-to-one support."""
    a, b = [np.flatnonzero(row).tolist() for row in valid]
    pairs = [(i, j) for i in a for j in b if i != j]
    scores = np.asarray([cost[0, i] + cost[1, j] for i, j in pairs])
    index, _ = _minimum(scores)
    best = pairs[index] if index is not None else None
    conflict = bool(a and b and not pairs)
    stable = {}
    for k, name in enumerate(SLOTS):
        options = {pair[k] for pair in pairs} if pairs else set((a, b)[k])
        stable[name] = (
            next(iter(options)) if len(options) == 1 and not conflict else None
        )
    return len(pairs), conflict, best, stable


def _number(x):
    return round(float(x), 4) if np.isfinite(x) else None


def _metrics(index, distance, angle):
    if index is None:
        return dict(root_px=[None, None], angle_deg=[None, None])
    return dict(
        root_px=[_number(x) for x in distance[index]],
        angle_deg=[_number(x) for x in angle[index]],
    )


def _cross(source, distance, angle, valid, cost):
    """Choose with one view alone. An ungated nearest is diagnostic only."""
    gate = valid[:, source]
    rank = cost[:, source]
    index, tie = _minimum(np.where(gate, rank, np.inf) if gate.any() else rank)
    held = 1 - source
    result = dict(
        source_count=int(gate.sum()),
        source_pass=index is not None and bool(gate[index]),
        ambiguous=tie or int(gate.sum()) > 1,
        source_root_px=None,
        source_angle_deg=None,
        held_root_px=None,
        held_angle_deg=None,
        held_root_pass=False,
        held_pass=False,
    )
    if index is not None:
        result.update(
            source_root_px=_number(distance[index, source]),
            source_angle_deg=_number(angle[index, source]),
            held_root_px=_number(distance[index, held]),
            held_angle_deg=_number(angle[index, held]),
            held_root_pass=bool(distance[index, held] <= ROOT_PX),
            held_pass=bool(valid[index, held]),
        )
    return index, result


def match(predicted, roots, directions):
    """Return private candidate indices and a JSON-safe, coordinate-free report.

    predicted[i, view] is a projected root and endpoint of a 5 mm chord.
    roots[slot, view] and directions[slot, view] are manual XY points. Use
    [nan, nan] for missing side clicks. Angles are directed, from 0 to 180 deg.

    Nearest is by two-view root RMS, regardless of gate. Pass/count fields
    search all candidates, requiring the same candidate in both views. A
    strict assignment must be invariant across all feasible distinct pairs.
    """
    p, r, d = _inputs(predicted, roots, directions)
    # Slot x candidate x view. Keep both predicted and measured directions signed.
    distance = np.linalg.norm(p[None, :, :, 0] - r[:, None], axis=-1)
    expected = _unit(p[:, :, 1] - p[:, :, 0])
    observed = _unit(d - r)
    cosine = np.sum(expected[None] * observed[:, None], axis=-1)
    angle = np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))
    root_gate = distance <= ROOT_PX
    gate = root_gate & (angle <= ANGLE_DEG + 1e-10)
    root_ok, strict_ok = root_gate.all(axis=-1), gate.all(axis=-1)
    root_cost = np.mean((distance / ROOT_PX) ** 2, axis=-1)
    cost = (distance / ROOT_PX) ** 2 + (angle / ANGLE_DEG) ** 2
    nroot, root_conflict, best_root, _ = _assignment(root_ok, root_cost)
    nstrict, conflict, best, assigned = _assignment(strict_ok, cost.mean(axis=-1))
    private = dict(
        nearest={},
        assigned=assigned,
        cross={},
        best_pair=best,
        best_root_pair=best_root,
    )
    report = dict(
        candidates=len(p),
        root_gate_px=ROOT_PX,
        angle_gate_deg=ANGLE_DEG,
        root_pair_count=nroot,
        root_conflict=root_conflict,
        strict_pair_count=nstrict,
        strict_pair_unique=nstrict == 1,
        conflict=conflict,
        slots={},
    )
    for k, name in enumerate(SLOTS):
        nearest, tied = _minimum(root_cost[k])
        private["nearest"][name] = nearest
        private["cross"][name] = {}
        row = dict(
            **_metrics(nearest, distance[k], angle[k]),
            nearest_tied=tied,
            nearest_root_pass=nearest is not None and bool(root_ok[k, nearest]),
            nearest_strict_pass=nearest is not None and bool(strict_ok[k, nearest]),
            root_count=int(root_ok[k].sum()),
            strict_count=int(strict_ok[k].sum()),
            root_pass=bool(root_ok[k].any()),
            strict_pass=bool(strict_ok[k].any()),
            root_ambiguous=int(root_ok[k].sum()) > 1 or root_conflict,
            ambiguous=int(strict_ok[k].sum()) > 1 or conflict,
            assigned=assigned[name] is not None,
            assignment=_metrics(assigned[name], distance[k], angle[k]),
            cross={},
        )
        for v, label in enumerate(CROSS):
            idx, check = _cross(v, distance[k], angle[k], gate[k], cost[k])
            private["cross"][name][label] = idx
            row["cross"][label] = check
        report["slots"][name] = row
    for label in CROSS:
        a, b = [private["cross"][name][label] for name in SLOTS]
        reuse = a is not None and a == b
        for name in SLOTS:
            check = report["slots"][name]["cross"][label]
            check["source_reused"] = reuse
            check["unique_pass"] = (
                check["source_pass"]
                and check["held_pass"]
                and not check["ambiguous"]
                and not reuse
            )
    return private, report

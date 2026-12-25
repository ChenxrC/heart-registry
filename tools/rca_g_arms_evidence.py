"""Exploratory XA support for projected G CTA branch and distal candidates.

All XY positions / arc lengths are native detector pixels. Only scalar diagnostics
are exported. The observations helped fit the trunk, so these are in-sample
checks. DeepSA response alone cannot establish branch identity or patency.
"""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

if __package__:
    from . import rca_e_projection as proj
    from . import rca_g_branch_match as matcher
    from . import rca_g_manual as manual
else:
    import rca_e_projection as proj
    import rca_g_branch_match as matcher
    import rca_g_manual as manual


ROOT_SKIP = 6.0
TRUNK_CLEARANCE = 8.0
MIN_RUN = 8.0
MIN_HIT_RUN = 5.0
TAIL_PX = 12.0
HIT_FRACTION = 0.50
MIN_SCORE = 0.30
MIN_PROMINENCE = 0.15
OFFSETS = np.array([-9, -7, -3, -2, -1, 0, 1, 2, 3, 7, 9], float)


def directions_from_review(e, review_path):
    """Match each reviewed absolute side click to the *same* loaded fork in RAM."""
    payload = json.loads(Path(review_path).read_bytes())
    confirmed, _ = manual.parse(payload, list(e.marks))
    output = {}
    for row in payload["pairs"]:
        key = tuple(row["frames"])
        marks = confirmed[key]
        roots = np.stack([marks[s] for s in matcher.SLOTS])
        if not np.allclose(roots, e.marks[key], atol=1.0e-6, rtol=0):
            raise ValueError("Review coordinates do not match the loaded study")
        output[key] = np.array(
            [
                [
                    proj.native(v) if v is not None else [np.nan, np.nan]
                    for v in b["directions"]
                ]
                for b in row["branches"]
            ]
        )
    return output


def _points(arr):
    pts = np.asarray(arr, float)
    if pts.ndim != 2 or pts.shape[1] != 2 or not len(pts) or not np.isfinite(pts).all():
        raise ValueError("Expected finite native XY")
    return pts


def _arc(p):
    return np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=-1).cumsum()]


def _at(points, arc, distances):
    return np.stack([np.interp(distances, arc, axis) for axis in points.T], axis=-1)


def _run(mask):
    events = np.diff(np.r_[0, mask.astype(int), 0])
    runs = np.flatnonzero(events == -1) - np.flatnonzero(events == 1)
    return int(runs.max(initial=0))


def _terminal(mask):
    """Number of uninterrupted samples ending *at* the projected tip."""
    return int(np.logical_and.accumulate(mask[::-1]).sum())


def _side(score, measured, path, main, distal, blocked=None):
    # One approximately 1px-long cell per profiled point, not one per source
    # vertex. Otherwise variable sampling density changes the reported rate.
    score = np.asarray(score, float)
    if (
        score.shape != (240, 240)
        or not np.isfinite(score).all()
        or score.min() < 0
        or score.max() > 1
    ):
        raise ValueError("Expected a 240 x 240 DeepSA map")
    arc = _arc(path)
    n = max(1, int(np.ceil(arc[-1])))
    ds = arc[-1] / n
    distance = (np.arange(n) + 0.5) * ds
    center = _at(path, arc, distance)
    tangent = _at(path, arc, distance + 2) - _at(path, arc, distance - 2)
    norm = np.linalg.norm(tangent, axis=1)
    normal = tangent[:, ::-1] * [-1, 1] / np.maximum(norm[:, None], 1.0e-9)
    probes = center[:, None, :] + normal[:, None, :] * OFFSETS[None, :, None]
    pixels = (probes - 61.5) * (240 / 388) - 0.5
    in_crop = np.all((pixels >= 0) & (pixels <= 239), axis=(1, 2))
    if blocked is not None:
        in_crop &= ~np.any(blocked(probes), axis=1)
    trunk = proj.dense(main, 0.65)
    tree = cKDTree(trunk)
    gap = tree.query(center)[0]
    if measured is not None:
        obs = proj.dense(_points(measured), 0.65)
        if distal:
            # The visible XA trunk may already extend beyond the CTA endpoint.
            # Keep its overlapping portion; don't censor a potential continuation.
            obs = obs[tree.query(obs)[1] < len(trunk) - 1]
        if len(obs):
            gap = np.minimum(gap, cKDTree(obs).query(center)[0])
    separated = (distance >= ROOT_SKIP) & (gap >= TRUNK_CLEARANCE)
    valid = separated & in_crop & (norm > 1.0e-6)
    sample = map_coordinates(score, pixels.transpose(2, 0, 1)[::-1], order=1)
    peak = sample[:, 2:-2].max(1)
    background = np.maximum(sample[:, :2].mean(1), sample[:, -2:].mean(1))
    bright = valid & (peak >= MIN_SCORE)
    hits = bright & ((peak - background) >= MIN_PROMINENCE)
    run_px = _run(valid) * ds
    hit_px = _run(hits) * ds
    fraction = float(hits.sum() / valid.sum()) if np.any(valid) else None
    if measured is None:
        state = "weak_trunk"
    elif arc[-1] < MIN_RUN + ROOT_SKIP:
        state = "short"
    elif _run(in_crop) * ds < MIN_RUN:
        state = "cropped"
    elif run_px < MIN_RUN:
        state = "overlap_or_short"
    elif fraction >= HIT_FRACTION and hit_px >= MIN_HIT_RUN:
        state = "supported"
    else:
        state = "no_response" if not np.any(bright) else "weak_or_broad"
    # A positive whole-branch result can coexist with an unsupported tip.
    # Give the tip a separate gate and never bridge an occlusion to reach it.
    tail = distance >= arc[-1] - TAIL_PX
    terminal_px = _terminal(valid & tail) * ds
    terminal_hit_px = _terminal(hits & tail) * ds
    tail_fraction = (
        float((hits & tail).sum() / (valid & tail).sum())
        if np.any(valid & tail)
        else None
    )
    tip_in_crop = bool(proj.visible(path[-1:])[0])
    if blocked is not None:
        tip_in_crop &= not bool(blocked(path[-1:])[0])
    terminal_ok = measured is not None and terminal_px >= MIN_RUN and tip_in_crop
    return dict(
        eligible=state in ("supported", "no_response", "weak_or_broad"),
        supported=state == "supported",
        state=state,
        length_px=round(float(arc[-1]), 3),
        cropped_px=round(float((~in_crop).sum() * ds), 3),
        near_main_px=round(float((in_crop & ~separated).sum() * ds), 3),
        profiled_px=round(float(valid.sum() * ds), 3),
        hit_px=round(float(hits.sum() * ds), 3),
        low_contrast_px=round(float((bright & ~hits).sum() * ds), 3),
        longest_hit_px=round(float(hit_px), 3),
        fraction=fraction,
        tail=dict(
            eligible=bool(terminal_ok),
            supported=bool(
                terminal_ok
                and tail_fraction >= HIT_FRACTION
                and terminal_hit_px >= MIN_HIT_RUN
            ),
            fraction=tail_fraction,
            terminal_px=round(float(terminal_px), 3),
            terminal_hit_px=round(float(terminal_hit_px), 3),
        ),
    )


def _manual(pair, paths, observed, directions, chord):
    start = np.stack([p[0] for p in paths])
    if chord is None:
        end = np.stack([_at(p, _arc(p), 15.0) for p in paths])
    else:
        end = np.asarray(chord, float)
        if end.shape != (2, 2):
            raise ValueError("Expected a 5mm chord endpoint per view")
    slots = []
    for i, name in enumerate(matcher.SLOTS):
        r = observed[i]
        d = np.linalg.norm(start - r, axis=1)
        root_ok = bool(np.all(d <= matcher.ROOT_PX))
        angles = []
        for v in range(2):
            u = end[v] - start[v]
            z = (
                directions[i, v] - r[v]
                if directions is not None
                else np.full(2, np.nan)
            )
            if (
                not np.isfinite(u + z).all()
                or min(np.linalg.norm(u), np.linalg.norm(z)) < 2.0
            ):
                angles.append(None)
                continue
            cosine = u @ z / (np.linalg.norm(u) * np.linalg.norm(z))
            angles.append(float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))))
        strict = root_ok and all(
            a is not None and a <= matcher.ANGLE_DEG + 1.0e-10 for a in angles
        )
        slots.append(
            dict(
                slot=name,
                rms_px=float(np.sqrt(np.mean(d * d))),
                errors_px=d.tolist(),
                angles_deg=angles,
                root_both=root_ok,
                strict_both=strict,
            )
        )
    return dict(
        pair=pair,
        slots=slots,
        root_both=any(x["root_both"] for x in slots),
        strict_both=any(x["strict_both"] for x in slots),
    )


def _view(records):
    # One vote per unique exposure. Repeated poses for one observation must
    # all be evaluable and all agree to earn a vote.
    good = [a for a in records.values() if all(r["eligible"] for r in a)]
    hit = sum(all(r["supported"] for r in a) for a in good)
    return dict(
        frames=len(records),
        eligible=len(good),
        supported=hit,
        rate=hit / len(good) if good else None,
        mean_fraction=float(
            np.mean([np.mean([r["fraction"] for r in a]) for a in good])
        )
        if good
        else None,
    )


def _paired(rows):
    eligible = sum(r["eligible"] for r in rows)
    supported = sum(r["supported"] for r in rows)
    return dict(
        steps=len(rows),
        eligible=eligible,
        supported=supported,
        rate=supported / eligible if eligible else None,
    )


def check(e, steps, paths, mains, root, *, directions=None, chords=None, blocked=None):
    """Score a candidate without changing the path, pose or paired times.

    steps are 1-based frame pairs. paths and mains run from proximal to distal
    in native 512 XY. root is a zero-based main sample. A terminal continuation
    is not compared to manual side-branch landmarks. Optional chords are the
    projected points 5 mm along the 3-D arm, shaped (steps,2,2).
    """
    if not len(steps) or (chords is not None and len(chords) != len(steps)):
        raise ValueError("Missing steps or chords")
    directions = getattr(e, "arm_directions", {}) if directions is None else directions
    records = [{}, {}]
    rows = []
    reviews = []
    terminal = None
    for i, (pair, arms, lines) in enumerate(zip(steps, paths, mains, strict=True)):
        pair = tuple(map(int, pair))
        if len(pair) != 2 or min(pair) < 1 or len(arms) != 2 or len(lines) != 2:
            raise ValueError("Expected S2/S3 and 1-based XA frame numbers")
        side = []
        proj_arms = []
        for v, t in enumerate(pair):
            path = _points(arms[v])
            main = _points(lines[v])
            if not 0 <= root < len(main):
                raise ValueError("Invalid trunk root")
            distal = root == len(main) - 1
            if terminal is not None and terminal != distal:
                raise ValueError("Inconsistent main sample counts")
            terminal = distal
            key = (v + 2, t)
            measured = e.segs[key]["obs"] if key in e.segs else None
            stat = _side(e.scores[key], measured, path, main, distal, blocked)
            records[v].setdefault(t, []).append(stat)
            side.append(stat)
            proj_arms.append(path)
        rows.append(
            dict(
                pair=pair,
                s2=side[0],
                s3=side[1],
                eligible=all(s["eligible"] for s in side),
                supported=all(s["supported"] for s in side),
                tail=dict(
                    eligible=all(s["tail"]["eligible"] for s in side),
                    supported=all(s["tail"]["supported"] for s in side),
                ),
            )
        )
        if pair in e.marks and not terminal:
            reviews.append(
                _manual(
                    pair,
                    proj_arms,
                    np.asarray(e.marks[pair], float),
                    directions.get(pair),
                    None if chords is None else chords[i],
                )
            )
    report = dict(
        views={str(k + 2): _view(a) for k, a in enumerate(records)},
        both=_paired(rows),
        tail=dict(
            views={
                str(k + 2): _view({t: [s["tail"] for s in rr] for t, rr in a.items()})
                for k, a in enumerate(records)
            },
            both=_paired([r["tail"] for r in rows]),
        ),
        rows=rows,
        manual=dict(
            applicable=not terminal,
            pairs=len(reviews),
            root_both=sum(j["root_both"] for j in reviews),
            strict_both=sum(j["strict_both"] for j in reviews),
            best_rms_px=min(
                (s["rms_px"] for j in reviews for s in j["slots"]), default=None
            ),
            direction="5mm_chord" if chords is not None else "15px_or_shorter",
            rows=reviews,
        ),
        criteria=dict(
            root_skip_px=ROOT_SKIP,
            trunk_clearance_px=TRUNK_CLEARANCE,
            min_run_px=MIN_RUN,
            min_hit_run_px=MIN_HIT_RUN,
            terminal_window_px=TAIL_PX,
            min_fraction=HIT_FRACTION,
            soft_cut=MIN_SCORE,
            prominence=MIN_PROMINENCE,
            offsets_px=OFFSETS.tolist(),
            manual_root_px=matcher.ROOT_PX,
            manual_angle_deg=matcher.ANGLE_DEG,
            duplicate_policy="all_repeats",
            paired_unit="path_step",
        ),
    )
    return report

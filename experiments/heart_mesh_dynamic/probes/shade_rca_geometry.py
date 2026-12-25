"""Rank nominal projection directions within one preselected XA study and vessel.

Input rows are the run dictionaries produced by shade_rca_screen. The caller
groups by study and selects the vessel. No patient data or images are needed.
The suggested split uses angles alone and cannot verify calibration, matching
anatomy, contrast visibility or cardiac phase.
"""

import math
from bisect import insort
from itertools import combinations


def _axes(angles):
    p, s = map(math.radians, angles)
    cp, sp = math.cos(p), math.sin(p)
    cs, ss = math.cos(s), math.sin(s)
    # detector_basis(1, -1, "patient_x", 0) in fixed_joint / next_calibrate,
    # then the original screen's detector_basis(1, 1, "rotated_u", 0).
    return (-sp, cp * cs, -cp * ss), (-sp * cs, cp * cs, ss)


def _angle(a, b):
    # Treat opposite central axes as redundant. atan2 is stable near 0 and 90.
    cross = (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
    dot = sum(x * y for x, y in zip(a, b))
    return round(math.degrees(math.atan2(math.hypot(*cross), abs(dot))), 10)


def _prepare(runs):
    seen, usable, excluded = set(), [], []
    for run in runs:
        key = run.get("run_key")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Expected distinct nonempty run keys")
        seen.add(key)
        flags = list(run.get("flags", []))
        angles = run.get("angles_deg")
        if (
            not (
                isinstance(angles, (tuple, list))
                and len(angles) == 2
                and all(type(a) in (float, int) and -180 <= a <= 180 for a in angles)
            )
            and "missing_or_invalid_angle" not in flags
        ):
            flags.append("missing_or_invalid_angle")
        if flags:
            excluded.append(dict(run_key=key, series=run.get("series"), flags=flags))
        else:
            usable.append(run)
    usable.sort(key=lambda v: (v.get("series") or 0, v["run_key"]))
    excluded.sort(key=lambda v: (v["series"] or 0, v["run_key"]))
    return usable, excluded


def geometry_report(runs, min_angle=12.0, *, max_alternatives=5):
    """Return JSON-ready pair measurements and a ranked list of three-view splits.

    Supply only same-study, same-side runs. Flags from the original screen
    exclude a run even if its angles are valid. Keep each pair's smaller angle
    across conventions. For a triple, maximize the weakest of these three
    angles, then the strongest (the reconstruction baseline), then the shortest
    cine's frame count. Break remaining ties by series number and run key.
    """
    if type(min_angle) not in (float, int) or not 0 < min_angle <= 90:
        raise ValueError("min_angle must be in (0, 90]")
    if type(max_alternatives) is not int or max_alternatives < 0:
        raise ValueError("max_alternatives must be a nonnegative integer")
    views, excluded = _prepare(runs)
    axes = [_axes(v["angles_deg"]) for v in views]
    pairs = {}
    for i, j in combinations(range(len(views)), 2):
        patient, rotated = (_angle(a, b) for a, b in zip(axes[i], axes[j]))
        weakest = min(patient, rotated)
        pairs[i, j] = dict(
            run_keys=[views[t]["run_key"] for t in (i, j)],
            series=[views[t].get("series") for t in (i, j)],
            angles_deg=[list(views[t]["angles_deg"]) for t in (i, j)],
            patient_x_deg=patient,
            rotated_u_deg=rotated,
            min_angle_deg=weakest,
            eligible=weakest >= min_angle,
        )

    # Keep a bounded shortlist even for studies with many repeated runs.
    ranked = []
    count = 0
    for indices in combinations(range(len(views)), 3):
        edges = list(combinations(indices, 2))
        weakest = min(pairs[e]["min_angle_deg"] for e in edges)
        if weakest < min_angle:
            continue
        count += 1
        baseline = max(edges, key=lambda e: pairs[e]["min_angle_deg"])
        frames = min(views[t].get("frames", 0) for t in indices)
        insort(
            ranked,
            (-weakest, -pairs[baseline]["min_angle_deg"], -frames, indices, baseline),
        )
        if len(ranked) > max_alternatives + 1:
            ranked.pop()

    selected = []
    for negative_angle, _, _, indices, baseline in ranked:
        holdout = next(views[t] for t in indices if t not in baseline)
        selected.append(
            dict(
                run_keys=[views[t]["run_key"] for t in indices],
                series=[views[t].get("series") for t in indices],
                min_angle_deg=-negative_angle,
                baseline=pairs[baseline],
                holdout_run_key=holdout["run_key"],
                holdout_series=holdout.get("series"),
                holdout_angles_deg=list(holdout["angles_deg"]),
            )
        )
    return dict(
        schema=1,
        scope="nominal_geometry_only",
        conventions=["patient_x", "rotated_u"],
        min_angle_deg=min_angle,
        usable_run_count=len(views),
        excluded=excluded,
        pairs=list(pairs.values()),
        eligible_triple_count=count,
        best=selected[0] if selected else None,
        alternatives=selected[1:],
    )

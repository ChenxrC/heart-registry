"""In-memory E diagnostics for an already fixed pair of CTA-to-XA projectors.

All distances use native 512-detector pixels. The reviewed window is [62,450)
on each axis. Distances to the complete projected trunk do not impose even
the detector boundary. Neither the pose nor the selected phases are refit.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io

import numpy as np
from scipy.spatial import cKDTree

import rca_e_branch_check as branch
import rca_e_projection as proj
import rca_e_short_motion as short


PHASES = (67, 74, 81)
VIEWS = ("S4", "S5")


def _project(fn, xyz):
    views = tuple(np.asarray(q, dtype=float) for q in fn(xyz))
    if len(views) != 2 or any(q.shape != (len(xyz), 2) or not np.isfinite(q).all()
                              for q in views):
        raise ValueError("Expected two finite detector projections")
    return views


def _mean(values):
    return round(float(np.mean(values)), 3) if len(values) else None


def _p95(values):
    return round(float(np.percentile(values, 95)), 3) if len(values) else None


def _directed(clipped, full):
    return dict(status="ok" if len(clipped) else "outside_preview",
                xa_to_ct_px=_mean(clipped), xa_to_ct_p95_px=_p95(clipped),
                xa_to_full_px=_mean(full), xa_to_full_p95_px=_p95(full))


def _scores(projected, observed):
    """Replicate proj.scores' 0.65 px sampling, including its pooled P95.

    Split the directed distances by XA segment, never drawing a line across
    the S5 crop gap. No full-trunk-to-single-segment score is meaningful.
    """
    curves = [proj.dense(x, .65) for x in observed]
    xa = np.vstack(curves)
    p = proj.dense(projected, .65)
    visible = proj.visible(p)
    full = cKDTree(p).query(xa)[0]
    if visible.any():
        clipped = cKDTree(p[visible]).query(xa)[0]
        reverse = cKDTree(xa).query(p[visible])[0]
        mean = round(float((clipped.mean() + reverse.mean()) / 2), 3)
    else:
        clipped = reverse = np.empty(0)
        mean = None
    row = _directed(clipped, full)
    row.update(mean_px=mean, p95_px=_p95(np.r_[clipped, reverse]),
               ct_to_xa_px=_mean(reverse), ct_to_xa_p95_px=_p95(reverse),
               in_preview_fraction=round(float(visible.mean()), 3))
    segments = []
    start = 0
    for line in curves:
        stop = start + len(line)
        segments.append(_directed(clipped[start:stop], full[start:stop]))
        start = stop
    return row, segments


def _fork(projected, candidates):
    """Use the existing graph_summary rank, 15 px and 45 degree gates."""
    inside = bool(proj.visible(projected)[0])
    direction_ok = np.linalg.norm(projected[1] - projected[0]) > 1e-9
    rows = branch.ranking(projected, candidates) if direction_ok else []
    count = sum(err <= 15 and angle <= 45 for _, err, angle, _ in rows)
    if not inside:
        status = "outside_preview"
    elif not direction_ok:
        status = "undefined_direction"
    elif not rows:
        status = "no_stable_candidate"
    elif not count:
        status = "outside_gate"
    else:
        status = "candidate_only"
    return dict(total=len(candidates),
                interior=sum(not a["terminal"] for a in candidates),
                stable_interior=sum(not a["terminal"] and a["votes"] == 3 for a in candidates),
                root_in_preview=inside, best_error_px=round(rows[0][1], 2) if rows else None,
                best_direction_deg=round(rows[0][2], 2) if rows else None,
                matches_inside_gate=count, matched=inside and count > 0, status=status)


def _motion(s, fn):
    """Use short.measure's coverage and track minima, including outer support."""
    if np.shape(s.get("short_frames")) != (2, 5, 240, 240):
        return {"status": "insufficient_frames"}
    timing = s.get("dtw", {}).get("views", {})
    period = timing.get("S5", {}).get("recurrence_frames")
    if period is None or not np.isfinite(period) or period <= 0:
        return {"status": "no_period"}
    for view in VIEWS:
        ms = timing.get(view, {}).get("frame_ms")
        if ms is None or not np.isfinite(ms) or ms <= 0:
            return {"status": "invalid_timing"}
    import cv2
    # isolate the model slot used by the old measurement code, as well as
    # its process-wide OpenCV setting. Never write the result back to s.
    local = dict(s, models={"adjusted": fn})
    threads = cv2.getNumThreads()
    try:
        with redirect_stdout(io.StringIO()):
            return short.measure(local)
    finally:
        cv2.setNumThreads(threads)


def evaluate(s, fn) -> dict:
    """Return aggregate-only diagnostics. No coordinates or frame trajectories."""
    if [len(v) for v in s["obs"]] != [1, 2] or len(s["forks"]) != 2:
        raise ValueError("Expected S4 and separate proximal and distal S5 segments")
    trunk, s5_74 = {}, {}
    for phase in PHASES:
        predicted = _project(fn, s["xyz"][phase])
        rows = {}
        for view, line, xa in zip(VIEWS, predicted, s["obs"]):
            rows[view], segments = _scores(line, xa)
            if phase == 74 and view == "S5":
                s5_74 = dict(zip(("proximal", "distal"), segments))
        trunk[str(phase)] = rows

    # The volume-side line is absolute ZYX in mm. Only s["xyz"] is already
    # centered and in XYZ order. Reproduce the 5 mm chord used in branch().
    side = s["side"][74]
    chord = (np.stack([side[0], branch.sample(side, 5.)]) - s["origin"])[:, ::-1]
    projections = _project(fn, chord)
    forks = {view: _fork(line, candidates)
             for view, line, candidates in zip(VIEWS, projections, s["forks"])}
    return dict(trunk=trunk, s5_74=s5_74, forks=forks, motion=_motion(s, fn))

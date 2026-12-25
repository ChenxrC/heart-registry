"""Single-view temporal checks for G's two uncertain expansion boundaries.

No CTA geometry, model projection, paired annotations or opposite view enters
the decision. Candidates fit the fixed 193-point preview template retained from
the original tracing. All quality distances are native detector px. Acceptance
means strong enough to try in the exploratory fit, not a confirmed identity.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.spatial import cKDTree

if __package__:
    from . import rca_e_seq_track as tracker, rca_g_cine_fit as fit
else:
    import rca_e_seq_track as tracker
    import rca_g_cine_fit as fit


_NATIVE = 388.0 / 240.0
_GRID = np.linspace(0, 1, 193)
_EDGES = ((2, 16, 15), (3, 15, 16))


def _margin(q):
    return np.minimum(q, 239.0 - q).min(axis=1)


def _path(source, target):
    return tracker._register([source], tracker._ridge(target))[0]


def _prefix(score, allowed, end):
    """A new proximal run needs at least ten contiguous supported samples.

    Discard the uncertain head of any run. Allow one short weak interval
    of at most six grid points before reaching the original visible run.
    Its interior is explicitly excluded from support and geometry fitting.
    """
    for (sl,) in reversed(nd.find_objects(nd.label(allowed[:end])[0])):
        if end - sl.stop > 6:
            break
        for i in range(sl.start, sl.stop - 9):
            if score[i] >= 0.5 and np.median(score[i : i + 5]) >= 0.6:
                return i
    return None


def _candidate(old, other, score, neighbor_score, qc):
    original = fit.preview(old["full"])
    prior = fit.preview(other["full"])
    forward = _path(prior, score)
    reverse = _path(forward, neighbor_score)
    ok = old["valid"]
    common = ok & other["valid"]
    if common.sum() < 0.5 * len(_GRID):
        qc.update(reason="insufficient_overlap", weight=0.25)
        return old, None
    fb = np.linalg.norm(prior - reverse, axis=1)
    near = cKDTree(original[common]).query(forward[common])[0]
    cycle, dist = (float(np.percentile(a, 95)) for a in (fb[common], near))
    movement = np.linalg.norm(original[common] - prior[common], axis=1)
    qc.update(
        cycle_p95_px=cycle * _NATIVE,
        nearest_p95_px=dist * _NATIVE,
        adjacent_median_px=float(np.median(movement)) * _NATIVE,
    )
    if cycle > 2.5 or dist > 2.0:
        qc.update(reason="failed_consistency", weight=0.25)
        return old, None
    end = int(np.flatnonzero(ok)[0])
    if end < 10:
        qc["reason"] = (
            "supported_at_border"
            if qc["margin_min_px"] < 7 * _NATIVE
            else "already_supported"
        )
        return old, forward

    signal = tracker._sample(score, forward)
    # Both independent transports must agree locally too. Do not replace
    # a visible tail, extrapolate beyond the neighbour, or span a crop exit.
    close = (
        (_margin(forward) >= 2)
        & (fb <= 2.5)
        & (np.linalg.norm(forward - original, axis=1) <= 2.5)
    )
    eligible = close & other["valid"] & (signal >= 0.3)
    first = _prefix(signal, eligible, end)
    if (
        first is None
        or not close[first:end].all()
        or nd.label(~eligible[first:end])[1] > 1
    ):
        qc["reason"] = "no_supported_extension"
        return old, None
    added = slice(first, end)
    full = original.copy()
    full[added] = forward[added]
    if np.max(np.linalg.norm(np.diff(full[first : end + 1], axis=0), axis=1)) > 4:
        qc["reason"] = "discontinuous_join"
        return old, None
    valid = ok.copy()
    valid[added] = eligible[added]
    line = np.column_stack(
        [
            np.interp(
                np.linspace(_GRID[first], float(old["hi"]), len(full)), _GRID, col
            )
            for col in full.T
        ]
    )
    visible = fit.proj.native(full)
    chunks = [
        visible[sl]
        for (sl,) in nd.find_objects(nd.label(valid)[0])
        if sl.stop - sl.start >= 2
    ]
    qc.update(
        accepted=True,
        reason="partial_extension",
        added_samples=int(valid.sum() - ok.sum()),
        gap_samples=int((~valid[added]).sum()),
        coverage_after=float(valid.mean()),
    )
    return dict(
        old,
        full=visible,
        line=line,
        valid=valid,
        lo=float(_GRID[first]),
        obs=fit.sample(fit.proj.native(line)),
        fit_segments=chunks,
    ), forward


def _draw(old, new, path, qc, out):
    v, t = qc["view"], qc["frame"]
    with Image.open(out.parent / "rca_g_cine_01" / "images" / f"s{v}_{t}.png") as image:
        base = image.convert("RGB")
    canvas = Image.new("RGB", (480, 240))
    for pane in (0, 1):
        im = base.copy()
        dr = ImageDraw.Draw(im)

        def draw(p, q, color):
            dr.line([tuple(p), tuple(q)], fill=color, width=1)

        row = new if pane else old
        xy = fit.preview(row["full"])
        if pane and not qc["accepted"] and path is not None:
            xy = path
        for j in range(1, len(xy)):
            if _GRID[j - 1] < float(row["lo"]) or _GRID[j] > float(row["hi"]):
                continue
            stable = bool(row["valid"][j - 1] and row["valid"][j])
            if not stable and j % 2:
                continue
            c = "#27e6ff" if pane == 0 else "#ffad46"
            if pane and qc["accepted"] and old["valid"][j - 1] and old["valid"][j]:
                c = "#64f3ac"
            draw(xy[j - 1], xy[j], c if stable else "#ffd48a")
        title = "original" if not pane else "adjacent"
        dr.rectangle((0, 0, 99, 15), fill="#102031")
        dr.text((4, 1), f"S{v} F{t} {title}", fill="white")
        canvas.paste(im, (240 * pane, 0))
    name = f"edge_s{v}_{t}.png"
    out.mkdir(parents=True, exist_ok=True)
    canvas.save(out / name)
    qc["image"] = name


def refine(e, out=None, available=None):
    """Return a new mapping and QA rows for training endpoints only.

    Pass the view/frame tuples of the current training fold in available.
    When the adjacent frame is held out, the original path and a conservative
    endpoint weight remain. The historical fixed templates are unchanged.
    fit_segments excludes the weak bridge in the display polyline obs.
    """
    allowed = set(e.segs if available is None else available)
    segs = e.segs.copy()
    report = []
    for v, t, other in _EDGES:
        key = (v, t)
        if key not in allowed or key not in segs:
            continue
        old = segs[key]
        keep = old["valid"]
        coverage = float(keep.mean())
        margin = float(_margin(fit.preview(old["full"]))[keep].min())
        # Heuristic exploratory weights, selected from XA-only quality flags.
        weight = 0.5 if coverage < 0.85 else 0.7 if margin < 7 else 1.0
        qc = dict(
            view=v,
            frame=t,
            neighbors=[],
            accepted=False,
            weight=weight,
            reason="no_neighbor",
            image=None,
            coverage_before=coverage,
            coverage_after=coverage,
            added_samples=0,
            gap_samples=0,
            nearest_p95_px=None,
            cycle_p95_px=None,
            adjacent_median_px=None,
            margin_min_px=margin * _NATIVE,
        )
        nbr = (v, other)
        if nbr in allowed and nbr in segs:
            qc["neighbors"] = [other]
            segs[key], path = _candidate(
                old, segs[nbr], e.scores[key], e.scores[nbr], qc
            )
            if out is not None:
                _draw(old, segs[key], path, qc, Path(out))
        report.append(qc)
    return segs, report

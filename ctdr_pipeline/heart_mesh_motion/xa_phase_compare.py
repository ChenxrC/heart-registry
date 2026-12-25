"""Three-view research comparison. No image samples or point tracks in the report."""
import numpy as np

if __package__:
    from tools.xa_cardiac_phase import partial_dtw


def visible_motion(motion):
    """Use transition similarity and vertical motion, with no projection targets."""
    power = np.asarray(motion["power"])
    sim = np.asarray(motion["similarity"])
    if sim.shape != (len(power), len(power)) or len(power) < 6 or power.max() < 1e-5:
        return np.empty(0, int), np.empty((0, 6)), None
    valid = power >= .35 * np.percentile(power, 90)
    valid[1:-1] |= valid[:-2] & valid[2:]
    # Keep only frames with visible neighbours. Inputs can be unequal in length.
    idx = 1 + np.flatnonzero(valid[1:-1] & valid[:-2] & valid[2:])
    if len(idx) < 5:
        return np.empty(0, int), np.empty((0, 6)), None
    dy = np.asarray([np.nan if y is None else y for y in motion["dy"]])
    features = np.stack([
        1-sim[idx, idx-1], 1-sim[idx, idx+1], 1-sim[idx-1, idx+1],
        dy[idx-1], dy[idx], 1-sim[np.maximum(0, idx-2), np.minimum(len(power)-1, idx+2)]
    ], axis=1)
    if np.max(np.std(features[:, :3], axis=0)) < .015:
        return np.empty(0, int), np.empty((0, 6)), None
    for column in features.T:
        finite = np.isfinite(column)
        if finite.sum() < 3:
            column[:] = 0
        else:
            column[~finite] = np.median(column[finite])
            column -= np.median(column)
            column /= 3*max(.04, np.ptp(np.percentile(column, [25, 75])))
    features = np.clip(features, -1, 1)*[.65, .65, .55, .45, .45, .35]
    # Independent recurrence check. Report a lag only for a locally distinct peak.
    recurrence = {}
    for lag in range(2, min(14, len(valid)-2)):
        use = valid[lag:] & valid[:-lag]
        if use.sum() >= 4:
            recurrence[lag] = float(np.mean(np.diag(sim, k=lag)[use]))
    peaks = [k for k in recurrence if 4 <= k <= 12 and k-1 in recurrence and k+1 in recurrence
             and valid.sum() >= 2*k and recurrence[k] > .3 and
             recurrence[k] > max(recurrence[k-1], recurrence[k+1])+.015]
    period = max(peaks, key=recurrence.get) if peaks else None
    return idx, features, period


def align_three(motions, skip=.34, anchors=None):
    """Reference = first input; direct matching of the other pair checks cycles."""
    desc = [visible_motion(m) for m in motions]
    if anchors is not None:
        # Secondary, prior-dependent analysis. Restrict the window to five
        # frames each way. A soft lag penalty discourages whole-beat aliases.
        def local(d, anchor):
            idx, features, period = d
            ix = np.abs(idx-anchor) <= 5
            rel = idx[ix]-anchor
            return idx[ix], np.column_stack((features[ix], .10*rel)), period
        desc = [local(d, t) for d, t in zip(desc, anchors)]
    def match(i, j):
        a, b = desc[i], desc[j]
        if not len(a[0]) or not len(b[0]):
            return {}
        return {int(a[0][x]): int(b[0][y]) for x, y in partial_dtw(a[1], b[1], skip)}
    ab, ac, bc = match(0, 1), match(0, 2), match(1, 2)
    shared = sorted(ab.keys() & ac.keys())
    rows = [(i, ab[i], ac[i]) for i in shared if ab[i] in bc and abs(bc[ab[i]]-ac[i]) <= 1]
    return rows, dict(eligible=[len(d[0]) for d in desc], recurrence_frames=[d[2] for d in desc],
                      pair_counts=[len(ab), len(ac), len(bc)], common=len(shared),
                      cycle_consistent=len(rows), skip=skip)


def _project_pair(cams, xy):
    """Native x is already reflected in the stored u axes."""
    def ray(cam, p):
        du, dv = (np.array(p)-255.5)/cam["f"]
        return np.array(cam["n"]) + du*np.array(cam["u"]) + dv*np.array(cam["v"])
    a, b, c = cams
    first, second = ray(a, xy[0]), ray(b, xy[1])
    u, v = np.linalg.lstsq(np.column_stack([first, -second]),
                          np.subtract(b["source"], a["source"]), rcond=None)[0]
    p, q = a["source"] + u*first, b["source"] + v*second
    relative = (p+q)*.5 - c["source"]
    depth = relative @ c["n"]
    if min(u, v, depth) <= 0 or depth >= c["sid"]:
        raise ValueError("Invalid three-view projection")
    prediction = 255.5 + np.array(c["f"])*(np.array([c["u"], c["v"]]) @ relative)/depth
    return prediction - xy[2], float(np.linalg.norm(p-q))


def _metrics(cams, runs, indices, frozen_shift, stabilize=False):
    tracks = [run["tracks"][idx] for run, idx in zip(runs, indices)]
    errors, gaps = [], []
    for point in (0, 1):
        if not all(t[point]["ok"] for t in tracks):
            errors.append(None)
            gaps.append(None)
            continue
        xy = np.array([t[point]["xy"] for t in tracks], dtype=float)
        if stabilize:
            for j, (run, t) in enumerate(zip(runs, indices)):
                d = run["motion"]["drift"]
                if not d[t]["ok"] or not d[run["anchor"]-1]["ok"]:
                    return None
                xy[j] += np.subtract(d[t]["xy"], d[run["anchor"]-1]["xy"])
        e, gap = _project_pair(cams, xy)
        errors.append(e)
        gaps.append(gap)
    p, q = errors
    def length(v):
        return round(float(np.linalg.norm(v)), 4) if v is not None else None
    return dict(p1_px=length(p), p2_px=length(q), gap_model_mm=[length(g) for g in gaps],
                frozen_shift_p1_px=length(p+frozen_shift) if p is not None else None,
                refit_p2_p1_px=length(p-q) if p is not None and q is not None else None)


def _summarize(rows):
    keys = ("p1_px", "p2_px", "frozen_shift_p1_px", "refit_p2_p1_px")
    out = {}
    for k in keys:
        values = [r[k] for r in rows if r is not None and r[k] is not None]
        out[k] = dict(count=len(values), median=round(float(np.median(values)), 3) if values else None,
                      bounds=[min(values), max(values)] if values else None)
    return out


def _paired_comparison(triples, original, runs, score):
    """For each reference time compare DTW with the original constant frame lag."""
    paired = {k: [] for k in ("p1_px", "p2_px", "frozen_shift_p1_px", "refit_p2_p1_px")}
    for match in triples:
        fixed = [t+match[0]-original[0] for t in original]
        if not all(0 <= t < r["n"] for t, r in zip(fixed, runs)):
            continue
        a, b = score(fixed), score(match)
        for k in paired:
            if a[k] is not None and b[k] is not None:
                paired[k].append([a[k], b[k]])
    results = {}
    for k, values in paired.items():
        if not values:
            results[k] = dict(n=0)
            continue
        a, b = np.asarray(values).T
        results[k] = dict(n=len(a), fixed_median_px=round(float(np.median(a)), 3),
                          dtw_median_px=round(float(np.median(b)), 3),
                          median_gain_px=round(float(np.median(a-b)), 3),
                          improved=int(np.sum(a>b)), tied=int(np.sum(a==b)))
    return results


def _temporal_result(runs, cams, shift, local=False):
    motion = [r["motion"] for r in runs]
    original = tuple(r["anchor"]-1 for r in runs)
    anchors = original if local else None

    def score(t, stable=False):
        return _metrics(cams, runs, t, shift, stable)

    triples, phase = align_three(motion, anchors=anchors)
    # No re-ranking by reprojection, joint tracking success or a chosen correction.
    priority = lambda t: (abs(t[0]-original[0]), sum(abs(a-b) for a,b in zip(t, original)), t)
    selected = min(triples, key=priority) if triples else None
    def frames(t):
        return [int(x+1) for x in t] if t is not None else None
    sensitivity = []
    for penalty in (.25, .45):
        others, _ = align_three(motion, penalty, anchors=anchors)
        sensitivity.append(dict(skip=penalty, count=len(others),
                                frames=frames(min(others, key=priority)) if others else None))
    neighbors = []
    if selected:
        for i in range(3):
            for delta in [-1, 1]:
                t = list(selected)
                t[i] += delta
                if 0 <= t[i] < runs[i]["n"]:
                    neighbors.append(score(t))
    return dict(phase=phase, frames=frames(selected),
                selected=score(selected) if selected else None,
                stabilized_selected=score(selected, True) if selected else None,
                paired=_paired_comparison(triples, original, runs, score),
                aggregate=_summarize([score(t) for t in triples]),
                neighbors=_summarize(neighbors), sensitivity=sensitivity)


def group_report(g, spec):
    order = [str(s) for s in spec["order"]]
    runs = [g["runs"][s] for s in order]
    cams = [spec["runs"][s]["camera"] for s in order]
    original = tuple(r["anchor"]-1 for r in runs)
    shift = np.array(spec["shift"])
    base = _metrics(cams, runs, original, shift)
    if any(abs(base[k]-spec[k]) > .001 for k in ("p1_px", "frozen_shift_p1_px")):
        raise ValueError("Reprojection baseline differs")
    local_runs = [dict(r, tracks=r["short"]) for r in runs]
    local = _temporal_result(local_runs, cams, shift, local=True)
    # Post-hoc replication, never feed this result back to the phase estimator.
    # Only compare the two immediate neighbours in view 3, with views 1/2 fixed.
    adjacent = []
    if local["frames"]:
        for delta in (-1, 1):
            test = [x-1 for x in local["frames"]]
            test[2] += delta
            if not 0 <= test[2] < runs[2]["n"]:
                continue
            short = _metrics(cams, local_runs, test, shift)
            direct = _metrics(cams, runs, test, shift)
            # Only return matches with a complete two-branch test.
            if short["refit_p2_p1_px"] is None and direct["refit_p2_p1_px"] is None:
                continue
            adjacent.append(dict(frames=[t+1 for t in test], short=short, direct=direct,
                                 qc_agreement_px=_track_check(runs, test)))
    local["adjacent_complete"] = adjacent
    local["tracking"] = []
    for t, r in zip(original, runs):
        rows = r["short"][max(0, t-5):t+6]
        passed = np.array([[m["ok"] for m in frame] for frame in rows])
        local["tracking"].append(dict(count=len(rows), passed=passed.sum(axis=0).tolist(),
                                      both=int(passed.all(axis=1).sum())))
    series = []
    for run in runs:
        ok = np.array([[p["ok"] for p in t] for t in run["tracks"]])
        drifts = [np.linalg.norm(s["xy"]) for s in run["motion"]["drift"] if s["ok"]]
        series.append(dict(n=run["n"], accepted_pts=ok.sum(axis=0).tolist(),
                           accepted_both=int(np.sum(ok.all(axis=1))), stable=len(drifts),
                           median_drift_px=round(float(np.median(drifts)), 3) if drifts else None,
                           stabilized=run["motion"]["stabilized"]))
    c = g["cross_angle"]
    # No cross-view translation may be inferred from repeat-angle pairs.
    cross = dict(method=c["method"], matches=c.get("matches", []), cycles=len(c["cycles"]),
                 status="insufficient" if len(c["cycles"]) < 8 else "requires_verification")
    controls = {}
    for s, test in g["controls"].items():
        held = test["held"]
        controls[s] = dict(status=test["status"], support=test["support"], held=held["support"],
                           ref=int(g["ref"]), before_ncc=held["before_ncc"], after_ncc=held["after_ncc"],
                           magnitude_px=round(float(np.linalg.norm(test["shift_xy"])), 3)
                           if test["reliable"] else None)
    return dict(order=spec["order"], series=series, controls=controls, cross_angle=cross,
                original=[x+1 for x in original], baseline=base, local=local, wide=g["wide"],
                **_temporal_result(runs, cams, shift),
                ecg_verified=False, camera_calibrated=False)


def _track_check(runs, indices):
    """Largest two-tracker disagreement on nonmanual, paired observations."""
    differences = []
    for run, idx in zip(runs, indices):
        if run["anchor"]-1 == idx:
            continue
        for a, b in zip(run["tracks"][idx], run["short"][idx]):
            if not (a["ok"] and b["ok"]):
                return None
            differences.append(float(np.linalg.norm(np.subtract(a["xy"], b["xy"]))))
    return round(max(differences), 3) if differences else None

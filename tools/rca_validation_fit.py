"""Shared-pose transfer to a later pair of XA frames, in native detector pixels.

Only frame indices, selected phases and scalar diagnostics leave this module.
The caller supplies the three-penalty DTW intersection and an independently
estimated lag. A repeat is a timing hypothesis, not ECG synchronization.
"""

import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np

# Legacy sibling tools import each other by top-level module name. Support both
# direct tool entry points and imports from the repository package.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import rca_e_frozen_eval as frozen
    import rca_e_projection as proj
    import rca_e_time_fit as protocol
finally:
    if __package__:
        sys.path.pop(0)


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _domains(phases):
    """Match the old number of hypotheses while retaining all measured knots."""
    if len(phases) != 3 or not all(_integer(p) for p in phases):
        raise ValueError("Three integer phases required")
    a, mid, b = map(int, phases)
    if not 0 <= a < mid < b <= 100:
        raise ValueError("Expected ordered percentages without wrapping")
    grid = tuple(range(a, b + 1))
    # Use a subset of the supplied integer knots, never extra interpolations.
    intervals = min(len(protocol.GRID) - 1, b - a)
    left = max(1, min(intervals - 1, round(intervals * (mid - a) / (b - a))))
    matched = tuple(
        int(round(q))
        for q in (
            *np.linspace(a, mid, left + 1),
            *np.linspace(mid, b, intervals - left + 1)[1:],
        )
    )
    return dict(fixed=(mid,), real=(a, mid, b), matched=matched, joint=grid)


def _pair_list(tracks, pairs):
    if len(tracks) != 2:
        raise ValueError("Expected two XA tracks")
    ordered = set()
    for pair in pairs:
        if len(pair) != 2 or any(
            not _integer(j) or not 1 <= j <= len(tracks[i]) for i, j in enumerate(pair)
        ):
            raise ValueError("Invalid one-based XA pair")
        ordered.add(tuple(map(int, pair)))
    result = sorted(ordered)
    if any(a >= c or b >= d for (a, b), (c, d) in zip(result, result[1:])):
        raise ValueError("DTW matches must be strictly increasing in both views")
    return result


def _native(row):
    """Keep crop exits separate, regardless of which camera contains them."""
    if not row or not row.get("ok") or not row.get("lines"):
        return None
    parts = []
    for line in row["lines"]:
        x = np.asarray(line, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != 2
            or len(x) < 2
            or not np.isfinite(x).all()
            or (x < -0.5).any()
            or (x > 239.5).any()
            or not np.any(np.diff(x, axis=0))
        ):
            return None
        parts.append(proj.native(x))
    return parts


def _paths(paths, grid):
    if paths is None or not all(p in paths for p in grid):
        return None
    curves = {p: np.asarray(paths[p], dtype=float) for p in grid}
    first = curves[grid[0]]
    if first.ndim != 2 or first.shape[1] != 3 or len(first) < 2:
        return None
    if any(
        q.shape != first.shape
        or not np.isfinite(q).all()
        or (np.linalg.norm(np.diff(q, axis=0), axis=1) < 1.0e-8).any()
        for q in curves.values()
    ):
        return None
    return curves


def _train(paths, cams, seen, domains):
    """One joint rigid fit per phase. No held-out path is an argument."""
    fits = {}
    for phase in domains["joint"]:
        fn, info = proj.fit(paths[phase], seen, cams, [0, 1], False, return_cost=True)
        if not np.isfinite(info["training_cost"]):
            raise FloatingPointError("Non-finite training objective")
        fits[phase] = fn, info
    (mid,) = domains["fixed"]

    def rank(p):
        return fits[p][1]["training_cost"], abs(p - mid), p

    selected = {}
    for name, domain in domains.items():
        phase = min(domain, key=rank)
        selected[name] = (phase, *fits[phase])
    return selected


def _test(paths, held, model):
    phase, project, info = model
    predicted = frozen._project(project, paths[phase])
    rows = [
        frozen._scores(line, parts)[0]
        for line, parts in zip(predicted, held, strict=True)
    ]
    mean = protocol.mean(rows)
    if not np.isfinite(mean):
        return None
    return dict(
        phase=phase,
        test=protocol.errors(rows),
        mean=mean,
        p95=[r["p95_px"] for r in rows],
        visible=[r["in_preview_fraction"] for r in rows],
        converged=bool(info["converged"]),
        at_bound=bool(info["at_bound"]),
    )


def _summaries(trials, domains):
    a, _, b = domains["real"]
    base = np.array([r["fixed"]["mean"] for r in trials])
    summary = {}
    for mode in domains:
        rows = [r[mode] for r in trials]
        means = np.array([r["mean"] for r in rows])
        summary[mode] = dict(
            mean=round(float(means.mean()), 4),
            median=round(float(np.median(means)), 4),
            improved=int((means < base - 1.0e-4).sum()),
            worse=int((means > base + 1.0e-4).sum()),
            edge_phase=sum(r["phase"] in (a, b) for r in rows),
            at_bound=sum(r["at_bound"] for r in rows),
            unconverged=sum(not r["converged"] for r in rows),
        )
    return summary


def score(paths, cams, tracks, pairs, lag, phases=(45, 57, 69)):
    """Predict both later XA contours using a pose and phase from earlier XA only.

    Tracks are per-view lists of records with ok and lines (240-grid segments).
    All integer CTA paths must share a common coordinate frame and point order.
    Compare fixed centre, measured only, count-matched and full phase search.
    Summaries use the same eligible transfers for all methods. As in E, flag
    bound/solver warnings without silently removing those trials.
    """
    domains = _domains(phases)
    ordered = _pair_list(tracks, pairs)
    observations = {}
    for pair in ordered:
        views = [_native(tracks[i][j - 1]) for i, j in enumerate(pair)]
        if all(views):
            observations[pair] = views
    valid_lag = _integer(lag) and lag >= 1
    out = dict(
        status="unavailable",
        reason=None,
        frame_base=1,
        calibration_applied=False,
        ecg_synchronized=False,
        dtw_count=len(ordered),
        supported_count=len(observations),
        repeat_count=0,
        scored_count=0,
        lag=int(lag) if valid_lag else None,
        phases=list(domains["real"]),
        grid=list(domains["joint"]),
        matched_grid=list(domains["matched"]),
        summary={},
        trials=[],
        excluded=[],
    )
    if not ordered:
        return dict(out, reason="no_consensus_pairs")
    if not observations:
        return dict(out, reason="no_supported_pairs")
    if not valid_lag:
        return dict(out, reason="no_reliable_lag")
    repeats = protocol.repeat_pairs(observations, int(lag))
    out["repeat_count"] = len(repeats)
    if not repeats:
        return dict(out, reason="no_exact_repeat")
    curves = _paths(paths, domains["joint"])
    if curves is None:
        return dict(out, reason="invalid_or_missing_cta_paths")
    if cams is None or len(cams) != 2:
        return dict(out, reason="missing_cameras")
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        limit = nullcontext()
    else:
        limit = threadpool_limits(limits=1)

    with limit:
        for first, second in repeats:
            row = dict(train=list(first), test=list(second))
            try:
                selected = _train(curves, cams, observations[first], domains)
                scores = {
                    k: _test(curves, observations[second], model)
                    for k, model in selected.items()
                }
            except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                out["excluded"].append(dict(row, reason="numeric_failure"))
                continue
            if any(v is None for v in scores.values()):
                out["excluded"].append(dict(row, reason="outside_preview"))
                continue
            out["trials"].append(dict(row, **scores))
    out["scored_count"] = len(out["trials"])
    if not out["trials"]:
        return dict(out, reason="no_scorable_repeat")
    out["summary"] = _summaries(out["trials"], domains)
    if out["excluded"]:
        return dict(out, status="partial", reason="excluded_transfers")
    return dict(out, status="ok")

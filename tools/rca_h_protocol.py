"""Pre-specified held-view comparisons. No fitting to the held acquisition."""

import numpy as np

if __package__:
    from . import rca_h_projection as core
else:
    import rca_h_projection as core


def runs(keys, min_count=3):
    k = np.array(sorted(keys), int)
    return [
        q
        for q in np.split(k, np.flatnonzero(np.diff(k) != 1) + 1)
        if len(q) >= min_count
    ]


def order_path(cost):
    """Half-step prediction grid. Each observation advances .5, 1 or 1.5 frames."""
    cost = np.asarray(cost, float)
    n, m = cost.shape
    if n > m or not n:
        return None
    state = cost[0].copy()
    back = []
    for i in range(1, n):
        opts = np.full((3, m), np.inf)
        for r in (1, 2, 3):
            opts[r - 1, r:] = state[:-r]
        back.append(np.argmin(opts, axis=0) + 1)
        state = opts.min(axis=0) + cost[i]
    if not np.isfinite(state).any():
        return None
    j = state.argmin()
    path = [j]
    for step in reversed(back):
        j -= step[j]
        path.append(j)
    return path[::-1]


def ordered(model, cam, xa):
    """Condition on S3 temporal order only inside contiguous runs; no gap filling."""
    cam = core._held_camera(model, cam)
    obs, _ = core._observations(xa)
    spans = runs(obs)
    sequences = []
    for view in (1, 2):
        for seq in runs(model._states[view][0]):
            grid = np.arange(seq[0], seq[-1] + 0.25, 0.5)
            sequences.append(
                [core._line(core.proj.project(model._at(view, t), cam)) for t in grid]
            )
    base = core._line(core.proj.project(model._shape(0.0), cam))
    static, dynamic = [], []
    count = 0
    for span in spans:
        target = [core._line(obs[k]) for k in span]
        best = np.inf
        winners = None
        for seq in sequences:
            matrix = [[core._measure(p, q) for p in seq] for q in target]
            costs = np.array(
                [[np.inf if r is None else r[0] for r in row] for row in matrix]
            )
            path = order_path(costs)
            if path is not None:
                value = costs[np.arange(len(span)), path].mean()
                if value < best:
                    best = value
                    winners = [matrix[i][t] for i, t in enumerate(path)]
        if winners is not None:
            count += 1
            dynamic.extend(winners)
            static.extend(core._measure(base, q) for q in target)
    result = core._summarize(static, dynamic, len(xa["paths"]), "ordered")
    result.update(
        eligible_runs=len(spans),
        matched_runs=count,
        source_runs=len(sequences),
        uses_held_contour=True,
    )
    return result


def training(w):
    """Keep the nominal cameras, phase support and observed frames identical."""
    from importlib import import_module

    local = (
        import_module(".rca_h_experiment", __package__)
        if __package__
        else import_module("rca_h_experiment")
    )
    curves = local.centre(w, w.curves)
    controls = {}
    for name, phase, probs in [
        ("translation", False, False),
        ("shape", True, False),
        ("translation_drr", False, True),
    ]:
        obs = {
            v: {a: b for a, b in row.items() if a != "probs" or probs}
            for v, row in w.used.items()
        }
        m = core.fit(curves if phase else {k: curves[78] for k in curves}, w.cams, obs)
        controls[name] = m.summary["pooled"]
    return controls

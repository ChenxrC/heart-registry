"""Whole-run, retrospective XA correspondence. Never used to score held-out folds."""

from types import SimpleNamespace
import numpy as np
from PIL import Image
import rca_g_coupled_fit as m

fit = m.fit


def path(matrix, anchors, limited=True):
    """Endpoint-to-endpoint alignment; transition penalty discourages frame reuse."""
    anchors = sorted(tuple(k) for k in anchors)
    cost = 1.0 - np.asarray(matrix, dtype=float)
    if cost.ndim != 2 or not np.isfinite(cost).all():
        raise ValueError("Nonfinite score")
    knots = [(1, 1), *anchors, cost.shape]
    result = []
    for (i0, j0), (i1, j1) in zip(knots, knots[1:]):
        if i0 > i1 or j0 > j1:
            raise ValueError("Unordered constraints")
        loss = np.full((*cost.shape, 3), np.inf)
        prev = {}
        for i in range(i0 - 1, i1):
            for j in range(j0 - 1, j1):
                if (i, j) == (i0 - 1, j0 - 1):
                    loss[i, j, 0] = 0.0
                    continue
                for d, (di, dj) in enumerate(((1, 1), (1, 0), (0, 1))):
                    if i - di < i0 - 1 or j - dj < j0 - 1:
                        continue
                    if limited and (
                        (d == 1 and j + 1 in (j0, j1)) or (d == 2 and i + 1 in (i0, i1))
                    ):
                        continue
                    options = loss[i - di, j - dj].copy()
                    if limited and d:
                        options[1:] = np.inf
                    r = int(np.argmin(options))
                    if not np.isfinite(options[r]):
                        continue
                    regularizer = 0.0
                    if limited:
                        line = j0 - 1 + (i + 1 - i0) * (j1 - j0) / max(1, i1 - i0)
                        regularizer = 0.008 * (j - line) ** 2
                    loss[i, j, d] = (
                        options[r]
                        + (di + dj) * (cost[i, j] + regularizer) * 0.5
                        + (0.065 if d else 0.0)
                    )
                    prev[i, j, d] = (i - di, j - dj, r)
        if not np.isfinite(loss[i1 - 1, j1 - 1]).any():
            raise ValueError("No bounded DTW path")
        p = (i1 - 1, j1 - 1, int(np.argmin(loss[i1 - 1, j1 - 1])))
        steps = []
        while p in prev:
            steps.append((p[0] + 1, p[1] + 1))
            p = prev[p]
        if not result:
            result = [(i0, j0)]
        result.extend(reversed(steps))
    for v in range(2):
        if set(k[v] for k in result) != set(range(1, cost.shape[v] + 1)):
            raise ValueError("Incomplete DTW path")
    return result


def matches(steps, score, anchors, v):
    answer = []
    for t in range(1, score.shape[v] + 1):
        choices = [k for k in steps if k[v] == t]
        forced = [k for k in anchors if k[v] == t]
        k = max(forced or choices, key=lambda k: score[k[0] - 1, k[1] - 1])
        answer.append(k[1 - v])
    return answer


def joint(
    e,
    anchor,
    steps,
    *,
    temporal_weight=1.0,
    displacement_weight=1.0,
    observation_scale=None,
):
    """One time variable per paired step. Every individual image has unit total multiplicity."""
    # The coarse path already warps time. Don't apply a second row offset.
    frozen = SimpleNamespace(pose=anchor.pose, lag=0.0)
    segs, extra = m.edge.refine(e)
    factors = {(r["view"], r["frame"]): r["weight"] for r in extra}
    items = {}
    marks = {}
    count = {v: np.bincount([k[v] for k in steps]) for v in (0, 1)}
    table = {}
    for i, k in enumerate(steps, 1):
        knot = (i, i + 7)
        table[knot] = k
        if k in e.marks:
            marks[knot] = e.marks[k]
        for v in (0, 1):
            j = (v + 2, k[v])
            items[knot, v] = (segs[j]["obs"] if j in segs else None, e.scores[j])
    terms = {}

    def evidence(knot, v, fn, line, score):
        t = table[knot][v]
        j = (v + 2, t)
        if j not in terms:
            if line is None:
                grid = m.library._Grid(m.library._matrix(fn, v, e.x), e.x, 80)
                terms[j] = (None, m.Signal(grid, score), m.weak_weight(e.qc(v, t)))
            else:
                geom = fit.local._image_loss(
                    fn(e.x)[v], segs[j].get("fit_segments", [line])
                )
                terms[j] = (
                    geom,
                    m.library.build(e.x, fn, v, score, line),
                    factors.get(j, 1.0),
                )
        geom, signal, weight = terms[j]
        scale = 1.0 if observation_scale is None else observation_scale(table[knot], v)
        if not np.isfinite(scale) or scale < 0:
            raise ValueError("Invalid observation scale")
        return geom, signal, weight / count[v][t] * scale

    return m.base.model.solve(
        e.x,
        e.modes,
        anchor.fn,
        items,
        marks,
        0.65,
        frozen=frozen,
        elastic=e.solid.h * e.penalty,
        evidence=evidence,
        temporal_weight=temporal_weight,
        displacement_weight=displacement_weight,
    )


def reason(q):
    if q["ok"]:
        return "主干通过质检"
    failures = []
    if q["coverage"] < 0.72:
        failures.append("连续主干不足")
    if q["broad_fraction"] < 0.64:
        failures.append("足够宽的区域较少")
    if q["cycle_px"] is None or q["cycle_px"] > 3.5:
        failures.append("往返追踪不稳")
    return "、".join(failures) or "参考线追踪不稳"


def metric(e, v, t, xy):
    if (v + 2, t) not in e.segs:
        return None
    return fit.score(xy, e.segs[v + 2, t]["obs"])["mean"]


def projection_table(e, a, wide, one):
    """Score all 27 x 36 pairs against the same bank; no per-pair pose adjustment."""
    views = ("2", "3")
    names = ["CTA 45%", "CTA 57%", "CTA 69%"]
    bank = [e.x + e.modes[0], e.x, e.x + e.modes[1]]
    for tag, sol, keys in [("核心段", a, m.CORE), ("扩展段", wide, e.wide)]:
        for t in np.arange(keys[0][0], keys[-1][0] + 0.01, 0.125):
            names.append(f"{tag} · 节点 {t:g}")
            bank.append(sol.at(t)[0])
    starts = []
    for v, n in enumerate(e.prev["n_images"]):
        starts.append(len(bank))
        for t in range(1, n + 1):
            names.append(f"S{2 + v} · 第 {t} 帧单侧")
            bank.append(one[v].at(t - 7 * v)[0])
    coords = [a.project(y) for y in bank]
    shapes = [
        {"name": name, "2": fit.preview(p[0]), "3": fit.preview(p[1])}
        for name, p in zip(names, coords)
    ]
    cos = []
    grids = []
    measured = []
    for v, n in enumerate(e.prev["n_images"]):
        grid = m.library._Grid(m.library._matrix(a.fn, v, e.x), e.x, 80)
        templates = m.unit(np.stack([grid.forward(a.world(y))[0] for y in bank]))
        images = m.unit(
            np.stack([m.score80(e.scores[v + 2, t]) for t in range(1, n + 1)])
        )
        cos.append((images @ templates.T).clip(0.0, 1.0))
        grids.append(grid)
        measured.append(images)
    score = 0.5 * (cos[0][:, None, :] + cos[1][None, :, :])
    choices = np.argmax(score, axis=2)
    scores = score.max(axis=2)
    steps = path(scores, m.CORE)
    best = [matches(steps, scores, m.CORE, v) for v in (0, 1)]
    data = dict(
        views={"2": [], "3": []},
        dt_ms=e.dt,
        static={s: shapes[1][s] for s in views},
        shapes=shapes,
        score=scores,
        choice=choices,
        path=steps,
        anchors=m.CORE,
    )
    other = path(scores, [])
    unlimited = path(scores, m.CORE, limited=False)
    print("DTW", steps, flush=True)
    paired = joint(e, a, steps)
    print("Full dual fit", paired.stats, flush=True)
    (e.out / "images").mkdir(exist_ok=True)
    per_view = {}
    with np.load(e.origin / "input/xa.npz") as raw:
        for v, s in enumerate(views):
            imgs = raw["s" + s]
            for t, im in enumerate(imgs, 1):
                q = e.qc(v, t)
                img = f"images/s{s}_{t}.png"
                mask = f"images/m{s}_{t}.png"
                Image.fromarray(im).save(e.out / img)
                overlay = np.zeros((240, 240, 4), np.uint8)
                overlay[:, :, :3] = [23, 236, 255]
                overlay[:, :, 3] = (
                    np.clip(e.scores[v + 2, t] - 0.05, 0.0, 1.0) * 185
                ).astype("u1")
                Image.fromarray(overlay).save(e.out / mask)
                i = starts[v] + t - 1
                r = dict(
                    frame=t,
                    image=img,
                    mask=mask,
                    ok=q["ok"],
                    coverage=q["coverage"],
                    reason=reason(q),
                    matched=best[v][t - 1],
                    model=i,
                    signal=cos[v][t - 1, i],
                    before_signal=cos[v][t - 1, 1],
                    bank_signal=cos[v][t - 1].tolist(),
                    bank_px=[metric(e, v, t, p[v]) for p in coords] if q["ok"] else [],
                    obs=fit.preview(e.segs[v + 2, t]["obs"]) if q["ok"] else [],
                    before=metric(e, v, t, coords[1][v]),
                    fit=metric(e, v, t, coords[i][v]),
                )
                data["views"][s].append(r)
    data["joint"] = []
    per_step = []
    total = len(bank)
    for i, k in enumerate(steps, 1):
        y = paired.at(i)[0]
        p = paired.project(y)
        data["joint"].append(len(shapes))
        shapes.append(
            {
                "name": f"联合拟合 · 第 {i} 步",
                "2": fit.preview(p[0]),
                "3": fit.preview(p[1]),
            }
        )
        sc = []
        for v, t in enumerate(k):
            drr = m.unit(grids[v].forward(a.world(y))[0])
            sc.append(
                dict(signal=float(drr @ measured[v][t - 1]), px=metric(e, v, t, p[v]))
            )
        per_step.append(dict(pair=k, values=sc))
    data["per_step"] = per_step
    data["anchor_agreement"] = sum(k in other for k in m.CORE)
    for v, s in enumerate(views):
        rows = []
        for r in data["views"][s]:
            t = r["frame"]
            scores_this = [j["values"][v] for j in per_step if j["pair"][v] == t]
            rows.append(
                dict(
                    **{
                        k: r[k]
                        for k in (
                            "frame",
                            "matched",
                            "coverage",
                            "ok",
                            "reason",
                            "before",
                            "fit",
                            "before_signal",
                            "signal",
                        )
                    },
                    joint_signal=np.mean([z["signal"] for z in scores_this]),
                    joint=np.mean([z["px"] for z in scores_this]) if r["ok"] else None,
                )
            )
        valid = [r for r in rows if r["ok"]]
        per_view[s] = dict(
            n=len(rows),
            ok=len(valid),
            rows=rows,
            **{
                key: np.mean([r[key] for r in valid])
                for key in ("before", "fit", "joint")
            },
            **{
                key: np.mean([r[key] for r in rows])
                for key in ("before_signal", "signal", "joint_signal")
            },
        )
        print(
            "S" + s, {k: u for k, u in per_view[s].items() if k != "rows"}, flush=True
        )
    return (
        paired,
        data,
        dict(
            views=per_view,
            bank=total,
            steps=per_step,
            free=other,
            unlimited=unlimited,
            anchor_agreement=sum(k in other for k in m.CORE),
            strong_pairs=sum(
                all((v + 2, k[v]) in e.segs for v in range(2)) for k in steps
            ),
        ),
    )

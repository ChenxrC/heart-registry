"""G phase tests. Freeze relative pose across the two held images and all phases."""

import importlib
import json

import numpy as np
from PIL import Image, ImageDraw
from contextlib import nullcontext
import rca_validation_fit as fit
import rca_e_projection as proj
import rca_e_frozen_eval as frozen
from rca_e_branch_check import sample
from rca_g_result import paired

DOMAINS = fit._domains((45, 57, 69))
DOMAINS["narrow"] = tuple(range(50, 65))


def limit_threads():
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=1)


def select(loss, domain, view):
    return min(domain, key=lambda p: (loss[p][view], abs(p - 57), p))


def predict(loss):
    """Select using one observation only. Opposite observation used for scoring."""
    result = {}
    for name, domain in DOMAINS.items():
        pick = [select(loss, domain, v) for v in (0, 1)]
        result[name] = dict(
            selected=pick,
            own=[loss[p][v] for v, p in enumerate(pick)],
            held=[loss[p][1 - v] for v, p in enumerate(pick)],
        )
    return result


def summarize(rows):
    out = {}
    fixed = np.asarray([row["modes"]["fixed"]["held"] for row in rows])
    for name, domain in DOMAINS.items():
        entries = [r["modes"][name] for r in rows]
        y = np.asarray([r["held"] for r in entries])
        pick = np.asarray([r["selected"] for r in entries])
        out[name] = dict(
            mean=round(float(np.mean(y)), 4),
            by_source=y.mean(axis=0).round(4).tolist(),
            selected_view=round(float(np.mean([r["own"] for r in entries])), 4),
            delta=round(float((y - fixed).mean()), 4),
            improved=int((y < fixed - 0.0001).sum()),
            worse=int((y > fixed + 0.0001).sum()),
            edge_count=int(np.isin(pick, [domain[0], domain[-1]]).sum())
            if len(domain) > 1
            else 0,
            agree=int((pick[:, 0] == pick[:, 1]).sum()),
        )
    return out


def controls(rows, blocks):
    """Shift phase assignments within each pose block. Descriptive only."""
    grid = list(DOMAINS["joint"])
    losses = np.array([r["profile"] for r in rows])
    if sum(blocks) != len(rows) or min(blocks) < 1:
        raise ValueError("Bad control partition")
    fixed = {
        p: round(float(losses[:, grid.index(p), :].mean()), 4) for p in DOMAINS["real"]
    }
    control = {}
    for method in ("real", "joint"):
        selected = np.asarray([r["modes"][method]["selected"] for r in rows])
        start = 0
        wrong = []
        for count in blocks:
            block = slice(start, start + count)
            for i in range(count):
                for other in range(count):
                    if i != other:
                        for source in (0, 1):
                            p = selected[block][other, source]
                            wrong.append(losses[start + i, grid.index(p), 1 - source])
            start += count
        control[method] = dict(
            off_pair=round(float(np.mean(wrong)), 4) if wrong else None,
            matched=round(
                float(np.mean([r["modes"][method]["held"] for r in rows])), 4
            ),
        )
    return dict(fixed=fixed, control=control)


def score_curve(curves, fn, targets):
    loss = {}
    for p in DOMAINS["joint"]:
        predicted = frozen._project(fn, curves[p])
        info = [
            frozen._scores(q, lines)[0]
            for q, lines in zip(predicted, targets, strict=True)
        ]
        loss[p] = [r["mean_px"] for r in info]
        if None in loss[p]:
            raise ValueError("Missing phase in evaluation")
    return dict(modes=predict(loss), profile=list(loss.values()))


def branch_test(s, ids, test, fn):
    checks = []
    for arm in s["private"]["branches"]:
        line = arm["paths"][57]
        predicted = fn(np.stack([line[0], sample(line, 5.0)]))
        checks.append(
            [
                frozen._fork(q, s["tracks"][k][j - 1]["forks"])
                for q, k, j in zip(predicted, ids, test, strict=True)
            ]
        )
    return checks


def draw(s, ids, pair, fn, obs, prefix=""):
    # Show the first and last eligible pairs with the same pose within each fold.
    for v, (i, j) in enumerate(zip(ids, pair)):
        img = Image.fromarray(s["frames"][i][j - 1])
        img.save(s["out"] / f"{prefix}held_{i}.png")
        for label, lines, color in (
            ("center", s["paths"], "#ffb843"),
            ("early", s["alternative"], "#e89fff"),
            ("late", s["paths"], "#e89fff"),
            ("refined", s["alternative"], "#e89fff"),
        ):
            ph = {"early": 45, "center": 57}.get(label, 69)
            im = img.convert("RGB").resize((720, 720))
            d = ImageDraw.Draw(im)

            def stroke(p, c, w):
                pts = list(map(tuple, proj.canvas(p)))
                d.line(pts, fill="#122238", width=w + 2)
                d.line(pts, fill=c, width=w)

            for a in obs[v]:
                stroke(a, "#45f6d4", 6)
            if ph == 57:
                for b in s["private"]["branches"]:
                    stroke(fn(b["paths"][57])[v], "#92bcff", 4)
            stroke(fn(lines[ph])[v], color, 5)
            im.resize((240, 240), Image.Resampling.LANCZOS).save(
                s["out"] / f"{prefix}{label}_{i}.png"
            )


def folds(keys):
    """Opposite chronological halves, no frame in common within either fold."""
    if len(keys) < 2:
        return []
    cut = len(keys) // 2
    return [(keys[cut:], keys[:cut]), (keys[:cut], keys[cut:])]


def lag_of(views):
    lag = {v["period"] for v in views if v["period"] is not None}
    if (
        len(lag) != 1
        or any(not v["dt"] or v["dt"] <= 0 for v in views)
        or abs(views[0]["dt"] - views[1]["dt"]) > 0.001
    ):
        return None
    return lag.pop()


def separation(cams):
    def normal(c):
        a, b = np.deg2rad(c["angles"])
        return np.array([np.sin(a), -np.cos(a) * np.cos(b), np.cos(a) * np.sin(b)])

    return round(
        float(
            np.rad2deg(
                np.arccos(np.clip(abs(normal(cams[0]) @ normal(cams[1])), 0.0, 1.0))
            )
        ),
        2,
    )


def evaluate(s, ids):
    tracks, cams, pairs, usable = paired(s, ids)
    if (
        not s["cta"]["geometry_ok"]
        or not s["comparison"]["geometry"]["edge_check_passed"]
    ):
        raise ValueError("Failed CTA geometry")
    if not np.array_equal(s["paths"][57], s["alternative"][57]):
        raise ValueError("The two CTA methods must share the reference")
    s["evaluated"] = True
    timing = [s["timing"][k] for k in ids]
    lag = lag_of(timing)
    primary = fit.score(s["paths"], cams, tracks, pairs, lag)
    s["primary"] = primary
    print(
        "Frozen repeat",
        primary["status"],
        primary["reason"],
        primary["scored_count"],
        flush=True,
    )
    order = sorted(usable)
    result = {"reference": [], "refine": []}
    diagnostics = []
    forks = []
    if len(order) < 2:
        raise ValueError("Insufficient pairs for exploratory checks")
    for train, test in folds(order):
        pooled = [[line for t in train for line in usable[t][v]] for v in (0, 1)]
        fn, info = proj.fit(s["paths"][57], pooled, cams, [0, 1], False)
        diagnostics.append(dict(train=train, test=test, **info))
        for t in test:
            if t == order[0]:
                draw(s, ids, t, fn, usable[t])
            elif t == order[-1]:
                draw(s, ids, t, fn, usable[t], "last_")
            forks.append(branch_test(s, ids, t, fn))
            for method, curves in [
                ("reference", s["paths"]),
                ("refine", s["alternative"]),
            ]:
                result[method].append(
                    dict(frames=t, **score_curve(curves, fn, usable[t]))
                )
    branches = []
    for k in range(len(s["private"]["branches"])):
        candidates = [r[k][v] for r in forks for v in (0, 1)]
        branches.append(
            dict(
                observations=len(candidates),
                with_candidate=sum(d["best_error_px"] is not None for d in candidates),
                in_gate=sum(bool(d["matched"]) for d in candidates),
                both_views=sum(all(row["matched"] for row in r[k]) for r in forks),
            )
        )
    s["cross"] = dict(
        views=ids,
        acute_separation_deg=separation(cams),
        folds=diagnostics,
        controls={
            k: controls(v, [len(f["test"]) for f in diagnostics])
            for k, v in result.items()
        },
        domains=DOMAINS,
        rows=result,
        summary={k: summarize(v) for k, v in result.items()},
        branches=branches,
    )
    print(
        "Held views",
        s["cross"]["summary"],
        "Folds",
        diagnostics,
        "Branch observations",
        branches,
        flush=True,
    )
    check_masks(s, ids)


def check_masks(s, ids):
    import rca_g_mask_check

    _, cams, pairs, usable = paired(s, ids)
    with limit_threads():
        s["mask_check"] = importlib.reload(rca_g_mask_check).evaluate(
            s, ids, cams, usable, pairs
        )
    for k, d in s["mask_check"].get("thresholds", {}).items():
        print(
            "Mask",
            k,
            d["small_area_count"],
            [[r["mean"] for r in rows.values()] for rows in d["methods"].values()],
            flush=True,
        )


def data(s, ids):
    if ids != s["cross"]["views"]:
        raise ValueError("Use the original pair order")
    return dict(
        schema="rca-g-research-1",
        frame_base=1,
        ecg_markers=bool(s["meta"]["ecg"]),
        phases=s["meta"]["phases"],
        levels=s["meta"]["levels"],
        survey={
            k: dict(n=d["n"], anchor=d["anchor"]) for k, d in s["meta"]["xa"].items()
        },
        tracking={k: s["tracking"][k] for k in ids},
        motion={k: s["timing"][k] for k in ids},
        recurrence={k: s["recurrence"][k] for k in ids},
        dtw_baseline=s["matches"][tuple(ids)]["n"],
        cta=s["cta"],
        comparison=s["comparison"],
        primary=s["primary"],
        cross=s["cross"],
        mask_check=s["mask_check"],
    )


def run(s, cmd, ids):
    if cmd == "fit":
        for key in ("primary", "cross", "mask_check"):
            s.pop(key, None)
        with limit_threads():
            evaluate(s, ids)
    elif cmd == "publish":
        if not all(key in s for key in ("primary", "cross", "mask_check")):
            raise ValueError("Run fit first")
        report = json.dumps(data(s, ids), allow_nan=False, indent=2)
        (s["out"] / "summary.json").write_text(report, encoding="utf8")
        print("Published scalar summaries", len(report), flush=True)
    else:
        raise ValueError("Unknown command")

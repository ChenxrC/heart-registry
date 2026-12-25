"""E: distinguish shape fitting, phase profiling and prediction at an unseen time.

Never refit a camera against the target of a transfer. One phase per simultaneous
hypothesis; accept no extrapolation beyond 67-81%. Every comparison has a
fixed-74 and three-real-phase control on exactly the same observations.
"""

import json

import numpy as np
import rca_e_frozen_eval as frozen
import rca_e_projection as proj
from rca_e_branch_check import sample
from rca_e_time import ANCHOR, CANDIDATES

GRID = tuple(range(67, 82))
KNOTS = (67, 74, 81)


def obs(s, pair):
    if len(pair) != 2 or any(
        isinstance(j, bool)
        or not isinstance(j, (int, np.integer))
        or not 1 <= j <= len(s["tracks"][i])
        for i, j in enumerate(pair)
    ):
        raise ValueError("Invalid one-based frame number")
    rows = [s["tracks"][i][j - 1] for i, j in enumerate(pair)]
    if len(rows) != 2 or not all(
        r["ok"] and len(r["native"]) == i + 1 for i, r in enumerate(rows)
    ):
        raise ValueError("No supported pair")
    return [r["native"] for r in rows]


def evaluate(s, pair, fn, ph):
    predictions = fn(s["paths"][ph])
    return [frozen._scores(q, lines)[0] for q, lines in zip(predictions, obs(s, pair))]


def errors(rows):
    return [r["mean_px"] for r in rows]


def mean(rows):
    a = errors(rows)
    return np.inf if None in a else round(sum(a) / 2, 4)


def forks(s, pair, fn, ph):
    arm = s["arms3"][ph]
    projected = fn(np.stack([arm[0], sample(arm, 5.0)]))
    return [
        frozen._fork(x, s["tracks"][i][j - 1]["forks"])
        for i, (x, j) in enumerate(zip(projected, pair))
    ]


def choose(table, domain=GRID, view=None):
    """Equal view weights. Ties prefer the measured central reference."""

    def score(p):
        r = table[p]
        m = mean(r) if view is None else r[view]["mean_px"]
        return (np.inf if m is None else m, abs(p - 74), p)

    return min(domain, key=score)


def table_summary(s, pair, fn):
    table = {ph: evaluate(s, pair, fn, ph) for ph in GRID}
    best = choose(table)
    real = choose(table, KNOTS)
    if not np.isfinite(mean(table[best])):
        raise ValueError("Out of field")
    cross = []
    for i in (0, 1):
        ph = choose(table, view=i)
        cross.append(
            dict(
                selected=ph,
                held=errors(table[ph])[1 - i],
                static=errors(table[74])[1 - i],
            )
        )
    return dict(
        frames=list(pair),
        fixed=errors(table[74]),
        real_phase=real,
        real=errors(table[real]),
        best_phase=best,
        best=errors(table[best]),
        cross=cross,
        visible=[r["in_preview_fraction"] for r in table[best]],
        p95=[r["p95_px"] for r in table[best]],
        forks=forks(s, pair, fn, best),
        profile=[errors(table[ph]) for ph in GRID],
    )


def fit_one(s, pair, phase, shift):
    fn, info = proj.fit(
        s["paths"][phase], obs(s, pair), s["cams"], [0, 1], shift, return_cost=True
    )
    criterion = info.pop("training_cost")
    return criterion, phase, fn, info


def train(s, pair, shift):
    """Single-pair pose + phase hypotheses. Training never sees the repeat."""
    trials = [fit_one(s, pair, phase, shift) for phase in GRID]

    def best(domain):
        return min(
            (t for t in trials if t[1] in domain), key=lambda t: (t[0], abs(t[1] - 74))
        )

    return {
        key: best(domain)
        for key, domain in (("fixed", (74,)), ("real", KNOTS), ("joint", GRID))
    }


def repeat_pairs(robust, lag):
    """Require exact one-beat offsets in BOTH XAs; measured recurrence only in S5."""
    if lag is None or lag < 1:
        return []
    pairs = set(robust)
    return [
        (a, (a[0] + lag, a[1] + lag))
        for a in sorted(pairs)
        if (a[0] + lag, a[1] + lag) in pairs
    ]


def fit(s):
    with open(s["artifacts"] / "rca_e_cine_61/summary.json", "rb") as f:
        dtw = json.load(f)["dtw"]
    lag = dtw["views"]["S5"]["recurrence_frames"]
    if lag != 7 or dtw["views"]["S4"]["recurrence_frames"] is not None:
        raise ValueError("Recheck recurrence hypothesis")
    s["repeats"] = repeat_pairs(s["robust"], lag)
    if not s["interp"]["geometry_ok"] or not s["repeats"]:
        raise ValueError("No usable shape or repeat")
    print("Repeat hypotheses", len(s["repeats"]), flush=True)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        s["fixed_models"] = {"bone": s["bone"]}
        s["original_fit"] = {}
        for model, shift in (("shared", False), ("adjusted", True)):
            _, _, fn, info = fit_one(s, ANCHOR, 74, shift)
            s["fixed_models"][model] = fn
            s["original_fit"][model] = info
        s["experiments"] = {}
        for model, shift in (("shared", False), ("adjusted", True)):
            learned = {}
            for pair, target in s["repeats"]:
                learned[pair] = train(s, pair, shift)
            s["experiments"][model] = learned
            print(model, "completed training only", len(learned) * 15, flush=True)


def repeat_report(s, name):
    reports = []
    for train_pair, target in s["repeats"]:
        fits = s["experiments"][name][train_pair]
        row = dict(train=list(train_pair), test=list(target))
        for key, (_, phase, fn, info) in fits.items():
            r = evaluate(s, target, fn, phase)
            ref = evaluate(s, train_pair, fn, phase)
            row[key] = dict(
                phase=phase,
                fit=errors(ref),
                test=errors(r),
                mean=mean(r),
                visible=[q["in_preview_fraction"] for q in r],
                **info,
            )
            if key == "joint":
                row["joint_at_74"] = errors(evaluate(s, target, fn, 74))
                row["forks"] = forks(s, target, fn, phase)
        # Time-only prediction, no phase or pose tuning on the later frame.
        fn = fits["fixed"][2]
        train_table = {p: evaluate(s, train_pair, fn, p) for p in GRID}
        ph = choose(train_table)
        real = choose(train_table, KNOTS)
        r = evaluate(s, target, fn, ph)
        row["time_only"] = dict(
            phase=ph, fit=errors(train_table[ph]), test=errors(r), mean=mean(r)
        )
        row["real_only"] = dict(phase=real, mean=mean(evaluate(s, target, fn, real)))
        reports.append(row)
    summary = {}
    for key in ("fixed", "real_only", "time_only", "real", "joint"):
        a = np.array([t[key]["mean"] for t in reports])
        base = np.array([t["fixed"]["mean"] for t in reports])
        summary[key] = dict(
            mean=round(float(a.mean()), 4),
            median=round(float(np.median(a)), 4),
            improved=int(np.sum(a < base - 1e-4)),
            worse=int(np.sum(a > base + 1e-4)),
            edge_phase=sum(t[key]["phase"] in (67, 81) for t in reports),
        )
    return dict(trials=reports, summary=summary)


def profiles(s, fn):
    pairs = list(dict.fromkeys([ANCHOR, *s["robust"]]))
    rows = [table_summary(s, pair, fn) for pair in pairs]
    unseen = [r for r in rows if not any(a == b for a, b in zip(r["frames"], ANCHOR))]
    summary = {}
    for key in ("fixed", "real", "best"):
        summary[key] = round(float(np.mean([r[key] for r in unseen])), 4)
    summary["cross"] = round(
        float(np.mean([q["held"] for r in unseen for q in r["cross"]])), 4
    )
    summary["count"] = len(unseen)
    summary["edges"] = sum(r["best_phase"] in (67, 81) for r in unseen)
    summary["fork_pairs"] = sum(all(f["matched"] for f in r["forks"]) for r in unseen)
    summary["phase_agree"] = sum(
        abs(r["cross"][0]["selected"] - r["cross"][1]["selected"]) <= 1 for r in unseen
    )
    focus = [r for r in rows if tuple(r["frames"]) in (ANCHOR, *CANDIDATES)]
    return dict(focus=focus, unseen=summary)


def check(s):
    import importlib

    import rca_e_time_audit

    s["audit"] = importlib.reload(rca_e_time_audit).audit(s)
    profile = {key: profiles(s, fn) for key, fn in s["fixed_models"].items()}
    repeat = {key: repeat_report(s, key) for key in s["experiments"]}
    for k, a in profile.items():
        print(k, "unseen", a["unseen"], flush=True)
        print(
            [
                (
                    r["frames"],
                    r["fixed"],
                    r["best_phase"],
                    r["best"],
                    [i["selected"] for i in r["cross"]],
                )
                for r in a["focus"]
            ],
            flush=True,
        )
    for k, a in repeat.items():
        print(k, a["summary"], flush=True)
    s["profiles"] = profile
    s["repeat_reports"] = repeat


def run(s, cmd):
    if cmd == "fit":
        fit(s)
    elif cmd == "check":
        check(s)
    else:
        import importlib

        import rca_e_time_html

        importlib.reload(rca_e_time_html).publish(s)

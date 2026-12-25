"""Control S5 changes using the exact pre-existing held XA frames."""

import numpy as np
import rca_e_s5_refine as refine
import rca_e_time_fit as fit


def read_target(test_state, pair, model):
    _, phase, fn, info = model
    r = fit.evaluate(test_state, pair, fn, phase)
    return dict(
        mean=fit.mean(r),
        views=fit.errors(r),
        phase=phase,
        bound=info["at_bound"],
        converged=info["converged"],
    )


def compare(s, experiment, targets, label, shift):
    """Fit original and candidate on train only. Test on both fixed targets."""
    stages = ("fixed", "real", "joint")
    folded = []
    for pair, target in targets:
        held = dict(train=pair, test=target)
        for k, state in (("old", s), ("midline", experiment)):
            trials = fit.train(state, pair, shift)
            held[k] = {}
            for mode in stages:
                model = trials[mode]
                record = read_target(s, target, model)
                if k == "old":
                    prior = [
                        r
                        for r in s["old"]["transfer"][label]["trials"]
                        if tuple(r["train"]) == pair and tuple(r["test"]) == target
                    ]
                    if len(prior) != 1 or not np.allclose(
                        record["views"], prior[0][mode]["test"], atol=0.002, rtol=0
                    ):
                        raise ValueError("Held error changed before comparison")
                record["alternate_mean"] = read_target(experiment, target, model)[
                    "mean"
                ]
                held[k][mode] = record
        folded.append(held)
    agg = {}
    for key in stages:
        rows = [
            [(fold[tag][key][m]) for fold in folded]
            for m in ("mean", "alternate_mean")
            for tag in ("old", "midline")
        ]
        old, new, c, d = map(np.array, rows)
        agg[key] = dict(
            baseline=round(float(old.mean()), 4),
            candidate=round(float(new.mean()), 4),
            improved=int((new < old - 0.0001).sum()),
            worse=int((new > old + 0.0001).sum()),
            delta=round(float((new - old).mean()), 4),
            alternate_delta=round(float((d - c).mean()), 4),
            boundary=sum(1 for f in folded if f["midline"][key]["bound"]),
            converged=sum(1 for f in folded if f["midline"][key]["converged"]),
        )
    return dict(trials=folded, summary=agg)


def recovered_tracks(s):
    """Only add a new row when the full two-limb test passed, with no centre shifts."""
    ref = s["seq"][1][refine.REF]
    accepted = []
    out = []
    old = s["tracks"][1]
    for t, (a, b, frame) in enumerate(
        zip(old, s["refined"][1], s["seq"][1], strict=True)
    ):
        if a["ok"] or not b["ok"]:
            out.append(a)
            continue
        item = refine.base._one(
            ref["lines"],
            refine.base._ridge(ref["score"]),
            frame["score"],
            register=refine.flexible,
        )
        if not item["ok"] or not b["checked"] or b["source"] != "recovered":
            raise ValueError("Missing independent check")
        out.append(
            dict(a, **item)
            | dict(native=[refine.proj.native(x) for x in item["lines"]])
        )
        accepted.append(dict(cycle_p80_px=item["cycle_px"], support=item["support"]))
    return [s["tracks"][0], out], dict(
        n=len(accepted),
        min_support=round(min(x["support"] for x in accepted), 3) if accepted else None,
        max_p80=round(max(x["cycle_p80_px"] for x in accepted), 3)
        if accepted
        else None,
    )


def held_support(s, old, test, shift):
    """Train at the original pair only. Newly available observation held out."""
    models = fit.train(s, old, shift)
    return {k: read_target(s, test, v) for k, v in models.items()}


def run(s):
    from contextlib import nullcontext

    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        limit = nullcontext()
    else:
        limit = threadpool_limits(limits=1)
    with limit:
        targets = fit.repeat_pairs(s["robust"], 7)
        if len(targets) != 5:
            raise ValueError("Incomplete baseline")
        new = dict(s, tracks=s["refined"])
        candidate = {}
        for label, shift in (("shared", False), ("adjusted", True)):
            candidate[label] = compare(s, new, targets, label, shift)
            print(label, candidate[label]["summary"], flush=True)
        tracks, recovery = recovered_tracks(s)
        updated = dict(s, tracks=tracks)
        robust = [
            p
            for p in s["pairs"][0]
            if p in s["consistent"]
            and all(tracks[i][j - 1]["ok"] for i, j in enumerate(p))
        ]
        extra = [p for p in fit.repeat_pairs(robust, 7) if p not in targets]
        eval_new = []
        for a, b in extra:
            eval_new.append(
                dict(
                    train=a,
                    test=b,
                    shared=held_support(updated, a, b, False),
                    adjusted=held_support(updated, a, b, True),
                )
            )
        print("New repeat only", recovery, eval_new, flush=True)
        s.update(test_report=candidate, recovery=recovery, new_eval=eval_new)

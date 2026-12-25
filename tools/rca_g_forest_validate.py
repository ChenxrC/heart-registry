"""Block-held camera validation. The 36-step clock and calibrated display poses are excluded."""

import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_decomp_validate as cv, rca_g_forest_run as run
else:
    import rca_g_decomp_validate as cv
    import rca_g_forest_run as run

graph = run.graph


def predict(ref, roots, modes, fn, test, v, obs, scores):
    keys = [(2 + v, pair[v]) for pair in test]
    if v not in (0, 1) or set(keys) != set(obs) or set(keys) != set(scores):
        raise ValueError("Exposures outside source-only test block")
    signals = [(v, t, obs[a, t]["obs"], scores[a, t]) for a, t in keys]
    problem = run.src.d.Problem(
        ref["M"], modes, fn, [{v: (line, q, 1.0)} for _, _, line, q in signals]
    )
    problem.prior *= 2.0
    problem.vel *= 1.5
    sol = problem.solve("joint")
    if not sol["success"]:
        raise ValueError("Training did not converge")
    rot = problem.evaluate(sol["params"])[2]
    seed = graph.base_tree(ref, sol["points"], rot, roots)
    W = np.eye(len(test))
    layout = graph.Layout(ref, roots)
    groups = graph.traces(layout, seed, problem.p, W, signals)
    raw, _ = graph.TreeFit(layout, seed, problem.p, W, signals, groups).solve()
    tree, _ = graph.TreeFit(
        layout, seed, problem.p, W, signals, groups, guarded=True
    ).solve()
    return {
        name: (np.stack([fn(x) for x in curves]), True)
        for name, curves in [
            ("fixed", [ref["M"]] * len(test)),
            ("seed", seed["M"]),
            ("unguarded", raw["M"]),
            ("tree", tree["M"]),
        ]
    }


def evaluate(root, review_path):
    cine = root / "rca_g_cine_01"
    cams = json.loads((cine / "input/setup.json").read_bytes())["cams"]
    review = json.loads(review_path.read_text(encoding="utf-8-sig"))
    ref, roots = run.reference(root)
    geo = run.load_geometry(root / "rca_route_01")
    with np.load(root / "rca_g_4d_01/modes.npz", allow_pickle=False) as f:
        modes = geo.physical_delta(f["rca"])
    rows = {k: [] for k in ("fixed", "seed", "unguarded", "tree")}
    folds = []
    with np.load(cine / "segments/segments.npz", allow_pickle=False) as z:
        for fold, (train, test) in enumerate(
            [(cv.CORE[:2], cv.CORE[2:]), (cv.CORE[2:], cv.CORE[:2])], 1
        ):
            cv.split(train, test)
            obs, scores = cv.observations(z, train, (0, 1))
            anchor = cv.TrainingOnly(
                ref["M"], modes, cams, obs, scores, cv.marks(review, train)
            ).calibrate(train)
            folds.append(
                dict(
                    train=train,
                    test=test,
                    converged=bool(anchor.stats["calibration"]["converged"]),
                    bound=bool(anchor.stats["at_bound"]),
                )
            )
            predictions = {
                v: predict(
                    ref,
                    roots,
                    modes,
                    anchor.project,
                    test,
                    v,
                    *cv.observations(z, test, (v,)),
                )
                for v in (0, 1)
            }
            cv.score_block(
                predictions,
                test,
                fold,
                cv.observations(z, test, (0, 1))[0],
                cv.marks(review, test),
                rows,
            )
    return dict(
        folds=folds,
        models={
            k: dict(cv.aggregate(r), vs_seed=cv.paired_change(r, rows["seed"]))
            for k, r in rows.items()
        },
        scope="四对已知配对，连续两对重标定，另外两对仅单侧估计，双向及前后块互换。分叉迁移用源侧人工点选最近主干样点后，评价其对侧投影。固定相对时差。此处不验证时钟估计、侧支身份或全时段三维精度。",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "artifacts",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    p.add_argument(
        "--review", type=Path, default=Path.home() / "Downloads/rca_g_fork_review.json"
    )
    args = p.parse_args()
    out = args.artifacts.resolve() / "rca_g_forest_01"
    out.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        result = evaluate(out.parent, args.review)
    run.src.json_out(out / "validation.json", result)
    print(result["folds"])
    for k, row in result["models"].items():
        print(k, row["target_mean_px"], row["fork_mean_px"], row["vs_seed"])

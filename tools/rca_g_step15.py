"""Diagnostic refits for the G sequence at 14.750. No change to the original trajectory."""

import argparse
from pathlib import Path
import json
from threadpoolctl import threadpool_limits
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates

import rca_g_coupled_fit as coupled
import rca_g_coupled_path as alignment
import rca_g_arms_view as viewer

fit = coupled.fit
ARROWS = np.array([[116.0, 209.0], [74.0, 164.5]])
T = 14.75
PAIR = (10, 15)


def arrow_band(line, target):
    """Use the same CTA samples for all refits. Window defined once on the screenshot."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    center = np.argmin(np.linalg.norm(line - target, axis=1))
    return np.abs(s - s[center]) <= 10


def summary(line, obs, band, score):
    q = fit.score(line, obs)
    dense = fit.proj.dense(obs, 0.25)
    pts = line[band]
    distances, idx = cKDTree(dense).query(pts)

    def signal(p):
        return float(np.median(map_coordinates(score, fit.preview(p).T[::-1], order=1)))

    offsets = dense[idx] - pts
    j = len(pts) // 2
    return dict(
        mean=q["mean"],
        p95=q["p95"],
        local=float(np.median(distances)),
        local_delta=np.median(offsets, axis=0).tolist(),
        line=fit.preview(line).round(3).tolist(),
        xa=fit.preview(obs).round(3).tolist(),
        vector=fit.preview(np.stack([pts[j], dense[idx[j]]])).tolist(),
        on_xa=signal(dense[idx]),
        on_model=signal(pts),
    )


def paths(main):
    """Ablate paired correspondence only. Retain endpoints, anchor pairs and step limits."""
    changed = main.copy()
    changed[12:15] = [(8, 13), (9, 14), (9, 15)]
    d = np.diff(changed, axis=0)
    again = np.flatnonzero(d[:, 0] == 0)
    if (
        set(changed) != set(main)
        and set(coupled.CORE) <= set(changed)
        and np.all(d[:, 1] == 1)
        and np.isin(d[:, 0], [0, 1]).all()
        and np.all(np.diff(again) > 1)
    ):
        return changed
    raise ValueError("Unexpected reference DTW path")


def experiments(main):
    yield "original", main, {}
    yield "timing", paths(main), {}
    yield "free_time", main, dict(temporal_weight=0.0)
    yield "solid", main, dict(solid=0.0)
    yield "displacement", main, dict(displacement_weight=0.0)
    # Isolate only the down-weighting on the two ambiguous observations here.
    yield (
        "s3_full",
        main,
        dict(observation_scale=lambda k, v: 1 / 0.7 if k == PAIR and v == 1 else 1.0),
    )
    yield (
        "s2_full",
        main,
        dict(observation_scale=lambda k, v: 2.0 if k[0] == 10 and v == 0 else 1.0),
    )
    yield "boost", main, dict(observation_scale=lambda k, v: 4.0 if k == PAIR else 1.0)
    yield (
        "favor_s3",
        main,
        dict(observation_scale=lambda k, v: 5.0 if k == PAIR and v == 1 else 1.0),
    )
    yield (
        "favor_s2",
        main,
        dict(observation_scale=lambda k, v: 5.0 if k == PAIR and v == 0 else 1.0),
    )


def analyze(root, review):
    source = root / "rca_g_coupled_01"
    out = root / "rca_g_step15_01"
    out.mkdir(exist_ok=True)
    seq = json.loads((source / "sequence.json").read_bytes())
    main = [tuple(row["pair"]) for row in seq["steps"]]
    frames = viewer._source(root / "rca_g_arms_01")[1]["frames"]
    shot = frames[int((T - 1) * 8)]
    assert main[14] == PAIR and (shot["s2"], shot["s3"]) == (9.75, 14.75)
    regions = [
        arrow_band(np.array(shot["p" + str(v + 2)]), target)
        for v, target in enumerate(ARROWS)
    ]
    e = coupled.Study(root, review)
    print("Boundary", e.edge_qc[-1], flush=True)
    if not any(
        i["view"] == 3 and i["frame"] == 15 and i["weight"] == 0.7 and not i["accepted"]
        for i in e.edge_qc
    ):
        raise ValueError("Check S3 edge evidence")
    anchor = e.train(coupled.CORE)

    def record(xy, pair):
        return [
            summary(m, e.segs[j]["obs"], region, e.scores[j])
            for m, j, region in zip(
                xy, [(2, pair[0]), (3, pair[1])], regions, strict=True
            )
        ]

    def scan_xy(xy, pair):
        return [
            fit.score(line, e.segs[v, t]["obs"])["mean"]
            for v, t, line in zip([2, 3], pair, xy)
        ]

    data = dict(experiments={}, steps={}, anchors=coupled.CORE)
    for tag, steps, kwargs in experiments(main):
        e.penalty = kwargs.pop("solid", 0.1)
        sol = alignment.joint(e, anchor, steps, **kwargs)

        def row(t):
            pair = steps[int(np.floor(t + 0.5)) - 1]
            y = sol.at(t)[0]
            xy = sol.project(y)
            return dict(
                pair=pair,
                views=record(xy, pair),
                max_mm=float(np.linalg.norm(y - e.x, axis=1).max()),
            )

        if tag == "original":
            for i, frame in enumerate(frames):
                xy = sol.project(sol.at(1 + i / 8)[0])
                for k in [0, 1]:
                    np.testing.assert_allclose(
                        fit.preview(xy[k]),
                        frame["p" + str(k + 2)],
                        atol=0.001,
                        rtol=0.0,
                    )
            for t in (12, 13, 14, 14.75, 15, 16, 17, 18, 19, 20):
                data["steps"][str(t)] = row(t)
            for t in (14, 14.75, 15, 16):
                print(
                    "STEP",
                    t,
                    [
                        (
                            round(k["mean"], 2),
                            round(k["local"], 2),
                            np.round(k["local_delta"], 1),
                            round(k["on_xa"], 2),
                            round(k["on_model"], 2),
                        )
                        for k in row(t)["views"]
                    ],
                    flush=True,
                )
        z = row(15)
        audit = fit.audit(e.x, np.stack([sol.at(t)[0] for t in [14, 15, 16]]))
        neighbors = [
            scan_xy(sol.project(sol.at(t)[0]), steps[t - 1]) for t in [13, 14, 16, 17]
        ]
        baseline = scan_xy(sol.project(e.x), steps[14])
        a = sol.spline(15)
        z.update(
            bound=sol.stats["at_bound"],
            maxcoef=np.max(np.abs(a[5:])),
            adjacent=neighbors,
            static=baseline,
            audit=audit,
        )
        data["experiments"][tag] = z
        print(
            tag,
            z["pair"],
            "mean/local",
            np.round([[v["mean"], v["local"]] for v in z["views"]], 2).ravel(),
            "max/step/strain",
            np.round([z["max_mm"], audit["max_step_mm"], audit["strain_p95_pct"]], 2),
            "bind",
            z["bound"],
            "others",
            round(np.mean(neighbors), 2),
            flush=True,
        )
        save(out, data)
    return out


def save(out, data):
    path = out / "checks.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda a: np.asarray(a).tolist(),
            separators=(",", ":"),
        ),
        encoding="utf8",
    )
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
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
    with threadpool_limits(limits=1):
        analyze(args.artifacts.resolve(), args.review)

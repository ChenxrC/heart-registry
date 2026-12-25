"""G full-coverage diagnostic. Self-fit only. No CTA volume or new acquisition needed."""

import argparse
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_decomp as d
    from . import rca_g_step15_geometry as geo
    from . import rca_g_arms_view as viewer
else:
    import rca_g_decomp as d
    import rca_g_step15_geometry as geo
    import rca_g_arms_view as viewer

fit = d.fit


def shapley(values):
    """Average marginal reductions of the error over six possible inclusion orders."""
    keys = {frozenset(arr): key for key, arr in d.GROUPS.items()}
    gains = {k: 0.0 for k in d.GROUPS["joint"]}
    for perm in permutations(gains):
        selected = frozenset()
        for k in perm:
            after = selected.union([k])
            gains[k] += (values[keys[selected]] - values[keys[after]]) / 6.0
            selected = after
    np.testing.assert_allclose(
        sum(gains.values()), values["fixed"] - values["joint"], atol=1e-8
    )
    return gains


def aggregate(pairs, errors):
    """One vote per qualified exposure, irrespective of replication by DTW."""
    seen = defaultdict(list)
    joint = []
    for k, row in zip(pairs, errors, strict=True):
        if all(t is not None for t in row):
            joint.append(np.mean(row))
        for v, a in enumerate(row):
            if a is not None:
                seen[v, k[v]].append(a)
    rows = [
        [np.mean(lst) for (v, _), lst in seen.items() if v == side] for side in (0, 1)
    ]
    both = rows[0] + rows[1]
    if not joint or not all(rows):
        raise ValueError("Need at least one qualified pair")
    return dict(
        mean=np.mean(both),
        p95=np.percentile(both, 95),
        s2=np.mean(rows[0]),
        s3=np.mean(rows[1]),
        n_s2=len(rows[0]),
        n_s3=len(rows[1]),
        dual=np.mean(joint),
        n_dual=len(joint),
    )


def read(root):
    # Reuse the exact shared geometry of the archived full-sequence experiment,
    # including its training calibration. The held-view protocol never reads this function.
    archive = viewer._source(root / "rca_g_arms_01")[1]
    frames = archive["frames"][::8]
    ref = geo.load_geometry(root / "rca_route_01")
    x = ref.xyz_mm
    seq = json.loads((root / "rca_g_coupled_01/sequence.json").read_bytes())
    pairs = [tuple(row["pair"]) for row in seq["steps"]]
    assert pairs == [(int(r["s2"]), int(r["s3"])) for r in frames]
    qcs = json.loads((root / "rca_g_cine_01/segments/qc.json").read_bytes())
    previous = x + ref.physical_delta(
        np.asarray([row["delta"] for row in frames]).reshape(len(frames), -1, 3)
    )
    xy = geo.native([[r["p2"], r["p3"]] for r in frames])
    cameras = [geo.projection_matrix(previous, xy[:, v]) for v in range(2)]

    def fn(xyz):
        return np.stack([geo.project(p, xyz) for p in cameras])

    delta = float(np.max(np.abs(np.stack([fn(y) for y in previous]) - xy)))
    if delta > 0.001:
        raise ValueError("Mismatched historical geometry")
    with np.load(root / "rca_g_4d_01/modes.npz", allow_pickle=False) as fields:
        modes = ref.physical_delta(fields["rca"])
    factors = {
        (r["view"], r["frame"]): r["weight"]
        for sol in seq["solvers"]
        for r in sol.get("edge_training", [])
        if r["neighbors"]
    }
    assert factors[3, 15] == 0.7
    counts = [Counter(col) for col in zip(*pairs)]
    cases = []
    cache = {}
    with np.load(root / "rca_g_cine_01/segments/segments.npz", allow_pickle=False) as z:
        for k in pairs:
            row = {}
            for v, t in enumerate(k):
                j = (2 + v, t)
                if j not in cache:
                    qc = qcs[str(2 + v)][str(t)]
                    prefix = f"s{2 + v}_f{t}_"
                    obs = (
                        fit.sample(geo.native(z[prefix + "line"])) if qc["ok"] else None
                    )
                    score = z[prefix + "score"]
                    weight = (
                        factors.get(j, 1.0)
                        if qc["ok"]
                        else 0.08 + 0.34 * min(qc["coverage"], qc["broad_fraction"])
                    )
                    cache[j] = (obs, score, weight / counts[v][t])
                row[v] = cache[j]
            cases.append(row)
    if len(cache) != 63:
        raise ValueError("Incomplete observations")
    return x, modes, fn, previous, pairs, cases, seq, delta


def log_model(name, sol, problem, fn, pairs, cases, report):
    y = sol["points"]
    f = d.GROUPS.get(name, ())
    jump = np.linalg.norm(np.diff(y, axis=0), axis=-1)
    shifts = np.median(jump, axis=1)
    errors = []
    vis = []
    for n, pts in enumerate(y):
        p = fn(pts)
        scores = [
            fit.score(p[v], cases[n][v][0]) if cases[n][v][0] is not None else None
            for v in range(2)
        ]
        px = [None if a is None else a["mean"] for a in scores]
        vis.extend([a["visible"] for a in scores if a is not None])
        errors.append(px)
        report["steps"][n]["models"][name] = dict(
            p=fit.preview(p).round(5),
            px=px,
            phase=sol["phase"][n] if "phase" in f else None,
            shift=sol["shift"][n] if "rigid" in f else None,
            angle=sol["angle"][n] if "rigid" in f else None,
            local=sol["local"][n] if "local" in f else None,
            jump=shifts[n - 1] if n else None,
        )
    s = aggregate(pairs, errors)
    audit = fit.audit(problem.x, y)
    s.update(
        max_jump=np.max(shifts),
        median_jump=np.median(shifts),
        min_visible=np.min(vis),
        audit=audit,
    )
    if name != "old":
        s.update(
            iterations=sol["iterations"],
            success=sol["success"],
            objective=sol["cost"],
            at_limit={
                key: np.flatnonzero(sol["hits"][:, problem.ranges[key]].any(1)) + 1
                for key in f
            },
        )
    report["summary"][name] = s
    print(
        name,
        "avg, p95, dual, jump",
        np.round([s["mean"], s["p95"], s["dual"], s["max_jump"]], 3),
        "15",
        np.round(errors[14], 2),
        "opt",
        s.get("iterations"),
        s.get("success"),
        flush=True,
    )


def json_out(path, report):
    tmp = path.with_suffix(".pending")
    tmp.write_text(
        json.dumps(
            report,
            allow_nan=False,
            ensure_ascii=False,
            default=lambda a: np.asarray(a).tolist(),
            separators=(",", ":"),
        ),
        encoding="utf8",
    )
    tmp.replace(path)


def run(root):
    out = root / "rca_g_decomp_01"
    out.mkdir(exist_ok=True)
    x, modes, fn, previous, pairs, cases, seq, delta = read(root)
    rows = [
        dict(
            pair=k,
            obs=[
                fit.preview(row[v][0]).round(5) if row[v][0] is not None else None
                for v in range(2)
            ],
            models={},
        )
        for k, row in zip(pairs, cases, strict=True)
    ]
    problem = d.Problem(x, modes, fn, cases)
    report = dict(
        steps=rows, summary={}, camera_max_px=delta, local_dof=len(problem.basis)
    )

    def log(name, sol):
        log_model(name, sol, problem, fn, pairs, cases, report)

    log("old", dict(points=previous))
    for row, reference in zip(rows, seq["steps"], strict=True):
        for a, b in zip(row["models"]["old"]["px"], reference["values"], strict=True):
            if a is None:
                assert b["px"] is None
            else:
                np.testing.assert_allclose(a, b["px"], atol=0.001)
    for name in d.GROUPS:
        sol = problem.solve(name)
        if not sol["success"]:
            raise RuntimeError("No convergence: " + name)
        log(name, sol)
    report["contributions"] = shapley(
        {k: v["mean"] for k, v in report["summary"].items()}
    )
    for r in rows:
        for side in (0, 1):
            if r["obs"][side] is not None:
                r["contribution" + str(2 + side)] = shapley(
                    {k: v["px"][side] for k, v in r["models"].items()}
                )
    for s in report["summary"].values():
        assert (s["n_s2"], s["n_s3"], s["n_dual"]) == (10, 17, 14)
    json_out(out / "results.json", report)
    print("Marginal reductions", report["contributions"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "artifacts",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    with threadpool_limits(limits=1):
        run(parser.parse_args().artifacts.resolve())

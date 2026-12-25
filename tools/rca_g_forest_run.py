"""G forest experiment. Read only the existing local, de-identified research products."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_decomp_run as src, rca_g_forest as graph
    from .rca_g_decomp_clock import ClockFit
    from .rca_g_cine_geometry import load_geometry
else:
    import rca_g_decomp_run as src
    import rca_g_forest as graph
    from rca_g_decomp_clock import ClockFit
    from rca_g_cine_geometry import load_geometry


def reference(root):
    """Decode only CTA reference curves, never arm poses or XA projections."""
    geo = load_geometry(root / "rca_route_01")
    html = (root / "rca_g_arms_01/cine.html").read_text(encoding="utf8")
    body, _ = json.JSONDecoder().raw_decode(html, html.index(",data=") + 6)
    ref = {"M": geo.xyz_mm}
    roots = {}
    for b in body["branches"]:
        k, r = b["id"], b["root"]
        p = np.frombuffer(base64.b64decode(b["reference"]), "<f4").reshape(-1, 3)
        ref[k] = geo.physical_delta(p - geo.centers.mean(0))
        np.testing.assert_allclose(ref[k][0], ref["M"][r], atol=0.001)
        ref[k][0] = ref["M"][r]
        roots[k] = r
    return ref, roots


class GuidedClock(ClockFit):
    """A local, bounded time adjustment. No extrapolation to unobserved heartbeats."""

    def guide(self, rows):
        lookup = {row["frame"]: row for row in rows}
        self.targets = np.zeros(len(self.free))
        self.weights = np.zeros(len(self.free))
        self.trusted = []
        for i, j in enumerate(self.free):
            row = lookup[self.keys[j][1]]
            if not row["usable"] or row["s3"] is None:
                continue
            difference = row["s3"] - 1 - self.base[j]
            if abs(difference) > 1.25:
                continue
            self.targets[i] = difference
            self.weights[i] = row["confidence"] / 0.50**2
            self.trusted.append(row["frame"])

    def objective(self, p):
        val, g = super().objective(p)
        if len(p) > self.npar:
            delta = p[self.npar :] - self.targets
            val += 0.5 * np.dot(self.weights, delta**2)
            g[self.npar :] += self.weights * delta
        return val, g


def start(root, xa):
    x, modes, fn, previous, pairs, cases, seq, err = src.read(root)
    pr = src.d.Problem(x, modes, fn, cases)
    speed = xa["motion"]["3"] if "3" in xa["motion"] else xa["motion"][3]
    rapid = np.isin(
        np.arange(1, pr.n), [r["from"] for r in speed["intervals"] if r["fast"]]
    )
    pr.prior *= 2.0
    pr.vel = pr.vel[None, :] * np.where(rapid, 2.7, 1.5)[:, None]
    pr.acc = pr.acc[None, :] * np.where(rapid[1:] | rapid[:-1], 2.7, 1.5)[:, None]
    clock = GuidedClock(pr, pairs, [(12, 19), (13, 20), (14, 21), (15, 22)])
    clock.guide(xa["s2"])
    init, mid = clock.solve()
    p, sol = clock.solve(init)
    z = clock.unpack(p)[0]
    rotation = pr.evaluate(z)[2]
    W = clock.spline(sol["times"] - 1)
    cache = {
        (v, pair[v]): c[v][:2]
        for pair, c in zip(pairs, cases, strict=True)
        for v in (0, 1)
    }
    signals = [(v, t, *cache[v, t]) for v, t in clock.keys]
    ix = np.array(
        [[clock.keys.index((v, t)) for v, t in enumerate(pair)] for pair in pairs]
    )
    times = sol["times"][ix]

    def errors(points):
        return [
            [
                src.fit.score(graph.project(pr.p[v], points[e]), signals[e][2])["mean"]
                if signals[e][2] is not None
                else None
                for v, e in enumerate(row)
            ]
            for row in ix
        ]

    old = [
        [
            src.fit.score(fn(y)[v], c[v][0])["mean"] if c[v][0] is not None else None
            for v in (0, 1)
        ]
        for y, c in zip(previous, cases, strict=True)
    ]
    rows = {
        "old": old,
        "mid": errors(mid["exposures"]),
        "seed": errors(sol["exposures"]),
    }
    meta = dict(
        recovery_px=err,
        guide_s2=clock.trusted,
        delta_s2=sol["delta"][: clock.k2],
        clock_limit=int(np.sum(np.abs(sol["delta"]) > 0.4499)),
        motion_limit=np.flatnonzero(sol["hits"]) + 1,
        shape_pct=57.0 + 12.0 * z[:, 6],
        global_mm=np.linalg.norm(z[:, :3], axis=1),
        local_mm=np.linalg.norm(z[:, 7:], axis=1),
    )
    return (pairs, pr.p, rotation, sol["knots"], signals, ix, times, W, rows, meta)


def mean(values):
    return float(np.mean(values)) if values else None


def summarize(layout, signals, ix, groups, motion, seed, ref, stats, times):
    results = {}
    for k in layout.ids:
        keys = [(e, key) for e, key in groups if key == k]
        views = [[key for key in keys if signals[key[0]][0] == v] for v in (0, 1)]
        sets = {e: set(groups[e, k][0] - layout.index[k].start) for e, _ in keys}
        overlap = [len(sets.get(a, set()) & sets.get(b, set())) for a, b in ix]
        paired_nodes = set().union(
            *(
                sets.get(a, set()) & sets.get(b, set())
                for (a, b), t in zip(ix, times, strict=True)
                if abs(t[0] - t[1]) <= 0.8
            )
        )
        dist = graph.arc(ref[k])
        change = np.linalg.norm(motion[k] - seed[k], axis=-1)
        speed = np.linalg.norm(np.diff(motion[k], axis=0), axis=-1)
        accel = np.linalg.norm(np.diff(motion[k], n=2, axis=0), axis=-1)
        item = dict(
            length_mm=dist[-1],
            nodes=len(dist),
            n=[len(g) for g in views],
            step_mm_p95=np.percentile(speed, 95),
            second_diff_mm_p95=np.percentile(accel, 95),
            n_paired_nodes=len(paired_nodes),
            n_common_steps=sum(n > 0 for n in overlap),
            max_common_nodes=max(overlap),
            n_union_nodes=len(set().union(*sets.values())),
            residual_mm_p95=np.percentile(change, 95),
            seed_qc=src.fit.audit(ref[k], seed[k]),
            qc=src.fit.audit(ref[k], motion[k]),
        )
        for which, table in stats.items():
            item[which] = dict(
                px=mean([table[g]["px"] for g in keys]),
                by_view=[mean([table[g]["px"] for g in view]) for view in views],
            )
        results[k] = item
    return results


def compare_original(root, layout, groups, ix, signals):
    """Score the old displayed arm projections at exactly the frozen samples.

    The ridge search is initialized near the new seed and can favor it. Average
    repeated display instances of a single exposure before aggregating.
    """
    html = (root / "rca_g_arms_01/cine.html").read_text(encoding="utf8")
    body, _ = json.JSONDecoder().raw_decode(html, html.index(",data=") + 6)
    lines = {}
    for arm in body["branches"]:
        for v, p in enumerate(("p2", "p3")):
            raw = np.frombuffer(base64.b64decode(arm[p]), "<f4").reshape(
                281, arm["n"], 2
            )
            lines[arm["id"], v] = src.fit.proj.native(raw[::8])
    result = {}
    for (e, k), (idx, target, n) in groups.items():
        if k == "M":
            continue
        v = signals[e][0]
        sampled = lines[k, v][ix[:, v] == e][:, idx - layout.index[k].start]
        result[e, k] = dict(px=float(np.abs(((sampled - target) * n).sum(2)).mean()))
    return result


def evaluate(root, xa):
    ref, roots = reference(root)
    layout = graph.Layout(ref, roots)
    pairs, P, R, y, signals, ix, times, W, rows, meta = start(root, xa)
    seed = graph.base_tree(ref, y, R, roots)
    groups = graph.traces(layout, seed, P, W, signals)
    print("Time guides", meta["guide_s2"], "observations", len(groups), flush=True)
    unguarded, _ = graph.TreeFit(layout, seed, P, W, signals, groups).solve()
    solver = graph.TreeFit(layout, seed, P, W, signals, groups, guarded=True)
    motion, opt = solver.solve()
    held = {}
    for v in (0, 1):
        train = {
            j: g for j, g in groups.items() if j[1] == "M" or signals[j[0]][0] != v
        }
        predicted, _ = graph.TreeFit(
            layout, seed, P, W, signals, train, guarded=True
        ).solve()
        held.update(
            {
                j: g
                for j, g in solver.metrics(predicted).items()
                if signals[j[0]][0] == v
            }
        )
    stats = {
        "seed": solver.metrics(seed),
        "fit": solver.metrics(motion),
        "withheld": held,
        "unguarded": solver.metrics(unguarded),
    }
    summary = summarize(layout, signals, ix, groups, motion, seed, ref, stats, times)
    old = compare_original(root, layout, groups, ix, signals)
    for k in roots:
        summary[k]["old"] = dict(
            px=mean([j["px"] for (e, name), j in old.items() if name == k])
        )
    sampled = layout.split(solver.exposures(layout.join(motion)))
    projections = [
        {k: graph.project(P[v], line[ix[:, v]]) for k, line in sampled.items()}
        for v in (0, 1)
    ]
    free = solver.exposures(layout.join(unguarded))[:, layout.index["M"]]
    rows["unguarded"] = [
        [
            src.fit.score(graph.project(P[v], free[e]), signals[e][2])["mean"]
            if signals[e][2] is not None
            else None
            for v, e in enumerate(row)
        ]
        for row in ix
    ]
    rows["tree"] = [
        [
            src.fit.score(projections[v]["M"][i], signals[e][2])["mean"]
            if signals[e][2] is not None
            else None
            for v, e in enumerate(row)
        ]
        for i, row in enumerate(ix)
    ]

    def info(i, e, v, k):
        match = stats["fit"].get((e, k))
        indices = (groups[e, k][0] - layout.index[k].start).tolist() if match else []
        px = rows["tree"][i][v] if k == "M" else (match["px"] if match else None)
        return dict(direct=bool(match), px=px, n=len(indices), ix=indices)

    evidence = {
        k: [[info(i, e, v, k) for v, e in enumerate(row)] for i, row in enumerate(ix)]
        for k in layout.ids
    }
    trunk = {k: src.aggregate(pairs, errors) for k, errors in rows.items()}
    print("M", {k: round(t["mean"], 3) for k, t in trunk.items()}, flush=True)
    print("Branches", {k: t["n"] for k, t in summary.items()}, flush=True)
    uniform = json.loads((root / "rca_g_decomp_01/clock_2.json").read_bytes())[
        "models"
    ]["refined"]
    rows["uniform"] = [s["px"] for s in uniform["steps"]]
    trunk["uniform"] = src.aggregate(pairs, rows["uniform"])
    np.testing.assert_allclose(
        trunk["uniform"]["mean"], uniform["summary"]["mean"], atol=0.001
    )
    report = dict(
        clock=meta,
        solve=opt,
        trunk=trunk,
        segments=summary,
        steps=[
            dict(
                pair=pair,
                times=times[i],
                px={k: e[i] for k, e in rows.items()},
                direct={k: [q["n"] for q in a[i]] for k, a in evidence.items()},
            )
            for i, pair in enumerate(pairs)
        ],
    )
    data = dict(
        reference=ref,
        motion=motion,
        roots=roots,
        pairs=pairs,
        times=times,
        p2=projections[0],
        p3=projections[1],
        fast=xa["fast_s3"],
        evidence=evidence,
    )
    return data, report


def render(out, data, report):
    if __package__:
        from . import rca_g_forest_mesh as mesh, rca_g_forest_view as view
    else:
        import rca_g_forest_mesh as mesh
        import rca_g_forest_view as view
    radii = {k: graph.radius(k) for k in data["reference"]}
    data["mesh"] = mesh.build(data["reference"], data["motion"], data["roots"], radii)
    report["surface"] = data["mesh"]["qc"]
    report["radii_mm"] = radii
    src.json_out(out / "summary.json", report)
    view.build(out, data)
    print(
        "Surface",
        report["surface"]["reference"],
        "\nSaved",
        out / "cine.html",
        flush=True,
    )


def run(root):
    out = root / "rca_g_forest_01"
    xa = json.loads((out / "clock.json").read_bytes())
    with threadpool_limits(limits=1):
        data, report = evaluate(root, xa)
        render(out, data, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifacts",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    run(parser.parse_args().artifacts.resolve())

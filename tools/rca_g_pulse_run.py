"""Compare pulse-guided motion, free residuals and a forced four-step replay."""

from pathlib import Path
import argparse
import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_pulse as p, rca_g_pulse_view as view, rca_g_pulse_audit as audit
    from . import rca_g_forest_mesh as mesh
else:
    import rca_g_pulse as p
    import rca_g_pulse_view as view
    import rca_g_pulse_audit as audit
    import rca_g_forest_mesh as mesh


FOCUS = ((2, 4), (3, 6), (2, 7), (3, 10))


def solve(s, periodic=True, boost=True, omit=()):
    kwargs = dict(periodic=periodic, boost=boost, omit=omit)
    trans, ini, _ = p.Correction(s, uniform=True, **kwargs).solve(7)
    delta, z, log = p.Correction(s, **kwargs).solve(8, ini)
    return (
        trans,
        delta,
        dict(
            history=log,
            max_component_mm=float(np.max(np.abs(z))),
            limit_hits=int(np.sum(abs(z) >= 10.999)),
        ),
    )


def compare(s):
    trans, delta, log = solve(s)
    _, soft, _ = solve(s, boost=False)
    _, flat, _ = solve(s, periodic=False)
    # Stress test: copy the mean early correction into subsequent peaks even if
    # their original projection was already close. Only the marked positions count.
    replay = delta.copy()
    replay[np.array([14, 18, 22, 26, 30, 34]) - 1] = (delta[5] + delta[9]) * 0.5
    models = dict(
        previous=s.y,
        shift=s.y + trans,
        normal=s.y + soft,
        flat=s.y + flat,
        pulse=s.y + delta,
        replay=s.y + replay,
    )
    metrics = {k: s.scores(y) for k, y in models.items()}
    old_qc = {}
    for name, y in models.items():
        pred = s.projections(y)
        full = [
            p.fit.score(pred[key], obs)["mean"]
            for key, obs in s.old_obs.items()
            if obs is not None
        ]
        old_qc[name] = dict(
            qualified=len(full),
            mean=float(np.mean(full)),
            p95=float(np.percentile(full, 95)),
            motion=p.fit.audit(s.ref["M"], y),
        )
    # Conditional ablation of newly used observations only. The frozen starting
    # model already saw weak XA signals. This is not an unseen patient or view.
    held = {}
    for key in FOCUS:
        _, result, _ = solve(s, omit=[key])
        held[key] = p.measure(s.projections(s.y + result)[key], s.obs[key])["px"]
    rows = []
    for key, obs in s.obs.items():
        rows.append(
            dict(
                view=int(key[0]),
                frame=int(key[1]),
                kind=obs.kind,
                n=len(obs.ids),
                t=s.clock[s.keys.index(key)],
                leave_increment_out=held.get(key),
                px={k: v[key]["px"] for k, v in metrics.items()},
                hits=metrics["pulse"][key]["hits"],
            )
        )
    check = audit.audit(s.root, s.old, s.projections(s.y + delta))
    report = dict(
        rows=rows,
        original_metric=old_qc,
        optimizer=log,
        gray=check,
        shift_mm=np.linalg.norm(delta, axis=2).max(1),
        mean_mm=np.linalg.norm(delta, axis=2).mean(1),
    )
    print(
        "Gray",
        check["summary"],
        "Original metric",
        [(n, round(v["mean"], 3)) for n, v in old_qc.items()],
        flush=True,
    )
    for row in rows:
        if (
            (row["view"], row["frame"]) in FOCUS
            or row["view"] == 3
            and row["frame"] in (14, 18, 22)
        ):
            print(
                row["view"],
                row["frame"],
                {k: round(v, 2) for k, v in row["px"].items()},
                row["leave_increment_out"],
                flush=True,
            )
    return report, metrics, s.move(delta)


def build(s, metrics, motion):
    def evidence(k, e):
        key = s.keys[e]
        if k != "M" or key not in s.obs:
            return dict(
                direct=False, px=None, n=0, ix=[], kind="none", old_px=None, line=[]
            )
        o = s.obs[key]
        row = metrics["pulse"][key]
        return dict(
            direct=True,
            px=row["px"],
            n=len(o.ids),
            ix=row["ix"],
            kind=o.kind,
            old_px=metrics["previous"][key]["px"],
            line=o.line,
        )

    evidence_rows = {
        k: [[evidence(k, e) for e in pair] for pair in s.index] for k in motion
    }
    surface = mesh.build(s.ref, motion, s.roots, {k: p.graph.radius(k) for k in s.ref})
    sample = {k: p.observe(s.W, y) for k, y in motion.items()}
    proj = [
        {k: p.graph.project(s.P[v], y[s.index[:, v]]) for k, y in sample.items()}
        for v in (0, 1)
    ]
    return dict(
        mesh=surface,
        reference=s.ref,
        motion=motion,
        roots=s.roots,
        pairs=s.pairs,
        times=s.times,
        evidence=evidence_rows,
        p2=proj[0],
        p3=proj[1],
        highlight=[6, 10, 14, 18, 22, 26],
    )


def main(root):
    out = root / "rca_g_pulse_01"
    out.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        s = p.Study(root)
        report, metrics, motion = compare(s)
        data = build(s, metrics, motion)
        report["surface"] = data["mesh"]["qc"]
        print(
            "Mesh",
            report["surface"]["after"],
            report["surface"]["clearance_min_mm"],
            flush=True,
        )
        p.forest.src.json_out(out / "results.json", report)
        view.build(out, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, nargs="?", default=p.ROOT)
    main(parser.parse_args().artifacts.resolve())

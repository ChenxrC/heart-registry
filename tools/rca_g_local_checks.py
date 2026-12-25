"""Additional controls on the same frozen cameras. No masks are persisted."""

import numpy as np
from PIL import Image
from scipy import ndimage
import rca_g_local_eval as ev


def probabilities(s):
    from tools import rca_validation_xa as xa

    if "local_masks" not in s:
        views = []
        for k in (2, 3):
            frames = []
            for i in range(4):
                with Image.open(
                    s["artifacts"] / "rca_g_pose_01" / f"pair_{i}_s{k}.png"
                ) as img:
                    frames.append(np.asarray(img))
            views.append(np.asarray(frames))
        s["local_masks"] = xa.infer(s["artifacts"], views)
    return s["local_masks"]


def mask_metrics(q, score):
    # Keep all CTA support. A point outside the detector never earns a zero.
    step = 388.0 / 240
    xy = (q - 61.5) / step - 0.5
    out = {}
    for cut in (0.24, 0.30, 0.38):
        foreground = score >= cut
        if not foreground.any():
            raise ValueError("No foreground in the preview")
        distance = ndimage.distance_transform_edt(~foreground) * step
        values = ndimage.map_coordinates(
            distance, xy[:, ::-1].T, order=1, cval=30.0
        ).clip(0.0, 30.0)
        confidence = ndimage.map_coordinates(score, xy[:, ::-1].T, order=1, cval=0.0)
        out[round(cut * 100)] = dict(
            mean_px=ev.avg(values),
            sections_px=values.reshape(3, -1).mean(1).round(4).tolist(),
            inside=ev.avg(confidence >= cut),
        )
    return out


def masked(s):
    masks = probabilities(s)
    rows = []
    for ix, k in enumerate(s["manual_pairs"]):
        fn, _ = s["joint_poses"][k]
        for src in (0, 1):
            v = 1 - src
            x, outputs = s["local_cache"][ix, src]
            d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
            positions = (np.arange(600) + 0.5) * d[-1] / 600
            row = {}
            for name, (y, _) in outputs.items():
                sample = np.column_stack([np.interp(positions, d, col) for col in y.T])
                row[name] = mask_metrics(fn(sample)[v], masks[v][ix])
            rows.append(row)
    summary = {}
    for cut in (24, 30, 38):
        summary[cut] = {}
        for m in ev.MODES:
            q = [r[m][cut] for r in rows]
            summary[cut][m] = dict(
                mean_px=ev.avg([a["mean_px"] for a in q]),
                inside=ev.avg([a["inside"] for a in q]),
                sections_px=np.mean([a["sections_px"] for a in q], axis=0)
                .round(4)
                .tolist(),
            )
    return dict(summary=summary, rows=[{m: r[m][30] for m in ev.MODES} for r in rows])


def extra_check(s, ix, pair, src, fn, mode, phase, y, obs):
    measurements = ev.tree.measurements(s, pair)
    target = 1 - src
    x = s["paths"][phase]
    moved = ev.daughters(s["tree_arms"], phase, x, y)
    fork = ev.forks(moved, phase, fn, measurements, src)
    marker = "C6" if ix < 2 else "C12"
    side = [a for a in moved if a["name"] == marker]
    example = None
    if side:
        test = ev.tree.compare(side, fn, measurements, phase)["slots"]["B"]
        example = dict(
            name=marker,
            errors_px=test["root_px"],
            angles_deg=test["angle_deg"],
            passes=test["strict_pass"],
        )
    if ix == 3 and mode == "shift":
        import rca_g_local_visual as vis

        with Image.open(
            s["artifacts"] / "rca_g_pose_01" / f"pair_{ix}_s{target + 2}.png"
        ) as im:
            before = s["local_cache"][ix, src][0]
            pic = vis.render(
                im,
                obs[target],
                fn(before)[target],
                fn(y)[target],
                measurements[0][:, target],
                [fn(a["paths"][phase])[target] for a in side],
            )
            pic.save(s["out"] / f"shift_{ix}_s{target + 2}.png")
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    positions = (np.arange(600) + 0.5) * d[-1] / 600
    sample = np.column_stack([np.interp(positions, d, col) for col in y.T])
    mask = mask_metrics(fn(sample)[target], s["local_masks"][target][ix])[30]
    return dict(forks=fork, example=example, mask_px=mask["mean_px"])


def phase_after_motion(s):
    """Exploratory. Each model selects a phase with its own source fit only."""
    out = []
    for ix, pair in enumerate(s["manual_pairs"]):
        fn, _ = s["joint_poses"][pair]
        obs = s["manual_obs"][pair]
        for v in (0, 1):

            def project(x, view=v, fn=fn):
                return fn(x)[view]

            pts = ev.tree.measurements(s, pair)[0]
            row = {}
            for mode in ev.MODES[1:]:
                trials = {}
                for p in ev.MEASURED:
                    x = s["paths"][p]
                    y, info = ev.fit.fit(x, project, obs[v], mode)
                    error = ev.score(project(y), obs[v])["mean_px"]
                    trials[p] = (error, y, info)
                pick = min(trials, key=lambda p: (trials[p][0], abs(p - 57), p))
                _, warped, info = trials[pick]
                q = ev.evaluate(s["paths"][pick], warped, fn, obs, pts, v, info)
                row[mode] = dict(
                    phase=pick,
                    held_px=q["held_px"],
                    p95_px=q["p95_px"],
                    coverage=q["coverage"],
                    fixed_cross_px=ev.avg(q["fixed_px"]),
                    cross_px=ev.avg(q["cross_px"]),
                    # Held scores are read only after freezing the selection.
                    fixed_phases_px=[
                        ev.score(fn(trials[p][1])[1 - v], obs[1 - v])["mean_px"]
                        for p in ev.MEASURED
                    ],
                    **extra_check(s, ix, pair, v, fn, mode, pick, warped, obs),
                    failed=sum(not a[2]["converged"] for a in trials.values()),
                )
            out.append(row)
    stats = {
        m: dict(
            held_px=ev.avg([r[m]["held_px"] for r in out]),
            p95_px=ev.avg([r[m]["p95_px"] for r in out]),
            coverage=min(r[m]["coverage"] for r in out),
            fixed_phases_px=np.mean([r[m]["fixed_phases_px"] for r in out], axis=0)
            .round(4)
            .tolist(),
            swapped_px=ev.avg(
                [
                    r[m]["fixed_phases_px"][ev.MEASURED.index(out[i ^ 2][m]["phase"])]
                    for i, r in enumerate(out)
                ]
            ),
            primary_unique=sum(r[m]["forks"]["primary"]["unique"] for r in out),
            mask_px=ev.avg([r[m]["mask_px"] for r in out]),
            fixed_cross_px=ev.avg([r[m]["fixed_cross_px"] for r in out]),
            cross_px=ev.avg([r[m]["cross_px"] for r in out]),
            phases=[r[m]["phase"] for r in out],
            failed=sum(r[m]["failed"] for r in out),
        )
        for m in ev.MODES[1:]
    }
    return dict(summary=stats, rows=out)


def run(s):
    masks = masked(s)
    phases = phase_after_motion(s)
    print(
        "Held foreground",
        masks["summary"][30],
        "phase after motion",
        phases["summary"],
        flush=True,
    )
    return dict(mask=masks, phase_after=phases)

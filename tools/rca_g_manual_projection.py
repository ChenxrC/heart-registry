"""Cross-fit the review on untouched XA contours and CTA forks.

Only the training S3 detector offset is changed. Refit the common pose on
the same training images for each model. No CTA branch chosen as homologous.
"""

import importlib
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
import rca_g_manual as manual
import rca_g_manual_controls as controls
import rca_g_transfer as transfer
import rca_e_projection as proj
import rca_e_frozen_eval as frozen
from rca_g_manual_run import save

MODES = ("base", "ridge", "normal")


def mean(vals):
    return round(float(np.mean(vals)), 4)


def folds(keys, blocked):
    if (
        len(keys) != 4
        or len(set(keys)) != 4
        or any(len({t[v] for t in keys}) != 4 for v in (0, 1))
    ):
        raise ValueError("Expected four independent ordered frame slots")
    if blocked:
        return transfer.folds(keys)
    return [(keys[:i] + keys[i + 1 :], [key]) for i, key in enumerate(keys)]


def train(cams, confirmed, obs, paths, keys, mode):
    delta = (
        np.zeros(2)
        if mode == "base"
        else controls.fit_shift(cams, confirmed, keys, mode)
    )
    trial = [cams[0], dict(cams[1], fixed_detector_xy=delta)]
    pooled = [[line for t in keys for line in obs[t][v]] for v in (0, 1)]
    fn, info = proj.fit(paths[57], pooled, trial, [0, 1], False)
    return (
        fn,
        delta,
        dict(
            converged=info["converged"],
            at_bound=info["at_bound"],
            magnitude_px=round(float(np.linalg.norm(delta)), 4),
        ),
    )


def root_check(q, branches, points):
    """Full projected trunk proximity; neither endpoint nor arc assumed known."""
    points = np.asarray(points)  # 2 roots, each measured on 2 images
    distances = np.stack(
        [
            cKDTree(proj.dense(line, 0.65)).query(points[:, v])[0]
            for v, line in enumerate(q)
        ],
        axis=1,
    )
    # Both views must have the very same projected CTA candidate root nearby.
    gates = []
    for pair in points:
        passes = any(np.all(np.linalg.norm(pair - b, axis=1) <= 15.0) for b in branches)
        gates.append(bool(passes))
    return dict(distance_px=distances.round(4).tolist(), candidate_both=gates)


def cross_root(project, curve, points):
    """Identify a sample on one view only, evaluate its paired projection."""
    weights = np.arange(32) / 32.0
    dense = curve[:-1, None] + np.diff(curve, axis=0)[:, None] * weights[None, :, None]
    q = project(np.vstack([dense.reshape(-1, 3), curve[-1:]]))
    pairs = []
    for v in (0, 1):
        ids = cKDTree(q[v]).query(points[:, v])[1]
        distance = np.linalg.norm(q[1 - v][ids] - points[:, 1 - v], axis=1)
        pairs.append(distance)
    return np.stack(pairs, axis=1).round(4).tolist()


def evaluate_fold(s, cams, fn, delta, held):
    curve = s["paths"][57]
    q = frozen._project(fn, curve)
    pts = np.stack([s["confirmed"][held][k] for k in ("A", "B")])
    lines = s["manual_obs"][held]
    measured = [frozen._scores(p, v)[0] for p, v in zip(q, lines, strict=True)]
    if any(c["mean_px"] is None for c in measured):
        raise ValueError("No projected support")
    ep, _ = manual._residual([manual._camera(c) for c in cams], pts, delta)
    branch = [np.stack(fn(b["paths"][57][:1]))[:, 0] for b in s["private"]["branches"]]
    root = root_check(q, branch, pts)
    root["cross_px"] = cross_root(fn, curve, pts)
    return dict(
        frames=held,
        epipolar_px=mean(abs(ep)),
        trunk_px=[c["mean_px"] for c in measured],
        p95_px=[c["p95_px"] for c in measured],
        coverage=[c["in_preview_fraction"] for c in measured],
        roots=root,
    )


def summarize(rows, flags, phase_rows):
    scores = np.array([r["trunk_px"] for r in rows])
    return dict(
        mean_px=mean(scores),
        by_view_px=scores.mean(axis=0).round(4).tolist(),
        mean_frame_p95_px=mean([r["p95_px"] for r in rows]),
        minimum_coverage=min(min(r["coverage"]) for r in rows),
        epipolar_px=mean([r["epipolar_px"] for r in rows]),
        root_to_cta_trunk_px=mean([r["roots"]["distance_px"] for r in rows]),
        cross_root_px=mean([r["roots"]["cross_px"] for r in rows]),
        cross_root_by_slot_px=np.mean(
            [r["roots"]["cross_px"] for r in rows], axis=(0, 2)
        )
        .round(4)
        .tolist(),
        joint_candidate_hits=sum(sum(r["roots"]["candidate_both"]) for r in rows),
        bounds=sum(i["at_bound"] for i in flags),
        failed_solver=sum(not i["converged"] for i in flags),
        phase={
            label: transfer.summarize(items)["joint"]
            for label, items in phase_rows.items()
        },
    )


def render(s, keys, fn, ix):
    # Display the two-fold CTA transfer beside unmodified local XA annotations.
    q = fn(s["paths"][57])
    for v, k in enumerate((2, 3)):
        src = s["out"] / f"manual_{ix}_s{k}.png"
        with Image.open(src) as im:
            img = im.convert("RGB").resize((720, 720))
        draw = ImageDraw.Draw(img)

        def stroke(p, color):
            seg = list(map(tuple, proj.canvas(p)))
            draw.line(seg, fill="#092031", width=7)
            draw.line(seg, fill=color, width=4)

        for line in s["private"]["branches"]:
            stroke(fn(line["paths"][57])[v], "#a8b4ff")
        stroke(q[v], "#52e7ff")
        # Explicit roots are redrawn over the centreline.
        for label, color in [("A", "#47ff92"), ("B", "#ffdc31")]:
            xy = s["confirmed"][keys[ix]][label][v]
            x, y = proj.canvas(xy)
            for width, c in [(8, "#14273a"), (4, color)]:
                draw.ellipse((x - 14, y - 14, x + 14, y + 14), outline=c, width=width)
        img.resize((240, 240), Image.Resampling.LANCZOS).save(
            s["out"] / f"registered_{ix}_s{k}.png"
        )


def group(s, blocked, paint=False):
    keys = s["manual_pairs"]
    cams = [s["cams"][k] for k in (2, 3)]
    result = {}
    for mode in MODES:
        phases = {"original": [], "refined": []}
        rows = []
        flags = []
        for tr, te in folds(keys, blocked):
            fn, delta, quality = train(
                cams, s["confirmed"], s["manual_obs"], s["paths"], tr, mode
            )
            flags.append(quality)
            for t in te:
                rows.append(evaluate_fold(s, cams, fn, delta, t))
                for label, curve in [
                    ("original", s["paths"]),
                    ("refined", s["alternative"]),
                ]:
                    phases[label].append(
                        transfer.score_curve(curve, fn, s["manual_obs"][t])
                    )
                if paint and mode == "ridge":
                    render(s, keys, fn, keys.index(t))
        result[mode] = dict(
            summary=summarize(rows, flags, phases), rows=rows, folds=flags
        )
    return result


def evaluate(s):
    importlib.reload(proj)
    if (
        not s["cta"]["geometry_ok"]
        or not s["comparison"]["geometry"]["edge_check_passed"]
    ):
        raise ValueError("Rejected CTA grid")
    with transfer.limit_threads():
        blocked = group(s, True, True)
        single = group(s, False)
    ref = s["pose_ref"]["relative"]
    actual = [q["trunk_px"] for q in blocked["base"]["rows"]]
    expected = [[p["mean_px"] for p in q["modes"]["shared"]] for q in ref["rows"]]
    deviation = round(float(np.max(abs(np.subtract(actual, expected)))), 5)
    summary = dict(
        schema="rca-g-manual-projection-v1",
        prior_max_delta_px=deviation,
        prior_reproduced=deviation < 0.005,
        blocked=blocked,
        single=single,
        phase=57,
        cta_arm_count=len(s["private"]["branches"]),
    )
    save(s, "projection.json", summary)
    for name, data in [("blocks", blocked), ("single", single)]:
        print(
            name,
            "means",
            [
                (
                    m,
                    v["summary"]["epipolar_px"],
                    v["summary"]["mean_px"],
                    v["summary"]["root_to_cta_trunk_px"],
                    v["summary"]["joint_candidate_hits"],
                )
                for m, v in data.items()
            ],
            "repeat",
            deviation,
            flush=True,
        )

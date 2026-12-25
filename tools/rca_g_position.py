"""Orchestration for a single local G study. No geometry in the persisted report."""

import importlib
import json

import numpy as np
from PIL import Image, ImageDraw
import rca_e_projection as proj
import rca_e_frozen_eval as frozen
import rca_g_pose_fit as pose
import rca_g_pose_bone as bone
import rca_g_transfer as transfer
from rca_g_result import paired

IDS = (2, 3)


def review(s, order):
    for i, pair in enumerate(order):
        for k, t in zip(IDS, pair, strict=True):
            name = f"pair_{i}_s{k}.png"
            arr = s["frames"][k][t - 1]
            if arr.shape != (240, 240) or arr.dtype != np.uint8:
                raise ValueError("Bad image")
            Image.fromarray(arr).save(s["out"] / name)


def compare_phases(s, models, report, observations):
    comparison = {}
    for name, curves in [("original", s["paths"]), ("refined", s["alternative"])]:
        comparison[name] = {}
        for mode in pose.MODES:
            rows = []
            for item in report["rows"]:
                model = models[item["fold"]][mode]
                rows.append(
                    transfer.score_curve(curves, model, observations[item["frames"]])
                )
            summary = transfer.summarize(rows)
            if (
                abs(summary["fixed"]["mean"] - report["summary"][mode]["mean"])
                > 0.00011
            ):
                raise ValueError("Inconsistent held scores")
            comparison[name][mode] = dict(
                summary=summary,
                control=transfer.controls(
                    rows, [len(f["test"]) for f in report["folds"]]
                ),
            )
    return comparison


def draw(s, order, models, report, obs):
    # Screen-space image previews only. Use identical frame and colour scales.
    for ix, item in enumerate(report["rows"]):
        pair = item["frames"]
        if pair != order[ix]:
            raise ValueError("Pair ordering changed")
        for v, (k, t) in enumerate(zip(IDS, pair, strict=True)):
            for mode in pose.MODES if v == 1 else ("shared", "joint"):
                model = models[item["fold"]][mode]
                img = (
                    Image.fromarray(s["frames"][k][t - 1])
                    .convert("RGB")
                    .resize((720, 720))
                )
                d = ImageDraw.Draw(img)

                def line(p, c, w=5):
                    q = list(map(tuple, proj.canvas(p)))
                    d.line(q, fill="#071828", width=w + 2)
                    d.line(q, fill=c, width=w)

                for a in obs[pair][v]:
                    line(a, "#59f7d2", 6)
                line(
                    model(s["paths"][57])[v],
                    "#ffb450" if mode == "shared" else "#e0a2ff",
                )
                img.resize((240, 240), Image.Resampling.LANCZOS).save(
                    s["out"] / f"{mode}_{ix}_s{k}.png"
                )


def evaluate(s):
    _, cams, pairs, obs = paired(s, IDS)
    order = sorted(obs)
    previous = json.loads((s["preview_source"] / "summary.json").read_bytes())
    if order != [tuple(r["frames"]) for r in previous["cross"]["rows"]["reference"]]:
        raise ValueError("XA pairs changed")
    if (
        not s["cta"]["geometry_ok"]
        or not s["comparison"]["geometry"]["edge_check_passed"]
    ):
        raise ValueError("Invalid CTA geometry")
    review(s, order)
    s["evaluated"] = True
    importlib.reload(pose)
    models, report = pose.evaluate(s["paths"], cams, obs)
    if report["status"] != "ok":
        raise ValueError("No comparable cohort")
    before = previous["cross"]["summary"]["reference"]["fixed"]["mean"]
    reproduced = report["summary"]["shared"]["mean"] == before and all(
        s["tracking"][k] == previous["tracking"][str(k)] for k in IDS
    )
    print(
        "Reproduced",
        reproduced,
        "57% means",
        [
            (k, a["mean"], a["shift_disagreement_px"], a["at_bound"])
            for k, a in report["summary"].items()
        ],
        flush=True,
    )
    with transfer.limit_threads():
        phases = compare_phases(s, models, report, obs)
        draw(s, order, models, report, obs)
    s["pose_stats"] = dict(
        schema="rca-g-pose-v1",
        phase=57,
        views=IDS,
        frame_base=1,
        dtw_count=len(pairs),
        supported=len(obs),
        nominal_acute_angle_deg=transfer.separation(cams),
        prior_baseline=before,
        reproduced=reproduced,
        relative=report,
        phase_checks=phases,
        ecg_synchronized=False,
        manual_applied=False,
    )
    s["pose_models"] = models
    print(
        "Phase sensitivity",
        [(k, r["summary"]["joint"]["mean"]) for k, r in phases["refined"].items()],
        flush=True,
    )
    if "bone_job" in s:
        print(
            "Background status",
            s["bone_job"].result()[0]["status"] if s["bone_job"].done() else "running",
            flush=True,
        )


def bone_error(s, obs, fn):
    predicted = fn(s["paths"][57])
    result = []
    for v, q in enumerate(predicted):
        records = [frozen._scores(q, obs[k][v])[0] for k in sorted(obs)]
        valid = [r["mean_px"] for r in records if r["mean_px"] is not None]
        result.append(
            dict(
                count=len(valid),
                visible=records[0]["in_preview_fraction"],
                mean=round(float(np.mean(valid)), 4)
                if len(valid) == len(records)
                else None,
                xa_to_full_px=round(
                    float(np.mean([r["xa_to_full_px"] for r in records])), 4
                ),
            )
        )
    return result


def arc_diagnostic(s, obs):
    from scipy.spatial import cKDTree
    from rca_e_branch_check import arc

    xyz = s["paths"][57]
    position = arc(xyz)
    bins = np.minimum(4, (position / position[-1] * 5).astype(int))
    output = {}
    for mode in ("shared", "joint"):
        output[mode] = []
        for v in (0, 1):
            errors = []
            for row in s["pose_stats"]["relative"]["rows"]:
                pred = s["pose_models"][row["fold"]][mode](xyz)[v]
                if not proj.visible(pred).all():
                    raise ValueError("Truncated CTA projection")
                ref = np.vstack([proj.dense(x, 0.65) for x in obs[row["frames"]][v]])
                err = cKDTree(ref).query(pred)[0]
                errors.append([np.mean(err[bins == j]) for j in range(5)])
            output[mode].append(np.mean(errors, axis=0).round(3).tolist())
    return output


def sensitivity(s, obs):
    from rca_e_branch_check import arc

    xyz = s["paths"][57]
    cam = [s["cams"][k] for k in IDS]

    def cut(p, proximal):
        a = arc(p)
        if len(p) < 6 or a[-1] <= 0:
            raise ValueError("Unusable arc")
        return p[a >= a[-1] * 0.2] if proximal else p[a <= a[-1] * 0.8]

    if any(len(v[0]) != 1 for v in obs.values()):
        raise ValueError("Cannot trim a gapped arc")
    output = {}
    for label, proximal in (("first", True), ("last", False)):
        rows = []
        flags = []
        for fold in s["pose_stats"]["relative"]["folds"]:
            target = [
                [cut(obs[t][0][0], proximal) for t in fold["train"]],
                [line for t in fold["train"] for line in obs[t][1]],
            ]
            fn, info = proj.fit(
                xyz, target, cam, [0, 1], False, view_lines=[cut(xyz, proximal), xyz]
            )
            flags.append(info)
            q = fn(xyz)
            for t in fold["test"]:
                rows.append(
                    [
                        frozen._scores(points, obs[t][v])[0]["mean_px"]
                        for v, points in enumerate(q)
                    ]
                )
        output[label] = dict(
            mean=round(float(np.mean(rows)), 4),
            by_view=np.mean(rows, axis=0).round(4).tolist(),
            at_bound=sum(r["at_bound"] for r in flags),
            unconverged=sum(not r["converged"] for r in flags),
        )
    return output


def publish(s):
    _, _, _, obs = paired(s, IDS)
    result = s["pose_stats"].copy()
    with transfer.limit_threads():
        result["s2_trim_control"] = sensitivity(s, obs)
    print("Trim control", result["s2_trim_control"], flush=True)
    result["arc_ct_to_xa_px"] = arc_diagnostic(s, obs)
    print("CTA arc", result["arc_ct_to_xa_px"], flush=True)
    import rca_g_background_motion as motion

    result["motion"] = importlib.reload(motion).evaluate(
        s, s["pose_models"], result["relative"], obs
    )
    print("Local motion", result["motion"], flush=True)
    background, private = s["bone_job"].result()
    result["background"] = background
    print(
        "Background",
        background["status"],
        background["reason"],
        "passed",
        background["passed"],
        flush=True,
    )
    fns = bone.projectors(s, private)
    result["background_sanity"] = [bone_error(s, obs, fn) for fn in fns]
    result["manual_status"] = "awaiting_review"
    txt = json.dumps(result, allow_nan=False, indent=2)
    (s["out"] / "summary.json").write_text(txt, encoding="utf8")
    print("Summary saved", len(txt), flush=True)


def run(s, cmd, ids):
    if ids:
        raise ValueError("Use fixed G study identifiers")
    if cmd == "position":
        evaluate(s)
    elif cmd == "pose_report":
        publish(s)
    elif cmd == "landmarks":
        import rca_g_manual as manual

        p = s["bone_args"].review
        if p is None or p.stat().st_size > 65536:
            raise ValueError("Expected small G review file")
        payload = json.loads(p.read_text(encoding="utf-8-sig"))
        history = json.loads((s["preview_source"] / "summary.json").read_bytes())
        order = [r["frames"] for r in history["cross"]["rows"]["reference"]]
        result = importlib.reload(manual).report(
            payload, order, [s["cams"][k] for k in IDS]
        )
        (s["out"] / "manual_report.json").write_text(
            json.dumps(result, allow_nan=False, indent=2), encoding="utf8"
        )
        print("Confirmed pairs", result["counts"]["confirmed_frames"], flush=True)
    else:
        raise ValueError("Unknown stage")

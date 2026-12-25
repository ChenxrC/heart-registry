"""Re-trace native cine skeletons and reconstruct with immutable bone-only cameras."""

import argparse
import json
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion import attachment as at
from ctdr_pipeline.heart_mesh_motion import branch_phase as bp
from ctdr_pipeline.heart_mesh_motion import fixed_vessel as fv
from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json

from . import _rca_inputs as local
from .fixed_inputs import Inputs
from .rca_surface import branch_fit


def trace(d):
    j = local.stage("rca_joint")
    cp = d.load(j / "checkpoint.json", local.pin("joint_checkpoint"))
    meta = d.load(j / "report.json", cp["report.json"])
    pins = meta["input_sha256"]
    rows, features, masks = [], [], []
    for n in (1, 2):

        def mask(k):
            path = d.xa / f"series_{n:02}/temporal/temporal_{k}_u8.raw"
            return np.frombuffer(d.read(path, pins[str(path)]), np.uint8).reshape(d.raw[n].shape)

        center, seg = mask("centerlines"), mask("masks")
        masks.append((center, seg))
        seeds = local.integer_keys(local.hint("seeds")[str(n)])
        hints = local.hint("takeoffs")[str(n)]
        tr, obs = {}, {}
        for i, h in seeds.items():
            r = pv.trace_trunk(center[i], seg[i], h)
            tr[i] = r
            obs[i] = bp.observe(r["xy"], center[i], hints[i - 14])
        rows.append(tr)
        features.append(obs)
    return rows, bp.alignment(*features), masks


def corrected(row, offset, reverse):
    return fv.pixels(np.asarray(row) - offset, reverse)


def reconstruct(d, static, traces, phase):
    cams = [CameraData(**static["views"][str(k)]["camera"]) for k in [1, 2]]
    reverse = static["reflect_x"]
    best = phase["best"]
    matches = {}
    for key in ("best", "alternative", "equal_index"):
        r = phase[key]
        times = np.arange(r["first"], r["last"] + 1)
        frames = np.c_[times, times + r["lag"]]
        if any(i not in d.offset[k + 1] for f in frames for k, i in enumerate(f)):
            raise ValueError("Missing background offset")
        full = [
            [corrected(traces[k][i]["xy"], d.offset[k + 1][i], reverse) for k, i in enumerate(pair)]
            for pair in frames
        ]
        curves = [
            [
                corrected(traces[k][i]["smoothed"], d.offset[k + 1][i], reverse)
                for k, i in enumerate(pair)
            ]
            for pair in frames
        ]
        paths, xy, gaps = fv.fit_window(cams, curves)
        metrics, proj, err = fv.summarize(cams, paths, full)
        metrics.update(
            pairs=frames.tolist(),
            mean_gap_mm=float(gaps.mean()),
            p95_gap_mm=float(np.percentile(gaps, 95)),
        )
        print(
            key,
            metrics["mean_px"],
            metrics["p95_px"],
            metrics["mean_gap_mm"],
            np.round(metrics["length_mm"], 1),
            flush=True,
        )
        matches[key] = metrics
        if key == "best":
            native = np.array(
                [
                    [
                        fv.pixels(p, reverse) + d.offset[k + 1][i]
                        for k, (i, p) in enumerate(zip(pair, views))
                    ]
                    for pair, views in zip(frames, proj)
                ]
            )
            fitted = dict(paths=paths, xy=xy, gaps=gaps, pairs=frames, projection=native, err=err)
            if np.any((native < 0) | (native > 511)):
                print("Some reconstruction samples fall outside the field")
    if best["lag"] != -4 or not np.array_equal(fitted["pairs"][:, 0], np.arange(18, 25)):
        raise ValueError("Refit window differs from frozen study")
    return cams, matches, fitted


def branch_observations(d, cams, stereo, reverse, masks):
    result = {}
    for tag, window in local.hint("branches").items():
        rows = {}
        for frame, obs in window.items():
            t = int(frame) - 18
            trace = []
            for k, i in enumerate(stereo["pairs"][t]):
                c, m = masks[k]
                r = pv.trace_trunk(c[i], m[i], obs[k])
                for q in ("xy", "smoothed"):
                    r[q] = corrected(r[q], d.offset[k + 1][i], reverse)
                trace.append(r)
            curve, root, score = branch_fit(cams, stereo["paths"][t], trace)
            scores, uv, err = fv.summarize(cams, curve[None], [[tr["xy"] for tr in trace]])
            native = [
                fv.pixels(v, reverse) + d.offset[k + 1][i]
                for k, (i, v) in enumerate(zip(stereo["pairs"][t], uv[0]))
            ]
            rows[frame] = dict(
                root=root,
                curve=curve.tolist(),
                projection=np.array(native).tolist(),
                score=score,
                p95_px=scores["p95_px"],
                error=err[0].tolist(),
            )
        result[tag] = rows
    return result


def check_marks(d, review, cams, stereo, branches, reverse):
    # Evaluate only after reconstructing. Use the old parser to validate source, choices and bounds.
    from ctdr_pipeline.heart_mesh_motion.reviewed_rca import read_marks

    from . import rca_reviewed as old

    doc = d.load(review, local.pin("review"))
    prior = json.loads(
        d.read(local.stage("rca_attachment") / "attachment.js", local.pin("attachment_js"))[
            len("window.ATTACHMENT=") : -1
        ]
    )["runs"]["fit"]
    oldcam = [CameraData(**c, provenance={}) for c in prior["cameras"]]
    offset = np.array([prior["frames"][str(i)]["offset"] for i in range(18, 25)])
    verified = read_marks(
        doc, old.DIGEST, prior["frames"], oldcam, offset, old.EXTRA_SAME, old.UPSTREAM
    )
    if len(verified) != 3:
        raise ValueError("Missing manual validation points")
    out = []
    for m in verified:
        t = m.frame - 18
        pair = stereo["pairs"][t]
        xy = np.array([corrected(m.xy[k], d.offset[k + 1][i], reverse) for k, i in enumerate(pair)])
        mid, gap = pv.midpoint(*cams, *xy[:, None])
        uv = np.stack([project_lps(mid, c)[0][0] for c in cams])
        idx = branches[m.key][str(m.frame)]["root"]
        root = stereo["projection"][t, :, idx]
        out.append(
            dict(
                branch=m.key,
                s1=m.frame,
                s2=int(pair[1]),
                xy=m.xy.tolist(),
                pred=root.tolist(),
                index=idx,
                ray_gap_mm=float(gap[0]),
                midpoint_px=np.linalg.norm(uv - xy, axis=1).tolist(),
                error_px=np.linalg.norm(m.xy - root, axis=1).tolist(),
                prior_triangulation_px=m.error.tolist(),
            )
        )
    return out


def run(parent, review, output):
    d = Inputs()
    cp = d.load(parent / "checkpoint.json")
    s = d.load(parent / "report.json", cp["report.json"])
    for n in (1, 2):
        if any(
            not np.array_equal(d.offset[n][int(i)], v)
            for i, v in s["views"][str(n)]["bg_shift"].items()
        ):
            raise ValueError("Changed shifts")
    out = reserve_output([parent, review, *d.sources], output)
    write_json(
        out / "frozen.json",
        dict(
            source=parent.name,
            camera_hash=cp["report.json"],
            selection="A/B span correlation only",
            masks="Re-trace frozen temporal skeletons. No manual review used in the reconstruction.",
            limits="Earlier tracing hints remain shared. B is a candidate take-off. Phase not ECG verified.",
            profile=local.PROFILE_SHA,
        ),
    )
    traces, phase, masks = trace(d)
    write_json(out / "phase.json", phase)
    cams, metrics, fit = reconstruct(d, s, traces, phase)
    branches = branch_observations(d, cams, fit, s["reflect_x"], masks)
    surf = at.Surface(d.template["vertices_lps_mm"], d.template["faces"])
    fit["signed_ct_mm"] = np.stack([surf.query(x)[0] for x in fit["paths"]])
    # Save the full reconstruction before reading the manual comparison file.
    np.savez_compressed(out / "paths.npz", **fit)
    write_json(out / "branches.json", branches)
    frozen = [sha256(out / f) for f in ("paths.npz", "branches.json")]
    points = check_marks(d, review, cams, fit, branches, s["reflect_x"])
    assert frozen == [sha256(out / f) for f in ("paths.npz", "branches.json")]
    print(
        "manual",
        np.round([p["error_px"] for p in points], 2),
        "free",
        np.round([p["midpoint_px"] for p in points], 2),
    )
    v = fit["signed_ct_mm"]
    print("signed", np.round(np.percentile(v, [0, 10, 50, 90, 100]), 2), float((v < 0).mean()))
    d.verify()
    write_json(
        out / "report.json",
        dict(
            parent=parent.name,
            static_input_sha=cp["report.json"],
            phase_windows=metrics,
            marks=points,
            mark_mean_px=float(np.mean([p["error_px"] for p in points])),
            inside_static_fraction=float((v < 0).mean()),
            clinical_use=False,
            phase_verified=False,
            geometry_accepted=False,
            patient_true_3d_tre_mm=None,
            inputs={str(f): a for f, a in d.sources.items()},
        ),
    )
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("parent", "review", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.parent, a.review, a.output)

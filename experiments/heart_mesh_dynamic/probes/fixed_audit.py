"""Conditional tests at fixed geometry. No refitting to the hand-reviewed roots."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion import bone_drr_fit as bf
from ctdr_pipeline.heart_mesh_motion import fixed_vessel as fv
from ctdr_pipeline.heart_mesh_motion.conditional_bone_pose import evaluate_records
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json

from .fixed_inputs import Inputs, local
from .fixed_motion import read_stage
from .fixed_rca import corrected, trace
from .fixed_static import oriented_records
from .fixed_synthetic import phantom
from .s2_reanchor import _mask_mesh, load_authorized_image


def levels(d, s):
    rec = oriented_records(d, s["reflect_x"])
    C = {}
    for n in [2, 7]:
        shift = np.array(d.offset[n][21 if n == 2 else 0]) * ([-1, 1] if s["reflect_x"] else [1, 1])
        C[n] = bf.centered(CameraData(**s["views"][str(n)]["camera"]), shift)
    for i in range(5, 13):
        key = f"T{i}"
        if key in d.meshes:
            continue
        path = local.path("depth") / f"vertebrae_masks/vertebrae_{key}.nii.gz"
        d.meshes[key] = _mask_mesh(load_authorized_image(path, sha256(path), d.sources))
    results = {}
    for offset in range(-3, 3):
        hypotheses = deepcopy(rec)
        item = {}
        for n in [2, 7]:
            for i, row in enumerate(hypotheses[n]):
                if row["structure_id"] != "T" + str(8 + i):
                    raise ValueError("Unexpected numbering")
                row["structure_id"] = "T" + str(8 + i + offset)
            ev = evaluate_records(d.meshes, C[n], hypotheses[n])["rows"]
            values = [r["mean_observed_arc_distance_px"] for r in ev]
            item[str(n)] = dict(
                rows=ev,
                r2=values[1],
                outer_mean=None if None in values[::2] else float(np.mean(values[::2])),
            )
            print(n, offset, [round(x, 2) if x is not None else None for x in values], flush=True)
        for a, b in [(2, 7), (7, 2)]:
            item[f"{a}_to_{b}"] = bf.hull_consistency(
                d.meshes, hypotheses[a], C[a], C[b], hypotheses[b]
            )
        results[offset] = item

    def choice(keys):
        scores = {
            o: sum(item[k]["r2"] for k in keys)
            for o, item in results.items()
            if all(item[k]["r2"] is not None for k in keys)
        }
        return min(scores, key=scores.get)

    return dict(hypotheses=results, s2=choice(["2"]), s7=choice(["7"]), shared=choice(["2", "7"]))


def conditional_views(d, s, stereo, traces, variants):
    def measure(camset, reverse, do_folds=False):
        full = []
        smooth = []
        for pair in stereo["pairs"]:
            for row, k in [(full, "xy"), (smooth, "smoothed")]:
                row.append(
                    [
                        corrected(traces[j][i][k], d.offset[j + 1][i], reverse)
                        for j, i in enumerate(pair)
                    ]
                )
        paths, xy, gaps = fv.fit_window(camset, smooth)
        result, _, _ = fv.summarize(camset, paths, full)
        delta = [
            np.linalg.norm(fv.resample(a, 201) - fv.resample(b, 201), axis=1)
            for a, b in zip(paths, stereo["paths"])
        ]
        result.update(
            model_delta_mm=float(np.mean(delta)),
            model_p95_mm=float(np.percentile(delta, 95)),
            ray_gap_mm=float(gaps.mean()),
        )
        if do_folds:
            np.testing.assert_allclose(paths, stereo["paths"], atol=1e-4)
            rows = []
            # The withheld frame is used only in scoring the predictions below.
            for omit in range(1, len(full) - 1):
                train = [o for i, o in enumerate(smooth) if i != omit]
                # Re-fit only the immediate neighbours separately, avoiding an artificial
                # neighbour across the missing time. Each has an independent ray solution.
                adjacent = [fv.correspond(camset, train[j])[1] for j in (omit - 1, omit)]
                estimates = {"interpolated": np.mean(adjacent, axis=0), "previous": adjacent[0]}
                errors = {
                    k: fv.summarize(camset, v[None], [full[omit]])[0] for k, v in estimates.items()
                }
                rows.append(
                    dict(s1=int(stereo["pairs"][omit, 0]), s2=int(stereo["pairs"][omit, 1]), **errors)
                )
            result["folds"] = rows
            result["held_means"] = {
                k: np.mean([r[k]["mean_px"] for r in rows], axis=0).tolist() for k in estimates
            }
        return result

    out = {}
    for name, r in variants.items():
        cams = [CameraData(**r["views"][k]["checks"]["fit"]["camera"]) for k in ("1", "2")]
        try:
            out[name] = measure(cams, r["reflect_x"])
        except ValueError as err:
            out[name] = dict(failed=str(err))
    out["joint"] = measure(
        [CameraData(**s["views"][k]["camera"]) for k in ("1", "2")], s["reflect_x"], True
    )
    for k, v in out.items():
        print(k, v.get("mean_px"), v.get("model_delta_mm"), v.get("held_means"), flush=True)
    return out


def common_window(d, s, traces, windows):
    """Post hoc comparison. Fix the S1 subset and repeat each fit from scratch."""
    cams = [CameraData(**s["views"][k]["camera"]) for k in ("1", "2")]
    indices = sorted(set.intersection(*[{p[0] for p in v["pairs"]} for v in windows.values()]))
    if len(indices) < 3:
        raise ValueError("Need three shared S1 frames")
    estimates = {}
    for name, window in windows.items():
        pairs = [[i, dict(window["pairs"])[i]] for i in indices]

        def get(k):
            return [
                [
                    corrected(traces[a][i][k], d.offset[a + 1][i], s["reflect_x"])
                    for a, i in enumerate(p)
                ]
                for p in pairs
            ]

        path, _, gap = fv.fit_window(cams, get("smoothed"))
        row, _, _ = fv.summarize(cams, path, get("xy"))
        estimates[name] = dict(pairs=pairs, ray_gap_mm=float(gap.mean()), **row)
    return estimates


def run(parent, vessel, other, output):
    d = Inputs()
    s, cal = read_stage(d, parent)
    r, cp = read_stage(d, vessel)
    if r["static_input_sha"] != cal["report.json"]:
        raise ValueError("Calibration mismatch")
    stereo = d.archive(vessel / "paths.npz", cp["paths.npz"])
    variants = {k: read_stage(d, f)[0] for k, f in zip(["direct", "separate"], other, strict=True)}
    traces, _, _ = trace(d)
    levels_data = levels(d, s)
    candidate_data = conditional_views(d, s, stereo, traces, variants)
    common = common_window(d, s, traces, r["phase_windows"])
    print("same S1 frames", {k: v["mean_px"] for k, v in common.items()}, flush=True)
    simulation = phantom(d, s, stereo["paths"])
    d.verify()
    out = reserve_output([parent, vessel, *other, *d.sources], output)
    write_json(
        out / "report.json",
        dict(
            parent=parent.name,
            paths_hash=cp["paths.npz"],
            static_input_sha=cal["report.json"],
            clinical_use=False,
            geometry_accepted=False,
            patient_true_3d_tre_mm=None,
            common_window=common,
            level_sensitivity=levels_data,
            simulation=simulation,
            camera_sensitivity=candidate_data,
            orientation_train={
                k: [r["views"][i]["checks"]["fit"]["train"] for i in ("1", "2", "7")]
                for k, r in variants.items()
            },
            limits=[
                "R2 selects a hypothesis post hoc. R1/R3 are diagnostic only.",
                "Neighbour-only prediction uses fixed calibration and global phase, and the same tracing conventions.",
                "Differences in sampled model coordinates are not true patient errors.",
            ],
            inputs={str(f): a for f, a in d.sources.items()},
        ),
    )
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("parent", "vessel", "direct", "separate", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.parent, a.vessel, [a.direct, a.separate], a.output)

"""Re-estimate S7 relative motion under the fixed cameras, with no joint clock."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion import attachment as at
from ctdr_pipeline.heart_mesh_motion import fixed_vessel as fv
from ctdr_pipeline.heart_mesh_motion import fused_motion as fm
from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion import surface_motion as sm
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json
from ctdr_pipeline.heart_mesh_motion.radial_motion import radial_motion, surface_trial

from .fixed_inputs import Inputs, local
from .rca_side import intersection_arcs


def read_stage(d, folder):
    cp = d.load(folder / "checkpoint.json")
    return d.load(folder / "report.json", cp["report.json"]), cp


def observations(d, pairs):
    rec = d.load(
        local.stage("selected_heart_evidence") / "review_original.json", local.pin("s7_review")
    )["observations"]
    arcs = []
    for i, row in enumerate(rec):
        if (
            i != row["frame_index"]
            or not row["visible_heart_edge_confirmed"]
            or len(row["arcs"]) != 1
            or row["excluded_polygons_xy_px"]
            or row["frame_sha256"] != hashlib.sha256(d.raw[7][i].tobytes()).hexdigest()
        ):
            raise ValueError("S7 arc/frame mismatch")
        arcs.append(np.asarray(row["arcs"][0]["xy_px"]) - d.offset[7][i])
    hint = np.array(local.hint("edge"))
    ys = hint[:, 1]
    edge = np.full((len(pairs), len(ys)), np.nan)
    for t, (i, _) in enumerate(pairs):
        offset = d.offset[1][i]
        q = hint if i == 22 else sm.track_arc(d.raw[1][i], hint, offset)[0]
        for x, y in np.asarray(q).reshape(-1, 2) - offset:
            edge[t, ys == y] = x
    return arcs, ys, edge


def contact_stats(x, v, faces):
    query = at.Surface(v, faces).query
    signed = query(x)[0]
    length, hits = intersection_arcs(x, v, faces)
    bounds = np.r_[0.0, hits, length[-1]]
    mid = (bounds[:-1] + bounds[1:]) / 2
    negative = query(np.column_stack([np.interp(mid, length, a) for a in x.T]))[0] < 0
    if not np.array_equal(negative[np.searchsorted(hits, length)], signed < 0):
        raise ValueError("Crossing/signed distance mismatch")
    return signed, float(np.diff(bounds)[negative].sum()), float(length[-1])


def summarize(series, ref, faces, paths, cam, edge, ys, reverse):
    spline, _ = fm.smooth_spline(series)
    ratio = np.array(
        [sm.mesh_quality(ref, spline(t), faces) for t in np.linspace(0, len(paths) - 1, 49)]
    )
    predicted = np.stack(
        [sm.left_contour(fv.pixels(project_lps(v, cam)[0], reverse), faces, ys) for v in series]
    )
    results = [contact_stats(x, v, faces) for x, v in zip(paths, series, strict=True)]
    signed = np.stack([x[0] for x in results])
    lengths = np.array([x[1:] for x in results])
    y = predicted - edge
    movement = np.linalg.norm(series - series.mean(0), axis=-1)
    metrics = dict(
        area_ratio_49=[float(ratio.min()), float(ratio.max())],
        signed_range_mm=np.percentile(signed, [0, 50, 100]).tolist(),
        fraction_by_length=float(lengths[:, 0].sum() / lengths[:, 1].sum()),
        per_frame_inside_length_fraction=(lengths[:, 0] / lengths[:, 1]).tolist(),
        fraction_by_sample=float((signed < 0).mean()),
        absolute_s1_edge_px=float(np.nanmean(abs(y))),
        relative_s1_edge_px=float(np.nanmean(abs(y - np.nanmean(y, axis=0)))),
        p95_motion_mm=float(np.percentile(movement, 95)),
        max_motion_mm=float(movement.max()),
    )
    return metrics, signed


def run(parent, vessel, output):
    d = Inputs()
    s, cam_pin = read_stage(d, parent)
    r, cp = read_stage(d, vessel)
    if r["static_input_sha"] != cam_pin["report.json"]:
        raise ValueError("Changed calibration")
    stereo = d.archive(vessel / "paths.npz", cp["paths.npz"])
    cams = [CameraData(**s["views"][str(n)]["camera"]) for n in (1, 2, 7)]
    reverse = s["reflect_x"]
    v = d.template["vertices_lps_mm"].astype(float)
    f = d.template["faces"]
    x = stereo["paths"]
    arcs, ys, edge = observations(d, stereo["pairs"])
    samples, stats = radial_motion(v, f, cams[-1], arcs, reverse)
    print("S7", stats, flush=True)
    independent = np.stack(
        [pv.midpoint(*cams[:2], *row)[0] for row in stereo["xy"].transpose(1, 0, 2, 3)]
    )
    ref, series, report = fm.fit_series(
        samples,
        f,
        cams[:2],
        x,
        stereo["xy"],
        511 - edge if reverse else edge,
        ys,
        right=reverse,
        fold_paths=independent,
    )
    np.testing.assert_allclose(v, ref, atol=1e-7, rtol=0)
    print("held", report["internal_frame_means"], flush=True)
    delta = surface_trial(ref, f, cams[0], x, edge, ys, reverse)
    print("heart-only translation", delta, flush=True)
    series["contact"] = series["joint"] + delta
    metrics = {}
    save = dict(faces=f, reference=ref, edge=edge, ys=ys, s7=samples, **series)
    for k, a in series.items():
        metrics[k], save["signed_" + k] = summarize(a, ref, f, x, cams[0], edge, ys, reverse)
        print(
            k,
            metrics[k]["fraction_by_length"],
            metrics[k]["absolute_s1_edge_px"],
            metrics[k]["max_motion_mm"],
            flush=True,
        )
    np.testing.assert_allclose(stereo["signed_ct_mm"], save["signed_static"], atol=0.0001)
    d.verify()
    out = reserve_output([parent, vessel, *d.sources], output)
    np.savez_compressed(out / "surfaces.npz", **save)
    write_json(
        out / "report.json",
        dict(
            parent=parent.name,
            vessel=vessel.name,
            paths_hash=cp["paths.npz"],
            static_input_sha=cam_pin["report.json"],
            clinical_use=False,
            geometry_accepted=False,
            patient_true_3d_tre_mm=None,
            synchronous=False,
            s1_edge_confirmed=False,
            s7=stats,
            motion=report,
            comparisons=metrics,
            contact_translation_mm=delta.tolist(),
            contact_bound_hit=bool((abs(delta) >= 14.99).any()),
            limitations=[
                "S7 in-plane prior, separate clock",
                "S1 edge identity unverified",
                "Conditional motion folds share traces, camera and phase selection",
                "contact shifts the heart only, with a hypothetical +1.5 mm preference; not a corrected patient surface",
            ],
            inputs={str(f): a for f, a in d.sources.items()},
        ),
    )
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("parent", "vessel", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.parent, a.vessel, a.output)

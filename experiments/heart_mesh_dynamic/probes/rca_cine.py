"""Build an offline native-cine, fixed-depth RCA motion and wire viewer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion import branch_phase as bp
from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion import vessel_motion as vm
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    reserve_output,
    sha256,
    write_json,
)

from . import _rca_inputs as local
from . import rca_joint, rca_wire
from .s2_reanchor import XA

BASE = local.stage("rca_wire")
WEB = local.WEB / "rca_cine"
# Analyst hints in native XY, snapped to connected mask-supported skeletons.
# This is a case-specific selection, not verified anatomical correspondence.
SEEDS = {int(k): local.integer_keys(v) for k, v in local.hint("seeds").items()} if local.PROFILE else {}


# Approximate A takeoff on native frames 14 onwards. Keep hints separate
# from the reconstruction seeds and mark weak graph support explicitly.
A = local.integer_keys(local.hint("takeoffs")) if local.PROFILE else {}


def prepare_interpolation(frames, cam, radii):
    """Export per-frame derivatives and check the same Hermite spans as the viewer."""
    indices = sorted(frames)
    paths = np.asarray([frames[i]["path"] for i in indices])
    spline = vm.motion_spline(indices, paths, cam)
    velocity = spline.derivative()(indices)
    velocity[[0, -1]] = 0
    for i, slope in zip(indices, velocity):
        frames[i]["tangent"] = slope.tolist()

    # Test 15 internal states per interval, including all 1/8-frame samples.
    depth = project_lps(paths[0], cam)[1]
    worst = 0.0
    for i in indices[:-1]:
        a, b = (np.asarray(frames[j]["projection"]) for j in (i, i + 1))
        low, high = np.minimum(a, b), np.maximum(a, b)
        for path in spline(i + np.arange(1, 16) / 16):
            uv, z = project_lps(path, cam)
            if (
                np.any(uv < low - 1e-6)
                or np.any(uv > high + 1e-6)
                or not np.allclose(z, depth, rtol=0, atol=1e-6)
            ):
                raise ValueError("Interpolated point outside detector bounds or depth constraint")
            checks = rca_wire.verify_tube(path, radii)
            worst = max(worst, checks["max_curvature_radius_product"])

    def max_step(samples):
        return float(np.linalg.norm(np.diff(samples, axis=0), axis=2).max())

    steps = (len(indices) - 1) * 8
    return dict(
        checked_intermediate_states=15 * (len(indices) - 1),
        max_curvature_radius_product=worst,
        max_native_step_model_mm=max_step(paths),
        max_eighth_frame_step_model_mm=max_step(
            spline(np.linspace(indices[0], indices[-1], steps + 1))
        ),
    )


def build_series(view, points, radii, frozen, read):
    series = view["series"]
    ref = view["frame"]
    cam = CameraData(**view["camera"])
    folder = XA / f"series_{series:02}"

    def asset(name):
        path = folder / name
        return read(path, frozen[str(path)])

    source = json.loads(asset("series_manifest.json"))["source_record"]
    count = source["frame_count"]
    dt = source["frame_time_ms"]
    if (
        source["series_number"] != series
        or source["has_ecg"]
        or cam.geometry_accepted
        or (source["rows"], source["columns"]) != (512, 512)
        or not np.isfinite(dt)
        or dt <= 0
    ):
        raise ValueError("Unexpected native cine or geometry")
    shape = count, 512, 512
    raw = asset("cine_u8.raw")
    pixels = np.frombuffer(raw, np.uint8).reshape(shape)
    center = np.frombuffer(asset("temporal/temporal_centerlines_u8.raw"), np.uint8).reshape(shape)
    mask = np.frombuffer(asset("temporal/temporal_masks_u8.raw"), np.uint8).reshape(shape)
    flags = list(
        csv.DictReader(read(folder / "temporal/temporal_quality.csv").decode("utf-8-sig").splitlines())
    )
    if [int(row["frame_index"]) for row in flags] != list(range(count)):
        raise ValueError("Frame quality index mismatch")
    seeds = SEEDS[series]
    indices = sorted(seeds)
    if (
        indices != list(range(min(indices), max(indices) + 1))
        or min(indices) < 0
        or max(indices) >= count
        or ref not in seeds
    ):
        raise ValueError("Expected one contiguous native window containing reference")
    traces = {i: pv.trace_trunk(center[i], mask[i], seeds[i]) for i in indices}
    if not np.array_equal(traces[ref]["xy"], view["trace"]):
        raise ValueError("Reference trace changed")

    frames = {}
    observations = {}
    rows = []
    for i, trace in traces.items():
        observations[i] = bp.observe(trace["xy"], center[i], A[series][i - 14])
        path, projected = vm.lift_motion(points, cam, traces[ref], trace)
        quality = rca_wire.verify_tube(path, radii)
        fit = vm.fit_metrics(projected, trace)
        static = vm.fit_metrics(np.asarray(view["projection"]), trace)
        if (
            fit["max_reverse_progress_px"] > 4
            or fit["p95_px"] > 8
            or (i == ref and not np.array_equal(points, path))
        ):
            raise ValueError(f"Failed display fit S{series} frame {i}")
        arc = pv.arclength(path)
        frames[i] = dict(
            path=path.tolist(),
            arc=arc.tolist(),
            projection=projected.tolist(),
            trace=trace["xy"].tolist(),
            mean=fit["mean_px"],
            review=flags[i]["quality_flag"] == "review",
        )
        rows.append(
            dict(
                index=i,
                time_ms=i * dt,
                quality_flag=flags[i]["quality_flag"],
                frame_sha256=hashlib.sha256(pixels[i].tobytes()).hexdigest(),
                seeds_xy=seeds[i],
                model_length_mm=float(arc[-1]),
                display_checks=quality,
                fit=fit,
                static=static,
            )
        )
    stats = {
        key + "_mean_px": float(np.mean([row[key]["mean_px"] for row in rows]))
        for key in ("fit", "static")
    }
    info = dict(
        series=series, reference=ref, count=count, dt=dt, first=min(indices), last=max(indices), **stats
    )
    interpolation = prepare_interpolation(frames, cam, radii)
    print(info, interpolation)
    return (
        dict(**info, frames=frames, raw=rca_wire.b64(raw)),
        dict(
            **info,
            frames=rows,
            interpolation=interpolation,
            raw_only=sorted(set(range(count)) - set(seeds)),
        ),
        observations,
        center,
    )


def run(dest):
    local.require_profile()
    sources = {}

    def read(path, expected=None):
        raw, sources[path] = read_bytes_snapshot(path, expected_sha256=expected)
        return raw

    checkpoint = json.loads(read(BASE / "checkpoint.json"))
    base = json.loads(read(BASE / "report.json", checkpoint["report.json"]))
    if (
        base["phase_sync_verified"]
        or base["geometry_accepted"]
        or [(v["series"], v["frame"]) for v in base["views"]] != [(1, 17), (2, 21)]
    ):
        raise ValueError("Expected provisional S1/S2 reference")
    points = np.asarray(base["centreline_lps_mm"])
    radii = np.asarray(base["radius_display_mm"])
    page = {
        name: read(BASE / name, checkpoint[name])
        for name in ("data.js", "three-local.js", "THREE_LICENSE.txt")
    }
    page.update(
        {
            name: read(WEB / name)
            for name in ("app.js", "motion.js", "phase-view.js", "style.css", "index.html")
        }
    )
    for module in (
        __file__,
        rca_joint.__file__,
        rca_joint.jc.__file__,
        bp.__file__,
        vm.__file__,
        pv.__file__,
        rca_wire.__file__,
        Path(vm.__file__).with_name("geometry.py"),
    ):
        read(Path(module))
    payload, reports, landmarks, centers = zip(
        *(build_series(view, points, radii, base["input_sha256"], read) for view in base["views"])
    )
    gate = json.loads(read(XA / "cardiac_phase/phase_alignment.json"))["groups"]["rca"]
    if not np.isclose(payload[0]["dt"], payload[1]["dt"]):
        raise ValueError("Frame intervals differ")
    phase = bp.alignment(*landmarks)
    phase["upstream_status"] = gate["status"]
    if not phase["alternative"] or not phase["equal_index"]:
        raise ValueError("This comparison requires a second candidate and same-index baseline")
    joint, joint_report = rca_joint.reconstruct(phase, payload, base, centers)
    print(
        "Native phase windows:", [(r["lag"], r["count"], round(r["r"], 3)) for r in phase["candidates"]]
    )
    report = dict(
        research_only=True,
        clinical_use=False,
        geometry_accepted=False,
        phase_sync_verified=False,
        independent_accuracy=False,
        patient_true_3d_tre_mm=None,
        reference=BASE.name,
        frame_index_base=0,
        series=reports,
        phase_comparison=phase,
        joint_report="joint.json",
        method="Single-view fixed depth and two-view regularized joint motion. Static CT.",
        interpolation="Single-view detector PCHIP or joint Hermite. Zero endpoint velocities. Reflection is playback only. Paired raw frames remain integer samples.",
        limits="Independent XA runs. No verified out-of-plane motion, physical wire or anatomical validation. Residuals use only native fitting traces.",
        input_sha256={str(k): x for k, x in sources.items()},
    )
    assert_unchanged(sources)
    output = reserve_output([BASE, XA], dest)
    for name, content in page.items():
        (output / name).write_bytes(content)
    (output / "cine.js").write_text(
        "window.CINE=" + json.dumps(payload, allow_nan=False, separators=(",", ":")) + ";",
        encoding="utf8",
    )
    (output / "phase.js").write_text(
        "window.PHASE=" + json.dumps(phase, allow_nan=False, separators=(",", ":")) + ";",
        encoding="utf8",
    )
    (output / "joint.js").write_text(
        "window.JOINT=" + json.dumps(joint, allow_nan=False, separators=(",", ":")) + ";",
        encoding="utf8",
    )
    write_json(output / "joint.json", joint_report)
    write_json(output / "phase.json", phase)
    write_json(output / "report.json", report)
    assert_unchanged(sources)
    write_json(output / "checkpoint.json", {p.name: sha256(p) for p in output.iterdir()})
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)

"""Build the offline RCA trunk and kinematic wire demo from verified local assets."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ctdr_pipeline.heart_mesh_motion import paired_vessel as pv
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import load_camera, project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    reserve_output,
    sha256,
    write_json,
)

# Approximate correspondences picked from native XA overlays by the analyst,
# not independently identified anatomy. Use the branch connecting these points.
from . import _rca_inputs as local
from .s2_axes import axis_camera
from .s2_reanchor import XA

ANCHORS = local.hint("anchors") if local.PROFILE else []
BASE = local.stage("s2_axes")
WEB = local.WEB / "rca_wire"
VENDOR = local.path("vendor") if local.PROFILE else XA / "viewer/vendor"


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


def verify_tube(p, r):
    s = pv.arclength(p)
    tangent = np.gradient(p, axis=0)
    curvature = (
        np.linalg.norm(np.cross(tangent, np.gradient(tangent, axis=0)), axis=1)
        / np.linalg.norm(tangent, axis=1) ** 3
    )
    pairs = cKDTree(p).query_pairs(2 * r.max(), output_type="ndarray")
    a, b = pairs.T
    overlaps = (np.abs(s[a] - s[b]) > 4 * r.max()) & (np.linalg.norm(p[a] - p[b], axis=1) < r[a] + r[b])
    if (
        not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or np.any(np.diff(s) <= 0)
        or r.min() <= 0.44
        or np.max(curvature * r) >= 0.9
        or overlaps.any()
    ):
        raise ValueError("Degenerate, folded or overlapping display path")
    return dict(
        min_lumen_radius_mm=float(r.min()),
        wire_radius_mm=0.29,
        tip_radius_mm=0.44,
        max_curvature_radius_product=float(np.max(curvature * r)),
        remote_overlap_pairs=int(overlaps.sum()),
    )


def run(dest):
    local.require_profile()
    sources = {}

    def read(path, expected=None):
        raw, sources[path] = read_bytes_snapshot(path, expected_sha256=expected)
        return raw

    audit = json.loads(read(local.path("preflight")))
    cp = json.loads(read(BASE / "checkpoint.json"))
    trial = json.loads(read(BASE / "report.json", cp["report.json"]))
    camera2 = CameraData(**trial["trials"]["both_flip"]["camera"])
    if (
        audit["case_id"] != local.CASE
        or camera2.geometry_accepted
        or trial["axes"]["both_flip"] != [1, -1]
    ):
        raise ValueError("Expected provisional two-sign S2 camera")
    mesh_path = local.stage("selected_heart_edges_s7") / "mesh_reference.npz"
    with np.load(BytesIO(read(mesh_path, trial["input_sha256"][str(mesh_path)]))) as mesh:
        v, f = mesh["vertices_lps_mm"], mesh["faces"]
    views = []
    traces = []
    cameras = []
    for number, frame, lm in ANCHORS:
        name = f"series_{number:02}"
        folder = XA / name

        def asset(filename):
            return read(folder / filename, audit["assets"][f"all_series/{name}/{filename}"]["sha256"])

        src = json.loads(asset("series_manifest.json"))["source_record"]
        if (
            src["series_number"] != number
            or (src["rows"], src["columns"]) != (512, 512)
            or audit["source_links"][name]["status"] != "verified"
        ):
            raise ValueError("Series/geometry mismatch")
        shape = (src["frame_count"], 512, 512)
        pixels = np.frombuffer(asset("cine_u8.raw"), np.uint8).reshape(shape)[frame]
        png = read(folder / f"frames/frame_{frame:04}.png")
        if not np.array_equal(np.array(Image.open(BytesIO(png))), pixels):
            raise ValueError("Native frame differs from frozen cine")
        center = np.frombuffer(asset("temporal/temporal_centerlines_u8.raw"), np.uint8).reshape(shape)[
            frame
        ]
        mask = np.frombuffer(read(folder / "temporal/temporal_masks_u8.raw"), np.uint8).reshape(shape)[
            frame
        ]
        trace = pv.trace_trunk(center, mask, lm)
        traces.append(trace)
        calfile = f"{name}_calibration.json"
        cal = json.loads(asset(calfile))["calibration"]
        if number == 1:
            nominal = load_camera(
                folder / calfile, image_hw=(512, 512), expected_sha256=sources[folder / calfile]
            )
            cameras.append(axis_camera(nominal, cal, 1, -1))
        else:
            cameras.append(camera2)
        views.append(
            dict(
                series=number,
                frame=frame,
                image="data:image/png;base64," + b64(png),
                angles=[src["primary_angle_deg"], src["secondary_angle_deg"]],
                trace=trace["xy"].tolist(),
                anchor_indices=trace["anchor_indices"],
            )
        )
    sensitivity = pv.reconstruct(cameras, traces, v)
    fit = sensitivity[0]
    points, r = fit["points"], fit["radius"]
    quality = verify_tube(points, r)
    models = [fit["cam1"], camera2]
    for view, cam, metrics in zip(views, models, fit["metrics"]):
        uv, z = project_lps(points, cam)
        if (
            not np.all((uv > 0) & (uv < 511))
            or metrics["max_reverse_progress_px"] > 4
            or np.max(z) >= (cam.detector_center_lps_mm - cam.source_lps_mm) @ cam.n_lps
        ):
            raise ValueError("Path outside view, behind detector or reversing")
        view.update(projection=uv.tolist(), camera=cam.to_dict(), metrics=metrics)
    cases = []
    for item in sensitivity:
        cases.append(
            dict(
                central_plane_mm=item["depth"],
                metrics=item["metrics"],
                solver=item["solver"],
                ct_vertex_distance_median_mm=item["ct_vertex_distance_median_mm"],
                initial_ray_gap_mean_mm=item["initial_ray_gap_mean_mm"],
                relative_shift_mm=float(np.linalg.norm(item["points"] - points, axis=1).mean()),
                points=item["points"].tolist(),
                camera1=item["cam1"].to_dict(),
            )
        )
    abscissa = pv.arclength(points)
    payload = dict(
        path=points.tolist(),
        radii=r.tolist(),
        arc=abscissa.tolist(),
        views=views,
        alternatives=cases[1:],
        quality=quality,
    )
    codepaths = [
        Path(__file__),
        Path(pv.__file__),
        Path(__file__).with_name("s2_axes.py"),
        local.ROOT / "build_ct_dr_3d_viewer.py",
        local.ROOT / "ctdr_pipeline/heart_mesh_motion/geometry.py",
    ]
    for path in codepaths:
        read(path)
    libraries = {
        name: b64(read(VENDOR / filename))
        for name, filename in [
            ("core", "three.core.min.js"),
            ("three", "three.module.min.js"),
            ("controls", "addons/controls/OrbitControls.js"),
        ]
    }
    page = {name: read(WEB / name) for name in ("index.html", "app.js", "style.css")}
    license_text = read(VENDOR / "THREE_LICENSE.txt")
    assert_unchanged(sources)
    output = reserve_output([local.stage("selected_heart_edges_s7"), BASE, XA], dest)
    for name, content in page.items():
        (output / name).write_bytes(content)
    (output / "THREE_LICENSE.txt").write_bytes(license_text)
    (output / "three-local.js").write_text(
        "window.LOCAL_3D=" + json.dumps(libraries) + ";", encoding="utf8"
    )
    heart = dict(vertices=b64(v.astype("<f4").tobytes()), faces=b64(f.astype("<u4").tobytes()))
    (output / "data.js").write_text(
        "window.RCA="
        + json.dumps(dict(**payload, heart=heart), allow_nan=False, separators=(",", ":"))
        + ";",
        encoding="utf8",
    )
    report = dict(
        research_only=True,
        clinical_use=False,
        phase_sync_verified=False,
        independent_accuracy=False,
        geometry_accepted=False,
        patient_true_3d_tre_mm=None,
        scope="One provisional RCA trunk. Kinematic simulation, no live wire or contact mechanics.",
        angle_hypothesis="S2 both_flip and S1 (+,-) with estimated in-plane shift",
        depth_policy="2 mm grid 750..900 mm, truncated squared distance to CT surface vertices, +/-20 sensitivity",
        landmarks=ANCHORS,
        length_model_mm=float(abscissa[-1]),
        quality=quality,
        camera_axis_angle_deg=float(
            np.rad2deg(np.arccos(np.clip(models[0].n_lps @ camera2.n_lps, -1, 1)))
        ),
        centreline_lps_mm=points.tolist(),
        radius_display_mm=r.tolist(),
        views=[{k: x for k, x in row.items() if k != "image"} for row in views],
        sensitivity=cases,
        input_sha256={str(k): x for k, x in sources.items()},
    )
    write_json(output / "report.json", report)
    assert_unchanged(sources)
    write_json(output / "checkpoint.json", {p.name: sha256(p) for p in output.iterdir()})
    print(output, report["length_model_mm"], quality, fit["metrics"], fit["solver"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)

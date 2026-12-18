"""Static S7/S2 research probe. Quantitative outputs never change the source cameras."""

import argparse
import json
from hashlib import sha256 as digest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from ctdr_pipeline.heart_mesh_motion import multiview_static as mv
from ctdr_pipeline.heart_mesh_motion.bone_local_match import (
    boundary_support,
    build_edge_field,
)
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import load_camera
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    read_json_snapshot,
    reserve_output,
    sha256,
    write_json,
)
from ctdr_pipeline.heart_mesh_motion.provisional_edge_fit import sample_observation
from ctdr_pipeline.heart_mesh_motion.reference_raster import render_hard
from ctdr_pipeline.heart_mesh_motion.reviewed_static_pose import (
    model_edge,
    sample_curve,
)

from . import _rca_inputs as local
from .s2_axes import vessel_check
from .s2_reanchor import DEPTH, XA, _mask_mesh, load_authorized_image


def reviewed_points(doc, frame_hash):
    if (
        doc.get("schema") != "s2_open_arcs_v1"
        or doc.get("run") != "series_02"
        or doc.get("frame") != 21
        or doc.get("sha256") != frame_hash
        or doc.get("size") != [512, 512]
        or doc.get("confirmed_visible") is not True
        or doc.get("geometry_accepted") is not False
        or not isinstance(doc.get("arcs"), list)
        or not 1 <= len(doc["arcs"]) <= 64
    ):
        raise ValueError("Expected visible arcs on original S2 frame 21")
    samples = []
    for arc in doc["arcs"]:
        p = np.asarray(arc)
        if (
            p.ndim != 2
            or p.shape[1] != 2
            or p.dtype.kind not in "ifu"
            or not 2 <= len(p) <= 2048
            or not np.isfinite(p).all()
            or np.any(p <= 0)
            or np.any(p >= 511)
        ):
            raise ValueError("Invalid or cropped arc")
        samples.append(sample_curve(p)[::2])
    return np.vstack(samples)


def frame_screen(i, frame, points):
    field = build_edge_field(ndimage.gaussian_filter(frame.astype(float), 2), frame > 0)
    rows = []
    for dx in (-24, -12, 0, 12, 24):
        affine = np.eye(3)
        affine[0, 2] = dx
        score = boundary_support(points, affine, field, radius_px=8, sigma_px=3)
        rows.append(dict(dx=dx, **score))
    return dict(
        series=i,
        frame=0,
        probe_xy=points,
        profiles=rows,
        scope="Analyst-selected approximate image curve, edge contrast only. No label or 3D fit.",
    )


def run(parent, dest, review_file=None):
    local.require_profile()
    cp, d = read_json_snapshot(parent / "checkpoint.json")
    trial, t = read_json_snapshot(parent / "report.json", expected_sha256=cp["report.json"])
    snapshots = {Path(k): v for k, v in trial["input_sha256"].items()}
    snapshots.update({parent / "checkpoint.json": d, parent / "report.json": t})
    template = Path(__file__).with_name("s7_s2_review.html")
    for p in [Path(__file__), Path(mv.__file__), template]:
        snapshots[p] = sha256(p)
    assert_unchanged(snapshots)
    source = next(
        k for k in snapshots if k.name == "report.json" and k.parent.name.startswith("s2_reanchor_")
    )
    regions = read_json_snapshot(source, expected_sha256=snapshots[source])[0]["hypotheses"]["T9"]
    previous = local.stage("s7_provisional_motion") / "checkpoint.json"
    authority = read_json_snapshot(previous, expected_sha256=snapshots[previous])[0]["input_sha256"]
    selection = local.stage("selected_heart_edges_s7")

    def get(path):
        obj, snapshots[path] = read_json_snapshot(path, expected_sha256=authority[str(path)])
        return obj

    camera7 = CameraData(**get(selection / "selected_camera_unaccepted.json"))
    s7 = get(local.stage("selected_heart_evidence") / "review_original.json")
    if s7["selected_camera_sha256"] != snapshots[selection / "selected_camera_unaccepted.json"]:
        raise ValueError("S7 camera mismatch")
    observations = sorted(s7["observations"], key=lambda o: o["frame_index"])
    if [o["frame_index"] for o in observations] != list(range(7)):
        raise ValueError("Wrong S7 series")
    samples7 = np.vstack([sample_observation(o, (512, 512)) for o in observations])
    with np.load(
        BytesIO(
            read_bytes_snapshot(
                selection / "mesh_reference.npz",
                expected_sha256=snapshots[selection / "mesh_reference.npz"],
            )[0]
        )
    ) as mesh:
        v, faces = mesh["vertices_lps_mm"].astype(float), mesh["faces"]

    def render(cam, delta=0):
        return render_hard(v + delta, faces, cam, image_hw=(512, 512))

    frame_hashes = {}
    frames = {}
    png_files = {}
    groups = {1: [0, 3, 20], 2: [0, 2, 10, 21, 30], 6: [0, 4, 12, 21], 7: list(range(7))}
    for i, indices in groups.items():
        folder = XA / f"series_{i:02}"
        path = folder / "cine_u8.raw"
        raw, snapshots[path] = read_bytes_snapshot(
            path, expected_sha256=snapshots.get(path, authority.get(str(path)))
        )
        cine = np.frombuffer(raw, np.uint8).reshape(-1, 512, 512)
        for j in indices:
            path = folder / f"frames/frame_{j:04}.png"
            data, snapshots[path] = read_bytes_snapshot(path)
            with Image.open(BytesIO(data)) as png:
                image = np.array(png)
            if not np.array_equal(image, cine[j]):
                raise ValueError("Native PNG mismatch")
            png_files[f"series_{i:02}_frame_{j:04}.png"] = data
            frames[i, j] = image
            frame_hashes[f"{i}-{j}"] = digest(image.tobytes()).hexdigest()
    if any(o["frame_sha256"] != frame_hashes[f"7-{j}"] for j, o in enumerate(observations)):
        raise ValueError("S7 annotation frame mismatch")
    cam_path = XA / "series_06/series_06_calibration.json"
    snapshots[cam_path] = sha256(cam_path)
    camera6 = load_camera(cam_path, image_hw=(512, 512), expected_sha256=snapshots[cam_path])
    path = XA / "series_02/temporal/temporal_centerlines_u8.raw"
    center = np.frombuffer(
        read_bytes_snapshot(path, expected_sha256=snapshots[path])[0], np.uint8
    ).reshape(-1, 512, 512)[21]
    path = XA / "series_02/temporal/temporal_masks_u8.raw"
    raw, snapshots[path] = read_bytes_snapshot(path)
    vessels = np.frombuffer(raw, np.uint8).reshape(-1, 512, 512)[21] > 0
    bones = []
    for i in (8, 9, 10):
        p = DEPTH / f"vertebrae_masks/vertebrae_T{i}.nii.gz"
        bones.append(_mask_mesh(load_authorized_image(p, snapshots[p], snapshots)))
    reviewed = None
    if review_file:
        doc, snapshots[review_file] = read_json_snapshot(review_file)
        reviewed = reviewed_points(doc, frame_hashes["2-21"])
    mode = "manual_open_arcs" if reviewed is not None else "unverified_gradient_proxies"
    out = reserve_output([parent, XA, selection], dest)
    frozen = dict(
        case=local.CASE,
        model="one shared CT translation in LPS mm, no deformation",
        edge_policy="external contour, enclosed image holes excluded, frame edges ignored, raw mesh unaffected",
        s2_mode=mode,
        geometry_accepted=False,
        clinical_validation=False,
        phase_sync=False,
        patient_true_3d_tre_mm=None,
        independent_validation=False,
        all_S7_frames_used=True,
        s2_frame=21,
        frame_sha256=frame_hashes,
        weights=[0.25, 1.0],
        gradient_band_px=24,
        input_sha256={str(k): v for k, v in snapshots.items()},
    )
    write_json(out / "frozen.json", frozen)
    screen = [
        frame_screen(k, frames[k, 0], arc) for k, arc in zip((1, 6), local.hint("screen"), strict=True)
    ]
    cams = {name: CameraData(**item["camera"]) for name, item in trial["trials"].items()}
    base7 = render(camera7)
    view7 = mv.make_view(camera7, base7, samples7, v.mean(0))
    only7 = mv.estimate([view7])
    shifted7 = render(camera7, only7["delta_lps_mm"])
    # Geometry unit check on known synthetic motion, with the third camera hidden from fitting.
    known = np.array([3.0, -4.0, 2.0])
    synth_views = []
    for cam in [camera7, cams["old"]]:
        samples = mv.edge_xy(render(cam, known))[::2]
        synth_views.append(mv.make_view(cam, render(cam), samples, v.mean(0)))
    target = mv.edge_xy(render(camera6, known))
    synth = {}
    for key, views in [("static", []), ("only7", synth_views[:1]), ("both", synth_views)]:
        delta = mv.estimate(views)["delta_lps_mm"] if views else [0.0, 0.0, 0.0]
        synth[key] = dict(
            delta=delta,
            error_mm=float(np.linalg.norm(known - delta)),
            heldout=mv.distance_stats(render(camera6, delta), target),
        )
    if (
        synth["both"]["error_mm"] >= synth["only7"]["error_mm"]
        or synth["both"]["heldout"]["mean_px"] >= synth["only7"]["heldout"]["mean_px"]
    ):
        write_json(out / "failed_synthetic.json", synth)
        raise ValueError("Synthetic translation transfer did not improve")
    print("Known synthetic displacement:", known, synth, flush=True)
    results = {}
    layers = {}
    for name, cam in cams.items():
        original = render(cam)
        bone_edges = [model_edge(render_hard(b[0], b[1], cam, image_hw=(512, 512))) for b in bones]
        avoid = ndimage.binary_dilation(vessels | np.logical_or.reduce(bone_edges), iterations=5)
        probes = mv.weak_samples(frames[2, 21], original, avoid) if reviewed is None else reviewed

        def score(m7, m2):
            return dict(
                s7=mv.distance_stats(m7, samples7),
                s2=mv.distance_stats(m2, probes),
                vessel=vessel_check(m2, center),
            )

        baseline = score(base7, original)
        moved2 = render(cam, only7["delta_lps_mm"])
        item = dict(pre=baseline, only7=score(shifted7, moved2), n_s2=len(probes), joint={})
        layers[name] = dict(
            before=mv.edge_xy(original).tolist(),
            only7=mv.edge_xy(moved2).tolist(),
            bone=[np.argwhere(e)[:, ::-1].tolist() for e in bone_edges],
            points=probes.tolist(),
            joint={},
        )
        if len(probes) >= 12:
            for weight in frozen["weights"]:
                view2 = mv.make_view(cam, original, probes, v.mean(0), weight)
                fit = mv.estimate([view7, view2])
                m7 = render(camera7, fit["delta_lps_mm"])
                m2 = render(cam, fit["delta_lps_mm"])
                item["joint"][str(weight)] = dict(**fit, **score(m7, m2))
                layers[name]["joint"][str(weight)] = {
                    "s7": mv.edge_xy(m7).tolist(),
                    "s2": mv.edge_xy(m2).tolist(),
                }
        results[name] = item
        print(
            name,
            "samples",
            len(probes),
            "S7/S2",
            [(k, r["s7"]["mean_px"], r["s2"]["mean_px"]) for k, r in item["joint"].items()],
            flush=True,
        )
    assert_unchanged(snapshots)
    report = dict(
        **frozen,
        synthetic_known_lps_mm=known.tolist(),
        synthetic=synth,
        only7_fit=only7,
        s7_internal_pixels_removed=int(model_edge(base7).sum() - mv.outer_edge(base7).sum()),
        trials=results,
        screen=screen,
        metric="observed-to-model directed native pixels; no cross-view averaging of raw pixel values",
        caveat="Automatic ridges are selected near each initial pose. Compare changes within a pose only. No independent heart validation.",
    )
    write_json(out / "report.json", report)
    payload = dict(
        series=groups,
        frame_hashes=frame_hashes,
        screen=screen,
        layers=layers,
        results=results,
        bone_arcs=[arc for row in regions for arc in row["arcs_xy_px"]],
        mode=mode,
        axes=trial["axes"],
        bones={
            k: [r["mean_observed_arc_distance_px"] for r in t["after"]["rows"]]
            for k, t in trial["trials"].items()
        },
        s7_arcs=[[a["xy_px"] for a in o["arcs"]] for o in observations],
        s7_base=mv.edge_xy(base7).tolist(),
        s7_only=mv.edge_xy(shifted7).tolist(),
        center=np.argwhere(center > 0)[:, ::-1].tolist(),
    )
    (out / "data.js").write_text(
        "window.STATIC_PAIR=" + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";",
        encoding="utf8",
    )
    for filename, png in png_files.items():
        (out / filename).write_bytes(png)
    (out / "index.html").write_bytes(
        read_bytes_snapshot(template, expected_sha256=snapshots[template])[0]
    )
    write_json(out / "checkpoint.json", {p.name: sha256(p) for p in out.iterdir()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    run(args.parent.resolve(), args.output, args.review)

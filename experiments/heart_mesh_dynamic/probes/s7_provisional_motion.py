"""S7 all-frame conditional motion diagnostic using existing provisional arcs.

No SAM, new annotations, camera optimization or independent validation. All
outputs are fresh and carry actual execution flags and the original lineage.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

from ctdr_pipeline.heart_mesh_motion.contracts import CameraData, FitConfig, MeshData
from ctdr_pipeline.heart_mesh_motion.deformation import build_ffd_basis
from ctdr_pipeline.heart_mesh_motion.heart_edge_review import validate_heart_edge_review
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    read_json_snapshot,
    reserve_output,
    sha256,
    validate_output,
    write_json,
)
from ctdr_pipeline.heart_mesh_motion.mesh_quality import check_self_intersections
from ctdr_pipeline.heart_mesh_motion.provisional_edge_fit import (
    fit_provisional,
    mesh_step_valid,
    sample_observation,
)
from ctdr_pipeline.heart_mesh_motion.reference_raster import render_hard
from ctdr_pipeline.heart_mesh_motion.visible_contour_fit import (
    VisibleContourObjective,
    visible_contour_points,
)

from . import _rca_inputs as local
from .beer_lambert_visualization import _png_url
from .s7_motion_delivery import apply_bound_report, complete_mean, export_contact_sheet
from .selected_heart_edge_review import decode_material, load_context, make_material

PACK_SHA = local.pin("selected_checkpoint") if local.PROFILE else "unconfigured"
REVIEW_SHA = local.pin("s7_review") if local.PROFILE else "unconfigured"
MODELS = ("static", "rigid_inplane", "ffd_inplane_radial")


def frozen_configs():
    return [
        FitConfig(
            model=name,
            mode="diagnostic_conditional",
            resolutions=(64, 128),
            optimizer_budget=12,
            loss_weights=dict(data=1.0, amplitude=0.005, temporal=0.002),
            split_id="all_frames_development_no_holdout",
            allow_unaccepted_geometry=True,
            allow_unreviewed_edges=True,
        )
        for name in MODELS
    ]


def require_same_evidence(expected, derived):
    if expected != derived:
        raise ValueError("Derived evidence differs from revalidated original review")
    return expected


def evaluate_native_edges(mask, observed_xy):
    mask = np.asarray(mask, bool)
    observed = np.asarray(observed_xy, float)
    edge = mask & ~ndimage.binary_erosion(mask, border_value=1)
    edge[[0, -1]] = False
    edge[:, [0, -1]] = False
    y, x = np.where(edge)
    model = np.c_[x, y]
    if not len(model) or not len(observed):
        return dict(
            status="insufficient_model_edge",
            mean_distance_px=None,
            p95_distance_px=None,
            is_independent_accuracy=False,
        )
    forward = cKDTree(model).query(observed)[0]
    backward = cKDTree(observed).query(model)[0]
    # Only model boundary near supplied arcs is observed; remote/occluded model
    # edges are not automatically false positives or full-heart foreground.
    local = backward[backward <= 32.0]
    if not len(local):
        return dict(
            status="insufficient_model_edge",
            mean_distance_px=None,
            p95_distance_px=None,
            is_independent_accuracy=False,
        )
    return dict(
        status="provisional_all_frames_fit_residual",
        mean_distance_px=float((forward.mean() + local.mean()) / 2),
        p95_distance_px=float(np.percentile(np.r_[forward, local], 95)),
        observed_to_model_mean_px=float(forward.mean()),
        model_near_observation_fraction=float(len(local) / len(model)),
        model_local_band_native_px=32.0,
        observed_sample_count=len(observed),
        is_independent_accuracy=False,
    )


def encode_float32(values):
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode()


def decode_float32(encoded, shape):
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != int(np.prod(shape)) * 4:
        raise ValueError("Fitted vertex buffer size differs")
    result = np.frombuffer(raw, dtype="<f4").reshape(shape)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite fitted vertices")
    return result.copy()


def execution_labels(*, fitted):
    return dict(
        real_patient_mesh_fit_executed=bool(fitted),
        absolute_geometry_accepted=False,
        clinical_validation=False,
        anatomical_identity_verified=False,
        heart_motion_ground_truth_validated=False,
        patient_true_3d_tre_mm=None,
        independent_validation=False,
        annotation_repeatability_measured=False,
        ecg_phase_verified=False,
    )


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


def source_snapshots(*, synthetic_only=False):
    root = Path(__file__).resolve().parents[3]
    files = [
        Path(__file__),
        Path(__file__).with_name("test_s7_provisional_motion.py"),
        root / "tests/heart_mesh_motion/test_provisional_edge_fit.py",
        root / "web/heart_mesh_motion/provisional_viewer.html",
        root / "web/heart_mesh_motion/provisional_viewer.js",
        root / "tests/heart_mesh_motion/provisional_viewer.test.cjs",
    ]
    files += [
        Path(__file__).with_name(name)
        for name in ("s7_motion_delivery.py", "test_s7_motion_delivery.py")
    ]
    files += [
        root / "ctdr_pipeline/heart_mesh_motion/visible_contour_fit.py",
        root / "tests/heart_mesh_motion/test_visible_contour_fit.py",
    ]
    files += [
        root / "ctdr_pipeline/heart_mesh_motion" / name
        for name in (
            "provisional_edge_fit.py",
            "deformation.py",
            "renderer.py",
            "geometry.py",
            "contracts.py",
            "reference_raster.py",
            "mesh_quality.py",
            "inputs.py",
        )
    ]
    files += [root / "experiments/heart_mesh_dynamic" / name for name in ("pyproject.toml", "uv.lock")]
    if synthetic_only:
        return {p: sha256(p) for p in files}
    vendor = local.path("vendor")
    files += [
        vendor / name
        for name in ("three.module.min.js", "three.core.min.js", "addons/controls/OrbitControls.js")
    ]
    return {p: sha256(p) for p in files}


def _load_inputs():
    local.require_profile()
    pack = local.stage("selected_heart_edges_s7")
    evidence = local.stage("selected_heart_evidence")
    cp, digest = read_json_snapshot(pack / "checkpoint.json", expected_sha256=PACK_SHA)
    snapshots = {pack / "checkpoint.json": digest}
    for group in ("input_sha256", "code_sha256", "output_sha256"):
        for name, h in cp[group].items():
            if sha256(Path(name)) != h:
                raise ValueError("Selected S7 source/renderer changed")
            snapshots[Path(name)] = h
    context, old = load_context()
    snapshots.update(old)
    data, h = read_bytes_snapshot(pack / "data.js", expected_sha256=snapshots[pack / "data.js"])
    report, _ = read_json_snapshot(
        pack / "report.json", expected_sha256=snapshots[pack / "report.json"]
    )
    material = decode_material(data, report["display_material_sha256"])
    if material != make_material(context):
        raise ValueError("Displayed material differs from actual native/pose source")
    material["display_material_sha256"] = report["display_material_sha256"]
    original = evidence / "review_original.json"
    review, h = read_json_snapshot(original, expected_sha256=REVIEW_SHA)
    snapshots[original] = h
    actual = validate_heart_edge_review(review, material)
    derived_path = evidence / "validated_heart_evidence.json"
    derived, h = read_json_snapshot(derived_path)
    snapshots[derived_path] = h
    require_same_evidence(actual, derived)
    observations = actual["frames"]
    if sorted(o["frame_index"] for o in observations) != list(range(7)):
        raise ValueError("This explicit S7 experiment requires the7existing observations")
    mesh_bytes, h = read_bytes_snapshot(
        pack / "mesh_reference.npz", expected_sha256=snapshots[pack / "mesh_reference.npz"]
    )
    with np.load(io.BytesIO(mesh_bytes), allow_pickle=False) as a:
        mesh = MeshData(
            a["vertices_lps_mm"],
            a["faces"],
            str(a["source_sha256"].item()),
            dict(optimization_ready=bool(a["optimization_ready"].item())),
        )
    camera_bytes, _ = read_bytes_snapshot(
        pack / "selected_camera_unaccepted.json",
        expected_sha256=snapshots[pack / "selected_camera_unaccepted.json"],
    )
    d = json.loads(camera_bytes)
    d["image_hw"] = tuple(d["image_hw"])
    camera = CameraData(**d)
    assert_unchanged(snapshots)
    return mesh, camera, observations, context, snapshots


def synthetic_gate():
    from ctdr_pipeline.heart_mesh_motion.synthetic_mesh import digital_fixture

    mesh, camera = digital_fixture()
    basis = build_ffd_basis(mesh, camera)
    results = []
    for case in ("translation", "contraction"):
        truth = (
            mesh.vertices_lps_mm + np.array([4.0, 0, 0])
            if case == "translation"
            else (mesh.vertices_lps_mm - basis["center_lps_mm"]) * 0.92 + basis["center_lps_mm"]
        )
        mask = render_hard(truth, mesh.faces, camera, image_hw=(64, 64))
        edge = mask & ~ndimage.binary_erosion(mask)
        yy, xx = np.where(edge)
        arcs = [
            dict(xy_px=[[float(x), float(y)], [float(x), float(y) + 1]], inward_side_point_xy_px=None)
            for x, y in zip(xx[::3], yy[::3])
            if y < 62
        ]
        obs = [
            dict(
                frame_index=i,
                timestamp_ms=i * 133.333,
                review_state="visible_confirmed",
                arcs=arcs,
                excluded_polygons_xy_px=[],
            )
            for i in range(3)
        ]
        for name in ("rigid_inplane", "ffd_inplane_radial"):
            cfg = replace(
                frozen_configs()[1 if name == "rigid_inplane" else 2],
                mode="synthetic",
                resolutions=(32, 64),
                optimizer_budget=12,
            )
            fit = fit_provisional(
                mesh,
                camera,
                obs,
                cfg,
                steps_per_resolution=(8, 2),
                basis=basis,
                boundary_backend=VisibleContourObjective(mesh, camera),
            )
            target = sample_observation(obs[0], camera.image_hw)
            before = evaluate_native_edges(
                render_hard(mesh.vertices_lps_mm, mesh.faces, camera, image_hw=(64, 64)), target
            )["mean_distance_px"]
            after = complete_mean(
                [
                    evaluate_native_edges(
                        render_hard(v, mesh.faces, camera, image_hw=(64, 64)), target
                    )["mean_distance_px"]
                    for v in fit["vertices_lps_mm"]
                ]
            )
            good = bool(
                before is not None
                and after is not None
                and fit["data_loss_after"] < fit["data_loss_before"]
                and after < before
            )
            results.append(
                dict(
                    case=case,
                    model=name,
                    independent_hard_edge_before_px=before,
                    independent_hard_edge_after_px=after,
                    fitting_objective_before=fit["data_loss_before"],
                    fitting_objective_after=fit["data_loss_after"],
                    improved=good,
                    synthetic_vertex_rms_mm=float(
                        np.sqrt(np.mean(np.square(fit["vertices_lps_mm"] - truth).sum(axis=2)))
                    ),
                )
            )
    accepted = all(
        r["improved"]
        for r in results
        if (r["case"], r["model"])
        in (("translation", "rigid_inplane"), ("contraction", "ffd_inplane_radial"))
    )
    return dict(
        software_gate_passed=accepted,
        results=results,
        scope="Independent hard digital targets;2motion cases only, not full synthetic or clinical validation",
        real_patient_mesh_fit_executed=False,
    )


def _boundary_overlay(mask):
    edge = mask & ~ndimage.binary_erosion(mask, border_value=1)
    edge[[0, -1]] = False
    edge[:, [0, -1]] = False
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[edge] = [255, 102, 187, 255]
    return _png_url(rgba)


def contour_engineering_gate(mesh, camera):
    import torch

    points, _ = visible_contour_points(
        torch.tensor(mesh.vertices_lps_mm, dtype=torch.float32), mesh.faces, camera
    )
    points = points.detach().numpy()
    mask = render_hard(mesh.vertices_lps_mm, mesh.faces, camera, image_hw=camera.image_hw)
    edge = mask & ~ndimage.binary_erosion(mask)
    y, x = np.where(edge)
    pixels = np.c_[x, y]
    first = cKDTree(pixels).query(points)[0]
    second = cKDTree(points).query(pixels)[0]
    p95 = [float(np.percentile(first, 95)), float(np.percentile(second, 95))]
    return dict(
        accepted=max(p95) < 2.0,
        forward_reverse_p95_native_px=p95,
        threshold_engineering_px=2.0,
        native_hw=list(camera.image_hw),
        samples=len(points),
        hard_edge_pixels=len(pixels),
        is_xa_accuracy=False,
        method="Visible geometric contour vs independent hard triangle raster; dense soft-alpha is NOT used for fitting",
    )


def _export_viewer(output, mesh, camera, observations, context, results, summary):
    material = dict(
        schema="s7_provisional_fitted_mesh_v1",
        case_id=local.CASE,
        run_id="series_07",
        frame_count=7,
        vertex_count=len(mesh.vertices_lps_mm),
        faces=mesh.faces.tolist(),
        reference_vertices_f32=encode_float32(mesh.vertices_lps_mm),
        camera=camera.to_dict(),
        frame_times_ms=context["timestamps"].tolist(),
        frame_durations_ms=context["durations"].tolist(),
        frames=[_png_url(img) for img in context["cine"]],
        observations=observations,
        models={},
        summary=summary,
        labels=execution_labels(fitted=True),
        playback="native frames only; loop jump is not periodic reconstruction",
    )
    for name, item in results.items():
        material["models"][name] = dict(
            vertices_f32=encode_float32(item["vertices_lps_mm"]),
            available=item["display_available"],
            outlines=[_boundary_overlay(mask) for mask in item["native_masks"]],
            metrics=item["native_metrics"],
            frame_status=item["frame_status"],
            max_displacement_mm=item["max_displacement_mm"],
            bound_hits=item.get("bound_hits", {}),
            touches_parameter_bound=item.get("touches_parameter_bound", False),
        )
        decoded = decode_float32(
            material["models"][name]["vertices_f32"], item["vertices_lps_mm"].shape
        )
        np.testing.assert_array_equal(decoded, np.asarray(item["vertices_lps_mm"], np.float32))
    raw = json.dumps(
        _jsonable(material), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    digest = hashlib.sha256(raw).hexdigest()
    (output / "data.js").write_text(
        "window.MOTION_B64="
        + json.dumps(base64.b64encode(raw).decode())
        + ";\nwindow.EXPECTED_SHA256="
        + json.dumps(digest)
        + ";\n",
        encoding="utf-8",
    )
    root = Path(__file__).resolve().parents[3]
    html = (root / "web/heart_mesh_motion/provisional_viewer.html").read_bytes()
    (output / "index.html").write_bytes(html)
    (output / "provisional_viewer.js").write_bytes(
        (root / "web/heart_mesh_motion/provisional_viewer.js").read_bytes()
    )
    vendor = local.path("vendor")
    (output / "vendor/addons/controls").mkdir(parents=True)
    for name in ("three.module.min.js", "three.core.min.js", "addons/controls/OrbitControls.js"):
        (output / "vendor" / name).write_bytes((vendor / name).read_bytes())
    return digest


def run(
    output_dir, *, allow_unaccepted_geometry=False, allow_provisional_edges=False, synthetic_only=False
):
    if not synthetic_only and not (allow_unaccepted_geometry and allow_provisional_edges):
        raise ValueError("Both explicit geometry and provisional-edge permissions are required")
    if not synthetic_only:
        local.require_profile()
    validate_output([], output_dir)
    code = source_snapshots(synthetic_only=synthetic_only)
    configs = frozen_configs()
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(configs[0].seed)
    output = reserve_output([], output_dir)
    write_json(
        output / "execution_frozen.json",
        dict(
            configs=[asdict(c) for c in configs],
            steps_per_resolution=[12, 2],
            code_sha256={str(p): v for p, v in code.items()},
            all_frames_development_fit=True,
            no_holdout=True,
            unsigned_edges_only=True,
            annotation_optimization_deferred=True,
            clinical_validation=False,
        ),
    )
    print("SYNTHETIC_GATE_START", flush=True)
    gate = synthetic_gate()
    write_json(output / "synthetic_gate.json", gate)
    print("SYNTHETIC_GATE", gate["software_gate_passed"], gate["results"], flush=True)
    if not gate["software_gate_passed"]:
        write_json(
            output / "report.json",
            dict(
                status="synthetic_gate_failed_patient_fit_not_executed",
                **execution_labels(fitted=False),
            ),
        )
        assert_unchanged(code)
        write_json(
            output / "checkpoint.json",
            dict(
                code_sha256={str(p): v for p, v in code.items()},
                output_sha256={str(p): sha256(p) for p in output.iterdir() if p.is_file()},
                **execution_labels(fitted=False),
            ),
        )
        raise RuntimeError("Known-motion gate failed; patient fitting stopped")
    if synthetic_only:
        assert_unchanged(code)
        write_json(
            output / "checkpoint.json",
            dict(
                code_sha256={str(p): v for p, v in code.items()},
                output_sha256={str(p): sha256(p) for p in output.iterdir() if p.is_file()},
            ),
        )
        return gate
    mesh, camera, observations, context, snapshots = _load_inputs()
    basis = build_ffd_basis(mesh, camera)
    projection_gate = contour_engineering_gate(mesh, camera)
    write_json(output / "projection_engineering_gate.json", projection_gate)
    if not projection_gate["accepted"]:
        write_json(
            output / "report.json",
            dict(
                status="projection_engineering_gate_failed_no_patient_fit",
                **execution_labels(fitted=False),
            ),
        )
        assert_unchanged(snapshots)
        assert_unchanged(code)
        write_json(
            output / "checkpoint.json",
            dict(
                input_sha256={str(p): v for p, v in snapshots.items()},
                code_sha256={str(p): v for p, v in code.items()},
                output_sha256={str(p): sha256(p) for p in output.iterdir() if p.is_file()},
                **execution_labels(fitted=False),
            ),
        )
        raise RuntimeError("Full-mesh contour/raster projection disagrees; patient fitting stopped")
    write_json(
        output / "inputs_frozen.json",
        dict(
            input_sha256={str(p): v for p, v in snapshots.items()},
            review_sha256=REVIEW_SHA,
            camera=camera.to_dict(),
            mesh_source_sha256=mesh.source_sha256,
            selected_levels=["T8", "T9", "T10"],
        ),
    )
    np.savez_compressed(
        output / "reference_mesh.npz", vertices_lps_mm=mesh.vertices_lps_mm, faces=mesh.faces
    )
    results = {}
    reports = []
    for cfg in configs:
        print("PATIENT_START", cfg.model, flush=True)
        fit = fit_provisional(
            mesh,
            camera,
            observations,
            cfg,
            steps_per_resolution=(12, 2),
            basis=basis,
            boundary_backend=VisibleContourObjective(mesh, camera),
            progress=lambda value: print("PROGRESS", value, flush=True),
        )
        np.savez_compressed(
            output / (cfg.model + "_motion.npz"),
            vertices_lps_mm=fit["vertices_lps_mm"],
            parameters=fit["parameters"],
            faces=mesh.faces,
            times_seconds=fit["times_seconds"],
        )
        metrics = []
        masks = []
        statuses = []
        checks = []
        for j, v in enumerate(fit["vertices_lps_mm"]):
            quick = mesh_step_valid(mesh.vertices_lps_mm, v, mesh.faces)
            # Rigid transforms preserve the exact pinned parent's zero self-intersections.
            if cfg.model == "ffd_inplane_radial":
                print("MESH_QA", cfg.model, j, flush=True)
                intersection = check_self_intersections(trimesh.Trimesh(v, mesh.faces, process=False))
            else:
                intersection = dict(
                    interior_intersections=0,
                    method="rigid_or_identity_preserves_pinned_parent_verified_mesh",
                )
            safe = quick["valid"] and intersection["interior_intersections"] == 0
            checks.append(
                dict(
                    frame_index=j,
                    quick=quick,
                    self_intersection=intersection,
                    numerically_valid=bool(safe),
                )
            )
            statuses.append(
                "provisional_fitted_no_ground_truth" if safe else "rejected_invalid_mesh_not_displayed"
            )
            mask = render_hard(v, mesh.faces, camera, image_hw=camera.image_hw)
            masks.append(mask)
            metrics.append(
                evaluate_native_edges(mask, sample_observation(observations[j], camera.image_hw))
            )
        fit.update(
            native_masks=masks,
            native_metrics=metrics,
            frame_status=statuses,
            mesh_checks=checks,
            display_available=all(c["numerically_valid"] for c in checks),
            max_displacement_mm=float(
                np.linalg.norm(fit["vertices_lps_mm"] - mesh.vertices_lps_mm, axis=2).max()
            ),
            self_intersection_checked=True,
        )
        apply_bound_report(fit, cfg.bounds, basis=basis)
        report = {k: v for k, v in fit.items() if k not in ("vertices_lps_mm", "faces", "native_masks")}
        write_json(output / (cfg.model + "_report.json"), _jsonable(report))
        results[cfg.model] = fit
        reports.append(
            dict(
                model=cfg.model,
                display_available=fit["display_available"],
                mean_native_provisional_residual_px=complete_mean(
                    [m["mean_distance_px"] for m in metrics]
                ),
                data_loss_before=fit["data_loss_before"],
                data_loss_after=fit["data_loss_after"],
                max_displacement_mm=fit["max_displacement_mm"],
                optimization_seconds=fit["optimization_seconds"],
                touches_parameter_bound=fit["touches_parameter_bound"],
            )
        )
        assert_unchanged(snapshots)
        assert_unchanged(code)
    summary = dict(
        status="conditional_all_frames_provisional_mesh_fit",
        case_id=local.CASE,
        run_id="series_07",
        models=reports,
        selected_levels=["T8", "T9", "T10"],
        frame_count=7,
        all_frames_used=True,
        has_independent_holdout=False,
        uncertainty="Manual contour variability, unverified heart-envelope scope, camera/depth ambiguity; fit residual is not accuracy.",
        camera_sensitivity_test_executed=False,
        full_synthetic_benchmark_executed=False,
        **execution_labels(fitted=True),
    )
    material_sha = _export_viewer(output, mesh, camera, observations, context, results, summary)
    summary["display_material_sha256"] = material_sha
    write_json(output / "report.json", _jsonable(summary))
    export_contact_sheet(output, context["cine"], observations, results, _boundary_overlay)
    assert_unchanged(snapshots)
    assert_unchanged(code)
    write_json(
        output / "checkpoint.json",
        dict(
            input_sha256={str(p): v for p, v in snapshots.items()},
            code_sha256={str(p): v for p, v in code.items()},
            output_sha256={str(p): sha256(p) for p in output.rglob("*") if p.is_file()},
            **execution_labels(fitted=True),
        ),
    )
    print("OUTPUT", output, flush=True)
    print("RESULTS", reports, flush=True)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-unaccepted-geometry", action="store_true")
    parser.add_argument("--allow-provisional-edges", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    run(
        args.output_dir,
        allow_unaccepted_geometry=args.allow_unaccepted_geometry,
        allow_provisional_edges=args.allow_provisional_edges,
        synthetic_only=args.synthetic_only,
    )

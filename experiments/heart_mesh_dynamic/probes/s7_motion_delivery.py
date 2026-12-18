"""Failure-preserving delivery and verified re-export, never a second optimizer."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    read_json_snapshot,
    reserve_output,
    sha256,
    validate_output,
    write_json,
)
from ctdr_pipeline.motion_validation.input_policy import require_eligible_input


def complete_mean(values):
    if not values or any(v is None or not np.isfinite(v) for v in values):
        return None
    return float(np.mean(values))


def contact_decision(result, index):
    residual = result["native_metrics"][index]["mean_distance_px"]
    if not result["display_available"]:
        failed = [i for i, s in enumerate(result["frame_status"]) if "rejected" in s]
        return dict(
            overlay_allowed=False,
            residual_px=residual,
            caption="M2拒绝显示：数值检查未通过，问题帧" + str(failed),
        )
    caption = "拟合残差不可评价" if residual is None else f"{residual:.2f}px粗轮廓拟合残差"
    if "bound_hit" in result["frame_status"][index]:
        caption += "；参数触边"
    return dict(overlay_allowed=True, residual_px=residual, caption=caption)


def bound_hits(parameters, basis, bounds, *, physical_local=None):
    p = np.asarray(parameters, float)
    count = len(p)
    if p.ndim != 2 or not np.isfinite(p).all():
        raise ValueError("Finite fitted parameter matrix required")
    hits = dict(
        translation_frames=[],
        rotation_frames=[],
        scale_frames=[],
        local_displacement_frames=[],
        max_local_displacement_mm_by_frame=[0.0] * count,
    )
    if p.shape[1] >= 3:
        if bounds["translation_mm"] > 0:
            hits["translation_frames"] = np.flatnonzero(
                np.max(np.abs(p[:, :2]), axis=1) >= bounds["translation_mm"] * 0.9999
            ).tolist()
        if bounds["rotation_deg"] > 0:
            hits["rotation_frames"] = np.flatnonzero(
                np.abs(p[:, 2]) >= np.deg2rad(bounds["rotation_deg"]) * 0.9999
            ).tolist()
    if p.shape[1] >= 4:
        hits["scale_frames"] = np.flatnonzero(
            (1 + p[:, 3] <= bounds["scale_min"] + 1e-5) | (1 + p[:, 3] >= bounds["scale_max"] - 1e-5)
        ).tolist()
        local = (
            np.asarray(physical_local, float)
            if physical_local is not None
            else np.einsum("vdk,sk->svd", basis["vectors_lps"], p[:, 4:])
        )
        maximum = np.linalg.norm(local, axis=2).max(axis=1)
        hits["max_local_displacement_mm_by_frame"] = maximum.tolist()
        if bounds["local_mm"] > 0:
            hits["local_displacement_frames"] = np.flatnonzero(
                maximum >= bounds["local_mm"] * 0.9999
            ).tolist()
    return hits


def physical_local_displacements(reference, predicted, parameters, center, axes):
    ref = np.asarray(reference, float) - center
    p = np.asarray(parameters, float)
    result = []
    u, v, n = np.asarray(axes, float).T
    for vertices, theta in zip(np.asarray(predicted, float), p):
        value = vertices - center - theta[0] * u - theta[1] * v
        cross = np.cross(n, value)
        unrotated = value - np.sin(theta[2]) * cross + (1 - np.cos(theta[2])) * np.cross(n, cross)
        result.append(unrotated - (1 + theta[3]) * ref)
    return np.asarray(result)


def apply_bound_report(result, bounds, *, basis=None, physical_local=None):
    hits = bound_hits(result["parameters"], basis or {}, bounds, physical_local=physical_local)
    result["bound_hits"] = hits
    result["touches_parameter_bound"] = any(
        hits[k]
        for k in ("translation_frames", "rotation_frames", "scale_frames", "local_displacement_frames")
    )
    for j, status in enumerate(result["frame_status"]):
        groups = [
            k.removesuffix("_frames")
            for k in (
                "translation_frames",
                "rotation_frames",
                "scale_frames",
                "local_displacement_frames",
            )
            if j in hits[k]
        ]
        if groups and "rejected" not in status:
            result["frame_status"][j] = (
                "provisional_fitted_bound_hit_" + ",".join(groups) + "_requires_sensitivity_review"
            )
    return result


def export_contact_sheet(output, cine, observations, results, overlay):
    try:
        font = ImageFont.truetype("msyh.ttc", 16)
    except OSError:
        font = ImageFont.load_default()
    sheet = Image.new("RGB", (1536, 630), "#10212b")
    d = ImageDraw.Draw(sheet)
    d.text(
        (12, 8),
        "条件性拟合：黄=当前人工粗线；粉=数值可显示的M2投影；不是心脏真实运动验证",
        font=font,
        fill="white",
    )
    for col, index in enumerate((0, 3, 6)):
        result = results["ffd_inplane_radial"]
        decision = contact_decision(result, index)
        img = Image.fromarray(cine[index]).convert("RGB")
        draw = ImageDraw.Draw(img)
        for a in observations[index]["arcs"]:
            draw.line([tuple(p) for p in a["xy_px"]], fill="#ffce55", width=2)
        if decision["overlay_allowed"]:
            rgba = Image.open(
                io.BytesIO(base64.b64decode(overlay(result["native_masks"][index]).split(",")[1]))
            ).convert("RGBA")
            img = Image.alpha_composite(img.convert("RGBA"), rgba).convert("RGB")
        sheet.paste(img, (col * 512, 100))
        d.text((col * 512 + 8, 42), f"S7帧{index}", font=font, fill="white")
        d.text((col * 512 + 8, 68), decision["caption"], font=font, fill="#ffce77")
    sheet.save(output / "provisional_fit_0_3_6.png")


def verify_historical_run(source_dir, expected_checkpoint_sha256, *, workspace_root=None):
    require_eligible_input(source_dir)
    source = Path(source_dir).resolve()
    root = (
        Path(workspace_root).resolve()
        if workspace_root is not None
        else Path(__file__).resolve().parents[3]
    )
    cp, digest = read_json_snapshot(
        source / "checkpoint.json", expected_sha256=expected_checkpoint_sha256
    )
    snapshots = {source / "checkpoint.json": digest}
    for group in ("input_sha256", "output_sha256"):
        for name, h in cp[group].items():
            _, actual = read_bytes_snapshot(Path(name), expected_sha256=h)
            snapshots[Path(name)] = actual
    for name, h in cp["code_sha256"].items():
        path = Path(name)
        if not path.is_relative_to(root):
            raise ValueError("Historical code is outside declared workspace")
        archive = source / "code_snapshot" / path.relative_to(root)
        if cp["output_sha256"].get(str(archive)) != h:
            raise ValueError("Optimization code archive not bound to original checkpoint")
        _, actual = read_bytes_snapshot(archive, expected_sha256=h)
        snapshots[archive] = actual
    assert_unchanged(snapshots)
    return cp, snapshots


def reexport(source_dir, expected_checkpoint_sha256, output_dir):
    # Original lexical input is checked before resolving any linked alias.
    validate_output([source_dir], output_dir)
    source = Path(source_dir).resolve()
    cp, snapshots = verify_historical_run(source, expected_checkpoint_sha256)
    projection_path = source / "projection_engineering_gate.json"
    if str(projection_path) not in cp["output_sha256"]:
        raise ValueError("Do not re-export an unaudited/failed dense-alpha projection run")
    gate, _ = read_json_snapshot(
        projection_path, expected_sha256=cp["output_sha256"][str(projection_path)]
    )
    if gate.get("accepted") is not True:
        raise ValueError("Original geometric projection gate did not pass")
    from . import s7_provisional_motion as probe

    mesh, camera, observations, context, original = probe._load_inputs()
    if cp["input_sha256"] != {str(p): h for p, h in original.items()}:
        raise ValueError("Original patient input lineage differs")
    snapshots.update(original)
    code = probe.source_snapshots()
    code.update(
        {
            Path(__file__): sha256(Path(__file__)),
            Path(__file__).with_name("test_s7_motion_delivery.py"): sha256(
                Path(__file__).with_name("test_s7_motion_delivery.py")
            ),
        }
    )
    output = reserve_output([source_dir], output_dir)
    for name in (
        "execution_frozen.json",
        "inputs_frozen.json",
        "synthetic_gate.json",
        "reference_mesh.npz",
    ):
        content, _ = read_bytes_snapshot(
            source / name, expected_sha256=cp["output_sha256"][str(source / name)]
        )
        target = "optimization_execution_frozen.json" if name == "execution_frozen.json" else name
        (output / target).write_bytes(content)
    reference = np.load(io.BytesIO((source / "reference_mesh.npz").read_bytes()), allow_pickle=False)
    np.testing.assert_array_equal(reference["vertices_lps_mm"], mesh.vertices_lps_mm)
    np.testing.assert_array_equal(reference["faces"], mesh.faces)
    center = np.asarray(trimesh.Trimesh(mesh.vertices_lps_mm, mesh.faces, process=False).center_mass)
    axes = np.c_[camera.u_lps, camera.v_lps, camera.n_lps]
    results = {}
    summaries = []
    for cfg in probe.frozen_configs():
        name = cfg.model
        raw, _ = read_bytes_snapshot(
            source / (name + "_motion.npz"),
            expected_sha256=cp["output_sha256"][str(source / (name + "_motion.npz"))],
        )
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            vertices = archive["vertices_lps_mm"].copy()
            parameters = archive["parameters"].copy()
            np.testing.assert_array_equal(archive["faces"], mesh.faces)
            np.testing.assert_allclose(
                archive["times_seconds"], context["timestamps"] / 1000, rtol=0, atol=1e-12
            )
        (output / (name + "_motion.npz")).write_bytes(raw)
        report, _ = read_json_snapshot(
            source / (name + "_report.json"),
            expected_sha256=cp["output_sha256"][str(source / (name + "_report.json"))],
        )
        np.testing.assert_array_equal(parameters, np.asarray(report["parameters"], np.float32))
        masks = [probe.render_hard(v, mesh.faces, camera, image_hw=camera.image_hw) for v in vertices]
        result = {
            **report,
            "vertices_lps_mm": vertices,
            "parameters": parameters,
            "faces": mesh.faces,
            "native_masks": masks,
        }
        local = (
            physical_local_displacements(mesh.vertices_lps_mm, vertices, parameters, center, axes)
            if name == "ffd_inplane_radial"
            else None
        )
        apply_bound_report(result, cfg.bounds, physical_local=local)
        result["optimizer_executed_this_export"] = False
        result["reused_verified_optimization"] = True
        write_json(
            output / (name + "_report.json"),
            probe._jsonable(
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("vertices_lps_mm", "faces", "native_masks")
                }
            ),
        )
        results[name] = result
        summaries.append(
            dict(
                model=name,
                display_available=result["display_available"],
                mean_native_provisional_residual_px=complete_mean(
                    [v["mean_distance_px"] for v in result["native_metrics"]]
                ),
                max_displacement_mm=result["max_displacement_mm"],
                data_loss_before=result["data_loss_before"],
                data_loss_after=result["data_loss_after"],
                optimization_seconds=result["optimization_seconds"],
                touches_parameter_bound=result["touches_parameter_bound"],
            )
        )
    summary, _ = read_json_snapshot(
        source / "report.json", expected_sha256=cp["output_sha256"][str(source / "report.json")]
    )
    summary["models"] = summaries
    summary.update(
        optimizer_executed_this_export=False,
        reused_verified_optimization=True,
        optimization_source_checkpoint_sha256=expected_checkpoint_sha256,
        export_fixes="Preserve insufficient metrics, suppress rejected mesh contact overlays, report all physical bound hits. Numerical fitted vertex buffers unchanged.",
    )
    summary["display_material_sha256"] = probe._export_viewer(
        output, mesh, camera, observations, context, results, summary
    )
    export_contact_sheet(output, context["cine"], observations, results, probe._boundary_overlay)
    write_json(output / "report.json", probe._jsonable(summary))
    assert_unchanged(snapshots)
    assert_unchanged(code)
    write_json(
        output / "checkpoint.json",
        dict(
            input_sha256={str(p): h for p, h in snapshots.items()},
            code_sha256={str(p): h for p, h in code.items()},
            output_sha256={str(p): sha256(p) for p in output.rglob("*") if p.is_file()},
            **probe.execution_labels(fitted=True),
            optimizer_executed_this_export=False,
            reused_verified_optimization=True,
        ),
    )
    print("REEXPORT_OUTPUT", output, flush=True)
    print("RESULTS", summaries, flush=True)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--expected-source-checkpoint-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reexport(args.source_run, args.expected_source_checkpoint_sha256, args.output_dir)

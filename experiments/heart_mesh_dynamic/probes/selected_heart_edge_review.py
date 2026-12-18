"""Freeze direct user-selected plus1 pose and collect actual S7 heart arcs.

No registration/heart deformation runs here. All initial observations are empty.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.heart_edge_review import (
    detector_intervals,
    propose_heart_edge_points,
    validate_heart_edge_review,
)
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    read_json_snapshot,
    reserve_output,
    sha256,
    validate_output,
    write_json,
)
from ctdr_pipeline.heart_mesh_motion.reviewed_static_pose import (
    camera_in_original_ct,
    inplane_matrix,
)

from . import _rca_inputs as local
from .beer_lambert_visualization import _png_url, visible_boundary

APPROVED_TRIAL_CHECKPOINT = local.pin("selected_trial") if local.PROFILE else "unconfigured"
USER_MESSAGE = local.hint("s7_selection") if local.PROFILE else None


def verify_trial_files(trial_dir, *, expected_checkpoint_sha256=APPROVED_TRIAL_CHECKPOINT):
    trial = Path(trial_dir).resolve()
    cp, digest = read_json_snapshot(
        trial / "checkpoint.json", expected_sha256=expected_checkpoint_sha256
    )
    snapshots = {trial / "checkpoint.json": digest}
    for group in ("input_sha256", "code_sha256", "output_sha256"):
        if not cp.get(group):
            raise ValueError("Approved trial requires frozen input/code/output authority")
        for name, expected in cp[group].items():
            path = Path(name)
            if sha256(path) != expected:
                raise ValueError("Selected parent trial source or output changed")
            snapshots[path] = expected
    return cp, snapshots


def select_user_hypothesis(report, *, case_id):
    if report.get("case_id") != case_id or any(
        report.get(k) is not False
        for k in (
            "anatomical_identity_verified",
            "absolute_geometry_accepted",
            "clinical_validation",
            "heart_deformation_executed",
        )
    ):
        raise ValueError("Expected non-accepted conditional trial")
    selected = [h for h in report["hypotheses"] if h["id"] == "plus1"]
    if len(selected) != 1:
        raise ValueError("Direct user selected plus1; do not choose by minimum loss")
    item = selected[0]
    triples = [(r["region_id"], r["structure_id"], r["role"]) for r in item["records"]]
    if (
        triples != [("R1", "T8", "holdout"), ("R2", "T9", "fit"), ("R3", "T10", "holdout")]
        or item["fit"]["holdout_consumed"] is not False
    ):
        raise ValueError("User-selected labels or original roles differ")
    return deepcopy(item)


def _json_bytes(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def decode_material(data, expected_sha256):
    match = re.fullmatch(
        r'\s*window\.HEART_EDGE_B64=("[A-Za-z0-9+/=]+");\s*window\.EXPECTED_SHA256=("[a-f0-9]{64}");\s*',
        data.decode("utf-8"),
    )
    if not match:
        raise ValueError("Unexpected heart material wrapper")
    raw = base64.b64decode(json.loads(match[1]), validate=True)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256 or digest != json.loads(match[2]):
        raise ValueError("Actual heart material digest differs")
    result = json.loads(raw)
    json.dumps(result, allow_nan=False)
    if not isinstance(result, dict):
        raise ValueError("Heart material object required")
    return result


def load_context():
    local.require_profile()
    if (
        local.hint("s7_hypothesis") != "plus1"
        or not isinstance(USER_MESSAGE, str)
        or not USER_MESSAGE.strip()
    ):
        raise ValueError("The S7 replay requires explicit selection of the plus1 hypothesis")
    root = local.ROOT
    trial = local.stage("conditional_static_s7")
    cp, snapshots = verify_trial_files(trial)

    def read(path):
        if path not in snapshots:
            raise ValueError("Requested asset lacks approved trial authority")
        value, _ = read_json_snapshot(path, expected_sha256=snapshots[path])
        return value

    report = read(trial / "report.json")
    chosen = select_user_hypothesis(report, case_id=local.CASE)
    fit = read(trial / "plus1_fit.json")
    frozen = read(trial / "execution_frozen.json")
    if fit != chosen["fit"]:
        raise ValueError("Selected fit file differs from viewed report")
    camera_path = trial / "plus1_camera_after_unaccepted.json"
    camera_dict = read(camera_path)
    if camera_dict != chosen["camera_after"] or camera_dict.get("geometry_accepted") is not False:
        raise ValueError("Selected camera differs from viewed candidate")
    camera = CameraData(**{**camera_dict, "image_hw": tuple(camera_dict["image_hw"])})
    baseline = CameraData(
        **{**frozen["camera_before"], "image_hw": tuple(frozen["camera_before"]["image_hw"])}
    )
    matrix_path = trial / "plus1_ct_to_base_camera_lps_matrix.json"
    matrix = read(matrix_path)["matrix"]
    expected_matrix = inplane_matrix(baseline, fit["final_parameters"], fit["pivot_lps_mm"])
    if not np.allclose(matrix, expected_matrix, rtol=0, atol=1e-9):
        raise ValueError("Selected matrix differs from fitted physical pose")
    expected_camera = camera_in_original_ct(baseline, expected_matrix)
    for name in (
        "source_lps_mm",
        "detector_center_lps_mm",
        "u_lps",
        "v_lps",
        "n_lps",
        "principal_xy_px",
        "spacing_row_col_mm",
    ):
        if not np.allclose(getattr(camera, name), getattr(expected_camera, name), rtol=0, atol=1e-9):
            raise ValueError("Selected inverse camera is not the approved rigid correction")
    series = local.path("xa") / "series_07"
    manifest = read(series / "series_manifest.json")
    raw, _ = read_bytes_snapshot(
        series / "cine_u8.raw", expected_sha256=snapshots[series / "cine_u8.raw"]
    )
    shape = manifest["shape_frame_row_column"]
    if shape != [7, 512, 512] or manifest["dtype"] != "uint8" or len(raw) != int(np.prod(shape)):
        raise ValueError("Expected native7-frame512x512S7 cine")
    source = Path(manifest["source_dicom"])
    if source not in snapshots or snapshots[source] != manifest["source_record"]["sha256"]:
        raise ValueError("Native cine lacks pinned original DICOM identity")
    cine = np.frombuffer(raw, dtype="uint8").reshape(shape)
    durations = np.asarray(manifest["frame_times_ms"], float)
    if durations.shape != (7,) or not np.isfinite(durations).all() or np.any(durations <= 0):
        raise ValueError("Positive per-frame acquisition durations required")
    timestamps = np.r_[0.0, np.cumsum(durations[:-1])]
    projection_path = trial / "plus1_heart_projection.npz"
    content, _ = read_bytes_snapshot(projection_path, expected_sha256=snapshots[projection_path])
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        length = archive["length_mm"].copy()
    if length.shape != (512, 512) or not np.isfinite(length).all() or np.any(length < 0):
        raise ValueError("Invalid fixed selected projection")
    mesh_path = local.stage("static_preflight") / "mesh_optimization.npz"
    mesh_bytes, _ = read_bytes_snapshot(mesh_path, expected_sha256=snapshots[mesh_path])
    selection = dict(
        schema="direct_user_selected_static_pose_v1",
        case_id=local.CASE,
        run_id="series_07",
        anchor_frame_index=0,
        selected_hypothesis_id="plus1",
        selected_region_levels=dict(R1="T8", R2="T9", R3="T10"),
        original_bone_json_levels_preserved=["T7", "T8", "T9"],
        source_human_message=USER_MESSAGE,
        selection_source="direct human instruction after viewing alternatives; not independent blinded truth",
        user_claims_this_mapping_correct=True,
        source_trial_checkpoint_sha256=APPROVED_TRIAL_CHECKPOINT,
        selected_camera_sha256=snapshots[camera_path],
        selected_matrix_sha256=snapshots[matrix_path],
        mesh_sha256=snapshots[mesh_path],
        source_report_sha256=snapshots[trial / "report.json"],
        anatomical_identity_verified=False,
        absolute_geometry_accepted=False,
        clinical_validation=False,
        real_patient_mesh_fit_executed=False,
        heart_motion_reconstructed=False,
        patient_true_3d_tre_mm=None,
    )
    assert_unchanged(snapshots)
    return dict(
        root=root,
        trial=trial,
        selection=selection,
        camera_bytes=camera_path.read_bytes(),
        matrix_bytes=matrix_path.read_bytes(),
        mesh_bytes=mesh_bytes,
        projection_bytes=content,
        cine=cine,
        length=length,
        timestamps=timestamps,
        durations=durations,
        manifest=manifest,
    ), snapshots


def make_material(context):
    selection = context["selection"]
    selection_hash = hashlib.sha256(_json_bytes(selection)).hexdigest()
    edge = visible_boundary(context["length"])
    overlay = np.zeros((512, 512, 4), dtype="uint8")
    overlay[edge] = [255, 115, 215, 255]
    frames = []
    for i, image in enumerate(context["cine"]):
        proposal = propose_heart_edge_points(image, context["length"])
        frames.append(
            dict(
                frame_index=i,
                timestamp_ms=float(context["timestamps"][i]),
                frame_duration_ms=float(context["durations"][i]),
                frame_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                image_url=_png_url(image),
                valid_row_intervals=detector_intervals(image),
                proposal=proposal,
            )
        )
    return dict(
        schema="selected_s7_visible_heart_material_v1",
        case_id=local.CASE,
        run_id="series_07",
        image_hw=[512, 512],
        selection_sha256=selection_hash,
        selected_camera_sha256=selection["selected_camera_sha256"],
        selected_region_levels=selection["selected_region_levels"],
        source_user_message=USER_MESSAGE,
        frames=frames,
        static_model_overlay_url=_png_url(overlay),
        initial_observations=[],
        default_model_overlay_visible=False,
        default_proposals_visible=False,
        heart_model_is_static=True,
        temporal_scope="7 sequential frames; no ECG, no full-cycle guarantee, no training/holdout assignment",
        nominal_coverage_ms=float(context["durations"].sum()),
        last_frame_start_ms=float(context["timestamps"][-1]),
        geometry_accepted=False,
        clinical_validation=False,
        heart_motion_reconstructed=False,
        suggestion_assisted=True,
        independent_blinded_truth=False,
    )


def code_snapshots():
    root = Path(__file__).resolve().parents[3]
    paths = [
        Path(__file__),
        Path(__file__).with_name("test_selected_heart_edge_pack.py"),
        root / "ctdr_pipeline/heart_mesh_motion/heart_edge_review.py",
        root / "tests/heart_mesh_motion/test_heart_edge_review.py",
        root / "tests/heart_mesh_motion/heart_edge_review.test.cjs",
        root / "web/heart_mesh_motion/edge_review.html",
        root / "web/heart_mesh_motion/edge_review.js",
        Path(__file__).with_name("bone_correspondence_review.js"),
    ]
    paths += [
        root / "ctdr_pipeline/heart_mesh_motion" / name
        for name in (
            "inputs.py",
            "contracts.py",
            "geometry.py",
            "reviewed_static_pose.py",
            "bone_local_match.py",
        )
    ]
    paths += [root / "experiments/heart_mesh_dynamic" / name for name in ("pyproject.toml", "uv.lock")]
    return {p: sha256(p) for p in paths}


def prepare(output_dir):
    root = Path(__file__).resolve().parents[3]
    trial = local.stage("conditional_static_s7")
    validate_output([trial], output_dir)
    context, snapshots = load_context()
    code = code_snapshots()
    material = make_material(context)
    output = reserve_output([trial], output_dir)
    write_json(
        output / "execution_frozen.json",
        dict(
            input_sha256={str(p): h for p, h in snapshots.items()},
            code_sha256={str(p): h for p, h in code.items()},
            mode="freeze_direct_user_selection_and_prepare_empty_heart_review",
            search_radius_px=24.0,
            gradient_quantile=0.8,
            no_optimization=True,
            no_new_frame_split=True,
        ),
    )
    (output / "selection.json").write_bytes(_json_bytes(context["selection"]))
    (output / "selected_camera_unaccepted.json").write_bytes(context["camera_bytes"])
    (output / "selected_ct_to_base_camera_lps_matrix.json").write_bytes(context["matrix_bytes"])
    (output / "mesh_reference.npz").write_bytes(context["mesh_bytes"])
    (output / "selected_static_heart_projection.npz").write_bytes(context["projection_bytes"])
    raw = _json_bytes(material)
    digest = hashlib.sha256(raw).hexdigest()
    (output / "data.js").write_text(
        "window.HEART_EDGE_B64="
        + json.dumps(base64.b64encode(raw).decode())
        + ";\nwindow.EXPECTED_SHA256="
        + json.dumps(digest)
        + ";\n",
        encoding="utf-8",
    )
    shared = Path(__file__).with_name("bone_correspondence_review.js")
    own = root / "web/heart_mesh_motion/edge_review.js"
    (output / "shared_core.js").write_bytes(shared.read_bytes())
    (output / "edge_review.js").write_bytes(own.read_bytes())
    html = (root / "web/heart_mesh_motion/edge_review.html").read_bytes()
    for token, path in ((b"__SHARED_SRI__", shared), (b"__HEART_SRI__", own)):
        html = html.replace(
            token, ("sha256-" + base64.b64encode(bytes.fromhex(code[path])).decode()).encode()
        )
    (output / "index.html").write_bytes(html)
    for i, image in enumerate(context["cine"]):
        Image.fromarray(image).save(output / f"frame_{i:04d}.png")
    sheet = Image.new("RGB", (1536, 630), "#12212d")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("msyh.ttc", 18)
    except OSError:
        font = ImageFont.load_default()
    draw.text(
        (12, 8),
        "已固定用户选定T8/T9/T10位姿；以下仅播放/显示原始XA，CT心脏模型仍静态",
        font=font,
        fill="white",
    )
    draw.text(
        (12, 38),
        "没有真实心缘目标或动态形变结果；请只描能确认的局部心缘，不沿模型照抄。",
        font=font,
        fill="#ffcf7a",
    )
    for column, index in enumerate((0, 3, 6)):
        draw.text(
            (512 * column + 12, 75),
            f"S7帧{index} · {context['timestamps'][index] / 1000:.3f}s",
            font=font,
            fill="white",
        )
        sheet.paste(Image.fromarray(context["cine"][index]).convert("RGB"), (512 * column, 108))
    sheet.save(output / "raw_temporal_reference.png")
    report = dict(
        case_id=local.CASE,
        status="selected_pose_frozen_awaiting_actual_visible_heart_review",
        display_material_sha256=digest,
        selected_hypothesis="plus1",
        selected_levels=["T8", "T9", "T10"],
        frame_count=7,
        frame_indices=list(range(7)),
        timestamps_ms=context["timestamps"].tolist(),
        nominal_coverage_ms=material["nominal_coverage_ms"],
        last_frame_start_ms=material["last_frame_start_ms"],
        has_ecg=False,
        full_cardiac_cycle_verified=False,
        human_heart_observations_received=0,
        proposal_counts=[len(f["proposal"]["points_xy_px"]) for f in material["frames"]],
        automatic_candidates_are_truth=False,
        no_new_train_holdout_split=True,
        original_patient_groups_unchanged=True,
        anatomical_identity_verified=False,
        absolute_geometry_accepted=False,
        clinical_validation=False,
        real_patient_mesh_fit_executed=False,
        heart_motion_reconstructed=False,
        patient_true_3d_tre_mm=None,
        input_sha256={str(p): h for p, h in snapshots.items()},
        code_sha256={str(p): h for p, h in code.items()},
    )
    write_json(output / "report.json", report)
    (output / "instructions.md").write_text(
        "# 固定T8/T9/T10研究位姿后的S7心缘复核\n\n"
        "用户已选 plus1；本页固定其相机和同一个心脏mesh，不重跑位姿，也不转移给S1/S2。\n\n"
        "1. 填复核人，暂停XA，先看0/3/6帧；只需少量可见弧段，不必补齐7帧。\n"
        "2. 在原图或放大图逐点描确实可见心缘；不同可见部分按“另起一段”，遮挡不连接。\n"
        "3. 切到“心内侧一点”，在这段心缘的心脏一侧点一点，用于确定局部前景方向；不是三维材料点。\n"
        "4. 选择实际可见性，确认可见才勾选。模糊/导管/肋骨/膈肌可画可选排除区；不确定或看不清也可保存。\n"
        "5. 每帧保存后再切帧。导出`s7_visible_heart_edges.json`并确认已下载，发回继续。可在空白页导入该文件续审。\n\n"
        "CT轮廓/自动梯度默认关闭，仅辅助，不是目标标签。XA播放时CT模型静止，不是已重建心跳。"
        "帧起始时间0–约0.8秒，名义覆盖约0.93秒，无ECG或完整心动周期证明。未知像素不是背景；没有独立心缘误差或真实三维TRE。\n",
        encoding="utf-8",
    )
    assert_unchanged(snapshots)
    assert_unchanged(code)
    write_json(
        output / "checkpoint.json",
        dict(
            input_sha256=report["input_sha256"],
            code_sha256=report["code_sha256"],
            output_sha256={str(p): sha256(p) for p in output.iterdir() if p.is_file()},
            original_data_and_old_results_preserved=True,
            git="No Git repository; fresh artifacts and SHA256 checkpoints.",
        ),
    )
    print("OUTPUT", output, flush=True)
    print("DISPLAY_SHA256", digest, flush=True)
    return report


def import_review(pack_dir, review_path, output_dir):
    validate_output([pack_dir, review_path], output_dir)
    pack_dir = Path(pack_dir).resolve()
    review_path = Path(review_path).resolve()
    cp, cp_hash = read_json_snapshot(pack_dir / "checkpoint.json")
    snapshots = {pack_dir / "checkpoint.json": cp_hash}
    for group in ("input_sha256", "code_sha256", "output_sha256"):
        if not cp.get(group):
            raise ValueError("Frozen review pack authority missing")
        for name, h in cp[group].items():
            path = Path(name)
            if sha256(path) != h:
                raise ValueError("Review pack source/code/renderer changed")
            snapshots[path] = h
    report, _ = read_json_snapshot(
        pack_dir / "report.json", expected_sha256=cp["output_sha256"][str(pack_dir / "report.json")]
    )
    data, _ = read_bytes_snapshot(
        pack_dir / "data.js", expected_sha256=cp["output_sha256"][str(pack_dir / "data.js")]
    )
    material = decode_material(data, report["display_material_sha256"])
    context, historical = load_context()
    snapshots.update(historical)
    if material != make_material(context):
        raise ValueError("Heart material differs from actual selected pose or native cine")
    material["display_material_sha256"] = report["display_material_sha256"]
    review, review_hash = read_json_snapshot(review_path)
    snapshots[review_path] = review_hash
    result = validate_heart_edge_review(review, material)
    assert_unchanged(snapshots)
    output = reserve_output([pack_dir, review_path], output_dir)
    original, _ = read_bytes_snapshot(review_path, expected_sha256=review_hash)
    (output / "review_original.json").write_bytes(original)
    write_json(output / "validated_heart_evidence.json", result)
    assert_unchanged(snapshots)
    write_json(
        output / "checkpoint.json",
        dict(
            input_sha256={str(p): h for p, h in snapshots.items()},
            code_sha256={str(p): h for p, h in code_snapshots().items()},
            output_sha256={str(p): sha256(p) for p in output.iterdir() if p.is_file()},
            real_patient_mesh_fit_executed=False,
            heart_motion_reconstructed=False,
        ),
    )
    print("OUTPUT", output, flush=True)
    print("SUMMARY", result["summary"], flush=True)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pack-dir", type=Path)
    parser.add_argument("--review-json", type=Path)
    args = parser.parse_args()
    if (args.pack_dir is None) != (args.review_json is None):
        parser.error("--pack-dir and --review-json must be paired")
    if args.review_json:
        import_review(args.pack_dir, args.review_json, args.output_dir)
    else:
        prepare(args.output_dir)

"""Conditional S2 frame 21 pose from the S2 to S7 region mapping. No clinical acceptance."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion.conditional_bone_pose import (
    DEFAULT_CONFIG,
    evaluate_records,
    fit_conditional_pose,
    sample_record,
)
from ctdr_pipeline.heart_mesh_motion.geometry import load_camera, project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import OUTPUT_ROOT as H
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    read_json_snapshot,
    reserve_output,
    sha256,
    write_json,
)
from ctdr_pipeline.heart_mesh_motion.reviewed_static_pose import (
    camera_in_original_ct,
    inplane_matrix,
)

from . import _rca_inputs as local
from .bone_pose_review import _mask_mesh, _snapshot_image, check_mask_geometry


def load_authorized_image(path, expected, snapshots):
    consumed = {}
    image = _snapshot_image(path, consumed)
    if consumed[path] != expected:
        raise ValueError("Actually consumed image bytes differ from frozen authority")
    snapshots[path] = expected
    return image


def validate_camera_physics(camera, calibration, source):
    iso = np.asarray(calibration["isocenter_lps_mm"], dtype=float)
    if iso.shape != (3,) or not np.isfinite(iso).all():
        raise ValueError("Finite initializer isocenter required")
    sdd = float(np.dot(camera.detector_center_lps_mm - camera.source_lps_mm, camera.n_lps))
    sod = float(np.linalg.norm(iso - camera.source_lps_mm))
    if (
        not np.allclose(
            camera.spacing_row_col_mm, source["imager_pixel_spacing_row_col_mm"], rtol=0, atol=1e-8
        )
        or not np.isclose(sdd, source["source_to_detector_mm"], rtol=0, atol=1e-6)
        or not np.isclose(sod, source["source_to_patient_mm"], rtol=0, atol=1e-6)
        or not np.isclose(calibration["sdd_mm"], sdd, rtol=0, atol=1e-6)
        or not np.isclose(calibration["sod_mm"], sod, rtol=0, atol=1e-6)
        or np.linalg.norm(np.cross(iso - camera.source_lps_mm, camera.n_lps)) > 1e-6
    ):
        raise ValueError("Effective camera vector geometry differs from frozen source physics")


XA = local.path("xa") if local.PROFILE else H / "unconfigured_xa"
DEPTH = local.path("depth") if local.PROFILE else H / "unconfigured_depth"
CONFIG = {**DEFAULT_CONFIG, "translation_bound_mm": 20.0}


def seed_translation(camera, centroid, fit):
    if fit["region_id"] != "R2" or fit["role"] != "fit":
        raise ValueError("Only the original R2 fit arc may initialize this case")
    xy = sample_record(fit)
    centre = 0.5 * (xy.min(0) + xy.max(0))
    uv, depth = project_lps(np.asarray([centroid]), camera)
    sid = (camera.detector_center_lps_mm - camera.source_lps_mm) @ camera.n_lps
    return ((centre - uv[0]) * camera.spacing_row_col_mm[::-1] * depth[0] / sid).tolist() + [0.0]


def fit_one(camera, surface, record):
    pivot = surface[2]
    seed = seed_translation(camera, pivot, record)
    shift = inplane_matrix(camera, seed, pivot)
    initialized = camera_in_original_ct(camera, shift)
    result = fit_conditional_pose(
        {record["structure_id"]: surface},
        initialized,
        [record],
        pivot,
        allow_unverified_hypothesis=True,
        config=CONFIG,
    )
    if result["final_parameters"] is None:
        raise ValueError("No projected R2 candidate")
    total = shift @ np.array(result["ct_to_base_camera_frame_lps_matrix"])
    verified = camera_in_original_ct(camera, total)
    v = surface[0]
    np.testing.assert_allclose(
        project_lps(v, verified)[0],
        project_lps(v @ total[:3, :3].T + total[:3, 3], camera)[0],
        atol=1e-8,
        rtol=0,
    )
    return dict(
        seed_uv_mm_roll_deg=seed,
        refinement_from_seed=result,
        total_lps=total.tolist(),
        camera=verified.to_dict(),
        geometry_accepted=False,
    )


def match(regions, correspondence, selection):
    if (
        regions["source_review_sha256"] != correspondence["source_review_sha256"]
        or correspondence["source_run"] != "series_02"
        or correspondence["source_frame_index"] != 21
        or correspondence["target_run"] != "series_07"
        or correspondence["target_frame_index"] != 0
    ):
        raise ValueError("Incompatible source or frames")
    levels = selection["selected_region_levels"]
    if levels != dict(R1="T8", R2="T9", R3="T10"):
        raise ValueError("Expected the frozen plus1 hypothesis")
    mapping = {o["source_region_id"]: o for o in correspondence["observations"]}
    if len(correspondence["observations"]) != 3 or set(mapping) != set(levels):
        raise ValueError("Incomplete correspondence")
    rows = []
    for r in regions["regions"]:
        rid = r["region_id"]
        if (
            r["run_id"] != "series_02"
            or r["frame_index"] != 21
            or r["source_split"] != ("fit" if rid == "R2" else "holdout")
            or mapping[rid]["review_state"] != "same_region_visible"
            or not r["source_identity_confirmed"]
        ):
            raise ValueError("Unconfirmed source or changed roles")
        rows.append(
            dict(
                region_id=rid,
                role=r["source_split"],
                arcs_xy_px=[r["xy_px"]],
                structure_id=levels[rid],
                historical_label=r["provisional_user_label"],
            )
        )
    if sorted(r["region_id"] for r in rows) != ["R1", "R2", "R3"]:
        raise ValueError("Missing or duplicate region")
    return sorted(rows, key=lambda r: r["region_id"])


def main(path):
    local.require_profile()
    snapshots = {}

    def get(p, authority=None):
        value, digest = read_json_snapshot(p, expected_sha256=authority[str(p)] if authority else None)
        snapshots[p] = digest
        return value

    authority = get(local.stage("s7_provisional_motion") / "checkpoint.json")["input_sha256"]
    rows = match(
        get(local.stage("bone_identity_audit") / "region_observations.json", authority),
        get(local.stage("bone_correspondence_evidence") / "review_original.json", authority),
        get(local.stage("selected_heart_edges_s7") / "selection.json", authority),
    )
    audit = get(local.path("preflight"))
    if audit["case_id"] != local.CASE or audit["source_links"]["series_02"]["status"] != "verified":
        raise ValueError("Wrong XA case or source")
    series = XA / "series_02"
    for filename in ("cine_u8.raw", "series_manifest.json", "series_02_calibration.json"):
        _, snapshots[series / filename] = read_bytes_snapshot(
            series / filename,
            expected_sha256=audit["assets"]["all_series/series_02/" + filename]["sha256"],
        )
    path_cal = series / "series_02_calibration.json"
    camera = load_camera(path_cal, image_hw=(512, 512), expected_sha256=snapshots[path_cal])
    validate_camera_physics(
        camera,
        get(path_cal, {str(path_cal): snapshots[path_cal]})["calibration"],
        get(series / "series_manifest.json", {str(k): v for k, v in snapshots.items()})[
            "source_record"
        ],
    )
    ct_file = DEPTH / "ct_series4_native_geometry.nii.gz"
    ct = load_authorized_image(ct_file, authority[str(ct_file)], snapshots)
    meshes = {}
    for i in range(6, 11):
        name = "T" + str(i)
        p = DEPTH / f"vertebrae_masks/vertebrae_{name}.nii.gz"
        image = load_authorized_image(p, authority[str(p)], snapshots)
        check_mask_geometry(ct, image)
        meshes[name] = _mask_mesh(image)
    del ct, image
    hypotheses = {
        f"T{i}": [dict(r, structure_id=f"T{i + j - 1}") for j, r in enumerate(rows)] for i in (9, 8, 7)
    }
    snapshots[Path(__file__)] = sha256(Path(__file__))
    assert_unchanged(snapshots)
    output = reserve_output([local.stage("s7_provisional_motion"), DEPTH, XA], path)
    frozen = dict(
        series="series_02",
        frame=21,
        primary="T9",
        key="level of R2",
        hypotheses=hypotheses,
        seed="align projected R2 vertebral centroid with R2 arc bounding box centre; no depth change",
        refinement=CONFIG,
        input_sha256={str(p): d for p, d in snapshots.items()},
        holdout_used_for_selection=False,
        absolute_geometry_accepted=False,
        clinical_validation=False,
    )
    write_json(output / "frozen.json", frozen)
    trials = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {
            name: pool.submit(fit_one, camera, meshes[name], recs[1])
            for name, recs in hypotheses.items()
        }
        for name, job in jobs.items():
            trials[name] = job.result()
            write_json(output / f"{name}_frozen.json", trials[name])
    for name, trial in trials.items():
        corrected = camera_in_original_ct(camera, trial["total_lps"])
        for key, cam in [("before", camera), ("after", corrected)]:
            trial[key] = evaluate_records(meshes, cam, hypotheses[name])
        np.testing.assert_allclose(
            trial["after"]["rows"][1]["mean_observed_arc_distance_px"],
            trial["refinement_from_seed"]["final_fit_loss_native_px"],
            rtol=0,
            atol=1e-6,
        )
        print(name, [r["mean_observed_arc_distance_px"] for r in trial["after"]["rows"]])
    assert_unchanged(snapshots)
    write_json(output / "report.json", dict(trials=trials, **frozen))
    write_json(output / "checkpoint.json", {p.name: sha256(p) for p in output.glob("*.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)

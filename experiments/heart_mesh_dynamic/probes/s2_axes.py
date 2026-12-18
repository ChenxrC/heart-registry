"""Sensitivity to the two signs inherited from a nearly frontal view."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from build_ct_dr_3d_viewer import OrientationCandidate, detector_basis
from ctdr_pipeline.heart_mesh_motion.conditional_bone_pose import evaluate_records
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
from ctdr_pipeline.heart_mesh_motion.reference_raster import render_hard

from . import _rca_inputs as local
from .s2_reanchor import (
    CONFIG,
    DEPTH,
    XA,
    _mask_mesh,
    fit_one,
    load_authorized_image,
)


def axis_camera(cam, cal, p, s):
    b = detector_basis(
        cal["dicom_primary_angle_deg"],
        cal["dicom_secondary_angle_deg"],
        OrientationCandidate(p, s, "patient_x", 0),
        cal["delta_primary_deg"],
        cal["delta_secondary_deg"],
    )
    source = np.asarray(cal["isocenter_lps_mm"]) - b.n_lps * cal["sod_mm"]
    return replace(
        cam,
        source_lps_mm=source,
        detector_center_lps_mm=source + b.n_lps * cal["sdd_mm"],
        u_lps=b.u_lps,
        v_lps=b.v_lps,
        n_lps=b.n_lps,
        geometry_accepted=False,
        provenance={**cam.provenance, "test_signs": [p, s]},
    )


def vessel_check(mask, centre):
    if not np.any(mask) or not np.any(centre):
        return None
    d = distance_transform_edt(~mask)[centre.astype(bool)]
    return dict(
        count=len(d),
        inside_pct=100 * float((d == 0).mean()),
        within10_pct=100 * float((d <= 10).mean()),
        median_outside_px=float(np.median(d)),
        p95_outside_px=float(np.percentile(d, 95)),
    )


def run(parent, dest):
    local.require_profile()
    check, digest = read_json_snapshot(parent / "checkpoint.json")
    prior, d = read_json_snapshot(parent / "report.json", expected_sha256=check["report.json"])
    snapshots = {
        parent / "report.json": d,
        parent / "checkpoint.json": digest,
        Path(__file__): sha256(Path(__file__)),
    }
    snapshots.update({Path(k): v for k, v in prior["input_sha256"].items()})
    assert_unchanged(snapshots)
    if prior["primary"] != "T9" or prior["refinement"] != CONFIG:
        raise ValueError("S2 trial mismatch")
    records = prior["hypotheses"]["T9"]
    path = XA / "series_02/series_02_calibration.json"
    cal = read_json_snapshot(path, expected_sha256=snapshots[path])[0]["calibration"]
    cam = load_camera(path, image_hw=(512, 512), expected_sha256=snapshots[path])
    choices = {"old": (-1, 1), "primary_flip": (1, 1), "secondary_flip": (-1, -1), "both_flip": (1, -1)}
    cams = {k: axis_camera(cam, cal, *pair) for k, pair in choices.items()}
    np.testing.assert_allclose(cams["old"].source_lps_mm, cam.source_lps_mm)
    meshes = {}
    for r in records:
        name = r["structure_id"]
        p = DEPTH / f"vertebrae_masks/vertebrae_{name}.nii.gz"
        meshes[name] = _mask_mesh(load_authorized_image(p, snapshots[p], snapshots))
    audit = local.path("preflight")
    authority, snapshots[audit] = read_json_snapshot(audit)
    vessel = XA / "series_02/temporal/temporal_centerlines_u8.raw"
    snapshots[vessel] = authority["assets"][
        "all_series/series_02/temporal/temporal_centerlines_u8.raw"
    ]["sha256"]
    path = local.stage("selected_heart_edges_s7") / "mesh_reference.npz"
    cp = local.stage("s7_provisional_motion") / "checkpoint.json"
    snapshots[path] = read_json_snapshot(cp, expected_sha256=snapshots[cp])[0]["input_sha256"][
        str(path)
    ]
    assert_unchanged(snapshots)
    out = reserve_output([parent, XA, DEPTH], dest)
    frozen = dict(
        axes=choices,
        role="R2 bone fit only; no automatic relabeling or promotion",
        other_checks="R1/R3, automated vessel pixel containment, not used for fit or independent truth",
        geometry_accepted=False,
        clinical_validation=False,
        primary="old",
        refinement=CONFIG,
        input_sha256={str(k): v for k, v in snapshots.items()},
    )
    write_json(out / "frozen.json", frozen)
    fits = {"old": prior["trials"]["T9"]}
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {
            name: pool.submit(fit_one, cam2, meshes["T9"], records[1])
            for name, cam2 in cams.items()
            if name != "old"
        }
        for name, job in jobs.items():
            fits[name] = job.result()
            write_json(out / f"{name}_frozen.json", fits[name])
    centre = np.frombuffer(
        read_bytes_snapshot(vessel, expected_sha256=snapshots[vessel])[0], "uint8"
    ).reshape(32, 512, 512)[21]
    with np.load(path) as mesh:
        v, faces = mesh["vertices_lps_mm"], mesh["faces"]
    for name, t in fits.items():
        current = CameraData(**t["camera"])
        t["after"] = evaluate_records(meshes, current, records)
        t["vessel_check"] = vessel_check(render_hard(v, faces, current, image_hw=(512, 512)), centre)
        print(name, [r["mean_observed_arc_distance_px"] for r in t["after"]["rows"]], t["vessel_check"])
    assert_unchanged(snapshots)
    write_json(out / "report.json", dict(**frozen, trials=fits))
    write_json(out / "checkpoint.json", {p.name: sha256(p) for p in out.glob("*.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.parent.resolve(), args.output)

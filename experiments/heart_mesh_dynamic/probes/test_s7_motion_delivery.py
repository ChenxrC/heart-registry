"""Delivery fixes preserve failures and immutable historical fitted vertices."""

import importlib
import json

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion.inputs import sha256


def api():
    return importlib.import_module("experiments.heart_mesh_dynamic.probes.s7_motion_delivery")


def test_null_residual_survives_contact_caption_without_a_fake_zero():
    result = dict(
        display_available=True,
        frame_status=["provisional"],
        native_metrics=[dict(mean_distance_px=None)],
    )
    decision = api().contact_decision(result, 0)
    assert decision["residual_px"] is None
    assert "不可评价" in decision["caption"]


def test_final_self_intersection_rejection_suppresses_all_delivery_overlays():
    result = dict(
        display_available=False,
        frame_status=["ok", "rejected_invalid_mesh_not_displayed"],
        native_metrics=[dict(mean_distance_px=2.0), dict(mean_distance_px=1.0)],
    )
    decision = api().contact_decision(result, 0)
    assert decision["overlay_allowed"] is False
    assert "拒绝" in decision["caption"]


def test_missing_synthetic_frame_does_not_disappear_from_aggregate():
    assert api().complete_mean([1.0, None, 2.0]) is None
    assert api().complete_mean([1.0, 3.0]) == 2.0
    assert api().complete_mean([]) is None


def test_rotation_only_bound_hit_is_reported_with_actual_frame_ids():
    p = np.zeros((3, 3))
    p[1, 2] = np.deg2rad(10)
    value = api().bound_hits(
        p, {}, dict(translation_mm=20.0, rotation_deg=10.0, scale_min=0.9, scale_max=1.1, local_mm=10.0)
    )
    assert value["rotation_frames"] == [1]
    assert value["translation_frames"] == []


def test_combined_physical_ffd_displacement_bound_is_not_coefficient_clipping():
    p = np.zeros((2, 6))
    p[0, 4:] = 5
    vectors = np.zeros((2, 3, 2))
    vectors[0, 0, :] = 1
    value = api().bound_hits(
        p,
        dict(vectors_lps=vectors),
        dict(translation_mm=20.0, rotation_deg=10.0, scale_min=0.9, scale_max=1.1, local_mm=10.0),
    )
    assert value["local_displacement_frames"] == [0]
    assert value["max_local_displacement_mm_by_frame"] == [10.0, 0.0]


def test_physical_local_motion_is_recovered_without_rebuilding_an_arbitrary_svd_basis():
    reference = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    predicted = np.array([[[2.0, 4.3, 0], [1.1, 3.0, 0]]])
    parameters = np.array([[2.0, 3.0, np.pi / 2, 0.1]])
    delta = api().physical_local_displacements(reference, predicted, parameters, np.zeros(3), np.eye(3))
    np.testing.assert_allclose(delta, [[[0.2, 0, 0], [0, -0.2, 0]]], atol=1e-12)


def historical_fixture(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    source = tmp_path / "source.py"
    source.write_text("# original", encoding="utf-8")
    archive = run / "code_snapshot/source.py"
    archive.parent.mkdir()
    archive.write_bytes(source.read_bytes())
    data = run / "motion.bin"
    data.write_bytes(b"actual fitted immutable bytes")
    cp = dict(
        input_sha256={},
        code_sha256={str(source): sha256(source)},
        output_sha256={str(archive): sha256(archive), str(data): sha256(data)},
    )
    path = run / "checkpoint.json"
    path.write_text(json.dumps(cp), encoding="utf-8")
    return run, source, archive, sha256(path)


def test_reexport_verifies_archived_optimization_code_even_after_current_code_changes(tmp_path):
    run, source, archive, pin = historical_fixture(tmp_path)
    source.write_text("# new exporter", encoding="utf-8")
    cp, snapshots = api().verify_historical_run(run, pin, workspace_root=tmp_path)
    assert snapshots[archive] == cp["code_sha256"][str(source)]
    archive.write_text("# tampered original", encoding="utf-8")
    with pytest.raises(ValueError):
        api().verify_historical_run(run, pin, workspace_root=tmp_path)


def test_reexport_does_not_accept_a_self_rehashed_replacement_checkpoint(tmp_path):
    run, source, archive, pin = historical_fixture(tmp_path)
    path = run / "checkpoint.json"
    cp = json.loads(path.read_text())
    cp["extra"] = "replacement"
    path.write_text(json.dumps(cp), encoding="utf-8")
    with pytest.raises(ValueError):
        api().verify_historical_run(run, pin, workspace_root=tmp_path)

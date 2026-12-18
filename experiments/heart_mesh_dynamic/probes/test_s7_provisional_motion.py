"""Authority and exported-geometry boundaries of the conditional S7 experiment."""

import importlib
from copy import deepcopy

import numpy as np
import pytest


def api():
    return importlib.import_module("experiments.heart_mesh_dynamic.probes.s7_provisional_motion")


def test_patient_configuration_is_frozen_without_reading_patient_scores():
    configs = api().frozen_configs()
    assert [c.model for c in configs] == ["static", "rigid_inplane", "ffd_inplane_radial"]
    assert (
        len({(c.resolutions, c.optimizer_budget, tuple(c.loss_weights.items())) for c in configs}) == 1
    )
    assert all(c.mode == "diagnostic_conditional" and c.allow_unaccepted_geometry for c in configs)
    assert all(c.split_id == "all_frames_development_no_holdout" for c in configs)


def test_derived_evidence_must_equal_revalidated_original():
    expected = dict(frames=[dict(frame_index=0)], clinical_validation=False)
    assert api().require_same_evidence(expected, deepcopy(expected)) == expected
    changed = deepcopy(expected)
    changed["frames"][0]["frame_index"] = 1
    with pytest.raises(ValueError):
        api().require_same_evidence(expected, changed)


def test_independent_native_edge_evaluation_never_reports_empty_model_as_perfect():
    observed = np.array([[10.0, 5.0], [10.0, 15.0]])
    missing = api().evaluate_native_edges(np.zeros((32, 32), bool), observed)
    assert missing["mean_distance_px"] is None
    assert missing["status"] == "insufficient_model_edge"
    mask = np.zeros((32, 32), bool)
    mask[4:17, 8:12] = 1
    value = api().evaluate_native_edges(mask, observed)
    assert value["mean_distance_px"] is not None
    assert value["is_independent_accuracy"] is False


def test_binary_geometry_export_roundtrips_exact_fitted_lps_vertices():
    source = np.arange(126, dtype=np.float32).reshape(2, 21, 3) / 3
    encoded = api().encode_float32(source)
    decoded = api().decode_float32(encoded, source.shape)
    np.testing.assert_array_equal(decoded, source)
    with pytest.raises(ValueError):
        api().decode_float32(encoded, (3, 21, 3))


def test_patient_report_cannot_claim_no_fit_after_actual_patient_optimization():
    report = api().execution_labels(fitted=True)
    assert report["real_patient_mesh_fit_executed"] is True
    assert report["absolute_geometry_accepted"] is False
    assert report["clinical_validation"] is False
    assert report["heart_motion_ground_truth_validated"] is False
    assert report["patient_true_3d_tre_mm"] is None


def test_permission_checks_happen_before_input_consumption(tmp_path):
    with pytest.raises(ValueError, match="explicit"):
        api().run(tmp_path / "output", allow_unaccepted_geometry=False, allow_provisional_edges=True)

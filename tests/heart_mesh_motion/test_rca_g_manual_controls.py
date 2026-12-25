"""Synthetic complete and incomplete exports. No images or DICOMs are used."""

import json

import numpy as np
import pytest

from tests.heart_mesh_motion.test_rca_g_manual import synthetic
from tools import rca_g_manual as manual
from tools import rca_g_manual_controls as controls


@pytest.fixture
def cams():
    return [
        dict(angles=[25, -11], pitch=[0.34, 0.30], sid=900, sod=650),
        dict(angles=[-38, 8], pitch=[0.28, 0.31], sid=950, sod=690),
    ]


@pytest.mark.parametrize("count", [2, 3, 5])
def test_fixed_cohort_and_reference_equality(cams, count):
    payload, keys = synthetic(cams, n=count, offset=10)
    result = controls.evaluate(payload, keys, cams)
    expected = manual.report(payload, keys, cams)
    assert result["status"] == "exploratory"
    assert result["counts"] == expected["counts"]
    assert len(result["rows"]) == count and "跨帧" in result["slot_note"]
    assert set(result["summary"]) == {
        "ridge",
        "normal",
        "ridge_0.1x",
        "ridge_10x",
        "A_to_B",
        "B_to_A",
    }
    for key in (
        "raw",
        "held",
        "delta_px",
        "improved_frames",
        "worse_frames",
        "shift_norm_mean_px",
        "shift_norm_max_px",
        "min_normal_eigenvalue_ratio",
    ):
        assert result["summary"]["ridge"][key] == expected[key]

    for mode, summary in result["summary"].items():
        nslots = 1 if "_to_" in mode else 2
        assert summary["frame_count"] == count
        assert summary["root_count"] == nslots * count
        assert summary["train_roots_per_fold"] == nslots * (count - 1)
        assert summary["held"]["mean_px"] < summary["raw"]["mean_px"]
        errors = []
        for pair, row in zip(keys, result["rows"], strict=True):
            assert pair == (row["s2_frame"], row["s3_frame"])
            trial = row["modes"][mode]
            slots = {mode[-1]} if "_to_" in mode else {"A", "B"}
            assert set(trial["roots"]) == slots
            assert 0 <= trial["normal_eigenvalue_ratio"] <= 1
            assert trial["shift_norm_px"] > 0
            assert trial["held_px"] == pytest.approx(
                np.mean([r["held_px"] for r in trial["roots"].values()]), abs=0.0001
            )
            errors.append(trial["held_px"])
        assert summary["held"]["mean_px"] == pytest.approx(np.mean(errors), abs=0.0001)

    def scalar_tree(value):
        if isinstance(value, dict):
            return all(scalar_tree(x) for x in value.values())
        return type(value) in (str, int, bool, float, type(None))

    assert all(scalar_tree(row) for row in result["rows"])
    assert scalar_tree(result["summary"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("choice", [None, "unclear", "different"])
def test_no_partial_cohort(cams, choice):
    payload, keys = synthetic(cams, offset=6)
    payload["pairs"][1]["branches"][0]["decision"] = choice
    result = controls.evaluate(payload, keys, cams)
    assert result["status"] == "unavailable"
    assert result["reason"] == "incomplete_two_slot_confirmation"
    assert result["counts"]["same"] == 2 * len(keys) - 1
    assert not result["rows"] and not result["summary"]


def test_gates_single_frame_and_malformed_input(cams):
    payload, keys = synthetic(cams, n=1)
    assert (
        controls.evaluate(payload, keys, cams)["reason"] == "insufficient_frame_pairs"
    )
    payload["pairs"][0]["branches"][0]["roots"][0] = None
    with pytest.raises(ValueError, match="Malformed"):
        controls.evaluate(payload, keys, cams)


@pytest.mark.parametrize("mode", ["ridge", "normal"])
def test_private_only_reads_training_coordinates(cams, mode):
    payload, keys = synthetic(cams, n=5, offset=10)
    confirmed, _ = manual.parse(payload, keys)
    train = keys[1:]
    shift = controls.fit_shift(cams, confirmed, train, mode)
    assert shift.shape == (2,) and shift[1] > 6
    confirmed[keys[0]] = None
    np.testing.assert_array_equal(
        shift, controls.fit_shift(cams, confirmed, train, mode)
    )
    for invalid in ([], keys, train + train, [(21, 22)]):
        with pytest.raises(ValueError, match="subset"):
            controls.fit_shift(cams, confirmed, invalid, mode)
    with pytest.raises(ValueError, match="mode|ridge"):
        controls.fit_shift(cams, confirmed, train, "A_to_B")


def test_normal_axis_and_sensitivity_to_ridge(cams):
    payload, keys = synthetic(cams, offset=11)
    confirmed, _ = manual.parse(payload, keys)
    train = keys[:-1]
    rays = [manual._camera(c) for c in cams]
    h = np.zeros((2, 2))
    b = np.zeros(2)
    for key in train:
        points = np.stack(list(confirmed[key].values()))
        distances, normals = manual._residual(rays, points, np.zeros(2))
        h += normals.T @ normals / 2
        b += normals.T @ distances[:, 1] / 2
    vals, axes = np.linalg.eigh(h)
    normal = controls.fit_shift(cams, confirmed, train, "normal")
    assert abs(axes[:, 0] @ normal) < 1e-10
    assert axes[:, 1] @ normal == pytest.approx(
        (axes[:, 1] @ b) / (vals[1] + manual.RIDGE)
    )
    row = controls.evaluate(payload, keys, cams)["rows"][-1]
    for name, factor in (("ridge_0.1x", 0.1), ("ridge", 1.0), ("ridge_10x", 10.0)):
        shift = np.linalg.solve(h + np.eye(2) * manual.RIDGE * factor, b)
        assert row["modes"][name]["shift_norm_px"] == round(
            float(np.linalg.norm(shift)), 4
        )


@pytest.mark.parametrize("source", ["A", "B"])
def test_slot_transfer_uses_only_source_on_other_frames(cams, source):
    payload, keys = synthetic(cams, n=4, offset=8)
    destination = "A" if source == "B" else "B"
    mode = source + "_to_" + destination

    def first_row():
        return controls.evaluate(payload, keys, cams)["rows"][0]["modes"][mode]

    reference = first_row()
    for i, pair in enumerate(payload["pairs"]):
        ignored = source if i == 0 else destination
        pair["branches"][int(ignored == "B")]["roots"][1][1] += 9
    assert first_row() == reference
    payload["pairs"][0]["branches"][int(destination == "B")]["roots"][0][1] += 11
    changed = first_row()
    assert changed["shift_norm_px"] == reference["shift_norm_px"]
    assert changed["held_px"] != reference["held_px"]

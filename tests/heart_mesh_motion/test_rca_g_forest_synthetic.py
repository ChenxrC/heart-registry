"""Known 3-D bend, limited observations and negative controls."""

import numpy as np
import pytest

from tools import rca_g_forest_synthetic as synthetic


@pytest.fixture(scope="module")
def report():
    return synthetic.build()


@pytest.fixture(scope="module", params=["cases", "guarded"])
def cases(report, request):
    return report[request.param]


def test_exact_roots_and_isometric_truth(cases):
    for case in cases.values():
        assert case["truth"]["max_abs_strain"] < 1e-10
        assert case["truth"]["max_root_gap_mm"] < 1e-10
        assert case["fitted"]["max_root_gap_mm"] < 1e-10
        assert case["fitted"]["max_abs_strain"] < 0.04
        assert case["optimization"]["final"] <= case["optimization"]["initial"]


def test_two_view_bend_improves_3d_and_unseen_view(cases):
    branches = cases["both"]["branches"]
    # Seed trunk is exact. Joint optimization should not move it much.
    assert branches["M"]["initial_rms_mm"] == 0
    assert branches["M"]["final_rms_mm"] < 0.25
    for k in ("B1", "B2"):
        b = branches[k]
        assert b["matched_views"] == 2
        assert min(b["counts_by_view"]) >= 10
        assert b["initial_rms_mm"] > 0.5
        for metric in ("rms_mm", "rms_px", "held_rms_px"):
            assert b[f"final_{metric}"] < 0.65 * b[f"initial_{metric}"]


def test_occluded_side_has_no_spurious_second_view(cases):
    two = cases["both"]["branches"]["B2"]
    one = cases["occluded"]["branches"]["B2"]
    assert one["counts_by_view"] == [12, 0]
    assert one["final_rms_mm"] > 1.5 * two["final_rms_mm"]
    assert one["final_view_rms_px"][0] < one["initial_view_rms_px"][0]
    for k in ("B1", "B2"):
        missing = cases["absent"]["branches"][k]
        assert missing["matched_exposures"] == 0
        assert missing["final_rms_mm"] == pytest.approx(
            missing["initial_rms_mm"], abs=0.01
        )


def test_asynchronous_two_view_is_not_simultaneous_support(cases):
    disjoint = cases["disjoint"]["branches"]["B2"]
    interrupted = cases["interrupted"]["branches"]["B2"]
    assert disjoint["matched_views"] == interrupted["matched_views"] == 2
    assert disjoint["counts_by_view"] == [5, 5]
    assert disjoint["paired_steps"] == 0
    assert disjoint["neighbor_supported_samples"] == 0
    assert interrupted["counts_by_view"] == [12, 8]
    assert interrupted["paired_steps"] == 8
    assert (
        0 < interrupted["neighbor_supported_samples"] < interrupted["matched_samples"]
    )
    assert interrupted["final_gap"]["rms_mm"] > 0


def test_guarded_and_raw_comparison_uses_identical_observations(report):
    for case in report["cases"]:
        for k, original in report["cases"][case]["branches"].items():
            guarded = report["guarded"][case]["branches"][k]
            for name in (
                "counts_by_view",
                "paired_steps",
                "initial_rms_mm",
                "initial_rms_px",
            ):
                assert original[name] == guarded[name]


def test_guard_requires_same_sample_and_nearby_other_view():
    layout, seed, _, _ = synthetic.phantom(nt=2)
    p = [synthetic.camera(angle) for angle in (-36, 36)]
    first = layout.index["B2"].start
    # The first exposure sees three points. A second view covers point 1
    # at +0.79 and point 2 at +0.81. Point 3 repeats only in the same view.
    clocks = np.array([[1, 0], [0.21, 0.79], [0.19, 0.81], [0.9, 0.1]])
    signals = [(v, i, None, None) for i, v in enumerate([0, 1, 1, 0])]
    groups = {}
    for e, ids in enumerate([[0, 1, 2], [0], [1], [2]]):
        stub = np.zeros((len(ids), 2))
        groups[e, "B2"] = (np.asarray(ids) + first, stub, stub)
    fit = synthetic.forest.TreeFit(
        layout, seed, p, clocks, signals, groups, guarded=True
    )
    _, exposure, _, _, _, weights = fit.data[0]
    np.testing.assert_allclose(weights[exposure == 0], [1, 0.25, 0.25])

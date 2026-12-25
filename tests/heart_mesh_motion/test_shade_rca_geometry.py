import json
import math
from itertools import combinations

import pytest

from build_ct_dr_3d_viewer import OrientationCandidate, detector_basis
from experiments.heart_mesh_dynamic.probes.shade_rca_geometry import geometry_report


def runs(*angles):
    return [
        dict(run_key=f"r{i}", series=i, angles_deg=list(a), frames=20, flags=[])
        for i, a in enumerate(angles, 1)
    ]


def test_pair_angles_match_project_camera_models():
    rows = runs((-45, 0), (-45, 30), (45, 30), (11.25, -23))
    pairs = geometry_report(rows)["pairs"]
    for mode, sign in (("patient_x", -1), ("rotated_u", 1)):
        candidate = OrientationCandidate(1, sign, mode, 0)
        axes = [detector_basis(*row["angles_deg"], candidate).n_lps for row in rows]
        for pair, (a, b) in zip(pairs, combinations(axes, 2), strict=True):
            angle = math.degrees(math.acos(min(1.0, abs(a @ b))))
            assert pair[mode + "_deg"] == pytest.approx(angle, abs=1e-8)


@pytest.mark.parametrize(
    "angles, failing_mode",
    [
        ([(45, 0), (45, 15), (0, 0)], "patient_x"),
        ([(0, 30), (13, 30), (60, 0)], "rotated_u"),
    ],
)
def test_every_pair_must_pass_both_conventions(angles, failing_mode):
    rows = runs(*angles)
    report = geometry_report(rows)
    pair = report["pairs"][0]
    assert (
        pair[failing_mode + "_deg"]
        < 12
        <= max(pair["patient_x_deg"], pair["rotated_u_deg"])
    )
    assert not pair["eligible"] and report["eligible_triple_count"] == 0
    assert report["best"] is None and report["alternatives"] == []
    assert geometry_report(rows, min_angle=10)["best"] is not None


def test_baseline_uses_the_smaller_angle_across_conventions():
    result = geometry_report(runs((-45, 0), (-45, 30), (45, 30)))
    best = result["best"]
    assert best["min_angle_deg"] == pytest.approx(21.090581, abs=1e-6)
    # Patient-x alone would select 2/3 at 90 degrees, but rotated-u gives 75.52.
    assert best["baseline"]["series"] == [1, 3]
    assert best["baseline"]["min_angle_deg"] == pytest.approx(86.159034, abs=1e-6)
    assert best["holdout_run_key"] == "r2"
    assert best["holdout_series"] == 2 and best["holdout_angles_deg"] == [-45, 30]


def test_ranked_alternatives_and_full_count_are_order_independent():
    rows = runs((-30, 0), (0, 0), (20, 0), (60, 0))
    result = geometry_report(rows, max_alternatives=2)
    assert result == geometry_report(reversed(rows), max_alternatives=2)
    assert result["eligible_triple_count"] == 4
    assert result["best"]["series"] == [1, 3, 4]
    assert result["best"]["min_angle_deg"] == 40
    assert [v["series"] for v in result["alternatives"]] == [[1, 2, 4], [2, 3, 4]]
    assert geometry_report(rows, max_alternatives=0)["alternatives"] == []


def test_exact_threshold_and_nearly_parallel_or_opposite_pairs():
    rows = runs((0, 0), (12, 0), (60, 0))
    assert geometry_report(rows)["best"]["min_angle_deg"] == 12
    for primary in (11.9999, 180, -179.999, 0):
        rows[1]["angles_deg"][0] = primary
        assert geometry_report(rows)["best"] is None


def test_excluded_runs_and_two_usable_views_never_make_a_triple():
    rows = runs((0, 0), (30, 0), (45, 0), (None, 0), (math.nan, 10))
    rows[2]["flags"] = ["short"]
    rows[0]["private_field"] = "do not export"
    result = geometry_report(rows)
    assert result["usable_run_count"] == 2 and result["best"] is None
    assert len(result["pairs"]) == 1 and result["pairs"][0]["eligible"]
    assert [v["run_key"] for v in result["excluded"]] == ["r3", "r4", "r5"]
    assert "do not export" not in json.dumps(result, allow_nan=False)
    assert rows[3]["flags"] == []
    assert geometry_report([])["pairs"] == []


def test_invalid_request_and_repeated_run_rejected():
    rows = runs((0, 0), (30, 10))
    with pytest.raises(ValueError, match="run keys"):
        geometry_report(rows + rows[:1])
    with pytest.raises(ValueError, match="min_angle"):
        geometry_report(rows, min_angle=math.nan)
    with pytest.raises(ValueError, match="max_alternatives"):
        geometry_report(rows, max_alternatives=-1)

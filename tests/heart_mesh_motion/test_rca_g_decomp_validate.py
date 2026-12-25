"""Synthetic exposure isolation and bifurcation transfer checks, without case data."""

import numpy as np
import pytest

from tools import rca_g_decomp_validate as val


def test_reject_reuse_across_train_test_even_when_pair_keys_differ():
    val.split(val.CORE[:2], val.CORE[2:])
    with pytest.raises(ValueError, match="disjoint"):
        val.split(val.CORE[:2], ((13, 21), (14, 22)))
    with pytest.raises(ValueError, match="disjoint"):
        val.split(val.CORE[:2], ((14, 20), (15, 21)))


def test_calibration_rejects_extra_data_or_precorrected_camera():
    train = val.CORE[:2]
    cases = {(2 + v, p[v]): None for p in train for v in (0, 1)}
    cameras = [dict(angles=None, sid=None, sod=None, pitch=None) for _ in range(2)]
    fold = val.TrainingOnly(None, None, cameras, cases, cases, dict.fromkeys(train))
    fold.marks[val.CORE[2]] = None
    with pytest.raises(ValueError, match="Unexpected exposure"):
        fold.calibrate(train)
    del fold.marks[val.CORE[2]]
    cameras[1]["fixed_detector_xy"] = [0.0, 0.0]
    with pytest.raises(ValueError, match="nominal"):
        fold.calibrate(train)


def test_source_input_filter_prevents_target_access():
    # Only the two source exposures exist. Any other lookup must fail.
    pair = val.CORE[:2]
    fake = {}
    for p in pair:
        stem = f"s2_f{p[0]}_"
        fake[stem + "ok"] = True
        fake[stem + "line"] = np.array([[50, 64], [205, 64]])
        fake[stem + "score"] = np.ones((240, 240))
    obs, scores = val.observations(fake, pair, (0,))
    assert set(obs) == set(scores) == {(2, 12), (2, 13)}
    scores[3, 19] = None
    with pytest.raises(ValueError, match="Source-only"):
        val.predict(None, None, None, None, pair, 0, obs, scores)


def test_target_prediction_scoring_denominators_and_direction():
    t = np.linspace(100.0, 300.0, 193)
    x = np.column_stack([t, t * 0 + 166, t * 0])

    def camera(y):
        return np.stack([y[:, :2], y[:, :2] + [0.0, 30.0]])

    class Fixed:
        def __init__(self, reference, modes, project, cases):
            self.x = reference
            assert (
                len(cases) == 2
                and len(cases[0]) == 1
                and set(cases[0]) == set(cases[1])
            )
            for frame in cases:
                v = next(iter(frame))
                line, score, weight = frame[v]
                assert weight == 1 and score == v
                np.testing.assert_allclose(line, camera(x)[v] + [0.0, 10.0 * v])

        def solve(self, name):
            return dict(points=np.stack([self.x] * 2), success=True)

    rows = {m: [] for m in val.METHODS}
    for fold, test in enumerate((val.CORE[2:], val.CORE[:2]), 1):
        predicted = {}
        measured = {}
        for v in (0, 1):
            obs = {(2 + v, k[v]): {"obs": camera(x)[v] + [0.0, 10.0 * v]} for k in test}
            measured.update(obs)
            predicted[v] = val.predict(
                Fixed, x, None, camera, test, v, obs, dict.fromkeys(obs, v)
            )
        # A shifted target click along the trunk has zero nearest-line error
        # but nonzero transfer error. A two-sided closest-point oracle fails here.
        marks = {
            k: camera(x)[:, [30, 120]].transpose(1, 0, 2) + [[0, 0], [5, 0]]
            for k in test
        }
        val.score_block(predicted, test, fold, measured, marks, rows)
    summary = val.aggregate(rows["fixed"])
    assert summary["n_targets"] == 8 and summary["n_forks"] == 16
    assert summary["target_mean_px"] == pytest.approx(5.0)
    assert summary["fork_mean_px"] == pytest.approx(5.0)
    assert summary["by_target"]["2"]["target_mean_px"] == pytest.approx(0.0)
    assert summary["by_target"]["3"]["target_mean_px"] == pytest.approx(10.0)
    with pytest.raises(ValueError, match="duplicated"):
        val.aggregate([*rows["fixed"][:-1], rows["fixed"][0]])
    reference = rows["fixed"]
    revised = [dict(r, target_px=0.0, fork_px=[4.0, 4.0]) for r in reversed(reference)]
    change = val.paired_change(revised, reference)
    assert change["pairs_better_both"] == 4
    assert change["target_gain_px"] == pytest.approx(5.0)
    assert change["fork_gain_px"] == pytest.approx(1.0)
    assert val.paired_change(reference, reference)["pairs_better_both"] == 0

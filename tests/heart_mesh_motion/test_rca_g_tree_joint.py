"""Synthetic CTA curves and detector measurements. No files or network."""

import json

import numpy as np
import pytest

from tools import rca_g_tree_joint as joint


@pytest.fixture
def synthetic():
    cams = {
        i: dict(angles=a, sid=900, sod=630, pitch=[0.31, 0.28])
        for i, a in [(2, [-38, 11]), (3, [25, -9])]
    }
    keys = [(1, 11), (2, 12), (3, 13), (4, 14)]
    t = np.linspace(-1, 1, 28)
    paths = {}
    for p in range(45, 70):
        f = (p - 57) / 12
        paths[p] = np.column_stack(
            [
                17 * t,
                5 * np.sin(np.pi * t) + 5 * f * np.cos(np.pi * t),
                4 * np.cos(np.pi * t) + 6 * f * np.sin(np.pi * t),
            ]
        )

    def project(x):
        q = np.stack([joint.proj.project(x, c) for c in cams.values()])
        q[1] += [0.0, 3.0]
        return q

    obs, confirmed = {}, {}
    for key, ph in zip(keys, [45, 69, 57, 69], strict=True):
        points = project(paths[ph])
        obs[key] = [[q] for q in points]
        confirmed[key] = dict(A=points[:, 7].copy(), B=points[:, 19].copy())
    return dict(
        manual_pairs=keys, cams=cams, paths=paths, confirmed=confirmed, manual_obs=obs
    )


def test_recovers_training_phases_and_reproduces_pooled_baseline(synthetic):
    s = synthetic
    private, report = joint.evaluate(s)
    assert list(private) == s["manual_pairs"]
    assert list(report["summary"]) == list(joint.MODES)
    assert [b["train_phases"] for b in report["folds"]] == [[57, 69], [45, 69]]
    assert [b["representative_phase"] for b in report["folds"]] == [57, 45]
    assert (
        report["summary"]["joint25"]["mean_px"]
        < report["summary"]["joint57"]["mean_px"]
    )
    assert report["summary"]["pooled57"]["delta_px"] == 0
    with joint.transfer.limit_threads():
        for block in report["folds"]:
            assert block["grid_count"] == 9
            fn, _, flag = joint.ref.train(
                list(s["cams"].values()),
                s["confirmed"],
                s["manual_obs"],
                s["paths"],
                block["train"],
                "ridge",
            )
            assert block["fits"]["pooled57"] == joint._flags(flag)
            baseline = []
            for key in block["test"]:
                project, phase = private[key]
                assert phase == block["representative_phase"]
                assert np.shape(project(s["paths"][phase])) == (2, 28, 2)
                base = joint.transfer.score_curve(s["paths"], fn, s["manual_obs"][key])
                baseline.append(base["modes"]["fixed"]["own"])
            assert block["summary"]["pooled57"]["mean_px"] == round(
                float(np.mean(baseline)), 4
            )
    json.dumps(report, allow_nan=False)
    with pytest.raises(TypeError):
        json.dumps(private)


def test_held_frame_data_can_never_move_train_pose(synthetic):
    s = synthetic
    keys = s["manual_pairs"]
    held = keys[0]
    train = keys[2:]

    def fit():
        # A missing held observation must be immaterial during training.
        with joint.transfer.limit_threads():
            return joint._train(
                s["paths"],
                list(s["cams"].values()),
                s["confirmed"],
                {k: s["manual_obs"][k] for k in train},
                train,
            )

    first, before = fit()
    s["confirmed"][held] = None
    s["manual_obs"][held][0][0] += 14
    second, after = fit()
    assert before == after
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a(s["paths"][57]), b(s["paths"][57]))


def test_native_target_order_and_one_way_selection(synthetic):
    paths = synthetic["paths"]
    cams = synthetic["cams"]

    def fn(curve):
        return [joint.proj.project(curve, cam) for cam in cams.values()]

    targets = [[fn(paths[49])[0]], [fn(paths[64])[1]]]
    row = joint._held(paths, [fn] * 3, targets)
    assert row["selected_by_source"] == [49, 64]
    expected = (
        joint._fixed(paths[64], fn, targets)[0],
        joint._fixed(paths[49], fn, targets)[1],
    )
    assert row["errors_px"]["joint25"] == list(expected)
    assert expected[0] != expected[1]
    targets[1] = [fn(paths[57])[1]]
    assert joint._held(paths, [fn] * 3, targets)["selected_by_source"] == [49, 57]


def test_phase_tie_and_train_only_quality_flags(synthetic, monkeypatch):
    calls = []

    def paired(paths, cameras, targets, phases):
        calls.append(phases)
        assert len(targets) == 4 and "fixed_detector_xy" in cameras[1]
        return None, dict(
            training_cost=1.0, converged=phases != (57, 57), at_bound=phases[0] == 57
        )

    s = synthetic
    monkeypatch.setattr(joint, "_paired", paired)
    _, info = joint._train(
        s["paths"],
        list(s["cams"].values()),
        s["confirmed"],
        s["manual_obs"],
        s["manual_pairs"][:2],
    )
    assert len(set(calls)) == 9 and info["train_phases"] == [57, 57]
    assert info["grid_unconverged"] == 1 and info["grid_at_bound"] == 3
    assert info["fits"]["joint57"] == dict(converged=False, at_bound=True)


def test_rejects_incomplete_grid_or_reused_frame(synthetic):
    s = synthetic
    s["manual_pairs"][-1] = (3, 14)
    with pytest.raises(ValueError, match="independent"):
        joint.evaluate(s)
    s["manual_pairs"][-1] = (4, 14)
    s["paths"][69] = s["paths"][69][:-1]
    with pytest.raises(ValueError, match="sampling"):
        joint.evaluate(s)
    s["paths"].pop(46)
    with pytest.raises(ValueError, match="grid"):
        joint.evaluate(s)

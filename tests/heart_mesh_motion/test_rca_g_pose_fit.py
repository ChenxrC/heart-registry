"""Synthetic-only checks for cross-fitted relative detector sensitivity."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pose(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_g_pose_fit

    return rca_g_pose_fit


@pytest.fixture
def study(pose):
    t = np.linspace(-1, 1, 40)
    path = np.column_stack([16 * t, 6 * np.sin(4 * t), 7 * np.cos(3 * t)])
    cams = [
        dict(angles=a, pitch=[0.30, 0.28], sid=900, sod=650)
        for a in ([25, 12], [-38, 6])
    ]
    a, b = [pose.proj.project(path, cam) for cam in cams]
    usable = {
        (f, f + 3): [[a + [0, 0.2 * f]], [b + [2, 13 + 0.1 * f]]]
        for f in [5, 4, 3, 2, 1]
    }
    return {57: path}, cams, usable


def test_shared_exact_g_transfer_and_private_output(pose, study):
    from rca_g_transfer import folds, limit_threads, score_curve, summarize, DOMAINS

    paths, cams, usable = study
    models, report = pose.evaluate(*study)
    assert report["status"] == "ok"
    assert [r["frames"] for r in report["rows"]] == sorted(usable)
    json.dumps(report, allow_nan=False)
    with pytest.raises(TypeError):
        json.dumps(models)
    curves = {p: paths[57] for p in DOMAINS["joint"]}
    original = []
    with limit_threads():
        for idx, (train, test) in enumerate(folds(sorted(usable))):
            pooled = [[line for t in train for line in usable[t][v]] for v in (0, 1)]
            fn, info = pose.proj.fit(paths[57], pooled, cams, [0, 1], False)
            for k in test:
                original.append(score_curve(curves, fn, usable[k]))
            for m, project in models[idx].items():
                if m == "joint":
                    expected, _ = pose.proj.fit(paths[57], pooled, cams, [0, 1], True)
                    np.testing.assert_allclose(project(paths[57]), expected(paths[57]))
                    continue
                np.testing.assert_allclose(project(paths[57])[0], fn(paths[57])[0])
                if m == "shared":
                    np.testing.assert_allclose(project(paths[57])[1], fn(paths[57])[1])
    summary = report["summary"]
    assert summary["shared"]["mean"] == summarize(original)["fixed"]["mean"]
    assert summary["shift"]["delta"] < 0
    for mode, entry in summary.items():
        if mode != "joint":
            assert entry["by_view"][0]["delta"] == 0
            assert entry["shift_disagreement_px"] >= 0
        else:
            assert entry["shift_disagreement_px"] is None
        assert entry["improved"] + entry["worse"] <= len(usable) * (
            2 if mode == "joint" else 1
        )
        for view in entry["by_view"]:
            assert view["in_preview_fraction"] == 1
            assert view["mean_px"] == pytest.approx(
                (view["ct_to_xa_px"] + view["xa_to_ct_px"]) / 2, abs=0.001
            )


def test_held_pair_does_not_change_model(pose, study):
    paths, cams, usable = study
    first, before = pose.evaluate(*study)
    pair = before["folds"][0]["test"][0]
    usable[pair][1][0] += [25, -16]
    second, after = pose.evaluate(*study)
    assert before["folds"][0] == after["folds"][0]
    for mode in pose.MODES:
        np.testing.assert_array_equal(
            first[0][mode](paths[57]), second[0][mode](paths[57])
        )
        assert before["rows"][0]["modes"][mode][1] != after["rows"][0]["modes"][mode][1]


def test_roll_uses_physical_pitch(pose):
    points = np.array([[255.5, 255.5], [256.5, 255.5]])
    out = pose._adjust(points, np.array([0.4, 0.2]), [1, 2, 90])
    np.testing.assert_allclose(out, [[256.5, 257.5], [256.5, 259.5]])


def test_requires_disjoint_folds(pose, study):
    paths, cams, usable = study
    one = usable[min(usable)]
    models, report = pose.evaluate(paths, cams, {(1, 2): one})
    assert not models and report["reason"] == "insufficient_pairs"
    with pytest.raises(ValueError, match="ordered"):
        pose.evaluate(paths, cams, {(1, 2): one, (2, 2): one})


def test_outside_field_keeps_complete_comparisons_only(pose, study, monkeypatch):
    fn = pose._relative

    def outside(*args):
        project, info, shift = fn(*args)

        def move(line):
            a, b = project(line)
            return [a, b + 512]

        return (move if args[-1] else project), info, shift

    monkeypatch.setattr(pose, "_relative", outside)
    _, report = pose.evaluate(*study)
    assert report["status"] == "unavailable"
    assert report["reason"] == "outside_preview"
    assert not report["summary"]
    assert len(report["excluded"]) == len(study[-1])
    assert all(r["outside_preview"] == ["rotation"] for r in report["excluded"])

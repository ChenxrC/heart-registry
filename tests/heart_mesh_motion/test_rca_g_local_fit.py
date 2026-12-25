"""No subject data. Synthetic single-view derivatives and guardrails."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools import rca_g_local_fit as local


def line():
    t = np.linspace(0.0, 1.0, 93)
    return np.column_stack(
        (80.0 * t - 40.0, 13.0 * np.sin(6.5 * t) + 4.0, 7.0 * np.cos(5.0 * t))
    )


def pinhole(x):
    return 250.0 + 3.8 * x[:, :2] / (1.0 + x[:, 2:3] / 610.0)


def orthographic(x):
    return 250.0 + 4.0 * x[:, :2]


def bump():
    curve = line()
    t = np.linspace(0.0, 1.0, len(curve))
    target = curve.copy()
    target[:, 1] += 3.0 * np.sin(2.0 * np.pi * t)
    return curve, target


@pytest.mark.parametrize("mode", ["shift", "rigid", "local"])
def test_exact_synthetic_match_is_stationary(mode):
    x = line()
    saved = x.copy()
    y, info = local.fit(x, pinhole, [pinhole(x)], mode)
    np.testing.assert_array_equal(saved, x)
    np.testing.assert_allclose(x, y, atol=1.0e-7)
    assert info["status"] == "ok" and info["converged"] and not info["at_bound"]
    assert set(info) == {
        "converged",
        "status",
        "max_mm",
        "length_change_pct",
        "at_bound",
        "strain_p95_pct",
    }
    assert all(isinstance(v, (str, float, bool)) for v in info.values())
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize("mode", ["shift", "rigid", "local"])
def test_scalar_objective_derivative(mode):
    x, target = bump()
    obs = pinhole(target) + [1.25, -2.58]
    limits, _, objective = local._objective(x, pinhole, [obs[:41], obs[47:]], mode)
    z = np.random.default_rng(712).uniform(-0.14, 0.14, len(limits)) * limits
    value, g = objective(z)
    assert np.isfinite(value)
    h = 1.0e-5
    fd = np.array(
        [
            (objective(z + e)[0] - objective(z - e)[0]) / (2.0 * h)
            for e in h * np.eye(len(limits))
        ]
    )
    np.testing.assert_allclose(g, fd, rtol=1.0e-4, atol=3.0e-6)


def test_translated_curve_cannot_hallucinate_unseen_depth():
    x = line()
    obs = orthographic(x) + [3.0, 9.0]
    y, info = local.fit(x, orthographic, [obs], "shift")
    assert info["converged"]
    assert 1.0 < info["max_mm"] < 4.0
    np.testing.assert_allclose(y[:, 2], x[:, 2], atol=1.0e-8)
    np.testing.assert_allclose(np.diff(y, axis=0), np.diff(x, axis=0), atol=1.0e-9)
    assert np.linalg.norm(orthographic(y) - obs) < 0.60 * np.linalg.norm(
        orthographic(x) - obs
    )


def test_curved_target_fit_respects_depth_and_strain_even_when_rigid_is_competitive():
    x, target = bump()
    obs = orthographic(target)
    score = local._image_loss(orthographic(x), [obs])
    errors = {}
    for mode in ("shift", "rigid", "local"):
        y, info = local.fit(x, orthographic, [obs], mode)
        assert info["converged"] and info["status"] == "ok"
        errors[mode] = score(orthographic(y))[0]
        assert info["max_mm"] < 8.0
        if mode == "rigid":
            assert info["strain_p95_pct"] < 1.0e-8
        if mode == "local":
            assert info["strain_p95_pct"] < 4.0
            assert np.linalg.norm(y - target) < np.linalg.norm(x - target)
            np.testing.assert_allclose(y[:, 2], x[:, 2], atol=0.5)
    assert max(errors["local"], errors["rigid"]) < errors["shift"]


def test_middle_bend_in_straight_vessel_requires_nonrigid_component():
    t = np.linspace(0.0, 1.0, 93)
    x = np.column_stack((80.0 * t - 40.0, np.zeros(len(t)), np.zeros(len(t))))
    y = x.copy()
    y[:, 1] = 3.0 * np.sin(np.pi * t) ** 2
    obs = orthographic(y)
    objective = local._image_loss(orthographic(x), [obs])
    errors = {}
    for mode in ("shift", "rigid", "local"):
        z, info = local.fit(x, orthographic, [obs], mode)
        assert info["converged"]
        errors[mode] = objective(orthographic(z))[0]
    assert errors["local"] < min(errors["shift"], errors["rigid"])


def test_crop_keeps_crossings_and_never_links_disjoint_observations():
    xy = np.array([[0.0, 190.0], [512.0, 190.0]])
    a, b, *_ = local._segments(xy)
    assert a[0, 0] == pytest.approx(62.0) and b[0, 0] == pytest.approx(450.0)
    pieces = [
        np.array([[62.0, 190.0], [98.0, 190.0]]),
        np.array([[399.0, 190.0], [449.0, 190.0]]),
    ]
    observed = local._image_loss(xy, pieces)
    assert observed(xy)[0] > 1.0
    full = local._image_loss(xy, [xy])
    assert full(xy)[0] < 1.0e-10
    assert full(xy + [0.0, 320.0])[0] > 20.0


@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "repeated",
        "nonfinite",
        "bad_project",
        "multi_project",
        "multi_observation",
        "bad_mode",
        "invisible",
    ],
)
def test_bad_inputs_retain_original_and_report_invalid(fault):
    x = line()
    obs = [pinhole(x)]
    project = pinhole
    mode = "local"
    if fault == "empty":
        obs = []
    if fault == "repeated":
        x[1] = x[0]
    if fault == "nonfinite":
        obs[0][3, 1] = np.nan
    if fault == "bad_project":

        def project(q):
            return np.zeros_like(q[:, :2])

    if fault == "multi_project":

        def project(q):
            return [pinhole(q), orthographic(q)]

    if fault == "multi_observation":
        obs = [obs, obs]
    if fault == "bad_mode":
        mode = "foo"
    if fault == "invisible":
        obs = [pinhole(x) + 610.0]
    y, result = local.fit(x, project, obs, mode)
    np.testing.assert_array_equal(y, x)
    assert not result["converged"] and result["status"] == "invalid_input"


@pytest.mark.parametrize(
    ("success", "status"), [(False, "not_converged"), (True, "rejected")]
)
def test_solver_failure_and_hard_limit_preserve_case_count(
    monkeypatch, success, status
):
    x = line()
    monkeypatch.setattr(
        local,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(
            x=np.full(3, 5.0), success=success, fun=1.0
        ),
    )
    y, info = local.fit(x, pinhole, [pinhole(x)], "shift")
    np.testing.assert_array_equal(y, x)
    assert info["status"] == status and not info["converged"] and info["at_bound"]

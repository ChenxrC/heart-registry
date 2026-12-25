"""Synthetic cameras and curves only. No study images, coordinates or files."""
import json

import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion.xa_curve_fit import (
    _curve_camera, _curve_metrics, _curve_objective, _curve_samples, fit_curve,
)
from ctdr_pipeline.heart_mesh_motion.xa_phase_compare import _project_pair


def camera(primary, secondary):
    a, b = np.radians([primary, secondary])
    n = np.array([np.sin(a), -np.cos(a)*np.cos(b), np.cos(a)*np.sin(b)])
    u = np.array([np.cos(a), np.sin(a)*np.cos(b), -np.sin(a)*np.sin(b)])
    v = np.array([0., -np.sin(b), -np.cos(b)])
    return dict(n=n.tolist(), u=u.tolist(), v=v.tolist(), f=[4400., 4430.],
                sid=1140., source=(-810*n).tolist())


def project(cam, trace):
    w = trace-cam["source"]
    return 255.5 + (w @ np.array([cam["u"], cam["v"]]).T)*cam["f"]/(w @ cam["n"])[:, None]


@pytest.fixture
def scene():
    cams = [camera(40, 0), camera(-30, 1), camera(18, 21)]
    t = np.linspace(0, 1, 151)
    world = np.column_stack([18*np.sin(1.45*np.pi*t), 10*np.cos(2*np.pi*t), 45*(t-.5)])
    return cams, world, [project(cam, world) for cam in cams]


def test_corrects_foreshortening_and_reports_blind_view(scene):
    cams, world, lines = scene
    result = fit_curve(cams, lines)
    assert result["before"].shape == result["after"].shape == (35, 3)
    assert result["projected_before"].shape == result["projected_after"].shape == (3, 35, 2)
    s = result["stats"]
    assert s["converged"] and not s["bound_hit"] and s["iterations"] > 0
    assert s["objective_after"] < s["objective_before"]
    assert len(s["views"]) == 3
    for v in s["views"]:
        assert v["after"]["mean_px"] < v["before"]["mean_px"]*.25
        assert v["after"]["p95_px"] < 1.
        assert set(v["before"]) == set(v["after"]) == {"mean_px", "p95_px", "p1_px", "p2_px"}
    json.dumps(s, allow_nan=False)
    for cam, line in zip(cams, lines):
        np.testing.assert_array_equal(line, project(cam, world))


def test_extension_keeps_parent_fixed_and_ignores_test_direction(scene):
    cams, world, lines = scene
    parent = world[0]+[.1,.5,-1.]
    a = fit_curve(cams,lines,root_xyz=parent)
    b = fit_curve(cams,[*lines[:2],lines[2][::-1]],root_xyz=parent)
    np.testing.assert_array_equal(a["after"][0],parent)
    np.testing.assert_array_equal(a["after"],b["after"])
    with pytest.raises(ValueError):
        fit_curve(cams,lines,root_xyz=[1,2])


def test_held_observations_and_camera_have_zero_effect_on_fit(scene):
    cams, _, lines = scene
    ref = fit_curve(cams, lines)
    moved = fit_curve(cams[:2]+[camera(-9, -15)], lines[:2]+[lines[-1]+[19., -15.]])
    for key in ("before", "after"):
        np.testing.assert_array_equal(ref[key], moved[key])
        np.testing.assert_array_equal(ref["projected_"+key][:2], moved["projected_"+key][:2])
    for key, value in ref["stats"].items():
        if key == "views":
            assert value[:2] == moved["stats"][key][:2] and value[2] != moved["stats"][key][2]
        else:
            assert value == moved["stats"][key]


def test_locked_junctions_and_native_projection_convention(scene):
    cams, _, lines = scene
    lines[1] = np.repeat(lines[1]+[50., 29.], 2, axis=0)
    result = fit_curve(cams, lines, count=25, pin_ends=True)
    np.testing.assert_array_equal(result["before"][[0,-1]], result["after"][[0,-1]])
    for i, label in ((0,"p1_px"), (-1,"p2_px")):
        err, _ = _project_pair(cams, np.array([line[i] for line in lines]))
        assert result["stats"]["views"][2]["after"][label] == pytest.approx(np.linalg.norm(err))
    # Common root with an independent, shorter side branch.
    branch = fit_curve(cams, [line[:50] for line in lines], count=13, pin_ends=True)
    np.testing.assert_allclose(result["after"][0], branch["after"][0], atol=1.e-8)


def test_exact_gradient_of_bidirectional_loss(scene):
    cams, world, lines = scene
    count = 11
    pair = [_curve_camera(c) for c in cams[:2]]
    arc = [_curve_samples(line, count) for line in lines[:2]]
    targets = [_curve_samples(line, 2*count-1) for line in lines[:2]]
    initial = world[::15]
    x = initial + np.random.default_rng(1729).normal(scale=.3, size=initial.shape)

    def fun(z):
        return _curve_objective(z, initial, pair, targets, arc)

    _, grad = fun(x)
    diff = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[index] = 1.e-5
        diff[index] = (fun(x+step)[0]-fun(x-step)[0])/2.e-5
    np.testing.assert_allclose(grad, diff, atol=2.e-5, rtol=1.e-5)


def test_segment_metrics_and_degenerate_input(scene):
    cams, _, lines = scene
    p = np.array([[4., 8.], [4., 108.]])
    q = np.array([[12., 8.], [12., 13.], [12., 108.]])
    assert _curve_metrics(p, q) == dict(mean_px=8., p95_px=8., p1_px=8., p2_px=8.)
    with pytest.raises(ValueError):
        fit_curve([cams[0], cams[0], cams[2]], lines)
    with pytest.raises(ValueError):
        fit_curve(cams, [np.zeros_like(lines[0]), *lines[1:]])
    with pytest.raises(ValueError):
        fit_curve(cams, lines, count=2)
    with pytest.raises(ValueError):
        fit_curve(cams, [lines[0]*np.nan, *lines[1:]])

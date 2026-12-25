"""Only synthetic projections. The held target must never drive source fitting."""

import json
import numpy as np
import pytest

from tools import rca_g_local_eval as ev


def line():
    t = np.linspace(-1.0, 1.0, 49)
    return np.stack([t * 30, 4 * t**2, 2 * np.sin(t * 2)], 1)


def projection(x):
    return [x[:, [0, k]] * 4.0 + 250 for k in (1, 2)]


def paths():
    return {
        p: line() + np.array([0.0, (p - 57) / 5.0, (45 - p) / 6.0])
        for p in range(45, 70)
    }


def test_phase_selection_cannot_peek_at_other_view():
    curves = paths()
    for view, phase in enumerate((45, 69)):
        source = [projection(curves[phase])[view]]
        choice, outs = ev.single(
            curves, lambda q: projection(q)[view], source, "measured", ev.MODES
        )
        assert choice == phase
        chosen, y = ev.single(
            curves, lambda q: projection(q)[view], source, "fixed", ("base",)
        )
        assert chosen == 57
        np.testing.assert_array_equal(y["base"][0], curves[57])
        for result, _ in outs.values():
            np.testing.assert_allclose(result, curves[phase], atol=1.0e-6)


def test_target_score_changes_with_held_data_only():
    x = line()
    q = projection(x)
    obs = [[p.copy()] for p in q]
    pts = np.stack([a[[10, 29]] for a in q], axis=1)
    info = dict(status="ok", converged=True, at_bound=False)

    def check():
        return ev.evaluate(x, x, projection, obs, pts, 0, info)

    same = check()
    obs[1][0][:, 1] += 12.0
    pts[:, 1, 1] += 12.0
    bad = check()
    assert same["held_px"] == 0 and bad["held_px"] > 10.0
    assert same["source_px"] == bad["source_px"] == 0
    assert bad["cross_px"] == bad["fixed_px"] == [12.0, 12.0]
    assert min(bad["segments_px"]) > 10.0
    assert "paths" not in json.dumps(bad, allow_nan=False)


def test_measured_daughter_can_move_to_a_new_index_at_different_phase():
    x = line()
    y = x + np.array([1.0, 2.0, 3.0])
    arm = dict(
        name="synthetic",
        primary=True,
        paths={
            45: np.stack([x[4], x[4] + [0, 7, 0]]),
            57: np.stack([x[7], x[7] + [0, 7, 0]]),
        },
    )
    assert not ev.daughters([arm], 69, x, y)
    for phase, i in [(45, 4), (57, 7)]:
        output = ev.daughters([arm], phase, x, y)
        np.testing.assert_allclose(output[0]["paths"][phase][0], y[i])
    arm["paths"][45] += 2.0
    with pytest.raises(ValueError, match="Detached"):
        ev.daughters([arm], 45, x, y)

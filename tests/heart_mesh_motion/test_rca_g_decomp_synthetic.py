"""Exercise the analytic synthetic control without reading any imaging files."""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates
from tools import rca_g_decomp_synthetic as synth


def test_nonplanar_curve_and_independent_bends():
    x = synth.reference()
    np.testing.assert_allclose(x.mean(0), 0.0, atol=1.0e-12)
    assert np.linalg.matrix_rank(x) == 3
    assert 110 < np.linalg.norm(np.diff(x, axis=0), axis=1).sum() < 140
    assert synth.mode_overlap() < 0.4
    for p, amp in [(-1.0, 0.0), (0.7, 0.4), (0.0, -0.8)]:
        y = synth.bend(x, p, amp)
        np.testing.assert_allclose(y.mean(0), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(x.T @ y, y.T @ x, atol=1e-9)
        assert np.linalg.norm(y - x) > 1.0


@pytest.mark.parametrize("scenario", synth.SCENARIOS)
def test_material_lengths_and_metrics(scenario):
    x, modes, pts, truth = synth.trajectory(scenario)
    assert x.shape == (193, 3) and modes.shape == (2, 193, 3)
    assert pts.shape == (8, len(x), 3)
    length = np.linalg.norm(np.diff(pts, axis=1), axis=2)
    ref = np.linalg.norm(np.diff(x, axis=0), axis=1)
    np.testing.assert_allclose(length, np.broadcast_to(ref, length.shape), atol=1e-12)
    ideal = dict(points=pts, success=True, **truth)
    metrics = synth.compare(ideal, pts, truth)
    assert metrics.pop("success")
    assert set(metrics.values()) == {0.0}
    metrics = synth.compare(dict(ideal, points=pts + [0.0, 3.0, 4.0]), pts, truth)
    assert metrics["rms_mm"] == pytest.approx(5.0)
    if scenario == "phase":
        np.testing.assert_allclose(pts[[6, 2]], x + modes, atol=1.0e-10)
    if scenario in ("phase", "local"):
        np.testing.assert_allclose(pts.mean(1), 0.0, atol=1.0e-11)


def test_observations_and_negative_control():
    _, _, pts, _ = synth.trajectory("mixed")
    cases = synth.observations(pts)
    shifted = synth.observations(pts, asynchronous=True)
    for i, (a, b) in enumerate(zip(cases, shifted, strict=True)):
        for v in (0, 1):
            line, soft, w = a[v]
            assert w == 1.0 and soft.shape == (240, 240) and line.shape == (193, 2)
            pixel = (line - 61.5) * (240 / 388) - 0.5
            assert pixel.min() > 0 and pixel.max() < 239
            assert (
                np.quantile(map_coordinates(soft, pixel.T[::-1], order=1), 0.01) > 0.93
            )
            for item, expected in zip(
                b[v][:2], cases[(i + v) % len(pts)][v][:2], strict=True
            ):
                np.testing.assert_array_equal(item, expected)
        assert not np.array_equal(a[1][0], b[1][0])

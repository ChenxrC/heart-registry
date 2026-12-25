"""Synthetic probability movies. No images or stored scores."""

import json

import numpy as np
import pytest

from tools.rca_g_recurrence import _select, assess


def movie(period, frames=36):
    cine = np.zeros((frames, 240, 240), np.float32)
    for j, image in enumerate(cine):
        a = 2 * np.pi * (j % period) / period
        x = 70 + int(round(15 * np.cos(a)))
        y = 50 + int(round(8 * np.sin(a)))
        image[y : y + 110, x : x + 8] = 0.96
        image[y : y + 8, x : x + 73] = 0.79
        image[50:160, 176:187] = 0.7
        image *= 0.50 + 0.5 * j / frames
    return cine


@pytest.mark.parametrize("k", [4, 5, 6, 7, 9, 12])
def test_exact_lag_with_contrast_ramp_and_stationary_structure(k):
    a = movie(k)
    before = a.copy()
    out = assess(a)
    assert out["period"] == k
    assert out["status"] == "exploratory"
    assert out["peak"] > 0.99
    assert min(out["half_margins"]) > 0
    assert out["paired"] == len(a) - k - 1
    assert set(out["harmonics"]) == set(range(2 * k, 13, k))
    np.testing.assert_array_equal(a, before)
    json.dumps(out, allow_nan=False)


def test_missing_frames_not_compressed():
    a = movie(7)
    a[[2, 8, 21]] = 0
    out = assess(a)
    assert out["eligible"] == 33 and out["period"] == 7
    assert out["paired"] == 20


@pytest.mark.parametrize("period", [2, 3])
def test_reject_short_period_despite_harmonics(period):
    out = assess(movie(period))
    assert out["period"] is None and out["peak_lag"] == period
    assert out["status"] == "short_alias" and out["harmonics"]


def test_competing_unrelated_peaks():
    def row(k, value):
        return dict(lag=k, peak=value, margin=0.15, halves=[0.11, 0.19], both=True)

    assert _select([row(4, 0.77), row(7, 0.78)])[3] == "competing_peak"
    best, _, _, status = _select([row(4, 0.6), row(8, 0.9)])
    assert best["lag"] == 8 and status == "exploratory"
    row_a = row(7, 0.95)
    row_a["halves"][0] = -0.01
    assert _select([row_a])[3] == "no_stable_peak"


def test_blank_static_and_nonperiodic():
    cine = movie(1)
    assert assess(cine)["status"] == "too_little_change"
    assert assess(cine * 0)["period"] is None
    assert assess(movie(7, frames=7))["period"] is None
    assert assess(movie(7, frames=13))["period"] is None
    assert assess(movie(16))["period"] is None
    noise = np.random.default_rng(82).random(cine.shape, dtype=np.float32)
    assert assess(noise)["period"] is None


def test_invalid_input():
    a = movie(7, frames=3)
    for bad in (a[0], a[:0], a[:, 1:], a.astype(np.uint8), a * 2, a * np.nan):
        with pytest.raises(ValueError):
            assess(bad)

"""Native XA image-clock diagnostics, using synthetic data only."""

import numpy as np
import pytest

from tools import rca_g_pulse_period as pulse


def test_known_periods_include_short_and_long_cycles_with_missing_frames():
    rows = pulse.synthetic()
    assert {row["truth"] for row in rows} == {3, 4, 4.15, 8}
    assert max(row["error"] for row in rows) < 0.08


def test_drift_and_low_sample_count_do_not_imply_recurrence():
    t = np.arange(1, 18)
    assert pulse.scan(t, 2 + t * 0.2 + t * t * 0.007) is None
    assert pulse.scan(t[:7], np.sin(t[:7])) is None
    assert pulse.candidates(t, np.ones(len(t))) == {}


def test_short_harmonic_does_not_force_a_four_step_period():
    t = np.arange(1, 26)
    y = np.cos(2 * np.pi * t / 4) + 1.35 * np.sin(2 * np.pi * t / 8)
    results = pulse.candidates(t, y)
    assert results["4+8"]["blocked_gain"] == pytest.approx(1)
    assert results["4"]["blocked_gain"] < results["4+8"]["blocked_gain"]
    assert pulse.candidates(t[:13], y[:13])["8"]["blocked_gain"] is None


def test_missing_sample_is_not_counted_as_a_velocity_interval():
    t = np.arange(1, 21)
    y = np.sin(t * np.pi / 2)
    y[4] = np.nan
    result = pulse.summary(t, y)
    assert result["position"]["n"] == 19
    assert result["velocity"]["n"] == 17


def test_detects_sustained_pan_but_not_an_isolated_shift():
    frame = np.random.default_rng(9).normal(size=(240, 240)).astype(np.float32)
    images = np.stack(
        [np.roll(frame, k, axis=1) for k in [0, 10, 10, 10, 2, -6, -14, -14]]
    )
    shifts = pulse.detect_pan(images)
    assert len(shifts) == 1
    assert shifts[0]["start"] == 4 and shifts[0]["end"] == 7
    assert shifts[0]["median_px"] == pytest.approx(8 * pulse.SCALE, abs=0.25)


def test_edge_censoring_and_background_do_not_imply_full_tracks():
    score = np.zeros((3, 240, 240), dtype=np.float32)
    score[0, :, 21:28] = 1
    score[1, :, :7] = 1
    score[2, 90:100, 15:21] = 1
    x, support, edge = pulse.corridor(score)
    assert x[0] == 24 and edge[0] == 0
    assert edge[1] == 1
    assert np.isnan(x[2]) and support[2] < 0.2


def test_translation_removed_and_weak_pair_rejected():
    line = np.column_stack((np.arange(10), np.zeros(10)))
    seg = {}
    for i in (1, 2):
        key = f"s3_f{i}_"
        seg[key + "full"] = line + i * np.array([3, 4])
        seg[key + "valid"] = np.ones(10, bool)
        seg[key + "ok"] = True
    valid = pulse.pair(seg, 3, 1, 2)
    assert valid["displacement_px"] == pytest.approx(5 * pulse.SCALE)
    assert valid["centered_px"] == pytest.approx(0)
    seg["s3_f1_valid"][:6] = False
    weak = pulse.pair(seg, 3, 1, 2)
    assert not weak["reliable"] and "centered_px" not in weak

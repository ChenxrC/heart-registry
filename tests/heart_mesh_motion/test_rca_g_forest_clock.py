"""Image-only timing invariants. No study data or fitted geometry required."""

import numpy as np
import pytest

from tools import rca_g_forest_clock as clock


def test_subframe_delay_and_clock_drift():
    cases = clock.synthetic()["cases"]
    assert {np.sign(c["lag"]) for c in cases} == {-1, 0, 1}
    assert any(c["rate"] != 1 for c in cases)
    assert max(c["mae_frames"] for c in cases) < 0.2


def test_velocity_interpolation_never_bridges_a_gap():
    values, ok = clock.sample(
        np.array([1.2, 1.5, 2, 2.5, 2.51, 3.5, 4.49, 4.5, 5]),
        np.array([1.5, 2.5, 4.5]),
        np.array([-4.0, 2.0, 3.0]),
    )
    np.testing.assert_array_equal(
        ok, [False, True, True, True, False, False, False, True, False]
    )
    np.testing.assert_allclose(values[ok], [-4, -1, 2, 3])


def test_image_gate_rejects_weak_and_edge_profiles():
    p = np.column_stack((np.full(100, 120), np.arange(100) + 50))
    image = np.full((240, 240), 120, dtype=np.uint8)
    assert not clock.contrast(image, p).any()
    image[:, 119:122] = 30
    assert clock.contrast(image, p).all()
    image[:, :3] = 30
    assert not clock.contrast(image, p - [119, 0]).any()
    segments = dict(
        s2_f1_ok=True, s2_f1_full=p, s2_f1_valid=np.ones(100, bool), s2_f2_ok=False
    )
    rows, traces = clock.read_view(np.stack((image, image)), segments, 2)
    assert list(traces) == [1]
    clock.mapped(rows[1], None, None, [None], None)
    assert rows[1]["s3"] is None and not rows[1]["usable"]


def test_no_false_motion_on_flat_or_missing_traces():
    p = np.column_stack((np.full(100, 120), np.arange(100) + 50))
    m = np.ones(100, bool)
    with pytest.raises(ValueError, match="Insufficient motion"):
        clock.motion({t: (p, m, m) for t in range(8)})
    with pytest.raises(ValueError, match="Not enough consecutive"):
        clock.motion({t: (p, m, m) for t in range(0, 12, 2)})


def test_periodic_alias_is_not_a_trusted_match():
    # Equal-cost alignments one beat apart must be rejected even with clear images.
    def periodic(n):
        return {
            "intervals": [
                {"from": t, "signed": np.sin(np.pi * t / 2)} for t in range(1, n)
            ]
        }

    views = {2: periodic(10), 3: periodic(22)}
    candidates = clock.search(*(clock.signal(v) for v in views.values()))
    assert candidates[0].cost == pytest.approx(candidates[1].cost)
    frames = [dict(frame=t, ok=True, dark_fraction=1, fast=False) for t in range(1, 23)]
    row = frames[4].copy()
    clock.mapped(row, frames, views, candidates, [candidates[0]])
    assert not row["usable"] and "跨拍" in row["reason"]


def test_missing_target_bracket_rejected():
    row = dict(frame=12, ok=True, dark_fraction=1)
    frames = [dict(frame=t, ok=t != 19) for t in range(1, 27)]
    clock.mapped(row, frames, None, [clock.Clock(12, 18.2, 1, 0)], [])
    assert row["s3"] == 18.2 and not row["usable"]
    frames[18]["ok"] = True
    clock.mapped(row, frames, {3: {"intervals": []}}, [clock.Clock(12, 18.2, 1, 0)], [])
    assert not row["usable"] and "公共" in row["reason"]


def test_delayed_images_and_segmented_motion_end_to_end():
    def trace(view, n, lag):
        images = np.full((n, 240, 240), 125, dtype=np.uint8)
        segments = {}
        for t in range(1, n + 1):
            z = t - lag
            x = 120 + 9 * np.sin(0.87 * z) + 4 * np.cos(0.45 * z)
            key = f"s{view}_f{t}_"
            segments[key + "full"] = np.column_stack(
                (np.full(140, x), np.arange(140) + 50)
            )
            segments[key + "valid"] = np.ones(140, bool)
            segments[key + "ok"] = True
            images[t - 1, :, round(x) - 2 : round(x) + 3] = 60
        return clock.read_view(images, segments, view)

    a, traces_a = trace(2, 15, 0)
    b, traces_b = trace(3, 21, 2.25)
    views, candidates, checks = clock.estimate({2: traces_a, 3: traces_b})
    assert candidates[0].at(6) == pytest.approx(8.25, abs=0.12)
    for row in a + b:
        row["fast"] = False
    clock.mapped(a[5], b, views, candidates, checks)
    assert a[5]["usable"] and a[5]["stable_fraction"] == 1

"""Motion controls with synthetic texture only."""

from pathlib import Path
import numpy as np
import pytest
import cv2


@pytest.fixture
def motion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_g_background_motion as module

    return module


def test_background_motion_native_units(motion):
    image = np.random.default_rng(17).integers(0, 255, (240, 240), dtype=np.uint8)
    rolled = cv2.warpAffine(image, np.array([[1.0, 0, 2], [0, 1, -3.0]]), (240, 240))
    score = np.zeros_like(image, dtype=np.float32)
    score[100:135, 80:133] = 1.0
    a, b = motion._input(image, score), motion._input(rolled, score)
    assert not a[1][95, 95]
    report, private = motion.estimate(a, b)
    assert report["passed"]
    assert report["held_p50_px"] < 0.2
    np.testing.assert_allclose(private, np.array([2, -3]) * 388 / 240, atol=0.05)


def test_blank_has_no_shift(motion):
    img = np.zeros((240, 240), dtype=np.uint8)
    a = motion._input(img, img)
    r, v = motion.estimate(a, a)
    assert v is None and not r["passed"] and r["shift_px"] is None


def test_train_only_fit_with_bad_holdout(motion, monkeypatch):
    p = np.array(
        [(x, y) for x in range(15, 231, 22) for y in range(17, 230, 33)], float
    )
    train = np.floor(p / 36).sum(1) % 2 == 0
    q = p.copy()
    q[~train, 0] += 4
    monkeypatch.setattr(motion, "_flow", lambda a, b: (p, q))
    r, v = motion.estimate(None, None)
    assert v is None and not r["passed"]
    assert r["held_p50_px"] > 5 and r["inliers"][1] == 0

"""Synthetic background checks. No SSH, source inventory, or clinical input."""

from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest


@pytest.fixture
def bone(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_g_pose_bone as g

    return g


def test_payload_and_rescaled_depth(bone, monkeypatch):
    args = SimpleNamespace(
        remote_root="synthetic", artifacts=Path("fake"), extended=True
    )
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda _: json.dumps(dict(available=list(range(63)))).encode(),
    )
    head = (
        bone._program(args, "x")
        .decode()
        .rsplit("logging.disable(logging.CRITICAL)", 1)[0]
    )
    ns = {}
    exec(head, ns)
    for d in (675.0, 810.0, 870.0):
        v = dict(sod=d, detector_focal=np.array([500.0, 530.0]))
        samples = tuple(np.array([x]) for x in (19.0, -17.0, 15.0, 1.0))
        img = ns["_render"](v, samples, np.array([11.0, 4.0, -9.0]))
        y, x = np.indices(img.shape)
        assert img.sum() == pytest.approx((d / (d + 24)) ** 2)
        actual = [np.sum(t * img) / img.sum() for t in (x, y)]
        np.testing.assert_allclose(
            actual,
            63.5 + np.array([8, -21]) * v["detector_focal"] / (d + 24),
            atol=1.0e-5,
        )


def test_projectors_reverse_crop_and_apply_rotation_before_subtracting_shift(bone):
    # Full ZYX centre (50,255.5,255.5), crop starts at (10,140,130).
    pitch = np.array([1.0, 0.5, 0.5])
    meta = dict(crop=[81, 200, 200], levels=101, pitch=pitch)
    cams = {
        k: dict(sid=1000.0, sod=700.0, pitch=[0.5, 0.25], angles=[a, 0.0])
        for k, a in [(2, 0.0), (3, 90.0)]
    }
    s = dict(
        meta=meta,
        pitch=pitch,
        cams=cams,
        private={"origin_zyx_mm": [40.0, 57.75, 62.75]},
    )
    angle = 0.1
    p = np.array([[1.0, -2.0, 3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, angle]])
    early, late = bone.projectors(s, p)
    line = np.array([[10.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        early(line)[0], [[255.5 + 9 * 4000 / 698, 255.5 + 3 * 2000 / 698]]
    )
    np.testing.assert_allclose(
        early(line)[1], [[255.5 + 2 * 4000 / 709, 255.5 + 3 * 2000 / 709]]
    )
    np.testing.assert_allclose(
        late(line)[0],
        [[255.5 + 40000 * np.cos(angle) / (700 - 10 * np.sin(angle)), 255.5]],
    )
    assert bone.projectors(s, None) == []
    with pytest.raises(ValueError):
        bone.projectors(s, p * 100)


@pytest.mark.parametrize("unsupported", [None, 2, 4])
def test_no_holdout_training_or_substitution(bone, monkeypatch, unsupported):
    def view(source, k, *args):
        if k == unsupported:
            raise ValueError("synthetic private detail")
        return k

    calls = []

    def solve(views, c, w, fold):
        calls.append((views, fold))
        return None, np.array([fold, 0, 0, 0, 0, 0])

    monkeypatch.setattr(bone, "_background", view)
    monkeypatch.setattr(bone, "eb_solve", solve, raising=False)
    monkeypatch.setattr(
        bone,
        "eb_metrics",
        lambda *args: dict(
            train_before=0.3, train_after=0.4, held_after=0.4, passed=True
        ),
        raising=False,
    )
    report = bone._summary()
    report["bone"] = {"status": "ok"}
    row, p = bone._fit(report, {2: 2, 3: 3, 4: 4}, np.zeros((120, 3)), np.ones(120))
    assert "synthetic" not in json.dumps(row, allow_nan=False)
    if unsupported == 2:
        assert not calls and p is None and row["status"] == "unavailable"
    else:
        assert calls == [([2, 3], 0), ([2, 3], 1)]
        assert p.shape == (2, 6) and row["split_shift_mm"] == 1 and row["pair_passed"]
        assert row["passed"] == (unsupported is None)
        assert "train_after" not in row["views"]["S4"]

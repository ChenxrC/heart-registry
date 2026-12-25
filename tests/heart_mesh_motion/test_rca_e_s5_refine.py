"""Synthetic split-limb S5 checks. No image data, models or disk artifacts."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_e_s5_refine

    return rca_e_s5_refine


def split(n=120):
    x = np.arange(24, 24 + n, dtype=float)
    return [
        np.column_stack((x[::-1], np.full_like(x, 65.0))),
        np.column_stack((x, np.full_like(x, 183.0))),
    ]


def moved(lines, dy=(2.0, -1.0)):
    return [q + [0, k] for q, k in zip(lines, dy, strict=True)]


def stripes(lines, width=4):
    out = np.zeros((240, 240), np.float32)
    for line in lines:
        for x, y in np.rint(line).astype(int):
            out[y - width : y + width + 1, x] = 0.94
    return out


def frame(lines):
    y = np.arange(240)[:, None]
    z = np.full((240, 240), 183.0)
    for p in lines:
        z -= 100 * np.exp(-(((y - p[0, 1]) / 2.5) ** 2))
    return np.rint(z).astype(np.uint8)


def test_symmetry_normal_sign_endpoints_support_and_disjoint_returns(api):
    lines = split()
    truth = moved(lines)
    score = stripes(truth)
    candidate = [api.symmetry(q, score) for q in lines]
    assert api.quality(score, candidate, lines)
    assert [np.sign(api.normals(q)[30, 1]) for q in lines] == [1, -1]
    for a, b, c in zip(lines, candidate, truth, strict=True):
        np.testing.assert_array_equal(b[[0, -1]], a[[0, -1]])
        np.testing.assert_allclose(b[:, 0], a[:, 0], atol=1e-7)
        np.testing.assert_allclose(b[15:-15], c[15:-15], atol=0.15)
        assert np.max(np.linalg.norm(a - b, axis=1)) <= 2.51
        np.testing.assert_allclose(api.symmetry(a[::-1], score)[::-1], b, atol=1e-6)
    assert np.min(candidate[1][:, 1]) - np.max(candidate[0][:, 1]) > 80
    assert api.distance(candidate, lines) == pytest.approx(2.0, abs=0.15)


def test_flexible_registration_handles_opposing_motion_without_connecting_limbs(api):
    source = split()
    target = moved(source, (15.0, -13.0))
    result = api.base._one(
        source, api.base._ridge(stripes(source)), stripes(target), register=api.flexible
    )
    assert result["ok"] and result["support"] > 0.90 and len(result["lines"]) == 2
    assert result["cycle_px"] <= 6.0
    for a, b in zip(result["lines"], target, strict=True):
        assert np.median(np.abs(a[:, 1] - b[0, 1])) < 1.5
        assert np.sign(a[-1, 0] - a[0, 0]) == np.sign(b[-1, 0] - b[0, 0])
    bad = api.base._one(
        source,
        api.base._ridge(stripes(source)),
        stripes(target[:1]),
        register=api.flexible,
    )
    assert not bad["ok"]


@pytest.mark.parametrize("paint", ["empty", "flooded", "thin", "one_threshold"])
def test_no_supported_flanks_leave_shape_unchanged(api, paint):
    lines = split()
    score = stripes(moved(lines), width=0 if paint == "thin" else 4)
    if paint == "empty":
        score[:] = 0
    if paint == "flooded":
        score[:] = 1
    if paint == "one_threshold":
        score *= 0.35
    for q in lines:
        np.testing.assert_array_equal(api.symmetry(q, score), q)


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "short",
        "reversed",
        "crossing",
        "merged",
        "unsupported",
        "jump",
        "stretch",
        "shape",
    ],
)
def test_quality_fails_closed(api, failure):
    reference = split()
    a, b = [q.copy() for q in reference]
    candidate = [a, b]
    score = stripes(reference)
    if failure == "missing":
        candidate.pop()
    elif failure == "short":
        candidate[0] = a[:14]
    elif failure == "reversed":
        candidate.reverse()
    elif failure == "crossing":
        a[len(a) // 2] = b[len(b) // 2]
    elif failure == "merged":
        candidate[1] = a[::-1].copy() + [0, 1]
    elif failure == "unsupported":
        score[160:] = 0
    elif failure == "jump":
        a += np.array([0.0, 3.0])
    elif failure == "stretch":
        b[::2, 1] += 1
    elif failure == "shape":
        candidate[0] = a[1:]
    assert not api.quality(score, candidate, reference)


@pytest.mark.parametrize("target", ["reference", "candidate"])
def test_invalid_lines_rejected_before_building_tree(api, monkeypatch, target):
    original = split()
    invalid = split()
    score = stripes(original)

    def tree(*args, **kw):
        pytest.fail("Invalid inputs must not reach the geometric index")

    monkeypatch.setattr(api, "cKDTree", tree)
    invalid[0][12, 0] = np.nan
    for bad in (invalid, [original[0].ravel(), original[1]], original[:1]):
        trial, reference = (bad, original) if target == "candidate" else (original, bad)
        assert not api.quality(score, trial, reference)


def test_trough_paired_samples_use_original_rays_even_if_candidate_moves(api):
    old = split()
    truth = moved(old)
    image = frame(truth)
    initial = image.copy()
    good = api.trough(image, old, truth)
    wrong = api.trough(image, old, moved(old, (-2.0, 1.0)))
    shifted = api.trough(image, old, [q + [0.0, 52.0] for q in old])
    # Both limbs are 120 samples long, subsampled at indices 1,4,7,...
    assert good.shape == wrong.shape == shifted.shape == (80, 2)
    np.testing.assert_array_equal(good[:, 0], wrong[:, 0])
    np.testing.assert_array_equal(good[:, 0], shifted[:, 0])
    np.testing.assert_allclose(good[:40, 0], 2.0, atol=0.25)
    np.testing.assert_allclose(good[40:, 0], 1.0, atol=0.25)
    assert good[:, 1].max() <= 0.25 and np.all(wrong[:, 1] > wrong[:, 0])
    assert shifted[:, 1].min() > 45
    reverse = api.trough(image, [q[::-1] for q in old], [q[::-1] for q in truth])
    np.testing.assert_allclose(reverse, good, atol=0.25)
    np.testing.assert_array_equal(image, initial)


def test_trough_excludes_blank_crop_edges_and_saturated_search_boundary(api):
    old = split()
    assert api.trough(np.zeros((240, 240), np.uint8), old, old).shape == (0, 2)
    assert api.trough(frame(moved(old, (7, 7))), old, old).shape == (0, 2)
    lines = [q - [20.0, 0.0] for q in old]
    shifted = api.trough(frame(lines), lines, lines)
    assert 0 < len(shifted) < 80


def test_control_core_keeps_interior_outliers_and_direction(api):
    before = split()
    after = moved(before)
    control = [
        np.vstack((q[0] + (q[0] - q[1]) * 5, q, q[-1] + (q[-1] - q[-2]) * 5))
        for q in after
    ]
    control[0][62, 1] += 13.0
    errors = api.common_error(before, after, control)
    assert errors.shape == (240, 2)
    assert errors[:, 1].max() == pytest.approx(13.0)
    assert np.count_nonzero(errors[:, 1]) == 1
    np.testing.assert_allclose(errors[:60, 0], 2.0)
    np.testing.assert_allclose(errors[120:, 0], 1.0)
    assert api.common_error(before, after, [control[0][:10], control[1]]) is None
    assert api.common_error(before, after, [control[0] + [300, 0], control[1]]) is None


def test_recovery_needs_three_successful_compatible_cycles(api, monkeypatch):
    template = split()
    seq = [dict(score=stripes(template), lines=[]) for _ in range(api.REF + 1)]
    seq[api.REF]["lines"] = template
    old = [api.base._empty() for _ in seq]
    original = [q.copy() for q in template]
    for j in (0, api.REF):
        old[j].update(ok=True, lines=original, support=1.0)
    registrations = []

    def stub(template, ref, score, register=None):
        j, k = divmod(len(registrations), 3)
        registrations.append(register)
        lines = moved(template, (6.0, -6.0)) if j == 2 and k == 2 else template
        return dict(lines=lines, ok=(j in (1, 2) or k != 1), support=0.95, cycle_px=1.0)

    monkeypatch.setattr(api.base, "_one", stub)
    out = api.candidate(seq, old)
    assert registrations[:3] == [api.base._register] * 3
    assert registrations[3:] == [api.flexible] * (3 * (api.REF - 1))
    assert out[0]["ok"] and not out[0]["checked"]
    assert out[1]["source"] == "recovered" and out[1]["ok"] and out[1]["checked"]
    assert not out[2]["ok"] and not out[3]["ok"]
    assert not old[1]["ok"] and not old[1]["lines"]
    assert not out[api.REF]["checked"] and out[api.REF]["ok"]
    for a, b in zip(out[api.REF]["lines"], template, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(out[1]["native"][0], api.proj.native(template[0]))
    seq[api.REF]["lines"] = template[:1]
    with pytest.raises(ValueError, match="reference"):
        api.candidate(seq, old)


def test_profile_only_compares_previously_supported_nonreference_frames(api):
    old = split()
    q = moved(old)
    frames = [frame(q)] * (api.REF + 1)
    frames[1] = np.zeros_like(frames[1])
    before = [dict(ok=j in (0, 1, api.REF), lines=old) for j in range(len(frames))]
    after = [
        dict(
            ok=j in (0, 1, 2, api.REF),
            lines=q,
            source="recovered" if j == 2 else "baseline",
            checked=j in (0, 2),
        )
        for j in range(len(frames))
    ]
    controls = [dict(stable=j != 1, lines=q) for j in range(len(frames))]
    stats = api.profile(after, [{} for _ in frames], frames, controls, before)
    assert stats["ok"] == 3 and stats["recovered"] == 1
    assert stats["threshold_and_cycle"] == 2
    for key in ("intensity", "segmentation"):
        assert stats[key]["views"] == 1
        assert stats[key]["improved"] == 1
        assert stats[key]["original"] > stats[key]["refined"]

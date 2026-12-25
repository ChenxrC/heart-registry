"""Projection support on synthetic 240 x 240 XA crops only."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools import rca_g_arms_evidence as evidence


MAIN = np.array([[160.0, 200.0], [250.0, 200.0], [350.0, 200.0]])
ARM = np.array([[250.0, 200.0], [250.0, 255.0]])
PAIR = (12, 19)


def scene():
    y, x = evidence.proj.native(np.indices((240, 240)))
    score = ((abs(x - 250) < 2.8) & (y >= 200)).astype(float)
    keys = [(2, 12), (3, 19), (3, 20)]
    return SimpleNamespace(
        scores={key: score.copy() for key in keys},
        segs={key: dict(obs=MAIN) for key in keys},
        marks={PAIR: np.asarray([[ARM[0], ARM[0]], [MAIN[0], MAIN[0]]])},
    )


def check(e, path=ARM, **kwargs):
    s = evidence.check(e, [PAIR], [[path, path]], [[MAIN, MAIN]], 1, **kwargs)
    json.dumps(s, allow_nan=False)
    return s


def test_thin_signal_separated_from_projected_trunk():
    result = check(scene())
    assert result["views"]["2"]["eligible"] == 1
    assert result["both"]["supported"] == 1
    r = result["rows"][0]["s2"]
    assert r["near_main_px"] == pytest.approx(8)
    assert r["profiled_px"] == pytest.approx(47)
    assert r["fraction"] == 1.0
    assert result["manual"]["root_both"] == 1
    assert result["manual"]["strict_both"] == 0
    assert result["tail"]["both"]["supported"] == 1


def test_blocked_background_invalidates_the_entire_profile():
    blocked = check(scene(), blocked=lambda p: p[..., 0] > 257)
    assert blocked["both"]["eligible"] == 0
    assert blocked["tail"]["both"]["eligible"] == 0
    assert blocked["rows"][0]["s2"]["state"] == "cropped"


def test_blocked_tip_is_never_scored_as_observed():
    blocked = check(scene(), blocked=lambda p: p[..., 1] >= 254.9)
    assert blocked["both"]["supported"] == 1
    assert blocked["tail"]["both"]["eligible"] == 0


def test_proximal_signal_does_not_validate_unsupported_terminal_segment():
    e = scene()
    e.scores[2, 12][evidence.proj.native(np.arange(240)) > 241, :] = 0.0
    r = check(e)
    assert r["both"]["supported"] == 1
    assert r["tail"]["both"]["eligible"] == 1
    assert r["tail"]["both"]["supported"] == 0
    assert r["tail"]["views"]["2"]["rate"] == 0.0
    assert r["tail"]["views"]["3"]["rate"] == 1.0


def test_out_of_view_tip_excluded_even_when_proximal_portion_visible():
    e = scene()
    r = check(e, np.array([[250.0, 200.0], [250.0, 455.0]]))
    assert r["both"]["supported"] == 1
    assert r["tail"]["both"]["eligible"] == 0
    assert r["tail"]["both"]["rate"] is None


def test_missing_signal_and_broad_signal_are_failures_not_exclusions():
    e = scene()
    e.scores[2, 12][:] = 1.0
    e.scores[3, 19][:] = 0.0
    r = check(e)
    assert r["both"]["eligible"] == 1 and r["both"]["supported"] == 0
    assert r["rows"][0]["s2"]["state"] == "weak_or_broad"
    assert r["rows"][0]["s3"]["state"] == "no_response"


@pytest.mark.parametrize(
    "p,reason",
    [
        (MAIN[1:], "overlap_or_short"),
        (np.array([[250.0, 200.0], [250.0, 206.0]]), "short"),
        (np.array([[456.0, 200.0], [456.0, 288.0]]), "cropped"),
        (np.array([[250.0, 200.0], [250.0, 200.0]]), "short"),
    ],
)
def test_noninformative_portions_are_not_negative_votes(p, reason):
    result = check(scene(), p)
    assert result["both"]["eligible"] == 0 and result["both"]["rate"] is None
    assert result["views"]["3"]["rate"] is None
    assert result["rows"][0]["s2"]["state"] == reason


def test_distal_extension_can_overlap_longer_xa_trace_beyond_cta_endpoint():
    e = scene()
    main = MAIN[:2]
    for seg in e.segs.values():
        seg["obs"] = np.vstack([main, ARM[-1]])
    assert check(e)["both"]["eligible"] == 0
    result = evidence.check(e, [PAIR], [[ARM, ARM]], [[main, main]], 1)
    assert result["both"]["supported"] == 1
    assert not result["manual"]["applicable"]
    assert result["manual"]["pairs"] == 0


def test_both_views_must_match_the_same_slot_and_direction():
    e = scene()
    dirs = e.marks[PAIR] + [0.0, 20.0]
    chord = dirs[0]
    s = check(e, directions={PAIR: dirs}, chords=[chord])
    assert s["manual"]["strict_both"] == 1
    dirs[0, 1, 1] -= 40.0
    s = check(e, directions={PAIR: dirs})
    assert s["manual"]["root_both"] == 1
    assert s["manual"]["strict_both"] == 0
    assert s["manual"]["rows"][0]["slots"][0]["angles_deg"] == [0.0, 180.0]
    e.marks[PAIR][:, 1] = e.marks[PAIR][::-1, 1]
    assert check(e)["manual"]["root_both"] == 0


def test_unique_frame_requires_consistent_support_for_repeated_poses():
    e = scene()
    alt = ARM + np.array([25.0, 0.0])
    steps = [PAIR, (12, 20)]
    result = evidence.check(e, steps, [[ARM, ARM], [alt, ARM]], [[MAIN, MAIN]] * 2, 1)
    assert result["views"]["2"]["frames"] == 1
    assert result["views"]["2"]["eligible"] == 1
    assert result["views"]["2"]["supported"] == 0
    assert result["views"]["3"]["supported"] == 2
    assert result["both"]["rate"] == 0.5


def test_only_qualified_side_scores_when_other_side_weak():
    e = scene()
    del e.segs[3, 19]
    result = check(e)
    assert result["rows"][0]["s3"]["state"] == "weak_trunk"
    assert result["views"]["2"]["supported"] == 1
    assert result["both"]["rate"] is None


def test_direction_review_checked_against_loaded_roots(tmp_path):
    e = scene()
    branches = [
        dict(id=k, roots=[p, p], directions=[None, [90.0, 105.0]], decision="same")
        for k, p in zip("AB", [[84.0, 93.0], [75.0, 110.0]])
    ]
    payload = dict(
        schema="rca-g-fork-review-v1",
        views=[2, 3],
        grid=[240, 240],
        frame_base=1,
        pairs=[dict(frames=list(PAIR), branches=branches)],
    )
    export = tmp_path / "manual.json"
    export.write_text(json.dumps(payload), encoding="utf-8-sig")
    with pytest.raises(ValueError):
        evidence.directions_from_review(e, export)
    e.marks[PAIR] = evidence.proj.native([b["roots"] for b in branches])
    d = evidence.directions_from_review(e, export)[PAIR]
    assert np.isnan(d[:, 0]).all()
    np.testing.assert_allclose(d[1, 1], evidence.proj.native([90.0, 105.0]))

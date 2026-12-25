"""Synthetic probability maps only, with no model or image files."""
import numpy as np
import pytest

from tools.rca_e_xa_arms import _extract, _vote


def _example(split):
    score = np.zeros((240, 240))
    left = 0 if split else 51
    score[51:60, left:203] = .92
    score[176:185, left:203] = .92
    # A skinny connection at the rim must never become a side branch.
    score[55:181, left:left+(3 if split else 9)] = .92
    score[18:56, 159:162] = .81
    score[180:223, 159:162] = .81
    score[55:113, 110:113] = .79
    score[132:181, 95:98] = .34
    score[48:56, 70:73] = .80  # short spur
    return score


@pytest.mark.parametrize("split", [False, True])
def test_visible_segments_and_threshold_support(split):
    arms = _extract(_example(split), 1+int(split))
    interior = [arm for arm in arms if not arm["terminal"]]
    assert len(interior) == 2
    assert [a["votes"] for a in interior] == [3, 2]
    assert [a["segment"] for a in interior] == [0, int(split)]
    assert all(0 <= a["s"] <= 1 for a in arms)
    assert all(np.array_equal(a["root"], a["line"][0]) for a in arms)
    assert all(a["line"][:, 0].min() >= 6 for a in arms)
    assert interior[0]["line"][-1, 1] > interior[0]["root"][1] + 40
    assert interior[1]["line"][-1, 1] < interior[1]["root"][1] - 35
    if split:
        assert interior[0]["s"] == pytest.approx((160-111)/(160-6), abs=.03)
        assert interior[1]["s"] == pytest.approx((96-6)/(160-6), abs=.03)
    else:
        assert interior[0]["s"] < .25 < .75 < interior[1]["s"]


def test_vote_requires_a_unique_nearby_takeoff_in_the_same_segment():
    def arm(x, direction=1, segment=0):
        return dict(root=np.array([x, 0]), segment=segment, votes=1,
                    line=np.array([[x, 0], [x, direction*18]]))

    base = [arm(10), arm(13)]
    variants = [[arm(11)], [arm(10, -1), arm(13, segment=1), arm(22)]]
    assert [a["votes"] for a in _vote(base, variants)] == [2, 1]


def test_wrong_topology_or_missing_evidence_rejected():
    with pytest.raises(ValueError, match="topology"):
        _extract(_example(True), 1)
    with pytest.raises(ValueError):
        _extract(np.zeros((240, 240)), 1)

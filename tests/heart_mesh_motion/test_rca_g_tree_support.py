"""Synthetic CT branches and paired projections with no subject inputs."""

import json
import numpy as np
from tools import rca_g_tree_support as support


def arm(root, vector, votes=2):
    path = np.array([root, 5.0, 5.0]) + np.linspace(0, 6, 10)[:, None] * np.array(
        vector
    )
    return dict(line=path, votes=votes, root=root, length_mm=6.0)


def test_links_require_reciprocity_and_distinguish_daughters():
    arc = np.arange(40)
    a, b = (0, 1, 0), (0, 0, 1)
    links = support.links(
        [arm(2, a), arm(2, b), arm(6, b), arm(12, a)],
        [arm(3, b), arm(2, a), arm(17, a)],
        arc,
    )
    assert links == {0: 1, 1: 0}
    assert not support.links([arm(1, a), arm(3, a)], [arm(2, a)], arc)
    assert not support.links([arm(3, b)], [], arc)
    assert not support.links([arm(3, a)], [arm(3, (0, -1, 0))], arc)


def test_primary_needs_two_votes_in_reference_and_another_phase(monkeypatch):
    volumes = {p: np.full((20, 20, 20), p, np.int16) for p in (45, 57, 69)}
    lines = {p: np.array([[z, 5, 5] for z in range(20)]) for p in volumes}

    def fake(vol, pitch, line):
        votes = {45: [1, 3, 2], 57: [2, 1, 3], 69: [1, 2, 3]}[int(vol[0, 0, 0])]
        return [
            arm(root, (0, 1, 0), v) for root, v in zip((2, 8, 14), votes, strict=True)
        ], {}

    monkeypatch.setattr(support.tree, "extract", fake)
    private, public = support.build(volumes, np.ones(3), lines, np.zeros(3))
    assert [a["primary"] for a in private] == [False, False, True]
    assert public["primary"] == 1
    assert "line" not in json.dumps(public, allow_nan=False)
    np.testing.assert_equal(private[0]["paths"][45][0], [5, 5, 2])


def test_trunk_screen_does_not_combine_distinct_points():
    def fn(x):
        return x[:, [0, 1]], x[:, [0, 2]]

    trunk = np.array([[0.0, 0.0, 0.0], [64.0, 0.0, 0.0]])
    miss, border = support.trunk_screen(
        fn, trunk, np.array([[[0, 0], [64, 0]], [[0, 0], [30, 0]]])
    )
    assert miss["best_separate_px"] == [0.0, 0.0]
    assert miss["minmax_px"] == 32 and not miss["pass_both"]
    assert border["minmax_px"] == 15 and border["pass_both"]

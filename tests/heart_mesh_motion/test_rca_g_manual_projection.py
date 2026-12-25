"""Projection, split and direction controls use synthetic inputs only."""

from pathlib import Path
import numpy as np
import pytest


@pytest.fixture
def g(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import rca_g_manual_projection

    return rca_g_manual_projection


@pytest.mark.parametrize("blocked", [True, False])
def test_both_views_disjoint(g, blocked):
    keys = [(j, j + 5) for j in range(4)]
    parts = g.folds(keys, blocked)
    assert [q for _, test in parts for q in test] == keys
    for train, test in parts:
        assert len(test) == (2 if blocked else 1)
        for v in (0, 1):
            assert not set(t[v] for t in train) & set(t[v] for t in test)
    with pytest.raises(ValueError):
        g.folds(keys[:3] + [(4, 5)], blocked)


def test_known_projector_offset(g):
    camera = dict(sid=1100, sod=760, pitch=[0.2, 0.26], angles=[15, 30])
    p = np.array([[32, 1, 12], [40.0, 62.0, -3]])
    before = g.proj.project(p, camera)
    np.testing.assert_allclose(
        g.proj.project(p, dict(camera, fixed_detector_xy=[12, -8])), before + [12, -8]
    )
    with pytest.raises(ValueError):
        g.proj.project(p, dict(camera, fixed_detector_xy=[1, np.nan]))


def test_two_different_forks_cannot_jointly_pass(g):
    p = np.array([[[100, 125], [110, 190]], [[180, 110], [180, 198]]])
    q = [np.array([[85, 125], [165, 125]]), np.array([[95, 190], [188, 190]])]
    mismatch = [np.stack([p[0, 0], p[1, 1]]), np.stack([p[1, 0], p[0, 1]])]
    assert g.root_check(q, mismatch, p)["candidate_both"] == [False, False]
    assert g.root_check(q, [p[0]], p)["candidate_both"] == [True, False]


def test_cross_root_keeps_source_index(g):
    def project(curve):
        return [curve[:, :2], curve[:, :2] * 2]

    curve = np.array([[0.0, 1.0, 0.0], [64.0, 1.0, 0.0]])
    roots = np.array([[[16, 1], [40, 2]], [[60, 1], [120, 2]]])
    # Both clicks are exactly on their projected lines. A cross-view
    # transfer must still penalize motion along the line.
    assert g.cross_root(project, curve, roots) == [[8.0, 4.0], [0.0, 0.0]]


def test_training_path_has_no_test_access(g, monkeypatch):
    keys = [(1, 8), (2, 9), (3, 10), (4, 11)]
    cameras = [
        dict(sid=950, sod=680, angles=[a, 8], pitch=[0.24, 0.27]) for a in (-41, 20)
    ]
    point = np.array([[4, 12, 5], [10, -27, 8]])
    pred = np.stack([g.proj.project(point, c) for c in cameras], axis=1)
    pred[:, 1] += [1.0, 8.0]
    confirmed = {k: dict(A=pred[0].copy(), B=pred[1].copy()) for k in keys}
    obs = {t: [[point[:, :2]], [point[:, :2]]] for t in keys[:-1]}
    monkeypatch.setattr(
        g.proj, "fit", lambda *a: (None, dict(at_bound=False, converged=True))
    )

    def shift():
        return g.train(cameras, confirmed, obs, {57: point}, keys[:-1], "ridge")[1]

    result = shift()
    confirmed[keys[-1]]["A"] += 77
    np.testing.assert_allclose(shift(), result)


def test_incompatible_root_corrections(g):
    from rca_g_manual_run import within_pair

    cams = [
        dict(sid=950, sod=680, angles=[a, 8], pitch=[0.24, 0.27]) for a in (-41, 20)
    ]
    point = np.array([[4, 12, 5], [10, -27, 8]])
    pred = np.stack([g.proj.project(point, c) for c in cams], axis=1)
    _, normal = g.manual._residual(
        [g.manual._camera(c) for c in cams], pred, np.zeros(2)
    )
    pred[:, 1] += np.array([[12.0], [-5.0]]) * normal
    key = (7, 9)
    (row,) = within_pair(cams, {key: dict(A=pred[0], B=pred[1])}, [key])
    assert row["opposite"]
    assert row["difference_px"] == pytest.approx(17)

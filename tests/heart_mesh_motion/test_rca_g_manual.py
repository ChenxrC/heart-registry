"""Synthetic S2/S3 projections and review exports. No files or network access."""

import json

import numpy as np
import pytest

from tools import rca_g_manual as manual


@pytest.fixture
def cams():
    return [
        dict(angles=[25, -11], pitch=[0.34, 0.30], sid=900, sod=650),
        dict(angles=[-38, 8], pitch=[0.28, 0.31], sid=950, sod=690),
    ]


def synthetic(cams, n=4, offset=0.0):
    expected = [(i + 1, i + 4) for i in range(n)]
    pairs = []
    for i, frames in enumerate(expected):
        branches = []
        for name, x in [("A", -8), ("B", 12)]:
            xyz = np.array([[x + i, 5 - i, 7 - x / 2 - i]])
            points = np.array([manual.proj.project(xyz, c)[0] for c in cams])
            points[1, 1] += offset
            preview = ((points - 61.5) * 240 / 388 - 0.5).round(1)
            branches.append(
                dict(
                    id=name,
                    roots=preview.tolist(),
                    directions=[None, None],
                    decision="same",
                )
            )
        pairs.append(dict(frames=list(frames), branches=branches))
    return dict(
        schema="rca-g-fork-review-v1",
        views=[2, 3],
        frame_base=1,
        grid=[240, 240],
        pairs=pairs,
    ), expected


def test_filters_decisions_and_converts_xy(cams):
    payload, keys = synthetic(cams, 3)
    a, b, c, d, e, f = [x for row in payload["pairs"] for x in row["branches"]]
    a.update(roots=[[0, 0], [239, 239]], directions=[[2, 5], None])
    b.update(decision="different")
    c.update(decision="unclear", roots=[None, None])
    d.update(decision=None)
    e.update(decision=None, roots=[None, None])
    f.update(decision=None, roots=[[0, 0], None])
    private, counts = manual.parse(payload, keys)
    assert counts == dict(
        same=1, different=1, unclear=1, pending=2, blank=1, pairs=3, confirmed_frames=1
    )
    assert list(private) == [keys[0]] and list(private[keys[0]]) == ["A"]
    np.testing.assert_allclose(private[keys[0]]["A"], manual.proj.native(a["roots"]))
    result = manual.report(payload, keys, cams)
    assert result["status"] == "raw_only" and result["held"] is None
    a.update(decision=None)
    assert manual.report(payload, keys, cams)["reason"] == "no_confirmed_roots"


@pytest.mark.parametrize(
    "error",
    [
        "views",
        "grid",
        "schema",
        "frame_base",
        "extra",
        "frames",
        "order",
        "missing_pair",
        "duplicate_pair",
        "duplicate_branch",
        "duplicate_landmark",
        "missing_root",
        "orphan_direction",
        "zero_direction",
        "decision",
        "count",
        "boolean",
        "nan",
        "infinite",
        "negative",
        "outside",
        "precision",
        "string",
    ],
)
def test_corrupt_exports_rejected(cams, error):
    payload, keys = synthetic(cams, 2)
    pairs = payload["pairs"]
    branches = pairs[0]["branches"]
    b = branches[0]
    invalid = dict(
        boolean=True,
        nan=np.nan,
        infinite=np.inf,
        negative=-0.1,
        outside=239.1,
        precision=0.12,
        string="17",
    )
    if error in invalid:
        b["roots"][1][1] = invalid[error]
    elif error in ("views", "grid", "schema", "frame_base", "extra"):
        payload[error] = True if error == "frame_base" else [3, 2]
    elif error == "frames":
        pairs[0]["frames"][0] = True
    elif error == "order":
        pairs.reverse()
    elif error == "missing_pair":
        pairs.pop()
    elif error == "duplicate_pair":
        pairs[1]["frames"][0] = pairs[0]["frames"][0]
        keys[1] = tuple(pairs[1]["frames"])
    elif error == "duplicate_branch":
        b["id"] = "B"
    elif error == "duplicate_landmark":
        b["roots"] = branches[1]["roots"]
    elif error == "missing_root":
        b["roots"][1] = None
    elif error == "orphan_direction":
        b.update(decision=None, roots=[None, None], directions=[[2, 3], None])
    elif error == "zero_direction":
        b["directions"][0] = b["roots"][0]
    elif error == "decision":
        b["decision"] = "pending"
    elif error == "count":
        b["directions"].pop()
    with pytest.raises(ValueError):
        manual.parse(payload, keys)


def test_exact_rays_recover_projection_and_s3_normal_distance(cams):
    rays = [manual._camera(c) for c in cams]
    xyz = np.array([[3, 5, -7], [6, 9, 2], [-10, 4, 11]])
    pairs = np.stack([manual.proj.project(xyz, c) for c in cams], axis=1)
    distances, normals = manual._residual(rays, pairs, np.zeros(2))
    np.testing.assert_allclose(distances, 0, atol=1e-10)
    pairs[:, 1] += normals * 9.0
    shifted, _ = manual._residual(rays, pairs, np.zeros(2))
    np.testing.assert_allclose(shifted[:, 1], 9.0, atol=1e-10)
    reverse, _ = manual._residual(rays[::-1], pairs[:, ::-1], np.zeros(2))
    np.testing.assert_allclose(abs(reverse), abs(shifted[:, ::-1]), atol=1e-10)


def test_later_scores_and_scalar_only_report(cams):
    payload, keys = synthetic(cams, offset=10)
    result = manual.report(payload, keys, cams)
    assert result["status"] == "exploratory"
    assert result["raw"]["mean_px"] > 6
    assert result["held"]["mean_px"] < 1
    assert result["delta_px"] < -5 and result["improved_frames"] == len(keys)

    def scalar_only(obj):
        if isinstance(obj, dict):
            return all(scalar_only(v) for v in obj.values())
        return type(obj) in (int, bool, str, float, type(None))

    assert scalar_only(result)
    json.dumps(result, allow_nan=False)


def test_both_branches_held_out_together(cams, monkeypatch):
    payload, keys = synthetic(cams, n=2)
    fitted = []
    fit = manual._fit

    def capture(training):
        assert len(training) == 1 and training[0][0].shape == (2, 2)
        result = fit(training)
        fitted.append(result[0])
        return result

    monkeypatch.setattr(manual, "_fit", capture)
    manual.report(payload, keys, cams)
    for branch in payload["pairs"][0]["branches"]:
        branch["roots"][1][1] += 8
    manual.report(payload, keys, cams)
    np.testing.assert_array_equal(fitted[0], fitted[2])
    assert np.linalg.norm(fitted[1] - fitted[3]) > 5


def test_single_landmark_prior_and_singular_geometry(cams):
    payload, keys = synthetic(cams, n=2, offset=7)
    for pair in payload["pairs"]:
        pair["branches"][0]["decision"] = None
    assert manual.report(payload, keys, cams)["min_normal_eigenvalue_ratio"] == 0
    with pytest.raises(ValueError, match="Coincident"):
        manual.report(payload, keys, [cams[0], cams[0]])
    with pytest.raises(ValueError, match="geometry"):
        manual.report(payload, keys, [dict(cams[0], pitch=[0, 1]), cams[1]])

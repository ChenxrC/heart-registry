"""Pose interpolation, local residuals and temporal weights on synthetic inputs."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tools import rca_g_pulse as p, rca_g_pulse_render as render
from tools import rca_g_forest_synthetic as phantom


def test_local_normal_crossing_not_hidden_tail():
    u = np.arange(50)
    q = np.column_stack([u, np.zeros_like(u)])
    obs = p.Trace(
        (3, 6),
        "partial",
        q[4:14],
        p.graph.directions(q)[4:14],
        u[4:14],
        [],
        np.ones(10),
    )
    q2 = q.copy()
    q2[:25, 1] = 6
    q2[25:, 1] = 70
    score = p.measure(q2, obs)
    assert score["count"] == score["hits"] == 10
    assert score["px"] == pytest.approx(6.0)
    # Same line shifted horizontally so all crossings fall beyond the measured end.
    assert p.measure(q2 + [20, 0], obs)["hits"] == 0


def test_weak_line_and_clipped_border_rejected():
    x = np.linspace(10, 225, 193)
    frame = np.full((240, 240), 130, dtype=np.uint8)
    seg = {
        "s3_f6_full": np.column_stack([x, np.full(193, 120.0)]),
        "s3_f6_score": np.ones((240, 240)),
        "s3_f6_ok": False,
    }
    assert p.trace(3, 6, frame, seg) is None
    frame[118:123] = 35
    assert p.trace(3, 6, frame, seg).kind == "partial"
    seg["s3_f6_full"][:, 1] = 3.0
    frame[:5] = 35
    assert p.trace(3, 6, frame, seg) is None


def test_projection_camera_interpolation_and_no_angle_extrapolation():
    k = np.array([[4100.0, 0, -255.0], [0, 4100.0, -255.0], [0, 0, -1.0]])

    def cam(angle):
        rot = Rotation.from_euler("y", angle, degrees=True).as_matrix()
        return k @ np.column_stack([rot, [0.0, 0.0, -810.0]])

    rig = render.Cameras([cam(-13.0), cam(13.0)])
    P, K = rig.camera(0.5)
    np.testing.assert_allclose(P, cam(0.0), atol=1.0e-7)
    a = np.linspace(-18, 18, 38)
    curve = np.column_stack([a, a * 0, a * 0])
    m, b, z, mask = render.channels({"M": curve}, P, K)
    assert m[120, 120] > 0.8 and b.max() == 0 and 0.4 < z[120, 120] < 0.6
    assert mask[120, 120] > 0.9 and not mask[:30].any()
    with pytest.raises(ValueError):
        rig.camera(1.1)


def synthetic_study():
    layout, seed, roots, truth = phantom.phantom(36)
    s = p.Study.__new__(p.Study)
    s.keys = [(v, t) for v in (2, 3) for t in range(1, 37)]
    s.clock = np.array([t for _, t in s.keys])
    s.W = np.vstack([np.eye(36), np.eye(36)])
    s.P = np.stack([phantom.camera(-38), phantom.camera(38)])
    s.y = seed["M"]
    s.prior = seed
    s.ref = {k: layout.x[sl] for k, sl in layout.index.items()}
    s.roots = roots
    s.obs = {}
    for key in [(2, 4), (3, 6), (2, 7), (3, 10)]:
        v, t = key
        xy = p.graph.project(s.P[v - 2], truth["M"][t - 1] + [1.0, -1.0, 0.4])
        s.obs[key] = p.Trace(
            key,
            "regular",
            xy,
            p.graph.directions(xy),
            np.arange(len(xy)),
            [],
            np.ones(len(xy)),
        )
    return s


def test_3d_motion_gradient_and_roots():
    s = synthetic_study()
    problem = p.Correction(s, omit=[(2, 4)])
    assert (2, 4) not in problem.keys
    rng = np.random.default_rng(111)
    z = rng.normal(size=problem.shape) * 0.28
    problem.associate(z)
    f = z.ravel()
    _, gradient = problem.objective(f)
    for v in rng.normal(size=(4, len(f))):
        h = 1.0e-6
        deriv = (problem.objective(f + h * v)[0] - problem.objective(f - h * v)[0]) / (
            2 * h
        )
        assert gradient @ v == pytest.approx(deriv, abs=0.00001, rel=0.00001)
    delta, _, _ = problem.solve(3)
    assert np.max(np.abs(delta[23:])) < 1.0e-12
    assert np.max(np.abs(delta[:3])) < 1.0e-12
    curves = s.move(delta)
    for k, r in s.roots.items():
        np.testing.assert_allclose(curves[k][:, 0], curves["M"][:, r], atol=1.0e-12)
    assert s.scores(curves["M"])[3, 6]["px"] < s.scores(s.y)[3, 6]["px"]


def test_render_held_keys_and_movie_size():
    assert set(render.TEST_KEYS) == {
        (2, 7),
        (2, 9),
        (2, 10),
        (3, 10),
        (3, 11),
        (3, 13),
        (3, 14),
        (3, 15),
        (3, 16),
    }
    assert render.STEPS[0] == 6 and render.STEPS[-1] == 22
    assert len(render.STEPS) * len(render.VIEWS) == 325


def test_continuous_novel_angle_with_3d_prompt():
    from tools import rca_g_pulse_train as learn

    data = render.Data.__new__(render.Data)
    K = np.array([[4100.0, 0, -255.0], [0, 4100.0, -255.0], [0, 0, -1.0]])
    data.cams = render.Cameras(
        [
            K
            @ np.column_stack(
                [
                    Rotation.from_euler("y", a, degrees=True).as_matrix(),
                    [0.0, 0.0, -810.0],
                ]
            )
            for a in (-12, 12)
        ]
    )
    data.period = 4.1
    data.bg = np.full((2, 240, 240), 150.0, np.float32)
    data.curves = {"M": None}
    xyz = np.array([[-10.0, 0.0, 2.0], [12.0, 0.0, -2.0]])
    model = learn.diff.PulseDenoiser()
    x = learn.prompt(model, data, angle_fraction=0.36, step=9.875, curves={"M": xyz})
    assert x["kind"] == "synthetic" and x["guided"].shape == (240, 240)
    assert x["guided"][120, 120] < 120 and np.allclose(x["guided"][:20], 150.0)
    with pytest.raises(ValueError):
        learn.prompt(model, data, angle_fraction=0.36, step=24.0, curves={"M": xyz})

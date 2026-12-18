import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion import joint_cine as jc
from ctdr_pipeline.heart_mesh_motion import surface_motion as sm
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps


def stereo():
    a = CameraData(
        [0, 0, -100],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 100],
        [128, 128],
        [0.5, 0.5],
        (256, 256),
        {},
    )
    b = CameraData(
        [-100, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
        [100, 0, 0],
        [128, 128],
        [0.5, 0.5],
        (256, 256),
        {},
    )
    return [a, b]


def test_camera_trial_preserves_s1_and_holds_out_complete_frames():
    cams = stereo()
    prior = sm.pivot_camera(cams[1], np.zeros(3), np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
    p = np.array([[-4.0, 4.0, 0.0], [1.0, -5.0, 2.0], [7.0, -2.0, -3.0]])
    marks = []
    for i in range(4):
        xy = np.stack([project_lps(p + i, c)[0] for c in cams], axis=1)
        row = {str(j): dict(used=True, xy=x.tolist()) for j, x in enumerate(xy)}
        row["unused"] = dict(used=False)
        marks.append(row)
    pair, report = sm.fit_pose([cams[0], prior], np.zeros(3), marks)
    assert pair[0] is cams[0] and not pair[1].geometry_accepted
    assert len(report["contacts"]) == 12
    assert report["fitted_mm"] < report["nominal_mm"]
    assert report["held_frame_mm"] < report["nominal_mm"]
    with pytest.raises(ValueError, match="Insufficient"):
        sm.fit_pose(cams, np.zeros(3), marks[:2])


def test_length_penalty_preserves_translation_and_limits_stretch():
    cams = stereo()
    path = np.linspace([-5.0, 0.0, 2.0], [5.0, 2.0, 0.0], 41)
    p = path + np.arange(5)[:, None, None] * np.array([0.6, 0.2, 0.0])

    def fit(truth, weight):
        xy = np.array([[project_lps(x, c)[0] for x in truth] for c in cams])
        return jc.solve_window(cams, xy, path, [{}] * 5, prior=0.0, length_weight=weight)

    np.testing.assert_allclose(fit(p, 1200.0), p, atol=1e-7)
    stretched = p + np.linspace(-0.2, 0.2, 5)[:, None, None] * path

    def length_sd(q):
        return np.linalg.norm(np.diff(q, axis=1), axis=-1).sum(1).std()

    assert length_sd(fit(stretched, 1200)) < length_sd(fit(stretched, 0))
    with pytest.raises(ValueError, match="inputs"):
        fit(p, -1.0)


def test_projected_left_envelope_and_mesh_safety():
    v = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [4.0, 2.0, 0.0], [4.0, 0.0, 0.0]])
    faces = np.array([[0, 1, 2], [2, 3, 0]])
    np.testing.assert_allclose(sm.left_contour(v[:, :2], faces, [0.0, 0.5, 1.5]), [2.0, 1.5, 0.5])
    assert sm.mesh_quality(v, v + [0.5, 1.0, 2.0], faces) == [1.0, 1.0]
    with pytest.raises(ValueError, match="flip"):
        sm.mesh_quality(v, v * [-1.0, 1.0, 1.0], faces)
    with pytest.raises(ValueError, match="visible"):
        sm.left_contour(v[:, :2], faces, [-1.0])


def test_offset_is_not_transferred_to_the_mesh():
    im = np.full((240, 140), 140, np.uint8)
    im[:, 62:] = 117
    xy = np.column_stack((np.full(10, 50), np.arange(110, 201, 10)))
    pts, field = sm.track_arc(im, xy, np.array([8, 1]))
    assert len(pts) == 10
    assert np.allclose(field(np.arange(240)), 4.0, atol=1.01)
    with pytest.raises(ValueError, match="coverage"):
        sm.track_arc(np.zeros_like(im), xy, np.zeros(2, dtype=int))


def test_background_vote_on_known_translation():
    pytest.importorskip("cv2")
    ref = np.random.default_rng(83).integers(0, 255, (512, 512), dtype=np.uint8)
    centers = [(400, 70), (435, 200), (450, 265), (400, 450)]
    offset, _ = sm.background_offset(np.roll(ref, [2, -20], axis=(0, 1)), ref, centers)
    assert offset.tolist() == [-20, 2]
    with pytest.raises(ValueError, match="background"):
        sm.background_offset(np.zeros_like(ref), ref, centers)

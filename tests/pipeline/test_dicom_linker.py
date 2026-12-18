import weakref
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from ctdr_pipeline.dicom import linker
from ctdr_pipeline.dicom.linker import (
    evaluate_orientations,
    select_image_match,
)


def textured_image(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = rng.integers(20, 220, size=(256, 256), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    cv2.circle(image, (70, 80), 30, 245, 4)
    cv2.rectangle(image, (140, 40), (220, 120), 15, 5)
    cv2.line(image, (30, 220), (230, 150), 250, 4)
    cv2.putText(image, "CT", (90, 205), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 240, 3)
    return image


def as_rgb(image: np.ndarray) -> np.ndarray:
    return np.repeat(image[:, :, None], 3, axis=2)


def test_correct_candidate_ranks_above_distractor() -> None:
    source = textured_image()
    distractor = textured_image(seed=19)
    candidates = []
    candidates.extend(
        evaluate_orientations(
            source,
            as_rgb(source),
            path=Path("correct.dcm"),
            series_uid="correct",
            frame_index=0,
        )
    )
    candidates.extend(
        evaluate_orientations(
            distractor,
            as_rgb(source),
            path=Path("distractor.dcm"),
            series_uid="distractor",
            frame_index=0,
        )
    )

    decision = select_image_match(candidates)

    assert decision.selected is not None
    assert decision.selected.series_uid == "correct"
    assert decision.selected.orientation == "identity"
    assert decision.status == "accepted"


def test_vertical_flip_required_is_rejected() -> None:
    source = textured_image()
    target = np.flipud(source)
    candidates = evaluate_orientations(
        source,
        as_rgb(target),
        path=Path("vertical.dcm"),
        series_uid="vertical",
        frame_index=0,
    )

    decision = select_image_match(candidates)

    assert decision.selected is not None
    assert decision.selected.vertical_flip
    assert decision.status == "rejected"
    assert "mirror_or_vertical_flip_required" in decision.reasons


def test_close_top_two_candidates_require_review() -> None:
    source = textured_image()
    candidates = evaluate_orientations(
        source,
        as_rgb(source),
        path=Path("first.dcm"),
        series_uid="first",
        frame_index=0,
    )
    candidates.extend(
        evaluate_orientations(
            source.copy(),
            as_rgb(source),
            path=Path("second.dcm"),
            series_uid="second",
            frame_index=0,
        )
    )

    decision = select_image_match(candidates)

    assert decision.status == "review_required"
    assert "candidate_margin_below_threshold" in decision.reasons


def test_multiframe_orientation_pass_keeps_only_top_frame_images(
    monkeypatch,
) -> None:
    frame_count = 24
    pixels = np.stack(
        [np.full((16, 16), index + 1, dtype=np.uint16) for index in range(frame_count)]
    )
    dataset = SimpleNamespace(
        NumberOfFrames=frame_count,
        PhotometricInterpretation="MONOCHROME2",
    )
    series = SimpleNamespace(relative_paths=["series.dcm"])
    case = SimpleNamespace(series_by_uid=lambda _uid: series)
    normalized_refs: list[weakref.ReferenceType[np.ndarray]] = []
    maximum_live_normalized_frames = 0
    expanded_frame_indices: list[int] = []

    def tracked_normalize(array, _photometric="MONOCHROME2"):
        normalized = np.asarray(array, dtype=np.uint8).copy()
        normalized_refs.append(weakref.ref(normalized))
        return normalized

    def fake_match_one(candidate, _slide, **kwargs):
        nonlocal maximum_live_normalized_frames
        if kwargs["orientation"] == "identity":
            maximum_live_normalized_frames = max(
                maximum_live_normalized_frames,
                sum(reference() is not None for reference in normalized_refs),
            )
        else:
            expanded_frame_indices.append(kwargs["frame_index"])
        return linker.ImageMatchCandidate(
            path=str(kwargs["path"]),
            series_uid=kwargs["series_uid"],
            frame_index=kwargs["frame_index"],
            orientation=kwargs["orientation"],
            good_matches=20,
            inliers=18,
            inlier_ratio=0.9,
            fov_iou=0.5,
            confidence=float(kwargs["frame_index"]),
        )

    monkeypatch.setattr(linker.pydicom, "dcmread", lambda *_args, **_kwargs: dataset)
    monkeypatch.setattr(
        linker,
        "iter_pixels",
        lambda *_args, indices=None, **_kwargs: (
            pixels[index] for index in (indices or range(frame_count))
        ),
    )
    monkeypatch.setattr(linker, "normalize_u8", tracked_normalize)
    monkeypatch.setattr(linker, "_match_one", fake_match_one)

    candidates = linker._series_candidates(
        Path("/data"),
        case,
        ["series"],
        as_rgb(np.ones((16, 16), dtype=np.uint8)),
    )

    assert len(candidates) == frame_count + 12 * 3
    assert set(expanded_frame_indices) == set(range(frame_count - 12, frame_count))
    assert maximum_live_normalized_frames <= 13  # top 12 plus the active frame

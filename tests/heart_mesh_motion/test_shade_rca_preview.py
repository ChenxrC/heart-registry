"""Synthetic, non-patient checks of the small XA review protocol."""

import base64
from io import BytesIO
import json
import numpy as np
from PIL import Image, PngImagePlugin
import pytest
from pydicom.dataset import Dataset
from pydicom.tag import Tag

from experiments.heart_mesh_dynamic.probes.shade_rca_frames import (
    thumbnail,
    sample_cine,
    render_requested,
)
from experiments.heart_mesh_dynamic.probes.shade_rca_timing import (
    relative_time,
    timing_header,
)
from experiments.heart_mesh_dynamic.probes.shade_rca_report import (
    check_preview,
    compile_study,
)


def test_preview_excludes_border_and_png_metadata():
    a = np.arange(512 * 512, dtype="uint16").reshape(512, 512)
    image, crop = thumbnail(a, "MONOCHROME2")
    assert crop == [62, 62, 450, 450]
    new = np.zeros_like(a)
    new[62:450, 62:450] = a[62:450, 62:450]
    assert image == thumbnail(new, "MONOCHROME2")[0]
    check_preview(image)
    im = Image.open(BytesIO(base64.b64decode(image)))
    assert im.size == (240, 240) and not im.info
    stream = BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("test", "private")
    im.save(stream, format="PNG", pnginfo=meta)
    with pytest.raises(ValueError):
        check_preview(base64.b64encode(stream.getvalue()))
    with pytest.raises(ValueError):
        thumbnail(a, "MONOCHROME2", fraction=0.05)
    with pytest.raises(ValueError):
        thumbnail(a, "MONOCHROME2", size=256)


def test_explicit_burned_in_or_recognizable_rejected_before_decode():
    with pytest.raises(ValueError, match="burned"):
        sample_cine(dict(BurnedInAnnotation="YES"), [0.44])
    with pytest.raises(ValueError, match="recognizable"):
        sample_cine(dict(RecognizableVisualFeatures="YES"), [0.44])


def test_no_unbounded_requests(tmp_path):
    with pytest.raises(ValueError):
        render_requested(
            tmp_path, dict(cases={str(i): {"run": "s"} for i in range(5)}, ratios=[0.5])
        )
    with pytest.raises(ValueError):
        render_requested(
            tmp_path, dict(cases={"c": {"run": "s"}}, ratios=[0, 0.3, 0.7, 1])
        )


def test_frame_pointer_not_cine_rate():
    d = Dataset()
    d.NumberOfFrames = 27
    d.FrameTime = 133.333
    d.CineRate = 8
    d.AcquisitionTime = "132925.312"
    d.PatientName = "Test^Only"
    assert relative_time(d.AcquisitionTime) == pytest.approx(48565.312)
    assert relative_time("1700") is None
    assert timing_header(d)["last_frame_start_ms"] is None
    d.FrameIncrementPointer = Tag(0x00181063)
    report = timing_header(d)
    assert report["last_frame_start_ms"] == 3466.658
    assert "Test" not in json.dumps(report) and "132925" not in json.dumps(report)


def test_validate_study_and_crop():
    rows = [
        dict(series=i + 1, run_key=k, angles_deg=[p, 0], frames=8, flags=[])
        for i, (k, p) in enumerate(zip("abc", [-31, 0, 34]))
    ]
    sample = thumbnail(
        np.random.default_rng(10).integers(0, 255, (512, 512), dtype=np.uint8),
        "MONOCHROME2",
    )[0]
    payload = dict(
        images={
            k: dict(
                shape=[8, 512, 512],
                crop_xyxy=[62, 62, 450, 450],
                frame_time_ms=100.0,
                frames=[dict(index=3, png=sample)],
                sid_mm=1100.0,
                sod_mm=810.0,
                spacing_mm=[0.25, 0.25],
            )
            for k in "abc"
        },
        checks=dict(x=dict(xa_study_count=1, xa_id_count=1, ct_xa_id_equal=False)),
    )
    clock = {k: dict(frame_time_ms=100.0, frame_count=8) for k in "abc"}
    selection = dict(keys=list("abc"), initial=[3, 3, 3], note="review")

    def make(runs):
        return compile_study(
            dict(case_key="x"),
            dict(study_key="s", runs=runs),
            selection,
            payload,
            clock,
        )

    assert make(rows)["geometry"]["best"]["holdout_series"] == 2
    with pytest.raises(ValueError):
        make(rows[:-1])
    payload["images"]["c"]["crop_xyxy"] = [0, 0, 512, 512]
    with pytest.raises(ValueError):
        make(rows)

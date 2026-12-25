"""Server-side, small, cropped XA image review for an explicit shortlist.

Run together with shade_rca_screen via stdin. No writes, no source DICOM tags
containing text or patient identifiers emitted. Results remain sensitive.
"""

import base64
from io import BytesIO

import numpy as np
from PIL import Image

if __package__:
    from .shade_rca_screen import case_key, key, numeric
import logging
import os
from pathlib import Path
import warnings
import pydicom


def thumbnail(image, mono, fraction=0.12, size=240):
    """Restrict every export to the detector centre. Re-encode without ancillary data."""
    if (
        image.ndim != 2
        or min(image.shape) < 384
        or fraction < 0.12
        or not 64 <= size <= 240
    ):
        raise ValueError("geometry")
    h, w = image.shape
    y, x = int(np.ceil(h * fraction)), int(np.ceil(w * fraction))
    pix = image[y : h - y, x : w - x].astype(np.float32)
    if mono == "MONOCHROME1":
        pix = -pix
    elif mono != "MONOCHROME2":
        raise ValueError("unsupported")
    lo, hi = np.percentile(pix, [0.4, 99.6])
    if hi - lo < 1:
        raise ValueError("blank")
    pix = np.clip((pix - lo) * 232 / (hi - lo) + 10, 0, 255).astype("uint8")
    a = Image.fromarray(pix)
    a.thumbnail(
        (size, size),
        Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS,
    )
    b = BytesIO()
    a.save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode("ascii"), [x, y, w - x, h - y]


def sample_cine(ds, ratios):
    if str(ds.get("BurnedInAnnotation", "")).strip().upper() not in {"NO", ""}:
        raise ValueError("burned")
    if str(ds.get("RecognizableVisualFeatures", "")).strip().upper() == "YES":
        raise ValueError("recognizable")
    if (
        ds.Modality != "XA"
        or int(ds.get("SamplesPerPixel", 0)) != 1
        or int(ds.NumberOfFrames) < 8
    ):
        raise ValueError("not cine")
    if int(ds.Rows) * int(ds.Columns) * int(ds.NumberOfFrames) > 320_000_000:
        raise ValueError("too large")
    a = ds.pixel_array
    if a.shape != (int(ds.NumberOfFrames), int(ds.Rows), int(ds.Columns)):
        raise ValueError("shape")
    frames = []
    for i in sorted(set(round(r * (len(a) - 1)) for r in ratios)):
        encoded, rect = thumbnail(a[i], str(ds.PhotometricInterpretation))
        frames.append(dict(index=i, png=encoded))
    return dict(
        frames=frames,
        crop_xyxy=rect,
        shape=list(a.shape),
        frame_time_ms=numeric(ds.get("FrameTime")),
        rate=numeric(ds.get("CineRate")),
        spacing_mm=[numeric(x) for x in ds.ImagerPixelSpacing],
        sid_mm=numeric(ds.DistanceSourceToDetector),
        sod_mm=numeric(ds.DistanceSourceToPatient),
        annotation_tag="no" if "BurnedInAnnotation" in ds else "absent",
    )


def render_requested(root, request):
    logging.disable(logging.CRITICAL)
    ratios = request["ratios"]
    cases = request["cases"]
    if not (
        1 <= len(cases) <= 3
        and 1 <= len(ratios) <= 3
        and all(0.1 <= r <= 0.9 for r in ratios)
        and all(1 <= len(q) <= 4 for q in cases.values())
    ):
        raise ValueError("shortlist")
    images = {}
    errors = {}
    links = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in root.iterdir():
            ck = case_key(f)
            if not ck or ck not in cases or f.is_symlink() or not f.is_dir():
                continue
            want = cases[ck]
            ct_ids = set()
            xa_ids = set()
            cts = {}
            xa_study = set()
            for base, dirs, names in os.walk(f, followlinks=False):
                for name in names:
                    path = Path(base) / name
                    if path.is_symlink() or path.suffix.lower() not in {
                        ".dcm",
                        ".dicom",
                        ".ima",
                        "",
                    }:
                        continue
                    try:
                        h = pydicom.dcmread(
                            path,
                            stop_before_pixels=True,
                            specific_tags=[
                                "Modality",
                                "SOPInstanceUID",
                                "StudyInstanceUID",
                                "SeriesInstanceUID",
                                "PatientID",
                                "SeriesNumber",
                                "SliceThickness",
                                "Rows",
                                "Columns",
                            ],
                        )
                        pid = str(h.get("PatientID", "")).strip()
                        if h.Modality == "CT":
                            if pid:
                                ct_ids.add(pid)
                            ck2 = str(h.SeriesInstanceUID)
                            item = cts.setdefault(
                                ck2,
                                dict(
                                    slices=0,
                                    series=numeric(h.get("SeriesNumber")),
                                    thickness_mm=numeric(h.get("SliceThickness")),
                                    hw=[numeric(h.get(k)) for k in ("Rows", "Columns")],
                                ),
                            )
                            item["slices"] += 1
                            continue
                        if h.Modality != "XA":
                            continue
                        k = key("xa:" + str(h.SOPInstanceUID))
                        if k not in want or k in images:
                            continue
                    except Exception:
                        continue
                    try:
                        if key("xa-study:" + str(h.StudyInstanceUID)) != want[k]:
                            raise ValueError("wrong study")
                        xa_study.add(str(h.StudyInstanceUID))
                        if pid:
                            xa_ids.add(pid)
                        ds = pydicom.dcmread(path)
                        images[k] = sample_cine(ds, ratios)
                        del ds
                    except Exception as exc:
                        errors[k] = type(exc).__name__
            links[ck] = dict(
                xa_study_count=len(xa_study),
                xa_id_count=len(xa_ids),
                ct_id_count=len(ct_ids),
                ct_xa_id_equal=(xa_ids == ct_ids if xa_ids and ct_ids else None),
                ct_series=sorted(cts.values(), key=lambda x: -x["slices"])[:6],
            )
    for want in cases.values():
        for k in want:
            if k not in images and k not in errors:
                errors[k] = "absent"
    return dict(images=images, errors=errors, checks=links)

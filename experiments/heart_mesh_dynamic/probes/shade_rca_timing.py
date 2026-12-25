"""Supplemental header checks for the already selected XA runs, without images.

The only acquisition time emitted is a relative offset within one study.
No patient text, UID, date or time of day leaves the input environment.
"""

from pathlib import Path
from collections import defaultdict
import os
import re
import warnings
import logging
import pydicom

if __package__:
    from .shade_rca_screen import case_key, key, numeric, vector


def relative_time(t):
    text = str(t or "")
    if not re.fullmatch(r"[0-9]{6}(?:[.][0-9]+)?", text):
        return None
    h, m, s = int(text[:2]), int(text[2:4]), float(text[4:])
    return 3600 * h + 60 * m + s if h < 24 and m < 60 and s < 60 else None


def motion_type(m):
    return {"STATIC": "static", "DYNAMIC": "dynamic"}.get(str(m).upper(), "unspecified")


def timing_header(ds):
    increment = [int(i) for i in vector(ds.get("FrameIncrementPointer"))]
    step = numeric(ds.get("FrameTime"))
    frames = int(ds.NumberOfFrames)
    ft = 0x00181063 in increment and step is not None and step > 0
    return dict(
        frame_time_ms=step,
        frame_time_pointer=ft,
        frame_count=frames,
        last_frame_start_ms=round((frames - 1) * step, 3) if ft else None,
        positioner_motion=motion_type(ds.get("PositionerMotion")),
        table_motion=motion_type(ds.get("TableMotion")),
        table_deltas_present=any(
            t in ds
            for t in (
                "TableVerticalIncrement",
                "TableLongitudinalIncrement",
                "TableLateralIncrement",
            )
        ),
        has_ecg_markers=any(
            t in ds
            for t in (
                "TriggerTime",
                "RWaveTimeVector",
                "CardiacSignalSource",
                "NominalInterval",
                "WaveformSequence",
                "CardiacSynchronizationTechnique",
            )
        ),
        offset_s=None,
    )


def collect_timing(root, request):
    logging.disable(logging.CRITICAL)
    cases = request["cases"]
    found = {}
    times = defaultdict(list)
    tags = "Modality SOPInstanceUID StudyInstanceUID AcquisitionTime AcquisitionDate NumberOfFrames FrameTime FrameIncrementPointer PositionerMotion TableMotion TableVerticalIncrement TableLongitudinalIncrement TableLateralIncrement TriggerTime RWaveTimeVector CardiacSignalSource NominalInterval WaveformSequence CardiacSynchronizationTechnique".split()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for folder in root.iterdir():
            ck = case_key(folder)
            if ck not in cases or folder.is_symlink() or not folder.is_dir():
                continue
            selected = cases[ck]
            for base, dirs, files in os.walk(folder, followlinks=False):
                for name in files:
                    path = Path(base) / name
                    if path.is_symlink() or path.suffix.lower() not in {
                        ".dcm",
                        ".dicom",
                        ".ima",
                        "",
                    }:
                        continue
                    try:
                        ds = pydicom.dcmread(
                            path, specific_tags=tags, stop_before_pixels=True
                        )
                        if ds.Modality != "XA":
                            continue
                        k = key("xa:" + str(ds.SOPInstanceUID))
                        if (
                            k not in selected
                            or k in found
                            or key("xa-study:" + str(ds.StudyInstanceUID))
                            != selected[k]
                        ):
                            continue
                        entry = timing_header(ds)
                    except Exception:
                        continue
                    times[(ck, selected[k])].append(
                        (
                            k,
                            ds.get("AcquisitionDate"),
                            relative_time(ds.get("AcquisitionTime")),
                        )
                    )
                    found[k] = entry
    for group in times.values():
        dates = {row[1] for row in group}
        if len(dates) == 1 and all(dates) and all(row[2] is not None for row in group):
            start = min(row[2] for row in group)
            for k, _, time in group:
                found[k]["offset_s"] = round(time - start, 3)
    return found

"""Read-only, standalone DICOM header screen. Python 3.11 and pydicom only.

Use on a directory of numbered study folders. Output is pseudonymous JSON on
stdout. No pixel decoding, side inference from angles, or CT-XA identity claim.
"""

import argparse
import hashlib
import itertools
import json
import logging
import math
import os
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import pydicom


ECG = (
    "TriggerTime",
    "RWaveTimeVector",
    "WaveformSequence",
    "CardiacSignalSource",
    "NominalInterval",
    "HeartRate",
    "CardiacSynchronizationTechnique",
)
TAGS = (
    """
Modality StudyInstanceUID SeriesInstanceUID SOPInstanceUID SeriesNumber
NumberOfFrames PositionerPrimaryAngle PositionerSecondaryAngle PositionerMotion
PositionerPrimaryAngleIncrement PositionerSecondaryAngleIncrement
DistanceSourceToDetector DistanceSourceToPatient ImagerPixelSpacing
SeriesDescription ProtocolName FrameTime FrameTimeVector CineRate
""".split()
    + list(ECG)
)


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def case_key(folder):
    # Match the existing research inventory without exporting its private mapping.
    prefix = re.match(r"^[0-9]+", folder.name)
    return key("registry-research-v1:" + prefix[0]) if prefix else None


def numeric(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def vector(value):
    if value is None:
        return []
    return (
        list(value)
        if hasattr(value, "__iter__") and not isinstance(value, str)
        else [value]
    )


def header_side(ds):
    # These text fields can describe a protocol rather than the injected vessel.
    text = " ".join(
        str(ds.get(t, "")) for t in ("SeriesDescription", "ProtocolName")
    ).upper()
    right = re.search(r"(?<![A-Z])RCA(?![A-Z])|RIGHT[ _-]*CORONARY|右冠", text)
    left = re.search(
        r"(?<![A-Z])(?:LCA|LAD|LCX|LMCA)(?![A-Z])|LEFT[ _-]*CORONARY|左冠", text
    )
    if right and left:
        return "ambiguous"
    return "RCA" if right else "LCA" if left else "unspecified"


def axis(view):
    # Nominal rotated-u geometry, as in build_ct_dr_3d_viewer.detector_basis.
    p, s = map(math.radians, view["angles_deg"])
    return -math.sin(p) * math.cos(s), math.cos(p) * math.cos(s), math.sin(s)


def best_three(views, min_angle):
    """Maximise worst pairwise acute angle, treating opposing axes as redundant."""
    if len(views) < 3:
        return None
    rays = [axis(v) for v in views]
    angles = {}
    for i, j in itertools.combinations(range(len(views)), 2):
        cosine = abs(sum(x * y for x, y in zip(rays[i], rays[j])))
        angles[i, j] = math.degrees(math.acos(min(1.0, cosine)))
    result = None
    best = None
    for i, j, k in itertools.combinations(range(len(views)), 3):
        values = [angles[i, j], angles[i, k], angles[j, k]]
        if min(values) + 1e-8 < min_angle:
            continue
        chosen = [views[i], views[j], views[k]]
        score = (min(values), min(v["frames"] for v in chosen))
        if best is None or score > best:
            best = score
            result = dict(
                run_keys=[v["run_key"] for v in chosen],
                series=[v["series"] for v in chosen],
                min_angle_deg=round(min(values), 2),
                pair_angles_deg=[round(v, 2) for v in values],
            )
    return result


def view_header(ds, reviews, min_frames):
    run_key = key("xa:" + str(ds.SOPInstanceUID))
    angles = [
        numeric(ds.get("Positioner" + p + "Angle")) for p in ("Primary", "Secondary")
    ]
    frames = int(ds.get("NumberOfFrames") or 1)
    flags = []
    if frames < min_frames:
        flags.append("short")
    if any(a is None or abs(a) > 180 for a in angles):
        flags.append("missing_or_invalid_angle")
    increments = [
        numeric(i)
        for p in ("Primary", "Secondary")
        for i in vector(ds.get("Positioner" + p + "AngleIncrement"))
    ]
    if str(ds.get("PositionerMotion", "")).upper() != "STATIC" or any(
        x != 0 for x in increments
    ):
        flags.append("motion_or_unknown")
    sid, sod = (
        numeric(ds.get("DistanceSourceTo" + s)) for s in ("Detector", "Patient")
    )
    spacing = [numeric(x) for x in vector(ds.get("ImagerPixelSpacing"))]
    if not (
        sid
        and sod
        and sid > sod > 0
        and len(spacing) == 2
        and all(x and x > 0 for x in spacing)
    ):
        flags.append("incomplete_geometry")
    number = int(ds.get("SeriesNumber") or 0)
    return dict(
        run_key=run_key,
        series=number if 0 < number < 10000 else None,
        frames=frames,
        angles_deg=angles,
        flags=flags,
        header_hint=header_side(ds),
        review=reviews.get(run_key, "unreviewed"),
        timing_tags=[
            t for t in ("FrameTime", "FrameTimeVector", "CineRate") if t in ds
        ],
        cardiac_tags=[t for t in ECG if t in ds],
    )


def summarize_study(study, runs, min_angle):
    runs.sort(key=lambda r: (r["series"] or 0, r["run_key"]))
    usable = [r for r in runs if not r["flags"]]
    reviewed = [r for r in usable if r["review"] == "RCA"]
    hinted = reviewed + [
        r for r in usable if r["review"] == "unreviewed" and r["header_hint"] == "RCA"
    ]
    return dict(
        study_key=key("xa-study:" + study),
        runs=runs,
        eligible_count=len(usable),
        reviewed_rca_count=len(reviewed),
        geometry_only=best_three(usable, min_angle),
        rca_with_header_hints=best_three(hinted, min_angle),
        reviewed_rca=best_three(reviewed, min_angle),
    )


def scan_case(folder, reviews, min_frames, min_angle):
    seen, studies, ct, counts = set(), defaultdict(list), Counter(), Counter()

    def failed(_):
        counts["directory_errors"] += 1

    for base, dirs, names in os.walk(folder, onerror=failed, followlinks=False):
        dirs.sort()
        for name in sorted(names):
            path = Path(base) / name
            if (
                path.suffix.lower() not in {".dcm", ".ima", ".dicom", ""}
                or path.is_symlink()
            ):
                continue
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=TAGS)
                uid = str(ds.SOPInstanceUID)
                if not uid:
                    raise ValueError
                if uid in seen:
                    counts["duplicate_sop"] += 1
                    continue
                seen.add(uid)
                if ds.Modality == "CT" and ds.get("SeriesInstanceUID"):
                    ct[str(ds.SeriesInstanceUID)] += int(ds.get("NumberOfFrames") or 1)
                elif ds.Modality == "XA" and ds.get("StudyInstanceUID"):
                    runs = studies[str(ds.StudyInstanceUID)]
                    runs.append(view_header(ds, reviews, min_frames))
                elif ds.Modality in {"XA", "CT"}:
                    counts["missing_uid"] += 1
                elif ds.Modality in {"RF", "ECG"}:
                    counts[str(ds.Modality)] += 1
                else:
                    counts["other"] += 1
            except Exception:
                # Never log filenames, DICOM text or exception details across SSH.
                counts["read_errors"] += 1
    return dict(
        case_key=case_key(folder),
        ct_series_frames=sorted(ct.values(), reverse=True),
        xa_studies=[
            summarize_study(uid, runs, min_angle)
            for uid, runs in sorted(studies.items())
        ],
        counts=dict(counts),
    )


def screen(root, reviews=None, case_keys=(), min_frames=8, min_angle=12.0):
    if min_frames < 2 or not 0 < min_angle <= 90:
        raise ValueError
    reviews = reviews or {}
    if not isinstance(reviews, dict) or any(
        v not in {"RCA", "LCA", "other", "unclear"} for v in reviews.values()
    ):
        raise ValueError
    allowed = set(case_keys)
    folders = {}
    for folder in sorted(root.iterdir()):
        token = case_key(folder)
        if (
            not token
            or (allowed and token not in allowed)
            or folder.is_symlink()
            or not folder.is_dir()
        ):
            continue
        if token in folders:
            raise ValueError("Ambiguous case prefix")
        folders[token] = folder
    if not folders or allowed.difference(folders):
        raise ValueError("Case selection unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cases = [scan_case(p, reviews, min_frames, min_angle) for p in folders.values()]
    studies = [s for c in cases for s in c["xa_studies"]]
    if set(reviews).difference(r["run_key"] for s in studies for r in s["runs"]):
        raise ValueError("Unmatched review")
    return dict(
        schema=1,
        min_frames=min_frames,
        min_angle_deg=min_angle,
        ct_xa_identity_verified=False,
        phase_sync_verified=False,
        case_count=len(cases),
        xa_study_count=len(studies),
        study_counts={
            field: sum(s[field] is not None for s in studies)
            for field in ("geometry_only", "rca_with_header_hints", "reviewed_rca")
        },
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case-key", action="append", default=[])
    parser.add_argument(
        "--reviews",
        type=Path,
        help="JSON object mapping run_key to RCA, LCA, other or unclear",
    )
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--min-angle", type=float, default=12.0)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        reviews = (
            json.loads(args.reviews.read_text(encoding="utf-8")) if args.reviews else {}
        )
        result = screen(
            args.root, reviews, args.case_key, args.min_frames, args.min_angle
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    except Exception as exc:
        sys.exit(
            f"Screen failed ({type(exc).__name__}). Check folder selection, permissions and review keys."
        )


if __name__ == "__main__":
    main()

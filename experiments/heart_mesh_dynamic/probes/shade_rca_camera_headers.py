"""Read only the allowlisted geometric header fields of an existing shortlist.

Invoked from the same server-side interpreter as shade_rca_screen. No pixel
data, private tags, names, original UIDs or dates are returned.
"""

import os
from pathlib import Path
import warnings

import pydicom

if __package__:
    from .shade_rca_screen import case_key, key, numeric, vector

NUMERICAL = """
DistanceSourceToIsocenter DistanceSourceToPatient DistanceSourceToDetector
ObjectPixelSpacingInCenterOfBeam ImagerPixelSpacing PixelSpacing
EstimatedRadiographicMagnificationFactor FieldOfViewDimensions FieldOfViewOrigin
FieldOfViewRotation DetectorActiveOrigin DetectorActiveDimensions DetectorElementSpacing
TableXPositionToIsocenter TableYPositionToIsocenter TableZPositionToIsocenter
TableHeight TableTraverse TableAngle TablePosition TableHorizontalRotationAngle
DetectorXPositionToIsocenter DetectorYPositionToIsocenter DetectorZPositionToIsocenter
PositionerPrimaryAngle PositionerSecondaryAngle DetectorPrimaryAngle DetectorSecondaryAngle
PositionerIsocenterPrimaryAngle PositionerIsocenterSecondaryAngle PositionerIsocenterDetectorRotationAngle
DetectorIsocenterPrimaryAngle DetectorIsocenterSecondaryAngle ImagePositionPatient ImageOrientationPatient
ShutterLeftVerticalEdge ShutterRightVerticalEdge ShutterUpperHorizontalEdge ShutterLowerHorizontalEdge
""".split()
PRESENCE = """
FrameOfReferenceUID TableFrameOfReferenceUID TablePositionSequence PositionerPositionSequence
FieldOfViewSequence IsocenterReferenceSystemSequence XRayGeometrySequence DetectorPositionSequence
PerFrameFunctionalGroupsSequence SharedFunctionalGroupsSequence TableVerticalIncrement
TableLateralIncrement TableLongitudinalIncrement
""".split()


def extract_geometry(ds):
    values = {}
    for field in NUMERICAL:
        if field not in ds:
            continue
        val = vector(ds.get(field))
        if 0 < len(val) <= 9 and all(numeric(x) is not None for x in val):
            values[field] = [numeric(x) for x in val]
    flip = str(ds.get("FieldOfViewHorizontalFlip", ""))
    return dict(
        values=values,
        flip=flip if flip in {"YES", "NO"} else None,
        present=[field for field in PRESENCE if field in ds],
    )


def camera_headers(root, request):
    tags = (
        ["SOPInstanceUID", "StudyInstanceUID", "Modality", "FieldOfViewHorizontalFlip"]
        + NUMERICAL
        + PRESENCE
    )
    chosen = request["cases"]
    if not 1 <= len(chosen) <= 3 or any(len(v) != 3 for v in chosen.values()):
        raise ValueError("Three-view shortlist only")
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for folder in root.iterdir():
            case = case_key(folder)
            if case not in chosen or folder.is_symlink() or not folder.is_dir():
                continue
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
                            k not in chosen[case]
                            or key("xa-study:" + str(ds.StudyInstanceUID))
                            != chosen[case][k]
                        ):
                            continue
                    except Exception:
                        continue
                    out[k] = extract_geometry(ds)
    if set(out) != {k for sub in chosen.values() for k in sub}:
        raise ValueError("Shortlist mismatch")
    return out

"""Read the explicit XA shortlist in memory and return numerical summaries only."""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import warnings

import numpy as np
import pydicom

if __package__:
    from ctdr_pipeline.heart_mesh_motion.xa_background_control import background_control
    from ctdr_pipeline.heart_mesh_motion.xa_landmark_tracker import track_landmarks
    from ctdr_pipeline.heart_mesh_motion.xa_cine_signals import motion_summary, static_triplets
    from ctdr_pipeline.heart_mesh_motion.xa_background_wide import reciprocal_control
    from ctdr_pipeline.heart_mesh_motion.xa_short_tracker import short_tracks


def _key(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _locate(folder, group):
    files = {}
    for base, _, names in os.walk(folder, followlinks=False):
        for name in names:
            p = Path(base)/name
            if p.is_symlink() or p.suffix.lower() not in (".dcm", ".dicom", ".ima", ""):
                continue
            try:
                h = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=[
                    "Modality", "SOPInstanceUID", "StudyInstanceUID", "SeriesNumber"])
                if h.Modality != "XA" or _key("xa-study:"+str(h.StudyInstanceUID)) != group["study"]:
                    continue
                s = str(int(h.SeriesNumber))
                if s not in group["runs"] or _key("xa:"+str(h.SOPInstanceUID)) != group["runs"][s]["key"]:
                    continue
                files[s] = p
            except (AttributeError, pydicom.errors.InvalidDicomError, ValueError):
                continue
    if files.keys() != group["runs"].keys():
        raise ValueError("Missing requested XA")
    return files


def _load(path, request):
    ds = pydicom.dcmread(path)
    n = int(ds.NumberOfFrames)
    if (n != request["n"] or not 8 <= n <= 150 or int(ds.Rows) != 512
            or int(ds.Columns) != 512 or ds.PhotometricInterpretation not in ("MONOCHROME1", "MONOCHROME2")
            or ds.SamplesPerPixel != 1 or str(ds.PositionerMotion).upper() != "STATIC"):
        raise ValueError("Unexpected cine")
    angles = [float(ds.PositionerPrimaryAngle), float(ds.PositionerSecondaryAngle)]
    if not np.allclose(angles, request["angles"], atol=.01):
        raise ValueError("Different acquisition")
    dt = float(ds.FrameTime)
    if "points" in request and abs(dt-133.333) > .01:
        raise ValueError("Different frame clock")
    magnification = float(ds.DistanceSourceToDetector)/float(ds.DistanceSourceToPatient)
    scale = magnification/np.mean(np.array(ds.ImagerPixelSpacing, float))
    raw = ds.pixel_array.astype(np.float32)
    if raw.shape != (n, 512, 512):
        raise ValueError("Wrong frame dimensions")
    if ds.PhotometricInterpretation == "MONOCHROME1":
        raw *= -1
    lo, hi = np.percentile(raw[:, 56:456:4, 56:456:4], [.1, 99.9])
    if hi <= lo:
        raise ValueError("Blank")
    raw -= lo
    raw /= hi-lo
    return np.clip(raw, 0, 1, out=raw), float(scale), dt


def collect_cines(root, plan):
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    output = {}
    for folder in Path(root).iterdir():
        prefix = re.match(r"^[0-9]+", folder.name)
        if not prefix or folder.is_symlink() or not folder.is_dir():
            continue
        key = _key("registry-research-v1:"+prefix[0])
        if key not in plan:
            continue
        g = plan[key]
        if g["label"] in output:
            raise ValueError("Repeated group")
        paths = _locate(folder, g)
        runs, controls, wide, surfaces = {}, {}, {}, []
        ref, ref_scale = None, None
        for s, req in g["runs"].items():
            if "points" not in req:
                continue
            frames, scale, dt = _load(paths[s], req)
            tracks = track_landmarks(frames, req["frame"]-1, req["points"])
            motion, static = motion_summary(frames, req["points"], tracks)
            short = short_tracks(frames, req["frame"]-1, req["points"])
            runs[s] = dict(n=len(frames), dt=dt, anchor=req["frame"], tracks=tracks,
                           motion=motion, short=short)
            surfaces.append(static)
            if s == g["ref"]:
                ref, ref_scale = frames, scale
            del frames
        if ref is None or len(surfaces) != 3:
            raise ValueError("Missing control reference")
        for s, req in g["runs"].items():
            if "points" in req:
                continue
            frames, scale, _ = _load(paths[s], req)
            controls[s] = background_control(ref, frames, ref_scale/scale)
            wide[s] = reciprocal_control(ref, frames, ref_scale/scale)
            del frames
        output[g["label"]] = dict(runs=runs, ref=g["ref"], controls=controls, wide=wide,
                                   cross_angle=static_triplets(surfaces))
        del ref
    if set(output) != {"A", "B"}:
        raise ValueError("Incomplete selection")
    return output

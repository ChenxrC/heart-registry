"""Independent local transfer input. No derived coordinates cross case directories."""

import argparse
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
import torch

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    reserve_output,
    sha256,
    write_json,
)
from tools.run_xa_vessel_segmentation import deepsa_probabilities, load_deepsa


def verify_grid(volume, headers):
    """Test all slices, including the sign of the slice direction from ordered IPPs."""
    if len(headers) != volume.GetSize()[2]:
        raise ValueError("CT slice count")
    for i, d in enumerate(headers):
        ij = np.array(d.ImageOrientationPatient, dtype=float).reshape(2, 3)
        spac = np.array(d.PixelSpacing, dtype=float)
        for u, v in ((0, 0), (int(d.Columns) - 1, int(d.Rows) - 1)):
            pt = np.array(d.ImagePositionPatient, dtype=float) + (
                ij[0] * spac[1] * u + ij[1] * spac[0] * v
            )
            if not np.allclose(pt, volume.TransformIndexToPhysicalPoint((u, v, i)), atol=0.01, rtol=0):
                raise ValueError(f"DICOM grid mismatch at slice {i}")


def read_inputs(folder, out, code, weights):
    files = {}
    scans = {}
    ct = []
    headers = []
    for sub in folder.iterdir():
        if not sub.is_dir() or not sub.name.startswith(("XA", "CT")):
            continue
        for f in sub.rglob("*"):
            if not f.is_file():
                continue
            ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
            if ds.get("Modality") not in ("CT", "XA"):
                continue
            n = int(ds.SeriesNumber)
            if ds.Modality == "CT":
                if n != 4:
                    continue
                ct.append((float(ds.ImagePositionPatient[2]), f, ds))
            else:
                if n in scans:
                    raise ValueError("Duplicate XA run")
                scans[n] = (f, ds)
            headers.append(ds)
            files[f] = sha256(f)
    if set(scans) != set(range(1, 8)) or len(ct) < 100:
        raise ValueError("Unexpected transfer inventory")
    for key in ["PatientName", "PatientSex", "PatientBirthDate"]:
        if len({str(o.get(key, "")) for o in headers}) != 1 or not str(headers[0].get(key, "")):
            raise ValueError("CT/XA consistency check failed")
    for kind in ("CT", "XA"):
        group = [o for o in headers if o.Modality == kind]
        if len({o.StudyInstanceUID for o in group}) != 1:
            raise ValueError("Mixed study")
    ct.sort(key=lambda r: -r[0])
    steps = -np.diff([z for z, f, o in ct])
    if min(steps) <= 0 or np.ptp(steps) > 0.01:
        raise ValueError("CT spacing")
    files[weights] = sha256(weights)
    files[code / "models.py"] = sha256(code / "models.py")
    out = reserve_output([folder, code, weights], out)
    volume = sitk.ReadImage([str(f) for z, f, o in ct], sitk.sitkInt16)
    verify_grid(volume, [o for z, f, o in ct])
    # Drop private header fields and preserve the original physical coordinate frame.
    for key in volume.GetMetaDataKeys():
        volume.EraseMetaData(key)
    sitk.WriteImage(volume, str(out / "ct.nii.gz"), True)
    meta = {}
    data = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_deepsa(code, weights, device)
    for i, (f, ds) in sorted(scans.items()):
        if ds.PhotometricInterpretation != "MONOCHROME2" or ds.BitsStored != 8:
            raise ValueError("Unexpected intensity")
        n = int(ds.NumberOfFrames)
        meta[i] = dict(
            number=i,
            primary=float(ds.PositionerPrimaryAngle),
            secondary=float(ds.PositionerSecondaryAngle),
            sid=float(ds.DistanceSourceToDetector),
            sod=float(ds.DistanceSourceToPatient),
            spacing=list(map(float, ds.ImagerPixelSpacing)),
            frame_ms=float(ds.FrameTime),
            frames=n,
            trigger=any(k in ds for k in ["TriggerTime", "WaveformSequence", "CardiacNumberOfImages"]),
        )
        a = pydicom.dcmread(f).pixel_array
        if a.shape != (n, 512, 512):
            raise ValueError("Dimensions")
        data[f"image{i}"] = a
        if i in (2, 3):
            prob = deepsa_probabilities(a, model, device)
            data[f"prob{i}"] = np.rint(255 * prob).astype("u1")
        print(i, n, flush=True)
    assert_unchanged(files)
    np.savez_compressed(out / "scans.npz", **data)
    write_json(
        out / "report.json",
        dict(
            meta=meta,
            ct_slices=len(ct),
            checksums=sorted(files.values()),
            weights=files[weights],
            matched_name_birth_sex=True,
            patient_id_equal=len({str(o.PatientID) for o in headers}) == 1,
            clinical_use=False,
            verified_linkage=False,
            patient_true_3d_tre_mm=None,
        ),
    )
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["folder", "out", "code", "weights"]:
        parser.add_argument(key, type=Path)
    r = parser.parse_args()
    read_inputs(r.folder.resolve(), r.out.resolve(), r.code.resolve(), r.weights.resolve())

"""Reinsert exported CT patches and independently project the materialized voxels."""

import argparse
from pathlib import Path
import cv2
import numpy as np
import SimpleITK as sitk
from ctdr_pipeline.heart_mesh_motion import bone_drr_fit as bf
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json
from ctdr_pipeline.heart_mesh_motion.ray_drr import RayDRR, affine
from .fixed_inputs import Inputs
from .fixed_motion import read_stage
from .next_calibrate import stage


def verify(joint, source, out):
    cv2.setNumThreads(1)
    d = Inputs()
    s, camcp = read_stage(d, joint)
    r = stage(source)
    cp = d.load(source / "checkpoint.json")
    if camcp["report.json"] != r["camera_sha"]:
        raise ValueError("Changed camera")
    for file, digest in cp.items():
        d.sources[source / file] = digest
    cam = CameraData(**s["views"]["7"]["camera"])
    ct = d.ct()
    hu = sitk.GetArrayFromImage(ct)
    p = np.array(r["geometry"]["pivot_lps_mm"])
    raw = d.archive(source / "images.npz", cp["images.npz"])
    o = np.array(r["geometry"]["crop_origin_xyz_index"])
    sl = tuple(
        slice(a, a + b) for a, b in zip(o[::-1], r["geometry"]["crop_size_xyz"][::-1])
    )
    w = sitk.ReadImage(str(source / "support.nii.gz"))
    active = sitk.GetArrayFromImage(w) > 0
    ref = sitk.ReadImage(str(source / "ct_ref.nii.gz"))
    refvox = sitk.GetArrayFromImage(ref)
    expected = sitk.RegionOfInterest(ct, r["geometry"]["crop_size_xyz"], o.tolist())
    if (
        not w.IsSameImageGeometryAs(expected)
        or not ref.IsSameImageGeometryAs(expected)
        or not np.array_equal(hu[sl], refvox)
    ):
        raise ValueError("Native coordinates or HU mismatch")
    if int(active.sum()) != r["sample_size"]:
        raise ValueError("Changed support")
    rows = []
    for i in range(len(r["fit"]["q"])):
        moved = sitk.ReadImage(str(source / f"ct_f{i:02d}.nii.gz"))
        src = sitk.GetArrayFromImage(moved)
        if not moved.IsSameImageGeometryAs(w) or not np.array_equal(
            src[~active], refvox[~active]
        ):
            raise ValueError("Inconsistent grid or static region")
        hu[sl] = src
        with RayDRR(np.clip(1 + hu.astype("f4") * 0.001, 0, 2.5), *affine(ct)) as rdr:
            pred = rdr.render(cam, p, 512, 0.8, d.meta[7]["source_to_patient_mm"])[0][
                :, ::-1
            ].copy()
        diff = pred - raw["adjusted"][i]
        rms = [
            float(np.sqrt(np.mean(z[raw["held"]] ** 2)))
            for z in (diff, bf.blur(diff, 2.8))
        ]
        rows.append(dict(index=i, native=rms[0], blur_2_8=rms[1]))
    d.verify()
    out = reserve_output([joint, source], out)
    write_json(
        out / "report.json",
        dict(
            archive_sha=cp["report.json"],
            native_grid=True,
            static_voxels_unchanged=True,
            frame_rms_integral=rows,
        ),
    )
    write_json(out / "checkpoint.json", {"report.json": sha256(out / "report.json")})
    print(
        "Peak held-region re-render RMS in integral units",
        max(x["native"] for x in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("joint", "source", "out"):
        parser.add_argument(arg, type=Path)
    verify(**vars(parser.parse_args()))

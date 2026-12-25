"""Repeat the bone-only calibration in a second acquisition. Independent camera origins."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import center_of_mass

from build_ct_dr_3d_viewer import OrientationCandidate, detector_basis
from ctdr_pipeline.heart_mesh_motion import bone_drr_fit as bf
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json
from ctdr_pipeline.heart_mesh_motion.ray_drr import RayDRR, affine, pose

from .fixed_static import display


def read(p):
    return json.loads(p.read_text("utf8"))


def stage(path):
    cp = read(path / "checkpoint.json")
    for k, v in cp.items():
        if Path(k).name != k or sha256(path / k) != v:
            raise ValueError("Source changed")
    return read(path / "report.json")


def get_labels(folder, ct_path):
    labels = read(folder / "report.json")
    if (
        sha256(ct_path) != labels["input_sha256"]
        or sha256(folder / "labels.nii.gz") != labels["output_sha256"]
    ):
        raise ValueError("CT or label identity mismatch")
    im = sitk.ReadImage(str(folder / "labels.nii.gz"))
    return im, sitk.GetArrayFromImage(im)


def nominal(m, pivot):
    basis = detector_basis(m["primary"], m["secondary"], OrientationCandidate(1, -1, "patient_x", 0))
    u, v, n = -np.asarray(basis.u_lps), np.asarray(basis.v_lps), -np.asarray(basis.n_lps)
    src = pivot - m["sod"] * n
    return CameraData(src, u, v, n, src + m["sid"] * n, [255.5, 255.5], m["spacing"], (512, 512), {})


def bone(ct):
    arr = sitk.GetArrayFromImage(ct).astype("f4")
    vol = np.clip((arr - 145.0) / 620.0, 0, 1.4) + 0.06 * np.clip((arr + 900.0) / 900, 0, 1)
    for axis in range(3):
        for j in range(4):
            for index in (j, -j - 1):
                sl = [slice(None)] * 3
                sl[axis] = index
                vol[tuple(sl)] *= j / 4
    return vol


def translation(ref, img):
    """Median block offset with independent texture votes, relative to precontrast."""
    votes = []

    def hp(a):
        return cv2.GaussianBlur(a.astype("f4"), (0, 0), 1.2) - cv2.GaussianBlur(
            a.astype("f4"), (0, 0), 6.0
        )

    a, b = hp(ref), hp(img)
    for y in range(52, 454, 75):
        for x in range(52, 454, 75):
            box = a[y : y + 66, x : x + 66]
            if box.std() < 1.1:
                continue
            xx = max(0, x - 70)
            yy = max(0, y - 45)
            mat = cv2.matchTemplate(b[yy : y + 111, xx : x + 136], box, cv2.TM_CCOEFF_NORMED)
            _, score, _, where = cv2.minMaxLoc(mat)
            if score > 0.52:
                votes.append([where[0] + xx - x, where[1] + yy - y])
    if not votes:
        return None
    m = np.median(votes, 0)
    close = np.linalg.norm(np.array(votes) - m, axis=1) < 3.5
    if close.sum() < 3:
        return None
    return dict(
        offset=np.round(np.median(np.array(votes)[close], axis=0), 2).tolist(),
        inliers=int(close.sum()),
        votes=len(votes),
    )


def fit(folder, labels, out):
    cv2.setNumThreads(1)
    data = stage(folder)
    report = dict(
        views={},
        clinical_use=False,
        geometry_accepted=False,
        patient_true_3d_tre_mm=None,
        scope="Case B only. No patient coordinates or cine from case A. Source-side convention from prior study.",
    )
    ct = sitk.ReadImage(str(folder / "ct.nii.gz"))
    im, a = get_labels(labels, folder / "ct.nii.gz")
    pivot = np.asarray(
        im.TransformContinuousIndexToPhysicalPoint(center_of_mass((a > 0) & (a < 6))[::-1])
    )
    out = reserve_output([folder, labels], out)
    report["heart_center_mm"] = pivot.tolist()
    del a
    y, x = np.indices((512, 512))
    with np.load(folder / "scans.npz") as files, RayDRR(bone(ct), *affine(ct)) as ray:
        for n in [2, 3, 1]:
            m = data["meta"][str(n)]
            raw = files[f"image{n}"]
            bg = np.median(raw[:4], axis=0).astype("f4")
            seed = nominal(m, pivot)
            if n == 1:
                # Approximate detector centre lies superior to the heart on a full chest localizer.
                seed = pose(
                    seed,
                    pivot,
                    np.r_[
                        np.array([0, -48, 0]) @ np.array([seed.u_lps, seed.v_lps, seed.n_lps]),
                        [0, 0, 0],
                    ],
                )
            target = bg[:, ::-1].copy()
            include = (
                (y > 14) & (y < 490) & (x > 12) & (x < 315)
                if n != 1
                else (y > 60) & (y < 440) & (x > 90) & (x < 418)
            )
            hold = include & (((y >= 76) & (y < 129)) | ((y >= 342) & (y < 404)))
            train = include & ~(cv2.dilate(hold.astype("u1"), np.ones((9, 9), "u1")) > 0)
            candidates = []
            for offset in [[0.0, 0.0, 0.0], [0.0, 8.0, 0.0]]:
                c = pose(seed, pivot, np.r_[np.zeros(3), offset])
                fits, starts = bf.fit_view(
                    ray,
                    c,
                    pivot,
                    target,
                    train,
                    [[0.0, 0.0, 0.0], [0.0, -20.0, 0.0], [0.0, 20.0, 0.0]],
                    m["sod"],
                    global_search=True,
                    rot_limit=11.0,
                    image_first=True,
                )
                for cam, info in fits[:4]:
                    dr = ray.render(cam, pivot, 512, 1.0, m["sod"])[0]
                    tr, va = bf.test_scores(target, [train, hold], dr)
                    candidates.append((cam, dict(init=offset, train=tr, held=va, **info)))
            valid = [
                i for i, (c, it) in enumerate(candidates) if it["converged"] and not it["bound_hit"]
            ]
            if not valid:
                raise ValueError("No interior converged solution")
            idx = max(valid, key=lambda i: candidates[i][1]["train"])
            refined, info = candidates[idx]
            before = ray.render(seed, pivot, 512, 1.0, m["sod"])[0]
            after = ray.render(refined, pivot, 512, 1.0, m["sod"])[0]
            initial = bf.test_scores(target, [train, hold], before)
            row = dict(
                seed=seed.to_dict(),
                camera=refined.to_dict(),
                selected=idx,
                train=info["train"],
                held=info["held"],
                initial=initial,
                candidates=[item for c, item in candidates],
                shifts=[translation(bg, f) for f in raw],
            )
            report["views"][n] = row
            print(
                n,
                initial,
                info["train"],
                info["held"],
                "offsets",
                [t["offset"] if t else None for t in row["shifts"]],
                flush=True,
            )
            np.savez_compressed(
                out / f"s{n}.npz",
                background=bg,
                seed=display(before, include)[:, ::-1],
                drr=display(after, include)[:, ::-1],
                hold=hold[:, ::-1],
            )
    stage(folder)
    write_json(out / "report.json", report)
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "labels", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    fit(a.folder, a.labels, a.output)

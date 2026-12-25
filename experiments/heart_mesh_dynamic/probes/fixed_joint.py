"""Soft shared device orientation correction. Cameras freeze before any vessel reads."""

import argparse
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from build_ct_dr_3d_viewer import OrientationCandidate, detector_basis
from ctdr_pipeline.heart_mesh_motion import bone_drr_fit as bf
from ctdr_pipeline.heart_mesh_motion.conditional_bone_pose import evaluate_records
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json
from ctdr_pipeline.heart_mesh_motion.ray_drr import (
    RayDRR,
    affine,
    pose,
    rotation_jacobian,
)

from . import _rca_inputs as local
from .fixed_inputs import VIEWS, Inputs
from .fixed_static import display, oriented_records
from .s2_reanchor import _mask_mesh, load_authorized_image


def orientation(camera, meta, reflected):
    raw = detector_basis(
        meta["primary_angle_deg"],
        meta["secondary_angle_deg"],
        OrientationCandidate(1, -1, "patient_x", 0),
    )
    k = -1 if reflected else 1
    return np.column_stack((camera.u_lps * k, camera.v_lps, k * camera.n_lps)) @ np.array(
        [raw.u_lps, raw.v_lps, raw.n_lps]
    )


def angles(cams, d, reflected):
    return np.array(
        [
            Rotation.from_matrix(orientation(c, d.meta[n], reflected)).as_rotvec(degrees=True)
            for n, c in zip(VIEWS, cams, strict=True)
        ]
    )


def joint(ray, d, start, reflected, targets, masks):
    dd = np.array([2.0, 2.0, 6.0, 1.0, 1.0, 1.0])
    axes = np.array([np.stack([c.u_lps, c.v_lps, c.n_lps]) for c in start])
    sod = [d.meta[n]["source_to_patient_mm"] for n in VIEWS]
    base_rot = angles(start, d, reflected)

    def physical(z):
        t = z.reshape(3, 6) * dd
        t[:, :3] = np.einsum("ij,ijk->ik", t[:, :3], axes)
        return t

    def make(z):
        return [pose(c, d.pivot, t) for c, t in zip(start, physical(z))]

    def rot_value(rot):
        adj = (
            Rotation.from_rotvec(rot, degrees=True) * Rotation.from_rotvec(base_rot, degrees=True)
        ).as_rotvec(degrees=True)
        return 0.0018 * ((adj - adj.mean(0)) ** 2).sum()

    def prior(z):
        p = z.reshape(3, 6) * dd
        reg = np.array(
            [
                [9.0, 10.0, 17.0, 6.0, 6.0, 6.0],
                [9.0, 10.0, 17.0, 6.0, 6.0, 6.0],
                [6.0, 7.0, 19.0, 8.0, 8.0, 8.0],
            ]
        )
        value = 0.004 * ((p / reg) ** 2).sum() + rot_value(p[:, 3:])
        grad = 0.008 * p * dd / reg**2
        for i in range(3):
            for j in range(3, 6):
                w = p.copy()
                w[i, j] += 0.0001
                v = w.copy()
                v[i, j] -= 0.0002
                grad[i, j] += (rot_value(w[:, 3:]) - rot_value(v[:, 3:])) / 0.0002
        return value, grad.ravel()

    def optimize(z, size, step, iterations):
        metrics = [bf.make_metric(x, mask[0], size, (0.8, 5.0)) for x, mask in zip(targets, masks)]

        def objective(q):
            total, grad = prior(q)
            for i, (cam, t, metric) in enumerate(zip(make(q), physical(q), metrics)):
                f = ray.render(cam, d.pivot + t[:3], size, step, sod[i])
                score, image_grad = metric.value_grad(f[0])
                g = np.einsum("ihw,hw->i", f[1:], image_grad, dtype="f8")
                grad[6 * i : 6 * i + 6] -= (
                    np.r_[axes[i] @ g[:3], np.deg2rad(g[3:] @ rotation_jacobian(t[3:]))] * dd
                )
                total -= score
            return float(total), grad

        limits = np.tile(np.array([12.0, 12.0, 25.0, 12.0, 12.0, 12.0]) / dd, 3)
        return minimize(
            objective,
            z,
            jac=True,
            bounds=list(zip(-limits, limits)),
            method="L-BFGS-B",
            options=dict(maxiter=iterations, ftol=2e-6, gtol=6e-5, maxls=24),
        )

    options = []
    mean = base_rot[:2].mean(0)
    x = np.zeros((3, 6))
    for rot in (np.zeros(3), mean - base_rot[-1]):
        x[2, 3:] = rot
        fit = optimize(x.ravel(), 160, 1.7, 45)
        score = optimize(fit.x, 288, 1.0, 70)
        options.append(score)
    best = min(options, key=lambda t: t.fun)
    finish = optimize(best.x, 400, 0.9, 116)
    candidates = make(finish.x)
    return candidates, dict(
        loss=finish.fun,
        converged=bool(finish.success),
        message=str(finish.message),
        bound_hit=bool(
            np.any(
                np.abs(finish.x.reshape(3, 6) * dd)
                > np.array([12.0, 12.0, 25.0, 12.0, 12.0, 12.0]) * 0.995
            )
        ),
        correction_mm_deg=physical(finish.x).tolist(),
        starts=[float(opt.fun) for opt in options],
        before_angles=base_rot.tolist(),
        after_angles=angles(candidates, d, reflected).tolist(),
    )


def run(folder, out):
    cv2.setNumThreads(1)
    d = Inputs()
    cp = d.load(folder / "checkpoint.json")
    report = d.load(folder / "report.json", cp["report.json"])
    reverse = report["reflect_x"]
    rec = oriented_records(d, reverse)
    volumes = {}
    start = []
    measurements = []
    targets = []
    for n in VIEWS:
        v = report["views"][str(n)]
        # Never choose the initial sign or phase from coronary annotations.
        start.append(CameraData(**v["checks"]["fit"]["camera"]))
        a = d.archive(folder / f"s{n}_obs.npz", cp[f"s{n}_obs.npz"])
        measurements.append([a["train"], a["hold"]])
        targets.append(a["target"])
    ct = d.ct()
    out = reserve_output([folder, *d.sources], out)
    write_json(
        out / "design.json",
        dict(
            parent=folder.name,
            parent_sha256=sha256(folder / "checkpoint.json"),
            orientation_penalty_per_deg2=0.0018,
            training="bone DRR only, no coronary or manual cardiac point input",
            selection="Maximum sum of full-size training NCC among converged interior solutions. Image, anchor and pooled starts. Preserve original levels.",
            scope="research replay only. Prior results seen, no independent clinical validation.",
        ),
    )
    hu = sitk.GetArrayFromImage(ct).astype("f4")
    vol = np.clip((hu - 145.0) / 620, 0, 1.4) + 0.06 * np.clip((hu + 900.0) / 900, 0, 1)
    for axis in range(3):
        for k in range(4):
            for plane in [k, -1 - k]:
                cut = [slice(None)] * 3
                cut[axis] = plane
                vol[tuple(cut)] *= k / 4
    del hu
    candidates = {}
    with RayDRR(vol, *affine(ct)) as ray:
        anchor = CameraData(**report["views"]["7"]["checks"]["seed"]["camera"])
        proposals = [("image", start), ("anchor", start[:2] + [anchor])]
        # A held-out image cannot enter the search. Use only the S7 training mask.
        # Estimate a pooled device rotation from the two independent XA solutions.
        common = Rotation.from_rotvec(angles(start, d, reverse)[:2].mean(0), degrees=True)
        update = common * Rotation.from_matrix(orientation(anchor, d.meta[7], reverse)).inv()
        seed = pose(anchor, d.pivot, np.r_[np.zeros(3), update.as_rotvec(degrees=True)])
        peaks = bf.search_offsets(
            ray, seed, d.pivot, targets[2], measurements[2][0], d.meta[7]["source_to_patient_mm"]
        )
        axes = np.stack([seed.u_lps, seed.v_lps, seed.n_lps])
        for i, shift in enumerate(peaks[:3]):
            trial = pose(seed, d.pivot, np.r_[np.array(shift) @ axes, np.zeros(3)])
            proposals.append((f"pooled_{i}", start[:2] + [trial]))
        for label, init in proposals:
            cams, info = joint(ray, d, init, reverse, targets, measurements)
            candidates[label] = (cams, info)
            print(label, info["converged"], info["bound_hit"], info["loss"], flush=True)
        # Compare at a common resolution with a single convention. Do not use the validation sectors.
        for cams, info in candidates.values():
            info["training_ncc"] = []
            for cam, n, target, masks in zip(cams, VIEWS, targets, measurements):
                z = ray.render(cam, d.pivot, 512, 1, d.meta[n]["source_to_patient_mm"])[0]
                info["training_ncc"].append(bf.test_scores(target, masks, z)[0])
        feasible = [
            k for k, (_, item) in candidates.items() if item["converged"] and not item["bound_hit"]
        ]
        if not feasible:
            raise ValueError("No interior converged camera candidate")
        label = max(feasible, key=lambda k: sum(candidates[k][1]["training_ncc"]))
        print("selected", label)
        selected = candidates[label][0]
        result = dict(
            geometry_accepted=False,
            clinical_use=False,
            patient_true_3d_tre_mm=None,
            reflect_x=reverse,
            selected=label,
            trials={
                k: dict(**v[1], cameras=[c.to_dict() for c in v[0]]) for k, v in candidates.items()
            },
            views={},
            cross={},
        )
        for cam, n, target, masks in zip(selected, VIEWS, targets, measurements):
            z = ray.render(cam, d.pivot, 512, 1, d.meta[n]["source_to_patient_mm"])[0]
            train, held = bf.test_scores(target, masks, z)
            shift = d.offset[2][21] * ([-1, 1] if reverse else [1, 1]) if n == 2 else [0, 0]
            final = bf.centered(cam, shift)
            volumes[n] = final
            result["views"][n] = dict(
                camera=cam.to_dict(),
                train=train,
                held=held,
                seed=report["views"][str(n)]["checks"]["seed"],
                separate=report["views"][str(n)]["checks"]["fit"],
                bg_shift=report["views"][str(n)]["bg_shift"],
            )
            print(n, "train held", round(train, 4), round(held, 4))
            np.savez_compressed(out / f"s{n}.npz", drr=z, target=target, train=masks[0], hold=masks[1])
            cv2.imwrite(str(out / f"s{n}_drr.png"), display(z, masks[0] | masks[1]))
    for level in ["T7", "T11"]:
        f = local.path("depth") / f"vertebrae_masks/vertebrae_{level}.nii.gz"
        d.meshes[level] = _mask_mesh(load_authorized_image(f, sha256(f), d.sources))
    for offset in [-1, 0, 1]:
        alt = deepcopy(rec)
        for n in [2, 7]:
            for i, r in enumerate(alt[n]):
                r["structure_id"] = "T" + str(8 + i + offset)
            ev = evaluate_records(d.meshes, volumes[n], alt[n])
            result["views"][n].setdefault("levels", {})[offset] = ev["rows"]
            print(
                "levels",
                n,
                offset,
                [round(t["mean_observed_arc_distance_px"] or -1, 2) for t in ev["rows"]],
            )
        for a, b in [(2, 7), (7, 2)]:
            result["cross"].setdefault(f"{a}_to_{b}", {})[offset] = bf.hull_consistency(
                d.meshes, alt[a], volumes[a], volumes[b], alt[b]
            )
    # Perturbation of projected CT reference relative to a second local minimum.
    other = candidates["anchor" if label == "image" else "image"][0]
    for n, a, b in zip(VIEWS, selected, other):
        verts = d.template["vertices_lps_mm"]
        result["views"][n]["other_cam_mean_pixel_shift"] = float(
            np.linalg.norm(project_lps(verts, a)[0] - project_lps(verts, b)[0], axis=1).mean()
        )
    d.verify()
    result["inputs"] = {str(path): sig for path, sig in d.sources.items()}
    write_json(out / "report.json", result)
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.parent, a.output)

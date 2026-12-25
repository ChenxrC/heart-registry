"""Cross-view bone patch controls and CT-derived multi-organ shadows. Read-only cameras."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from ctdr_pipeline.heart_mesh_motion import bone_drr_fit as bf
from ctdr_pipeline.heart_mesh_motion import fixed_vessel as fv
from ctdr_pipeline.heart_mesh_motion.cardiac_shadow import extract, sectors
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json

from .fixed_delivery import native_contour
from .fixed_inputs import Inputs, local
from .fixed_motion import observations, read_stage
from .next_calibrate import get_labels
from .s2_reanchor import _mask_mesh, load_authorized_image


def correl(x, y, w):
    if w.sum() < 120:
        return None
    a = x[w].astype("f8")
    a -= a.mean()
    b = y[w].astype("f8")
    b -= b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 1e-6 else None


def controls(d, cams, folder, pin):
    result = {}
    for i in [6, 7, 11]:
        f = local.path("depth") / f"vertebrae_masks/vertebrae_T{i}.nii.gz"
        d.meshes[f"T{i}"] = _mask_mesh(load_authorized_image(f, sha256(f), d.sources))
    for n, c in zip([1, 2, 7], cams):
        q = d.archive(folder / f"s{n}.npz", pin[f"s{n}.npz"])
        a, b, train = [q[k][:, ::-1].copy() for k in ("target", "drr", "train")]
        y, x = np.indices(a.shape)

        def hp(z):
            return bf.blur(z, 1.25) - bf.blur(z, 8.0)

        A = hp(-a)
        B = hp(b)
        safe = cv2.dilate(train.astype("uint8"), np.ones((19, 19), "u1")) == 0
        rows = {}
        proj = {}
        for i in range(6, 12):
            v, f, _ = d.meshes[f"T{i}"]
            uv = fv.pixels(project_lps(v, c)[0], True)
            proj[i] = [uv.mean(0), uv.min(0), uv.max(0), v, f]
        for i in range(7, 11):
            mean, lo, hi, v, f = proj[i]
            # Sampling window defined from CT alone. Keep target pixels identical for all controls.
            region = (
                (x > max(8, lo[0] - 7))
                & (x < min(504, hi[0] + 7))
                & (y > max(8, lo[1] - 5))
                & (y < min(504, hi[1] + 5))
            )
            if n == 7:
                region &= (x > 90) & (x < 420)
            if region.sum() < 120:
                continue
            item = dict(
                level=i,
                contour=native_contour(v, f, c),
                shift_controls=[],
                count=int(region.sum()),
                ncc=correl(A, B, region),
                outside_training_pixels=int((region & safe).sum()),
                outside_training_ncc=correl(A, B, region & safe),
            )
            for j in [i - 1, i + 1]:
                dx, dy = np.rint(proj[j][0] - mean).astype(int)
                use = region & (x + dx > 6) & (y + dy > 6) & (x + dx < 506) & (y + dy < 506)
                shifted = np.roll(B, (-dy, -dx), axis=(0, 1))
                item["shift_controls"].append(
                    dict(
                        from_level=j,
                        count=int(use.sum()),
                        aligned=correl(A, B, use),
                        other=correl(A, shifted, use),
                        shift=[int(dx), int(dy)],
                    )
                )
            rows[i] = item
            print(
                n,
                i,
                round(item["ncc"], 3),
                item["outside_training_pixels"],
                [
                    round(v["other"], 3) if v["other"] is not None else None
                    for v in item["shift_controls"]
                ],
                flush=True,
            )
        result[n] = rows
    return result


def run(folder, prior, labels, out):
    d = Inputs()
    s, cp = read_stage(d, folder)
    m, mp = read_stage(d, prior)
    if not s["reflect_x"] or m["static_input_sha"] != cp["report.json"]:
        raise ValueError("Parent camera differs")
    cams = [CameraData(**s["views"][str(i)]["camera"]) for i in (1, 2, 7)]
    patch = controls(d, cams, folder, cp)
    ct = local.path("depth") / "ct_series4_native_geometry.nii.gz"
    im, a = get_labels(labels, ct)
    if sha256(ct) != d.pins[ct]:
        raise ValueError("Changed CT")
    label = d.load(labels / "report.json")
    d.sources[labels / "labels.nii.gz"] = label["output_sha256"]
    v = d.template["vertices_lps_mm"]
    f = d.template["faces"]
    surfaces = dict(
        base=(v, f),
        heart=extract(a, im, [1, 2, 3, 4, 5]),
        aorta=extract(a, im, [6]),
        pulmonary=extract(a, im, [7]),
    )
    va, fa = surfaces["aorta"]
    # Include only proximal/upper aortic shadow for the upper-envelope hypothesis.
    # Limit by CT superior position alone, without inspecting measured angular errors.
    cut = float(v.mean(0)[2])
    surfaces["upper_aorta"] = (va, fa[np.min(va[fa, 2], axis=1) >= cut])
    center = fv.pixels(project_lps(v, cams[2])[0], True).mean(0)
    arcs, _, _ = observations(d, [(22, 18)])
    models = {}
    for k, ids in dict(
        legacy=["base"],
        cardiac=["heart"],
        whole=["heart", "aorta", "pulmonary"],
        superior=["heart", "upper_aorta", "pulmonary"],
    ).items():
        scores = sectors(arcs, [surfaces[x] for x in ids], cams[2], center)
        models[k] = scores
        print(k, scores["absolute_px"], scores["sectors_px"], flush=True)
    moving = d.archive(prior / "surfaces.npz", mp["surfaces.npz"])
    # Transfer the *change* in the archived silhouette. Do not deform the aortic mesh.
    pred = []
    signals = []
    angles = np.arange(48) * np.pi / 24
    rays = np.c_[np.cos(angles), np.sin(angles)]
    from ctdr_pipeline.heart_mesh_motion.radial_motion import fan

    for arc, mesh in zip(arcs, moving["s7"], strict=True):
        segments = np.c_[np.arange(len(arc) - 1), np.arange(1, len(arc))]
        signals.append(fan(arc, segments, center, rays)[0])
        movement = sectors([arc], [(mesh, f)], cams[2], center)["radii"]
        pred.append(np.array(movement) - models["legacy"]["radii"])
    signals = np.stack(signals)
    # Fixed great-vessel dominance mask from undeformed CT labels, no measured sector removed.
    static = np.asarray(models["superior"]["radii"])
    use = static <= np.asarray(models["cardiac"]["radii"]) + 0.5
    dyn = static + np.array(pred) * use
    diff = dyn - signals
    dynamic = dict(
        absolute_px=float(np.nanmean(abs(diff))),
        relative_px=float(np.nanmean(abs(diff - np.nanmean(diff, axis=0)))),
        moving_sectors=int(use.sum()),
        radii=dyn.tolist(),
    )
    print("dynamic composite", dynamic["absolute_px"], dynamic["relative_px"], use.sum(), flush=True)
    contours = {k: native_contour(*surfaces[k], cams[2]) for k in ["heart", "aorta", "pulmonary"]}
    d.verify()
    out = reserve_output([folder, prior, labels, *d.sources], out)
    np.savez_compressed(
        out / "organs.npz",
        **{
            k + "_" + n: val
            for k, (a, b) in surfaces.items()
            for n, val in [("v", a), ("f", b)]
            if k != "base"
        },
    )
    write_json(
        out / "report.json",
        dict(
            bone=patch,
            shadow=models,
            center=center.tolist(),
            contours=contours,
            dynamic=dynamic,
            aortic_cut_lps_z=cut,
            labels_sha=label["output_sha256"],
            camera_sha=cp["report.json"],
            clinical_use=False,
            patient_true_3d_tre_mm=None,
            geometry_accepted=False,
            scope="Conditional local image patch comparison only. Relative radial-motion overlay; not an anatomical union mesh.",
            inputs={str(k): v for k, v in d.sources.items()},
        ),
    )
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("joint", "prior", "labels", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.joint, args.prior, args.labels, args.out)

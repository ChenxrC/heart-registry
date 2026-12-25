"""Run candidate static camera solves. All output is private and case-local."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk

from ctdr_pipeline.heart_mesh_motion import bone_drr_fit as bf
from ctdr_pipeline.heart_mesh_motion.conditional_bone_pose import evaluate_records
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json
from ctdr_pipeline.heart_mesh_motion.ray_drr import RayDRR, affine

from . import _rca_inputs as local
from .fixed_inputs import REF, VIEWS, Inputs


def display(drr, mask):
    hp = drr - bf.blur(drr, 10)
    return np.clip(135 - 40 * hp / max(1e-6, hp[mask].std()), 0, 255).astype("u1")


def oriented(cam, pivot, sod, reverse):
    if not reverse:
        return cam
    from dataclasses import replace

    # With the opposite source side the detector column index must also be reflected
    # internally to keep the camera basis right-handed. Published XY is always native.
    c = cam
    iso = c.source_lps_mm + sod * c.n_lps
    uv = project_lps(pivot[None], cam)[0][0]
    principal = c.principal_xy_px.copy()
    principal[0] = 511 - principal[0]
    sid = (c.detector_center_lps_mm - c.source_lps_mm) @ c.n_lps
    p = replace(
        c,
        u_lps=-c.u_lps,
        n_lps=-c.n_lps,
        principal_xy_px=principal,
        source_lps_mm=iso + sod * c.n_lps,
        detector_center_lps_mm=iso - (sid - sod) * c.n_lps,
    )
    pred, dep = project_lps(pivot[None], p)
    du, dv = (pred[0] - [511 - uv[0], uv[1]]) * p.spacing_row_col_mm[::-1] * dep[0] / sid
    shift = du * p.u_lps + dv * p.v_lps
    return replace(
        p,
        source_lps_mm=p.source_lps_mm + shift,
        detector_center_lps_mm=p.detector_center_lps_mm + shift,
    )


def oriented_records(d, reverse):
    from copy import deepcopy

    rec = deepcopy(d.records)
    if reverse:
        for group in rec.values():
            for r in group:
                r["arcs_xy_px"] = [[[511 - x, y] for x, y in a] for a in r["arcs_xy_px"]]
    return rec


def run(out, reverse=False, image_first=False):
    tic = time.time()
    cv2.setNumThreads(1)
    d = Inputs()
    ct = d.ct()
    out = reserve_output(list(d.sources), out)
    settings = dict(
        reverse=reverse,
        image_first=image_first,
        train="S1 right field except held rows, S2/S7 fixed masks excluding R1 and R3 arcs; no coronary constraints",
        init="S1 CT heart centre with conditional detector signs. S2/S7 conditional R2 bone pose.",
        holds="S1 spatial strips and S2/S7 R1,R3. Reused hypotheses. Not independent blind truth.",
        profilesha=local.PROFILE_SHA,
        inputs={str(f): z for f, z in d.sources.items()},
        reference=REF,
        starts=[
            [0.0, 0.0, 0.0],
            [0.0, -23.0, 0.0],
            [0.0, 23.0, 0.0],
            [-12.0, 0.0, 0.0],
            [12.0, 0.0, 0.0],
            [0.0, 0.0, -20.0],
            [0.0, 0.0, 20.0],
            [-12.0, -15.0, 0.0],
            [12.0, 15.0, 0.0],
        ],
    )
    write_json(out / "design.json", settings)
    # Bone-selective attenuation. Keep weak soft tissue contrast for local structure.
    hu = sitk.GetArrayFromImage(ct).astype("f4")
    vol = np.clip((hu - 145.0) / 620, 0, 1.4) + 0.06 * np.clip((hu + 900.0) / 900, 0, 1)
    del hu
    for axis in range(3):
        for k in range(4):
            for plane in [k, -1 - k]:
                cut = [slice(None)] * 3
                cut[axis] = plane
                vol[tuple(cut)] *= k / 4
    records = oriented_records(d, reverse)
    report = dict(
        reflect_x=reverse,
        geometry_accepted=False,
        clinical_use=False,
        patient_true_3d_tre_mm=None,
        views={},
        cross={},
    )
    with RayDRR(vol, *affine(ct)) as ray:
        final = {}
        for n in VIEWS:
            sod = d.meta[n]["source_to_patient_mm"]
            cam = oriented(
                d.base[n], d.pivot if n != 1 else d.template["vertices_lps_mm"].mean(0), sod, reverse
            )
            delta = d.offset[n][21] if n == 2 else np.zeros(2)
            train, hold = bf.masks(n, d.records.get(n, []), delta)
            im = d.bg[n]
            if reverse:
                train, hold, im = [np.ascontiguousarray(x[:, ::-1]) for x in (train, hold, im)]
                delta = delta * [-1, 1]
            if image_first and n == 7:
                y, x = np.indices(im.shape)
                # Complement the spine with lateral rib arcs. Exclude field edges and
                # abrupt exposure seams. Retain original R1/R3 validation buffers.
                original = cv2.dilate(hold.astype("uint8"), np.ones((9, 9), "uint8")) > 0
                train = (x > 88) & (x < 422) & (y > 70) & (y < 432) & ~original
                native = 511 - x if reverse else x
                train &= (abs(native - 297) > 12) & (abs(y - 366) > 11)
            tic0 = time.time()
            results, starts = bf.fit_view(
                ray,
                cam,
                d.pivot,
                im,
                train,
                settings["starts"],
                sod,
                lock_bone=n != 1,
                global_search=True,
                rot_limit=10.0 if image_first else 7.0,
                image_first=image_first,
            )
            best = results[0][0]
            row = dict(
                starts=starts,
                options=[dict(**q, camera=c.to_dict()) for c, q in results],
                bg_shift={k: v.tolist() for k, v in d.offset[n].items()},
                fit_pixels=int(train.sum()),
                hold_pixels=int(hold.sum()),
                checks={},
            )
            for name, c in [("seed", cam), ("fit", best)]:
                raw = ray.render(c, d.pivot, 512, 1.0, sod)[0]
                scores = bf.test_scores(im, [train, hold], raw)
                info = dict(train=scores[0], held=scores[1], camera=c.to_dict())
                if n != 1:
                    ev = evaluate_records(d.meshes, bf.centered(c, delta), records[n])
                    info["bones"] = ev["rows"]
                row["checks"][name] = info
                np.save(out / f"s{n}_{name}.npy", raw)
                cv2.imwrite(str(out / f"s{n}_{name}.png"), display(raw, train | hold))
            final[n] = bf.centered(best, delta)
            uv = np.array([project_lps(d.template["vertices_lps_mm"], c)[0] for c, _ in results])
            row["relative_spread_px"] = [float(np.linalg.norm(x - uv[0], axis=1).mean()) for x in uv]
            print(
                n,
                "sec",
                round(time.time() - tic0, 2),
                "score",
                [(round(j["train"], 3), round(j["held"], 3)) for j in row["checks"].values()],
                "param",
                np.round(results[0][1]["parameters"], 2),
                "spread",
                np.round(row["relative_spread_px"], 1),
                "bone",
                [
                    [round(k["mean_observed_arc_distance_px"], 2) for k in j.get("bones", [])]
                    for j in row["checks"].values()
                ],
                flush=True,
            )
            np.savez_compressed(out / f"s{n}_obs.npz", target=im, train=train, hold=hold)
            cv2.imwrite(str(out / f"s{n}_target.png"), im.astype("u1"))
            report["views"][n] = row
            write_json(out / f"s{n}.json", row)
        for a, b in [(2, 7), (7, 2)]:
            report["cross"][f"{a}_to_{b}"] = bf.hull_consistency(
                d.meshes, records[a], final[a], final[b], records[b]
            )
    d.verify()
    report["seconds"] = time.time() - tic
    report["code"] = {
        str(f): sha256(f)
        for f in [
            Path(__file__),
            Path(bf.__file__),
            Path(bf.__file__).with_name("ray_drr.py"),
            Path(__file__).with_name("fixed_inputs.py"),
        ]
    }
    write_json(out / "report.json", report)
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})
    print("finished", report["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--image-first", action="store_true")
    a = p.parse_args()
    run(a.output, a.reverse, a.image_first)

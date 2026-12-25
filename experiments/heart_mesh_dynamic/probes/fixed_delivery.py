"""Generate a portable, network-free review. Keep all case assets outside version control."""

import base64
import csv
import json
import os
import platform
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

from ctdr_pipeline.heart_mesh_motion import fixed_vessel as fv
from ctdr_pipeline.heart_mesh_motion import fused_motion as fm
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json

from .fixed_inputs import VIEWS, Inputs, local
from .fixed_motion import observations, read_stage
from .fixed_rca import trace
from .fixed_report import report
from .fixed_static import display
from .rca_fusion import contour
from .s2_reanchor import _mask_mesh, load_authorized_image


def enc(x, kind="<f4"):
    return base64.b64encode(np.asarray(x, dtype=kind).tobytes()).decode("ascii")


def picture(x):
    ok, b = cv2.imencode(".png", np.asarray(x, dtype="uint8"))
    if not ok:
        raise ValueError("Could not encode image")
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


def native_contour(x, f, c, offset=(0, 0)):
    return (fv.pixels(contour(x, f, c), True) + np.asarray(offset)).round(1).tolist()


def camera_panels(d, dirs, pins, cams, levels):
    panels = {}
    for n, c in zip(VIEWS, cams):
        data = d.archive(dirs["joint"] / f"s{n}.npz", pins["joint"][f"s{n}.npz"])
        mask = data["train"] | data["hold"]

        def drr(z):
            return picture(display(z, mask)[:, ::-1])

        def load(which):
            k = f"s{n}_{which}.npy"
            return np.load(BytesIO(d.read(dirs["reverse"] / k, pins["reverse"][k])), allow_pickle=False)

        bg = data["target"][:, ::-1]
        np.testing.assert_array_equal(bg, d.bg[n])
        # Boost contrast for the visual checker, never for numerical evaluation.
        support = bg[mask[:, ::-1]]
        low, high = np.percentile(support, [1, 99])
        item = dict(
            background=picture(np.clip(25 + (bg - low) * 205 / max(1, high - low), 0, 255)),
            seed=drr(load("seed")),
            separate=drr(load("fit")),
            joint=drr(data["drr"]),
            held=picture(data["hold"][:, ::-1] * 255),
        )
        if n != 1:
            delta = d.offset[n][21 if n == 2 else 0]
            item["arcs"] = [
                [(np.asarray(x) - delta).round(2).tolist() for x in row["arcs_xy_px"]]
                for row in d.records[n]
            ]
            for label, offset in [("original", 0), ("candidate", levels[f"s{n}"])]:
                entries = []
                for i in range(3):
                    key = f"T{8 + i + offset}"
                    if key not in d.meshes:
                        path = local.path("depth") / f"vertebrae_masks/vertebrae_{key}.nii.gz"
                        d.meshes[key] = _mask_mesh(load_authorized_image(path, sha256(path), d.sources))
                    v, f, _ = d.meshes[key]
                    entries.append(dict(level=key, uv=native_contour(v, f, c)))
                item[label] = entries
        panels[n] = item
    return panels


def cine(d, cams, paths, motion, branches, marks):
    pairs = paths["pairs"]
    arcs, ys, edge = observations(d, pairs)
    tr, _, _ = trace(d)
    frames = []
    heart = {}
    f = motion["faces"]
    for k in ["static", "xa", "joint", "contact"]:
        vel = fm.smooth_spline(motion[k])[1]
        heart[k] = dict(vertices=enc(motion[k]), velocity=enc(vel), distance=enc(motion["signed_" + k]))
    for t, (i, j) in enumerate(pairs):
        panel = []
        for a, (n, q) in enumerate([(1, i), (2, j)]):
            offset = d.offset[n][q]
            ct = {k: native_contour(motion[k][t], f, cams[a], offset) for k in heart}
            pts = np.column_stack((edge[t], ys))
            pts = pts[np.isfinite(pts[:, 0])] + offset
            panel.append(
                dict(
                    image=picture(d.raw[n][q]),
                    contours=ct,
                    trace=tr[a][q]["xy"].tolist(),
                    edge=pts.tolist() if n == 1 else [],
                    fit=paths["projection"][t, a].round(3).tolist(),
                    mean=float(paths["err"][t, a].mean()),
                    p95=float(np.percentile(paths["err"][t, a], 95)),
                )
            )
        side = {k: v[str(i)] for k, v in branches.items() if str(i) in v}
        frames.append(
            dict(
                pair=[int(i), int(j)], views=panel, side=side, marks=[r for r in marks if r["s1"] == i]
            )
        )
    s7 = [
        dict(
            image=picture(d.raw[7][t]),
            arc=(arc + d.offset[7][t]).round(2).tolist(),
            base=native_contour(motion["reference"], f, cams[-1], d.offset[7][t]),
            moved=native_contour(motion["s7"][t], f, cams[-1], d.offset[7][t]),
        )
        for t, arc in enumerate(arcs)
    ]
    return dict(
        frames=frames,
        s7=s7,
        faces=enc(f, "<u4"),
        heart=heart,
        paths=enc(paths["paths"]),
        velocity=enc(fm.smooth_spline(paths["paths"])[1]),
        vertices=len(motion["reference"]),
        samples=paths["paths"].shape[1],
        center=motion["reference"].mean(0).tolist(),
    )


def csv_files(out, r, stereo, motion):
    with (out / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "s1",
                "s2",
                "s1_mean_px",
                "s2_mean_px",
                "s1_p95_px",
                "s2_p95_px",
                "ray_gap_mean_model_mm",
                "static_inside_length_fraction",
                "joint_inside_length_fraction",
                "contact_inside_length_fraction",
                "held_s1_px",
                "held_s2_px",
            ]
        )
        folds = r["audit"]["camera_sensitivity"]["joint"]["folds"]
        for t, (i, j) in enumerate(stereo["pairs"]):
            e = stereo["err"][t]
            held = next((x["interpolated"]["mean_px"] for x in folds if x["s1"] == i), ["", ""])
            w.writerow(
                [
                    i,
                    j,
                    *e.mean(1),
                    *np.percentile(e, 95, axis=1),
                    stereo["gaps"][t].mean(),
                    *[
                        motion["comparisons"][k]["per_frame_inside_length_fraction"][t]
                        for k in ("static", "joint", "contact")
                    ],
                    *held,
                ]
            )
    with (out / "marks.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "branch",
                "s1",
                "s2",
                "view",
                "manual_x",
                "manual_y",
                "projected_x",
                "projected_y",
                "error_px",
                "free_midpoint_px",
                "ray_gap_model_mm",
            ]
        )
        for b in r["rca"]["marks"]:
            for i in (0, 1):
                w.writerow(
                    [
                        b["branch"],
                        b["s1"],
                        b["s2"],
                        i + 1,
                        *b["xy"][i],
                        *b["pred"][i],
                        b["error_px"][i],
                        b["midpoint_px"][i],
                        b["ray_gap_mm"],
                    ]
                )


def deliver(dirs, baseline):
    d = Inputs()
    results = {}
    pins = {}
    for k, folder in dirs.items():
        if k == "review":
            continue
        row, cp = read_stage(d, folder)
        pins[k] = cp
        for file, digest in cp.items():
            if Path(file).name != file or sha256(folder / file) != digest:
                raise ValueError("File checksum mismatch")
            d.sources[folder / file] = digest
        for file, digest in row.pop("inputs", {}).items():
            path = Path(file)
            if path in d.sources and d.sources[path] != digest:
                raise ValueError("Source conflict")
            d.sources[path] = digest
        if k not in ("direct", "reverse"):
            results[k] = row
    s = results["joint"]
    r = results["rca"]
    m = results["motion"]
    if (
        not s["reflect_x"]
        or r["static_input_sha"] != pins["joint"]["report.json"]
        or m["paths_hash"] != pins["rca"]["paths.npz"]
        or results["audit"]["paths_hash"] != m["paths_hash"]
        or results["mesh"]["source"] != pins["motion"]["surfaces.npz"]
    ):
        raise ValueError("Incompatible reconstruction chain")
    old = d.load(baseline)
    for x, y in zip(old["marks"], r["marks"], strict=True):
        if (x["branch"], x["s1"], x["s2"], x["marker"]) != (y["branch"], y["s1"], y["s2"], y["xy"]):
            raise ValueError("Comparison review mismatch")
    results.update(
        legacy=old["versions"],
        legacy_sha=sha256(baseline),
        geometry_accepted=False,
        clinical_use=False,
        phase_verified=False,
        patient_true_3d_tre_mm=None,
        independence={
            "fit": ["cine_trunk", "S7_motion", "surface_contact"],
            "conditional": ["held_bone_pixels", "manual_roots", "omitted_frames"],
            "simulation": ["synthetic_recovery", "pixel_jitter"],
            "independent_3D": [],
        },
        phase=d.load(dirs["rca"] / "phase.json", pins["rca"]["phase.json"]),
    )
    stereo = d.archive(dirs["rca"] / "paths.npz", pins["rca"]["paths.npz"])
    motion = d.archive(dirs["motion"] / "surfaces.npz", pins["motion"]["surfaces.npz"])
    branches = d.load(dirs["rca"] / "branches.json", pins["rca"]["branches.json"])
    results["side_branches"] = [
        dict(tag=k, s1=int(i), p95_px=x["p95_px"], mean_px=np.mean(x["error"], axis=1).tolist())
        for k, a in branches.items()
        for i, x in a.items()
    ]
    cams = [CameraData(**s["views"][str(n)]["camera"]) for n in VIEWS]
    images = camera_panels(d, dirs, pins, cams, results["audit"]["level_sensitivity"])
    payload = cine(d, cams, stereo, motion, branches, r["marks"])
    payload.update(views=images, summary=results)
    web = local.WEB / "fixed_review"
    assets = {k: d.read(web / k) for k in ("index.html", "app.js", "style.css")}
    for name, key in [("three-local.js", "three"), ("THREE_LICENSE.txt", "license")]:
        assets[name] = d.read(local.stage("rca_attachment") / name, local.pin(key))
    md = report(results, dirs)
    checksums = {
        str(f.relative_to(local.ROOT)): sha256(f)
        for f in [
            *Path(__file__).parent.glob("fixed_*.py"),
            *(local.ROOT / "ctdr_pipeline/heart_mesh_motion").glob("*.py"),
            *web.glob("*.*"),
        ]
    }
    d.verify()
    out = reserve_output([*d.sources, baseline], dirs["review"])
    for k, data in assets.items():
        (out / k).write_bytes(data)
    (out / "case.js").write_text(
        "window.STUDY=" + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";",
        encoding="utf8",
    )
    (out / "report.md").write_text(md, encoding="utf8")
    write_json(out / "metrics.json", results)
    csv_files(out, results, stereo, m)
    write_json(
        out / "reproduction.json",
        dict(
            profile=local.PROFILE_SHA,
            stage_checkpoints={k: sha256(dirs[k] / "checkpoint.json") for k in pins},
            python=platform.python_version(),
            packages={
                k: version(k)
                for k in ["numpy", "scipy", "SimpleITK", "trimesh", "pyvista", "vtk", "pydicom"]
            },
            cv2=cv2.__version__,
            cuda_toolkit=os.environ.get("CUDA_PATH", "").split(chr(92))[-1],
            code=checksums,
            native_xy="Internal x is 511-native x after subtracting background offsets. Mesh coordinates are in CT LPS mm.",
        ),
    )
    d.verify()
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})
    print(out / "index.html")

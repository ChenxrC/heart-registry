"""Write a new offline comparison package. Never alter the source reviews."""

import csv
import json
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json

from .fixed_delivery import cine, picture
from .fixed_inputs import Inputs, local
from .next_calibrate import stage
from .next_text import describe


def deliver(paths):
    d = Inputs()
    reports = {}
    pins = {}
    for k in (
        "rca",
        "motion",
        "joint",
        "primary",
        "free",
        "regular",
        "shadow",
        "calibrationB",
        "checkB",
        "b",
    ):
        root = paths[k]
        reports[k] = stage(root)
        pins[k] = d.load(root / "checkpoint.json")
        for name, pin in pins[k].items():
            d.sources[root / name] = pin
    r = reports["primary"]
    s = reports["joint"]
    if not (
        r["static_hash"] == pins["joint"]["report.json"] == reports["shadow"]["camera_sha"]
        and r["surfaces_hash"] == pins["motion"]["surfaces.npz"]
        and r["paths_hash"] == pins["rca"]["paths.npz"]
        and reports["checkB"]["camera_hash"] == pins["calibrationB"]["report.json"]
        and reports["checkB"]["guide_sha"] == sha256(paths["guide"])
    ):
        raise ValueError("Crossed or stale packages")
    for k in ["free", "regular"]:
        if reports[k]["parent"] != pins["primary"]["paths.npz"]:
            raise ValueError("Pose mismatch")
    for k, name in [("bc", "labels.nii.gz"), ("labels", "labels.nii.gz")]:
        meta = d.load(paths[k] / "report.json")
        if sha256(paths[k] / name) != meta["output_sha256"]:
            raise ValueError("Changed labels")

    def archive(k, name):
        return d.archive(paths[k] / name, pins[k][name])

    old = archive("rca", "paths.npz")
    stereo = archive("primary", "paths.npz")
    motion = archive("motion", "surfaces.npz")
    # Keep the legacy renderer's four slots, mapping the two optional trial slots explicitly.
    for slot, key in [("xa", "regular"), ("contact", "free")]:
        trial = archive(key, "trial.npz")
        motion[slot] = trial["vertices"]
        motion["signed_" + slot] = trial["distance"]
    for k in ["joint", "static"]:
        motion["signed_" + k] = stereo["signed_" + k]
    cams = [CameraData(**s["views"][str(k)]["camera"]) for k in [1, 2, 7]]
    branches = d.load(paths["primary"] / "branches.json", pins["primary"]["branches.json"])["drift"]
    payload = cine(d, cams, stereo, motion, branches, r["marks"])
    for t, frame in enumerate(payload["frames"]):
        for j, item in enumerate(frame["views"]):
            item["legacy"] = old["projection"][t, j].round(3).tolist()
            item["reference"] = stereo["reference_projection"][t, j].round(3).tolist()
            item["legacyMean"] = float(old["err"][t, j].mean())
            item["referenceMean"] = float(stereo["reference_errors"][t, j].mean())
    shadows = reports["shadow"]
    payload.update(bones={}, delta=stereo["delta"].tolist())
    payload["arcs"] = {
        k: [
            [(np.asarray(x) - d.offset[k][21 if k == 2 else 0]).tolist() for x in row["arcs_xy_px"]]
            for row in group
        ]
        for k, group in d.records.items()
    }
    for n in (1, 2, 7):
        im = archive("joint", f"s{n}.npz")["target"][:, ::-1]
        lo, hi = np.percentile(im[:, 110:415], [2, 98])
        payload["bones"][n] = picture(np.clip(20 + 215 * (im - lo) / (hi - lo), 0, 255))
    b = archive("checkB", "comparison.npz")
    payload["secondary"] = {
        key: picture(value) if key.startswith("image") else value.round(3).tolist()
        for key, value in b.items()
        if key.startswith(("image", "trace", "projection"))
    }
    for key in ["primary", "shadow"]:
        reports[key].pop("inputs", None)
    view = {
        k: {x: y[x] for x in ["initial", "held", "train"]}
        for k, y in reports["calibrationB"]["views"].items()
    }
    results = dict(
        first=r,
        baseline=reports["rca"]["phase_windows"]["best"],
        shadow=shadows,
        free=reports["free"],
        regular=reports["regular"],
        second=reports["checkB"],
        second_calibration=view,
        phase_verified=False,
        clinical_use=False,
        patient_true_3d_tre_mm=None,
        geometry_accepted=False,
        legacy_motion=reports["motion"]["s7"],
        second_frame_counts={k: v["frames"] for k, v in reports["b"]["meta"].items()},
        exposures="Same bone geometry. Symmetric observation positions. Reference is the midpoint of the two poses.",
    )
    payload["summary"] = results
    html = local.WEB / "exposure_review"
    assets = {k: d.read(html / k) for k in ["index.html", "app.js", "style.css"]}
    for k, pin in [("three-local.js", "three"), ("THREE_LICENSE.txt", "license")]:
        assets[k] = d.read(local.stage("rca_attachment") / k, local.pin(pin))
    md = describe(results)
    js = "window.STUDY=" + json.dumps(payload, allow_nan=False, separators=(",", ":")) + ";"
    d.verify()
    out = reserve_output([*d.sources, paths["guide"]], paths["review"])
    for k, buf in assets.items():
        (out / k).write_bytes(buf)
    (out / "case.js").write_text(js, encoding="utf8")
    (out / "report.md").write_text(md, encoding="utf8")
    write_json(out / "metrics.json", results)
    with (out / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "case",
                "lag",
                "first",
                "second",
                "model",
                "fit_first_px",
                "fit_second_px",
                "test_shift_first_px",
                "test_shift_second_px",
                "prediction_first_px",
                "prediction_second_px",
                "signed_drift_model_mm",
            ]
        )
        for tag, lag, group, pairs in [
            ("A", -4, r["metrics"], stereo["pairs"]),
            *[
                ("A", int(v["pairs"][0][1] - v["pairs"][0][0]), v, v["pairs"])
                for v in r["alternative_windows"].values()
            ],
            *[("B", int(k), v, v["pairs"]) for k, v in results["second"]["phase_windows"].items()],
        ]:
            for j, pair in enumerate(pairs):
                row = group["hold"]["rows"][j]
                for name in ["zero", "drift"]:
                    w.writerow(
                        [
                            tag,
                            lag,
                            *pair,
                            name,
                            *group[name]["per_frame_mean_px"][j],
                            *row[name + "_refit"],
                            *row.get(name + "_prediction", ["", ""]),
                            group["drift_mm"][j] if name == "drift" else 0,
                        ]
                    )
    with (out / "roots.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["root", "s1", "s2", "model", "s1_px", "s2_px"])
        for mark in r["marks"]:
            for k in ["baseline", "zero", "reference", "drift"]:
                w.writerow([mark["branch"], mark["s1"], mark["s2"], k, *mark[k]])
    code = [
        *Path(__file__).parent.glob("next_*.py"),
        *Path(__file__).parent.glob("fixed_*.py"),
        *(local.ROOT / "ctdr_pipeline/heart_mesh_motion").glob("*.py"),
        *html.glob("*.*"),
    ]
    write_json(
        out / "reproduce.json",
        dict(
            folders={k: x.name for k, x in paths.items()},
            stages={k: sha256(paths[k] / "checkpoint.json") for k in pins},
            profile=local.PROFILE_SHA,
            code={str(p.relative_to(local.ROOT)): sha256(p) for p in code},
        ),
    )
    d.verify()
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})
    print(out / "index.html")

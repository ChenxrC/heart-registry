"""Publish an offline geometry inspector referencing existing approved previews."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_bytes_snapshot, read_json_snapshot, reserve_output, sha256, write_json,
)
from ctdr_pipeline.heart_mesh_motion.paired_vessel import focal
from .next_calibrate import nominal


def run(root, dest):
    if dest.resolve().parent != root.resolve():
        raise ValueError("The viewer must be a sibling of the reviewed inputs")
    old = root / "rca_landmark_02"
    review = root / "rca_dual_result_01"
    phase = root / "rca_phase_eval_01"
    geometry = root / "rca_second_branch_01" / "geometry.js"
    source = root / "rca_three_view_01" / "report.json"
    ui = Path(__file__).resolve().parents[3] / "web" / "rca_camera"
    frozen = {}

    def read(path, expected=None):
        data, frozen[path] = read_json_snapshot(path, expected_sha256=expected)
        return data

    def content(path, expected=None):
        data, frozen[path] = read_bytes_snapshot(path, expected_sha256=expected)
        return data

    def bundle(path, name, expected=None):
        text = content(path, expected).decode("utf8").strip()
        prefix = "window."+name+"="
        if not text.startswith(prefix) or not text.endswith(";"):
            raise ValueError("Unexpected JavaScript bundle")
        return json.loads(text[len(prefix):-1])

    checkpoint = read(review/"checkpoint.json")
    report = read(review/"report.json", checkpoint["report.json"])
    if bundle(review/"result.js", "DUAL", checkpoint["result.js"]) != report:
        raise ValueError("Inconsistent dual-landmark review")
    meta = bundle(geometry, "RCA_GEOMETRY")
    if meta["source_sha256"] != report["sha256"]["parent_data"]:
        raise ValueError("Unexpected source for camera data")
    images = bundle(old/"data.js", "AUDIT", meta["source_sha256"])
    base = read(source, report["sha256"]["source"])
    content(phase/"index.html", read(phase/"checkpoint.json")["index.html"])
    rows = []
    for g in report["groups"]:
        label = g["label"]
        group, = [s for s in base["groups"] if s["geometry"]["best"]["holdout_run_key"] == g["target_key"]]
        for v in group["views"]:
            k = v["run_key"]
            a = meta["groups"][label][k]
            u, w = v["angles"]
            cam = nominal(dict(primary=u, secondary=w, sid=v["sid_mm"], sod=v["sod_mm"],
                               spacing=v["spacing_mm"]), np.zeros(3))
            if (a["series"] != v["series"] or k not in images["images"]
                    or a["frame"]-1 not in v["view_frames"] or v["crop"] != [62, 62, 450, 450]):
                raise ValueError("Run or preview mismatch")
            for key, expected in dict(source=cam.source_lps_mm, u=-cam.u_lps, v=cam.v_lps,
                                      n=cam.n_lps, sid=v["sid_mm"], f=focal(cam)).items():
                np.testing.assert_allclose(a[key], expected, atol=1e-8, rtol=0)
            rows.append([label, a["series"], a["frame"], "target" if k==g["target_key"] else "input",
                         u, w, a["sid"], v["sod_mm"], *a["source"], *cam.detector_center_lps_mm,
                         *a["n"], *a["u"], *a["v"], *a["f"], 255.5, 255.5, False])
    if len(rows) != 6:
        raise ValueError("Expected two sets of three exposures")
    files = {name: content(ui/name) for name in ("app.js", "geometry.js", "scene.js", "style.css", "index.html")}
    assert_unchanged(frozen)
    out = reserve_output([old, review, geometry, source, ui, phase], dest)
    for name, buf in files.items():
        (out/name).write_bytes(buf)
    with (out/"cameras.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "series", "frame_one_based", "role", "primary_deg", "secondary_deg",
                    "sid_mm", "assumed_source_to_origin_mm",
                    *(f"{k}_{axis}" for k in ("source_mm", "detector_center_mm", "n", "native_u", "native_v")
                      for axis in "xyz"), "fx_px", "fy_px", "cx_px", "cy_px", "patient_pose_verified"])
        w.writerows(sorted(rows))
    assert_unchanged(frozen)
    write_json(out/"checkpoint.json", dict(
        files={p.name: sha256(p) for p in out.iterdir()},
        sources={str(p.relative_to(root)): d for p,d in frozen.items() if p.is_relative_to(root)},
        phase_verified=False, patient_pose_verified=False,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    run(**vars(parser.parse_args()))

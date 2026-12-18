"""Check candidate edge motion on interleaved scanlines with a second estimator."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import project_lps
from ctdr_pipeline.heart_mesh_motion.inputs import (
    OUTPUT_ROOT,
    assert_unchanged,
    read_bytes_snapshot,
    sha256,
    write_json,
)
from ctdr_pipeline.heart_mesh_motion.surface_motion import left_contour


def profile(image, x, y):
    a = image[y - 2 : y + 3, x - 7 : x + 8].mean(axis=0)
    return (a - a.mean()) / max(1e-5, np.linalg.norm(a - a.mean()))


def matches(img, ref, seeds, offset, rows):
    dx, dy = offset
    result = []
    for y in rows:
        x = round(np.interp(y, seeds[:, 1], seeds[:, 0]))
        target = profile(ref, x, y)
        choices = []
        for delta in range(-16, 17):
            u = x + dx + delta
            if u < 7 or u + 7 >= img.shape[1]:
                continue
            if img[y + dy - 2 : y + dy + 3, u + 5 : u + 8].mean() < 97:
                continue
            score = profile(img, u, y + dy) @ target
            if score > 0.90:
                choices.append((score, delta))
        if choices:
            score, delta = max(choices)
            result.append((int(y), int(delta), float(score)))
    return result


def run(folder):
    folder = folder.resolve()
    if folder.parent != OUTPUT_ROOT.resolve() or folder.is_symlink():
        raise ValueError("Expected local output package")
    src = {}

    def read(name, expected=None):
        p = folder / name
        raw, src[p] = read_bytes_snapshot(p, expected_sha256=expected)
        return raw

    cp = json.loads(read("checkpoint.json"))
    source = json.loads(read("report.json", cp["report.json"]))["surface"]
    asset = read("surface.js", cp["surface.js"]).decode()
    data = json.loads(asset[len("window.SURFACE=") : -1])

    def decode(code, dtype):
        return np.frombuffer(base64.b64decode(code), dtype)

    shots = {int(i): decode(v, np.uint8).reshape(512, 512) for i, v in data["shots"][0].items()}
    ref = source["reference_frame"]
    camera = CameraData(**data["cameras"][0], provenance={"source": "surface.js"})
    seeds = np.array(source["seed_xy"])
    v = decode(data["heart"]["vertices"], "<f4").reshape(-1, 3).astype(float)
    faces = decode(data["heart"]["faces"], "<u4").reshape(-1, 3)
    rows = np.arange(115, 200, 10)
    base = left_contour(project_lps(v, camera)[0], faces, rows)
    results = []
    for row in source["rows"]:
        i = row["frame"]
        votes = matches(shots[i], shots[ref], seeds, row["background_px"], rows)
        arc = data["arc"][str(i)]
        moved = v + decode(arc["delta"], "<f4")[:, None] * camera.u_lps
        change = left_contour(project_lps(moved, camera)[0], faces, rows) - base
        result = dict(s1=i, matches_y_dx_ncc=votes, include=i != ref and len(votes) >= 5)
        if votes:
            y, dx, _ = np.asarray(votes).T
            result.update(
                median_dx_px=float(np.median(dx)),
                method_difference_px=float(abs(np.median(dx) - row["median_relative_dx_px"])),
                static_mae_px=float(np.abs(dx).mean()),
                driven_mae_px=float(np.abs(dx - np.interp(y, rows, change)).mean()),
            )
        results.append(result)
    valid = [r for r in results if r["include"]]
    summary = {
        key: float(np.mean([row[key] for row in valid]))
        for key in ("method_difference_px", "static_mae_px", "driven_mae_px")
    }
    report = dict(
        frames=results,
        eligible=len(valid),
        means=summary,
        review=[
            row["s1"]
            for row in results
            if row["s1"] != ref and (not row["include"] or row["method_difference_px"] > 2)
        ],
        limits="Consistency only. Same frames, seed arc and background offsets. Adjacent rows are correlated. Excludes reference and frames with fewer than five matches. No anatomical labels.",
        input_sha256={p.name: h for p, h in src.items()},
        script_sha256=sha256(Path(__file__)),
    )
    assert_unchanged(src)
    dest = folder / "edge_check.json"
    if dest.exists():
        raise FileExistsError(dest)
    write_json(dest, report)
    print(len(valid), summary, report["review"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)

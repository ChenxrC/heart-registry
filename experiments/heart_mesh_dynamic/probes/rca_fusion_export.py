"""Export the displayed LPS meshes and audit centreline-to-triangle distances."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point

from ctdr_pipeline.heart_mesh_motion.inputs import (
    OUTPUT_ROOT,
    assert_unchanged,
    read_bytes_snapshot,
    sha256,
    write_json,
)


def distance_to_surface(points, vertices, faces):
    """Bound candidates by nearest vertex + maximum triangle radius, then refine."""
    triangles = vertices[faces].astype(float)
    centers = triangles.mean(1)
    radius = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    upper = cKDTree(vertices).query(points)[0]
    cells = cKDTree(centers).query_ball_point(points, upper + radius.max() + 1e-7)
    i = np.repeat(np.arange(len(points)), [len(x) for x in cells])
    j = np.concatenate(cells)
    valid = np.linalg.norm(points[i] - centers[j], axis=1) <= upper[i] + radius[j] + 1e-7
    i, j = i[valid], j[valid]
    near = closest_point(triangles[j], points[i])
    out = np.full(len(points), np.inf)
    np.minimum.at(out, i, np.linalg.norm(near - points[i], axis=1))
    if not np.isfinite(out).all() or np.any(out > upper + 1e-5):
        raise ValueError("Inconsistent nearest triangle bound")
    return out


def run(folder):
    folder = folder.resolve()
    if folder.parent != OUTPUT_ROOT.resolve():
        raise ValueError("Expected local output package")
    out, report = folder / "heart_motion_lps.npz", folder / "attachment_check.json"
    if out.exists() or report.exists():
        raise FileExistsError("Choose a fresh result package")
    source = {}
    cp = folder / "checkpoint.json"
    raw, source[cp] = read_bytes_snapshot(cp)
    js = folder / "fusion.js"
    content, source[js] = read_bytes_snapshot(js, expected_sha256=json.loads(raw)["fusion.js"])
    data = json.loads(content[len(b"window.FUSION=") : -1])

    def decode(buf, dtype="<f4"):
        return np.frombuffer(base64.b64decode(buf, validate=True), dtype).reshape(-1, 3)

    f = decode(data["heart"]["faces"], "<u4")
    values = dict(
        faces=f,
        mean_vertices=decode(data["heart"]["vertices"]),
        s1_frame=np.arange(18, 25),
        s2_frame=np.arange(14, 21),
        s7_frame=np.arange(7),
        xa_seconds=np.arange(7) * data["dt"] / 1000,
        s7_seconds=np.arange(7) * data["dt"] / 1000,
        coordinate_system="CT LPS model mm",
        s7_synchronized=False,
        geometry_accepted=False,
        clinical_use=False,
    )
    records = [data["frames"][str(i)] for i in values["s1_frame"]]
    path = np.array([r["path"] for r in records])
    values.update(
        rca=path,
        rca_tangent=np.array([r["tangent"] for r in records]),
        camera_offset=np.array([r["offset"] for r in records]),
    )
    for key in ["A", "B"]:
        rows = [(i + 18, r["branches"][key]) for i, r in enumerate(records) if key in r["branches"]]
        values[key + "_s1_frame"] = np.array([t for t, _ in rows])
        values[key + "_root"] = np.array([v["root"] for _, v in rows])
        values[key + "_xyz"] = np.array([v["path"] for _, v in rows])
    metrics = {}
    for name, rows in data["motion"].items():
        x = np.stack([decode(r["vertices"]) for r in rows])
        if name != "static":
            values[name + "_vertices"] = x
            values[name + "_tangent"] = np.stack([decode(r["tangent"]) for r in rows])
        if name == "s7":
            continue
        dist = np.stack([distance_to_surface(p, v, f) for p, v in zip(path, x)])
        values[name + "_distance"] = dist
        metrics[name] = dict(
            median=float(np.median(dist)),
            p95=float(np.percentile(dist, 95)),
            maximum=float(dist.max()),
            frame_medians=np.median(dist, axis=1).tolist(),
        )
    assert_unchanged(source)
    with out.open("xb") as file:
        np.savez_compressed(file, **values)
    with np.load(out, allow_pickle=False) as check:
        if not all(np.array_equal(check[k], v) for k, v in values.items()):
            raise ValueError("Export roundtrip mismatch")
    write_json(
        report,
        dict(
            source_sha256=source[js],
            export_sha256=sha256(out),
            metrics=metrics,
            definition="Unsigned nearest triangle distance of 501 RCA centreline samples per frame to heart mesh, model mm. No anatomical correspondence, signed depth or physical contact inferred.",
            limits="The S7 clock is independent. Preserve native frame numbering. Tangents are per frame.",
        ),
    )
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)

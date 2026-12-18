"""Numerical triangle checks on the actual exported fusion vertex buffers."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from ctdr_pipeline.heart_mesh_motion.inputs import (
    OUTPUT_ROOT,
    assert_unchanged,
    read_bytes_snapshot,
    write_json,
)
from ctdr_pipeline.heart_mesh_motion.mesh_quality import check_self_intersections


def run(folder):
    folder = folder.resolve()
    if folder.parent != OUTPUT_ROOT.resolve():
        raise ValueError("Expected local output package")
    output = folder / "mesh_check.json"
    if output.exists():
        raise FileExistsError(output)
    snapshot = {}

    def read(name, expected=None):
        p = folder / name
        content, snapshot[p] = read_bytes_snapshot(p, expected_sha256=expected)
        return content

    cp = json.loads(read("checkpoint.json"))
    raw = read("fusion.js", cp["fusion.js"])
    data = json.loads(raw[len(b"window.FUSION=") : -1])
    faces = np.frombuffer(base64.b64decode(data["heart"]["faces"]), "<u4").reshape(-1, 3)
    results = []
    for i, row in enumerate(data["motion"]["joint"]):
        buf = base64.b64decode(row["vertices"])
        vertices = np.frombuffer(buf, "<f4").reshape(-1, 3).astype(float)
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume >= 0:
            raise ValueError("Unexpected CT topology or orientation")
        checks = check_self_intersections(mesh)
        results.append(dict(frame=i + 18, sha256=hashlib.sha256(buf).hexdigest(), **checks))
        print(i + 18, checks["interior_intersections"], flush=True)
    assert_unchanged(snapshot)
    write_json(
        output,
        dict(
            s1_frames=results,
            source_sha256=cp["fusion.js"],
            scope="Seven native states only. No certification of intermediate states.",
        ),
    )
    if any(r["interior_intersections"] for r in results):
        raise ValueError("Potential self-intersection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)

"""Numerical intersection tests at native cardiac motion states."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json
from ctdr_pipeline.heart_mesh_motion.mesh_quality import check_self_intersections

from .fixed_inputs import Inputs
from .fixed_motion import read_stage


def run(motion, output):
    d = Inputs()
    _, cp = read_stage(d, motion)
    data = d.archive(motion / "surfaces.npz", cp["surfaces.npz"])
    out = reserve_output([motion, *d.sources], output)
    checks = []
    for i, v in enumerate(data["joint"]):
        mesh = trimesh.Trimesh(np.asarray(v, dtype="f4").astype(float), data["faces"], process=False)
        counts = check_self_intersections(mesh)
        checks.append(
            dict(
                s1=18 + i,
                closed=bool(mesh.is_watertight),
                consistent=bool(mesh.is_winding_consistent),
                **counts,
            )
        )
        print(i + 18, counts["interior_intersections"], flush=True)
    d.verify()
    write_json(
        out / "report.json",
        dict(
            source=cp["surfaces.npz"],
            checks=checks,
            clinical_use=False,
            scope="Seven float32 joint keyframes. Numerical test only. No interpolation certificate.",
        ),
    )
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("motion", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.motion, a.output)

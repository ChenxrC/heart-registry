"""Leave continuous RCA segments out of the extra heart pose fit. Shared upstream fixed motion."""

import argparse
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion import attachment as at
from ctdr_pipeline.heart_mesh_motion import heart_pose_trial as ht
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json

from .fixed_inputs import Inputs
from .fixed_motion import read_stage, summarize


def run(joint, motion, vessel, out, conservative=False):
    d = Inputs()
    s, cp = read_stage(d, joint)
    m, mp = read_stage(d, motion)
    r, pin = read_stage(d, vessel)
    if cp["report.json"] != r["static_hash"] or mp["surfaces.npz"] != r["surfaces_hash"]:
        raise ValueError("Stage mismatch")
    stereo = d.archive(vessel / "paths.npz", pin["paths.npz"])
    heart = d.archive(motion / "surfaces.npz", mp["surfaces.npz"])
    v = heart["joint"]
    x = stereo["paths"]
    f = heart["faces"]
    ref = heart["reference"]
    c = ref.mean(0)
    surfaces = [at.Surface(row, f) for row in v]
    base = stereo["signed_joint"]
    held = np.full_like(base, np.nan)
    rows = []
    initial = CameraData(**s["views"]["1"]["camera"])
    all_ids = np.arange(x.shape[1])
    for chunk in np.array_split(all_ids, 5):
        # Guard band on both sides of each test interval. Omit from all seven frames.
        keep = all_ids[((all_ids < chunk[0] - 10) | (all_ids > chunk[-1] + 10)) & (all_ids % 10 == 0)]
        rot, dt, info = ht.estimate(surfaces, c, x, keep, conservative=conservative)
        val = ht.evaluate(surfaces, c, x[:, chunk], rot, dt)
        held[:, chunk] = val
        row = dict(
            first=int(chunk[0]),
            last=int(chunk[-1]),
            before_mm=float(abs(base[:, chunk] - 1.5).mean()),
            test_mm=float(abs(val - 1.5).mean()),
            **info,
        )
        print(row["first"], row["before_mm"], row["test_mm"], row["bound_hit"], flush=True)
        rows.append(row)
    if not np.isfinite(held).all():
        raise ValueError("Missing folds")
    rot, dt, info = ht.estimate(surfaces, c, x, all_ids[::10], conservative=conservative)
    pose = ht.apply(v, c, rot, dt)
    # S1 measurements were not used in this secondary fit. Score the common heart pose
    # without a view-specific shift, matching the previous silhouette convention.
    views = {}
    for key, state in [("base", v), ("trial", pose)]:
        metrics, signed = summarize(state, ref, f, x, initial, heart["edge"], heart["ys"], True)
        check = base if key == "base" else ht.evaluate(surfaces, c, x, rot, dt)
        max_delta = float(abs(signed - check).max())
        if max_delta > 0.01:
            raise ValueError("Inconsistent surface transform")
        views[key] = dict(**metrics, mae_mm=float(abs(signed - 1.5).mean()), numeric_delta_mm=max_delta)
    print("base trial", [(v["fraction_by_length"], v["absolute_s1_edge_px"]) for v in views.values()])
    print("pose", info, "oof", float(abs(held - 1.5).mean()))
    d.verify()
    out = reserve_output([joint, motion, vessel, *d.sources], out)
    np.savez_compressed(out / "trial.npz", vertices=pose, distance=signed, held=held)
    write_json(
        out / "report.json",
        dict(
            target_mm=1.5,
            conservative=conservative,
            results=views,
            held_mae_mm=float(abs(held - 1.5).mean()),
            folds=rows,
            trial=info,
            clinical_use=False,
            geometry_accepted=False,
            patient_true_3d_tre_mm=None,
            scope="Only station holdout of the added pose. The prior motion and the trace are shared. Not an anatomic validation.",
            parent=pin["paths.npz"],
        ),
    )
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("joint", "motion", "vessel", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--conservative", action="store_true")
    a = p.parse_args()
    run(a.joint, a.motion, a.vessel, a.out, a.conservative)

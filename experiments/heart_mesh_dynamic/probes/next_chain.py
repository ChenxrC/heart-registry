"""Repeat both branches from frozen source stages. Separate roots for case B and primary."""

import argparse
import re
from pathlib import Path

from ctdr_pipeline.heart_mesh_motion.inputs import OUTPUT_ROOT, validate_output

from . import next_calibrate, next_pose, next_primary, next_secondary, next_shadow


def study(tag, prior, labels, b, bc, guide):
    for k in [tag, prior]:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,45}", k):
            raise ValueError("Invalid run label")
    if b.resolve().is_relative_to(OUTPUT_ROOT) or bc.resolve().is_relative_to(OUTPUT_ROOT):
        raise ValueError("Keep case B source data outside the primary input tree")
    stages = {
        key: OUTPUT_ROOT / (tag + "_" + key)
        for key in ("primary", "shadow", "free", "regular", "calibrationB", "checkB", "review")
    }
    stages.update({key: OUTPUT_ROOT / (prior + "_" + key) for key in ("joint", "motion", "rca")})
    stages.update(labels=labels.resolve(), b=b.resolve(), bc=bc.resolve(), guide=guide.resolve())
    return stages


def run(d):
    for key in ("primary", "shadow", "free", "regular", "calibrationB", "checkB", "review"):
        validate_output(
            [d[x] for x in ("joint", "motion", "rca", "labels", "b", "bc", "guide")], d[key]
        )
    next_primary.run(d["joint"], d["rca"], d["motion"], d["primary"])
    next_shadow.run(d["joint"], d["motion"], d["labels"], d["shadow"])
    for typ in ["free", "regular"]:
        next_pose.run(d["joint"], d["motion"], d["primary"], d[typ], conservative=typ == "regular")
    next_calibrate.fit(d["b"], d["bc"], d["calibrationB"])
    next_secondary.run(d["b"], d["calibrationB"], d["guide"], d["checkB"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--prior", required=True)
    for k in ("labels", "b", "bc", "guide"):
        p.add_argument("--" + k, type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--compute-only", action="store_true")
    mode.add_argument("--review-only", action="store_true")
    a = p.parse_args()
    d = study(a.tag, a.prior, a.labels, a.b, a.bc, a.guide)
    if not a.review_only:
        run(d)
    if not a.compute_only:
        from .next_delivery import deliver

        deliver(d)

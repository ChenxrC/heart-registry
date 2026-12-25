"""One local run, append-only stage folders and a redistributable code template."""

import argparse
import re
from pathlib import Path

from ctdr_pipeline.heart_mesh_motion.inputs import OUTPUT_ROOT, sha256, validate_output

from . import _rca_inputs as local
from . import (
    fixed_audit,
    fixed_joint,
    fixed_meshcheck,
    fixed_motion,
    fixed_rca,
    fixed_static,
)


def folders(tag):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,50}", tag):
        raise ValueError("Expected an ASCII run name without path separators")
    return {
        k: OUTPUT_ROOT / (tag + "_" + k)
        for k in ("direct", "reverse", "joint", "rca", "motion", "audit", "mesh", "review")
    }


def compute(stages, review):
    local.require_profile()
    if sha256(review) != local.pin("review"):
        raise ValueError("Expected the archived review from this study")
    for out in stages.values():
        validate_output([review], out)
    for k in ["direct", "reverse"]:
        fixed_static.run(stages[k], k == "reverse", True)
    # Compare independent fits on their training pixels only, before joint calibration.
    import json

    scores = {}
    for k in ["direct", "reverse"]:
        q = json.loads((stages[k] / "report.json").read_text(encoding="utf8"))
        scores[k] = sum(v["checks"]["fit"]["train"] for v in q["views"].values())
    if scores["reverse"] <= scores["direct"]:
        raise ValueError("Orientation result differs from this case's frozen design")
    fixed_joint.run(stages["reverse"], stages["joint"])
    fixed_rca.run(stages["joint"], review, stages["rca"])
    fixed_motion.run(stages["joint"], stages["rca"], stages["motion"])
    fixed_audit.run(
        stages["joint"], stages["rca"], [stages["direct"], stages["reverse"]], stages["audit"]
    )
    fixed_meshcheck.run(stages["motion"], stages["mesh"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--review", type=Path, help="Local verified review_original.json")
    p.add_argument("--baseline", type=Path, help="Prior local metrics.json for comparison")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--compute-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    stages = folders(a.tag)
    if not a.compute_only and a.baseline is None:
        p.error("Reporting requires --baseline")
    if not a.report_only:
        if a.review is None:
            p.error("Recomputing requires --review")
        compute(stages, a.review.resolve())
    if not a.compute_only:
        from .fixed_delivery import deliver

        deliver(stages, a.baseline.resolve())

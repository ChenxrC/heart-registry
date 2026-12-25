"""Build the offline A/B pair-only comparison from validated numeric summaries."""
import argparse
import csv
import json
from pathlib import Path

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_json_snapshot, reserve_output, sha256, write_json,
)
from .shade_rca_pose_report import _unchanged


METRICS = ("mean_px", "p95_px", "p1_px", "p2_px")
COLUMNS = ("strength", "held_bone_px", *METRICS, "bound_hit", "converged")


def validate(groups, reference):
    """The commentary in this report describes only the original A/B trials."""
    if reference["schema"] != "xa-curves-v1":
        raise ValueError("Different baseline schema")
    for lab, order, count in (("A", [1, 3, 2], 4), ("B", [3, 5, 4], 3)):
        g = groups[lab]
        rows, cross = g["dose"], g["cross"]
        if (g["order"] != order or cross["n"] != count or cross["applied"] is not False
                or [r["strength"] for r in rows] != [0, .1, .25, .5, .75, 1]
                or len(g["quarter_jackknife"]) != count):
            raise ValueError("Unexpected scope of pair-only review")
        baseline = reference["groups"][lab]["splits"][0]["views"][2]["after"]
        rotations = g["quarter_rotations"]
        if [v["series"] for v in rotations] != order[::-1]:
            raise ValueError("Unexpected held views")
        for actual, expected in ((rows[0], baseline), (rows[0], g["baseline"]),
                                 (rows[-1], g["trial"]), (rotations[0]["original"], rows[0]),
                                 (rotations[0]["trial"], rows[2])):
            if any(abs(actual[k] - expected[k]) > 1e-3 for k in METRICS):
                raise ValueError("Changed reference curve results")
        if (abs(cross["after_loo"]["median_px"] - rows[-1]["held_bone_px"]) > 1e-6
                or abs(cross["before"]["median_px"] - rows[0]["held_bone_px"]) > 1e-6):
            raise ValueError("Different bone error definition")
        if any((v["trial"]["mean_px"] < v["original"]["mean_px"]) != (lab == "B")
               for v in rotations):
            raise ValueError("Changed direction of the rotated comparisons")
        alternatives = g["alternative_axes"]
        if len(alternatives) != 8 or any(all(x < y for x, y in zip(
                r["trial_px"], r["before_px"], strict=True)) for r in alternatives):
            raise ValueError("Orientation comparison needs a new interpretation")
    a, b = groups["A"], groups["B"]
    _, s5, s3 = b["quarter_rotations"]
    if (any(s5["trial"][k] <= s5["original"][k] for k in ("p1_px", "p2_px"))
            or s3["trial"]["p2_px"] <= s3["original"]["p2_px"]
            or any(x["mean_px"] >= b["dose"][0]["mean_px"] for x in b["quarter_jackknife"])
            or len(a["reviewed"]) != 2 or b["reviewed"]):
        raise ValueError("Recheck the fork and stability conclusions")
    p, q, r = a["same_view"]["1"], a["same_view"]["2"], b["same_view"]["4"]
    if (p["decision"] != "poor_distribution" or r["decision"] != "poor_distribution"
            or q["decision"] != "no_stable_gain" or q["loo"]["translation"]["errors_px"][3] <= 10
            or [v["indices"] for v in p["near"]] != [[3, 4]]
            or [v["observations"] for v in (p, q, r)] != [4, 4, 3]):
        raise ValueError("Recheck the same-view interpretation")


def run(root, dest):
    template = Path(__file__).with_name("rca_pair_audit.html")
    base = template.with_name("rca_pose_report.html")
    frozen = {p: sha256(p) for p in (template, base)}
    runs = []
    for i in range(1, 4):
        path = root/f"rca_pair_eval_{i:02d}/summary.json"
        result, frozen[path] = read_json_snapshot(path)
        if (result["schema"] != "xa-pair-audit-v1" or set(result["groups"]) != {"A", "B"}
                or result["geometry_updated"] is not False or result["phase_updated"] is not False
                or result["patient_tre_mm"] is not None):
            raise ValueError("Expected unchanged geometry and phase")
        if runs and not _unchanged(runs[-1], result):
            raise ValueError("Earlier measurements changed between audits")
        runs.append(result)
    path = root/"rca_curves_01/summary.json"
    reference, frozen[path] = read_json_snapshot(path)
    groups = runs[-1]["groups"]
    validate(groups, reference)
    raw = template.read_text(encoding="utf8")
    css = base.read_text(encoding="utf8").partition("<style>")[2].partition("</style>")[0]
    if not css or raw.count("/*DATA*/") != 1 or raw.count("/*BASE*/") != 1:
        raise ValueError("Unexpected report templates")
    data = json.dumps(groups, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = raw.replace("/*BASE*/", css).replace("/*DATA*/", data)
    assert_unchanged(frozen)
    out = reserve_output(list(frozen), dest)
    (out/"index.html").write_text(html, encoding="utf8")
    with (out/"metrics.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("group", "held_series", *COLUMNS))
        for label, g in groups.items():
            for row in g["dose"]:
                writer.writerow((label, g["order"][2], *(row[k] for k in COLUMNS)))
    write_json(out/"summary.json", runs[-1])
    assert_unchanged(frozen)
    write_json(out/"checkpoint.json", {
        "inputs": {f"{p.parent.name}/{p.name}": h for p, h in frozen.items()},
        "outputs": {p.name: sha256(p) for p in out.iterdir()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    run(**vars(parser.parse_args()))

"""Compile the offline, case-specific G pose report and unmarked review page."""

import argparse
import json
from pathlib import Path
from PIL import Image


def build(folder, manual_export=False):
    data = json.loads((folder / "summary.json").read_bytes())
    report = data["relative"]
    frames = [r["frames"] for r in report["rows"]]
    bg = data["background"]
    # The narrative is specific to this experiment. Require review on a different outcome.
    if not (
        data["schema"] == "rca-g-pose-v1"
        and data["views"] == [2, 3]
        and data["reproduced"]
        and report["phase"] == 57
        and report["status"] == "ok"
        and frames == [[12, 19], [13, 20], [14, 21], [15, 22]]
        and not data["manual_applied"]
        and all(
            report["summary"][k]["delta"] > 0 for k in ("shift", "rotation", "joint")
        )
        and bg["status"] == "evaluated"
        and not bg["passed"]
        and bg["holdout_passed"] is False
        and data["motion"][0]["comparable"] == 0
        and data["motion"][1]["comparable"] == 4
    ):
        raise ValueError("Review results before building a new narrative")
    cfg = dict(
        schema="rca-g-fork-review-v1", views=[2, 3], allowExport=manual_export, pairs=[]
    )
    for index, pair in enumerate(frames):
        cfg["pairs"].append(
            dict(frames=pair, images=[f"pair_{index}_s{k}.png" for k in (2, 3)])
        )
        for k in (2, 3):
            for mode in (
                ["pair", "shared", "joint"]
                if k == 2
                else ["pair", "shared", "shift", "rotation", "joint"]
            ):
                with Image.open(folder / f"{mode}_{index}_s{k}.png") as img:
                    if img.size != (240, 240) or img.info:
                        raise ValueError("Expected deidentified 240 image")
                    img.verify()
    for src, dest, token, values in [
        ("rca_g_fork_review.html", "review.html", "@@CONFIG@@", cfg),
        ("rca_g_pose_report.html", "index.html", "@@RESULT@@", data),
    ]:
        template = Path(__file__).with_name(src).read_text(encoding="utf-8")
        payload = json.dumps(values, allow_nan=False).replace("<", r"\u003c")
        (folder / dest).write_text(template.replace(token, payload), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--manual-export",
        action="store_true",
        help="Enable explicitly authorized, user-initiated review download",
    )
    opt = parser.parse_args()
    build(opt.folder, opt.manual_export)

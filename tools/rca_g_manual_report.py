"""Offline review of the G fork transfer. Input is aggregate output only."""

import argparse
import json
from pathlib import Path
from PIL import Image


def build(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    primary = read("manual_report.json")
    controls = read("controls.json")
    projection = read("projection.json")
    comp = controls["summary"]["ridge"]
    expected = [[12, 19], [13, 20], [14, 21], [15, 22]]
    observed = [[item["s2_frame"], item["s3_frame"]] for item in controls["rows"]]
    if not (
        primary["counts"]["same"] == 8
        and primary["counts"] == controls["counts"]
        and primary["held"] == comp["held"]
        and primary["raw"] == comp["raw"]
        and expected == observed
        and projection["prior_reproduced"]
        and [q["opposite"] for q in controls["within_pair"]]
        == [True, True, False, False]
        and projection["blocked"]["ridge"]["summary"]["joint_candidate_hits"] == 0
        and abs(
            projection["single"]["ridge"]["summary"]["epipolar_px"]
            - comp["held"]["mean_px"]
        )
        < 0.0002
    ):
        raise ValueError("Review narrative and input consistency")
    for block in ("blocked", "single"):
        for method in ("base", "ridge", "normal"):
            result = projection[block][method]
            summary = result["summary"]
            if (
                summary["bounds"]
                or summary["failed_solver"]
                or summary["minimum_coverage"] < 0.98
                or [row["frames"] for row in result["rows"]] != expected
            ):
                raise ValueError("Recheck fold integrity and support")
    for i in range(4):
        for v in (2, 3):
            for base, prefix in [
                (folder, "manual"),
                (folder, "registered"),
                (folder.parent / "rca_g_pose_01", "pair"),
            ]:
                with Image.open(base / f"{prefix}_{i}_s{v}.png") as pic:
                    if pic.size != (240, 240) or pic.info:
                        raise ValueError("Check preview provenance")
                    pic.verify()
    data = dict(primary=primary, controls=controls, projection=projection)
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False).replace(
        "<", r"\u003c"
    )
    (folder / "index.html").write_text(
        html.replace("__MANUAL_STATS__", payload), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)

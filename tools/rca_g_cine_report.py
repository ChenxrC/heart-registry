"""Package the reviewed single-case report. Refuse mismatched plots or narrative."""

import argparse
import json
from pathlib import Path
import numpy as np


def build(folder):
    r = json.loads((folder / "summary.json").read_bytes())
    checks = json.loads((folder / "checks.json").read_bytes())
    a = r["primary"]
    grid = a["search"]["grid"]
    held = r["blocked"]
    temp = r["temporal"]
    if not (
        len(grid) == 25
        and len(r["extension"]["search"]["grid"]) == 65
        and len(checks) == 12
        and len(temp["rows"]) == 4
        and len(held["rows"]) == 8
        and len(r["consensus"]) == 11
        and r["n_images"] == [27, 36]
        and a["search"]["best"] == min(grid, key=lambda v: v["mean"])
        and a["fitted"]["maximum"] == a["rows"][-1]["fit"]["mean"]
        and held["local"]["held"]["mean"] > held["shift"]["held"]["mean"]
        and held["local"]["fit"]["mean"] < held["shift"]["fit"]["mean"]
        and r["extension"]["fitted"]["maximum"]
        == r["extension"]["rows"][1]["fit"]["mean"]
        and min(grid, key=lambda x: x["mean"]) not in [grid[0], grid[-1]]
        and len(
            [
                j
                for j in range(1, len(grid) - 1)
                if grid[j - 1]["mean"] > grid[j]["mean"] <= grid[j + 1]["mean"]
            ]
        )
        >= 2
    ):
        raise ValueError("Recheck case-specific narrative")
    seen = set()
    for item in checks:
        k = item["pair"]
        v = item["view"]
        mode = item["kind"]
        img = folder / "images" / f"s{v}_{k[v - 2]}.png"
        if not img.is_file():
            raise ValueError("Missing preview")
        key = (mode, tuple(k), v)
        if key in seen:
            raise ValueError("Duplicate case")
        seen.add(key)
        for coord in ["static", "predicted", "obs", "forks"]:
            points = np.array(item[coord], float)
            if not np.isfinite(points).all() or points.shape != (
                2 if coord == "forks" else 193,
                2,
            ):
                raise ValueError("Bad overlay")
    for kind, rows in [("opposite", held["rows"]), ("temporal", temp["rows"])]:
        for row in rows:
            k = row["pair"]
            v = row.get("view") or row["target"]
            if (
                (kind, tuple(k), v) not in seen
                or k in row["train"]
                or k in row["calibration"]["train"]
            ):
                raise ValueError("Invalid held image or training assignment")
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    for token, datum in [("__REPORT__", r), ("__CHECKS__", checks)]:
        if page.count(token) != 1:
            raise ValueError("Bad template")
        page = page.replace(
            token,
            json.dumps(datum, separators=(",", ":"), allow_nan=False).replace(
                "<", r"\u003c"
            ),
        )
    video = (
        '<a href="rca_motion.mp4">演示视频</a>'
        if (folder / "rca_motion.mp4").is_file()
        else ""
    )
    (folder / "index.html").write_text(
        page.replace("__VIDEO__", video), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)

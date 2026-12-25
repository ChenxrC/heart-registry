"""Build an offline G local deformation review using approved summary outputs."""

import argparse
import json
from pathlib import Path
from PIL import Image


def compact(d):
    if d["schema"] != "rca-g-local-v1" or d["baseline_delta_px"] > 0.005:
        raise ValueError("Unexpected baseline")
    primary = d["measured"]
    s = primary["summary"]
    rows = primary["rows"]
    phase = d["phase_after"]
    q = phase["summary"]
    for j in range(8):
        i, v = divmod(j, 2)
        for arm in ("measured", "fixed", "dense"):
            row = d[arm]["rows"][j]
            if (
                row["frames"] != [12 + i, 19 + i]
                or row["source"] != v + 2
                or row["target"] != 3 - v
            ):
                raise ValueError("Unexpected frame order")
        for k, a in rows[j]["modes"].items():
            if a["coverage"] != 1.0 or not a["qc"]["converged"]:
                raise ValueError("Check failed trial or cropped sample")
            if k != "base":
                b = phase["rows"][j][k]
                idx = [45, 57, 69].index(b["phase"])
                if b["fixed_phases_px"][idx] != b["held_px"] or b["coverage"] != 1:
                    raise ValueError("Check phase selection or coverage")
    # The text explains a single experiment. Do not reuse it for a changed result.
    if not (
        len(rows) == len(phase["rows"]) == 8
        and all(
            r["modes"]["shift"]["held_px"]
            < r["modes"]["local"]["held_px"]
            < r["modes"]["base"]["held_px"]
            for r in rows
        )
        and s["local"]["segments_px"][2] > s["base"]["segments_px"][2]
        and s["local"]["forks"]["primary"]["unique"] == 1
        and rows[6]["modes"]["local"]["forks"]["primary"]["passed"] == [None, "C12"]
        and rows[6]["example"]["passes"]
        and not rows[7]["example"]["passes"]
        and q["shift"]["primary_unique"] == 0
        and q["shift"]["phases"] == [45, 45, 57, 57, 57, 57, 45, 45]
        and q["shift"]["held_px"]
        < min(s["shift"]["held_px"], q["local"]["held_px"], q["rigid"]["held_px"])
        and d["dual"]["rows"][-1]["modes"]["local"]["hits"] == 0
        and all(a["failed"] == 0 for a in q.values())
    ):
        raise ValueError("Study changed, check the interpretation")
    return dict(
        rows=rows,
        summary=s,
        after=phase,
        mask=d["mask"]["summary"],
        dual=d["dual"],
        swapped=d["swapped"],
        fixed=d["fixed"]["summary"],
        dense=d["dense"]["summary"],
    )


def build(folder):
    payload = compact(json.loads((folder / "study.json").read_bytes()))
    for i in range(4):
        for v in (2, 3):
            files = [
                folder / f"local_{i}_s{v}.png",
                folder.parent / "rca_g_pose_01" / f"pair_{i}_s{v}.png",
                folder.parent / "rca_g_manual_01" / f"manual_{i}_s{v}.png",
            ]
            if i == 3:
                files.append(folder / f"shift_{i}_s{v}.png")
            for path in files:
                with Image.open(path) as image:
                    if image.format != "PNG" or image.size != (240, 240) or image.info:
                        raise ValueError("Expected a deidentified thumbnail")
                    image.verify()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    (folder / "index.html").write_text(
        template.replace("__LOCAL_STATS__", data), encoding="utf-8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    build(cli.parse_args().folder)

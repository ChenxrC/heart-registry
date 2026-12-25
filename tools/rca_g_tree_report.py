"""Build the G study's offline audit page from scalar summaries and thumbnails."""

import argparse
import json
from pathlib import Path

from PIL import Image


def compact(data):
    if data["schema"] != "rca-g-tree-study-v1":
        raise ValueError("Unsupported study")
    frames = [[12, 19], [13, 20], [14, 21], [15, 22]]
    if data["reference"]["prior_delta_px"] > 0.005 or any(
        [row["frames"] for row in table] != frames
        for table in (
            data["joint"]["rows"],
            data["forks"]["rows"],
            data["reference"]["rows"],
            data["sensitivity"],
        )
    ):
        raise ValueError("Expected the original blocked review")
    if any(f["grid_unconverged"] or f["grid_at_bound"] for f in data["joint"]["folds"]):
        raise ValueError("Review optimizer status")
    summary = data["forks"]["summary"]
    comparisons = [
        current - previous
        for row in data["joint"]["rows"]
        for current, previous in zip(
            row["controls_px"]["joint3"], row["errors_px"]["pooled57"], strict=True
        )
    ]
    # The interpretation in the accompanying text is case-specific.
    if not (
        data["pictured"] == ["C2", "C3", "C4", "C6", "C12"]
        and len(data["tree"]["candidates"]) == 12
        and data["tree"]["primary"] == 5
        and summary["57"]["expanded"]["with_direction"] == 1
        and summary["57"]["trunk_hits"] == 6
        and summary["primary"]["unique"] == 0
        and all(
            summary[p]["primary"]["with_direction"] == 0 for p in ("45", "57", "69")
        )
        and data["forks"]["rows"][0]["by_phase"]["57"]["expanded"]["slots"]["B"][
            "assigned_name"
        ]
        == "C6"
        and data["timing"]["summary"]["real"]["agree"] == 3
        and data["timing"]["summary"]["narrow"]["edge_count"] == 4
        and data["joint"]["summary"]["joint25"]["worse"] == 4
        and sum(x > 0 for x in comparisons) == 4
        and sum(x < 0 for x in comparisons) == 4
        and sum(comparisons) < 0
        and all(
            not q["pass_both"]
            for q in data["forks"]["rows"][-1]["by_phase"]["57"]["screen"]
        )
        and data["forks"]["rows"][-1]["selected"] == [45, 69]
        and min(v["min_coverage"] for v in data["timing"]["quality"].values()) == 1.0
    ):
        raise ValueError("Study changed. Recheck case interpretation.")
    panels = []
    for i, row in enumerate(data["forks"]["rows"]):
        current = row["by_phase"]["57"]
        panels.append(
            dict(
                slots=current["expanded"]["slots"],
                screen=current["screen"],
                real=row["selected"],
                **data["joint"]["rows"][i],
            )
        )
    return dict(
        panels=panels,
        phases=data["timing"],
        summary=summary,
        baseline=data["reference"]["summary"],
        arms=data["tree"]["candidates"],
        signals=data["support"],
        shown=data["pictured"],
        fits=data["joint"]["folds"],
    )


def build(folder):
    payload = compact(json.loads((folder / "study.json").read_bytes()))
    images = [folder / f"local_{name}.png" for name in payload["shown"]]
    for i in range(4):
        for k in (2, 3):
            for base, tag in [
                (folder, "joint"),
                (folder.parent / "rca_g_manual_01", "registered"),
                (folder.parent / "rca_g_manual_01", "manual"),
                (folder.parent / "rca_g_pose_01", "pair"),
            ]:
                images.append(base / f"{tag}_{i}_s{k}.png")
    for path in images:
        with Image.open(path) as im:
            if im.size != (240, 240) or im.info or im.format != "PNG":
                raise ValueError("Expected a clean thumbnail")
            im.verify()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    text = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (folder / "index.html").write_text(
        template.replace("__STUDY__", text), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)

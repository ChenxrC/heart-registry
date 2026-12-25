"""Build a local single-case G viewer from scalar output and approved previews."""

import argparse
import json
from pathlib import Path

from PIL import Image


def build(folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    cross = summary["cross"]
    mask = summary["mask_check"]
    # This interpretation and layout refer to this named experiment only.
    if not (
        summary["schema"] == "rca-g-research-1"
        and summary["phases"] == [45, 57, 69]
        and not summary["ecg_markers"]
        and summary["primary"]["reason"] == "no_reliable_lag"
        and cross["views"] == [2, 3]
        and [r["frames"] for r in cross["rows"]["refine"]]
        == [[12, 19], [13, 20], [14, 21], [15, 22]]
        and mask["held_count"] == 7
        and len(cross["branches"]) == 2
        and all(b["both_views"] == 0 for b in cross["branches"])
        and all(row["converged"] and not row["at_bound"] for row in cross["folds"])
        and all(v["joint"]["delta"] > 0 for v in cross["summary"].values())
        and all(
            v["controls"]["refine"]["fixed"]["69"]
            < v["methods"]["refine"]["joint"]["mean"]
            for v in mask["thresholds"].values()
        )
    ):
        raise ValueError("Review interpretation for this data set")
    for p in folder.glob("*.png"):
        with Image.open(p) as img:
            if max(img.size) > 240 or img.info:
                raise ValueError("Unexpected review image")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    payload = json.dumps(summary, ensure_ascii=True, allow_nan=False).replace(
        "<", r"\u003c"
    )
    (folder / "index.html").write_text(
        template.replace("__STUDY__", payload), encoding="utf8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    build(cli.parse_args().folder)

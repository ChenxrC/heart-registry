"""Build a local page from aggregate S5 + collection screening results."""

import json
from pathlib import Path


def build(folder):
    folder = Path(folder)
    d = json.loads((folder / "summary.json").read_bytes())
    c = json.loads((folder / "coverage.json").read_bytes())
    if (
        d["schema"] != "rca-e-s5-v1"
        or d["calibration_applied"]
        or d["ecg_synchronized"]
        or d["refinement"]["new_pairs"] != [[15, 23]]
        or len(d["new_trials"]) != 1
        or c["totals"]["linked_multi_full"] != 0
        or c["totals"]["linked_multi"] != 4
        or c["totals"]["folders"] != 111
        or d["comparison"]["shared"]["summary"]["real"]["delta"] <= 0
    ):
        raise ValueError("Reassess case-specific text")
    raw = json.dumps(dict(d=d, c=c), allow_nan=False, ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    return page.replace("__STATS__", raw)


if __name__ == "__main__":
    import sys

    dest = Path(sys.argv[1]).resolve(strict=True)
    if not dest.name.startswith("rca_e_s5_") or dest.parent.name != "artifacts":
        raise ValueError("Expected the local research results folder")
    html = build(dest)
    with (dest / "index.html").open("x", encoding="utf8") as f:
        f.write(html)

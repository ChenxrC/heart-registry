"""Build the G local-pulse review from three saved statistical summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

MODELS = ("previous", "shift", "normal", "flat", "pulse", "replay")
FOCUS = ((3, 6), (2, 4), (3, 10), (2, 7))
REPEAT = ((3, 14), (3, 18), (3, 22))


def compact(period, results, display):
    rows = results["rows"]
    by_frame = {(r["view"], r["frame"]): r for r in rows}
    if len(by_frame) != len(rows):
        raise ValueError("An exposure would be scored twice")
    key = [by_frame[k] for k in FOCUS]
    repeat = [by_frame[k] for k in REPEAT]
    other = [v for k, v in by_frame.items() if k not in FOCUS]
    if any(q["leave_increment_out"] is None for q in key):
        raise ValueError("Incomplete conditional omission experiment")

    def scores(source):
        return dict(
            n=len(source),
            **{name: mean(r["px"][name] for r in source) for name in MODELS},
        )

    old = results["original_metric"]
    if len({i["qualified"] for i in old.values()}) != 1:
        raise ValueError("Cannot compare old metrics with different frame counts")
    groups = dict(
        all=scores(rows), focus=scores(key), other=scores(other), repeat=scores(repeat)
    )
    groups["original"] = dict(
        n=old["previous"]["qualified"], **{k: old[k]["mean"] for k in MODELS}
    )
    views = {}
    for v, item in period["views"].items():
        views[v] = {
            k: item[k]
            for k in (
                "pan",
                "window",
                "drops",
                "gray",
                "score",
                "interior",
                "shape",
                "field_gray",
            )
        }
    gray = results["gray"]
    surface = results["surface"]
    return dict(
        rows=rows,
        focus=key,
        repeat=repeat,
        groups=groups,
        views=views,
        hold=mean(i["leave_increment_out"] for i in key),
        old=old,
        interval=period["timing"]["3"]["dt_ms"],
        overlap=period["focus"]["chain"][0]["common_fraction"],
        gray={k: gray[k] for k in ("summary", "strong_summary", "segments", "frames")},
        display=display,
        surface={
            k: surface[k]
            for k in ("before", "after", "root_gap_max_mm", "anchor_max_mm")
        },
    )


def build(folder):
    folder = Path(folder)
    data = compact(
        *(
            json.loads((folder / f"{name}.json").read_bytes())
            for name in ("period", "results", "display")
        )
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if template.count("__PULSE_DATA__") != 1:
        raise ValueError("Invalid pulse report template")
    body = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    output = folder / "index.html"
    output.write_text(template.replace("__PULSE_DATA__", body), encoding="utf8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts/rca_g_pulse_01",
    )
    print(build(parser.parse_args().folder))

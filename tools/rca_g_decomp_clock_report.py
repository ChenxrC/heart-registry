"""Link deidentified local projections to the clock and missing-signal comparisons."""

from pathlib import Path
import argparse
import json
import numpy as np


def build(root):
    folder = root / "rca_g_decomp_01"

    def read(key):
        return json.loads((folder / (key + ".json")).read_bytes())

    d = read("results")
    syn = read("synthetic_clock")
    scales = {}
    for s in (1, 2, 4):
        scale = read(f"scale_{s}") if s != 1 else d
        clock = read(f"clock_{s}")
        hidden = read(f"missing_{s}")
        assert clock["n_exposures"] == 63 and scale["summary"]["joint"]["success"]
        mid, ref = [clock["models"][k] for k in ("mid", "refined")]
        assert ref["summary"]["n_free"] == 21
        assert [a["frame"] for a in hidden["refined"]["steps"]] == [14, 15]
        for key in ("mid", "refined"):
            raw = clock["models"][key]
            exposures = {}
            for step, rec in zip(d["steps"], raw["steps"], strict=True):
                for v, t in enumerate(step["pair"]):
                    val = (rec["times"][v], rec["px"][v], rec["p"][v])
                    assert exposures.setdefault((v, t), val) == val
            assert len(exposures) == 63
            times = [exposures[0, t][0] for t in range(1, 28)]
            assert np.all(np.diff(times) > 0) and np.allclose(
                times[11:15], [19, 20, 21, 22]
            )
        scales[s] = dict(
            base=scale["summary"]["joint"],
            mid=mid["summary"],
            ref=ref["summary"],
            missing=hidden["refined"]["steps"],
            synthetic=syn["shifted"]["scales"][str(s)],
            zero=syn["zero"]["scales"][str(s)]["refined"]["mae_steps"],
            frames=[
                dict(dt=row["models"]["joint"], mid=b, ref=c)
                for row, b, c in zip(
                    scale["steps"], mid["steps"], ref["steps"], strict=True
                )
            ],
        )
    payload = dict(
        steps=[
            dict(pair=r["pair"], obs=r["obs"], old=r["models"]["old"])
            for r in d["steps"]
        ],
        scales=scales,
    )
    tpl = (
        Path(__file__)
        .with_name("rca_g_decomp_clock_report.html")
        .read_text(encoding="utf8")
    )
    if tpl.count("__RESULTS__") != 1:
        raise ValueError("Template mismatch")
    page = tpl.replace(
        "__RESULTS__",
        json.dumps(
            payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).replace("<", r"\u003c"),
    )
    (folder / "clock.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    build(parser.parse_args().root.resolve())

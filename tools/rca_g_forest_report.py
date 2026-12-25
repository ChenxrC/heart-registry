"""Build an offline experiment report from de-identified metrics."""

import argparse
import json
from pathlib import Path


def build(out):
    payload = {}
    for name in ("summary", "clock", "validation", "synthetic", "display"):
        payload[name] = json.loads((out / (name + ".json")).read_bytes())
    if len(payload["summary"]["steps"]) != 36 or payload["display"]["count"] != 281:
        raise ValueError("Expected the entire G sequence")
    page = (
        Path(__file__).with_name("rca_g_forest_report.html").read_text(encoding="utf8")
    )
    if page.count("__REPORT__") != 1 or not (out / "cine.html").is_file():
        raise ValueError("Missing player or invalid template")
    body = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    (out / "index.html").write_text(page.replace("__REPORT__", body), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "artifacts/rca_g_forest_01",
    )
    build(parser.parse_args().out.resolve())

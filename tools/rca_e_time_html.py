"""E local aggregate report. Neither geometric paths nor image data are serialized."""

import json
from pathlib import Path

import numpy as np


def scalar(v):
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    raise TypeError("Unsupported output type")


def summary(s):
    report = dict(
        schema="rca-e-time-v1",
        detector_pixels=512,
        frame_base=1,
        calibration_applied=False,
        ecg_synchronized=False,
        confirmed_forks=0,
        patient_tre_mm=None,
        selection="Exploratory. CTA 67-81 only. Training pairs are not independent.",
        dtw=dict(
            count=len(s["pairs"][0]),
            consistent=len(s["consistent"]),
            tracked=len(s["valid"]),
            jointly_supported=s["robust"],
            period_s5_frames=7,
            period_s4_frames=None,
        ),
        tracking=s["track_summary"],
        interpolation=s["interp"],
        reference_models=s["original_fit"],
        profiles=s["profiles"],
        transfer=s["repeat_reports"],
        checks=s["audit"],
    )
    return json.dumps(
        report, default=scalar, ensure_ascii=False, allow_nan=False, indent=2
    )


def validate(d):
    if (
        d["schema"] != "rca-e-time-v1"
        or d["calibration_applied"]
        or d["ecg_synchronized"]
    ):
        raise ValueError("Reassess report assumptions")

    def check(v):
        if isinstance(v, dict):
            forbidden = {
                "root",
                "xyz",
                "line",
                "lines",
                "xy",
                "position",
                "matrix",
                "tracks",
                "native",
                "paths",
                "private",
                "image",
                "data",
                "transform",
                "pose",
                "cameras",
                "points",
                "score",
                "rot",
                "mask",
            }
            if set(v) & forbidden:
                raise ValueError("Geometric or raster field")
            for item in v.values():
                check(item)
        elif isinstance(v, list):
            if len(v) > 27:
                raise ValueError("Unexpected list")
            for item in v:
                check(item)

    check(d)
    for k in ("bone", "shared", "adjusted"):
        block = d["profiles"][k]
        if len(block["focus"]) != 3 or any(
            len(q["profile"]) != 15 for q in block["focus"]
        ):
            raise ValueError("Incomplete reference frame study")
    a = d["transfer"]["shared"]["summary"]
    if not (
        d["interpolation"]["linear_supported"]
        and a["joint"]["mean"] >= a["fixed"]["mean"]
        and d["profiles"]["adjusted"]["unseen"]["edges"] == 9
        and len(d["checks"]["common_pose"]) == 1
    ):
        raise ValueError("Review case-specific interpretation")


def report(text):
    validate(json.loads(text))
    template = Path(__file__).with_name("rca_e_time.html").read_text(encoding="utf8")
    return template.replace("__LOCAL_SUMMARY__", text.replace("<", "\\u003c"))


def publish(s):
    out = s["out"]
    text = summary(s)
    html = report(text)
    out.mkdir(exist_ok=False)
    (out / "summary.json").write_text(text, encoding="utf8")
    (out / "index.html").write_text(html, encoding="utf8")
    print("Time study and scalar QA saved.", flush=True)

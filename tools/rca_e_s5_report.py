"""Summarize two-limb tracking without patient image, position, pose or track exports."""

import json

import numpy as np
from rca_e_s5_eval import recovered_tracks
from rca_e_s5_refine import REF, normals
from rca_e_seq_track import _sample
from scipy import ndimage as nd


def flanks(image, line):
    """Proportion of usable centre samples darker than both sides, on native preview."""
    img = nd.gaussian_filter(np.asarray(image, float), 0.7)
    steps = np.array([-10.0, -8.0, -6.0, -1.0, 0.0, 1.0, 6.0, 8.0, 10.0])
    pts = line[:, None, :] + normals(line)[:, None, :] * steps[None, :, None]
    use = np.all((pts >= 1) & (pts <= 238), axis=(1, 2))
    if use.sum() < 12:
        return None
    intensities = _sample(img, pts[use]).reshape(-1, 3, 3).mean(2)
    contrast = np.minimum(intensities[:, 0], intensities[:, 2]) - intensities[:, 1]
    return float((contrast >= 10).mean())


def support(s):
    tracks, _ = recovered_tracks(s)
    out = {}
    for label in ("existing", "additional"):
        fractions = []
        for i, (a, b, img) in enumerate(
            zip(s["tracks"][1], tracks[1], s["frames"][1], strict=True)
        ):
            if i == REF or not b["ok"] or (a["ok"] != (label == "existing")):
                continue
            per = [flanks(img, q) for q in b["lines"]]
            if all(q is not None for q in per):
                fractions.append(min(per))
        out[label] = dict(
            n=len(fractions),
            median=round(float(np.median(fractions)), 4) if fractions else None,
            minimum=round(float(min(fractions)), 4) if fractions else None,
            above_half=sum(x >= 0.5 for x in fractions),
        )
    return out


def summarize(s):
    ref = s["old"]["dtw"]
    return dict(
        schema="rca-e-s5-v1",
        calibration_applied=False,
        ecg_synchronized=False,
        patient_tre_mm=None,
        tracking_template_included=False,
        original=dict(
            s5_ok=s["old"]["tracking"]["S5"]["track_ok"],
            joint=len(ref["jointly_supported"]),
            consistent=ref["consistent"],
            dtw=ref["count"],
        ),
        control=s["core_stats"],
        refinement=s["refine_summary"],
        recovery=s["recovery"],
        new_trials=s["new_eval"],
        comparison=s["test_report"],
        contrast=support(s),
    )


def publish(s):
    data = summarize(s)
    print("Contrast QC", data["contrast"], flush=True)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    if len(raw) > 60000:
        raise ValueError("Unexpected data volume")
    s["out"].mkdir(exist_ok=False)
    with (s["out"] / "summary.json").open("x", encoding="utf8") as f:
        f.write(raw)
    print("Only aggregate quality and repeat results written", flush=True)

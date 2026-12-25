"""G manual checks with native camera data used only in memory."""

import importlib
import json
import numpy as np
from PIL import Image

import rca_g_manual as manual
import rca_g_manual_controls as diagnostics
import rca_g_manual_visual as visual


def save(s, name, summary):
    (s["out"] / name).write_text(
        json.dumps(summary, allow_nan=False, indent=2), encoding="utf8"
    )


def controls(s):
    prev = s["artifacts"] / "rca_g_pose_01"
    reference = json.loads((prev / "summary.json").read_bytes())
    pairs = [tuple(v["frames"]) for v in reference["relative"]["rows"]]
    payload = json.loads(s["bone_args"].review.read_text(encoding="utf-8-sig"))
    cams = [s["cams"][k] for k in (2, 3)]
    confirmed, _ = manual.parse(payload, pairs)
    results = diagnostics.evaluate(payload, pairs, cams)
    primary = json.loads((s["out"] / "manual_report.json").read_bytes())
    if results["status"] != "exploratory" or not results["summary"]:
        raise ValueError("Missing two-slot judgments")
    for k in ("raw", "held", "counts"):
        comparison = (
            results["counts"] if k == "counts" else results["summary"]["ridge"][k]
        )
        if primary[k] != comparison:
            raise ValueError("Manual inputs changed")
    if "rendered" not in s and not getattr(s["bone_args"], "tree_study", False):
        s["rendered"] = visual.render(payload, pairs, prev, s["out"])
    s.update(
        manual_pairs=pairs,
        confirmed=confirmed,
        pose_ref=reference,
        manual_payload=payload,
    )
    results["within_pair"] = within_pair(cams, confirmed, pairs)
    save(s, "controls.json", results)
    print(
        "Held errors",
        [
            (m, d["raw"]["mean_px"], d["held"]["mean_px"])
            for m, d in results["summary"].items()
        ],
        flush=True,
    )


def within_pair(cams, confirmed, pairs):
    """Compare the two signed S3 normal corrections required in the same image."""
    rows = []
    for key in pairs:
        roots = np.stack([confirmed[key][label] for label in ("A", "B")])
        dist, normals = manual._residual(
            [manual._camera(c) for c in cams], roots, np.zeros(2)
        )
        # Compare in the common half-plane, accounting for reversed line signs.
        cosine = np.clip(normals[0] @ normals[1], -1.0, 1.0)
        sign = 1 if cosine >= 0 else -1
        disagreement = abs(dist[0, 1] - sign * dist[1, 1])
        rows.append(
            dict(
                frames=key,
                angle_deg=round(float(np.rad2deg(np.arccos(abs(cosine)))), 4),
                opposite=bool(sign * dist[0, 1] * dist[1, 1] < 0),
                difference_px=round(float(disagreement), 4),
            )
        )
    return rows


def inputs(s):
    from run_rca_g import request, receive
    from tools import rca_validation_xa as xa
    from tools import rca_e_seq_track as tracker
    from rca_validation_fit import _native

    prev = s["artifacts"] / "rca_g_pose_01"
    pairs = s["manual_pairs"]
    if pairs != [(12, 19), (13, 20), (14, 21), (15, 22)]:
        raise ValueError("Need original review order")
    request(s, "review_template", [3])
    anchor = receive(s["stream"], 240 * 240, np.uint8, (240, 240))

    def frame(i, k):
        with Image.open(prev / f"pair_{i}_s{k}.png") as img:
            if img.size != (240, 240) or img.mode != "L" or img.info:
                raise ValueError("Bad preview")
            return np.asarray(img)

    images = [[frame(i, k) for i in range(len(pairs))] for k in (2, 3)]
    images[1].append(anchor)
    predictions = xa.infer(s["artifacts"], [np.asarray(row) for row in images])
    obs = {p: [] for p in pairs}
    for scores, ref in zip(predictions, (2, 4), strict=True):
        template = xa._direct(scores[ref])
        if (
            not template["stable"]
            or len(template["lines"]) != 1
            or xa._support(template) < 0.95
        ):
            raise ValueError("Failed to reproduce templates")
        for i, p in enumerate(pairs):
            if i == ref:
                row = dict(ok=True, lines=template["lines"])
            else:
                row = tracker._one(
                    template["lines"], tracker._ridge(scores[ref]), scores[i]
                )
            native = _native(row)
            if not native:
                raise ValueError("Tracking changed")
            obs[p].append(native)
    s.update(manual_obs=obs)
    print("Reproduced XA tracks", len(obs), flush=True)


def run(s, cmd):
    if cmd == "controls":
        controls(s)
    elif cmd == "review_inputs":
        inputs(s)
    elif cmd == "reproject":
        import rca_g_manual_projection as projection

        importlib.reload(projection).evaluate(s)

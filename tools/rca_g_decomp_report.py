"""Render the G motion decomposition and held-out check from local results only."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


MODELS = (
    "fixed",
    "rigid",
    "phase",
    "local",
    "joint",
    "old",
    "rigid_phase",
    "rigid_local",
    "phase_local",
)
COMPONENTS = ("rigid", "phase", "local")
COUNTS = (27, 36)


def number(value, *, optional=False):
    if value is None and optional:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
    ):
        raise ValueError("Missing or nonfinite observation")
    return float(value)


def trace(line):
    a = np.asarray(line, dtype=float)
    if a.shape != (193, 2) or not np.isfinite(a).all():
        raise ValueError("Expected a 193-point 2D projection")
    return a.round(4).tolist()


def verify_images(root):
    source = root / "rca_g_coupled_01" / "images"
    for j, count in enumerate(COUNTS):
        for t in range(1, count + 1):
            path = source / f"s{j + 2}_{t}.png"
            if not path.resolve().is_relative_to(source.resolve()):
                raise ValueError("Image outside XA preview folder")
            with Image.open(path) as im:
                if im.format != "PNG" or im.size != (240, 240):
                    raise ValueError("Expected the original 240 x 240 XA previews")
                im.verify()


def check_steps(steps, reference):
    """Reject a changed path, mixed frame quality flags and fabricated weak-frame lines."""
    if len(steps) != 36 or len(reference) != 36:
        raise ValueError("Expected 36 paired steps")
    result = []
    seen = {}
    for row, previous in zip(steps, reference, strict=True):
        pair = row["pair"]
        if pair != previous["pair"] or len(pair) != 2:
            raise ValueError("Pair differs from the archived DTW path")
        obs = [trace(a) if a is not None else None for a in row["obs"]]
        for j, (frame, line) in enumerate(zip(pair, obs, strict=True)):
            if not isinstance(frame, int) or not 1 <= frame <= COUNTS[j]:
                raise ValueError("Invalid acquired frame number")
            if seen.setdefault((j, frame), line) != line:
                raise ValueError("Reused exposure has different XA observations")
            if (line is None) != (previous["values"][j]["px"] is None):
                raise ValueError("XA quality mask differs from previous check")
        models = {}
        for name in MODELS:
            raw = row["models"][name]
            p = [trace(a) for a in raw["p"]]
            px = [number(value, optional=True) for value in raw["px"]]
            if len(p) != 2 or len(px) != 2:
                raise ValueError("Both views required")
            for line, value in zip(obs, px, strict=True):
                if (line is None) != (value is None) or (
                    value is not None and value < 0
                ):
                    raise ValueError("Invalid score on an XA exposure")
            if name == "old":
                for value, target in zip(px, previous["values"], strict=True):
                    if value is not None and abs(value - target["px"]) > 0.001:
                        raise ValueError("Different archived projection scores")
            models[name] = dict(
                p=p,
                px=px,
                **{
                    k: number(raw[k], optional=True)
                    for k in ("phase", "shift", "angle", "local", "jump")
                },
            )
        impacts = []
        for j, line in enumerate(obs):
            raw = row.get("contribution" + str(j + 2))
            if line is None:
                if raw:
                    raise ValueError("No decomposition possible on a weak exposure")
                impacts.append(None)
                continue
            part = {key: number(raw[key]) for key in COMPONENTS}
            decrease = models["fixed"]["px"][j] - models["joint"]["px"][j]
            if abs(sum(part.values()) - decrease) > 0.01:
                raise ValueError("Inconsistent step decomposition")
            impacts.append(part)
        result.append(dict(pair=pair, obs=obs, models=models, impacts=impacts))
    if len(seen) != sum(COUNTS) or result[14]["pair"] != [10, 15]:
        raise ValueError("Incomplete playback coverage or wrong reference pair")
    good = [
        sum(v == j and q is not None for (v, _), q in seen.items()) for j in range(2)
    ]
    if (
        good != [10, 17]
        or sum(all(s is not None for s in r["obs"]) for r in result) != 14
    ):
        raise ValueError("This interpretation requires the reviewed G exposure set")
    return result


def check_aggregates(steps, summary):
    checked = {}
    for name in MODELS:
        records = [{}, {}]
        dual = []
        for step in steps:
            px = step["models"][name]["px"]
            for j, v in enumerate(px):
                if v is not None:
                    records[j].setdefault(step["pair"][j], []).append(v)
            if None not in px:
                dual.append(np.mean(px))
        views = [
            [np.mean(values) for values in by_frame.values()] for by_frame in records
        ]
        all_px = views[0] + views[1]
        expected = dict(
            mean=np.mean(all_px),
            s2=np.mean(views[0]),
            s3=np.mean(views[1]),
            p95=np.percentile(all_px, 95),
            dual=np.mean(dual),
        )
        checked[name] = {k: number(summary[name][k]) for k in expected}
        checked[name]["ok"] = summary[name].get("success") is not False
        for k, value in expected.items():
            if abs(checked[name][k] - value) > 0.015:
                raise ValueError(f"{name} exposure aggregation differs for {k}")
        jumps = [
            s["models"][name]["jump"]
            for s in steps
            if s["models"][name]["jump"] is not None
        ]
        top = number(summary[name]["max_jump"], optional=True)
        if jumps and (top is None or abs(max(jumps) - top) > 0.015):
            raise ValueError(f"{name} jump aggregation differs")
        checked[name]["max_jump"] = top
    return checked


def payload(raw, validation, reference):
    steps = check_steps(raw["steps"], reference)
    summary = check_aggregates(steps, raw["summary"])
    gains = {k: number(raw["contributions"][k]) for k in COMPONENTS}
    if (
        abs(sum(gains.values()) - summary["fixed"]["mean"] + summary["joint"]["mean"])
        > 0.025
    ):
        raise ValueError("Attributions do not add up to the observed fitted decrease")
    held = {}
    for name in MODELS:
        if name == "old":
            continue
        r = validation["models"][name]
        if r["n_targets"] != 8 or r["n_forks"] != 16:
            raise ValueError("Wrong held-out set")
        held[name] = {
            key: number(r[key])
            for key in ("source_mean_px", "target_mean_px", "fork_mean_px")
        }
        held[name]["ok"] = r.get("n_targets_converged", 8) == 8
    return dict(
        steps=steps,
        summary=summary,
        contributions=gains,
        validation=held,
        order=MODELS,
    )


def render(data):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if template.count("__DECOMP__") != 1:
        raise ValueError("Report template must contain one payload slot")
    return template.replace(
        "__DECOMP__",
        json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", r"\u003c"),
    )


def synthetic_report(raw):
    """Only 3D error against analytic truth. Never mix mm into the patient score table."""
    result = {}
    for scenario in ("rigid", "phase", "local", "mixed", "mixed_async"):
        tests = raw["scenarios"][scenario]["models"]
        result[scenario] = {
            name: dict(
                rms=number(tests[name]["rms_mm"]), ok=bool(tests[name]["success"])
            )
            for name in MODELS[:5]
        }
    return dict(
        angle=number(raw["camera_angle_deg"]),
        frames=int(raw["frames_per_scenario"]),
        scenarios=result,
    )


def sensitivity_report(raw, data):
    scales = {}
    for scale in ("1", "2", "4"):
        block = raw["scales"][scale]
        values = {}
        for name in ("joint", "rigid_phase", "rigid"):
            held = block["validation"][name]
            if (held["n_targets"], held["n_forks"]) != (8, 16):
                raise ValueError("Unexpected sensitivity fold sizes")
            trial = {
                key: number(held[key])
                for key in ("source_mean_px", "target_mean_px", "fork_mean_px")
            }
            if scale == "1":
                for key, value in trial.items():
                    if abs(value - data["validation"][name][key]) > 0.01:
                        raise ValueError("Baseline and sensitivity scores disagree")
            trial["held_ok"] = held["n_targets_converged"] == 8
            for key in ("mixed", "mixed_async"):
                r = block["synthetic"][key][name]
                trial[key] = dict(
                    rms=number(r["rms_mm"]),
                    ok=bool(r["success"]),
                    at_bound=int(r["steps_at_bound"]),
                )
            values[name] = trial
        scales[scale] = values
    return scales


def build(root):
    root = Path(root).resolve()
    out = root / "rca_g_decomp_01"
    old = root / "rca_g_coupled_01"
    reference = json.loads((old / "sequence.json").read_bytes())["steps"]
    verify_images(root)
    data = payload(
        json.loads((out / "results.json").read_bytes()),
        json.loads((out / "validation.json").read_bytes()),
        reference,
    )
    synthetic = out / "synthetic.json"
    if synthetic.is_file():
        data["synthetic"] = synthetic_report(json.loads(synthetic.read_bytes()))
    data["scales"] = sensitivity_report(
        json.loads((out / "sensitivity.json").read_bytes()), data
    )
    page = out / "index.html"
    page.write_text(render(data), encoding="utf8")
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "artifacts",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    print(build(parser.parse_args().artifacts))

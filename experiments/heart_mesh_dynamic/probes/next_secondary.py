"""Second-case transfer check on a separately traced four-frame RCA window."""

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.graph import route_through_array

from ctdr_pipeline.heart_mesh_motion import exposure as ex
from ctdr_pipeline.heart_mesh_motion import fixed_vessel as fv
from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json

from .next_calibrate import read, stage
from .next_primary import compare


def extract(prob, guide):
    a = prob.astype(float) / 255.0
    width = ndi.distance_transform_edt(a > 0.47)
    cost = 1 + 15 * (1 - a) ** 2 + 9 / np.maximum(width, 1) ** 2
    y, x = np.indices(a.shape)
    seeds = []
    for u, v in guide:
        delta = (x - u) ** 2 + (y - v) ** 2
        score = width - 0.05 * delta
        j = np.unravel_index(np.argmax(score), a.shape)
        if a[j] < 0.24:
            raise ValueError("Unsupported guide")
        seeds.append(j)
    path = [seeds[0]]
    for begin, end in zip(seeds, seeds[1:]):
        seg, _ = route_through_array(cost, begin, end)
        path += seg[1:]
    if len(set(path)) != len(path):
        raise ValueError("Reversed path")
    points = np.array(path)
    support = a[tuple(points.T)]
    xy = points[:, ::-1]
    return (
        xy,
        ndi.gaussian_filter1d(xy.astype(float), 2, axis=0, mode="nearest"),
        float(np.mean(support > 0.47)),
    )


def run(inputs, calib, guide, out):
    meta = stage(inputs)
    s = stage(calib)
    hints = read(guide)
    camera = [CameraData(**s["views"][str(n)]["camera"]) for n in (2, 3)]
    coords = {}
    display = {}
    with np.load(inputs / "scans.npz") as scans:
        for n in (2, 3):
            p = scans[f"prob{n}"]
            raw = scans[f"image{n}"]
            group = {}
            for label, points in hints["views"][str(n)].items():
                i = int(label)
                off = s["views"][str(n)]["shifts"][i]
                if off is None:
                    raise ValueError("Uncertain shift")
                row = extract(p[i], (np.array(points) + 0.5) * 512 / hints["size"] - 0.5)
                group[i] = [fv.pixels(x - off["offset"], True) for x in row[:2]]
                display[f"image{n}_{i}"] = raw[i]
                display[f"trace{n}_{i}"] = row[0]
                display[f"support{n}_{i}"] = row[2]
            coords[n] = group
    scores = {}
    for lag in [-2, -1, 0]:
        frames = [[i, i + lag] for i in sorted(coords[2])]
        raw, curves = [
            [[coords[k][i][j] for k, i in zip([2, 3], pair)] for pair in frames] for j in [0, 1]
        ]
        xy = ex.refit(camera, curves, np.zeros((len(raw), 3)))[1]
        m, cache = compare(camera, curves, raw, xy)
        print(
            "lag",
            lag,
            m["zero"]["mean_px"],
            m["drift"]["mean_px"],
            m["hold"]["means"],
            m["drift_mm"],
            flush=True,
        )
        scores[lag] = dict(pairs=frames, **m)
        for name, x in cache.items():
            display[f"path_{lag}_{name}"] = x["paths"]
            display[f"projection_{lag}_{name}"] = np.array(
                [
                    [
                        fv.pixels(uv, True) + s["views"][str(n)]["shifts"][i]["offset"]
                        for uv, i, n in zip(frame, pair, [2, 3])
                    ]
                    for pair, frame in zip(frames, x["projection"])
                ]
            )
    stage(inputs)
    stage(calib)
    out = reserve_output([inputs, calib, guide], out)
    np.savez_compressed(out / "comparison.npz", **display)
    write_json(
        out / "report.json",
        dict(
            phase_windows=scores,
            guide_sha=sha256(guide),
            camera_hash=sha256(calib / "report.json"),
            training_free_from_case_a_pixels=True,
            conditional_correspondence=True,
            clinical_use=False,
            scope="Four analyst-guided traces vs six. Three offsets on the same S2 window. No provision for choosing by test outcomes.",
            patient_id_equal=meta["patient_id_equal"],
            verified_linkage=False,
            patient_true_3d_tre_mm=None,
            support={k: v for k, v in display.items() if k.startswith("support")},
        ),
    )
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("inputs", "calib", "guide", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.inputs, a.calib, a.guide, a.output)

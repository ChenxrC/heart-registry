"""Build an offline two-view inspection of the 14.750 screenshot from existing results."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from rca_g_step15 import ARROWS, PAIR, arrow_band, summary, fit


def movement(a, b):
    """Symmetric line change on the common visible window, not a material point speed."""
    lines = [fit.proj.native(np.array(k)) for k in (a, b)]
    return 0.5 * (fit.score(*lines)["mean"] + fit.score(*lines[::-1])["mean"])


def background(images, maps):
    """Robust short-range image control, excluding a neighbourhood of vessel response."""
    a, b = images
    mask = (np.maximum(*maps) > 0.18).astype("uint8")
    mask = (1 - cv2.dilate(mask, np.ones((15, 15), np.uint8))) * 255
    mask[:10] = mask[-10:] = 0
    mask[:, :10] = mask[:, -10:] = 0
    features = cv2.goodFeaturesToTrack(a, 300, 0.005, 7, mask=mask)
    if features is None:
        raise ValueError("No control texture")
    options = dict(winSize=(13, 13), maxLevel=2)
    p, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, features, None, **options)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, p, None, **options)
    keep = ok.ravel().astype(bool) & valid.ravel().astype(bool)
    keep &= np.linalg.norm((back - features)[:, 0], axis=1) < 0.75
    ix = np.clip(np.rint(p[:, 0]).astype(int), 0, 239)
    keep &= mask[ix[:, 1], ix[:, 0]] != 0
    if keep.sum() < 15:
        raise ValueError("Insufficient background tracks")
    lengths = np.linalg.norm((p - features)[keep, 0], axis=1) * 388 / 240
    return dict(n=int(keep.sum()), median=float(np.median(lengths)))


def record(root):
    folder = root / "rca_g_step15_01"
    checks = json.loads((folder / "checks.json").read_bytes())
    seq = json.loads((root / "rca_g_coupled_01/sequence.json").read_bytes())
    original = root / "rca_g_coupled_01"
    text = (original / "all.html").read_text(encoding="utf8")
    marker = '<script type="application/json" id="data">'
    lib = json.JSONDecoder().raw_decode(text, text.index(marker) + len(marker))[0]
    data = checks["steps"]
    runs = checks["experiments"]
    assert tuple(data["14.75"]["pair"]) == PAIR
    assert lib["path"][14] == list(PAIR)
    for k, r in data.items():
        if k == "14.75":
            continue
        step = seq["steps"][int(k) - 1]
        np.testing.assert_allclose(
            [v["mean"] for v in r["views"]],
            [v["px"] for v in step["values"]],
            atol=0.001,
        )
    rows = [lib["views"][v][t - 1] for v, t in zip(("2", "3"), PAIR)]
    scores = {}
    with np.load(root / "rca_g_cine_01/segments/segments.npz") as seg:
        for k in [2, 3]:
            for t in {r["pair"][k - 2] for r in data.values()}:
                scores[k, t] = seg[f"s{k}_f{t}_score"]
    # Single-side estimates both project the same single estimated 3D trunk into the two cameras.
    for i, entry in enumerate(rows):
        shape = lib["shapes"][entry["model"]]
        views = []
        for j, r in enumerate(rows):
            v = j + 2
            obs = fit.proj.native(np.array(r["obs"]))
            region = arrow_band(np.array(data["14.75"]["views"][j]["line"]), ARROWS[j])
            z = summary(
                fit.proj.native(np.array(shape[str(v)])),
                obs,
                region,
                scores[v, PAIR[j]],
            )
            np.testing.assert_allclose(
                z["mean"], r["bank_px"][entry["model"]], atol=0.01
            )
            views.append(z)
        runs["single" + str(i + 2)] = dict(views=views, pair=PAIR)
    motion = []
    for t in (13, 14, 15, 16):
        q, h = [data[str(i)]["views"][1] for i in (t, t + 1)]

        def read(i):
            with Image.open(original / "images" / f"s3_{i}.png") as im:
                return np.asarray(im.convert("L"))

        motion.append(
            dict(
                frame=t,
                xa=movement(q["xa"], h["xa"]),
                model=movement(q["line"], h["line"]),
                background=background(
                    [read(t), read(t + 1)], [scores[3, t], scores[3, t + 1]]
                ),
            )
        )
    choice = lib["choice"][9][14]
    by_view = [q["bank_signal"][choice] for q in rows]
    np.testing.assert_allclose(np.mean(by_view), lib["score"][9][14], atol=0.0001)
    checks.update(
        motion=motion,
        score=by_view,
        options=[lib["score"][i - 1][14] for i in [9, 10, 11]],
        library_size=seq["bank"],
        unforced=[r[0] for r in seq["free"] if r[1] == 15],
        best_by_s3=[min(lib["views"]["3"][n - 1]["bank_px"]) for n in [13, 14, 15, 16]],
    )
    evidence = {
        k: checks[k]
        for k in [
            "motion",
            "score",
            "options",
            "library_size",
            "unforced",
            "best_by_s3",
        ]
    }
    print(json.dumps(evidence, ensure_ascii=False, indent=1))
    (folder / "control.json").write_text(
        json.dumps(evidence, allow_nan=False, indent=2), encoding="utf8"
    )
    return checks


def build(root):
    out = root / "rca_g_step15_01"
    data = record(root)
    data["geometry"] = json.loads((out / "geometry.json").read_bytes())
    text = (
        Path(__file__).with_name("rca_g_step15_report.html").read_text(encoding="utf8")
    )
    assert text.count("__PAYLOAD__") == 1
    text = text.replace(
        "__PAYLOAD__",
        json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )
    (out / "index.html").write_text(text, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "artifacts",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
        nargs="?",
    )
    build(parser.parse_args().artifacts.resolve())

"""G two-view XA for cine fitting. Only writes to the specified local output.

Each trace depends only on its own score map and a fixed view-specific template.
No temporal smoothing, CTA, landmarks or projection fit enter the algorithm.
The template choices were made after visual review of this case, including
earlier review overlays. They are not an independent prospective test.
All coordinates are xy pixel centres in the de-identified 240 x 240 previews.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import _medial_graph, _smooth
from tools import rca_e_seq_track as tracker, rca_validation_xa as xa

GRID = np.linspace(0, 1, 193)
ANCHORS = {2: 11, 3: 25}


def _extend(line, score):
    # The automatic S3 template stops before the substantial distal bend.
    # From that junction select the least-cost supported continuation to a
    # transverse gate. This view-specific choice has no 3-D homology claim.
    graph, _ = _medial_graph(nd.binary_closing(score >= 0.30, np.ones((3, 3))), score)
    end = tuple(np.rint(line[-1]).astype(int))
    costs, routes = nx.single_source_dijkstra(graph, end, cutoff=110, weight="weight")
    options = [p for p in routes if p[0] == end[0] + 34 and abs(p[1] - end[1]) < 25]
    if not options:
        raise ValueError("No supported S3 extension")
    path = routes[min(options, key=costs.get)]
    return _smooth(np.vstack([line, path[1:]]))


def _template(scores, v):
    ref = scores[ANCHORS[v]]
    row = xa._direct(ref)
    if not row["stable"] or len(row["lines"]) != 1 or xa._support(row) < 0.95:
        raise ValueError(f"S{v} template unavailable")
    q = row["lines"][0]
    if v == 3:
        q = _extend(q, ref)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if arc[-1] < 250 or np.mean(tracker._sample(ref, q) >= 0.30) < 0.95:
        raise ValueError("Unusable template")
    return q, arc / arc[-1], tracker._ridge(ref)


def _trace(template, score, anchor):
    """Keep a common sampling grid and the visible run separately.

    full has fixed indices on the template arc. Its unsupported tails are
    predictions only. valid denotes actual threshold support on that grid.
    line has 193 samples across the longest visible run, including small dips
    in confidence; isolated gaps are charged to coverage. Always test ok first.
    """
    q, arc, ridge = template
    if anchor:
        p = q
        result = dict(
            ok=True,
            cycle_px=None,
            support=float(np.mean(tracker._sample(score, q) >= 0.30)),
        )
    else:
        p = tracker._register([q], tracker._ridge(score))[0]
        result = tracker._one([q], ridge, score)
    _, sl = tracker._visible(p, score)
    full = np.column_stack([np.interp(GRID, arc, col) for col in p.T])
    mask = score >= 0.30
    width = tracker._sample(nd.distance_transform_edt(mask), full)
    if sl.stop:
        lo, hi = float(arc[sl.start]), float(arc[sl.stop - 1])
    else:
        lo, hi = 1.0, 0.0
    visible = (GRID >= lo) & (GRID <= hi)
    valid = visible & (tracker._sample(score, full) >= 0.30)
    # Penalize late washout or thin collaterals even if the cycle closes.
    wide = float(np.mean(width >= 2.0))
    cycle = result["cycle_px"]
    ok = bool(
        result["ok"]
        and valid.mean() >= 0.72
        and wide >= 0.64
        and (anchor or cycle <= 3.5)
    )
    t = np.linspace(lo, hi, len(GRID))
    line = np.column_stack([np.interp(t, arc, col) for col in p.T])
    qc = dict(
        ok=ok,
        anchor=anchor,
        cycle_px=cycle,
        coverage=float(valid.mean()),
        broad_fraction=wide,
        support=result["support"],
        lo=lo,
        hi=hi,
    )
    return dict(
        line=line,
        t=t,
        full=full,
        lo=lo,
        hi=hi,
        valid=valid,
        ok=ok,
        score=score,
        mask=mask,
        qc=qc,
    )


def _diagnostics(rows, frames, out):
    """Adjacent-frame diagnostics only. Never feed these back into path fitting."""
    report = {}
    for v, seq in rows.items():
        accepted = [f for f in sorted(seq) if seq[f]["ok"]]
        intervals = []
        for f in accepted:
            if f - 1 not in seq or not seq[f - 1]["ok"]:
                continue
            a, b = seq[f - 1], seq[f]
            keep = a["valid"] & b["valid"]
            if keep.sum() < 12:
                continue
            # Compare local displacement with a broader, confidence-weighted
            # neighbourhood along the same vessel. Do not bridge invisible ends.
            delta = b["full"] - a["full"]
            weighted = nd.gaussian_filter1d(delta * keep[:, None], 5, axis=0)
            smooth = weighted / np.maximum(
                nd.gaussian_filter1d(keep.astype(float), 5)[:, None], 1.0e-8
            )
            residual = np.linalg.norm((delta - smooth)[keep], axis=1)
            intervals.append(
                dict(
                    frames=[f - 1, f],
                    common_samples=int(keep.sum()),
                    displacement_median=float(
                        np.median(np.linalg.norm(delta[keep], axis=1))
                    ),
                    local_residual_p95=float(np.percentile(residual, 95)),
                    local_residual_max=float(residual.max()),
                )
            )
        report[v] = dict(
            template=ANCHORS[v], accepted=accepted, total=len(seq), adjacent=intervals
        )
        if not accepted:
            continue
        # Compact contact sheet for checking crossings and the last visible fork.
        montage = Image.new(
            "RGB", (4 * 240, 240 * ((len(accepted) + 3) // 4)), "#0c1421"
        )
        for i, f in enumerate(accepted):
            row = seq[f]
            tile = Image.fromarray(frames[v][f]).convert("RGB")
            dr = ImageDraw.Draw(tile)
            pts = row["full"]
            valid = row["valid"]
            for j in range(1, len(GRID)):
                if GRID[j - 1] < row["lo"] or GRID[j] > row["hi"]:
                    continue
                colour = "#4affa9" if valid[j] and valid[j - 1] else "#ffc142"
                dr.line([tuple(pts[j - 1]), tuple(pts[j])], fill=colour)
            dr.rectangle((0, 0, 83, 15), fill="#0c1421")
            label = f"S{v} F{f} {row['qc']['coverage']:.0%}"
            dr.text((3, 1), label, fill="#6cebd3" if f == ANCHORS[v] else "#fff")
            montage.paste(tile, (240 * (i % 4), 240 * (i // 4)))
        montage.save(out / f"tracks_s{v}.png")
    (out / "tracking.json").write_text(
        json.dumps(report, allow_nan=False, indent=2), encoding="utf8"
    )


def _extract(scores, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    arrays = {}
    for v, frames in scores.items():
        template = _template(frames, v)
        rows[v] = {}
        for f, score in frames.items():
            row = _trace(template, score, f == ANCHORS[v])
            rows[v][f] = row
            for key, value in row.items():
                if key != "qc":
                    arrays[f"s{v}_f{f}_{key}"] = value
    report = {v: {f: row["qc"] for f, row in d.items()} for v, d in rows.items()}
    (out / "qc.json").write_text(
        json.dumps(report, allow_nan=False, indent=2), encoding="utf8"
    )
    tmp = out / "segments.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out / "segments.npz")
    return rows


def _images(artifacts, out, extra):
    frames = {2: {}, 3: {}}
    full = out.parent / "input/xa.npz"
    if full.is_file():
        with np.load(full, allow_pickle=False) as pack:
            for v, n in ((2, 27), (3, 36)):
                seq = pack[f"s{v}"]
                if seq.shape != (n, 240, 240) or seq.dtype != np.uint8:
                    raise ValueError("Invalid XA input")
                frames[v].update(enumerate(seq, 1))
    sources = extra or {}
    for v, start in ((2, 12), (3, 19)):
        for i in range(4):
            with Image.open(artifacts / "rca_g_pose_01" / f"pair_{i}_s{v}.png") as im:
                img = np.asarray(im)
            if not np.array_equal(frames[v].setdefault(start + i, img), img):
                raise ValueError("G review frames changed")
        for f, img in sources.get(v, {}).items():
            if f < 1 or not np.array_equal(frames[v].setdefault(f, img), img):
                raise ValueError("Inconsistent extra frames")
        if ANCHORS[v] not in frames[v]:
            raise ValueError(
                "Provide full input/xa.npz or both anchor frames via extra"
            )
    return frames


def segment(artifacts: Path, out: Path, *, extra=None):
    """Return data[view][one_based_frame]. Invalid rows must not be used.

    Full sequences are read from out.parent / 'input/xa.npz' when present.
    Alternatively extra maps view to {one-based frame: uint8[240,240]}, and
    must include both references if the full stacks are absent.
    """
    frames = _images(artifacts, out, extra)
    preds = xa.infer(
        artifacts, [np.stack(list(seq.values())) for seq in frames.values()]
    )
    scores = {
        v: dict(zip(frames[v], pred, strict=True))
        for v, pred in zip(frames, preds, strict=True)
    }
    rows = _extract(scores, out)
    _diagnostics(rows, frames, out)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = segment(args.artifacts, args.out)
    for view, records in data.items():
        print(view, [k for k, x in records.items() if x["ok"]])

"""Independent E XA candidate extraction in RAM for the two complete cines.

Pixel centres are in the cropped 240 x 240 grid. Keep all returned records
in memory. Threshold agreement measures repeatability within one frame only.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import ndimage as nd

from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import _len, _medial_graph, _smooth
from tools.rca_e_xa_arms import _arms, _vote
from tools.rca_e_xa_paths import _stats, _trace

COUNTS = (27, 32)
SIZE = 240
SHAPE = (sum(COUNTS), SIZE, SIZE)
THRESHOLDS = (0.30, 0.24, 0.38)


def _check_views(views, dtype):
    if len(views) != 2 or any(
        not isinstance(a, np.ndarray) or a.dtype != dtype or a.shape != (n, SIZE, SIZE)
        for n, a in zip(COUNTS, views)
    ):
        raise ValueError("Expected E S4/S5 crops in acquisition order")


def _worker(artifacts):
    """Run both CPU models once for the batch. Read/write raw pixels via pipes."""
    for stream in (sys.stdin, sys.stdout):
        if not stat.S_ISFIFO(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Both worker streams must be pipes")
    model = artifacts.parent / "third_party/DeepSA"
    frozen = json.loads((artifacts / "rca_curves_01/checkpoint.json").read_bytes())[
        "inputs"
    ]
    for name in ("models.py", "ckpt/xcad_4afe3.ckpt", "ckpt/fscad_36249.ckpt"):
        if (
            hashlib.sha256((model / name).read_bytes()).hexdigest()
            != frozen[Path(name).name]
        ):
            raise ValueError("Changed DeepSA input")
    from experiments.heart_mesh_dynamic.probes.shade_rca_curves import segment

    data = sys.stdin.buffer.read(int(np.prod(SHAPE)) + 1)
    frames = np.frombuffer(data, np.uint8).reshape(SHAPE)
    entries = [dict(image=a) for a in frames]
    segment({"E": entries}, model)
    scores = np.asarray([v["score"] for v in entries], dtype="<f4")
    if scores.shape != SHAPE:
        raise ValueError("Unexpected model output")
    sys.stdout.buffer.write(scores.tobytes())


def probabilities(artifacts, frames):
    """Return one float32 stack per view, without serializing arrays to disk."""
    _check_views(frames, np.uint8)
    worker = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tools.rca_e_seq_paths",
            "--pipe",
            str(Path(artifacts).resolve()),
        ],
        cwd=Path(__file__).resolve().parents[1],
        input=b"".join(a.tobytes() for a in frames),
        capture_output=True,
        check=True,
        timeout=900,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"},
    )
    scores = np.frombuffer(worker.stdout, "<f4").reshape(SHAPE)
    return list(np.split(scores, [COUNTS[0]]))


def _disjoint_rim(score, threshold):
    """Recover separate S5 limbs only when both independently reach the left crop.

    The standard trace needs a connected graph before it can remove the rim.
    When it is already disconnected, follow each prominent takeoff to a real
    crop exit. Never bridge the components or use the discarded rim as an arm.
    """
    mask = nd.binary_closing(np.pad(score >= threshold, 1), structure=np.ones((3, 3)))[
        1:-1, 1:-1
    ]
    holes, _ = nd.label(~mask)
    mask |= (~mask) & (np.bincount(holes.ravel())[holes] < 22)
    graph, radius = _medial_graph(mask, score)
    # Match the left band and the two takeoff width tests used by _trace.
    band = 6
    roots = [[], []]
    for component, nodes in enumerate(nx.connected_components(graph)):
        exits = sorted(
            p for p in nodes if p[0] < band and radius[p[::-1]] > 1 and mask[p[1], 0]
        )
        if not exits:
            continue
        _, paths = nx.multi_source_dijkstra(graph, exits, weight="weight")
        for p in sorted(nodes):
            if graph.degree(p) < 3 or radius[p[::-1]] < 2.5:
                continue
            half = int(p[1] >= score.shape[0] / 2)
            path = np.asarray(paths[p][::-1])
            line = path[: np.flatnonzero(path[:, 0] < band)[0]]
            if len(line) < 15 or _len(line) < 30:
                continue
            arc = np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))
            first = line[1:][(arc >= 23) & (arc <= 27)]
            if not np.any((first[:, 0] <= p[0] - 17) & (abs(first[:, 1] - p[1]) < 14)):
                continue
            yx = line[1:][(arc >= 3) & (arc <= 27)][:, ::-1]
            if np.mean(radius[tuple(yx.T)]) < (3.5, 3.2)[half]:
                continue
            roots[half].append((p, component, line))
    if not all(roots) or any(len({item[1] for item in group}) != 1 for group in roots):
        raise ValueError("Missing or ambiguous independent crop exits")
    (_, a, top), (_, b, bottom) = [
        max(group, key=lambda item: item[0]) for group in roots
    ]
    if a == b or top[-1, 1] >= bottom[-1, 1]:
        raise ValueError("Unsupported split topology")
    lines = [_smooth(top), _smooth(bottom[::-1])]
    for line in lines:
        support = nd.map_coordinates(score, line[:, ::-1].T, order=1)
        if _len(line) < 30 or np.mean(support >= threshold) < 0.95:
            raise ValueError("Unsupported split trace")
    return lines


def _candidate(score, threshold, count):
    try:
        lines = _trace(score, threshold)
    except nx.NetworkXNoPath:
        if count != 2:
            raise
        lines = _disjoint_rim(score, threshold)
    if len(lines) != count:
        raise ValueError("Ambiguous crop topology")
    try:
        forks = _arms(score, threshold, lines)
    except (ValueError, nx.NetworkXException):
        # An ambiguous arm must not remove a supported trunk.
        forks = []
    return lines, forks


def _frame(score, count):
    result = dict(lines=[], forks=[], score=score, stable=False)
    if score.max() < THRESHOLDS[0]:
        return result
    variants = []
    for threshold in THRESHOLDS:
        try:
            lines, arms = _candidate(score, threshold, count)
        except (ValueError, nx.NetworkXException):
            if threshold == THRESHOLDS[0]:
                return result
            continue
        if threshold == THRESHOLDS[0]:
            result.update(lines=lines, forks=arms)
        else:
            variants.append((lines, arms))
    _vote(result["forks"], [arms for _, arms in variants])
    if len(variants) == 2:
        stats = _stats(result["lines"], [lines for lines, _ in variants])
        # Research gates in preview pixels, for every visible segment. Reject
        # major changes of endpoint even if they affect <5% of the arc.
        result["stable"] = all(
            s["max_sensitivity_p95_px"] <= 4 and max(s["end_sensitivity_px"]) <= 12
            for s in stats
        )
    return result


def extract(scores):
    """Retain all frame slots and scores. A missing trace yields empty lists."""
    _check_views(scores, np.float32)
    if any(not np.isfinite(a).all() or a.min() < 0 or a.max() > 1 for a in scores):
        raise ValueError("Invalid probability map")
    return [[_frame(score, i + 1) for score in cine] for i, cine in enumerate(scores)]


def infer(artifacts, frames):
    """Return [S4, S5], each a list of dicts with lines, forks, score, stable.

    An unstable trace can serve as an exploratory candidate. For an internal
    takeoff prefer stable frames, votes == 3 and terminal == False. No CT,
    neighbouring frames, paired views or manual landmarks enter this estimator.
    """
    return extract(probabilities(artifacts, frames))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--pipe":
        raise SystemExit("Use infer() with in-memory E crops")
    _worker(Path(sys.argv[2]))

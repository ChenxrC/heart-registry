"""In-memory visible-trunk candidates for the two reviewed E XA crops.

This is view-specific exploratory tracing. A projected fork can be an overlap,
and neither end is a confirmed counterpart of a CTA endpoint. No CTA data
or camera parameters enter the tracing. Coordinates use 240x240 pixel centres.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def _trace(score, threshold):
    import networkx as nx
    from scipy import ndimage as nd
    from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import _len, _medial_graph, _smooth

    if score.shape != (240, 240) or not np.isfinite(score).all():
        raise ValueError("Expected a finite crop probability map")
    mask = nd.binary_closing(np.pad(score >= threshold, 1), structure=np.ones((3, 3)))[1:-1, 1:-1]
    holes, _ = nd.label(~mask)
    mask |= (~mask) & (np.bincount(holes.ravel())[holes] < 22)
    graph, radius = _medial_graph(mask, score)

    # For these two projections, the visible RCA travels left in the upper
    # half and back to the right in the lower half. Require a sustained thick
    # leftward trace at each proposed junction to reject thin branches.
    def left_radius(node):
        routes = nx.single_source_dijkstra_path(graph, node, cutoff=27, weight="length")
        return max((float(np.mean([radius[y, x] for x, y in line[3:]]))
                    for (x, y), line in routes.items()
                    if x <= node[0]-17 and abs(y-node[1]) < 14 and _len(line) >= 23), default=0.)

    forks = [p for p in graph if graph.degree(p) >= 3 and radius[p[::-1]] >= 2.5]
    top = [p for p in forks if p[1] < mask.shape[0]/2 and left_radius(p) >= 3.5]
    bottom = [p for p in forks if p[1] > mask.shape[0]/2 and left_radius(p) >= 3.2]
    if not top or not bottom:
        raise ValueError("Insufficient prominent junctions")
    a, b = max(top), max(bottom)
    path = np.asarray(nx.shortest_path(graph, a, b, weight="weight"))
    if path[:, 0].min() >= 8:
        pieces = [path]
    else:
        # A nearby branch can form a false bypass where the primary loop
        # traverses the crop boundary. Trace from each end separately, using
        # the boundary as a direction only and discarding the edge band.
        y0 = path[np.argmin(path[:, 0]), 1]
        border = [p for p in nx.node_connected_component(graph, a)
                  if p[0] < 6 and radius[p[::-1]] > 1 and y0 <= p[1] < b[1]]
        if not border:
            raise ValueError("Unsupported crop boundary")
        rim = min(border, key=lambda p: (abs(p[1] - .5*(y0+b[1])), p))

        def cut(start):
            partial = np.asarray(nx.shortest_path(graph, start, rim, weight="weight"))
            return partial[:np.flatnonzero(partial[:, 0] < 6)[0]]

        pieces = [cut(a), cut(b)[::-1]]
        if any(len(p) < 15 for p in pieces) or pieces[0][-1, 1] >= pieces[1][0, 1]:
            raise ValueError("Ambiguous crop exits")
    lines = [_smooth(p) for p in pieces]
    for line in lines:
        prob = nd.map_coordinates(score, line[:, ::-1].T, order=1)
        if _len(line) < 30 or np.mean(prob >= threshold) < .95:
            raise ValueError("Unsupported trace")
    return lines


def _stats(lines, variants):
    from scipy.spatial import cKDTree

    def sample(p):
        t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        q = np.linspace(0., t[-1], 1+int(np.ceil(t[-1]*2)))
        return t[-1], np.column_stack([np.interp(q, t, x) for x in p.T])

    if any(len(x) != len(lines) for x in variants):
        raise ValueError("Crop topology changes with threshold")
    stats = []
    for i, line in enumerate(lines):
        length, a = sample(line)
        distances, endpoints = [], []
        for other in variants:
            _, b = sample(other[i])
            d = np.r_[cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]]
            distances.append(np.percentile(d, 95))
            endpoints.append(np.linalg.norm(a[[0,-1]] - b[[0,-1]], axis=1))
        stats.append(dict(arc_px=float(length), max_sensitivity_p95_px=float(max(distances)),
                          end_sensitivity_px=np.max(endpoints, axis=0).tolist()))
    return stats


def _calculate(artifacts):
    from PIL import Image
    from experiments.heart_mesh_dynamic.probes.shade_rca_curves import segment

    model = artifacts.parent/"third_party/DeepSA"
    frozen = json.loads((artifacts/"rca_curves_01/checkpoint.json").read_bytes())["inputs"]
    for name in ("models.py", "ckpt/xcad_4afe3.ckpt", "ckpt/fscad_36249.ckpt"):
        if hashlib.sha256((model/name).read_bytes()).hexdigest() != frozen[Path(name).name]:
            raise ValueError("Changed DeepSA input")
    views = []
    for name in ("E_S4_F17.png", "E_S5_F20.png"):
        with Image.open(artifacts/"rca_cta_views_01"/name) as image:
            if image.mode != "L" or image.size != (240, 240):
                raise ValueError("Unexpected thumbnail")
            views.append({"image": np.asarray(image)})
    segment({"E": views}, model)
    out = []
    for i, view in enumerate(views):
        base = _trace(view["score"], .30)
        if len(base) != i+1:
            raise ValueError("Unexpected topology for this review")
        stats = _stats(base, [_trace(view["score"], t) for t in (.24, .38)])
        out.append((base, stats))
    return out


def assess(artifacts: Path):
    """CPU worker returns only in-memory arrays and numerical sensitivity."""
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", "-m", "tools.rca_e_xa_paths", "--pipe", str(Path(artifacts).resolve())],
        cwd=repo, capture_output=True, check=True, timeout=180,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"},
    )
    stream = io.BytesIO(result.stdout)
    stats = json.loads(stream.readline())
    traces = [[np.load(stream, allow_pickle=False) for _ in row] for row in stats]
    if stream.read(1) or [len(v) for v in traces] != [1, 2]:
        raise ValueError("Unexpected CPU worker response")
    return traces, stats


def segments(artifacts: Path) -> list[list[np.ndarray]]:
    """Return [[S4 trunk], [S5 proximal, S5 distal]], all ordered proximal to distal."""
    return assess(artifacts)[0]


isolated_segments = segments


def paths(artifacts: Path) -> list[tuple[np.ndarray, str]]:
    """Single longest visible segment per view. Prefer segments() for projection."""
    s4, s5 = segments(artifacts)
    return [
        (s4[0], "S4 可见主干连续，近端有导管重叠，端点与分叉未确认。"),
        (s5[1], "S5 左缘截断，仅返回远端可见段。末端对阈值敏感，不能据此确定同名分叉。"),
    ]


if __name__ == "__main__":
    import stat

    if len(sys.argv) != 3 or sys.argv[1] != "--pipe" or not stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode):
        raise SystemExit("Use segments() from Python, without writing the result to disk")
    estimates = _calculate(Path(sys.argv[2]))
    sys.stdout.buffer.write(json.dumps([v[1] for v in estimates], allow_nan=False).encode() + b"\n")
    for lines, _ in estimates:
        for array in lines:
            np.save(sys.stdout.buffer, array, allow_pickle=False)

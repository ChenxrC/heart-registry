"""Provisional E XA side arms, traced in each crop independently.

All points are in the 240 x 240 XA crop, in pixel-centre (x, y) convention.
A vote measures sensitivity to segmentation threshold, not anatomical
correspondence. Overlaps, catheters and continuations at the ends of a visible
segment can produce candidates. No camera, CTA or cross-view prior is used.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import networkx as nx
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import _medial_graph, _paths, _smooth
from tools.rca_e_xa_paths import _trace


def _arc(line):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]


def _arms(score, threshold, lines):
    """Recover skeleton paths for the smoothed trunks returned by _trace."""
    mask = nd.binary_closing(np.pad(score >= threshold, 1), structure=np.ones((3, 3)))[1:-1, 1:-1]
    holes, _ = nd.label(~mask)
    mask |= (~mask) & (np.bincount(holes.ravel())[holes] < 22)
    graph, radius = _medial_graph(mask, score)
    if len(lines) == 2:
        # Match _trace's two crop exits. Never grow along the discarded rim.
        graph.remove_nodes_from([p for p in graph if p[0] < 6])
    paths = []
    for line in lines:
        a, b = map(tuple, line[[0, -1]].astype(int))
        path = nx.shortest_path(graph, a, b, weight="weight")
        if len(path) != len(line) or not np.allclose(_smooth(path), line):
            raise ValueError("Skeleton and visible trunk disagree")
        paths.append(path)

    arms = []
    trunks = cKDTree(np.concatenate(lines))
    for i, (path, line) in enumerate(zip(paths, lines)):
        # The other segment is never an off-trunk branch of this one.
        other = {p for j, part in enumerate(paths) if j != i for p in part}
        g = nx.restricted_view(graph, other, []) if other else graph
        _, legs = _paths(g, path, radius, score)
        arc = _arc(line)
        indices = {p: k for k, p in enumerate(path)}
        for leg in legs:
            branch = leg["line"]
            root = tuple(branch[0].astype(int))
            if g.degree(root) < 3 or trunks.query(branch)[0].max() < 6:
                continue
            k = indices[root]
            # Keep the attachment point exactly on the reported smooth trunk.
            branch[0] = line[k]
            arms.append(dict(root=branch[0].copy(), line=branch, s=float(arc[k]/arc[-1]),
                             segment=i, votes=1, score=leg["score"],
                             terminal=leg["terminal"] is not None))
    return arms


def _takeoff(arm):
    """Sample the initial course, excluding variable distal extensions."""
    line = arm["line"]
    arc = _arc(line)
    return np.column_stack([np.interp([5., 10., 14.], arc, x) for x in line.T]) - line[0]


def _vote(base, variants):
    """At most one vote from each threshold and one use of any given arm."""
    for others in variants:
        if not base or not others:
            continue
        cost = np.full((len(base), len(others)), 1e6)
        for i, a in enumerate(base):
            for j, b in enumerate(others):
                distance = np.linalg.norm(a["root"] - b["root"])
                if a["segment"] != b["segment"] or distance > 5:
                    continue
                change = np.mean(np.linalg.norm(_takeoff(a) - _takeoff(b), axis=1))
                if change <= 4:
                    cost[i, j] = distance + change
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if cost[i, j] < 1e6:
                base[i]["votes"] += 1
    return base


def _extract(score, count):
    sets = []
    for t in (.30, .24, .38):
        lines = _trace(score, t)
        if len(lines) != count:
            raise ValueError("Unexpected crop topology")
        sets.append(_arms(score, t, lines))
    return _vote(sets[0], sets[1:])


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
    return [_extract(view["score"], i+1) for i, view in enumerate(views)]


def candidates(artifacts: Path) -> list[list[dict]]:
    """Return [S4, S5] candidate lists with .30 roots and 1–3 threshold votes.

    s is the arc fraction within *one* segment, starting at its proximal end.
    S4 uses segment 0. S5 uses 0 (proximal) and 1 (distal), with a crop gap.
    """
    result = subprocess.run(
        [sys.executable, "-B", "-m", "tools.rca_e_xa_arms", "--pipe", str(Path(artifacts).resolve())],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, check=True, timeout=180,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"},
    )
    views = json.loads(result.stdout)
    if len(views) != 2:
        raise ValueError("Unexpected CPU worker response")
    for arms in views:
        for arm in arms:
            arm["line"] = np.asarray(arm["line"], float)
            arm["root"] = arm["line"][0].copy()
    return views


if __name__ == "__main__":
    import stat

    if len(sys.argv) != 3 or sys.argv[1] != "--pipe" or not stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode):
        raise SystemExit("Use candidates() from Python, without writing the result to disk")
    estimates = _calculate(Path(sys.argv[2]))
    for arms in estimates:
        for arm in arms:
            del arm["root"]
            arm["line"] = arm["line"].tolist()
    sys.stdout.buffer.write(json.dumps(estimates, allow_nan=False).encode())

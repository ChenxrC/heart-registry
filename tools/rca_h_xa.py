"""In-memory H XA analysis on deidentified 240px crops.

run() accepts the two development views only. evaluate_view() takes a separate
stack after model freeze, with no access to other views, CTA or predictions.
Only summary is intended for persistence. Paths are xy pixel centres on the
preview grid. The apparent proximal-to-distal order and fork identities are
hypotheses. Crossings, foreshortening and the catheter can all cause errors.
"""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import networkx as nx
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctdr_pipeline.heart_mesh_motion.xa_vessel_paths import (
    _len,
    _medial_graph,
    _paths,
    _smooth,
)
from tools import rca_e_seq_track as track, rca_validation_xa as xa
from tools.rca_e_xa_arms import _vote

# One-based high-contrast representatives chosen in the preceding header screen.
REFERENCES = {1: 14, 2: 19}
THRESHOLDS = (0.30, 0.24, 0.38)


def _graph(score, threshold):
    # Same skeleton convention and small hole treatment as rca_e_xa_paths.
    mask = nd.binary_closing(np.pad(score >= threshold, 1), np.ones((3, 3)))[1:-1, 1:-1]
    labels, _ = nd.label(~mask)
    mask |= (~mask) & (np.bincount(labels.ravel())[labels] < 22)
    return _medial_graph(mask, score)


def _ends(g, radius):
    """Find junctions with a substantial left-going or descending continuation.

    Adapted from the E right-coronary projection heuristic after seeing the two
    development thumbnails. These inequalities cannot establish vessel identity.
    """
    upper, lower = [], []
    for p, degree in g.degree:
        x, y = p
        if (
            degree < 3
            or radius[y, x] < 2.5
            or x < 3
            or not (20 <= y < 110 or 155 < y <= 224)
        ):
            continue
        widths = []
        routes = nx.single_source_dijkstra_path(g, p, cutoff=32, weight="length")
        for (u, v), line in routes.items():
            dx, dy = u - x, v - y
            if y < 110:
                if dx > -16 or not -3 <= dy <= 20:
                    continue
            elif not ((dx <= -17 and -14 < dy <= 4) or (dy <= -20 and abs(dx) < 14)):
                continue
            if _len(line) < 25:
                continue
            section = np.asarray(line[2:])
            rr = radius[section[:, 1], section[:, 0]]
            widths.append(0.65 * rr.mean() + 0.35 * np.percentile(rr, 20))
        if not widths or max(widths) < 2.5:
            continue
        if y < 110:
            upper.append((max(widths) + 0.015 * x + 0.025 * y, p))
        else:
            lower.append((max(widths) + 0.024 * x + 0.014 * y + 0.3 * radius[y, x], p))
    if not upper or not lower:
        return None
    return max(upper)[1], max(lower)[1]


def _distance(a, b):
    pair = np.r_[cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]]
    return float(np.percentile(pair, 95))


def _trace(score, threshold, *, seeds=None, prior=None):
    """Use only a connected medial path on this image, never fill crop exits."""
    if score.max() < threshold or score.std() < 0.001:
        return None
    g, radius = _graph(score, threshold)
    if not g:
        return None
    if seeds is None:
        ends = _ends(g, radius)
        if ends is None:
            return None
        a, b = ends
    else:
        nodes = list(g)
        delta, nearest = cKDTree(nodes).query(seeds)
        if max(delta) > 7:
            return None
        a, b = [nodes[j] for j in nearest]
    try:
        route = nx.shortest_path(g, a, b, weight="weight")
    except nx.NetworkXNoPath:
        return None
    line = _smooth(route)
    if _len(line) < 30 or line.min() < 1 or line.max() > 238:
        return None
    support = float(np.mean(track._sample(score, line) >= threshold))
    wide = float(np.mean(track._sample(radius, line) >= 1.8))
    if support < 0.94 or wide < 0.58:
        return None
    if prior is not None:
        # A slightly cheaper loop bypass can select an entirely different vessel.
        if _distance(line, prior) > 6 or not 0.74 <= _len(line) / _len(prior) <= 1.32:
            return None
    _, legs = _paths(g, route, radius, score)
    tree = cKDTree(line)
    idx = {p: k for k, p in enumerate(route)}
    arms = []
    for leg in legs:
        branch = leg["line"]
        if leg["terminal"] or leg["score"] < 0.52 or tree.query(branch)[0].max() < 6:
            continue
        root = tuple(branch[0].astype(int))
        if g.degree(root) < 3:
            continue
        branch[0] = line[idx[root]]
        arms.append(
            dict(root=branch[0], line=branch, segment=0, votes=1, score=leg["score"])
        )
    return dict(line=line, arms=arms, wide=wide, support=support)


def _consensus(score, *, seeds=None, prior=None):
    base = _trace(score, THRESHOLDS[0], seeds=seeds, prior=prior)
    if base is None:
        return None
    line = base["line"]
    variants = []
    for threshold in THRESHOLDS[1:]:
        row = _trace(score, threshold, seeds=seeds, prior=prior)
        if (
            row is not None
            and _distance(row["line"], line) <= 4
            and np.linalg.norm(row["line"][[0, -1]] - line[[0, -1]], axis=1).max() <= 10
        ):
            variants.append(row["arms"])
    if not variants:
        return None
    # Only keep internal branch takeoffs with three consistent directions.
    arms = _vote(base["arms"], variants)
    chosen = []
    for arm in sorted(arms, key=lambda x: -x["score"]):
        if arm["votes"] == 3 and all(
            np.linalg.norm(q - arm["root"]) > 6 for q in chosen
        ):
            chosen.append(arm["root"])
    order = cKDTree(line)
    base["forks"] = np.array(
        sorted(chosen, key=lambda q: order.query(q)[1]), float
    ).reshape(-1, 2)
    base["stable"] = len(variants) == 2
    return base


def _check_inputs(stack, frame, seeds):
    if (
        not isinstance(stack, np.ndarray)
        or stack.dtype != np.uint8
        or stack.ndim != 3
        or stack.shape[1:] != (240, 240)
        or not len(stack)
    ):
        raise ValueError("Expected ordered uint8 XA crops of shape (n,240,240)")
    if frame is not None and (
        not isinstance(frame, (int, np.integer)) or not 1 <= frame <= len(stack)
    ):
        raise ValueError("Invalid one-based reference frame")
    if seeds is not None:
        seeds = np.asarray(seeds, float)
        if (
            frame is None
            or seeds.shape != (2, 2)
            or not np.isfinite(seeds).all()
            or np.any((seeds < 0) | (seeds > 239))
        ):
            raise ValueError("Specify one frame and two preview xy seeds in [0,239]")


def _analyze(probs, *, frame=None, seeds=None):
    """Keep every frame slot. None means that a reliable route was unavailable."""
    n = len(probs)
    paths = [None] * n
    forks = [np.empty((0, 2)) for _ in probs]
    quality = [0.0] * n
    if frame is None:
        # Predeclared single-view ranking by thick foreground support alone.
        ranks = sorted(
            range(n), key=lambda j: -float((track._ridge(probs[j]) ** 2).sum())
        )[:5]
    else:
        ranks = [int(frame) - 1]
    anchor = None
    picked = None
    for j in ranks:
        anchor = _consensus(probs[j], seeds=seeds)
        if anchor is not None:
            picked = j
            break
    failures = Counter()
    cycles = []
    weak = 0
    if anchor is None:
        failures["template_unavailable"] = n
    else:
        template = [anchor["line"]]
        field = track._ridge(probs[picked])
        for j, s in enumerate(probs):
            if j == picked:
                row = anchor
                weight = 1.0
            else:
                check = track._one(template, field, s)
                if not check["ok"]:
                    failures["support_or_roundtrip"] += 1
                    continue
                prior = check["lines"][0]
                row = _consensus(s, seeds=prior[[0, -1]], prior=prior)
                if row is None:
                    failures["disconnected_or_unstable"] += 1
                    continue
                cycles.append(check["cycle_px"])
                weight = check["support"] / (1 + (check["cycle_px"] / 6) ** 2)
            paths[j] = row["line"]
            forks[j] = row["forks"]
            weak += int(not row["stable"])
            quality[j] = float(
                weight
                * row["support"]
                * (0.5 + 0.5 * row["wide"])
                * (1.0 if row["stable"] else 0.8)
            )
    adj = [
        _distance(a, b)
        for a, b in zip(paths, paths[1:])
        if a is not None and b is not None
    ]
    valid = [i + 1 for i, p in enumerate(paths) if p is not None]
    best = run_length = 0
    for p in paths:
        run_length = run_length + 1 if p is not None else 0
        best = max(best, run_length)
    summary = dict(
        frames=n,
        reference=None if picked is None else picked + 1,
        manual_endpoints=seeds is not None,
        candidate_only=True,
        accepted=len(valid),
        accepted_frames=valid,
        longest_run=best,
        rejected=dict(failures),
        two_threshold_only=weak,
        fork_frames=sum(bool(len(a)) for a in forks),
        fork_observations=sum(len(a) for a in forks),
        median_cycle_p80_preview_px=float(np.median(cycles)) if cycles else None,
        adjacent_pairs=len(adj),
        median_adjacent_p95_preview_px=float(np.median(adj)) if adj else None,
    )
    return dict(probs=probs, paths=paths, forks=forks, quality=quality, summary=summary)


def run(images, artifacts):
    """Two fitting views only. No other observations enter template selection."""
    if set(images) != set(REFERENCES):
        raise ValueError("H fitting requires S1 and S2 only")
    for view, frame in REFERENCES.items():
        _check_inputs(images[view], frame, None)
    scores = xa.infer(Path(artifacts), [images[i] for i in REFERENCES])
    return {
        v: _analyze(s, frame=REFERENCES[v])
        for v, s in zip(REFERENCES, scores, strict=True)
    }


def evaluate_view(stack, artifacts, *, frame=None, seeds=None):
    """After freezing the model, score one acquisition in a fresh CPU worker.

    frame is one-based. If seeds are supplied they must be independently chosen
    on that frame, in preview xy order, before seeing any predictions.
    """
    _check_inputs(stack, frame, seeds)
    # The original worker supports any input length, but xa.infer requires a
    # list of 2+ acquisitions. Never duplicate or mix a held-out acquisition.
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tools.rca_validation_xa",
            "--pipe",
            str(Path(artifacts).resolve()),
        ],
        cwd=Path(__file__).resolve().parents[1],
        input=stack.tobytes(),
        capture_output=True,
        check=True,
        timeout=max(900, len(stack) * 10),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"},
    )
    scores = np.frombuffer(proc.stdout, "<f4").reshape(stack.shape)
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("Invalid score map")
    return _analyze(scores, frame=frame, seeds=seeds)

"""Short-range recovery of missing XA observations, one cine at a time.

Input and return value have the format of rca_h_xa._analyze. The original
observations and probabilities are untouched. Added lines are re-extracted
from that frame's segmentation, never interpolated or copied from a neighbour.
No CTA, other acquisition or predicted projection enters the scoring.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

if __package__:
    from . import rca_h_xa as xa
else:
    import rca_h_xa as xa

track = xa.track
MAX_HOPS = 3


def _short_register(lines, field):
    # Reduce the global search range while retaining the existing normal fit.
    return [track._refine(q, track._shift([q], field, 20), field) for q in lines]


def _flow_registration(first, second):
    """LK on the two ridge maps, independently in each direction. Reject
    unsupported or mutually inconsistent flow before testing skeleton paths.
    """
    images = [np.rint(x * 255).clip(0, 255).astype(np.uint8) for x in (first, second)]

    def register(lines, field):
        a, b = images[::-1] if field is first else images
        p = lines[0]
        src = np.ascontiguousarray(p, dtype=np.float32).reshape(-1, 1, 2)
        opts = dict(winSize=(21, 21), maxLevel=2)
        dst, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, src, None, **opts)
        rev, back, _ = cv2.calcOpticalFlowPyrLK(b, a, dst, None, **opts)
        d = dst[:, 0] - p
        keep = (
            (ok[:, 0] > 0)
            & (back[:, 0] > 0)
            & (np.linalg.norm(rev[:, 0] - p, axis=1) <= 2.5)
            & (np.linalg.norm(d, axis=1) <= 28)
        )
        if keep.mean() < 0.60:
            return [np.full_like(p, -100.0)]
        weight = gaussian_filter1d(keep.astype(float), 5, axis=0)
        delta = gaussian_filter1d(np.where(keep[:, None], d, 0), 5, axis=0)
        q = p + delta / np.maximum(weight[:, None], 0.05)
        q[weight < 0.08] = -100
        return [q]

    return register


def _resample(line, n=80):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0, d[-1], n), d, z) for z in line.T])


def _compatible(a, b):
    if xa._distance(a, b) > 6:
        return False
    # Arc order check catches switched arms even where the sets of pixels overlap.
    return np.percentile(np.linalg.norm(_resample(a) - _resample(b), axis=1), 80) <= 10


def _attempt(source, score_from, score_to):
    if score_to.max() < 0.3 or score_to.std() < 0.001:
        return None, "no_signal"
    field, target = track._ridge(score_from), track._ridge(score_to)
    options = []
    reason = "roundtrip"
    for register in (_short_register, _flow_registration(field, target)):
        match = track._one([source], field, score_to, register=register)
        if not match["ok"] or match["cycle_px"] > 5 or match["support"] < 0.68:
            continue
        prior = match["lines"][0]
        _, sl = track._visible(prior, score_to)
        if sl.stop - sl.start < 30:
            continue
        # Consecutive frames must be related by a local, limited displacement.
        if (
            np.percentile(
                np.linalg.norm(prior - _resample(source, len(prior)), axis=1), 80
            )
            > 30
        ):
            reason = "excess_motion"
            continue
        segment = xa._consensus(score_to, seeds=prior[[0, -1]], prior=prior)
        if segment is None:
            reason = "no_stable_skeleton"
            continue
        path = segment["line"]
        if (
            not _compatible(path, prior)
            or not 0.72 <= xa._len(path) / xa._len(source) <= 1.30
        ):
            reason = "route_disagreement"
            continue
        # The independently extracted path itself must return to the source
        # image. The forward track passing its own round trip is insufficient.
        returned = register([path], field)[0]
        if xa._distance(returned, source) > 6:
            reason = "return_to_source"
            continue
        cycle = match["cycle_px"]
        weight = match["support"] / (1 + (cycle / 6) ** 2)
        strength = (
            weight
            * segment["support"]
            * (0.5 + 0.5 * segment["wide"])
            * (1.0 if segment["stable"] else 0.8)
        )
        options.append(dict(**segment, quality=float(strength), cycle=cycle))
    if not options:
        return None, reason
    if len(options) > 1 and not _compatible(options[0]["line"], options[1]["line"]):
        return None, "method_disagreement"
    return max(options, key=lambda r: r["quality"]), None


def expand(row):
    """Return a new view dict. One pass only, with a maximum of three hops
    per original seed. Competing proposals must agree or that slot stays empty.
    """
    if "adjacent_added_frames" in row["summary"]:
        raise ValueError("Adjacency requires the original single-template result")
    scores = row["probs"]
    paths, forks, quality = (list(row[k]) for k in ("paths", "forks", "quality"))
    n = len(paths)
    if not (len(scores) == len(forks) == len(quality) == n):
        raise ValueError("Incomplete series")
    before = row["summary"]
    initial = [i for i, p in enumerate(paths) if p is not None]
    origins = {j: j for j in initial if quality[j] >= 0.25}
    failures = {}
    added = {}
    for hop in range(1, MAX_HOPS + 1):
        proposals = defaultdict(list)
        for j, root in origins.items():
            for i in (j - 1, j + 1):
                if (
                    not 0 <= i < n
                    or paths[i] is not None
                    or abs(i - root) != hop
                    or i in failures
                ):
                    continue
                candidate, error = _attempt(paths[j], scores[j], scores[i])
                if candidate is not None:
                    line = candidate["line"]
                    drift = _resample(line) - _resample(paths[root])
                    drift -= np.median(drift, axis=0)
                    if (
                        not 0.70 <= xa._len(line) / xa._len(paths[root]) <= 1.35
                        or np.percentile(np.linalg.norm(drift, axis=1), 80) > 18
                    ):
                        candidate, error = None, "anchor_drift"
                proposals[i].append((candidate, error, root))
        origins = {}
        for i, items in proposals.items():
            good = [p for p in items if p[0] is not None]
            if not good:
                failures[i] = items[0][1]
                continue
            if len(good) > 1 and not _compatible(
                good[0][0]["line"], good[1][0]["line"]
            ):
                failures[i] = "neighbour_disagreement"
                continue
            best, _, root = max(good, key=lambda p: p[0]["quality"])
            paths[i] = best["line"]
            forks[i] = best["forks"]
            quality[i] = float(best["quality"] * 0.90**hop)
            added[i] = best
            if quality[i] >= 0.35:
                origins[i] = root
        if not origins:
            break
    frames = [i + 1 for i, p in enumerate(paths) if p is not None]
    pairs = [
        xa._distance(a, b)
        for a, b in zip(paths, paths[1:])
        if a is not None and b is not None
    ]
    cycles = [r["cycle"] for r in added.values()]
    best = span = 0
    for p in paths:
        span = span + 1 if p is not None else 0
        best = max(best, span)
    rejected = dict(
        Counter(
            failures.get(i, "no_close_seed") for i, p in enumerate(paths) if p is None
        )
    )
    summary = dict(
        before,
        before_longest_run=before.get("longest_run"),
        before_accepted=len(initial),
        before_rejected=before.get("rejected", {}),
        before_accepted_frames=[i + 1 for i in initial],
        accepted=len(frames),
        accepted_frames=frames,
        longest_run=best,
        rejected=rejected,
        adjacent_added_frames=sorted(i + 1 for i in added),
        adjacent_added=len(added),
        adjacent_rejected=rejected,
        adjacent_pairs=len(pairs),
        two_threshold_only=before.get("two_threshold_only", 0)
        + sum(not p["stable"] for p in added.values()),
        fork_frames=sum(bool(len(a)) for a in forks),
        fork_observations=sum(len(a) for a in forks),
        median_adjacent_p95_preview_px=float(np.median(pairs)) if pairs else None,
        cycle_scope="single_template_only",
        added_median_cycle_p80_preview_px=float(np.median(cycles)) if cycles else None,
    )
    return dict(row, paths=paths, forks=forks, quality=quality, summary=summary)

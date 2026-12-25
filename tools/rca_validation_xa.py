"""Frozen E XA preprocessing for independent validation, in acquisition order.

Only the summary returned by analyze is suitable for a local report. Input,
probabilities and private point arrays stay in RAM. All image-space quantities
use pixel centres on the cropped 240 x 240 grid. The two E shape hypotheses
do not identify the vessel, a homologous fork or a cardiac phase.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from tools import rca_e_seq_paths as paths
from tools import rca_e_seq_track as tracker

SIZE = paths.SIZE
PACKET = 64  # bound the CPU worker's temporary upsampled inputs


def _check(stacks, dtype):
    if not 2 <= len(stacks) <= 4:
        raise ValueError("Expected two to four XA sequences")
    for a in stacks:
        if (
            not isinstance(a, np.ndarray)
            or a.dtype != dtype
            or a.ndim != 3
            or not len(a)
            or a.shape[1:] != (SIZE, SIZE)
        ):
            raise ValueError("Invalid XA sequence, dtype or crop size")
        if dtype == np.float32 and (
            not np.isfinite(a).all() or a.min() < 0 or a.max() > 1
        ):
            raise ValueError("Invalid probability map")


def _worker(artifacts):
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

    while raw := sys.stdin.buffer.read(PACKET * SIZE * SIZE):
        frames = np.frombuffer(raw, np.uint8).reshape(-1, SIZE, SIZE)
        entries = [{"image": frame} for frame in frames]
        with redirect_stdout(sys.stderr):
            segment({"validation": entries}, model)
        out = np.asarray([v["score"] for v in entries], dtype="<f4")
        if out.shape != frames.shape:
            raise ValueError("Invalid ensemble output")
        sys.stdout.buffer.write(out.tobytes())


def infer(artifacts, frames):
    """Run the locked DeepSA ensemble on 2–4 uint8 crops [N,240,240] each."""
    _check(frames, np.uint8)
    n = [len(a) for a in frames]
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tools.rca_validation_xa",
            "--pipe",
            str(Path(artifacts).resolve()),
        ],
        cwd=Path(__file__).resolve().parents[1],
        input=b"".join(a.tobytes() for a in frames),
        capture_output=True,
        check=True,
        timeout=max(900, sum(n) * 10),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"},
    )
    data = np.frombuffer(process.stdout, "<f4").reshape(sum(n), SIZE, SIZE)
    scores = list(np.split(data, np.cumsum(n)[:-1]))
    _check(scores, np.float32)
    return scores


def _direct(score):
    """The two topologies are mutually exclusive. Reject ambiguous matches."""
    choices = [paths._frame(score, count) for count in (1, 2)]
    usable = [v for v in choices if v["lines"]]
    if len(usable) != 1:
        return dict(lines=[], stable=False, forks=[], score=score)
    return usable[0]


def _support(row):
    """The E reference validation applied independently to each direct trace."""
    lines = row["lines"]
    if not lines or any(
        q.ndim != 2 or q.shape[1] != 2 or len(q) < 15 or not np.isfinite(q).all()
        for q in lines
    ):
        return 0.0
    values = np.concatenate([tracker._sample(row["score"], q) for q in lines])
    return float(np.mean(values >= paths.THRESHOLDS[0]))


def _longest(values):
    longest = current = 0
    for good in values:
        current = current + 1 if good else 0
        longest = max(current, longest)
    return longest


def _select(direct, robust):
    # Deterministic, score-map-only selection. Do not optimize the template
    # against downstream tracking rate, DTW, another view or CTA residuals.
    default = round((len(direct) - 1) * 0.6)
    support = [_support(row) for row in direct]
    eligible = [i for i, v in enumerate(support) if v >= 0.95]
    stable = [i for i in eligible if direct[i]["stable"]]

    def nearest(indices):
        return min(indices, key=lambda i: (abs(default - i), i), default=None)

    strict = nearest(stable)
    if robust:
        selected = strict
    elif default in eligible:
        selected = default
    else:
        selected = strict if strict is not None else nearest(eligible)
    return default, strict, selected, support


def _analyze_view(cine, robust):
    direct = [_direct(score) for score in cine]
    default, strict, ref, support = _select(direct, robust)
    template = direct[ref]["lines"] if ref is not None else []
    ridge = tracker._ridge(cine[ref]) if ref is not None else None
    private = []
    votes = []
    conflicts = 0
    for i, row in enumerate(direct):
        if ref is None:
            result = tracker._empty()
        elif i == ref:
            result = dict(
                lines=[p.copy() for p in template],
                ok=True,
                support=support[i],
                cycle_px=None,
            )
        else:
            result = tracker._one(template, ridge, row["score"])
            if row["stable"] and len(row["lines"]) != len(template):
                # Do not propagate a continuous template over a confirmed
                # split, or switch topology as a function of fit quality.
                result["ok"] = False
                conflicts += 1
            if not result["ok"]:
                result["lines"] = []
        # Forks refer to the direct trace. Do not synthesize or propagate
        # a bifurcation on frames where only the template could be tracked.
        result.update(
            direct_lines=row["lines"],
            stable=bool(row["stable"]),
            forks=row["forks"],
            anchor=i == ref,
        )
        votes.append(
            sum(1 for a in row["forks"] if not a["terminal"] and a["votes"] == 3)
        )
        private.append(result)
    accepted = [q for q in private if q["ok"] and not q["anchor"]]
    tested = len(cine) - 1 if ref is not None else 0
    summary = dict(
        frames=len(cine),
        default_anchor=default + 1,
        robust_anchor=strict + 1 if strict is not None else None,
        anchor=ref + 1 if ref is not None else None,
        anchor_stable=bool(ref is not None and direct[ref]["stable"]),
        segments=len(template),
        direct=sum(bool(q["lines"]) for q in direct),
        continuous=sum(len(q["lines"]) == 1 for q in direct),
        split=sum(len(q["lines"]) == 2 for q in direct),
        stable=sum(bool(q["stable"]) for q in direct),
        topology_conflicts=conflicts,
        track_ok=len(accepted),
        track_tested=tested,
        track_fraction=round(len(accepted) / tested, 4) if tested else None,
        longest_run=_longest(q["ok"] for q in private),
        longest_stable_run=_longest(q["ok"] and q["stable"] for q in private),
        median_p80_preview_px=(
            round(float(np.median([q["cycle_px"] for q in accepted])), 3)
            if accepted
            else None
        ),
        fork_frames=sum(v > 0 for v in votes),
        fork_count=sum(votes),
        tracked_fork_frames=sum(v > 0 and q["ok"] for v, q in zip(votes, private)),
        status=(
            "no_template"
            if ref is None
            else "template_only"
            if not accepted
            else "exploratory"
        ),
    )
    return private, summary


def analyze(scores, *, robust=False):
    """Return (private[view][frame], summary[view]) in the supplied order.

    anchor and robust_anchor are one-based. An eligible 60% reference takes
    priority by default, as in E. Otherwise try the nearest threshold-stable
    template, then the nearest supported direct trace. robust=True requires a
    threshold-stable template. Neither selection uses tracking success.

    ok means an eligible anchor or a successful round trip. Stable flags and
    forks come from the independent single-frame segmentation. Fork counts
    include only interior three-vote candidates and count observations, not
    distinct anatomical branches. Track rates exclude the anchor; longest
    contiguous runs include it. No template means no attempted tracking.
    """
    _check(scores, np.float32)
    results = [_analyze_view(a, robust) for a in scores]
    return [p for p, _ in results], [m for _, m in results]


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--pipe":
        raise SystemExit("Use infer() with in-memory crops")
    _worker(Path(sys.argv[2]))

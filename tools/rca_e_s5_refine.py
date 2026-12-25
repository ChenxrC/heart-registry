"""E S5 only. Select motion using the two 2-D probability maps, never CTA or DTW."""

import importlib

import numpy as np
import rca_e_projection as proj
import rca_e_seq_track as base
from scipy import ndimage as nd
from scipy.spatial import cKDTree

REF = 19


def normals(line):
    a = nd.gaussian_filter1d(line.astype(float), 2.5, axis=0, mode="nearest")
    direction = np.gradient(a, axis=0)[:, ::-1] * [1.0, -1.0]
    return direction / np.maximum(
        1e-7, np.linalg.norm(direction, axis=1, keepdims=True)
    )


def symmetry(line, score):
    """Adjacent threshold crossings define a local midline. Freeze crossings/ends."""
    n = normals(line)
    grid = np.arange(-10, 10.01, 0.25)
    band = base._sample(score, line[:, None] + grid[None, :, None] * n[:, None])
    half = len(grid) // 2
    offsets = []
    valid = []
    for mask in (band >= 0.24, band >= 0.30, band >= 0.38):
        right = ~mask[:, half:]
        left = ~mask[:, half::-1]
        u, v = right.argmax(1), left.argmax(1)
        ok = (
            mask[:, half]
            & right.any(1)
            & left.any(1)
            & ((u + v) >= 12)
            & ((u + v) <= 55)
        )
        offsets.append((u - v) * 0.125)
        valid.append(ok)
    valid = np.all(valid, axis=0) & (np.ptp(offsets, axis=0) <= 1.3)
    delta = np.clip(np.median(offsets, axis=0), -2.5, 2.5)
    valid &= np.all((line >= 10) & (line <= 229), axis=1)

    def filt(x):
        return nd.gaussian_filter1d(x.astype(float), 2.4, mode="constant")

    taper = np.minimum(np.arange(len(line)), np.arange(len(line))[::-1])
    a = filt(delta * valid) / np.maximum(0.55, filt(valid))
    adjusted = line + n * (np.clip(taper / 5, 0.0, 1.0) * a)[:, None]
    if np.mean(base._sample(score, adjusted) >= 0.30) + 0.01 < np.mean(
        base._sample(score, line) >= 0.30
    ):
        return line.copy()
    return adjusted


def flexible(lines, field):
    """Separate motion of each limb with a shared coarse shift, then warp normally."""
    common = base._shift(lines, field, 65)
    result = []
    for line in lines:
        proposals = []
        for residual in (
            np.zeros(2),
            base._shift([line + common], field, 18),
            base._shift([line + common], field, 36),
        ):
            q = base._refine(line, common + residual, field)
            intensity = base._sample(field, q)
            evidence = np.mean(intensity) + 0.08 * np.mean(intensity > 0.25)
            stretch = base._arc_len(q) / base._arc_len(line)
            deformation = np.mean(np.linalg.norm(np.diff(q - line, axis=0), axis=1))
            score = (
                evidence
                - 0.07 * (np.linalg.norm(residual) / 36) ** 2
                - 0.12 * abs(1 - stretch)
                - 0.04 * deformation
            )
            proposals.append((score, q))
        result.append(max(proposals, key=lambda t: t[0])[1])
    return result


def distance(a, b):
    return max(
        float(np.percentile(cKDTree(x).query(y)[0], 95))
        for u, v in zip(a, b, strict=True)
        for x, y in ((u, v), (v, u))
    )


def quality(score, lines, reference):
    if (
        len(lines) != 2
        or len(reference) != 2
        or any(
            q.ndim != 2 or q.shape[1] != 2 or len(q) < 15 or not np.isfinite(q).all()
            for q in [*lines, *reference]
        )
    ):
        return False
    if (
        lines[0][-1, 1] >= lines[1][0, 1]
        or cKDTree(lines[0]).query(lines[1])[0].min() < 3
    ):
        return False
    for q, a in zip(lines, reference, strict=True):
        if q.shape != a.shape:
            return False
        if (
            np.linalg.norm(q - a, axis=1).max() > 2.51
            or not 0.95 <= base._arc_len(q) / base._arc_len(a) <= 1.05
        ):
            return False
        if np.mean(base._sample(score, q) >= 0.30) < 0.75:
            return False
    return True


def perturb(a, cut):
    return np.asarray(np.clip(a + (0.30 - cut), 0.0, 1.0), np.float32)


def candidate(seq, old):
    """Preserve baseline observations. Rescue only with a three-threshold forward/reverse pass."""
    template = seq[REF]["lines"]
    if len(template) != 2:
        raise ValueError("No reference")
    rows = []
    for j, (frame, r) in enumerate(zip(seq, old, strict=True)):
        a = frame["score"]
        source = "baseline"
        check = False
        if j != REF:
            register = base._register if r["ok"] else flexible
            trials = []
            for cut in (0.30, 0.24, 0.38):
                ref = base._ridge(perturb(seq[REF]["score"], cut))
                item = base._one(template, ref, perturb(a, cut), register=register)
                trials.append(item)
            check = (
                all(x["ok"] for x in trials)
                and max(distance(trials[0]["lines"], x["lines"]) for x in trials[1:])
                <= 4.0
            )
            if not r["ok"] and check:
                r = dict(r, **trials[0])
                source = "recovered"
        lines = r["lines"]
        if r["ok"] and j != REF:
            out = [symmetry(q, a) for q in lines]
            if quality(a, out, lines):
                lines = out
        rows.append(
            dict(
                r,
                lines=lines,
                native=[proj.native(q) for q in lines],
                checked=check,
                source=source,
            )
        )
    return rows


def trough(frame, old, new):
    """Check original image intensity along fixed normals, without consulting CTA.

    Match a dark band with bright flanks, over identical rays in both runs.
    Return subpixel distances on the 240-pixel crop and a common support count.
    """
    field = nd.gaussian_filter(frame.astype(float), 0.7)
    distances = []
    for a, b in zip(old, new, strict=True):
        n = normals(a)
        g = np.arange(-11.0, 11.01, 0.25)
        values = base._sample(field, a[:, None] + g[None, :, None] * n[:, None])
        # Use the same reference coordinate and fixed set of samples in both.
        mid = values[:, 28:61]
        best = mid.argmin(1) + 28
        dark = values[np.arange(len(a)), best]
        contrast = np.minimum(values[:, :10].mean(1), values[:, -10:].mean(1)) - dark
        valid = (
            (contrast >= 12)
            & (best > 28)
            & (best < 60)
            & np.all((a > 12) & (a < 227), axis=1)
        )
        valid &= np.arange(len(a)) % 3 == 1
        off = np.sum((b - a) * n, axis=1)
        distances.extend(
            np.stack([np.abs(g[best]), np.abs(g[best] - off)], axis=1)[valid]
        )
    return np.asarray(distances).reshape(-1, 2)


def common_error(old, new, segments):
    """Same single-frame control core restricted to support on the original path."""
    result = []
    for a, b, c in zip(old, new, segments, strict=True):
        if len(c) < 15:
            return None
        da = cKDTree(a).query(c)[0]
        db = cKDTree(b).query(c)[0]
        # Only crop the independent core longitudinally. Do not trim outliers by distance.
        axis = a[-1] - a[0]
        axis /= np.linalg.norm(axis).clip(min=1e-6)
        t = (c - a[0]) @ axis
        inside = (t >= 0) & (t <= np.linalg.norm(a[-1] - a[0]))
        if inside.sum() < 20:
            return None
        result.extend(np.column_stack([da[inside], db[inside]]))
    return np.array(result)


def profile(rows, seq, frames, controls, before):
    summary = dict(
        tested=len(rows) - 1,
        ok=sum(r["ok"] for i, r in enumerate(rows) if i != REF),
        recovered=sum(r["source"] == "recovered" for r in rows),
        threshold_and_cycle=sum(r["checked"] for r in rows),
    )
    raw = []
    core = []
    for j, (a, b, control) in enumerate(zip(before, rows, controls, strict=True)):
        if not a["ok"] or j == REF:
            continue
        errors = trough(frames[j], a["lines"], b["lines"])
        if len(errors) >= 8:
            raw.append(errors)
        if control["stable"]:
            result = common_error(a["lines"], b["lines"], control["lines"])
            if result is not None:
                core.append(result)
    for key, values in (("intensity", raw), ("segmentation", core)):
        block = dict(views=len(values), samples=sum(map(len, values)))
        if values:
            z = np.array([q.mean(0) for q in values])
            block.update(
                original=round(float(z[:, 0].mean()), 4),
                refined=round(float(z[:, 1].mean()), 4),
                improved=int((z[:, 1] < z[:, 0] - 1e-5).sum()),
                worse=int((z[:, 1] > z[:, 0] + 1e-5).sum()),
            )
        summary[key] = block
    return summary


def run(s):
    importlib.reload(base)
    old = s["tracks"][1]
    rows = candidate(s["seq"][1], old)
    diag = profile(rows, s["seq"][1], s["frames"][1], s["controls"], old)
    tracks = [s["tracks"][0], rows]
    accepted = [
        pair
        for pair in s["pairs"][0]
        if pair in s["consistent"]
        and all(tracks[i][j - 1]["ok"] for i, j in enumerate(pair))
    ]
    if not set(s["robust"]).issubset(accepted):
        raise ValueError("Lost a required comparison")
    diag["joint_count"] = len(accepted)
    diag["new_pairs"] = [list(p) for p in accepted if p not in s["robust"]]
    diag["triple_tested"] = sum(
        rows[b - 1]["checked"] for a, b in s["robust"] if b != 20
    )
    print("Frame tests", diag, flush=True)
    s.update(refined=tracks, refine_summary=diag)

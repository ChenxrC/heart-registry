"""G XA timing from preview contrast and per-view segmented motion only.

Run with python -B -X utf8 tools/rca_g_forest_clock.py. Frame numbers start at 1.
No estimate of phase, geometry, CTA or projection residual enters this search.
The pre-existing per-view templates were selected after reviewing G.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
SCALE = 388 / 240  # original pixels per cropped preview pixel in G


def contrast(image, points):
    """Require a dark core relative to both flanks, without clamping off-image probes."""
    tangent = np.gradient(gaussian_filter1d(points.astype(float), 1.4, axis=0), axis=0)
    normal = (
        tangent[:, ::-1]
        * np.array([-1, 1])
        / np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-6)
    )
    probes = (
        points[:, None]
        + normal[:, None] * np.array([-10, -8, -1, 0, 1, 8, 10])[None, :, None]
    )
    samples = map_coordinates(
        image.astype(float), probes.transpose(2, 0, 1)[::-1], order=1, cval=np.nan
    )
    sides = np.minimum(samples[:, :2].mean(1), samples[:, -2:].mean(1))
    return sides - samples[:, 2:-2].mean(1) >= 8


def read_view(images, segments, view):
    frames, traces = [], {}
    if images.shape[1:] != (240, 240):
        raise ValueError("Expected G 240px cropped XA previews")
    for t, image in enumerate(images, 1):
        key = f"s{view}_f{t}_"
        ok, ratio = bool(segments[key + "ok"]), None
        if ok:
            p, valid = segments[key + "full"], segments[key + "valid"].astype(bool)
            dark = contrast(image, p)
            ratio = float((dark & valid).mean())
            ok = ratio >= 0.5
            if ok:
                traces[t] = p, valid, dark
        frames.append(dict(frame=t, ok=ok, dark_fraction=ratio))
    return frames, traces


def motion(traces, arc=(0.1, 0.9), dark_only=False):
    rows, vectors = [], []
    for t in sorted(traces):
        if t + 1 not in traces:
            continue
        p, m, d = traces[t]
        q, n, e = traces[t + 1]
        grid = np.linspace(0, 1, len(p))
        window = (grid >= arc[0]) & (grid <= arc[1])
        keep = window & m & n
        if dark_only:
            keep &= d & e
        if keep.sum() < max(12, 0.5 * window.sum()):
            continue
        delta = (q - p)[keep] * SCALE
        vectors.append(np.median(delta, axis=0))
        speed = np.median(np.linalg.norm(delta, axis=1))
        rows.append(
            {
                "from": t,
                "to": t + 1,
                "speed_px": float(speed),
                "common_samples": int(keep.sum()),
            }
        )
    if len(rows) < 4:
        raise ValueError("Not enough consecutive supported intervals")
    vectors = np.array(vectors)
    axis = np.linalg.svd(vectors, full_matrices=False)[2][0]
    # G views have the same displayed left-right orientation. Never select
    # signs by comparing against pre-existing correspondences or fitted poses.
    if abs(axis[0]) < 0.5:
        raise ValueError("Dominant direction incompatible with G orientation")
    signed = vectors @ (axis * np.sign(axis[0]))
    scale = np.percentile(abs(signed), 75)
    if scale < 1 or np.std(signed) < 1:
        raise ValueError("Insufficient motion variation for timing")
    threshold = max(5.0, float(np.percentile([r["speed_px"] for r in rows], 75)))
    for r, value in zip(rows, signed / scale):
        r.update(fast=r["speed_px"] >= threshold, signed=float(value))
    return dict(fast_threshold_px=threshold, intervals=rows)


def signal(view):
    return np.array([(r["from"] + 0.5, r["signed"]) for r in view["intervals"]]).T


def sample(times, v, y):
    """Linear interpolation of signed velocity between *consecutive* midpoints."""
    times = np.round(times, 8)
    axis = np.arange(v.min(), v.max() + 0.1)
    valid = np.interp(times, axis, np.isin(axis, v).astype(float), left=0, right=0)
    return np.interp(times, v, y), valid >= 1


@dataclass(frozen=True)
class Clock:
    pivot: float
    center: float
    rate: float
    cost: float

    def at(self, t):
        return self.center + self.rate * (t - self.pivot)


def search(a, b):
    """Search a monotone affine time map. No use of G pair numbers here."""
    u, x = a
    v, y = b
    pivot = float(u.mean())
    rate, center = np.meshgrid(
        np.arange(26, 61) / 40, np.arange(v.min() - 0.5, v.max() + 0.51, 0.05)
    )
    times = center[:, :, None] + rate[:, :, None] * (u - pivot)
    z, keep = sample(times, v, y)
    cost = (np.sqrt(1 + 4 * (z - x) ** 2) - 1) / 2
    loss = (cost * keep).sum(2) / np.maximum(1, keep.sum(2))
    loss += 0.35 * (1 - keep.mean(2)) + 0.25 * (rate - 1) ** 2
    loss[keep.sum(2) < max(4, np.ceil(0.75 * len(u)))] = np.inf
    clocks = []
    for _ in range(3):
        j = np.unravel_index(np.argmin(loss), loss.shape)
        if not np.isfinite(loss[j]):
            break
        clocks.append(
            Clock(pivot, round(float(center[j]), 6), float(rate[j]), float(loss[j]))
        )
        loss[abs(center - center[j]) < 1.75] = np.inf
    if not clocks:
        raise ValueError("No candidate covers enough source intervals")
    return clocks


def estimate(traces):
    views = {v: motion(traces[v]) for v in (2, 3)}
    a, b = map(signal, views.values())
    clocks = search(a, b)
    checks = []
    for i in range(a.shape[1]):
        checks.append(search(np.delete(a, i, axis=1), b)[0])
    for arc, dark in [
        ((0.1, 0.36), False),
        ((0.36, 0.64), False),
        ((0.64, 0.9), False),
        ((0.1, 0.9), True),
    ]:
        checks.append(
            search(*(signal(motion(traces[v], arc, dark)) for v in (2, 3)))[0]
        )
    return views, clocks, checks


def mapped(row, s3, views, clocks, checks):
    t, best = row["frame"], clocks[0]
    row.update(s3=None, usable=False, confidence=0.0, alternatives=[])
    if not row["ok"]:
        row["reason"] = "主干分割或暗血管对比不足，不外推"
        return
    target = round(best.at(t), 6)
    row["s3"] = target
    row["alternatives"] = [round(c.at(t), 6) for c in clocks[1:]]
    bounds = {int(np.floor(target)), int(np.ceil(target))}
    if not bounds.issubset({r["frame"] for r in s3 if r["ok"]}):
        row["reason"] = "目标两侧帧未同时通过质控"
        return
    if len(bounds) == 2 and min(bounds) not in {
        r["from"] for r in views[3]["intervals"]
    }:
        row["reason"] = "目标两侧帧没有足够的公共主干区段"
        return
    u, x = signal(views[2])
    pred, keep = sample(best.at(u), *signal(views[3]))
    keep &= abs(u - t) <= 0.5
    if not keep.any():
        row["reason"] = "相邻运动无有效对应"
        return
    err = abs(pred[keep] - x[keep])
    stable = float(np.mean([abs(c.at(t) - target) <= 0.75 for c in checks]))
    gap = clocks[1].cost - best.cost if len(clocks) > 1 else 1.0
    coverage = min(
        [row["dark_fraction"]] + [s3[i - 1]["dark_fraction"] for i in bounds]
    )
    score = stable * min(1, gap / 0.075) * coverage * np.exp(-err.mean())
    row.update(
        confidence=float(score),
        stable_fraction=stable,
        max_speed_difference=float(err.max()),
    )
    if gap < 0.02:
        row["reason"] = "跨拍候选代价过近"
    elif stable < 0.75 or score < 0.4:
        row["reason"] = "局部速度或重算时序不稳定"
    else:
        row["usable"] = True
        if err.max() > 0.7:
            row["reason"] = "相邻速度幅值不符，降权"
        elif any(s3[i - 1]["fast"] for i in bounds) or row["fast"]:
            row["reason"] = "快速运动附近，需检查亚帧回投"
        else:
            row["reason"] = "速度方向一致，重算稳定"


def manual_check(rows):
    """Comparison only. These pairs identify the same fork, not ECG phase."""
    results = []
    for t, v in [(12, 19), (13, 20), (14, 21), (15, 22)]:
        candidate = rows[t - 1]["s3"]
        results.append(
            dict(
                s2=t,
                s3=v,
                candidate=candidate,
                difference=None if candidate is None else candidate - v,
            )
        )
    delta = [abs(r["difference"]) for r in results if r["difference"] is not None]
    return dict(
        pairs=results,
        mae_frames=float(np.mean(delta)) if delta else None,
        note="分叉同名配对仅作事后对照，不代表心电同步真值。",
    )


def conflict_check(rows, motion3):
    """Compare displayed frame numbers *after* the image-clock estimate."""
    pairs = []
    for t, v in [(9, 14), (10, 15), (10, 16)]:
        candidate = rows[t - 1]["s3"]
        pairs.append(
            dict(
                step=v,
                s2=t,
                s3=v,
                candidate=candidate,
                difference=None if candidate is None else candidate - v,
            )
        )
    speeds = [r for r in motion3["intervals"] if 13 <= r["from"] <= 15]
    text = "第 15 和 16 步复用同一张 S2 第 10 帧，只能给出一个连续时间候选。"
    if len(speeds) == 3:
        text += (
            "S3 13→14、14→15、15→16 主干位移依次为 "
            + "、".join(f"{r['speed_px']:.1f}" for r in speeds)
            + " 原图像素。"
        )
    text += "亚帧时间只对运动速度插值。跨快段的底图仍是离散曝光，残差不能直接归因于局部变形。"
    return dict(pairs=pairs, note=text)


def synthetic():
    def waveform(t):
        return np.sin(0.8 * t) + 0.5 * np.cos(0.37 * t) + 0.4 * np.sin(1.28 * t)

    def timed(t, y):
        vel = np.diff(y)
        return np.vstack((t[:-1] + 0.5, vel / np.percentile(abs(vel), 75)))

    u, v = np.arange(5, 26), np.arange(1, 34)
    cases = []
    for lag, rate in [(-2.35, 1), (0, 1), (1.75, 1), (2.4, 1.2)]:
        a, b = timed(u, waveform(u)), timed(v, waveform(15 + (v - 15 - lag) / rate))
        fit = search(a, b)[0]
        target = 15 + lag + rate * (u - 15)
        cases.append(
            dict(
                lag=lag,
                rate=rate,
                recovered_lag=fit.at(15) - 15,
                recovered_rate=fit.rate,
                mae_frames=float(np.mean(abs(fit.at(u) - target))),
            )
        )
    return dict(
        cases=cases,
        note="合成连续曲线差分，仅验证亚帧延迟和时间伸缩搜索，不验证真实心动时相。",
    )


def build(root):
    frames, traces = {}, {}
    with (
        np.load(root / "input/xa.npz") as xa,
        np.load(root / "segments/segments.npz") as seg,
    ):
        for v in (2, 3):
            frames[v], traces[v] = read_view(xa[f"s{v}"], seg, v)
    views, clocks, checks = estimate(traces)
    fast = {}
    for v in frames:
        fast[v] = sorted(
            {r[k] for r in views[v]["intervals"] if r["fast"] for k in ("from", "to")}
        )
        for row in frames[v]:
            row["fast"] = row["frame"] in fast[v]
    for row in frames[2]:
        mapped(row, frames[3], views, clocks, checks)
    return dict(
        s2=frames[2],
        s3=frames[3],
        fast_s2=fast[2],
        fast_s3=fast[3],
        motion=views,
        fit=vars(clocks[0]),
        alternatives=[vars(c) for c in clocks[1:]],
        sensitivity=[vars(c) for c in checks],
        method="单视角分割和灰度质控后，取主干中间 80% 公共采样段的相邻帧位移中位向量。按各视角主运动轴投影并统一向右为正，按绝对速度上四分位归一化。仅在连续有效区间中点之间线性插值速度，以稳健损失搜索 S3 = center + rate × (S2 − pivot)。",
        confidence_note="置信分为逐段留一、近中远段和仅暗区重算的一致率，乘以候选分离度、最低灰度覆盖和速度一致性。分值非概率，低于 0.4 不采用，弱帧不外推。",
        fast_note="快段取各视角有效区间位移的上四分位且至少 5 原图像素/帧，标出两端。仅衡量投影位移，不等同于三维速度。",
        limitation="假定两视角左右方向一致，局部节律伸缩近似恒定。不同呼吸或跨拍可能混淆。沿用本例回顾选定的单视角主干模板，无 ECG 真值。",
        manual=manual_check(frames[2]),
        conflict=conflict_check(frames[2], views[3]),
        synthetic=synthetic(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ARTIFACTS / "rca_g_cine_01")
    parser.add_argument(
        "--out", type=Path, default=ARTIFACTS / "rca_g_forest_01/clock.json"
    )
    args = parser.parse_args()
    result = build(args.root)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    print(
        result["fit"],
        result["fast_s2"],
        result["fast_s3"],
        result["manual"]["mae_frames"],
    )


if __name__ == "__main__":
    main()

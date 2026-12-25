"""Test short recurrences on the native G XA time axes.

Run python -B -X utf8 tools/rca_g_pulse_period.py. Only preview pixels, saved
single-view segmentation and FrameTime enter these diagnostics. Do not use
paired playback steps, earlier 3-D predictions, or interpolated XA images as
independent observations. All frame numbers are one-based.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
GRID = np.arange(90, 481) / 40
PERIODS = (3, 3.875, 4, 5, 6, 7, 8, 9, 10, 11, 12)
SCALE = 388 / 240


def detect_pan(images):
    """Identify sustained large field shifts, not isolated fast vessel excursions."""
    high = images - gaussian_filter(images, (0, 2, 2))
    motion = np.array([cv2.phaseCorrelate(a, b)[0] for a, b in zip(high, high[1:])])
    lengths = np.linalg.norm(motion, axis=1)
    cosine = np.sum(motion[1:] * motion[:-1], axis=1) / np.maximum(
        lengths[1:] * lengths[:-1], 1e-8
    )
    consecutive = (lengths[1:] >= 7) & (lengths[:-1] >= 7) & (cosine > 0.75)
    mask = np.r_[False, consecutive] | np.r_[consecutive, False]
    return [
        dict(
            start=int(i + 1),
            end=int(j + 1),
            median_px=float(np.median(lengths[i:j]) * SCALE),
        )
        for i, j in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    ]


def corridor(response):
    """Robust x-coordinate of the leftmost continuous ridge in a fixed G strip.

    The same rectangle and threshold apply to grey-level ridges and score maps.
    A ridge touching the crop edge is counted and flagged separately.
    """
    strip = uniform_filter(response[:, 90:150, :60], size=(1, 5, 3))
    mask = strip > 0.4
    left = mask.argmax(2)
    columns = np.arange(strip.shape[2])
    outside = (~mask) & (columns > left[:, :, None])
    right = np.min(np.where(outside, columns, len(columns)), axis=2) - 1
    width = right - left + 1
    good = mask.any(axis=2) & (width >= 3) & (width <= 20)
    middle = (left + right) * 0.5
    x = np.array(
        [np.median(a[m]) if m.mean() >= 0.55 else np.nan for a, m in zip(middle, good)]
    )
    return x, good.mean(1), ((left == 0) & good).mean(1)


def design(t, periods=(), degree=2):
    z = (t - t.mean()) / max(t.std(), 1e-6)
    columns = [z**i for i in range(degree + 1)]
    for p in periods:
        phase = t * (2 * np.pi / p)
        columns.extend([np.sin(phase), np.cos(phase)])
    return np.column_stack(columns)


def residual_energy(y, basis, holdout=False):
    """Squared error with fixed design. Hold contiguous pairs out of the fit."""
    if not holdout:
        return float(
            np.sum((y - basis @ np.linalg.lstsq(basis, y, rcond=None)[0]) ** 2)
        )
    energy = 0.0
    for start in range(0, len(y), 2):
        test = np.arange(len(y)) // 2 == start // 2
        beta = np.linalg.lstsq(basis[~test], y[~test], rcond=None)[0]
        energy += float(np.sum((y[test] - basis[test] @ beta) ** 2))
    return energy


def scan(t, values, degree=2):
    """Lomb-style harmonic regression. Preserve original times across missing frames."""
    ok = np.isfinite(values)
    t, values = t[ok], values[ok]
    if len(t) < 8:
        return None
    base = residual_energy(values, design(t, degree=degree))
    if base < 1e-6:
        return None
    scores = np.array(
        [1 - residual_energy(values, design(t, [p], degree)) / base for p in GRID]
    )
    max_period = (
        t[-1] - t[0]
    ) / 2  # require at least two intervals of the proposed period
    eligible = np.where(GRID <= max_period, scores, -np.inf)
    if not np.isfinite(eligible).any():
        return None
    i = int(np.argmax(eligible))
    return dict(n=len(t), peak_steps=float(GRID[i]), gain=float(scores[i]))


def candidates(t, x):
    ok = np.isfinite(x)
    t, x = t[ok], x[ok]
    if len(x) < 9:
        return {}
    base = residual_energy(x, design(t))
    cv = residual_energy(x, design(t), True)
    if min(base, cv) < 1e-6:
        return {}
    result = {}
    for pp in [(p,) for p in PERIODS] + [(4, 8), (3, 6)]:
        mat = design(t, pp)
        cycles = float((t[-1] - t[0]) / max(pp))
        # A poor extrapolating trend can inflate the CV ratio on very long periods.
        # Still report in-sample gain, but reject those candidates for prediction.
        result["+".join(map(str, pp))] = dict(
            cycles=cycles,
            gain=1 - residual_energy(x, mat) / base,
            blocked_gain=1 - residual_energy(x, mat, True) / cv
            if cycles >= 2
            else None,
        )
    return result


def summary(t, x):
    return dict(
        position=scan(t, x),
        velocity=scan((t[1:] + t[:-1]) / 2, np.diff(x), degree=1),
        candidates=candidates(t, x),
    )


def field_check(t, imagery):
    """Suppress global illumination and temporal drift, then check *all* pixels."""
    a = imagery.reshape(len(t), -1).astype(float)
    a /= np.maximum(1e-9, np.linalg.norm(a, axis=1, keepdims=True))
    gram = a @ a.T

    def energy(pp):
        basis = design(t, pp)
        proj = np.eye(len(t)) - basis @ np.linalg.pinv(basis)
        return np.trace(proj @ gram @ proj.T)

    base = energy([])
    return (
        {str(p): float(1 - energy([p]) / base) for p in PERIODS} if base > 1e-8 else {}
    )


def pair(seg, v, i, j):
    a, b = [f"s{v}_f{t}_" for t in (i, j)]
    mask = seg[a + "valid"] & seg[b + "valid"]
    valid = bool(seg[a + "ok"] and seg[b + "ok"] and mask.mean() >= 0.5)
    result = dict(frames=[i, j], common_fraction=float(mask.mean()), reliable=valid)
    if valid:
        delta = (seg[b + "full"] - seg[a + "full"])[mask] * SCALE
        centered = delta - np.median(delta, axis=0)
        result.update(
            displacement_px=float(np.median(np.linalg.norm(delta, axis=1))),
            centered_px=float(np.median(np.linalg.norm(centered, axis=1))),
        )
    return result


def shape_check(seg, v, end):
    result = {}
    for k in range(1, 13):
        rows = [pair(seg, v, t, t + k) for t in range(1, end - k + 1)]
        rows = [r for r in rows if r["reliable"]]
        result[str(k)] = dict(n=len(rows))
        for key in ("displacement_px", "centered_px"):
            result[str(k)][key] = (
                float(np.median([r[key] for r in rows])) if rows else None
            )
    return result


def view(images, seg, v):
    images = images.astype(np.float32)
    steps = np.arange(1, len(images) + 1)
    score = np.stack([seg[f"s{v}_f{t}_score"] for t in steps]).astype(np.float32)
    ridge = gaussian_filter(images, (0, 5, 5)) - gaussian_filter(images, (0, 0.8, 0.8))
    ridge = np.clip((ridge - 8) / 32, 0, 1)
    pan = detect_pan(images)
    end = pan[0]["start"] if pan else len(images)
    x, coverage, edge = corridor(ridge)
    y, support, border = corridor(score)
    agree = np.isfinite(x + y) & (abs(x - y) <= 4)
    clipped = np.maximum(edge, border) >= 0.2
    start = int(steps[agree & (steps <= end)][0])
    window = slice(start - 1, end)
    t = steps[window]
    core = np.where(agree & ~clipped, x, np.nan)
    evidence = []
    for idx, i in enumerate(steps):
        key = f"s{v}_f{i}_"
        status = "partial"
        if i > end:
            status = "changed_field"
        elif not agree[idx]:
            status = "weak_or_disagree"
        elif clipped[idx]:
            status = "edge"
        elif bool(seg[key + "ok"]):
            status = "supported"
        evidence.append(
            dict(
                frame=int(i),
                status=status,
                full_ok=bool(seg[key + "ok"]),
                profile_ok=bool(agree[idx]),
                valid_fraction=float(seg[key + "valid"].mean()),
                gray_coverage=float(coverage[idx]),
                score_coverage=float(support[idx]),
                score_border_fraction=float(border[idx]),
                gray_border_fraction=float(edge[idx]),
            )
        )
    # Include only local troughs with finite real neighbours and >4 preview
    # pixels of prominence on either side in a two-sample neighbourhood.
    troughs = []
    for j in range(1, end - 1):
        if not (np.isfinite(x[j - 1 : j + 2]).all() and x[j - 1] > x[j] <= x[j + 1]):
            continue
        left = np.nanmax(x[max(j - 2, 0) : j])
        right = np.nanmax(x[j + 1 : min(end, j + 3)])
        if min(left, right) - x[j] >= 4:
            troughs.append(int(j + 1))
    # The extreme displacement may precede the local minimum by a frame.
    # Record each crossing in detector pixels rather than merging the two events.
    drops = []
    for j in range(start, end):
        dx = (x[j - 1] - x[j]) * SCALE
        dy = (y[j - 1] - y[j]) * SCALE
        if not dx >= 12:
            continue
        drops.append(
            dict(
                start=j,
                end=j + 1,
                gray_drop_px=float(dx),
                score_drop_px=float(dy) if np.isfinite(dy) else None,
                agrees=bool(agree[j - 1] and agree[j] and dy >= 12),
                edge=bool(clipped[j - 1] or clipped[j]),
                full_ok=evidence[j - 1]["full_ok"] and evidence[j]["full_ok"],
            )
        )
    return dict(
        frames=len(images),
        pan=pan,
        window=[start, end],
        troughs=troughs,
        drops=drops,
        evidence=evidence,
        gray=summary(t, x[window]),
        score=summary(t, y[window]),
        interior=summary(t, core[window]),
        field_gray=field_check(t, ridge[window]),
        field_score=field_check(t, score[window]),
        shape=shape_check(seg, v, end),
        post_pan=dict(
            frames=len(images) - pan[-1]["end"] + 1 if pan else 0,
            note="移位后视野改变，单独列出质控，不与原局部区域跨段拟合。",
        ),
    )


def synthetic():
    t = np.arange(1, 34)
    rng = np.random.default_rng(19)
    rows = []
    for p in [3, 4, 4.15, 8]:
        signal = (
            2
            + 0.15 * t
            + 0.01 * t**2
            + 9 * np.sin(2 * np.pi * t / p)
            + rng.normal(0, 0.4, len(t))
        )
        signal[[2, 11, 15]] = np.nan
        result = scan(t, signal)
        rows.append(
            dict(
                truth=p,
                recovered=result["peak_steps"],
                error=abs(result["peak_steps"] - p),
            )
        )
    return rows


def build(root):
    timing = json.loads((root / "input/setup.json").read_bytes())["timing"]
    with (
        np.load(root / "input/xa.npz") as archive,
        np.load(root / "segments/segments.npz") as seg,
    ):
        views = {str(v): view(archive[f"s{v}"], seg, v) for v in (2, 3)}
        chain = [pair(seg, 3, i, i + 4) for i in (6, 10, 14, 18)]
    return dict(
        timing={
            k: dict(dt_ms=r["dt"], period_supplied=r["period"] is not None)
            for k, r in timing.items()
        },
        views=views,
        focus=dict(
            steps=[6, 9.875],
            elapsed_steps=3.875,
            elapsed_ms=3.875 * timing["3"]["dt"],
            nearest=[6, 10],
            chain=chain,
            note="S3 第 9.875 步在第 9、10 次曝光之间，底图最近为第 10 帧。第 6、10 帧均未通过全主干质控。",
        ),
        synthetic=synthetic(),
        events="drops 列出原图暗带单步向左移动至少 12 原始像素的区间。agrees 要求分割也达到阈值且两端都与灰度结果一致。troughs 为局部极小值，可能比快速移动晚一步。两者都只是投影特征。",
        method="各视角使用原始曝光帧号，扫描 2.25–12 步。高通相位相关连续两次同向大移位后切开视野。在 240 像素预览左侧 x=0–59、y=90–149 的固定区域，分别提取原图暗带与分割响应的逐行首条窄带，用横坐标中位数测局部横移。区域为本例回顾选定。两个信号来自同一批图像。",
        scoring="位置先去二次趋势，速度用相邻有效曝光差分并去线性趋势。gain 为增加正余弦后相对于趋势模型的残差平方和降幅。blocked_gain 将连续两条有效观测成组留出重拟合，比较相同测试点上的预测误差。负值指更差。少于两个周期不做峰值选择和留出比较。4+8 同时拟合 4 步与 8 步。",
        controls="interior 剔除灰度和分割横移差超 4 预览像素或贴左边比例至少 20% 的帧。field 指全图逐帧幅值归一化后的去趋势能量检验。shape 比较质控通过且同模板采样重合至少 50% 的主干，centered_px 去除了平移，以原始探测器像素计，仍含转动和投影效应。",
        limitations="造影剂充盈、边缘截断、呼吸、残余视野漂移和短时间窗均可能影响节律。固定周期和其谐波可能混淆。留出仅在同一回顾性窗口内完成，无 ECG 和独立三维真值。",
        conclusion="S3 左侧暗带支持约 4 个原始曝光步的横向运动，S2 同一区域约 3 步。只能作为各自时间轴上的软先验。第 6 与 10 帧不能验证整段血管形态，更不足以将整棵树的强形变按 4 步重复。",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ARTIFACTS / "rca_g_cine_01")
    parser.add_argument(
        "--out", type=Path, default=ARTIFACTS / "rca_g_pulse_01/period.json"
    )
    args = parser.parse_args()
    result = build(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf8",
    )
    for k, v in result["views"].items():
        print(k, v["window"], v["pan"], v["gray"]["position"], v["troughs"])


if __name__ == "__main__":
    main()

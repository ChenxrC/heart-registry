"""Deterministic known-truth test of G tree association and fitting, no patient data.

Usage: python -B -X utf8 tools/rca_g_forest_synthetic.py
Only score images and the projected trunk are observed by the fitter. Branch
point correspondences, including root-to-tip depth, are held for scoring.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if __package__:
    from . import rca_g_forest as forest
else:
    import rca_g_forest as forest

CONTROLS = {
    "both": "两视角均可见",
    "occluded": "第二视角全程遮挡 B2",
    "absent": "两视角均移除 B1、B2，保留主干",
    "interrupted": "第二视角第 5–8 帧遮挡 B2，检验缺口附近的时间约束",
    "disjoint": "B2 仅出现于第一视角第 1–5 帧和第二视角第 8–12 帧，全程没有同步观测",
}


def camera(angle):
    """Synthetic pinhole, 4.2 native detector pixels/mm at the origin."""
    rotation = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    intrinsic = np.array([[2100, 0, 255.5], [0, 2100, 255.5], [0, 0, 1]])
    return intrinsic @ np.column_stack((rotation, [0, 0, 500]))


def branch(root, sign, phase):
    """Integrate unit chords, bending both laterally and in depth with fixed length."""
    s = np.arange(32) / 32 + 1 / 64
    dx = 0.22 * sign + 0.07 * np.cos(np.pi * s)
    dz = 0.07 * np.sin(np.pi * s)
    dx += 0.078 * np.sin(phase + sign * 0.4) * np.sin(np.pi * s / 2)
    dz += 0.065 * np.cos(phase - sign * 0.6) * np.sin(np.pi * s)
    dy = np.full_like(dx, sign)
    tangent = np.column_stack((dx, dy, dz))
    chord = 0.68 * tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
    return root + np.vstack((np.zeros(3), np.cumsum(chord, axis=0)))


def phantom(nt=12):
    t = np.arange(nt) * 2 * np.pi / nt
    x = np.linspace(-31, 31, 81)
    trunk = np.column_stack((x, 3 * np.cos(0.11 * x), 2 * np.sin(0.13 * x)))
    rotations = Rotation.from_euler(
        "zy", np.column_stack((0.09 * np.sin(t), 0.06 * np.cos(t)))
    ).as_matrix()
    shift = np.column_stack((2 * np.cos(t), 2.5 * np.sin(t), 1.2 * np.cos(t + 0.6)))
    moving = trunk @ rotations.transpose(0, 2, 1) + shift[:, None]
    roots = {"B1": 21, "B2": 57}
    truth, ref = {"M": moving}, {"M": trunk}
    for (k, i), sign in zip(roots.items(), (-1, 1)):
        # The reference is a single known time (t=0), and not a template
        # obtained by optimizing against later truth or observations.
        ref[k] = branch(trunk[i], sign, 0)
        local = np.array([branch(trunk[i], sign, phase) for phase in t])
        truth[k] = local @ rotations.transpose(0, 2, 1) + shift[:, None]
    return (
        forest.Layout(ref, roots),
        forest.base_tree(ref, moving, rotations, roots),
        roots,
        truth,
    )


def render(lines, rng):
    """Rasterize thin noisy Gaussian ridges on the same 240px preview as G."""
    img = np.zeros((240, 240))
    for line in lines:
        pts = forest.fit.preview(forest.fit.proj.dense(line, 0.25))
        lo = np.maximum(np.floor(pts.min(0) - 5).astype(int), 0)
        hi = np.minimum(np.ceil(pts.max(0) + 5).astype(int), 240)
        rows, cols = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
        dist = cKDTree(pts).query(np.stack((cols, rows), axis=-1))[0]
        img[rows, cols] = np.maximum(img[rows, cols], np.exp(-0.5 * (dist / 1.0) ** 2))
    return np.clip(img + rng.normal(0, 0.025, img.shape), 0, 1)


def observations(truth, cameras, case):
    """Camera 2 observes a quarter step later, with identical final time."""
    nt = len(truth["M"])
    clocks, signals = [], []
    rng = np.random.default_rng(42)
    for i in range(nt):
        for v, p in enumerate(cameras):
            w = np.zeros(nt)
            w[i] = 1
            if v and i + 1 < nt:
                w[i : i + 2] = [0.75, 0.25]
            visible = ["M"]
            if case != "absent":
                visible.append("B1")
                if case == "disjoint":
                    include = i < 5 if v == 0 else i >= 7
                else:
                    missing = case == "occluded" or (
                        case == "interrupted" and 4 <= i < 8
                    )
                    include = v == 0 or not missing
                if include:
                    visible.append("B2")
            lines = [
                forest.project(p, np.einsum("i,ijk->jk", w, truth[k])) for k in visible
            ]
            signals.append((v, i + 1, lines[0], render(lines, rng)))
            clocks.append(w)
    return np.array(clocks), signals


def rms(delta):
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=-1))))


def metrics(estimate, truth, cameras, held):
    views = [forest.project(p, estimate) - forest.project(p, truth) for p in cameras]
    return dict(
        rms_mm=rms(estimate - truth),
        rms_px=rms(np.stack(views)),
        view_rms_px=[rms(x) for x in views],
        held_rms_px=rms(forest.project(held, estimate) - forest.project(held, truth)),
    )


def evaluate(case, guarded=False):
    if case not in CONTROLS:
        raise ValueError("Unknown visibility control")
    layout, seed, roots, truth = phantom()
    cameras = [camera(-36), camera(36)]
    held = camera(82)
    clocks, signals = observations(truth, cameras, case)
    groups = forest.traces(layout, seed, cameras, clocks, signals)
    fit = forest.TreeFit(
        layout, seed, cameras, clocks, signals, groups, guarded=guarded
    )
    result, optimization = fit.solve()
    stamps = clocks @ np.arange(len(seed["M"]))
    branches = {}
    for k in truth:
        accepted = [signals[e][0] for e, branch_id in groups if k == branch_id]
        accepted_steps = [
            {
                signals[e][1]
                for e, branch_id in groups
                if k == branch_id and signals[e][0] == v
            }
            for v in (0, 1)
        ]
        # Count support on the same material samples, not just on the same limb.
        counts = {e: set(idx) for (e, key), (idx, _, _) in groups.items() if key == k}
        paired = []
        for e, ids in counts.items():
            opposite = set().union(
                *(
                    other
                    for j, other in counts.items()
                    if signals[e][0] != signals[j][0]
                    and abs(stamps[e] - stamps[j]) <= 0.80
                )
            )
            paired.append(len(ids & opposite))
        stats = dict(
            matched_views=len(set(accepted)),
            matched_exposures=len(accepted),
            counts_by_view=[accepted.count(i) for i in (0, 1)],
            paired_steps=len(accepted_steps[0] & accepted_steps[1]),
            matched_samples=sum(map(len, counts.values())),
            neighbor_supported_samples=sum(paired),
        )
        for name, estimate in [("initial", seed[k]), ("final", result[k])]:
            values = metrics(estimate, truth[k], cameras, held)
            if k == "B2" and case in ("interrupted", "disjoint"):
                gap = slice(4, 8) if case == "interrupted" else slice(5, 7)
                values["gap"] = metrics(estimate[gap], truth[k][gap], cameras, held)
            stats.update({f"{name}_{key}": value for key, value in values.items()})
        branches[k] = stats

    def check(tree):
        gap = max(
            np.linalg.norm(tree[k][:, 0] - tree["M"][:, i], axis=1).max()
            for k, i in roots.items()
        )
        lengths = np.linalg.norm(
            np.diff(layout.join(tree), axis=1)[:, layout.left], axis=2
        )
        return dict(
            max_root_gap_mm=float(gap),
            max_abs_strain=float(np.max(abs(lengths / layout.length - 1))),
        )

    return dict(
        branches=branches,
        optimization=optimization,
        truth=check(truth),
        fitted=check(result),
    )


def build():
    return dict(
        frames=12,
        views_deg=[-36, 36],
        held_view_deg=82,
        seed=42,
        method="合成主干与两支，12 个时刻。根点随已知主干刚体运动，侧支按等长弦逐段弯曲。第二视角晚 0.25 步，末帧同步。只给投影主干和带噪模拟分割响应，经真实 traces 选峰后由 TreeFit 联合拟合。",
        controls=CONTROLS,
        comparison="cases 和 guarded 使用相同随机种子、相机、时序与观测。后者对缺少邻近另一视角同点支持的匹配降权并约束远处管段接触。paired_steps 只比较帧号。neighbor_supported_samples 要求另一视角同一采样点、时差不超过 0.8 步，按观测计数。",
        error="三维 RMS 比较同一时刻、同一弧段采样点。二维 RMS 在整数时刻将已知真值和结果投影到两台相机，含遮挡部分。第三台相机全程只评分。均包含根点和未匹配的末段。",
        limits="相机、运动时序和主干起始姿态已知，只有局部弯曲、轻度噪声和受控缺失。不能用合成误差代替真实病例误差。",
        cases={case: evaluate(case) for case in CONTROLS},
        guarded={case: evaluate(case, guarded=True) for case in CONTROLS},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "artifacts/rca_g_forest_01/synthetic.json",
    )
    out = parser.parse_args().out
    result = build()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    for case in CONTROLS:
        for k, b in result["cases"][case]["branches"].items():
            g = result["guarded"][case]["branches"][k]
            print(
                case,
                k,
                b["counts_by_view"],
                b["initial_rms_mm"],
                b["final_rms_mm"],
                g["final_rms_mm"],
            )


if __name__ == "__main__":
    main()

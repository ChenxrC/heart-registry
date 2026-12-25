"""Two temporal blocks, two held camera directions. Training is isolated by exposure.

Use only the nominal XA geometry, four reviewed pairs, original segmentation and
CTA-only reference/modes. Never read a fitted camera, DTW path or movie.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import rca_g_4d_run as base
    from rca_g_cine_geometry import load_geometry
finally:
    if __package__:
        sys.path.pop(0)


fit = base.fit
CORE = tuple(base.CORE)
METHODS = (
    "fixed",
    "rigid",
    "phase",
    "local",
    "rigid_phase",
    "rigid_local",
    "phase_local",
    "joint",
)


def split(train, test):
    """Separating pair keys alone is insufficient when a frame is reused."""
    all_pairs = tuple(train) + tuple(test)
    if (
        len(train) != 2
        or len(test) != 2
        or any(len({p[v] for p in all_pairs}) != len(all_pairs) for v in (0, 1))
    ):
        raise ValueError("Expected two disjoint pairs on each side of the split")
    if any(b[v] - a[v] != 1 for a, b in (train, test) for v in (0, 1)):
        raise ValueError("Each temporal block must be consecutive")
    return train, test


def observations(z, keys, views):
    """Whitelist the input exposures. No neighbouring-frame refinement."""
    segs, scores = {}, {}
    for pair in keys:
        for v in views:
            key = (v + 2, pair[v])
            prefix = f"s{key[0]}_f{key[1]}_"
            if not bool(z[prefix + "ok"]):
                raise ValueError("Previously reviewed segmentation no longer valid")
            segs[key] = {"obs": fit.sample(fit.proj.native(z[prefix + "line"]))}
            scores[key] = z[prefix + "score"]
    return segs, scores


def marks(review, keys):
    chosen = [r for r in review["pairs"] if tuple(r["frames"]) in keys]
    roots, counts = fit.manual.parse(dict(review, pairs=chosen), keys)
    if counts["same"] != len(keys) * 2:
        raise ValueError("Expected both reviewed bifurcations in each pair")
    return {k: np.stack([roots[k]["A"], roots[k]["B"]]) for k in keys}


@dataclass
class TrainingOnly(base.Experiment):
    """Supply just this fold's inputs to Experiment.train, bypass its full-study loader."""

    x: np.ndarray
    modes: np.ndarray
    cams: list
    segs: dict
    scores: dict
    marks: dict

    def calibrate(self, train):
        needed = {(2 + v, k[v]) for k in train for v in (0, 1)}
        if (
            set(self.marks) != set(train)
            or set(self.segs) != needed
            or set(self.scores) != needed
        ):
            raise ValueError("Unexpected exposure in calibration inputs")
        if any(set(c) != {"angles", "sid", "sod", "pitch"} for c in self.cams):
            raise ValueError("Expected nominal XA cameras, without prior correction")
        anchor = self.train(train, 0.65, lock_lag=True)
        if anchor.lag != 0 or set(
            map(tuple, anchor.stats["calibration"]["train"])
        ) != set(train):
            raise ValueError("Incorrect training split or an estimated lag")
        return anchor


def predict(problem_type, x, modes, project, test, src, segs, scores):
    """No target observation or manual click (including source clicks) enters solve."""
    if src not in (0, 1):
        raise ValueError("Expected source index 0 or 1")
    expected = {(2 + src, k[src]) for k in test}
    if set(segs) != expected or set(scores) != expected:
        raise ValueError("Source-only observations required")
    cases = []
    for k in test:
        key = (2 + src, k[src])
        cases.append({src: (segs[key]["obs"], scores[key], 1.0)})
    problem = problem_type(x, modes, project, cases)
    result = {}
    for name in METHODS:
        sol = problem.solve(name)
        pts = np.asarray(sol["points"], float)
        if pts.shape != (len(test), *x.shape) or not np.isfinite(pts).all():
            raise ValueError("Missing or invalid held prediction")
        projected = np.stack([project(y) for y in pts])
        if (
            projected.shape != (len(test), 2, len(x), 2)
            or not np.isfinite(projected).all()
        ):
            raise ValueError("Invalid two-view projection")
        result[name] = (projected, bool(sol["success"]))
    return result


def score_block(predicted, test, fold, held_obs, held_marks, rows):
    """First select an arc location by the source root, then score its target transfer."""
    for src in (0, 1):
        dst = 1 - src
        for name, (predictions, ok) in predicted[src].items():
            for pair, uv in zip(test, predictions, strict=True):
                source = fit.score(uv[src], held_obs[2 + src, pair[src]]["obs"])
                target = fit.score(uv[dst], held_obs[2 + dst, pair[dst]]["obs"])
                fork = fit.root_transfer(uv, held_marks[pair], src)
                rows[name].append(
                    dict(
                        fold=fold,
                        pair=pair,
                        source=src + 2,
                        target=dst + 2,
                        success=ok,
                        source_px=source["mean"],
                        target_px=target["mean"],
                        target_line_p95_px=target["p95"],
                        target_visible=target["visible"],
                        fork_px=fork,
                    )
                )


def aggregate(rows):
    keys = {(r["pair"], r["target"]) for r in rows}
    expected = {(k, v) for k in CORE for v in (2, 3)}
    if (
        keys != expected
        or len(rows) != len(expected)
        or any(len(r["fork_px"]) != 2 for r in rows)
    ):
        raise ValueError("Missing, duplicated or incomplete held exposure")
    t = np.array([r["target_px"] for r in rows])
    forks = np.array([r["fork_px"] for r in rows])
    return dict(
        n_targets=len(t),
        n_forks=forks.size,
        n_targets_converged=sum(r["success"] for r in rows),
        source_mean_px=float(np.mean([r["source_px"] for r in rows])),
        target_mean_px=float(t.mean()),
        target_median_px=float(np.median(t)),
        target_p95_px=float(np.percentile(t, 95)),
        target_min_visible=float(min(r["target_visible"] for r in rows)),
        fork_mean_px=float(forks.mean()),
        fork_p95_px=float(np.percentile(forks, 95)),
        by_target={
            str(v): dict(
                target_mean_px=float(
                    np.mean([r["target_px"] for r in rows if r["target"] == v])
                ),
                fork_mean_px=float(
                    np.mean([r["fork_px"] for r in rows if r["target"] == v])
                ),
            )
            for v in (2, 3)
        },
        rows=rows,
    )


def paired_change(rows, reference):
    """One paired vote per time, so the two directions never count as independent."""

    def collapse(batch):
        grouped = {}
        for pair in CORE:
            active = [r for r in batch if r["pair"] == pair]
            if sorted(r["target"] for r in active) != [2, 3]:
                raise ValueError("Need both transfer directions per time")
            grouped[pair] = np.array(
                [
                    np.mean([r["target_px"] for r in active]),
                    np.mean([r["fork_px"] for r in active]),
                ]
            )
        return grouped

    actual, baseline = collapse(rows), collapse(reference)
    delta = np.stack([baseline[k] - actual[k] for k in CORE])
    return dict(
        n_pairs=len(CORE),
        target_gain_px=float(delta[:, 0].mean()),
        fork_gain_px=float(delta[:, 1].mean()),
        pairs_better_target=int(np.count_nonzero(delta[:, 0] > 1e-8)),
        pairs_better_fork=int(np.count_nonzero(delta[:, 1] > 1e-8)),
        pairs_better_both=int(np.count_nonzero(np.all(delta > 1e-8, axis=1))),
    )


def evaluate(root, review_path, problem_type):
    cine = root / "rca_g_cine_01"
    cams = json.loads((cine / "input/setup.json").read_bytes())["cams"]
    review = json.loads(review_path.read_text(encoding="utf-8-sig"))
    geo = load_geometry(root / "rca_route_01")
    x = geo.xyz_mm
    with np.load(root / "rca_g_4d_01/modes.npz", allow_pickle=False) as z:
        modes = geo.physical_delta(z["rca"])
    rows = {m: [] for m in METHODS}
    folds = []
    with np.load(cine / "segments/segments.npz", allow_pickle=False) as z:
        for fold, (train, test) in enumerate(
            ((CORE[:2], CORE[2:]), (CORE[2:], CORE[:2])), 1
        ):
            split(train, test)
            obs, prob = observations(z, train, (0, 1))
            anchor = TrainingOnly(
                x, modes, cams, obs, prob, marks(review, train)
            ).calibrate(train)
            folds.append(
                dict(
                    id=fold,
                    train=train,
                    test=test,
                    calibration_converged=bool(
                        anchor.stats["calibration"]["converged"]
                    ),
                    anchor_at_bound=bool(anchor.stats["at_bound"]),
                )
            )
            frozen = {}
            # Separate problem instances and source data in each direction.
            for src in (0, 1):
                src_obs, src_prob = observations(z, test, (src,))
                frozen[src] = predict(
                    problem_type, x, modes, anchor.project, test, src, src_obs, src_prob
                )
            score_block(
                frozen,
                test,
                fold,
                observations(z, test, (0, 1))[0],
                marks(review, test),
                rows,
            )
    return dict(
        protocol="同一 G 组四对既知配对，连续两对训练、另两对留出，前后互换。每折仅用训练对的原始主干及人工根点，从名义几何重新校正 S3 和共享 CTA 位姿，再以训练对拟合共享刚体微调。固定时差为零，不复用旧机位、整段拟合或 DTW 路径。每个方向仅用留出对的单侧主干与分割响应估计运动，预测冻结后评另一侧。",
        units="原始 512 像素网格。每张目标侧实拍图等权，主干为可见投影和 XA 提取线双向平均最近距离。target_p95_px 对 8 张图的均距取 95 分位，target_line_p95_px 在单图内对双向样点取 95 分位。分叉按 A、B 顺序，先用源侧点击选投影主干弧长，再将同一位置转至对侧计算欧氏距离。",
        limitations=[
            "同一病例、邻近时相和已知配对，仅检验条件性对侧预测。无法据此验证 DTW、绝对心动时相、三维位置或外部病例表现。",
            "两方向共 8 张目标图、16 次分叉迁移，来自 4 个时刻的 8 组对应点，双向结果相关。分叉迁移利用源侧人工点击，未核实 CTA 侧支的解剖身份。",
            "复用已有的 XA 分割与模板（S2 第 11 帧、S3 第 25 帧，均在四对之外）。原始提取线并非独立人工真值。困难配对 10 / 15 不在这四对中。",
            "各方法均沿用训练折确定的相机和共享姿态；两帧预测不能验证长程运动稳定性。未收敛的有限输出保留计分并标记。",
        ],
        paired_change="相对于 fixed 的均距下降量，正数表示改善。同一时刻先平均两方向，对分叉还平均 A 和 B，按四个时刻统计改善数。仅作描述。",
        folds=folds,
        models={
            m: dict(aggregate(rr), vs_fixed=paired_change(rr, rows["fixed"]))
            for m, rr in rows.items()
        },
    )


if __name__ == "__main__":
    import rca_g_decomp as d

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "artifacts",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    parser.add_argument(
        "--review", type=Path, default=Path.home() / "Downloads/rca_g_fork_review.json"
    )
    args = parser.parse_args()
    root = args.artifacts.resolve()
    with threadpool_limits(limits=1):
        report = evaluate(root, args.review, d.Problem)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    out = root / "rca_g_decomp_01" / "validation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text + "\n", encoding="utf8")
    for k, v in report["models"].items():
        print(
            k,
            *(
                round(v[key], 3)
                for key in (
                    "source_mean_px",
                    "target_mean_px",
                    "fork_mean_px",
                    "target_min_visible",
                )
            ),
            v["n_targets_converged"],
        )

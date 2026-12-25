"""Generate the frozen A/B XA background and synthetic geometry report."""
import argparse
import csv
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_json_snapshot, reserve_output, sha256, write_json,
)
from ctdr_pipeline.heart_mesh_motion.xa_pose import POSE_EDGES, pose_check
from ctdr_pipeline.heart_mesh_motion.xa_pose_sim import pose_benchmark
from tools.collect_rca_pose import request
from .shade_rca_phase_report import fmt, table


def _unchanged(old, new):
    """Every previously measured field must recur, including nested pair data."""
    if type(old) is not type(new):
        return False
    if isinstance(old, dict):
        return all(k in new and _unchanged(v, new[k]) for k, v in old.items())
    if isinstance(old, list):
        return len(old) == len(new) and all(_unchanged(x, y) for x, y in zip(old, new))
    return old == new


def _sanity(groups):
    # The interpretation in this report is specific to experiment 01.
    a, b = groups["A"], groups["B"]
    if (a["order"] != [1, 3, 2] or b["order"] != [3, 5, 4]
            or any(g["repeat"]["accepted_pairs"] != sum(bool(p["accepted"])
                for p in g["repeat"]["pairs"]) for g in (a, b))
            or not a["repeat"]["triangles"]
            or any(g[k]["status"] != "insufficient_matches" for g in (a, b) for k in ("fit", "patch_fit"))
            or any(g[k] is not None for g in (a, b) for k in ("corrected", "patch_corrected"))
            or any(p["count"] for g in (a, b) for k in ("matches", "patch_matches") for p in g[k])
            or any(p["shuffles"] != 999 for g in (a, b) for p in g["probes"])
            or any(len(g["probes"]) != len(POSE_EDGES) for g in (a, b))
            or any(not 0 <= p["hits"] <= p["held"] for g in (a, b) for p in g["probes"])
            or any(not 0 <= r["hits"] <= r["held"] for g in (a, b)
                   for p in g["repeat"]["pairs"] for r in p.get("replication", []))):
        raise ValueError("The interpretation must be reviewed for different outcomes")


def render(groups, frames, synthetic):
    _sanity(groups)
    repeat, loops, original, features, probes, repeats, sim = [], [], [], [], [], [], []
    export = [["组别", "实验", "对象", "指标", "数值"]]

    def record(lab, study, name, data, fields):
        for key in fields.split():
            value = data.get(key)
            if value is not None and type(value) not in (float, int, bool):
                raise ValueError("Only numeric summaries allowed")
            export.append([lab, study, name, key, value])

    for lab, g in groups.items():
        order = g["order"]
        views = [f"S{s} F{f}" for s, f in zip(order, frames[lab])]
        source = f"{views[0]} ＋ {views[1]} → {views[2]}"
        p1, p2 = g["original"]
        original.append([lab, source, fmt(p1["error_px"]), fmt(p2["error_px"]),
                         fmt(p1["gap_model_mm"]), fmt(p2["gap_model_mm"])])
        for n, p in enumerate(g["original"], 1):
            record(lab, f"原始 P{n}", source, p, "error_px gap_model_mm")

        def probe_row(name, probe, is_repeat=False):
            target = repeats if is_repeat else probes
            target.append([lab, name, probe["fit"], f'{probe["hits"]} / {probe["held"]}',
                           fmt(probe["null95"], 0), fmt(probe["tail"], 3)])
            record(lab, "重复采集复验" if is_repeat else "极线检查", name, probe,
                   "fit held hits shuffles null95 tail")

        for ix, (i, j) in enumerate(POSE_EDGES):
            name = f"S{order[i]} → S{order[j]}"
            sift, patch = g["matches"][ix], g["patch_matches"][ix]
            features.append([lab, name, f'{sift["early_matches"]} / {sift["late_matches"]}',
                             sift["count"], patch["mutual"], patch["repeatable"], patch["count"]])
            record(lab, "SIFT", name, sift, "early_matches late_matches count")
            record(lab, "图块", name, patch, "mutual distinct refined repeatable context count")
            probe_row(name, g["probes"][ix])

        for p in g["repeat"]["pairs"]:
            name = f'S{p["b"]} → S{p["a"]}'
            ncc = " → ".join(fmt(p[k], 3) for k in ("before_ncc", "coarse_ncc", "after_ncc"))
            checks = f'{p["agree_5px"]} / {p["check_count"]}' if p["accepted"] else "—"
            repeat.append([lab, name, "通过" if p["accepted"] else "未通过", fmt(p["magnitude_px"]),
                           fmt(p["scale"], 4), ncc if p["accepted"] else "—", fmt(p["closure_px"]),
                           checks, fmt(p.get("check_median_px"))])
            record(lab, "重复角度", name, p, "accepted magnitude_px scale held before_ncc coarse_ncc "
                   "after_ncc closure_px scale_error check_count agree_5px check_median_px")
            for i, test in enumerate(p.get("replication", [])):
                probe_row(f"S{order[i]} → S{p['b']}（映回 S{p['a']}）", test, True)
        for tri in g["repeat"]["triangles"]:
            name = " · ".join("S"+s for s in tri["series"])
            loops.append([lab, name, fmt(tri["rms_px"]), fmt(tri["worst_px"]),
                          "通过" if tri["consistent"] else "未通过"])
            record(lab, "三角闭环", name, tri, "rms_px worst_px consistent")
        for m in synthetic[lab]:
            sim.append([lab, m["per_pair"], f'{m["passed"]} / {m["trials"]}',
                        f'{fmt(m["before_px"])} → {fmt(m["after_px"])}',
                        f'{fmt(m["before_3d_mm"])} → {fmt(m["after_3d_mm"])}',
                        fmt(m["after_3d_p95_mm"]), fmt(m["worst_offset_median_px"]),
                        fmt(m["worst_offset_p95_px"])])

    worst = max(t["worst_px"] for t in groups["A"]["repeat"]["triangles"])
    a = groups["A"]["repeat"]
    passed = sum(bool(t["consistent"]) for t in a["triangles"])
    usable = sum(bool(row[3] or row[6]) for row in features)
    parts = [f"""<div class="cards">
<article>A 组近同角度双向对齐<strong>{a["accepted_pairs"]} / {len(a["pairs"])}</strong><small>通过数 / 全部采集对数</small></article>
<article>A 组最差三角闭环误差<strong>{worst:.2f} px</strong><small>{passed} / {len(a["triangles"])} 个三角环通过闭环检验</small></article>
<article>存在跨角度候选的组合<strong>{usable} / {len(features)}</strong><small>候选点对仍需检查空间分布和稳定性</small></article>
</div>"""]

    def section(title, intro, cols, rows, note):
        parts.append(f"<section><h2>{title}</h2><p>{intro}</p>"+table(cols, rows)
                     +f'<p class="note">{note}</p></section>')

    section("01　原始机位能否预测第三幅图像中的分叉？",
            "固定人工确认的帧和两处分叉，用前两幅图三角重建，投到箭头右侧的第三幅图。两处分叉都没有用于本轮相机拟合。"
            "由于跨角度背景校正未通过，当前仍采用下表的原始结果。",
            ["组", "重建视图 → 检验视图", "P1 回投 px", "P2 回投 px", "P1 射线间隙 mm", "P2 射线间隙 mm"],
            original, "S 表示序列，F 为从 1 开始的帧号。回投误差是预测和人工标点在原片上的距离，"
            "可能同时受机位、心动时相和标注偏差影响。两条射线的最近距离以模型毫米表示，不能据此推断患者真实三维定位误差。")
    section("02　相近角度下，背景平移与倍率能否重复测出？",
            "每一对都独立计算两个方向。用前半段的部分区域拟合，后半段的其他区域检验。"
            "下表列出检验区归一化互相关（NCC）的中位数，越高表示局部背景越相似。"
            "近角度的二维偏移可能包含床位、体动和投影变化，不能直接转给其他角度。",
            ["组", "投照", "双向", "平移量 px", "倍率", "NCC 初始 → 粗调 → 精修", "往返 px", "≤5 px 点对", "点对中位差 px"],
            repeat, "初始只补偿名义倍率。往返误差为两个方向中较大的均方根误差。另用未参与拟合的图块点对交叉检查，"
            "两种方法共享原始影像。破折号表示无可报告结果。")
    section("03　绕三个序列一圈后能否回到原位？",
            "对每组三个序列分别从三个起点正反向走一圈，检查图像中心及横纵各偏移 128 px 的四个角点。"
            "仅当六条路径的均方根误差都不超过 6 px 时，该组闭环通过。",
            ["组", "近角度三序列", "六条路径总体 RMS px", "最差路径 RMS px", "闭环"], loops,
            "闭环只检验二维变换之间的自洽程度。多个变换仍可能共享同一偏差，不能证明它们对应同一块骨骼。")
    section("04　跨角度为什么没有更新相机？",
            "第一种方法用 SIFT 特征检查前后半段能否匹配到相同位置。第二种方法用图块互相匹配，复核前后半段后，"
            "再核对周围更大范围的纹理。对比两种方法保留下来的点对数量。",
            ["组", "视角", "SIFT 前 / 后半段", "SIFT 保留", "图块双向", "图块前后可复现", "周围复核后保留"],
            features, "校正模型固定第一视角及三台相机的角度，只估计另外两幅图各自的二维偏移。"
            "每一对至少需要 12 个拟合点和 8 个留出点，再检验覆盖、稳定性和留出误差。本轮未达到数量要求，尚无完整六自由度位姿解。")
    probe_head = ["组", "视角", "拟合点", "命中 / 留出", "打乱命中数 P95", "单侧置换 p"]
    section("05　放宽图块筛选后，能否发现几何信号？",
            "将周围纹理复核前的候选按间距去重并分区，在拟合区找最常见的带符号极线残差。"
            "留出区残差落在该值 ±3 px 内计作命中。每对视角打乱对应关系 999 次，每次重新拟合并统计命中数。",
            probe_head, probes, "命中数与留出数量应结合置换检验解读。"
            "置换 p 包含原始样本，表示随机对照中命中数至少同样多的比例，未做多重比较校正。"
            "少数点支持相近残差，不能确定对应结构或推算二维偏移。")
    section("06　A 组 S3 → S2 的信号能否在重复采集中复现？",
            "固定 S2 上拟合的残差峰，将其他近角度采集映回 S2，再检查留出区。"
            "S1 同步作对照。复验中的 999 次打乱也沿用原残差峰。",
            probe_head, repeats, "重复采集共享第一视角，不能把结果当作彼此独立的患者证据。"
            "缺少合格的重复采集时无法做同样复验。仅凭局部残差峰不更新机位。")
    section("07　已知真值时，校正算法能恢复多少？　<mark>仅仿真</mark>",
            "沿用 A、B 两组的名义几何，生成带已知偏移的静态三维点。拟合点加入标准差 0.5 px 的噪声，约一成随机错配。"
            "每档 30 次试验，另用 12 个无噪声目标检验。下表只统计通过全部检查的试验。",
            ["几何", "点数 / 视角对", "通过 / 总数", "回投前 → 后 px", "三维前 → 后 mm",
             "三维校正后 P95 mm", "最大偏移误差 px", "最大偏移误差 P95 px"], sim,
            "每次取 12 个目标误差的中位数，偏移误差取各相机中最大的一个。各列再跨试验取中位数或第 95 百分位（P95）。"
            "低回投误差仍可能伴随三维偏差。仿真未加入心脏运动和角度误差，不能将结果当作 A、B 的实测精度。")
    return "".join(parts), export


def run(root, dest):
    inputs = [root/f"rca_pose_summary_0{i}.json" for i in range(1, 5)]
    template = Path(__file__).with_name("rca_pose_report.html")
    parent = root/"rca_dual_result_01/report.json"
    geometry = root/"rca_second_branch_01/geometry.js"
    frozen = {p: sha256(p) for p in (parent, geometry, template)}
    runs = []
    for path in inputs:
        r, frozen[path] = read_json_snapshot(path)
        if (r["schema"] != "xa-pose-summary-v1" or set(r["groups"]) != {"A", "B"}
                or r["parent_sha256"] != frozen[parent]):
            raise ValueError("Unexpected report source")
        runs.append(r["groups"])
    groups = runs[-1]
    if not all(_unchanged(old, groups) for old in runs[:-1]):
        raise ValueError("Measurements changed between runs")
    plan, source = request(root)
    if source != frozen[parent]:
        raise ValueError("Different source markings")
    synthetic, frames = {}, {}
    for spec in plan.values():
        label = spec["label"]
        selected = [spec["runs"][str(s)] for s in spec["order"]]
        cams = [r["camera"] for r in selected]
        frames[label] = [r["frame"] for r in selected]
        baseline = pose_check(cams, [r["points"] for r in selected], np.zeros((3, 2)))
        if spec["order"] != groups[label]["order"] or any(
                abs(p[k] - old[k]) > 1e-5 for p, old in zip(baseline, groups[label]["original"])
                for k in p):
            raise ValueError("Original reprojection differs")
        synthetic[label] = pose_benchmark(cams)
    body, csv_rows = render(groups, frames, synthetic)
    raw = template.read_text(encoding="utf8")
    if raw.count("<!--REPORT-->") != 1:
        raise ValueError("Unexpected template")
    assert_unchanged(frozen)
    out = reserve_output(list(frozen), dest)
    (out/"index.html").write_text(raw.replace("<!--REPORT-->", body), encoding="utf8")
    with (out/"metrics.csv").open("x", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(csv_rows)
    write_json(out/"simulation.json", {"schema": "xa-pose-simulation-v1", "groups": synthetic})
    assert_unchanged(frozen)
    write_json(out/"checkpoint.json", {p.name: sha256(p) for p in [*frozen, *out.iterdir()]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    run(**vars(parser.parse_args()))

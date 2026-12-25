"""Publish only approved, de-identified group summaries. No images or tracks."""
import argparse
import csv
from html import escape
from pathlib import Path

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_json_snapshot, reserve_output, sha256, write_json,
)


def fmt(x, places=2):
    return "—" if x is None else f"{x:.{places}f}"


def ordered(g, values, series=False):
    if values is None:
        return "—"
    return " / ".join(("S" if series else "")+str(v) for _, v in sorted(zip(g["order"], values)))


def table(head, rows):
    def row(cells, tag):
        return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in cells) + "</tr>"
    return ('<div class="scroll"><table><thead>'+row(head, "th")+'</thead><tbody>'
            + "".join(row(r, "td") for r in rows)+"</tbody></table></div>")


def render(groups):
    body = []
    rows, pairs, tests, controls, tracks, candidates = [], [], [], [], [], []
    export = []
    for label, g in groups.items():
        order = ordered(g, g["order"], True)
        initial = g["baseline"]
        rows.append([label, order, "人工原帧", ordered(g, g["original"]), "—", "—",
                     fmt(initial["p1_px"]), fmt(initial["frozen_shift_p1_px"])])
        for method, r in [("全序列", g), ("短窗", g["local"])]:
            phase = r["phase"]
            m = r["selected"] or {}
            paired = r["paired"]["p1_px"]
            rows.append([label, order, method, ordered(g, r["frames"]),
                         f'{phase["cycle_consistent"]} / {phase["common"]}',
                         r["aggregate"]["p1_px"]["count"], fmt(m.get("p1_px")),
                         fmt(m.get("frozen_shift_p1_px"))])
            pairs.append([label, method, paired["n"], fmt(paired.get("fixed_median_px")),
                          fmt(paired.get("dtw_median_px")), fmt(paired.get("median_gain_px"))])
            tests.append([label, method, r["sensitivity"][0]["count"], phase["cycle_consistent"],
                          r["sensitivity"][1]["count"], r["aggregate"]["refit_p2_p1_px"]["count"]])
            export.append([label, method, order, ordered(g, r["frames"]), phase["common"],
                           phase["cycle_consistent"], r["aggregate"]["p1_px"]["count"],
                           m.get("p1_px"), m.get("frozen_shift_p1_px"), paired["n"],
                           paired.get("fixed_median_px"), paired.get("dtw_median_px")])
        for s, info, short in sorted(zip(g["order"], g["series"], g["local"]["tracking"])):
            tracks.append([label, f"S{s}", info["n"], *info["accepted_pts"], info["accepted_both"],
                           f'{short["both"]} / {short["count"]}', f'{info["stable"]} / {info["n"]}'])
        for s, w in g["wide"].items():
            ref = g["controls"][s]["ref"]
            controls.append([label, f"S{s} → S{ref}", "通过" if w["reciprocal"] else "未通过",
                             fmt(w["magnitude_px"]) if w["reciprocal"] else "—",
                             fmt(w["closure_px"]), f'{w["support"]} / {w["held"]}',
                             fmt(w["before_ncc"], 3)+" → "+fmt(w["after_ncc"], 3)])
        for row in g["local"]["adjacent_complete"]:
            for name, m in [("直接跟踪", row["direct"]), ("短窗跟踪", row["short"])]:
                candidates.append([label, order, ordered(g, row["frames"]), name, fmt(m["p1_px"]),
                                   fmt(m["frozen_shift_p1_px"]), fmt(m["refit_p2_p1_px"])])
    def section(name, info, headers, values, note=""):
        body.append(f"<section><h2>{name}</h2><p>{info}</p>"+table(headers, values)
                    +(f'<p class="note">{note}</p>' if note else "")+"</section>")
    section("首选帧与可评价数量",
            "帧号从 1 开始，按序列号递增排列。每组用首尾两个视角重建，回投到中间视角。最后两列只评价该行首选帧的原分叉 P1，单位为原片像素。空缺表示无法测量。",
            ["组","序列顺序","方案","帧号","一致 / 共同候选","P1 可测组数","未平移","沿用原平移"], rows,
            "两组均沿用原人工帧的 P2 投影平移量。冻结平移用于比较时序变化，未更新相机。全序列和短窗首选帧由运动信号决定，未使用回投误差择帧。")
    section("同一参考帧上的配对比较",
            "固定帧差按原标注的相对帧号同步推进。只比较两种方法都能跟踪 P1 的同一参考时刻，使用未平移的投影误差中位数。正值代表 DTW 误差更小。",
            ["组","方案","可配对数","固定帧差 px","DTW px","逐对改善的中位数 px"], pairs,
            "这里统计全部通过跟踪的候选，可能与首选帧不同。样本极少，无法推断哪种方法普遍更好。")
    if candidates:
        section("相邻帧复核 · 事后检查",
                "冻结短窗首选的两个重建帧，只将第三幅前后各移动一帧。列出至少一套跟踪能同时测量两处分叉的组合。两套跟踪共享原始图像与人工起点。",
                ["组","序列顺序","帧号","方法","原始 P1","沿用原平移","按新 P2 重估"], candidates,
                "后 3 列均为 P1 误差，单位 px。相邻帧是在查看主分析后检查的，只能作为人工复核候选。重新拟合需要 P2 也通过跟踪，不能把最小值当作 DTW 精度。")
    section("重复角度的背景一致性",
            "先做局部块匹配，再用大视野搜索平移和倍率。宽范围检验在前半段拟合，使用后半段的其他区域检验，最后反向复算。下表只对通过双向检验的结果报告位移大小。",
            ["组","重复投照","双向检验","平移模长 px","往返误差 px","支持块 拟合 / 留出","留出相关性 前 → 后"], controls,
            "背景可能包含多种静态结构。相近机位的位移不能直接用于不同角度。"+
            "、".join(f'{k} 组跨角度三视图闭合点 {v["cross_angle"]["cycles"]} 个' for k,v in groups.items())+
            "。目前没有独立的跨角度机位校正结果。")
    section("逐段跟踪覆盖",
            "直接跟踪用初始模板独立寻找各帧的同一分叉。短窗跟踪仅检查原帧前后各五帧，允许经过一次邻帧中继。表内通过数包含人工原帧，背景列是每段内部可估计漂移的帧数。",
            ["组","序列","总帧","直接 P1","直接 P2","直接双点","短窗双点","段内背景"], tracks)
    section("跳帧代价敏感性",
            "表中为三视角一致的候选数量，主分析使用 0.34。末列要求主分析的两个分叉都可在三个视角定位。",
            ["组","范围","0.25","0.34","0.45","双点可测组数"], tests,
            "匹配采用 partial_dtw。每次以第一幅重建图为参考，另两幅之间直接匹配的结果须与经参考图得到的结果相差不超过一帧。运动特征来自分叉遮罩之外的图像自相似度和纵向位移。短窗另加相对原帧的软约束，属于追加分析。")
    return "".join(body), export


def run(root, dest, summary=None):
    files = [summary] if summary else [root/f"rca_phase_summary_0{i}.json" for i in range(1, 4)]
    frozen = {}
    runs = []
    for path in files:
        record, frozen[path] = read_json_snapshot(path)
        if record["schema"] != "xa-motion-summary-v1" or set(record["groups"]) != {"A","B"}:
            raise ValueError("Unexpected summary")
        runs.append(record)
    parent = root/"rca_dual_result_01"/"report.json"
    frozen[parent] = sha256(parent)
    if any(r["parent_sha256"] != frozen[parent] for r in runs):
        raise ValueError("Different source markings")
    groups = runs[-1]["groups"]
    for k, g in groups.items():
        for prior in runs[:-1]:
            if any(g[x] != prior["groups"][k][x] for x in ("baseline","phase","paired","frames","aggregate")):
                raise ValueError("Primary measurement changed")
        if len(runs) == 3:
            short = runs[1]["groups"][k]["local"]
            if any(g["local"][x] != v for x,v in short.items()):
                raise ValueError("Short-window comparison changed")
    body, rows = render(groups)
    template = Path(__file__).with_name("rca_phase_report.html")
    raw, frozen[template] = template.read_text(encoding="utf8"), sha256(template)
    out = reserve_output(files+[parent,template], dest)
    (out/"index.html").write_text(raw.replace("<!--REPORT-->", body), encoding="utf8")
    with (out/"metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([["组","范围","序列","首选帧","共同候选","一致候选","可评价P1",
                                  "首选P1原始px","首选P1固定平移px","配对数","配对固定帧差中位数px",
                                  "配对DTW中位数px"], *rows])
    assert_unchanged(frozen)
    write_json(out/"checkpoint.json", {p.name:sha256(p) for p in [*files,*out.iterdir()]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--summary", type=Path, help="One complete summary, without replication checks")
    run(**vars(parser.parse_args()))

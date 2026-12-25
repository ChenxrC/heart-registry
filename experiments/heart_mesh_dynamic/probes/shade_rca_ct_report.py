"""Publish a de-identified CT-to-XA calibration and rejection report."""
import argparse
import csv
from pathlib import Path

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_json_snapshot, reserve_output, sha256, write_json,
)
from tools.collect_rca_ct_pose import request, ct_code
from .shade_rca_phase_report import fmt, table
from .shade_rca_pose_report import _unchanged


def render(groups, controls):
    standard, repeats, comparisons, anchored, export = [], [], [], [], []
    export.append(["组","实验","对象","指标","数值"])

    def numbers(lab, name, record, data):
        for metric, value in data.items():
            if isinstance(value, (int,float)) and metric != "series":
                export.append([lab,name,record,metric,value])

    for lab in ("A","B"):
        g = groups[lab]
        p = g["projection"]
        if (not g["eligible"] or g["status"] != "name_birth_date_research_only"
                or p["status"] != "completed" or p["background_pass"] or p["joint"]["background_pass"]
                or p["original"] != controls[lab]["original"]):
            raise ValueError("Unexpected cohort or baseline")
        for row in p["views"]:
            obj = f'S{row["series"]}'
            numbers(lab,"独立",obj,row)
            standard.append([lab+" · "+obj,fmt(row["held_before"],3),fmt(row["held_after"],3),
                             fmt(row["split_lateral_mm"]),fmt(row["split_axial_mm"]),
                             "通过" if row["passed"] else "未通过"])
        for r in p["repeats"]:
            obj = "S"+str(r["series"])
            q = r["quality"]
            numbers(lab,"重复视角",obj,q)
            numbers(lab,"位移复验",obj,r)
            repeats.append([obj+" → S2",fmt(q["held_after"],3),fmt(q["split_lateral_mm"]),
                            fmt(q["split_axial_mm"]),fmt(r["drr_rms_px"]),
                            "通过" if q["passed"] else "未通过"])
        models = [("原始机位",p["original"]),("各视角独立平移",p["trial"]),
                  ("共享位置＋小幅平移",p["joint"]["trial"])]
        for r in p["joint"]["views"]:
            numbers(lab,"共享位置","S"+str(r["series"]),r)
        if p["anchored"]:
            a = p["anchored"]
            if a["background_pass"]:
                raise ValueError("Review interpretation")
            models.append(("固定 S2",a["trial"]))
            for r in a["views"]:
                obj = "S"+str(r["series"])
                numbers(lab,"固定 S2",obj,r)
                anchored.append([obj,fmt(r["held_after"],3),fmt(r["split_lateral_mm"]),
                                 fmt(r["split_axial_mm"]),fmt(r["residual_mm"]),
                                 "通过" if r["passed"] else "未通过"])
        for idx,(model,pair) in enumerate(models):
            if pair is None:
                raise ValueError("Invalid geometry")
            for i,e in enumerate(pair):
                numbers(lab, model, "P"+str(i+1), e)
            comparisons.append([lab+" · "+model, *(fmt(e["error_px"]) for e in pair),
                                *(fmt(e["gap_model_mm"]) for e in pair), "保留作对照" if idx==0 else "拒绝"])
    if (not standard or not repeats or not anchored
            or any(r[4] == "—" for r in repeats)):
        raise ValueError("Mismatch with the reported outcomes")
    if any(err["error_px"] <= orig["error_px"] for g in groups.values()
           for p in [g["projection"]] for candidate in (p,p["joint"],p["anchored"]) if candidate
           for err,orig in zip(candidate["trial"],p["original"])):
        raise ValueError("Review a possible improvement")

    body = """<header><div class="wrap"><nav><b>RCA &nbsp; / &nbsp; CT × XA &nbsp; · &nbsp; 相机校正 02</b>
<div><a href="../rca_pose_01/index.html">XA 背景实验 ↗</a><a href="../rca_camera_02/index.html">原始 3D 机位 ↗</a></div></nav>
<h1>CT 骨性投影与 XA 机位校正复验</h1>
<p>分别检查背景稳定性和第三视角分叉回投。未满足联合条件时保留原始机位。</p></div></header>
<main class="wrap"><div class="cards">
<article>主视角独立复验<strong>""" + f'{sum(r[-1] == "通过" for r in standard)} / {len(standard)}' + """</strong><small>通过数 / 全部视角数</small></article>
<article>近同角度位移差<strong>""" + f'{min(float(r[4]) for r in repeats):.2f}–{max(float(r[4]) for r in repeats):.2f} px' + """</strong><small>CT 预测与 XA 实测的二维变换差</small></article>
<article>三视角校正<strong>""" + f'{sum(g["projection"]["background_pass"] for g in groups.values())} / {len(groups)} 组' + """</strong><small>背景通过组数，患者三维定位真值仍未知</small></article></div>
<section><h2>01　能否预测未参与三角重建的视角？</h2>
<p>固定人工确认的帧。每组用两幅输入图预测第三幅的分叉位置。校正不使用 P1、P2 或 DTW 选帧。</p>"""
    body += table(["组别与方案","P1 回投 px","P2 回投 px","P1 射线间距 mm","P2 射线间距 mm","处理"],comparisons)
    body += """<div class="tip">请对照两条重建射线的间距和第三视角的回投误差。两者可能向相反的方向变化。</div>
<p class="note">像素以 512 × 512 原片为准。射线间距为模型内两条射线间的最短距离。回投误差同时受机位、标注、呼吸与心动时相影响，无法直接换算为患者三维定位误差。三组方案中，固定 S2 仅对满足重复视角条件的 A 组试验。</p></section>
<section><h2>02　哪些视角能重复对齐 CT？</h2><p>固定角度和焦距，独立估计每个视角的三维平移。用前半段的一半图块拟合，在后半段的互补图块计算归一化互相关（NCC，越高越好）。再交换训练与复核区域，比较两次估计的横向和沿射线方向的差异。</p>"""
    body += table(["组别与视角","留区 NCC 初始","留区 NCC 校正后","横向差 mm","轴向差 mm","复验"],standard)
    body += """<p class="note">本实验使用的筛选条件为训练与留区 NCC 均至少 0.20，留区提升至少 0.06，横向差不超过 2 mm，轴向差不超过 10 mm，解未触及搜索边界。这些经验阈值仅用于决定是否继续试验。</p></section>
<section><h2>03　用重复采集检验 A 组 S2</h2>
<p>每次采集独立与 CT 对齐，再分别对两幅 CT 投影和两段实际 XA 估计二维缩放与平移。用中心和四角共五个位置比较两种变换的均方根差。拟合 CT 时未使用这项差值。</p>"""
    body += table(["重复采集","留区 NCC","横向差 mm","轴向差 mm","二维变换差 px","CT 复验"],repeats)
    body += """<p class="note">即使二维变换差很小，也须检查沿射线的深度稳定性。相近投影方向的一致性只支持局部使用。</p>
<h3>固定 S2 后再校正另外两个方向</h3><p>以 S2 对齐的位置作为共同中心，S1 和 S3 各自最多附加 12 mm 的横向平移，位移幅度越大惩罚越高。两次拟合各自使用对应分区的 S2 解。</p>"""
    body += table(["视角","留区 NCC","横向差 mm","轴向差 mm","附加移动 mm","复验"],anchored)
    body += """</section><section><h2>04　接下来优先做什么？</h2><p>优先为 A 组 S1、S3 寻找可辨认的静态骨性参照，或引入夹角较小的中间采集连接到 S2。用独立参照核对投影方向和相机转角，继续保留两处分叉作检验。其他组按同样规则复核。</p>
<p>在留出背景、重复采集和第三视角回投同时改善之后，再固定相机并评估心动时相。当前没有把几何误差转交给时相或心脏形变模型。</p>
<details><summary>研究配对、计算方式及适用范围</summary>
<p>两组目标 CT 序列与对应 XA 检查的姓名、出生日期在服务器内一致，未发现共同的检查标识、空间参考标识或明确的序列引用。缺少统一患者编号核验，不能排除同名同生日。仅用于研究。</p>
<p>CT 沿法线的实际采样步长根据各层位置计算，逐层复查。肺部气体分布仅用于估计初始中心。以 145 HU 为下限对高密度体素加权，通过透视投影生成 128 × 128 的近似骨性 DRR，可能包含增强组织。XA 使用分时段的亮度分位图减弱流动造影剂影响。</p>
<p>共享方案先在三个视角间求共同平移，再允许受限横向移动。共同平移本身不会改变相机间的相对几何。全程固定机架角与内参，沿用 810 mm 源至参考中心的模型假设，尚未求解完整六自由度外参。固定 S2 为后续探索性试验，与前面方案共用同一批观察。</p></details></section></main>
<footer class="wrap">仅用于研究。未输出患者坐标、影像或身份字段。 &nbsp; <a href="metrics.csv">实测数据表 ↓</a></footer></body></html>"""
    return body, export


def run(root, dest):
    frozen, runs = {}, []
    for n in (1,3,4,5):
        path = root/f"rca_ct_pose_summary_{n:02}.json"
        record, frozen[path] = read_json_snapshot(path)
        runs.append(record)
    summary = root/"rca_pose_summary_04.json"
    control, frozen[summary] = read_json_snapshot(summary)
    plan, parent = request(root)
    _, hashes = ct_code(plan, "", project=True)
    groups = runs[-1]["groups"]
    if (runs[-1]["code_sha256"] != hashes or control["parent_sha256"] != parent or
            any(rec["parent_sha256"] != parent or not _unchanged(rec["groups"],groups) for rec in runs)):
        raise ValueError("Inconsistent source or repeated measurements")
    template = Path(__file__).with_name("rca_pose_report.html")
    frozen[template] = sha256(template)
    raw = template.read_text(encoding="utf8").split("<header>")[0]
    raw = raw.replace("<title>右冠三视角 · 相机校正验证</title>","<title>右冠三视角 · CT 骨性投影校正</title>")
    body, rows = render(groups,control["groups"])
    assert_unchanged(frozen)
    out = reserve_output(list(frozen),dest)
    (out/"index.html").write_text(raw+body, encoding="utf8")
    with (out/"metrics.csv").open("x", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    assert_unchanged(frozen)
    write_json(out/"checkpoint.json", dict(files={p.name:sha256(p) for p in [*frozen,*out.iterdir()]},
               camera_updated=False, phase_updated=False, patient_3d_tre_mm=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    run(**vars(parser.parse_args()))

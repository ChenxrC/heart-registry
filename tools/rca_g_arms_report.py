"""Offline, case-specific G RCA candidate report. Numerical inputs are local artifacts."""

import argparse
import json
from pathlib import Path
from html import escape


def count(stat):
    if not stat["eligible"]:
        return "不可评"
    return f"{stat['supported']} / {stat['eligible']}"


def link(b, step=None, right=False):
    return f"cine.html?branch={b['id']}&amp;step={step or b['review']}" + (
        "&amp;right=1" if right else ""
    )


def build(folder):
    g = json.loads((folder / "summary.json").read_bytes())
    w = json.loads((folder / "window.json").read_bytes())
    arms = {b["id"]: b for b in g["branches"]}
    if list(arms) != ["D1", "B1", "B2", "B3", "B4", "B5"] or g["steps"] != 36:
        raise ValueError(
            "This interpretation is specific to the reviewed G candidate set"
        )
    d = arms["D1"]
    side = arms["B4"]
    manual = [r["pair"] for r in side["xa"]["manual"]["rows"] if r["strict_both"]]
    automatic = [r["pair"] for r in side["xa"]["rows"] if r["supported"]]
    if (
        manual != [[12, 19], [13, 20]]
        or automatic != [[10, 16], [15, 22]]
        or any(
            q["tail"]["both"]["supported"]
            for q in [w, *w["sides"].values(), *[b["xa"] for b in arms.values()]]
        )
    ):
        raise ValueError("Update the interpretation after changing the evidence")
    trunk = g["trunk_mm"]
    length = d["qc"]["length"]
    notes = {
        "D1": "45% 和 69% 都能找回起始段。69% 映射末端的 12 个采样点中仅 1 个达到增强阈值。",
        "B1": "45% 能找到相近起点，两路 XA 都未通过这段走向的支持检查。",
        "B2": "双视角有局部信号。45% 只能重追约 17 mm，未复现整段。",
        "B3": "三期近端相近。S2 有局部信号，S3 没有同步通过。",
        "B4": "另一候选与它重合约 44 mm，已合并显示。两条路径的起点不同，需确认汇入位置。",
        "B5": "69% 只重追约 19 mm，覆盖约四分之一。末点在两路原片范围外。",
    }
    rows = []
    cards = []
    for name, b in arms.items():
        x = b["xa"]
        alt = w if name == "D1" else w["sides"][name]
        tip = "/".join(str(alt["coverage"][v]["detector"]) for v in ("2", "3"))
        rows.append(f"""<tr><td><a href="{link(b)}">{name} ↗</a></td>
        <td>{b["qc"]["length"]:.1f}</td><td>{b["attachment_mm"]:.1f}</td>
        <td>{count(x["views"]["2"])}</td><td>{count(x["views"]["3"])}</td>
        <td>{count(x["both"])}</td><td><a href="{link(b, right=True)}">{count(alt["both"])} ↗</a></td>
        <td>{count(alt["tail"]["both"])}</td><td>{tip}</td></tr>""")
        gaps = []
        for p, s in b["qc"]["other"].items():
            val = f"{s['prox_mm']:.2f} mm" if "prox_mm" in s else "未配对"
            gaps.append(f"{p}%　{val}")
        cards.append(f"""<article><a class="card" href="{link(b)}"><b>{name}　{b["qc"]["length"]:.1f} mm</b>
        <span>第 {b["review"]} 步 ↗</span></a>
        <img src="{escape(b["image"])}" width="240" height="180" alt="{name} CTA 两个方向的曲面重建">
        <small>{"　·　".join(gaps)}</small><p>{notes[name]}</p></article>""")
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>右冠延长与侧支 · 复核记录</title>
<style>
*{{box-sizing:border-box}}body{{background:#08121a;color:#dfebf4;margin:0;font:16px/1.72 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}}
main{{width:min(1160px,93%);margin:auto;padding:28px 0 60px}}nav,.buttons,.card{{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px}}
a{{color:#6ee5ce;text-decoration:none}}a:hover{{text-decoration:underline}}nav,small,p{{color:#afc4d4}}
h1{{font-size:clamp(26px,4vw,44px);margin:.6em 0 .15em;line-height:1.3}}h2{{font-size:22px;margin:1.8em 0 .6em}}p{{margin:.4em 0 .8em}}
.btn{{display:inline-block;border:1px solid #315366;border-radius:8px;padding:8px 16px}}.primary{{background:#72e1cb;color:#09232a;border-color:transparent;font-weight:650}}
.buttons{{justify-content:flex-start;margin-top:22px}}.grid,.tiles{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:23px}}
article,.box,.table{{background:#101f2b;border:1px solid #263e4f;border-radius:14px;padding:20px}}
strong{{display:block;font-size:clamp(25px,2.8vw,35px);line-height:1.35;color:#ecf6ff}}
em{{font-style:normal;color:#ffce86}}article img{{display:block;max-width:100%;height:auto;margin:15px auto;border-radius:7px}}
.table{{overflow:auto;padding:4px 12px;margin-bottom:12px}}table{{width:100%;border-collapse:collapse;white-space:nowrap;text-align:center}}
td,th{{padding:12px 9px}}th{{font-size:14px;color:#b6cbdd;font-weight:500}}td{{border-top:1px solid #243d4e}}tr:hover{{background:#152d3c}}
.box{{display:grid;grid-template-columns:1fr 1fr 1.8fr;gap:18px;align-items:center}}figure{{margin:0;text-align:center}}figure img{{width:100%;height:auto;display:block;border-radius:6px}}
figure span{{display:block;position:relative}}.over{{position:absolute;inset:0}}figure span:hover .over,figure span:focus .over,figure span:active .over{{opacity:0}}
figcaption{{margin-bottom:7px}}details{{padding:12px;background:#0d1b26;border-radius:8px}}summary{{cursor:pointer;color:#8ddbcf}}footer{{margin-top:38px;border-top:1px solid #263e4f;padding-top:18px;color:#a3b8c5}}
@media(max-width:880px){{.grid,.tiles{{grid-template-columns:1fr 1fr}}.grid article:first-child,.box div{{grid-column:1/-1}}.box{{grid-template-columns:1fr 1fr}}article,.box{{padding:14px}}}}
@media(max-width:570px){{.tiles{{grid-template-columns:1fr}}main{{padding-top:14px}}.box,.grid{{gap:8px}}.btn{{padding:7px 10px}}.grid small{{font-size:12px}}.grid strong{{font-size:22px}}}}
</style><main><nav><span>G 组　/　CTA × XA　/　远端与分叉</span><a href="../rca_g_coupled_01/cine.html">原主干演示 ↗</a></nav>
<h1>右冠还能追到哪里？</h1>
<p>同一例 57% CTA 上，按主干走向继续追踪，同时保留 5 条侧支候选。<em>目前没有一条候选的末段同时得到两路 XA 支持。</em></p>
<div class="buttons"><a class="btn primary" href="cine.html">播放三维模型 ↗</a><a class="btn" href="{link(d, 20, True)}">看右移视野</a><a class="btn" href="rca_arms.mp4">观看视频</a></div>
<div class="grid"><article><small>主干加远端候选的弧长</small><strong>{trunk + length:.1f} mm</strong>原主干 {trunk:.1f} + D1 {length:.1f} mm</article>
<article><small>5 条侧支的候选长度</small><strong>{min(b["qc"]["length"] for b in list(arms.values())[1:]):.1f}–{max(b["qc"]["length"] for b in list(arms.values())[1:]):.1f} mm</strong>从各自连接点计</article>
<article><small>右移后 D1 双视角支持</small><strong>{count(w["both"])}</strong>按可评配对步计</article></div>
<h2>远端为什么会消失？</h2>
<div class="box"><figure><figcaption>S2　第 13 帧</figcaption><span tabindex="0"><img src="right/s2_13.png" alt="S2 右移"><img class="over" src="window_s2.png" alt="S2 回投"></span></figure>
<figure><figcaption>S3　第 20 帧</figcaption><span tabindex="0"><img src="right/s3_20.png" alt="S3 右移"><img class="over" src="window_s3.png" alt="S3 回投"></span></figure>
<div><b>第 20 步 · 同帧向右移 {w["offset"]} 个原片像素</b>
<p>金色为主干，白圈为原末点，橙色为 D1。青色虚线表示原预览右界。悬停或按住图像可看底图。</p>
<p>原预览里，两路都看不到 D1 末点。右移后，S3 有 {w["coverage"]["3"]["shifted"]}/36 步的末点投影落入新窗口。S2 即使按 512 × 512 原片范围算，也只有 {w["coverage"]["2"]["detector"]}/36 步。落入画面仍需核实血管信号。</p>
<a href="{link(d, 20, True)}">用两路 XA 逐帧复核 ↗</a></div></div>
<h2>逐段核对投影</h2>
<p>点编号查看原视野，点“右移双路”一列切换到同一配对步的右移图。长度和起点单位为 mm，起点按主干近端起算。</p>
<div class="table"><table><thead><tr><th>候选</th><th>长度</th><th>起点</th><th>原 S2</th><th>原 S3</th><th>原双路</th><th>右移双路</th><th>右移末段双路</th><th>末点在原片内<br>S2 / S3 各 36 步</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p>前五列支持统计均为通过数 / 可评数。“不可评”表示视野、主干质检或独立线长不足。最右列只统计末点投影是否落入探测器。</p>
<details><summary>查看分母、阈值和验证限制</summary><p>共 S2 27 帧、S3 36 帧，沿既有 DTW 路径形成 36 个配对步。单路按独立实拍帧计，重复出现时所有对应位置均需可评、均通过才计一次通过。双路按配对步计，存在重复底图。281 个插值采样位置仅供播放。</p>
<p>仅在原主干通过质检的实拍帧计分。跳过根部 6 px，要求与主干分离至少 8 px，连续可评至少 8 px。沿法向 ±3 px 取 DeepSA 峰值，至少 0.30 且比两侧背景高 0.15，命中一半以上且连续命中至少 5 px。末段另查最后 12 px。上述像素对应 512 原片。右移后重新分割，完整剔除碰到遮挡区的采样截面。</p>
<p>主干拟合和分支核对复用了同一批 XA。这些数值只描述局部影像支持度，无法据此估计三维定位误差或判断解剖同名。</p></details>
<h2>优先复核 B4 的连接点</h2>
<p>4 对人工标注里，S2/S3 的 12/19 和 13/20 满足双路根部距离 ≤15 px、起始 5 mm 投影方向偏差 ≤45°。原预览里，自动分割同时支持 B4 的两步为 10/16 和 15/22。<em>两种证据没有在同一步重合。</em></p>
<div class="buttons"><a class="btn" href="{link(side, 20)}">人工方向相符 · 13 / 20</a><a class="btn" href="{link(side, 22)}">分割响应相符 · 15 / 22</a></div>
<h2>57% CTA 沿线展开</h2>
<p>每张图为候选中心线两个方向的曲面重建。下方数值表示将 57% 路径映射到另一期后，与该期独立追踪路径起始最多 12 mm 的平均距离。近端一致不能保证远端一致。</p>
<div class="tiles">{"".join(cards)}</div>
<footer>运动来自三期 CTA 形变场及既有 XA 主干拟合。各段固定连接到运动中的主干，传递局部形变并维持原弧长。分支未经独立逐帧拟合，管径仅用于显示。本页仅供研究复核，不能判断导丝可达性或用于导航。</footer>
</main></html>"""
    (folder / "index.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)

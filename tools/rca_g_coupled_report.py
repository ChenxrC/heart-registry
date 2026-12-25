"""Offline review for the G all-frame and elastic-transfer experiments."""

from pathlib import Path
import json
from statistics import mean

CSS = """
:root{color-scheme:dark;background:#09121d;color:#edf6fb;font:15px/1.7 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;--ink:#a9bfd1;--line:#2b4155;--good:#79ecdc;--bad:#ffbb7f}
*{box-sizing:border-box}body{margin:0}main{width:min(95%,1220px);margin:auto;padding:32px 0}
header,nav,footer,.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}header{margin-bottom:20px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,3vw,36px)}h2{font-size:20px}h3{font-size:16px}p{margin-top:10px;color:#c4d6e2;font-size:14px}
small,footer,summary{font-size:13px;color:var(--ink)}a,em{color:var(--good);text-decoration:none;font-style:normal}
a:hover,summary:hover{color:white;text-decoration:underline}strong{color:#fff}.caution{color:var(--bad)}
nav a{padding:8px 14px;border:1px solid #37526a;border-radius:8px;background:#16283b;color:#f3f9fd}
nav a.primary{color:#052526;background:var(--good);font-weight:650;border-color:var(--good)}
section,article{border:1px solid #293f54;background:#101f2e;border-radius:14px;padding:19px 22px;min-width:0}
section,.pair{margin-bottom:15px}.pair,.stats{display:grid;gap:14px;grid-template-columns:1fr 1fr}
.stats{grid-template-columns:repeat(3,1fr);margin:17px 0}.stats div{border-left:2px solid #406282;padding-left:12px}
.stats b{font-size:clamp(23px,2.5vw,34px);color:var(--good);display:block;line-height:1.48}
.timeline{display:flex;align-items:flex-end;gap:3px;height:104px;border-bottom:1px solid #476176;margin:10px 0 3px}
.timeline a{flex:1;min-width:0;height:100%;display:flex;align-items:end;position:relative}
.timeline i{display:block;width:100%;background:#385168;border-radius:3px 3px 0 0}
.timeline a.ok i{background:#42cdbb}.timeline a.worse i{background:#f0a36c}
.timeline a:hover i,.timeline a:focus i{background:#fff}.timeline b{position:absolute;bottom:100%;display:none;font-size:12px;font-weight:500;z-index:3;padding:6px 10px;border:1px solid #617d95;white-space:nowrap;background:#040b12;border-radius:6px;color:white}
.timeline a:nth-child(n+14) b{right:0}.timeline a:hover b,.timeline a:focus b{display:block}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;margin:8px 0;font-size:14px;white-space:nowrap;text-align:right}td,th{padding:7px;border-bottom:1px solid #2a4054}th{color:#9db6cc;font-weight:500}td:first-child,th:first-child{text-align:left}
.tag{display:block;background:#0b1723;padding:11px 14px;border-radius:9px}
details{margin-top:12px}summary{cursor:pointer;color:#94c7ea}img{display:block;width:100%;border-radius:9px;margin-top:10px}
@media(max-width:850px){.pair{grid-template-columns:1fr}main{padding:15px 0}section,article{padding:14px}nav a{padding:6px 10px;font-size:13px}.stats{gap:4px}.stats div{padding-left:6px}.timeline{gap:2px}.stats b{font-size:22px}small{font-size:12px}.timeline b{display:none!important}}
"""


def table(head, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in head)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{t}</td>" for t in r) + "</tr>" for r in rows)
        + "</tbody></table></div>"
    )


def build(out):
    out = Path(out)
    d, v = [
        json.loads((out / f).read_bytes()) for f in ("sequence.json", "validation.json")
    ]
    rows = [dict(r, view=int(k)) for k, u in d["views"].items() for r in u["rows"]]
    ok = [r for r in rows if r["ok"]]

    def avg(rs, key):
        return mean(r[key] for r in rs)

    def prefix(rs, cols, digits):
        return [f"{avg(rs, k):.{digits}f}" for k in cols]

    metrics, signal, plots = [], [], []
    for s, r in d["views"].items():
        R = r["rows"]
        signal.append(
            [
                f"S{s} · {len(R)} 帧",
                *prefix(R, ("before_signal", "signal", "joint_signal"), 3),
            ]
        )
        for x in R:
            x["step"] = next(
                i
                for i, y in enumerate(d["steps"], 1)
                if y["pair"][int(s) - 2] == x["frame"]
            )
        bars = []
        for x in R:
            cls = "" if not x["ok"] else "ok" if x["joint"] < x["before"] else "worse"
            h = max(3, min(100, 125 * x["joint_signal"]))
            note = f"S{s} 第 {x['frame']} 帧　余弦 {x['joint_signal']:.3f}　" + (
                f"{x['joint']:.2f} px" if x["ok"] else "主干未通过"
            )
            bars.append(
                f"""<a href="all.html?step={x["step"]}" aria-label="{note}" class="{cls}"><b>{note}</b><i style="height:{h:.1f}%"></i></a>"""
            )
        plots.append(f"""<article><div class="row"><h3>S{s}　{len(R)} 帧</h3><small>主干通过 {r["ok"]} 帧</small></div>
            <div class="timeline">{"".join(bars)}</div><div class="row"><small>第 1 帧</small><small>第 {len(R)} 帧</small></div></article>""")
    core = [r for r in ok if 12 <= r["frame"] - 7 * (r["view"] - 2) <= 15]
    for label, group in [
        ("S2", [r for r in ok if r["view"] == 2]),
        ("S3", [r for r in ok if r["view"] == 3]),
        ("全部可评分", ok),
        ("其中原核心段", core),
        ("核心段之外", [r for r in ok if r not in core]),
    ]:
        metrics.append(
            [label, len(group), *prefix(group, ("before", "fit", "joint"), 2)]
        )
    signal.append(
        ["全部 63 帧", *prefix(rows, ("before_signal", "signal", "joint_signal"), 3)]
    )
    scoretab = table(
        ["主干 / px", "图像数", "静态 57%", "单侧拟合", "联合拟合"], metrics
    )
    sigtab = table(["余弦相似度", "静态 57%", "单侧拟合", "联合拟合"], signal)
    tests = []
    for key, name in [
        ("fit", "核心段拟合"),
        ("temporal", "留出整对帧"),
        ("opposite", "预测对侧"),
    ]:
        r = v[key]
        tests.append(
            [
                name,
                len(r["rows"]),
                f"{r['previous']:.2f}",
                f"{r['current']:.2f}",
                f"{r['current'] - r['previous']:+.2f}",
            ]
        )
    validate = table(["相同划分 / px", "图像数", "上版", "弹性约束", "变化"], tests)
    cta = v["cta"]["mean"]["near"]
    solid = v["solid"]
    geom = d["geometry"]["joint"]
    edges = []
    for q in v["edge_qc"]:
        if q["view"] == 2:
            label = f"""S2 第 16 帧　模板支持 {q["coverage_before"]:.1%} → {q["coverage_after"]:.1%}"""
            detail = f"""左侧青色为旧线。右侧橙色增补 {q["added_samples"]} 个受支持采样，空档的 {q["gap_samples"]} 个采样不加入几何约束。训练权重为 {q["weight"]:.1f}。"""
        else:
            label = "S3 第 15 帧　保留原线"
            detail = f"""右侧为同侧重追踪，公共部分的单向最近距离 P95 为 {q["nearest_p95_px"]:.2f} px。距裁边仅 {q["margin_min_px"]:.2f} px，相邻位移中位数 {q["adjacent_median_px"]:.2f} px。权重为 {q["weight"]:.1f}。"""
        edges.append(
            f"""<article><h3>{label}</h3><img src="{q["image"]}" alt="{label}"><p>{detail}</p></article>"""
        )
    video = (
        '<a href="rca_motion.mp4">播放视频</a>'
        if (out / "rca_motion.mp4").is_file()
        else ""
    )
    full_table = table(
        ["联合路径", "原帧", "主干支持", "静态余弦", "联合余弦", "静态 px", "联合 px"],
        [
            [
                f"""<a href="all.html?step={x["step"]}">第 {x["step"]} 步 ↗</a>""",
                f"S{s} · {x['frame']}",
                f"{x['coverage']:.0%}",
                f"{x['before_signal']:.3f}",
                f"{x['joint_signal']:.3f}",
                *(f"{x[k]:.2f}" if x["ok"] else "—" for k in ("before", "joint")),
            ]
            for s, r in d["views"].items()
            for x in r["rows"]
        ],
    )
    path_rows = table(
        ["核心对照", "原配对", "取消强制锚点后的 S3 候选"],
        [
            [
                f"S2 第 {t} 帧",
                f"S3 第 {t + 7} 帧",
                "、".join(str(j) for i, j in d["free"] if i == t),
            ]
            for t in range(12, 16)
        ],
    )
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';img-src 'self' file:"><title>G 组 · 全帧匹配与心脏形变</title><style>{CSS}</style></head><body><main>
    <header><div><small><em>G 组　/　三期 CTA × 两路动态 XA</em>　/　单例探索</small><h1>全帧匹配与心脏形变</h1></div>
    <nav><a href="all.html" class="primary">逐帧看匹配 ↗</a><a href="cine.html">三维联合运动</a>{video}</nav></header>
    <section><h2>把两路造影从头看到尾</h2>
    <div class="stats"><div><small>两路实拍全部参与</small><b>27 + 36 帧</b></div><div><small>跨视角逐组合检查</small><b>972 组</b></div><div><small>两侧主干均通过</small><b>{d["strong_pairs"]} / {len(d["steps"])} 步</b></div></div>
    <p>上一版默认只看 S2 第 12–15 帧与 S3 第 19–22 帧。该段有人工分叉确认。现在从首帧到末帧都可看，<strong>实际主干可评分的有 {len(ok)} 张</strong>。另 {len(rows) - len(ok)} 张依然用低权重分割响应约束投影，保留底图和模拟血管，不给整条主干误差。</p>
    <p class="tag">先看 <a href="all.html?step=13">S2 9 / S3 13</a>，再对比 <a href="all.html?step=15">S2 10 / S3 15 的偏差</a> 和 <a href="all.html?step=30">后段弱信号</a>。点击下方任一柱子可以跳到该实拍帧第一次出现的位置。柱高表示联合拟合余弦，<em>青色</em>代表主干距离比静态小，<span class="caution">橙色</span>代表未改善，灰色为主干未通过。</p></section>
    <div class="pair">{"".join(plots)}</div>
    <div class="pair"><article><h2>有完整追踪依据的画面</h2>{scoretab}
    <p>使用旧版通过质检的曲线统一评分。单位为 512 网格的原图像素，计算可见投影和提取主干的双向平均最近距离。共 {sum(r["joint"] < r["before"] for r in ok)} / {len(ok)} 张较静态改善。单侧拟合允许两路各自变形，分数低不能证明同一套三维运动。</p>
    <p>同样看原核心段 8 张图，仅用核心段时为 {v["fit"]["current"]:.2f} px，加入全序列后为 {avg(core, "joint"):.2f} px。新增帧会牵动原来的解。</p></article>
    <article><h2>全部画面的信号重叠</h2>{sigtab}<p>在裁边区域对比瞬时血管 DRR 与全部 DeepSA 响应，按 80 × 80 网格的余弦相似度计算，越高越接近。分支或其他高响应区域也可能抬高分数，不能当作正确概率。</p>
    <p>同一帧多次配对时，先平均该帧各步结果，再按每张原图等权统计。以上都是样本内拟合。局部插值只用于播放，不参与评分。</p></article></div>
    <section><h2>两路帧号怎么对应</h2><p>在同一核心段机位下，用 {d["bank"]} 个候选形态逐一回投。每个格子选两侧余弦平均值最高的共同形态。再用动态时间规整（DTW）从头到尾连成单调路径，经过人工分叉所在的 4 对粗配对，并限制连续重复。固定路径后联合优化各步运动，重复观测的影像项按出现次数平分权重。</p>
    <p class="tag"><span class="caution">去掉路径的强制锚点后，精确重合 {d["anchor_agreement"]} / 4 对。</span> 机位与候选库仍使用过核心数据。这是对配对假设的敏感性检查。确认分叉身份不等于确认心动时相，完整覆盖的路径没有同步心电依据。末段尤其可能受时间正则项和视野限制影响。</p>
    {path_rows}<details><summary>查看全部 63 张原图数据</summary>{full_table}</details></section>
    <div class="pair"><article><h2>弹性约束的留出表现</h2>{validate}
    <p>核心段留时每次删除中间一对及分叉后重标定。对侧检验用一半双侧帧标定，另一半只给单侧预测另一侧。两种检验均沿用原预选模板和粗配对，不使用全帧联合路径。对侧分叉传递为 {v["opposite"]["fork_mean"]:.2f} px。</p>
    <p>9 对扩展段逐对留出中间帧时，原模型、仅增加弹性约束、再加入边缘帧处理的误差依次为 {v["baseline_time"]:.2f}、{v["elastic_only"]["predicted"]:.2f}、{v["joint"]["predicted"]:.2f} px。<strong>当前保留上版作对照，新约束还没有稳定改善预测。</strong></p></article>
    <article><h2>右冠能带动多少邻近组织</h2>
    <p>现有心肌标签离主干的中位距离为 {solid["myocardium_median_mm"]:.2f} mm。将心肌与四腔表面的邻近点作为代理，中位距离为 {solid["median_proxy_mm"]:.2f} mm。保留原有间距，只对额外运动作弹性传递。代理表面主要位于右房和右室，缺少独立心外膜标注。</p>
    <p>联合路径中，右冠额外运动与邻近表面运动之差的 P95 从 {geom["before_slip"]:.2f} 降至 {geom["after_slip"]:.2f} mm。弹性项自身的器官顶点位移 P95 为 {geom["elastic_p95"]:.2f} mm。采样点上额外形变的最小 Jacobian 行列式为 {geom["residual_det"]["minimum"]:.3f}，相对原 CTA 混合表面的三角形法向反转 {geom["normal_reversals"]} 次。</p>
    <p>只用 45% 与 69% 相对 57% 的右冠位移反推 12 mm 邻域器官网格时，无位移、纯平移、平移加弹性的平均偏差为 {cta["zero"]["mean_mm"]:.2f}、{cta["shift"]["mean_mm"]:.2f}、{cta["elastic"]["mean_mm"]:.2f} mm。参照为同源 CTA 配准场。<strong>更贴近血管运动不能证明心肌运动更准确。</strong></p>
    </article></div>
    <div class="pair">{"".join(edges)}</div>
    <footer><span>仅用于研究复核。无逐帧三维真值，图像误差不能换算为三维定位精度。</span><div><a href="sequence.json">全帧统计</a>　<a href="validation.json">留出记录</a>　<a href="../rca_g_4d_01/index.html">上一版</a>　<a href="../rca_route_01/index.html">技术路线</a></div></footer></main></body></html>"""
    (out / "index.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[2] / "artifacts/rca_g_coupled_01")

"""Build the offline G case report from the two de-identified summaries."""

from html import escape
import json
from pathlib import Path

from PIL import Image


_CSS = """
:root{color-scheme:dark;--bg:#09111b;--panel:#101e2d;--dim:#a9bfd2;--line:#2a4054;
--teal:#75e4cd;--amber:#ffc38e;--blue:#94bfff;color:#f1f7ff;background:var(--bg)}
*{box-sizing:border-box}body,h1,h2,h3,p,figure{margin:0}
body{font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1232px,96%);margin:auto;padding:25px 7px 42px;display:grid;gap:17px}
header,nav,.line,footer,.legend,.links{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.line,footer{justify-content:space-between}
h1,h2,h3,strong,b{font-weight:620}h1{font-size:clamp(24px,2.45vw,36px);line-height:1.3;margin-top:5px}
h2{font-size:20px;line-height:1.45}h3{font-size:16px}small,footer,.legend,figcaption{font-size:13px;color:var(--dim)}
p{color:#c7d8e6;font-size:14px;margin-top:8px}p strong{color:#f3f8ff}
em,a,.valid{font-style:normal;color:var(--teal)}a{text-decoration:none}
.warn{color:var(--amber)}.blue{color:var(--blue)}
nav a,.cta{font-size:14px;padding:7px 13px;border:1px solid #36526a;background:#16293b;border-radius:8px;color:inherit}
a:hover,summary:hover{color:#fff;border-color:var(--teal);text-decoration:underline}
:focus-visible{outline:2px solid var(--amber);outline-offset:3px}
a.cta{background:var(--teal);color:#082329;border-color:var(--teal);font-weight:650}
section,article{padding:clamp(15px,1.65vw,24px);border-radius:15px;background:var(--panel);border:1px solid var(--line)}
main>*,.top>*,.two>*,figure{min-width:0}
.top,.two,.pair,.triple,.numbers,.methods{display:grid;gap:16px;grid-template-columns:1fr 1fr}
.top{grid-template-columns:1.32fr 1fr}.triple,.numbers,.methods{grid-template-columns:repeat(3,1fr)}
.numbers{margin:20px 0;gap:8px}.numbers>div{border-left:2px solid #36516a;padding-left:13px}
.numbers strong{font-size:clamp(27px,3.05vw,42px);display:block;line-height:1.35}
.numbers span{font-size:15px;color:var(--dim);font-weight:500}
.callout{border-radius:9px;background:#0b1724;padding:12px 15px;margin:15px 0;color:#d5e3ef}
.pair{gap:11px;margin:12px auto 0;max-width:480px}
figure img{display:block;width:100%;border-radius:8px;background:#000}
figcaption{margin-bottom:5px;text-align:center}.pair figcaption b{color:#f2f7ff}
.legend{gap:6px 15px;margin-top:9px}.legend span:before{content:"";display:inline-block;background:currentColor;width:.72em;height:.72em;margin-right:6px;border-radius:2px}
.scroll{overflow-x:auto}
table{font-size:14px;text-align:right;border-collapse:collapse;white-space:nowrap;width:100%;margin:9px 0}
th,td{padding:9px 8px;border-bottom:1px solid var(--line)}th{font-weight:500;color:var(--dim);font-size:13px}
th:first-child,td:first-child{text-align:left;padding-left:0}td:last-child,th:last-child{padding-right:0}
tr:last-child td{border-bottom:0}
details{margin-top:12px}summary{cursor:pointer;color:var(--teal);font-size:14px}
.methods{margin-top:16px}.methods>div{border-top:1px solid var(--line);padding-top:11px}
.two{margin-top:18px;align-items:start;gap:24px}
.triple{gap:10px}.triple img+img{margin-top:6px}
.times{display:flex;gap:10px;margin:11px 0 9px}
.times>div{flex:1;min-width:0;text-align:center} .mix{display:flex;flex-direction:column-reverse;border-radius:4px;overflow:hidden;height:76px}
.times small{font-size:12px}.phase45{background:#ffbc80}.phase57{background:#80b3f7}.phase69{background:#65d9c3}
.anatomy{margin-top:16px}.anatomy img{border:1px solid var(--line)}
.links{gap:15px}
@media(max-width:1090px){.two,.top{grid-template-columns:1fr}.pair{grid-template-columns:repeat(4,1fr);max-width:none}.anatomy{width:min(100%,820px);margin-inline:auto}}
@media(max-width:680px){main{width:100%;padding:15px 10px;gap:12px}section,article{padding:13px}
nav,.top,.triple{gap:7px}nav a,.cta{font-size:13px;padding:6px 9px}
.pair{grid-template-columns:1fr 1fr;gap:8px;max-width:460px}.methods{grid-template-columns:1fr}
.numbers{margin:14px 0;gap:3px}.numbers>div{padding-left:6px}.numbers strong{font-size:24px}.numbers span{font-size:11px}
h2{font-size:17px}.times{gap:4px}.numbers small,figcaption{font-size:12px}.legend{gap:5px 10px}
td,th{font-size:12px;padding:6px 5px}.two{gap:15px}}
@media print{section,article,figure,.methods>div,tr{break-inside:avoid}nav,footer{display:none}.scroll{overflow:visible}}
"""

_SETS = (("fit", "段内拟合"), ("temporal", "留出时刻"), ("opposite", "留出视角"))
_COLS = ("static", "previous", "no_drr", "current")
_HEADERS = ("静态 57%", "旧版", "去掉 DRR", "联合模型")
_PHASES = (45, 57, 69)


def _table(headers, rows):
    head = "".join(f'<th scope="col">{s}</th>' for s in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{s}</td>" for s in row) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _delta(d, ref):
    delta = d["current"] - d[ref]
    if abs(delta) < 0.005:
        return "持平"
    cls, word = ("warn", "升") if delta > 0 else ("valid", "降")
    return f'<span class="{cls}">{word} {abs(delta):.2f}</span>'


def _scores(d):
    return [f"{d[k]:.2f}" for k in _COLS[:-1]] + [
        f"<strong>{d['current']:.2f}</strong>"
    ]


def _validation(s):
    metrics, rows, per_frame = [], [], []
    has_fixed = all("fixed_lag" in s[key] for key, _ in _SETS)
    fixed = ""
    if has_fixed:
        comparison = "，".join(
            f"{label} {s[key]['fixed_lag']:.2f} → {s[key]['current']:.2f}"
            for key, label in _SETS
        )
        fixed = f"<p><strong>固定 +7 帧与允许修正帧差的对照</strong>　两组都使用 DRR，重新拟合其余参数。{comparison} px。</p>"
    held = s["opposite"]["rows"]
    clamped = sum(r.get("clamped", False) for r in held)
    improved = sum(r["current"] < r["previous"] for r in held)
    worst = max(held, key=lambda r: r["p95"])
    worst_frame = worst[f"s{worst['view']}"]
    for key, label in _SETS:
        d = s[key]
        metrics.append(
            f"<div><small>{label}</small><strong>{d['current']:.2f} <span>px</span></strong>"
            f"<small>较旧版 {_delta(d, 'previous')}</small></div>"
        )
        rows.append([label, *_scores(d), _delta(d, "no_drr")])
        for row in d["rows"]:
            per_frame.append(
                [
                    label,
                    f"{row['s2']:g} / {row['s3']:g}",
                    f"S{row['view']}",
                    *([f"{row['fixed_lag']:.2f}"] if has_fixed else []),
                    *_scores(row),
                    f"{row['p95']:.2f}",
                    f"{row.get('lag', 0):+.3f}",
                    ("保持端点" if row.get("clamped") else "段内")
                    if key == "opposite"
                    else "—",
                ]
            )
    table = _table(("评估 / px", *_HEADERS, "加入 DRR"), rows)
    details = _table(
        (
            "评估 / px",
            "S2 / S3 参考帧",
            "评分视角",
            *(["固定 +7"] if has_fixed else []),
            *_HEADERS,
            "联合 P95",
            "修正 / 帧",
            "单侧预测",
        ),
        per_frame,
    )
    return (
        f"""
    <article>
      <h2>主干投影与 XA 相差多少</h2>
      <p>同一例的两个造影视角，共 {s["core"]["n"]} 对核心帧。数值越低，投影越贴近 XA 主干。</p>
      <div class="numbers">{"".join(metrics)}</div>
      {table}
      <p>旧版仅拟合血管局部运动。末列比较加入 DRR 前后的平均误差，两次均重新估计位姿和帧差。差值按未取整数值计算。</p>
      <p class="callout"><strong>留出时刻</strong>　依次移除中间一对 XA，重新标定并预测。两轮共评估 {len(s["temporal"]["rows"])} 幅。<br>
      <strong>留出视角</strong>　用前两对或后两对双视角数据确定位姿和帧差。另两对只用一侧估计运动，预测对侧，再交换视角。{len(held)} 幅中有 {improved} 幅优于旧版，分叉传递平均残差为 <strong>{s["opposite"]["fork_mean"]:.2f} px</strong>。</p>
      <p>误差取可见投影和 XA 主干之间的双向平均最近距离，使用 512 × 512 原图像素。<strong>二维贴合程度不能换算成三维定位精度。</strong></p>
    </article>
    """,
        f"""
    <section><h2>逐帧误差与局部偏差</h2>
      <p>参考帧号按粗配对列出。P95 是每幅图双向距离的第 95 百分位。留出视角中，<strong>S{worst["view"]} 第 {worst_frame} 帧</strong>的 P95 最高，达 <strong>{worst["p95"]:.2f} px</strong>。相邻帧来自同一短序列，样本间有关联。</p>
      <p>若预测时刻超出单侧观测范围，保持最近端点。本次联合模型有 {clamped} / {len(held)} 幅使用该策略。分叉传递另用输入侧标注确定主干位置，再投至对侧与标注比较。</p>
      {fixed}
      <details><summary>展开 {len(per_frame)} 条评分记录</summary>{details}</details>
    </section>""",
    )


def _image(name, alt):
    return f'<a href="{name}"><img src="{name}" alt="{alt}"></a>'


def _overlays():
    figures = []
    for view, frame in ((2, 13), (3, 20)):
        for slug, label in (("before", "静态 57%"), ("after", "联合模型")):
            title = f"S{view} 第 {frame} 帧"
            img = _image(f"drr{view}_{slug}.png", f"{title}与{label}投影叠加")
            figures.append(
                f"<figure><figcaption><b>{title}</b> · {label}</figcaption>{img}</figure>"
            )
    return f"""
    <article>
      <h2>两视角回投对照</h2>
      <div class="legend"><span style="color:#3ee7ff">XA 主干响应</span><span style="color:#ff953f">血管 DRR</span><span style="color:white">重叠趋白</span></div>
      <div class="pair">{"".join(figures)}</div>
      <p>青色来自 DeepSA 主干软分割，橙色模拟血管衰减。两图均为参与拟合的参考帧，各按本视角采样时刻回投。</p>
      <p>图中静态与动态共用微调后的位姿，便于观察形变。误差表的静态基线用微调前的标定。</p>
    </article>"""


def _weights(d, start):
    bars = []
    for i, (a, b) in enumerate(d["weights"]):
        mix = (a, 1 - a - b, b)
        if min(mix) < -0.001 or max(mix) > 1.001:
            raise ValueError("Invalid CTA mixture")
        label = "，".join(f"{t}% 期占 {w:.1%}" for t, w in zip(_PHASES, mix))
        stack = "".join(
            f'<div class="phase{t}" style="height:{max(0, w):.4%}"></div>'
            for t, w in zip(_PHASES, mix)
        )
        bars.append(
            f'<div title="{label}"><div class="mix" aria-label="{label}" role="img">{stack}</div><small>{i + start}</small></div>'
        )
    return '<div class="times">' + "".join(bars) + "</div>"


def _time(s):
    a, b = s["core"], s["extended"]
    frames = sorted({r["s2"] for r in s["fit"]["rows"]})
    n, total = s["n_valid"], s["n_images"]
    dt = s["dt_ms"]
    boundary = {
        (r["view"], r["pair"][r["view"] - 2]): r["mean"] for r in b.get("rows", [])
    }
    edge = ""
    if (3, 15) in boundary and (2, 16) in boundary:
        edge = f'<p class="callout"><strong>扩展段两端仍有较大偏差</strong>　S3 第 15 帧拟合误差为 <span class="warn">{boundary[3, 15]:.2f} px</span>，S2 第 16 帧为 <span class="warn">{boundary[2, 16]:.2f} px</span>。扩展段仅用于观察候选运动，尚不能确认完整心动周期。</p>'
    phase_detail = ""
    if all("discrete_search" in d for d in (a, b)):
        phase_table = _table(
            ("区间", "CTA", "S2", "S3", "最小均值 / px"),
            [
                [
                    label,
                    f"{r['phase']}%",
                    f"{r['s2']:g}",
                    f"{r['s3']:g}",
                    f"{r['mean']:.2f}",
                ]
                for d, label in ((a, "核心段"), (b, "扩展段"))
                for r in d["discrete_search"]
            ],
        )
        phase_detail = (
            f"<details><summary>查看三期各自的最小误差</summary>{phase_table}</details>"
        )
    rows = []
    for d, label in ((a, "核心段"), (b, "扩展段")):
        rows.append(
            [
                label,
                d["n"],
                f"{d.get('solver', {}).get('lag_continuous', d['lag']):+.3f} → {d['lag']:+.3f}",
                f"{d['fit']:.2f}",
                f"{d['max_mm']:.2f}",
                f"{d['local_p95_mm']:.2f}",
                f"{d['length_change_pct']:.2f}%",
            ]
        )
    summary = _table(
        (
            "配对区间",
            "帧对",
            "帧差修正 · 连续解 → 采用值",
            "拟合 / px",
            "最大位移 / mm",
            "相对心脏场 P95 / mm",
            "最大长度变化",
        ),
        rows,
    )
    best = b["best"]
    other = a["best"]
    return f"""
    <section>
      <div class="line"><h2>从三期 CTA 到连续运动</h2><small>XA 帧间隔 {dt:.1f} ms</small></div>
      <p>S2 有 {n[0]} / {total[0]} 帧主干可用，S3 有 {n[1]} / {total[1]} 帧可用。人工确认分叉的核心段对应 S2 第 {frames[0]}–{frames[-1]} 帧。扩展段覆盖 S2 第 8–16 帧与 S3 第 15–23 帧，包含核心段，未用于独立验证。</p>
      <div class="methods">
        <div><h3><em>01</em>　确定空间位置</h3><p>用训练帧的分叉和双视角主干标定投影。以 57% CTA 为参考，分别估计到 45% 和 69% 的心脏形变，并依据管腔信号修正右冠。</p></div>
        <div><h3><em>02</em>　寻找时序对应</h3><p>按 S3 = S2 + 7 + 帧差修正配对，联合优化帧差和共享位姿。帧差按 1/8 帧取整后重新拟合，用自然三次样条约束帧间运动。</p></div>
        <div><h3><em>03</em>　用投影约束运动</h3><p>联合估计三期形变权重、整体平移和右冠局部修正。沿射线积分血管高斯核，用主干轮廓及软分割约束运动。每帧 DRR 模拟采样时刻的血管信号。</p></div>
      </div>
      <div class="two">
        <div><h3>哪一期最接近 XA</h3>
          <p><strong>核心段　{other["phase"]}% CTA · S2 {other["s2"]:g} / S3 {other["s3"]:g} 帧 · {other["mean"]:.2f} px</strong><br>
          扩展段　{best["phase"]}% CTA · S2 {best["s2"]:g} / S3 {best["s3"]:g} 帧 · {best["mean"]:.2f} px</p>
          <p>固定位姿，分别用三期原模型匹配时间插值后的 XA 主干，选双视角平均误差最小者。小数帧表示插值时刻。此项未加动态形变。</p>
          {phase_detail}
        </div>
        <div><div class="line"><h3>扩展段的三期权重</h3>
          <div class="legend" style="margin:0"><span style="color:#ffbc80">45%</span><span style="color:#80b3f7">57%</span><span style="color:#65d9c3">69%</span></div></div>
          {_weights(b, 8)}
          <small>横轴为 S2 帧号。每列权重总和为 1，表示模型如何组合形变，不能据此推断实际心电时相。</small>
        </div>
      </div>
      {summary}
      <p>核心段采用帧差 {7 + a["lag"]:g}，相对 +7 调整 {dt * a["lag"]:+.1f} ms。扩展段采用帧差 {7 + b["lag"]:g}。配对依据是形态相似度，未使用同步 ECG。位移和长度变化均相对 57% 主干计算。</p>
      {edge}
    </section>"""


def _stability(s):
    t = s["stability"]
    audit = _table(
        (
            "模型区间",
            "整体平移跨度",
            "形变幅度中位数",
            "形变幅度 P95",
            "形变幅度最大值",
        ),
        [
            [label]
            + [
                f"{t[key][item]:.2f} mm"
                for item in (
                    "translation_range_mm",
                    "shape_median_mm",
                    "shape_p95_mm",
                    "shape_max_mm",
                )
            ]
            for key, label in (("core", "核心段"), ("extended", "扩展段"))
        ],
    )
    folds = _table(
        (
            "移除 S2 / S3",
            "评分视角",
            "静态 / px",
            "沿用上一时刻 / px",
            "时间插值 / px",
            "局部 P95 / px",
        ),
        [
            [f"{r['s2']} / {r['s3']}", f"S{r['view']}"]
            + [f"{r[f]:.2f}" for f in ("static", "previous_time", "current", "p95")]
            for r in t["rows"]
        ],
    )
    return f"""
    <section>
      <h2>三维画面中，心脏动了多少</h2>
      <div class="two">
        <div><p>当前可见运动以整体平移为主。按 S2 实拍时刻两两比较，取整体平移的最大距离。再去掉整体平移，对七个结构的每个网格点取最大位移，统计形变幅度。右冠的局部修正另计。</p>
        {audit}
        <p>将核心段换成扩展段重新拟合，在核心段相同的 8 个观测时刻比较，两种解的右冠位置差 P95 为 {t["vessel_p95_mm"]:.2f} mm，器官网格位置差 P95 为 {t["organ_p95_mm"]:.2f} mm。这些数值衡量模型对选帧的敏感性，不能代表真实定位误差。</p></div>
        <div><h3>扩展段逐对留出</h3>
        <p>在 9 对候选帧内依次移除中间的一对，同时排除该对的标注并重新标定。7 次共 14 幅图的平均误差，静态为 {t["static"]:.2f} px，沿用上一时刻为 {t["previous_time"]:.2f} px，时间插值为 <strong>{t["current"]:.2f} px</strong>。扩展段比核心段更难预测。</p>
        <p>所有检验都沿用前期选定的追踪模板和粗配对，衡量给定这些输入后预测缺失观测的能力。未对全流程或其他病例做盲测。</p>
        <details><summary>查看扩展段 14 条预测</summary>{folds}</details></div>
      </div>
    </section>"""


def _anatomy(folder, data):
    phases = data["phases"]
    cert = data["mixture"]
    labels = [escape(label) for label in data["labels"]]
    figures, rows = [], []
    masks = [folder / f"mask{ph}.png" for ph in _PHASES]

    def visible(path):
        if not path.is_file():
            return False
        with Image.open(path) as image:
            return image.convert("L").getbbox() is not None

    show_masks = all(map(visible, masks))
    for ph in _PHASES:
        mask = _image(f"mask{ph}.png", f"{ph}% CTA 独立分割轮廓") if show_masks else ""
        strip = _image(f"phase{ph}.png", f"{ph}% 右冠曲面重建")
        figures.append(
            f"<figure><figcaption>{ph}% CTA{' · 参考' if ph == 57 else ''}</figcaption>{mask}{strip}</figure>"
        )
        if ph == 57:
            continue
        phase = phases[str(ph)]
        w = phase["warp"]
        rows.append(
            [
                f"57 → {ph}%",
                f"{w['mean_dice_before']:.3f} → {w['mean_dice_after']:.3f}",
                f"{w['jacobian_min']:.3f}",
                f"{phase['correction_p95_mm']:.2f}",
            ]
        )
    table = _table(
        ("形变", "平均 Dice 前 → 后", "最小 det J", "右冠修正 P95 / mm"), rows
    )
    detail = _table(
        ("结构", "45% 前 → 后", "69% 前 → 后"),
        [
            [label]
            + [
                f"{w['dice_before'][i]:.3f} → {w['dice_after'][i]:.3f}"
                for w in (phases["45"]["warp"], phases["69"]["warp"])
            ]
            for i, label in enumerate(labels)
        ],
    )
    intro = "上排显示同层 CTA 和各期独立分割轮廓。下排为" if show_masks else "图中为"
    caution = "下界为正" if cert["simplex_certified"] else "未能确认下界为正"
    return f"""
    <section>
      <div class="line"><h2>三期解剖依据与形变检查</h2><a href="anatomy.json">查看解剖统计 ↗</a></div>
      <div class="two">
        <div>
          <p>{intro}右冠曲面重建，每张沿主干展开，包含两个正交方向。</p>
          <div class="triple anatomy">{"".join(figures)}</div>
        </div>
        <div>
          <h3>心脏结构重合度</h3>
          {table}
          <p>Dice 越接近 1，分割区域重叠越多。这里取 {len(labels)} 个结构的平均值，个别结构可能下降。右冠修正指按心脏形变传递后，依据 CTA 管腔重新居中的调整量。</p>
          <details><summary>逐结构核对 Dice</summary>{detail}</details>
          <h3 style="margin-top:18px">心脏形变是否出现折叠</h3>
          <p>在心脏及邻域约 {sum(cert["grid_mm"]) / 3:.1f} mm 的网格上抽取 {cert["num_points"]:,} 点，检查 {cert["num_weights"]} 组权重。Jacobian 行列式 det J 范围为 <strong>{cert["jacobian_min"]:.3f}–{cert["jacobian_max"]:.3f}</strong>，最差一组中 det J ≤ 0 的占比为 {cert["fold_fraction"]:.3%}。</p>
          <p>在这些采样点，对全部非负归一化权重计算的 Bernstein 下界为 {cert["bernstein_min"]:.3f}，{caution}。该检查不覆盖空间采样点之间或右冠局部修正。</p>
        </div>
      </div>
    </section>"""


def build(folder):
    """Create index.html. No network access, external scripts or data loaders."""
    folder = Path(folder)
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
    anatomy = json.loads((folder / "anatomy.json").read_text(encoding="utf-8-sig"))
    video = (
        '<a href="rca_motion.mp4">本地视频</a>'
        if (folder / "rca_motion.mp4").is_file()
        else ""
    )
    overview, detail = _validation(s)
    full = (
        '<a href="../rca_g_coupled_01/all.html">全帧匹配</a>'
        if (folder.parent / "rca_g_coupled_01/all.html").is_file()
        else ""
    )
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:">
<title>G 组 · 心脏与右冠动态配准</title>
<style>{_CSS}</style>
</head>
<body><main>
  <header>
    <div><small><em>G 组　/　三期 CTA × 双视角 XA</em>　/　单例回顾性实验</small>
    <h1>心脏与右冠动态配准</h1></div>
    <nav><a href="../rca_g_cine_01/index.html">旧版对照</a>{video}{full}<a class="cta" href="cine.html">▶　播放三维运动</a></nav>
  </header>
  <div class="top">{overview}{_overlays()}</div>
  {_time(s)}
  {_stability(s)}
  {_anatomy(folder, anatomy)}
  {detail}
  <footer><span>仅供研究复核。连续运动由模型估计，尚无逐帧三维真值。</span>
    <div class="links"><a href="../rca_route_01/index.html">技术路线</a><a href="summary.json">误差摘要</a><a href="cine.html">进入三维演示 →</a></div>
  </footer>
</main></body></html>
"""
    output = folder / "index.html"
    pending = folder / "index.pending"
    pending.write_text(page, encoding="utf-8")
    pending.replace(output)
    return output

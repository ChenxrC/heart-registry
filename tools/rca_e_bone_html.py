"""Local fixed-pose comparison page; no camera or patient coordinates in HTML."""
def num(v,n=2):
    return "—" if v is None else f"{v:.{n}f}"


def report(result):
    names={"joint":"骨性背景 · 共同平移","rigid":"骨性背景 · 共同平移与旋转","lateral":"骨性背景 · 另加横向修正",
           "individual":"骨性背景 · 单独平移","centered":"仅按 CT 中心初始化",
           "shared":"原主干拟合 · 共同位姿","adjusted":"原主干拟合 · 允许 S5 平移"}
    bg=result["background"]
    scores=result["evaluation"]
    ref=scores["joint"]
    bone=result["bone"]
    if any(result['passed'].values()):
        raise ValueError("Review passing models before interpretation")
    def score_rows(key):
        cells=[]
        for k in ("S4","S5"):
            v=scores[key]["trunk"]["74"][k]
            cells.append(f'<td>{num(v["mean_px"])}</td><td>{num(v["p95_px"])}</td><td>{v["in_preview_fraction"]:.1%}</td><td>{num(v["xa_to_full_px"])}</td>')
        return f'<tr><th>{names[key]}</th>{"".join(cells)}</tr>'
    def split_row(k,v):
        return f'<tr><th>{k}</th><td>{v["train_after"]:.3f}</td><td>{v["same_area_later_ncc"]:.3f}</td><td>{v["other_area_early_ncc"]:.3f}</td><td>{v["held_after"]:.3f}</td><td>{v["split_lateral_mm"]:.1f} mm</td><td>{v["split_axial_mm"]:.1f} mm</td></tr>'
    def panel(i):
        k=f"S{4+i}"
        frame=(17,20)[i]
        d=ref["trunk"]["74"][k]
        fork=ref["forks"][k]
        m=ref["motion"].get(k,{}).get("17",{})
        tracking=(f'{m["supported"]}/{m["samples"]} 点通过跟踪。' if "samples" in m else "主干附近的可用采样点不足。")
        if "estimate_mae_px" in m:
            tracking+=f'运动差 {m["estimate_mae_px"]:.2f} px，静止对照 {m["static_mae_px"]:.2f} px。'
        else:
            tracking+="无法报告可靠运动误差。"
        return f"""
        <section class="view">
        <header><h2>{k}　<span>第 {frame} 帧</span></h2><b>{num(d["mean_px"])} px</b></header>
        <div class="box"><img src="../rca_cta_views_01/E_{k}_F{frame}.png" alt="{k} 造影预览"><img class="over" src="check_{k}.png" alt="{k} 骨性估计后主干及分叉回投"></div>
        <p>主干投影落在预览内的比例为 {d['in_preview_fraction']:.1%}。与自动筛选的分叉候选相比，根点相距 {num(fork['best_error_px'])} px，方向相差 {num(fork['best_direction_deg'],1)}°。</p>
        <p>短窗运动检验　{tracking}</p></section>"""
    table_info= ("两幅 XA 共同记录的检查床字段包括 "+"、".join(bone["table_fields_present_both"])+"。"
                 if bone["table_fields_present_both"] else "在核查的标准字段中，未找到两幅 XA 共同记录的检查床位置。")
    data={k:[num(scores[k]["trunk"][kph][sid]["mean_px"]) for kph in ("67","74","81") for sid in ("S4","S5")]
          for k in names}
    return f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; connect-src 'none'">
<title>E 组 · 骨性背景配准检验</title>
<style>
:root{{color-scheme:dark;background:#091721;color:#edf5fa;font:15px/1.6 "Microsoft YaHei UI",sans-serif;--mint:#64e0cc;--dim:#adbfcd;--gold:#ffbe63;--border:#2a4251;--opacity:.86}}
*{{box-sizing:border-box}}body,h1,h2,p{{margin:0}}main{{width:min(1030px,96%);margin:auto;padding:22px 0 42px}}
header,.bar,footer,nav,.legend{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}}
h1{{font-size:clamp(20px,2.6vw,29px);line-height:1.4;margin:3px 0 8px}}h2{{font-size:18px}}h2 span{{font-size:14px;color:var(--dim);font-weight:400}}
.tag{{color:var(--mint);font-size:13px;letter-spacing:.12em;font-weight:bold}}p{{font-size:14px;color:var(--dim);margin-top:7px}}a{{color:var(--mint);text-underline-offset:3px}}strong{{color:var(--gold)}}
section,.bar{{padding:15px 17px;background:#102430;border:1px solid var(--border);border-radius:14px;margin:16px 0}}
.bar{{padding:10px 15px;font-size:14px}}.legend{{justify-content:flex-start;gap:16px}}.legend span:before{{content:"";background:var(--c);display:inline-block;width:16px;height:4px;border-radius:2px;margin-right:6px;vertical-align:middle}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.view{{margin:0}}.box{{position:relative;width:min(100%,412px);margin:11px auto 0;aspect-ratio:1;border-radius:9px;overflow:hidden;background:#080d15}}
.box img{{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}}.over{{opacity:var(--opacity)}}.hide .over{{opacity:0}}.view b{{font-size:21px;color:var(--mint)}}.view p{{font-size:13px}}
button,input{{font:inherit;cursor:pointer;accent-color:var(--mint)}}button{{border:1px solid #486572;background:#162f3d;color:white;padding:6px 11px;border-radius:7px}}
button[aria-pressed=true]{{background:var(--mint);color:#152531}}label{{display:flex;gap:6px;align-items:center}}input{{width:112px}}
.scroll{{overflow:auto;margin-top:12px}}table{{border-collapse:collapse;min-width:100%;font-size:14px;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:7px 9px;border-bottom:1px solid var(--border)}}th:first-child{{text-align:left}}thead{{color:#b0c8d8;background:#182f3d}}tbody tr:first-child{{color:#8ce3d3}}td:nth-child(6){{border-left:1px solid var(--border)}}
summary{{cursor:pointer;color:var(--mint);margin-top:13px}}footer{{font-size:13px;color:var(--dim)}}.note{{font-size:13px}}nav{{justify-content:start}}
@media(max-width:695px){{.cols{{grid-template-columns:1fr}}section{{padding:12px}}.bar{{font-size:13px}}}}
</style>
<main>
<header><div class="tag">E 组　/　CTA × XA　/　独立检验</div><strong>未通过复核　·　原机位保留</strong></header>
<h1>骨性背景还不能稳定确定两个造影视角</h1>
<p>先用骨性候选投影和造影序列背景估计机位，再固定机位回投 74% 期的主干和侧支。两幅图展示共同平移方案，血管没有参与机位拟合。右上角是主干平均距离。</p>
<div class="bar"><div class="legend"><span style="--c:#b58dff">CT 骨性投影边缘</span><span style="--c:#37f5d4">CTA 主干</span><span style="--c:#ffb538">侧支与白圈根点</span></div>
<nav><label>叠加强度<input type="range" id="alpha" min="0" max="100" value="86"></label><button id="toggle" aria-pressed="false">查看原图</button></nav></div>
<div class="cols">{panel(0)}{panel(1)}</div>
<section><h2>固定机位后，主干能否与造影重合？</h2>
<div class="scroll"><table><thead><tr><th rowspan="2">估计方式</th><th colspan="4">S4 第 17 帧</th><th colspan="4">S5 第 20 帧</th></tr>
<tr>{'<th>平均</th><th>P95</th><th>框内比例</th><th>全线距离</th>'*2}</tr></thead>
<tbody>{''.join(score_rows(k) for k in names)}</tbody></table></div>
<p>单位为原始 512 × 512 探测器像素。平均值是预览内两条主干中心线的双向平均最近距离，P95 为两方向合并后的第 95 百分位。全线距离从 XA 指向未裁边的完整投影，可检查出框影响。破折号表示无法计分。</p>
<p>最后两行用血管本身拟合，最后一行还允许 S5 平移 60.47 px。两者仅作参照。两幅 XA 的同名分叉均未确认，根点差和方向差是候选间差异，不能代表整条侧支的精度。</p>
<details><summary>查看三个 CTA 期相的固定机位误差</summary>
<div class="scroll"><table><thead><tr><th>主干均值（px）</th><th>S4 · 67%</th><th>S5 · 67%</th><th>S4 · 74%</th><th>S5 · 74%</th><th>S4 · 81%</th><th>S5 · 81%</th></tr></thead>
<tbody>{''.join('<tr><th>'+v+'</th>'+''.join('<td>'+a+'</td>' for a in data[k])+'</tr>' for k,v in names.items())}</tbody></table></div>
<p>每期都与同一对 XA 参考帧比较，不等于心电同步。短窗运动检验使用每视角五帧和主干附近的双向跟踪点。</p></details></section>
<section><h2>共同平移方案的背景复核</h2>
<p>将序列分为前后两段，图像分成交错的两组区域。仅用前段第一组区域拟合，再在其他组合上算归一化相关系数，越接近 1 表示越相似。</p>
<div class="scroll"><table><thead><tr><th>视角</th><th>前段原区</th><th>后段原区</th><th>前段另区</th><th>后段另区</th><th>横向差</th><th>深度差</th></tr></thead>
<tbody>{''.join(split_row('S'+str(i+4),row) for i,row in enumerate(bg["joint"]))}</tbody></table></div>
<p>横向差和深度差比较的是两次分别拟合的机位。它们衡量重复性，不能当作患者的三维定位误差。后段另区的数据用于独立检验和另一次重复性拟合，没有用来选择前段的机位。</p>
<p><strong>S5 对所选区域敏感。</strong>同一区域换到后半段时，相关系数仍为 {bg['joint'][1]['same_area_later_ncc']:.3f}。在前半段换一个区域就降至 {bg['joint'][1]['other_area_early_ncc']:.3f}。仅看局部贴合容易高估机位的可靠性。</p>
<p>CTA 骨性候选中，后方区域占加权信号的 {bone['regions']['posterior']['weight_fraction']:.1%}。筛选排除了中央区域、大片增强池及小型高密度结构，仍可能混入其他高密度组织。{table_info}</p>
<details><summary>查看复核条件</summary><p>沿用项目的研究阈值。训练和留出相关系数均需达到 0.20，留出值较初始化至少增加 0.06。两次拟合横向差不超过 2 mm，深度差不超过 10 mm，并避开搜索边界。共同方案还检查了横向偏移 6、12 mm 的八个对照。旋转方案另要求角度变化不超过 2°。这些阈值仅用于本次实验。</p></details>
</section><footer>仅供研究。未保存机位或三维坐标。<nav><a href="../rca_e_projection_01/index.html">主干拟合对照</a><a href="../rca_e_cine_61/index.html">61 层查看器</a><a href="summary.json">误差统计</a></nav></footer>
</main>
<script>
const toggle=document.getElementById('toggle'), alpha=document.getElementById('alpha');
function hide(v){{document.body.classList.toggle('hide',v);toggle.setAttribute('aria-pressed',v);toggle.textContent=v?'恢复投影':'查看原图'}}
toggle.onclick=()=>hide(!document.body.classList.contains('hide'));
alpha.oninput=()=>{{hide(false);document.documentElement.style.setProperty('--opacity',alpha.value/100)}};
</script></html>"""

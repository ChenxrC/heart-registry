"""Offline E report. Only aggregate statistics are embedded in the review page."""
from pathlib import Path
import json


def table_rows(folds):
    labels={"baseline":"仅主干","root":"加 S4 根点","root_direction":"加 S4 根点和方向",
            "reverse":"对照 · 原地反转方向","opposing":"对照 · 另一个反向候选","manual_s4":"人工确认的 S4"}
    rows=[]
    for name,v in folds["distal"].items():
        for mode in ("fixed","selected"):
            if mode not in v:
                continue
            a,b=[folds[side][name][mode] for side in ("distal","proximal")]
            phases=[f'{z["phase_s4"]}% / {z["phase_s5"]}%' for z in (a,b)]
            phase=phases[0] if phases[0]==phases[1] else "，".join(phases)
            name_tag=labels[name]+(" · 选期" if mode=="selected" else "")
            def cells(z):
                flag=" *" if z["at_bound"] else ""
                if not z["converged"]:
                    flag+=" †"
                return f'<td>{z["held"][0]:.2f}{flag}</td><td>{z["held"][1]:.2f}</td>'
            rows.append(f'<tr><th>{name_tag}</th><td>{phase}</td>{cells(a)}{cells(b)}</tr>')
    return "".join(rows)


def panel(r):
    folds=r["folds"]
    v=folds["distal"]
    end=v.get("root_direction",v.get("manual_s4",v["baseline"]))["fixed"]
    checks=r["branch"]["phase_checks"]
    a,b=(checks[p] if p in checks else checks[str(p)] for p in (67,81))
    if "opposing" in v:
        extra=(f'仅用主干时，留出远段的平均误差为 {v["baseline"]["fixed"]["held"][0]:.2f} px。'
               f'加入 S4 候选根点和方向后为 {end["held"][0]:.2f} px。'
               f'换成方向相反的另一条候选也能达到 {v["opposing"]["fixed"]["held"][0]:.2f} px。'
               '仅凭轮廓误差下降，无法认定分叉同名。')
    else:
        extra=f'本次使用 {r["confirmed_views"]} 幅经人工确认的点。S5 点仅用于留段实验之外的检验和单独的双图试算。'
    bars=''.join(f'<div><span>{n:.1f}</span><i style="height:{min(n,100):.1f}px"></i><small>第 {i+1} 段</small></div>'
                 for i,n in enumerate(end["held_arc_means"]))
    return f"""
    <style>
    .science{{padding:clamp(14px,2.1vw,30px);font-size:14px}}
    .science p{{margin:8px 0;max-width:80em}}
    .science summary{{cursor:pointer;font-size:16px;font-weight:700;color:var(--accent)}}
    .science table{{width:100%;font-size:14px;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}}
    .science th:first-child{{text-align:left}}
    .science thead{{background:#e8f3f4;color:#2e4b5a}}
    .science .cols{{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin:18px 0}}
    .science .bars{{display:flex;gap:4%;height:152px;align-items:end;text-align:center;font-weight:600}}
    .bars div{{flex:1}}.bars i{{display:block;background:#27847f;border-radius:4px 4px 0 0;margin:4px auto;width:72%}}
    .bars small{{font-weight:400;color:var(--dim);white-space:nowrap}}
    .science .cine{{display:flex;gap:16px;align-items:center;flex-wrap:wrap}}
    .cine img{{width:min(43%,240px);height:auto;border-radius:9px}}.cine div{{min-width:210px;flex:1}}
    .cine button{{padding:6px 8px;margin-bottom:4px}}
    @media(max-width:1000px){{.science .cols{{grid-template-columns:1fr}}}}
    </style>
    <section class="science card">
      <div class="badge">研究试算　/　原机位保留</div>
      <h2>分叉对应尚待核实</h2><p>{extra}</p>
      <div class="cols">
        <section><h3>沿 S5 远段看误差分布</h3>
        <p class="muted">固定 74% 期，{'仅主干' if len(v)==1 else '加入 S4 约束'}。从裁边处向末端等弧长分六段，数字为平均距离，单位为原片像素。</p>
        <div class="bars">{bars}</div>
        <p class="muted">投影远半段有 {100*end["held_half_visibility"]:.1f}% 落在预览内。排除最后 35 个预览像素的弧长后，平均误差仍有 {end["held_minus_tip"][0]:.2f} px。此项只检查末端影响。</p></section>
        <section class="cine"><img id="phase-img" src="branch_plain.png" alt="CTA 同一局部的三期对照" width="240" height="240">
          <div><h3>CTA 局部运动 · <span id="phase-label">74%</span></h3>
          <p class="muted">同一位置和投影方向。只切换三个实测期相，未插帧。</p>
          <button data-phase="67">67%</button> <button data-phase="74" aria-pressed="true">74%</button> <button data-phase="81">81%</button>
          <button id="cine-play">循环</button>
          <p class="muted">侧支逐点形变后，67% 和 81% 期沿线达到 150 HU 的比例由 {a['translated_fraction']:.1%} 和 {b['translated_fraction']:.1%} 变为 {a['high_signal_fraction']:.1%} 和 {b['high_signal_fraction']:.1%}。仅反映图像信号支持。</p></div>
        </section>
      </div>
      <details><summary>查看两次留段检验和期相选择</summary>
      <p>每次用 S4 主干和 S5 的一段拟合，预测 S5 另一段。每个模型均用相同的 8 个初始值。选期时用训练目标从 3 × 3 种组合中选出一组。无同步 ECG 证据，不能据此判断真实心动时相。</p>
      <div style="overflow:auto"><table>
        <thead><tr><th>拟合条件</th><th>期相 S4 / S5</th><th>留远段均值</th><th>远段 P95</th><th>留近段均值</th><th>近段 P95</th></tr></thead>
        <tbody>{table_rows(folds)}</tbody></table></div>
      <p class="muted">* 参数接近优化边界，解可能不稳定。† 优化未收敛。均值与第 95 百分位数均为留出造影点到可见投影线的单向距离，按 512 × 512 原片像素计。两段共用图像预处理。像素距离无法换算成三维定位误差。</p>
      <p class="muted">三档分割阈值下，S4 有 {r["graph"]["S4"]["stable_interior"]} 条、S5 有 {r["graph"]["S5"]["stable_interior"]} 条稳定的段内候选。候选提取独立于 CTA。试算只从 S4 单视角回投筛选，根点差不超过 15 px 且方向夹角不超过 45°。两组反向对照只用于检查误差对错配的敏感程度。</p>
      <p class="muted">CTA 与 XA 仅通过姓名及出生日期作研究配对。沿用上次 74% 期分割质量区间，已复现旧版投影指标。表中原机位外的变换均未写回。</p>
      </details>
    </section>
    <script>
    (()=>{{
      const buttons=[...document.querySelectorAll('[data-phase]')],play=document.getElementById('cine-play');
      let idx=1,timer=null;
      function show(i) {{
        idx=i;
        const p=buttons[i].dataset.phase;
        buttons.forEach((b,k)=>b.setAttribute('aria-pressed',i===k));
        document.getElementById('phase-img').src='branch_'+(p==='74'?'plain':p)+'.png';
        document.getElementById('phase-label').textContent=p+'%';
      }}
      function stop() {{clearInterval(timer); timer=null; play.textContent='循环'}}
      buttons.forEach((b,i)=>b.onclick=()=>{{stop();show(i)}});
      play.onclick=()=>{{if(timer) stop();else {{timer=setInterval(()=>show((idx+1)%3),900);play.textContent='暂停'}}}};
      document.addEventListener('visibilitychange',()=>{{if(document.hidden)stop()}});
    }})();
    </script>"""


def publish(out,result):
    template=Path(__file__).with_name("rca_e_review.html").read_text(encoding="utf8")
    page=template.replace("<!--RESULTS-->",panel(result))
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    (out/"index.html").write_text(page,encoding="utf8")

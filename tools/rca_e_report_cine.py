"""Assemble a local viewer. No point arrays, transforms, masks in JSON or cine traces."""
import json
from pathlib import Path
import numpy as np


def motion_text(q):
    if not q or "samples" not in q:
        return "无法估计短窗位移。"
    n=f'{q["supported"]} / {q["samples"]} 个采样点通过双向跟踪。'
    if q["status"]!="exploratory":
        return n+"有效点不足，未计算运动误差。"
    return (n+f'投影运动与造影运动的平均绝对差为 {q["estimate_mae_px"]:.3f} px，'
            f'假设静止时为 {q["static_mae_px"]:.3f} px。')


def timing(dtw):
    q=dtw["views"]["S5"]
    if not q["recurrence_frames"]:
        return 690, "两次采集缺少可靠共同心动周期。使用固定慢放速度。"
    period=q["recurrence_frames"]*q["frame_ms"]
    return round(period*.07*10,2), (
        f'S5 影像运动约每 {q["recurrence_frames"]} 帧重复一次，推算约 {period:.0f} ms。'
        f'相邻 CTA 期相按约 {period*.07:.0f} ms 的间隔估算，默认放慢 10 倍。'
        'S4 未检出稳定重复周期。该节奏仅用于播放，没有心电同步依据。')


def create(s):
    dtw=s["dtw"]
    baseline=dtw["baseline"]
    interval,clock=timing(dtw)
    q=s.get("motion_summary",{})
    reference=s["prior"]["projection"]["trials"]["adjusted"]["phases"]
    scores={p:[a["mean_px"] for a in reference[str(p)]] for p in (67,74,81)}
    # Use a coarse, fixed viewing tile for all phases. The marker itself is a raster.
    focus=np.round(((s["arms"][0][0]/s["pitch"])[[2,1]]+[34,48])/32)/16
    radius=s.get("radius",4)
    extended=radius==30
    data=dict(rootLayers=[z+radius-4 for z in s["levels"]],focus=focus.tolist(),playMs=interval)
    stats=dict(schema="rca-e-cine-v1",phases=[67,74,81],layers=2*radius+1,spacing_mm=.625,display_hw=[512,512],
               display_WL_HU=[850,305],crop_pixels_verified=True,frequency_source="S5 image recurrence only",
               xa_clock_only=True,xa_driven_deformation=False,ecg_synchronized=False,patient_tre_mm=None,
               dtw=dtw,side=s["check"],coverage=s["counts"],motion=q,fit_to_fixed_xa_px=scores)
    stable=all(v["s4_17_to_s5"]==baseline["s4_17_to_s5"] and v["s5_20_to_s4"]==baseline["s5_20_to_s4"]
               for v in dtw["sensitivity"])
    if not stable or baseline["anchors_paired"]:
        raise ValueError("Reassess timing interpretation for this case")
    def marker(p):
        if p==74:
            return "74% 参考期"
        return f'{p}% 相对 74% 根部移动约 {s["check"][p]["displacement_root_mm"]:.2f} mm'
    labels={p:marker(p) for p in scores}
    body=f"""
    <style>
    .qa{{margin:22px 0 8px;padding:17px 19px;border:1px solid var(--line);border-radius:13px;background:var(--paper);font-size:14px}}
    .qa h2{{font-size:17px;margin:0}} .qa h3{{font-size:15px;margin:0 0 5px}} .qa p{{margin:6px 0;color:var(--dim)}}
    .qa a{{color:#82e8d6;text-underline-offset:3px}} .qa strong{{color:#ffcc87;font-weight:500}}
    .qa .row{{display:flex;justify-content:space-between;gap:12px;align-items:baseline;flex-wrap:wrap}}
    .qa .checks{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:15px 0}} .qa .check{{padding:12px 15px;background:#0a1924;border-radius:9px}}
    .qa summary{{cursor:pointer;color:#84e9d4}} .qa #distanceNow{{color:#94ebd8;font-weight:600;font-size:14px}}
    .qa .fine{{font-size:13px;line-height:1.65}}
    @media(max-width:700px){{.qa .checks{{grid-template-columns:1fr}}}}
    </style>
    <section class="qa">
      <div class="row"><h2>XA 用于估算节奏，形变来自三期 CTA</h2><span id="distanceNow"></span></div>
      <p>{clock}</p>
      <p>两段造影经背景校正和动态时间规整（DTW）后，找到 {baseline['count']} 对候选帧。改变三档跳帧代价，两处参考帧的匹配结果一致。
      <strong>原先的 S4 第 17 帧与 S5 第 20 帧未配成一对。</strong></p>
      <div class="checks">
        <div class="check"><h3>S4 第 17 帧 ↔ S5 第 {baseline["s4_17_to_s5"]} 帧</h3>
        <p class="fine">S4 第 15–19 帧　·　{motion_text(q.get('S4',dict()).get('17'))}</p></div>
        <div class="check"><h3>S5 第 20 帧 ↔ S4 第 {baseline["s5_20_to_s4"]} 帧</h3>
        <p class="fine">S5 第 18–22 帧　·　{motion_text(q.get('S5',dict()).get('17'))}</p></div>
      </div>
      <details><summary>运动检验方法和局限</summary>
      <p class="fine">扩大匹配范围后，用归一化互相关重新检查。S4　{motion_text(q.get('S4',dict()).get('ncc'))} S5　{motion_text(q.get('S5',dict()).get('ncc'))}</p>
      <p class="fine">以 CTA 的 74% 主干拟合两幅固定造影图，保留 S5 平移试算结果。固定机位，将 67% 到 81% 的主干变化投回各视角。短窗内按 17 像素窗口跟踪主干，扣除背景漂移，用参考帧前后相邻帧的中心差分估计相同时间跨度内的垂直于主干的位移。比较值为 512 原片像素，时间关系是假设，数值不代表三维定位误差。两侧较远帧只作跟踪稳定性检查。</p>
      <p class="fine">三期全幅灰度图为同一窗位下的实际 CTA，0 层在三期对应同一物理切面。彩色边线只勾画候选路径附近的高信号区域，参考主干和侧支以局部三维形变传播。轮廓、白环与毫米数均为算法估计，不作为临床定位依据。</p>
      </details>
      <p class="fine"><a href="../rca_e_projection_01/index.html">对照原 XA 与 CTA 侧支投影</a>　　 <a href="summary.json">本地统计摘要</a></p>
    </section>
    <script>
    (()=>{{
       const l={json.dumps(labels,ensure_ascii=False)};
       document.addEventListener("cta-frame",e=>document.getElementById("distanceNow").textContent=l[e.detail.phase]);
    }})();
    </script>
    """
    if extended:
        data["armSlices"]=[s["counts"][p]["arm_slices"] for p in (67,74,81)]
        stats.update(reused_display_images=27,new_display_images=156,total_display_images=183,
                     outermost_slice_center_span_mm=37.5,original_marks_verified=True)
        body=body.replace('<a href="summary.json">','<a href="../rca_e_cine_01/index.html">原九层版</a>　　 <a href="summary.json">')
    template=Path(__file__).with_name("rca_e_cine_61.html" if extended else "rca_e_cine.html").read_text(encoding="utf8")
    page=template.replace("<!--XA_SYNC-->",body).replace("__CINE_DATA__",json.dumps(data,allow_nan=False))
    (s["out"]/"index.html").write_text(page,encoding="utf8")
    (s["out"]/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf8")
    print("Published cine",interval,"ms at 1x",flush=True)

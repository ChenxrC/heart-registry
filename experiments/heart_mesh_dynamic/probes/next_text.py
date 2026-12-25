"""Generate the study comparison from local stage artefacts."""


def pair(seq):
    return " / ".join("缺失" if a is None else f"{a:.2f}" for a in seq)


def describe(d):
    a = d["first"]
    m = a["metrics"]
    hold = m["hold"]["means"]
    s = d["shadow"]
    b = d["second"]
    lines = [
        f"""# 双病例右冠运动与配准评估

**结论**　主病例保留原骨性相机与原联合动态网格，增加按曝光区分的血管位置。补偿后双视角平均回投偏差 {pair(m["drift"]["mean_px"])} px，人工分叉六次观测均值 {a["mean_mark_px"]["drift"]:.2f} px。若直接将三维中点投回两幅原图，平均偏差为 {pair(m["reference"]["mean_px"])} px。当前无法证实唯一心动同步关系或患者真实三维精度，不支持临床定位和导丝导航。

## 1　主病例的两次曝光

按原始配对窗口保留帧，帧号从零起。相机、既有分割、主干提示及背景平移固定。以两主光轴叉积的单位方向为单一可观测方向，用主干站位 38% 到 54% 的对应射线有符号间距中位数，拟合窗口内的一条稳健直线。估计相对位移从 {m["drift_mm"][0]:.2f} 到 {m["drift_mm"][-1]:.2f} 模型 mm。每对曝光取中点位置减、加一半位移，各自用原相机回投。中点只是对称坐标选择。线性趋势不外推至其他心搏。它可能同时吸收异步、呼吸、追踪和几何偏差。

|主病例 S1 / S2|主干均值 px|主干 P95 px|反向均值 px|根部均值 px|
|---|---:|---:|---:|---:|"""
    ]
    for name, k, q in [
        ("上轮原联合", "baseline", d["baseline"]),
        ("本轮无补偿", "zero", m["zero"]),
        ("本轮三维中点直接投影", "reference", m["reference"]),
        ("本轮分曝光补偿", "drift", m["drift"]),
    ]:
        lines.append(
            f"|{name}|{pair(q['mean_px'])}|{pair(q['p95_px'])}|{pair(q['reverse_px'])}|{a['mean_mark_px'][k]:.2f}|"
        )
    lines.append(f"""
本轮无补偿组与补偿组使用相同的有序双目匹配和沿曲线平滑。与上轮相比还改变了三维曲线正则化，估计补偿贡献时应比较本轮两组。主干均值为回投点到原中心线的最近距离，反向均值从中心线指向回投。未使用主干中段以外的站位拟合位移，区间外回投从 {pair(m["zero"]["outside_band_mean_px"])} 降到 {pair(m["drift"]["outside_band_mean_px"])} px。

|分叉与帧号|上轮偏差 px|本轮无补偿 px|本轮补偿 px|
|---|---:|---:|---:|""")
    for r in a["marks"]:
        lines.append(
            f"|{r['branch']} {r['s1']}/{r['s2']}|{pair(r['baseline'])}|{pair(r['zero'])}|{pair(r['drift'])}|"
        )
    lines.append(f"""
新的曲线和侧支先保存再读取既有人工坐标。A 分叉改善，B 的两个视角都有退步。开发过程中已看过这些分叉，旧追踪提示及分割仍共享，不能作为盲测。三维射线间距是模型自洽量。

## 2　条件留出

- 排除当前帧对估计位移，再读取该帧对两条中心线重建。逐对均值 {pair(hold["drift_refit"])} px。
- 当前帧对完全不参与本次几何重建，只对前后两对的三维位置取均值，并用其余帧估计位移。留出均值由 {pair(hold["zero_prediction"])} 变为 {pair(hold["drift_prediction"])} px。仍共享上游标定、期相选择和追踪流程。端点没有双侧邻帧，CSV 留空。
- 换时差的试验沿用各自可用窗口。备选时差下补偿后回投为 {pair(a["alternative_windows"]["alternative"]["drift"]["mean_px"])} px，整帧预测为 {pair(a["alternative_windows"]["alternative"]["hold"]["means"]["drift_prediction"])} px。

## 3　骨性复核

旧人工 R1–R3 暂不改号。按 CT T9、T10 直接投影确定窗口，比较局部高通影像与模拟投影的归一化互相关。每组错层对照把模拟影像移动约一个相邻椎体高度，在双方都可见的像素上比较。训练外区域排除了训练掩膜和邻近 9 px，已知结果后的探索性检查不能独立确认层级。

|视角与 CT 候选|局部 NCC|同位 / 上一层|同位 / 下一层|训练外 NCC|训练外像素|
|---|---:|---:|---:|---:|---:|""")
    for n, g in s["bone"].items():
        for k in ["9", "10"]:
            v = g[k]
            vals = [pair([x["aligned"], x["other"]]) for x in v["shift_controls"]]
            lines.append(
                f"|S{n} T{k}|{v['ncc']:.3f}|{vals[0]}|{vals[1]}|{v['outside_training_ncc']:.3f}|{v['outside_training_pixels']}|"
            )
    lines.append("""
T10 在三视角均比两侧错层对照更相似。S7 T9 与相邻层难以区分，且 S1 只见部分椎体，仍需人工沿连续椎体编号。不能将 S2 和 S7 的同名人工弧段直接视为同一级。

## 4　心影范围与血管位置

在本机使用高分辨率模型重新分割心肌、四腔、主动脉和肺动脉。固定 S7 相机、极坐标中心、48 个方向和所有有效观测。比较各结构的径向投影并集。上部主动脉裁切平面取参考网格中心的 LPS 高度。这里的外缘只解释二维影像，不改动心肌本体，也不将动脉视作血管贴附靶面。

|静态组合|全帧绝对偏差 px|上 / 下 / 左 / 右 px|
|---|---:|---:|""")
    for label, k in [
        ("旧网格", "legacy"),
        ("仅心肌与心腔", "cardiac"),
        ("增加整段主动脉和肺动脉", "whole"),
        ("仅上部主动脉和肺动脉加心脏", "superior"),
    ]:
        v = s["shadow"][k]
        lines.append(
            f"|{label}|{v['absolute_px']:.2f}|{pair([v['sectors_px'][key] for key in ('upper', 'lower', 'left', 'right')])}|"
        )
    lines.append(f"""
组合方案是看过偏差后的假设。动态试验只在心脏主导的方向叠加既有 S7 相对运动。绝对误差 {s["dynamic"]["absolute_px"]:.2f} px，相对运动误差 {s["dynamic"]["relative_px"]:.2f} px，旧方案相对运动误差 {d["legacy_motion"]["fit_motion_px"]:.2f} px。新的绝对外缘更近，相对运动指标变差，因此两者分开保留。

按主干分段与三角面求交后的弧长统计，中点曲线在原联合网格内的长度为 {a["mesh"]["joint"]["fraction_by_length"]:.2%}。额外体位试验固定血管，只允许共同旋转和逐帧平移。假设间距为 +1.5 mm，以有符号距离和该假设之差的绝对值计分。五折每次留出一段连续主干及两侧各 10 个站位的训练缓冲，所有帧共同排除。原动态表面、分割和主干仍共享。这是约束敏感性分析，不能证明真实解剖位置。

|方案|网格内长度|全路径间距偏差 mm|五段留出偏差 mm|S1 候选边缘 px|额外旋转|
|---|---:|---:|---:|---:|---:|""")
    v = d["free"]["results"]["base"]
    lines.append(
        f"|原网格|{v['fraction_by_length']:.1%}|{v['mae_mm']:.2f}|—|{v['absolute_s1_edge_px']:.2f}|—|"
    )
    for name, k in [("强先验", "regular"), ("弱先验", "free")]:
        p = d[k]
        v = p["results"]["trial"]
        lines.append(
            f"|{name}|{v['fraction_by_length']:.1%}|{v['mae_mm']:.2f}|{p['held_mae_mm']:.2f}|{v['absolute_s1_edge_px']:.2f}|{p['trial']['rotation_deg']:.2f}°|"
        )
    lines.append(f"""
弱先验模型旋转分量触及边界。强先验模型的 S1 候选边缘变差。最远端留出段间距偏差从 {d["free"]["folds"][-1]["before_mm"]:.2f} 增至弱先验 {d["free"]["folds"][-1]["test_mm"]:.2f}、强先验 {d["regular"]["folds"][-1]["test_mm"]:.2f} 模型 mm。两个额外体位均未采纳。

## 5　第二例

第二例的 CT 与 XA 源端对应关系待核实，仅作条件测试。首轮读取器的拟合结果因层方向错误作废。按原始逐层 ImagePositionPatient、方向余弦与像素间距验证两角位置后，重新分割和配准。两例坐标和图像互不混用。

独立骨配准的保留像素 NCC 为 S1 / S2 / S3 {pair([d["second_calibration"][str(n)]["held"] for n in [1, 2, 3]])}。第二例按独立的 S2 与 S3 时间窗评估。用本地 DeepSA 概率图和分析时给定的路径提示提取主干，未获得人工同一分叉确认。邻帧预测只在有双侧邻帧的时刻进行。列内次序为 S2 / S3。

|S3 减 S2|无补偿回投 px|补偿回投 px|排除当前帧估计位移 px|整帧预测 px|
|---|---:|---:|---:|---:|""")
    for k, row in b["phase_windows"].items():
        lines.append(
            f"|{k}|{pair(row['zero']['mean_px'])}|{pair(row['drift']['mean_px'])}|{pair(row['hold']['means']['drift_refit'])}|{pair(row['hold']['means']['drift_prediction'])}|"
        )
    lines.append("""
## 6　验收边界

优先复核主病例标注的真实侧支开口、两幅图的 T10 标志及 S7 上缘是否包含大血管。新增病例优先选择有同步 ECG、三组以上覆盖同段右冠的角度、可核实 CT 关联且有可留出的标志点的数据。若要评估毫米位置精度，还需要同相三维参考或几何已知的模体。当前真实三维误差保留为空。""")
    return "\n".join(lines) + "\n"

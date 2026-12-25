"""Chinese summary generated entirely from the archived numbers."""


def fmt(x):
    return "无投影" if x is None else f"{x:.2f}"


def both(x):
    return " / ".join(fmt(v) for v in x)


def report(r, dirs):
    a = r["audit"]
    q = r["rca"]
    m = r["motion"]
    c = r["joint"]
    g = a["camera_sensitivity"]
    levels = a["level_sensitivity"]
    choices = levels["hypotheses"]
    best = q["phase_windows"]["best"]
    checks = r["mesh"]["checks"]
    held = g["joint"]["held_means"]
    sim = a["simulation"]
    common = a["common_window"]
    worst = max(g["joint"]["folds"], key=lambda row: row["interpolated"]["mean_px"][1])
    directions = m["s7"]["by_direction"]
    sectors = " / ".join(
        fmt(directions[k]["fit_absolute_px"]) for k in ("upper", "lower", "left", "right")
    )
    joint = m["comparisons"]["joint"]
    lines = [
        f"""# 右冠与心脏三视角配准评估

**本地研究结果，绝对几何未通过验证。** 采用固定相机组作为复核基线。主干在两视角平均回投误差为 {both(best["mean_px"])} px，三个人工分叉在两幅图上的六次观测平均偏差 {q["mark_mean_px"]:.2f} px。联合形变后仍有 {joint["fraction_by_length"]:.1%} 的主干长度位于心脏网格内。当前无法确认哪一版最接近真实解剖，也无法给出患者真实三维靶点误差（TRE，mm）。这些结果不能用于临床定位或导丝导航。

## 1 · 数据与坐标

- S1、S2 为分次造影。S7 为本例用作动态 DR 参考的 XA 序列，来自另一次采集。无已验证的同步心电时标。所有帧用从 0 起的原序号。
- 每个视角独立向同一 CT 配准，再软约束设备姿态差异。冻结相机后才重建右冠，人工分叉坐标在结果保存后读取。按各视角的参考帧估计背景平移。各自稳像后取中位数，骨标注另做平移补偿。
- CT 采用 LPS 毫米坐标。两种源侧假设分别拟合，按三视角训练相似度总和选取。选中假设内部镜像列坐标以保持右手基，展示和像素误差均回到原图。窗口外无相位外推。
- 独立性分为拟合内残差、条件留出或复核、已知真值仿真、独立患者三维验证四层。最后一层缺失。像素、模型毫米、相关系数和长度占比不可互换。同一病例的配对帧和各采样点相互相关，不能按独立病例计数。

## 2 · 骨性配准与互校验

局部对比度归一化互相关（NCC，越高越相似）基于骨增强可微 DRR，保留弱软组织信号。各层计算只读训练区域。S1 留出两条横带，S2/S7 留出 R1、R3 邻域。初值继承既往骨性试验，研究过程中已查看留出表现，属于内部检查。NCC 不是准确率。

|视角|初值留出 NCC|分开配准留出 NCC|联合训练 NCC|联合留出 NCC|另一局部解的心脏投影差 px|
|---|---:|---:|---:|---:|---:|"""
    ]
    for k, v in c["views"].items():
        lines.append(
            f"|S{k}|{v['seed']['held']:.3f}|{v['separate']['held']:.3f}|{v['train']:.3f}|{v['held']:.3f}|{v['other_cam_mean_pixel_shift']:.2f}|"
        )
    lines.extend(
        [
            "",
            f"联合候选中仅比较收敛且未触界的解，按全分辨率训练 NCC 总和选择 {c['selected']}。另一局部解取独立图像初值启动的联合试验。S7 对初值敏感。",
            "",
            "下表改变连续椎体编号，用 R2 选候选，R1/R3 给出两段弧到投影轮廓的等权平均距离。各值为 px。原始编号和坐标未改动。",
            "",
            "|编号假设|S2 R2|S2 R1/R3 均值|S7 R2|S7 R1/R3 均值|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, row in choices.items():
        i = 8 + int(key)
        lines.append(
            f"|T{i}–T{i + 2}|"
            + "|".join(fmt(row[k][f]) for k in ["2", "7"] for f in ("r2", "outer_mean"))
            + "|"
        )

    def level(v):
        first = 8 + levels[v]
        return f"T{first}–T{first + 2}"

    def cross(k):
        return " / ".join(
            "无支持" if v["target_to_support_px"] is None else fmt(v["target_to_support_px"])
            for v in choices["0"][k]
        )

    lines.append(f"""
S2、S7 分开选为 {level("s2")} 和 {level("s7")}。强制共用一组时，R2 两视角距离之和最小的是 {level("shared")}，仍有明显冲突。按原编号，把源图弧外接框内的 CT 顶点投向目标图，R1/R2/R3 到支持点的距离为 S2→S7 {cross("2_to_7")} px，S7→S2 {cross("7_to_2")}。无支持表示没有匹配的候选顶点，不能记作零。轮廓随视角变化，该检查不能证明椎体身份。S1 缺少同级人工骨标记。

## 3 · 固定相机与跨帧对应

按分叉间距变化相关选帧，再进行双视角有序对应、三角化和时间正则化。两列误差顺序均为 S1 / S2。平均与 P95 统计投影采样点到原图提取主干的最近距离。反向误差由原图中心线指向回投曲线。

|配对策略|S2 减 S1 帧号|对数|间距相关|主干均值 px|P95 px|反向均值 px|
|---|---:|---:|---:|---:|---:|---:|""")
    for k, label in [("best", "选中"), ("alternative", "备选"), ("equal_index", "同帧号")]:
        p = r["phase"][k]
        v = q["phase_windows"][k]
        lines.append(
            f"|{label}|{p['lag']:+d}|{len(v['pairs'])}|{p['r']:.3f}|{both(v['mean_px'])}|{both(v['p95_px'])}|{both(v['reverse_px'])}|"
        )
    lines.append(f"""
各窗口含不同配对帧。再限定共同的 S1 帧，三组分别从头重建，选中、备选、同帧号的均值依次为 {both(common["best"]["mean_px"])}、{both(common["alternative"]["mean_px"])}、{both(common["equal_index"]["mean_px"])} px。仅三对且 S2 帧不同，无法据此判定同步。

选中窗口对应射线间距均值 / P95 为 {best["mean_gap_mm"]:.2f} / {best["p95_gap_mm"]:.2f} 模型 mm。每次留出一对中间帧，单独三角化前后邻帧并取均值，预测误差均值为 {both(held["interpolated"])} px。沿用前帧为 {both(held["previous"])} px。S2 预测误差最大的是 {worst["s1"]}/{worst["s2"]}，该对分别为 {both(worst["interpolated"]["mean_px"])} px。留出仍共享全局时差、分割流程、背景和追踪提示。

只用各自单视角骨配准时，主干误差为 {both(g["separate"]["mean_px"])} px，与联合结果按等弧长采样比较的平均空间差为 {g["separate"]["model_delta_mm"]:.2f} 模型 mm。另一源侧假设的主干误差为 {both(g["direct"]["mean_px"])} px，平均空间差 {g["direct"]["model_delta_mm"]:.2f} 模型 mm。模型差值不能当作误差上界。

## 4 · 分叉复核和历史版本

人工分叉对应关系及方向的解释以本地复核记录为准。新重建不使用这些人工坐标做优化，历史开发已见过这些信息。自由中点是利用两个人工点自身做三角化的相容性检查。

|分叉|帧对|预测根部偏差 px|自由中点偏差 px|射线间距 模型 mm|
|---|---|---:|---:|---:|""")
    for row in q["marks"]:
        lines.append(
            f"|{row['branch']}|{row['s1']}/{row['s2']}|{both(row['error_px'])}|{both(row['midpoint_px'])}|{row['ray_gap_mm']:.2f}|"
        )
    lines.extend(["", "|版本|主干均值 px|人工根部均值 px|网格内长度占比|", "|---|---:|---:|---:|"])
    for v in r["legacy"]:
        label = {
            "raw": "旧原始",
            "rigid": "旧整体刚移",
            "previous": "旧贴附",
            "reviewed": "旧人工约束（参与拟合）",
        }[v["version"]]
        lines.append(
            "|"
            + label
            + "|"
            + both([x["mean"] for x in v["trunk_px"]])
            + f"|{v['mark_mean_px']:.2f}|{v['inside_length_pct']:.2f}%|"
        )
    lines.append(
        f"|本轮固定相机 + 联合动态网格|{both(best['mean_px'])}|{q['mark_mean_px']:.2f}|{joint['fraction_by_length']:.2%}|"
    )
    lines.append("""
旧结果从已保存的评估表读取，核对了三组人工坐标。各版相机、采样及心脏位置不同，旧版的零穿入来自约束，不能据此选真值。本轮 A、B 侧支仅在有路径提示的帧重建。侧支回投统计见 metrics.json 中的 side_branches。

## 5 · 心脏动态与表面关系
""")
    u = m["s7"]
    mo = m["motion"]
    lines.append(f"""S7 有效径向观测 {u["available"]} 个，使用轮廓相对时间均值的变化。拟合内径向运动平均绝对误差从 {u["static_motion_px"]:.2f} 变为 {u["fit_motion_px"]:.2f} px，绝对轮廓从 {u["static_absolute_px"]:.2f} 变为 {u["fit_absolute_px"]:.2f} px。取 {mo["count"]} 个形变模式，解释样本位移方差 {mo["explained"]:.1%}。不按帧号把 S7 与 S1/S2 同步。S1 左缘是未确认候选。下表留出指标按 5 个中间帧等权平均。近血管列衡量局部表面点运动与二维血管运动的差异，包含沿血管对应滑动。

|网格方案|全帧 S1 绝对边缘 px|留出 S1 边缘运动 px|留出近血管运动 px|主干位于网格内的长度占比|
|---|---:|---:|---:|---:|""")
    for k, label in [
        ("static", "静态 CT"),
        ("xa", "仅 XA"),
        ("joint", "XA + S7"),
        ("contact", "另加平移试验"),
    ]:
        v = m["comparisons"][k]
        o = mo["internal_frame_means"].get(k)
        lines.append(
            f"|{label}|{v['absolute_s1_edge_px']:.2f}|"
            + (f"{o['edge_sample_x_px']:.2f}|{both(o['near_rca_px'])}" if o else "未留出|未留出")
            + f"|{v['fraction_by_length']:.2%}|"
        )
    lines.append(f"""
按固定图像方向分区，S7 上 / 下 / 左 / 右四个 90° 扇区的绝对径向误差依次为 {sectors} px。该分区用于定位偏差，各方向都保留在拟合与评估中。可见影像边界和 CT 网格所含结构可能不同。

主干与网格逐线段求交，按所有帧总长度计算占比。联合模型到网格的有符号距离最小 / 中位 / 最大为 {both(joint["signed_range_mm"])} 模型 mm，负号表示网格内。网格边界定义、心脏静态位置、运动和相机均可能贡献偏差。平移试验只移动心脏，以 +1.5 mm 为假设间距，平移向量为 {both(m["contact_translation_mm"])} 模型 mm，保留作敏感性对照。

联合网格位移 P95 为 {joint["p95_motion_mm"]:.2f} 模型 mm。49 个插值状态的三角形面积比范围为 {both(joint["area_ratio_49"])}。{len(checks)} 个原始联合状态合计检测到 {sum(x["interior_intersections"] for x in checks)} 对内部自交。数值检查不覆盖所有中间时刻，也不能证明运动在生理上正确。

## 6 · 已知真值仿真

三视角合成投影由同一个渲染器生成，加入相对图像标准差 3% 的高斯噪声，相机起始扰动为 [3, −2, 4] mm 和 [0.8, −0.7, 0.6]°。恢复后检查点回投偏差 S1/S2/S7 依次为 {both([v["after_px"] for v in sim["synthetic_recovery"]])} px。CUDA 与 CPU 对照最大前向差 {sim["gradient"]["max_abs"]:.2e}，六维梯度最大相对 L2 差 {max(sim["gradient"]["relative_l2"]):.2%}。

固定几何且对应完全已知，对每个像素坐标独立加 1 px 标准差噪声，100 次模拟的三维点偏移均值 / P95 为 {sim["independent_pixel_sigma1"]["mean_model_mm"]:.2f} / {sim["independent_pixel_sigma1"]["p95_model_mm"]:.2f} 模型 mm。仿真未覆盖错层、误配、异步及形变，不能换算本例患者误差。

## 7 · 决策与下次验证

1. 优先复核 S2 与 S7 的骨性标志，沿连续椎体计数并找可重复识别的同一骨性点。若视野无重叠，保留两组各自编号，补同一骨性点可见的桥接视角。S1 另需可见骨性独立标志。
2. 优先复核 人工分叉点和 S2 残差大的帧。用 ECG 或额外同步信息区分不同心搏，补充从未参与开发的同相分叉与心缘，预先固定评估集合。
3. 需要独立、同相、空间坐标已核实的三维参考或已知几何模体，才能进一步验证毫米精度。新增留出投影只支持二维检验。保留原始与约束两版，不强制血管贴表面。

本目录包含 index.html、metrics.json、frames.csv、marks.csv 和 reproduction.json。上游同级目录如下。
""")
    for k, v in dirs.items():
        if k != "review":
            lines.append(f"- {k} · {v.name}")
    return "\n".join(lines) + "\n"

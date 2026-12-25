"""Offline coronary workflow. Evidence links stay relative to local research output."""

import argparse
import json
import math
import re
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2] / "artifacts"
ROLES = ["小模型", "计算代码", "Agent", "人工"]


def stage(
    code,
    title,
    subtitle,
    status,
    lead,
    inputs,
    out,
    work,
    gate,
    fail,
    evidence,
    links,
    media=(),
    method="",
):
    return dict(
        id=code,
        title=title,
        sub=subtitle,
        status=status,
        lead=lead,
        inputs=inputs,
        out=out,
        work=work,
        gate=gate,
        fail=fail,
        evidence=evidence,
        links=links,
        media=media,
        method=method,
    )


def stages():
    return [
        stage(
            "01",
            "病例配对与视角分组",
            "先指定拟合、修正与留出序列",
            "需复核",
            2,
            "多期 CTA、全段 XA 与采集头信息",
            "同例核查记录、独立序列清单",
            [
                "",
                "读出 CTA 层距、相位、方向及 XA 角度、帧间隔与曝光。按原序列唯一标识隔离。",
                "整理缺失字段、重复序列和候选方向，生成待复核清单。",
                "确认同一人、同一支冠脉、可用时间窗及视角用途。",
            ],
            "至少两路可辨认同一右冠。要评估未见方向需第三路。分组先于追踪、权重估计和调参。",
            "身份有冲突就暂停。缺少独立方向时只做留时段或技术演示。",
            "G 组使用 S2、S3。两路 XA 分次采集，序列号与心动时刻没有固定对应关系。",
            [
                ["候选病例筛选", "#cases"],
                ["多期覆盖核查", "rca_e_s5_01/index.html#chart"],
            ],
            [
                ["rca_g_01/G_S2_F17.png", "G · S2 预览"],
                ["rca_g_01/G_S3_F22.png", "G · S3 预览"],
            ],
            "rca_cycle_headers.py · rca_view_split.py",
        ),
        stage(
            "02",
            "CTA 三维分割",
            "心脏七类结构与右冠树",
            "已有实例",
            0,
            "已配对的多期 CTA 和参考期",
            "器官网格、右冠中心线及跨期位移",
            [
                "离线 nnU-Net 分割心肌、四腔及两条大血管。",
                "管腔寻径、法向再居中、侧支搜索。跨期配准，传递同一拓扑。",
                "汇总缺层、断支与形变异常。",
                "选参考期、入口及远端种子，核对主干与分叉。",
            ],
            "逐期检查血管连续性和截面。分开报告分割一致性、形变折叠和待确认侧支。",
            "重选种子或回到原层面修正。无法确认的分支只显示，不牵引机位。",
            "G 组有 45%、57%、69% 三期。以 57% 为参考。新病例须按自己的期相、网格和种子重建。",
            [
                ["同例器官与右冠", "rca_route_01/organs.html"],
                ["跨期追踪", "rca_g_01/index.html#curveMode"],
                ["侧支三维复核", "rca_g_arms_01/cine.html?step=17&branch=D1"],
            ],
            [
                ["rca_g_4d_01/mask57.png", "七类分割 · 57%"],
                ["rca_route_01/g57_retrace.png", "主干展开图"],
            ],
            "rca_g_organ_inference.py · rca_g_4d_warp.py · rca_g_ct_tree.py",
        ),
        stage(
            "03",
            "XA 逐帧二维分割",
            "主干、侧支与可见区间",
            "已有实例",
            0,
            "按视角独立解码的原始造影片段",
            "逐帧软掩膜、中心线、质量标记",
            [
                "DeepSA 逐帧估计血管概率。",
                "按连通性和时间连续性提取主干。保留原像素到网络裁图的映射。",
                "定位疑似断线、导管误入和视野突变帧。",
                "核对充盈、导管遮挡与主干走向，必要时补种子。",
            ],
            "低对比、遮挡、移床和裁边要逐帧标明。拟合只接收可靠区，保留整段的通过率。",
            "重新设定追踪起止点。没有可靠观测的时刻标为预测，不把插值算作实拍。",
            "网络使用预览尺度，几何评分须统一回原探测器像素。",
            [
                ["查看实拍提取", "rca_g_01/index.html#xa"],
                ["完整帧匹配", "rca_g_coupled_01/all.html"],
            ],
            [
                ["rca_g_01/trace_2.png", "G · S2 提取"],
                ["rca_g_01/trace_3.png", "G · S3 提取"],
            ],
            "rca_validation_xa.py · rca_g_cine_segment.py",
        ),
        stage(
            "04",
            "分叉对应与身份复核",
            "按主干顺序核对同名分叉",
            "需复核",
            3,
            "三维树与各视角二维中心线",
            "带置信度的分叉、方向与拒绝记录",
            [
                "可选局部分叉检测器只提候选。",
                "以沿主干的顺序、支路走向、极线距离和时间连续性排序。",
                "汇集冲突点并列出相邻帧供复核。",
                "明确根部、主干来向与侧支去向。逐对确认同名、不一致或看不清。",
            ],
            "优先选至少两处间隔开的同名分叉，另留可见点作检查。点数增加不能替代机位先验。",
            "单点只给弱约束。若方向相反、拓扑冲突或无法复现，回看分割并降级。",
            "G 组已有人工确认的双路分叉。新例必须重新判断。独立评分标签在模型冻结前不进入拟合。",
            [
                ["查看人工复核结果", "rca_g_manual_01/index.html#pairs"],
                ["分叉复核界面", "rca_g_pose_01/review.html"],
                ["侧支证据", "rca_g_tree_01/index.html#branch"],
            ],
            [
                ["rca_g_manual_01/manual_0_s2.png", "G · S2 同名点"],
                ["rca_g_manual_01/manual_0_s3.png", "G · S3 同名点"],
            ],
            "rca_g_branch_match.py · rca_g_manual.py",
        ),
        stage(
            "05",
            "机位与坐标校正",
            "固定几何，分开检查移床",
            "需复核",
            1,
            "射源距离、探测器参数、投照角、分叉",
            "每路相机投影矩阵及不确定性",
            [
                "",
                "统一 LPS 毫米与原图像素。按设备几何初始化，有限度地优化共享位姿和各路偏移。",
                "比较骨性背景、重复标定和跨时段漂移。",
                "核对左右方向、骨性对应与移床证据。",
            ],
            "分开核查静态背景一致性与血管重投影。对保留方向只允许预先规定的机位输入。",
            "背景不稳定就停止使用骨性变换。先排查裁图、方向和视野漂移，避免让血管吸收机位误差。",
            "G 组骨性检验未通过。S4 用于骨影检查，不能充当第三路右冠实拍验证。",
            [
                ["查看机位与骨性检查", "rca_g_pose_01/index.html#bone"],
                ["位姿对照", "rca_g_local_01/index.html#methods"],
            ],
            [
                ["rca_g_pose_01/pair_0_s2.png", "原始 S2"],
                ["rca_g_pose_01/pair_0_s3.png", "原始 S3"],
            ],
            "rca_g_pose_fit.py · rca_g_pose_bone.py",
        ),
        stage(
            "06",
            "心动时序校验",
            "独立时钟与连续相位匹配",
            "需复核",
            1,
            "帧时标、可用心电、可靠追踪段",
            "每路时间映射、有效窗与可信度",
            [
                "",
                "有同步 ECG 时按 R 峰标定相位。否则用分叉和主干运动做单调 DTW 初配，再连续细化。",
                "检查倒序、突跳、周期漂移和重复曝光。",
                "核对疑似错拍、快速运动与充盈不足区间。",
            ],
            "每段 XA 独立建钟。报告可匹配的实拍帧和不确定区间。CTA 形态权重不等同于 ECG 相位。",
            "拆分移床和弱显影片段。没有独立时间依据时，另报带时间对齐条件的检验。",
            "两路局部运动分别估计周期。缺少同步 ECG 时，不把单一周期强加给整棵树。",
            [
                ["时钟校验", "rca_g_decomp_01/clock.html"],
                ["局部周期证据", "rca_g_pulse_01/index.html#period"],
            ],
            [
                ["rca_g_coupled_01/edge_s2_16.png", "S2 边界帧"],
                ["rca_g_coupled_01/edge_s3_15.png", "S3 边界帧"],
            ],
            "rca_g_forest_clock.py · rca_g_decomp_clock.py · rca_g_pulse_period.py",
        ),
        stage(
            "07",
            "三维动态拟合",
            "时相、平移与局部形变",
            "已有实例",
            1,
            "机位、时间映射、CTA 位移与分叉",
            "连续三维主干、侧支与心脏表面",
            [
                "",
                "先拟合平移与相位，再开放局部形变。约束根部连接、弧长、曲率、应变与时间加速度。",
                "比较仅平移、加时相和加形变三种结果。",
                "复核大位移、侧支漂移、网格翻转与弱观测。",
            ],
            "误差按主干和侧支、直接观测和推断分开。同步检查异常应变与相邻帧跳动。",
            "局部误差小而其他角度变差时，回退到低自由度结果，复核分叉和时钟。",
            "G 组三期形变与右冠估计平移已驱动七类器官。心脏运动缺少逐帧三维真值。",
            [
                ["三维动态树", "rca_g_forest_01/cine.html?step=15&branch=M"],
                ["网格质量", "rca_g_forest_01/index.html#mesh"],
                ["快速运动对照", "rca_g_pulse_01/cine.html?step=6&compare=1"],
            ],
            [["rca_g_forest_01/preview.png", "G · 整树运动演示"]],
            "rca_g_forest.py · rca_g_forest_mesh.py · rca_g_heart_motion.py",
        ),
        stage(
            "08",
            "时序 DRR 回投",
            "按机位和帧时刻投影",
            "部分实现",
            1,
            "连续三维运动、相机与曝光时刻",
            "可评分的血管投影及分层演示",
            [
                "可选扩散模型仅改善展示质感。",
                "按每路实际射线和时间投影三维结构。有曝光窗时平均多个瞬时信号，缺失时只算帧时刻。",
                "核对投影方向、时间索引和显示标记。",
                "检查脊柱稳定、器官联动、投影重叠与视野裁切。",
            ],
            "几何评分使用原始 XA 标注或独立分割。合成图和扩散输出均不能当作观测。",
            "回到原实拍机位核对像素坐标和曝光索引。缺少可靠轮廓时不计分。",
            "G 组已有双路帧时刻回投。另可播放九个虚拟方向 × 65 个时点的仿真，骨影固定。实拍多机位曝光积分待验证。",
            [
                ["双路实拍回投", "rca_g_forest_01/cine.html?step=15&branch=M"],
                [
                    "播放心脏与右冠",
                    "rca_g_orbit_01/index.html?angle=20&bg=organ&outlines=1&part=1&play=1",
                ],
                ["时序 DRR 合成实验", "temporal_drr_01/index.html#design"],
            ],
            [["rca_g_orbit_01/heart-motion.gif", "G · 20° 心肌轮廓与综合投影（仿真）"]],
            "rca_g_4d_drr.py · rca_g_heart_raster.py · rca_g_heart_run.py",
        ),
        stage(
            "09",
            "实拍视角微调",
            "可选 · 仅用修正集",
            "待实测",
            1,
            "未参与初拟合、已指定用于微调的同支 XA",
            "修正前后两套模型和残差曲线",
            [
                "沿用冻结的分割器，提取实拍证据。",
                "先保存原解。仅在修正集逐项放开时差、位姿、平移和局部形变，每轮重新回投全部拟合方向。",
                "比较消融结果，提示回退和可疑帧。",
                "确认新增方向确为同一右冠，复核分支交换与异常牵拉。",
            ],
            "用时序 DRR 对齐真实观测。先查时钟和机位，跨多帧仍存在的局部偏差才允许牵引形变。",
            "只有三路时优先保留第三路评分。若用它微调，单独留出时间块，或另找第四个方向。",
            "图示来自 G 组既有双视角。真实第三视角的时序修正仍待新例验证。",
            [
                ["设计实拍验证", "#validation"],
                ["双视角修正参考", "rca_g_local_01/index.html#methods"],
                ["可控真值实验", "temporal_drr_01/compare.html"],
            ],
            [
                ["rca_g_local_01/local_0_s2.png", "G · S2 局部对照"],
                ["rca_g_local_01/local_0_s3.png", "G · S3 局部对照"],
            ],
            "拟接入 rca_g_4d_drr.py 的曝光积分及梯度，逐路传入实际相机和独立时钟",
        ),
        stage(
            "10",
            "独立验证与误差报告",
            "冻结模型，单独报告失败帧",
            "待实测",
            3,
            "锁定的模型、测试序列及评估规则",
            "逐视角与逐时段误差、覆盖率和失败清单",
            [
                "",
                "在相同可见段计算原图平面分叉距离、双向中心线距离及 P95、通过率、时间抖动与应变。",
                "核对分组隔离、输出表格、标记缺失指标。",
                "盲核对最差帧与失败原因，决定是否进入下例。",
            ],
            "拟合、微调、独立评估三栏分报。按序列和独立病例计数，插值位置不扩充实拍样本数。",
            "如测试信息参与了调参，将该集改列开发集。缺少第三路时只报告可检验的部分。",
            "G 已有留时和跨侧预测实验。两路均参与过开发，这些结果不能证明全新第三个右冠方向的精度。",
            [
                ["查看验证协议", "#validation"],
                ["既有留出分析", "rca_g_decomp_01/index.html#holdout"],
                ["整树误差复核", "rca_g_forest_01/index.html#held"],
            ],
            [
                ["rca_g_01/held_2.png", "既有 S2 检查"],
                ["rca_g_01/held_3.png", "既有 S3 检查"],
            ],
            "rca_view_split.py · rca_g_decomp_validate.py · rca_g_forest_validate.py",
        ),
    ]


def h_screen(root):
    """Show only previously screened frames and a matched aggregate report."""
    folder = root / "rca_h_screen_01"
    if not all((folder / f).is_file() for f in ("summary.json", "qc.json")):
        return None
    h, q = (json.loads((folder / f).read_bytes()) for f in ("summary.json", "qc.json"))
    if any(
        r.get("status") != "matched" or r["matches"] != 1 or r["phases"] != [70, 78, 86]
        for r in (h, q)
    ):
        raise ValueError("H needs a unique paired study")
    ct = q["ct"]
    images = {v["series"]: v for v in h["xa"]}
    runs = {v["series"]: v for v in q["xa"]}
    if (
        set(images) != set(range(1, 11))
        or set(runs) != set(images)
        or [images[i].get("preview_frame") for i in range(1, 11)]
        != [14, 19, 15, 22, 18, 16, 18, 17, 13, 7]
        or any(ct.get(k) != v for k, v in h["ct"].items())
    ):
        raise ValueError(
            "Screening changed. Review the new images before using these notes."
        )
    normals = []
    labels = [
        "拟合候选 · 下弯较展开，注意左侧裁切。",
        "拟合候选 · 下段支路可见，近端重叠。",
        "留出候选 · 回环缩短，须排除交叉假分叉。",
    ]
    cards = []
    for i in range(1, 11):
        img, v = images[i], runs[i]
        f = img["preview_frame"]
        file = f"H_S{i}_F{f}.png"
        if (
            img["preview"] != file
            or not (folder / file).is_file()
            or any(
                v.get(k) != value
                for k, value in img.items()
                if not k.startswith("preview")
            )
        ):
            raise ValueError("Missing or stale H preview")
        x, y = v["angles_deg"]
        a, b = map(math.radians, (x, y))
        # Same normal and ordering as rca_e_projection.project / rca_g_transfer.separation.
        normals.append(
            (math.sin(a), -math.cos(a) * math.cos(b), math.cos(a) * math.sin(b))
        )
        window = v.get("contrast_window")
        hint = f"对比度候选窗 {window['start']}–{window['end']} 帧" if window else ""
        cards.append(
            dict(
                id=f"S{i}",
                frames=v["frames"],
                img=file,
                meta=f"第 {f} 帧　·　{x:g}° / {y:g}°",
                note=labels[i - 1] if i <= 3 else "暂不纳入同支拟合",
                hint=hint,
            )
        )

    def pair(a, b):
        dot = sum(x * y for x, y in zip(normals[a - 1], normals[b - 1]))
        angle = math.degrees(math.acos(min(1.0, abs(dot))))
        return f"S{a}–S{b} {angle:.2f}°"

    link = q["link_qc"]
    if (
        link["read_errors"]
        or link["incomplete_keys"]
        or link["same_key_folders"] != 1
        or not ct["axial"]
        or not ct["privacy_ok"]
        or ct["contrast_hint"]
        or any(
            runs[i]["ecg"]
            or (runs[i]["frame_ms"] or 0) <= 0
            or runs[i]["frame_ms"] != runs[1]["frame_ms"]
            for i in (1, 2, 3)
        )
    ):
        raise ValueError("Re-evaluate candidate eligibility")
    patches = ct["bright_patch_qc"]
    if [v["sampled"] for v in patches] != [15] * 3 or [v["phase"] for v in patches] != [
        70,
        78,
        86,
    ]:
        raise ValueError("Missing CT checks")
    peaks = " / ".join(str(v["median_peak_hu"]) for v in patches)
    return dict(
        result="优先复核 S1、S2、S3。若同名分叉成立，先用 S1 + S2 拟合，锁定预测后再用 S3 评分。",
        coverage=f"每期 {ct['levels_per_phase']} 层，层厚 {ct['thickness_mm']:g} mm，覆盖 {ct['coverage_mm']:g} mm。三期相位跨度仅为 R–R 间期的 16%。CT 头缺少明确造影剂记录，需核查右冠显影。XA 有 {len(runs)} 路通过基础几何检查，另排除 {q['rejections']['short']} 路短序列。",
        views=cards,
        angles="　·　".join(pair(a, b) for a, b in [(1, 2), (1, 3), (2, 3)]),
        timing=f"三路均为 {runs[1]['frame_ms']} ms / 帧，未找到同步 ECG 标记。下方三张为各自的代表帧，尚未对时。候选窗仅据暗线对比度初筛，不用于定相或打分。",
        limit="下一步先复核两处同名分叉。若 S3 只能看到重叠段，则退回双路留时验证。若 S3 用于微调，修正后还需第四路才能独立检验新视角。",
        details=[
            [
                "同例核查",
                f"在服务器按姓名和出生日期严格匹配。在 {link['folders']} 个目录中仅一个目录命中该组合。未导出身份字段，仍需人工确认检查配对。",
            ],
            [
                "增强线索",
                f"CT 头没有明确造影剂记录。每期抽查 15 层，中心区约 10 mm 均匀方窗的最高均值取跨层中位数，依次为 {peaks} HU。这只能提示存在高密度区域，需看原层确认冠脉是否显影。",
            ],
            [
                "如何读图",
                "标注的两角为原始主角和次角。夹角沿用 G 组投影模型的名义光轴，未经标定。图像已裁边，帧号从 1 开始。筛查已看过预览，正式评分的分叉标签及时间参数须隔离。",
            ],
            [
                "时间与检验",
                "先在 S1、S2 上估计时间。若需利用 S3 的血管匹配帧号，结果应列为条件对齐。分开报告首次回投与适配后的原图像素残差，不能据此推断三维定位精度。",
            ],
        ],
        links=[["查看三路方案", "#validation"], ["如何核对分叉", "#flow/04"]],
    )


def build(root):
    folder = root / "rca_workflow_01"
    folder.mkdir(exist_ok=True)
    steps = stages()
    has_h = all(
        (root / "rca_h_fit_01" / p).is_file()
        for p in ("index.html", "methods.html", "review.html")
    )
    if has_h:
        for idx, name, file in [
            (2, "H 三期追踪", "methods"),
            (3, "H 逐帧实测", "index"),
            (4, "H 手工复核", "review"),
            (7, "H 平移对照", "methods"),
            (8, "H 实拍回投", "index"),
            (10, "H 留出结果", "index"),
        ]:
            steps[idx - 1]["links"].insert(0, [name, f"rca_h_fit_01/{file}.html"])
        steps[9]["status"] = "部分实测"
        steps[9]["evidence"] = (
            "H 已完成双路拟合和 S3 静态回投。留出路自动通过的帧不足，未达到连续时序验证条件。下图为 G 的旧实验。"
        )
    for s in steps:
        for path in [p for _, p in s["links"] if not p.startswith("#")] + [
            p for p, _ in s["media"]
        ]:
            url = urlsplit(path)
            file = root / url.path
            if not file.is_file() or not file.resolve().is_relative_to(root.resolve()):
                raise ValueError(path)
            if url.fragment and not re.search(
                r"""id=['"]""" + re.escape(url.fragment) + r"""['"]""",
                file.read_text(encoding="utf8"),
            ):
                raise ValueError(path)
    coverage = json.loads((root / "rca_e_s5_01/coverage.json").read_bytes())
    study = dict(
        roles=ROLES,
        steps=steps,
        n={
            k: coverage["totals"][k]
            for k in [
                "folders",
                "linked_folders",
                "linked_multi_thin",
                "linked_multi_full",
            ]
        },
    )
    study["screen"] = h_screen(root)
    if has_h and study["screen"]:
        study["screen"]["result"] = (
            "已实测 S1 + S2 拟合与 S3 留出回投。自动追踪未取得连续三帧，仍需复核起止点与同名分叉。"
        )
        study["screen"]["links"][:0] = [
            ["H 组实拍结果", "rca_h_fit_01/index.html"],
            ["复核同名点", "rca_h_fit_01/review.html"],
        ]
    template = Path(__file__).with_name("rca_workflow.html").read_text(encoding="utf8")
    html = template.replace(
        "__STUDY__",
        json.dumps(
            study, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", r"\u003c"),
    )
    pending = folder / "index.pending"
    pending.write_text(html, encoding="utf8")
    pending.replace(folder / "index.html")
    # Desktop file launchers may drop fragments when opening a Markdown path.
    for page, label in [
        ("roles", "执行分工"),
        ("validation", "实拍验证"),
        ("cases", "病例筛选"),
    ]:
        target = "index.html#" + page
        (folder / f"{page}.html").write_text(
            f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{label}</title>'
            f'<meta http-equiv="refresh" content="0;url={target}"><a href="{target}">{label}</a></html>',
            encoding="utf8",
        )
    print("Built workflow", len(steps), folder / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    build(parser.parse_args().root.resolve())

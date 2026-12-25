"""Generate the offline G workflow. Existing review images stay in their original folders."""

import argparse
import base64
import json
from pathlib import Path
from html.parser import HTMLParser
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPORTS = {
    "g": "rca_g_01",
    "m": "rca_g_manual_01",
    "t": "rca_g_tree_01",
    "p": "rca_g_pose_01",
    "l": "rca_g_local_01",
    "e": "rca_e_study_01",
    "cine": "rca_e_cine_61",
}


def step(
    key,
    number,
    color,
    title,
    sub,
    icon,
    link,
    evidence,
    question,
    method,
    result,
    caution,
    media=(),
    demo=None,
):
    group, _, fragment = link.partition("#")
    url = "../" + REPORTS[group] + "/index.html" + ("#" + fragment if fragment else "")
    images = []
    for ident, caption in media:
        tag, file = ident.split("/")
        images.append(["../" + REPORTS[tag] + "/" + file + ".png", caption])
    item = dict(
        key=key,
        code=number,
        color=color,
        title=title,
        sub=sub,
        icon=icon,
        url=url,
        evidence=evidence,
        question=question,
        method=method,
        result=result,
        caution=caution,
        media=images,
    )
    if demo:
        item["study_url"] = url
        item["url"] = "../" + REPORTS[demo] + "/index.html"
    return item


def nodes():
    return [
        step(
            "cta",
            "01",
            "ct",
            "冠脉 CTA · 3 个心动时相",
            "G 组 45% · 57% · 69%　｜　E 组演示",
            "stack",
            "g#cta",
            "E 组 CTA 61 层动态演示",
            "为什么叫“三期”？",
            "把一次心跳的周期记作 0% 到 100%。同一次冠脉 CTA 检查重建出三个时间点的图像，每个时间点称为一个心动时相，合起来简称“三期”。",
            "E 组演示用于比较同一层面的三期 CTA。后续配准使用 G 组的 45%、57%、69%，以 57% 为参考。",
            "E 组只在三个时相间往返播放，未覆盖完整心跳。G 组 CTA 与 XA 按姓名和出生日期匹配，仍有误配可能，也缺少心电同步证据。",
            [("g/curve_45", "45%"), ("g/curve_57", "57% 参考"), ("g/curve_69", "69%")],
            demo="cine",
        ),
        step(
            "trace",
            "02",
            "ct",
            "主干提取与跨期追踪",
            "57% 引导寻径 · 管腔再居中",
            "track",
            "g#curveMode",
            "主干追踪与修正对照",
            "为什么从 57% 开始追踪？",
            "G 组 CTA 的 DICOM 文件头记录了 45%、57%、69% 三个重建时相。程序预先选中间的 57% 作参考，便于向前、向后追踪。",
            "固定在 57% 时相，把心脏区域的相邻切片分成 12 组，逐组做最大密度投影（MIP）。沿图中血管标出路径，在三维管腔内寻找中心线，再将它传到 45% 和 69% 并分别修正。",
            "57% 是追踪起点。它与 XA 的心动时刻是否一致，仍需独立验证。",
            [("g/curve_69", "形变传递后"), ("g/adjusted_69", "法向修正对照")],
        ),
        step(
            "tree",
            "03",
            "ct",
            "三维主干与侧支树",
            "主干邻域搜索 · 跨期复查",
            "tree",
            "t#branch",
            "分支树与匹配证据",
            "哪些 CTA 侧支可以重复找到？",
            "沿主干搜索与管腔相连的近段路径。分别在四个阈值下提取、去重，再用根部弧长和 5 mm 走向比较各期候选。",
            "以参考期为起点，检查候选是否能在另一期得到重复阈值支持并互相匹配。",
            "CTA 复现只能说明提取稳定性。与 XA 的同名关系另行检验，侧支不反向牵引机位。",
            [("t/local_C6", "C6 · 单阈值"), ("t/local_C12", "C12 · 跨期支持")],
        ),
        step(
            "xa",
            "04",
            "xa",
            "双视角 XA 造影",
            "S2、S3 独立采集",
            "film",
            "g#xa",
            "双视角投影查看器",
            "同一条右冠在两个方向上是什么形状？",
            "从多段 X 线造影中选择 S2、S3，保留两路各自的帧序和成像参数。先比较主干的弯曲和分叉，再配对时间。",
            "先核对各段帧间隔。下图为复核采用的第一对帧。",
            "两个视角独立采集。帧号相近或轮廓相似，都不能证明同一心动时刻。",
            [("p/pair_0_s2", "S2 · 复核帧"), ("p/pair_0_s3", "S3 · 复核帧")],
        ),
        step(
            "dtw",
            "05",
            "xa",
            "血管分割与帧配对",
            "DeepSA 分割 · 部分 DTW",
            "wave",
            "g#timing",
            "部分 DTW 与参考帧追踪",
            "哪些配对可以进入后续拟合？",
            "DeepSA 分割可见血管，沿主干模板做往返追踪。另以影像运动信号运行部分动态时间规整（DTW），允许跳过不匹配帧。",
            "对三种跳过代价的配对取交集，并要求双侧主干均可跟踪。",
            "DTW 只配对两段 XA。训练时联合估计位姿和 CTA 期相，留出时冻结机位，再用单侧 XA 选期。",
            [("g/trace_2", "S2 · 参考帧"), ("g/trace_3", "S3 · 参考帧")],
        ),
        step(
            "manual",
            "06",
            "xa",
            "人工复核同名分叉",
            "按帧对核对根部与分支方向",
            "point",
            "m#pairs",
            "人工标注与逐帧复核",
            "人工确认了什么？",
            "在每对 XA 上分别标记 A、B 两处根部及其走向，确认 S2 和 S3 是否指向同一分叉。",
            "仅使用训练帧确认的同名根部估计相对偏移。留出帧的根部只用于评价。",
            "A、B 只在同一帧对内有对应含义。箭头表示方向，箭头终点不作为三维同名点。",
            [
                ("m/manual_0_s2", "S2 · 绿色 A，黄色 B"),
                ("m/manual_0_s3", "S3 · 同帧对的两处标志"),
            ],
        ),
        step(
            "geometry",
            "07",
            "geo",
            "设备投影几何",
            "DICOM 角度、距离与像素间距",
            "camera",
            "p",
            "机位方案对照",
            "三维中心线怎样投影到两个平面？",
            "用 DICOM 的主次角、源到探测器和患者的距离、像素间距建立标称透视模型。三维点沿源射线投到对应探测器。",
            "演示中可沿各点的投影射线调节血管深度，观察同一分叉在另一侧的偏差。",
            "演示中的相机、血管和运动均为合成，夹角已放大。可以解释深度歧义，不代表病例的实际三维位置。",
        ),
        step(
            "bone",
            "旁证",
            "bone",
            "CT 骨性背景核验",
            "独立检验 · 不参与拟合",
            "bone",
            "p#bone",
            "骨性核验原始结果",
            "静态骨性背景能独立确定机位吗？",
            "从 CTA 57% 中提取高密度骨性候选结构，比较其投影和 XA 背景。把一部分区域和 S4 视角留作独立检验。",
            "分别比较训练区域与留出区域的归一化互相关，检查校正是否能改善未参与拟合的区域。",
            "骨性结果不作为相机校正输入。目前只估计相对位姿，未完成 CT 坐标系中的绝对标定。",
        ),
        step(
            "offset",
            "08",
            "geo",
            "相对机位校正",
            "分叉极线约束 · 估计 S3 偏移",
            "epipolar",
            "m#metrics",
            "极线残差与外推检验",
            "两幅图的分叉能否约束机位？",
            "固定 S2，在训练帧上最小化根部到对应极线的距离，并对 S3 探测器平移加入零偏移先验。",
            "逐对留一时比较平均极线误差。前后两组互测时，每折只用训练组估计偏移。",
            "沿极线方向的约束仍弱。此处量的是二维点到线距离，与最终主干投影误差口径不同。",
            [
                ("m/registered_0_s2", "57% 主干回投 · S2"),
                ("m/registered_0_s3", "57% 主干回投 · S3"),
            ],
        ),
        step(
            "joint",
            "09",
            "join",
            "位姿与时相联合拟合",
            "双视角透视回投 · 共享刚体位姿",
            "merge",
            "t#timing",
            "时相选择与机位对照",
            "如何同时估计位置与心动形态？",
            "将四对 XA 按时间分成前后两组。每折用两对训练帧，为每对枚举三个实测 CTA 期相，共 9 种组合。每个组合通过稳健最小二乘拟合一个共享刚体位姿。",
            "用训练目标选出位姿与训练期相，再冻结机位，比较合并轮廓与单侧选期的主干误差。",
            "这里优化三维中心线的透视投影。没有对整幅 CTA 做端到端可微 DRR，也没有用留出侧误差挑选位姿。",
        ),
        step(
            "motion",
            "10",
            "join",
            "选期与局部运动估计",
            "平移 · 刚体 · 受约束 B 样条",
            "curve",
            "l#methods",
            "运动模型对照",
            "血管只需整体移动，还是需要局部弯曲？",
            "冻结机位后，用一个 XA 视角选出实测期，再比较平移、平移加旋转和三次 B 样条。样条用六个控制点，利用投影雅可比更新，并约束沿射线的位移、拉伸与弯曲。",
            "在相同的观测范围内比较各模型的拟合侧和对侧误差，检查增加形变自由度能否改善对侧预测。",
            "图中橙色为上轮基线，青色为形变后投影，绿色为 XA 追踪。两个方向独立估计，不能拼成同一个三维解。",
            [
                ("l/local_3_s2", "S2 · 由 S3 预测"),
                ("l/local_3_s3", "S3 · 由 S2 预测"),
            ],
        ),
        step(
            "test",
            "11",
            "join",
            "留出视角误差验证",
            "交换 S2 / S3 · 对侧留出",
            "check",
            "l",
            "最新留出检验及叠加图",
            "不看另一侧，还能预测准吗？",
            "只用一侧估计运动，把结果投到另一侧。交换方向重复。主指标为两条主干中心线间的双向平均最近距离，使用原生 512 × 512 探测器像素。",
            "按帧对比较整体平移和局部形变的主干误差，再复核存在跨期支持的分支是否通过唯一性检验。",
            "单例、相邻帧、共享追踪模板。尚未验证新病例、真实心动时刻和三维毫米精度。",
        ),
        step(
            "order",
            "补充",
            "join",
            "先平移，再选期",
            "补充试验",
            "curve",
            "l#phase",
            "补充试验与逐帧结果",
            "整体运动会影响选期吗？",
            "先给三个实测 CTA 期相各自估计一次平移，再用拟合侧的主干误差挑选期相，对侧只负责评分。",
            "与固定参考期后只做平移的结果比较，同时记录每对帧选中的实测期相。",
            "这是看过主试验后追加的探索。分支还需单独核对身份。",
        ),
        step(
            "sam",
            "历史",
            "ct",
            "E 组 · SAM 3.1 截面分割",
            "早期方法对照",
            "stack",
            "e#phases",
            "E 组三期分割复核",
            "SAM 3.1 在哪一步用过？",
            "E 组先在 74% CTA 上引导寻径，再沿中心线提取横截面，使用 SAM 3.1 复核局部管腔分割。",
            "E 组的三期是 67%、74%、81%。G 组使用独立的灰度寻径、追踪和侧支提取流程。",
            "此处仅回顾早期方法。E 组与当前 G 组的帧号、机位和误差不能混用。",
            [
                ("e/segments_67", "E · 67%"),
                ("e/segments_74", "E · 74%"),
                ("e/segments_81", "E · 81%"),
            ],
        ),
    ]


class Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        self.ids.add(dict(attrs).get("id"))


def build_vessel(folder, base, study, qc):
    """Link the G reference path and its existing 57% projections, without exporting geometry."""
    phases = {}
    for phase in base["phases"]:
        row = base["cta"]["phases"][str(phase)]
        phases[phase] = dict(
            length=round(row["length_mm"], 2),
            samples=row["samples"],
            supported=row["core_above_150"],
            src=f"../{REPORTS['g']}/curve_{phase}.png",
        )
    phases["retrace"] = dict(
        length=round(qc["length_mm"], 2),
        samples=qc["samples"],
        supported=qc["signal_count"],
        src="g57_retrace.png",
    )
    pairs = [r["frames"] for r in study["forks"]["rows"]]
    if pairs != [r["frames"] for r in study["joint"]["rows"]] or len(pairs) != 4:
        raise ValueError("The CTA and XA review sections disagree on frame pairs")
    frames = [
        [
            dict(
                view=v,
                frame=f,
                raw=f"../{REPORTS['p']}/pair_{i}_s{v}.png",
                projected=f"../{REPORTS['t']}/joint_{i}_s{v}.png",
            )
            for v, f in zip([2, 3], pair, strict=True)
        ]
        for i, pair in enumerate(pairs)
    ]
    phase_files = [p["src"] for p in phases.values()]
    for image in phase_files + [
        view[layer]
        for frame in frames
        for view in frame
        for layer in ("raw", "projected")
    ]:
        with Image.open(folder / image) as im:
            if im.size != ((240, 180) if image in phase_files else (240, 240)):
                raise ValueError(f"Unexpected preview dimensions for {image}")
            im.verify()
    data = dict(phases=phases, pairs=frames, reference=base["cta"]["reference_phase"])
    template = (ROOT / "rca_vessel_scene.html").read_text(encoding="utf8")
    if template.count("__VESSEL__") != 1:
        raise ValueError("Unexpected vessel template")
    html = template.replace(
        "__VESSEL__", json.dumps(data, ensure_ascii=False, allow_nan=False)
    )
    (folder / "vessel.html").write_text(html, encoding="utf8")


def g_viewers(folder, qc):
    """Use the finished G scene. Do not silently rebuild it from another case."""
    scene = (folder / "organs.html").read_text(encoding="utf8")
    if not (
        qc["reference_phase"] == 57
        and qc["label_count"] == 7
        and qc["grid_check_samples"] == qc["samples"]
        and qc["mode"] == "same_phase_retrace_cpr_assisted"
        and "focusRca" in scene
        and '"name":"右冠主干"' in scene
        and (folder / "three-local.js").is_file()
    ):
        raise ValueError(
            "A complete same-study CTA organ and right coronary model is required"
        )
    return [
        dict(
            key="organs",
            title="心脏分割与右冠主干",
            sub="57% 同例 · 七类结构与追踪血管",
            icon="stack",
            url="organs.html",
            color="ct",
            question="右冠与心脏各结构的位置关系如何？",
            method="在 G 组 57% CTA 上分割心肌、四个心腔、主动脉和肺动脉。把右冠主干从心脏裁块映射回同一体素网格，统一缩放显示。",
            result="黄色管线为右冠。点「聚焦右冠」观察走行，关闭「右冠透视」检查遮挡。可按结构显隐或单独显示主干。大血管只显示扫描范围内的部分。",
            caution=f"原三维坐标未留存。本次用原 CTA 展开图辅助重追踪，长 {qc['length_mm']:.2f} mm，原记录 {qc['original_length_mm']:.2f} mm。管径仅为示意，长度差不能当作定位误差。",
        ),
        dict(
            key="vessel",
            title="CTA 配准血管段",
            sub="三期展开 · 原始双视角回投",
            icon="tree",
            url="vessel.html",
            color="ct",
            question="配准用的是哪段血管？",
            method="原研究使用 G 组右冠主干中心线。先从 57% CTA 提取并居中，再向 45% 和 69% 传递。上下两条带从两个正交方向展开。",
            result="切换三期形态和四对造影帧，用投影开关比较白色主干与造影血管。双视角对照固定采用原研究 57% 主干。",
            caution="点「重追踪」查看三维页黄色主干的展开图，点「57%」切回原图。右侧 XA 回投和误差保留原研究结果。",
        ),
    ]


def build(folder):
    items = nodes()
    folder = folder.resolve()
    folder.mkdir(exist_ok=True)
    for item in items:
        for link in (item["url"], item.get("study_url")):
            if not link:
                continue
            url, _, frag = link.partition("#")
            parser = Anchors()
            parser.feed((folder / url).read_text(encoding="utf8"))
            if frag and frag not in parser.ids:
                raise ValueError(f"Missing {link}")
        for filename, _ in item["media"]:
            with Image.open(folder / filename) as im:
                im.verify()

    def load(key, name="summary"):
        return json.loads(
            (folder.parent / REPORTS[key] / (name + ".json")).read_bytes()
        )

    base = load("g")
    results = load("l", "study")
    summary = results["measured"]["summary"]
    prior = load("t", "study")
    manual = load("m", "manual_report")
    if not (
        base["phases"] == [45, 57, 69]
        and base["cta"]["reference_phase"] == 57
        and base["cta"]["measured_count"] == 3
        and base["cta"]["interpolated_count"] == 22
        and 0 <= base["primary"]["supported_count"] <= base["primary"]["dtw_count"]
        and not base["cta"]["sam_quality_available"]
        and 0 <= prior["tree"]["primary"] <= len(prior["tree"]["candidates"])
        and manual["counts"]["same"] > 0
    ):
        raise ValueError("Recheck the case-specific narrative")
    # Source all empirical numbers from the local reports. Fail on invalid
    # inputs rather than mixing measurements from different runs.
    frames = base["cta"]["phases"]["69"]
    counts = [
        frames["core_above_150"],
        base["comparison"]["phases"]["69"]["core_above_150"],
    ]
    stats = {
        "counts": counts,
        "samples": frames["samples"],
        "comparison": [
            base["cross"]["controls"][v]["fixed"]["69"] for v in ("reference", "refine")
        ],
        "distances": [
            summary[key]["held_px"] for key in ("base", "shift", "rigid", "local")
        ],
        "shiftAfter": results["phase_after"]["summary"]["shift"]["held_px"],
        "unique": summary["local"]["forks"]["primary"]["unique"],
        "timing": base["primary"]["dtw_count"],
        "usable": base["primary"]["supported_count"],
        "manual": manual["counts"]["same"],
    }
    json.dumps(stats, allow_nan=False)
    if (
        not all(0 <= count <= stats["samples"] for count in counts)
        or min(stats["distances"]) < 0
    ):
        raise ValueError("Invalid count or residual in the local research summary")
    page = (ROOT / "rca_route.html").read_text(encoding="utf8")
    cine = folder.parent / "rca_g_cine_01"
    if all((cine / n).is_file() for n in ("cine.html", "index.html")):
        page = page.replace(
            '<button id="sceneBtn">',
            '<a class="action" id="dynamicG" href="../rca_g_cine_01/cine.html">▶ 右冠动态配准</a>'
            '<button id="sceneBtn">',
        )
    joint = folder.parent / "rca_g_4d_01"
    if all((joint / n).is_file() for n in ("cine.html", "index.html")):
        page = page.replace(
            '<div class="actions"><a class="action" id="dynamicG"',
            '<div class="actions"><a class="action" id="jointG" href="../rca_g_4d_01/index.html">心脏与右冠 4D</a>'
            '<a class="action" id="dynamicG"',
        )

    full = folder.parent / "rca_g_coupled_01"
    if all((full / n).is_file() for n in ("all.html", "cine.html", "index.html")):
        page = page.replace(
            '<a class="action" id="jointG"',
            '<a class="action" id="fullG" href="../rca_g_coupled_01/all.html">全帧匹配</a>'
            '<a class="action" id="jointG"',
        )

    def inject(k, value):
        nonlocal page
        assert page.count(k) == 1
        page = page.replace(
            k, json.dumps(value, ensure_ascii=False).replace("<", r"\u003c")
        )

    inject("__STEPS__", items)
    inject("__LOCAL_METRICS__", stats)
    qc = json.loads((folder / "g57_qc.json").read_bytes())
    inject("__EARLY__", g_viewers(folder, qc))
    build_vessel(folder, base, prior, qc)
    # User-supplied teaching illustration. Embed the original PNG unchanged.
    ecg = folder / "ecg-reference.png"
    with Image.open(ecg) as im:
        if im.format != "PNG":
            raise ValueError("Expected the ECG illustration in PNG format")
        im.verify()
    inject(
        "__ECG__",
        "data:image/png;base64," + base64.b64encode(ecg.read_bytes()).decode("ascii"),
    )
    inject("__SCENE__", (ROOT / "rca_route_scene.html").read_text(encoding="utf8"))
    (folder / "index.html").write_text(page, encoding="utf8")
    print("Built", len(items) + 2, "linked sections including G joint viewer")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    build(cli.parse_args().folder)

"""Build an offline three-view XA feasibility review from screened, cropped inputs."""

import argparse
import base64
import csv
import json
import re
from io import BytesIO
from pathlib import Path

from PIL import Image

from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json
from .shade_rca_geometry import geometry_report


def check_preview(data):
    payload = base64.b64decode(data, validate=True)
    with Image.open(BytesIO(payload)) as im:
        if (
            im.mode != "L"
            or im.format != "PNG"
            or not 64 <= min(im.size) <= max(im.size) <= 240
            or im.info
        ):
            raise ValueError("Only small grayscale PNGs without metadata")
        im.verify()


def compile_study(case, study, selection, previews, timing):
    images = previews["images"]
    available = {v["run_key"]: v for v in study["runs"]}
    result = []
    keys = selection["keys"]
    if len(set(keys)) != 3 or len(keys) != 3:
        raise ValueError("Need 3 different exposures")
    for key in keys:
        if key not in available or available[key]["flags"]:
            raise ValueError("Ineligible or different study")
        row = available[key]
        info = images[key]
        when = timing[key]
        n, h, w = info["shape"]
        if (
            n != row["frames"]
            or n != when["frame_count"]
            or info["frame_time_ms"] != when["frame_time_ms"]
        ):
            raise ValueError("Frame or timing mismatch")
        x, y, u, v = info["crop_xyxy"]
        if not (0.12 * w <= x < u <= 0.88 * w and 0.12 * h <= y < v <= 0.88 * h):
            raise ValueError("Unsafe crop")
        frames = info["frames"]
        ids = [fr["index"] for fr in frames]
        if (
            not 1 <= len(frames) <= 3
            or ids != sorted(set(ids))
            or min(ids) < 0
            or max(ids) >= n
        ):
            raise ValueError("Unexpected frames")
        for fr in frames:
            check_preview(fr["png"])
        result.append(
            dict(
                series=row["series"],
                run_key=key,
                angles=row["angles_deg"],
                n=n,
                timing=when,
                view_frames=ids,
                crop=info["crop_xyxy"],
                preview_shape=info["shape"][1:],
                sid_mm=info["sid_mm"],
                sod_mm=info["sod_mm"],
                spacing_mm=info["spacing_mm"],
            )
        )
    geo = geometry_report([available[k] for k in keys])
    if geo["best"] is None:
        raise ValueError("Not three directions")
    result.sort(key=lambda r: r["series"])
    checks = previews["checks"][case["case_key"]]
    if checks["xa_study_count"] != 1 or checks["xa_id_count"] != 1:
        raise ValueError("Inconsistent XA header identities")
    return dict(
        case_key=case["case_key"],
        study_key=study["study_key"],
        geometry=geo,
        views=result,
        ct_xa_id_equal=checks["ct_xa_id_equal"],
        ct_xa_link_verified=False,
        rca_candidate=True,
        bifurcation_verified=False,
        phase_verified=False,
        note=selection["note"],
        initial=selection["initial"],
    )


def summary(data):
    n = data["counts"]
    lines = [
        "# 右冠三视角筛查与独立投影验证准备",
        "",
        f"本轮在 {n['folders']} 个目录中仅扫描既有训练组的 {n['cases']} 个目录，共 {n['studies']} 次 XA 检查，按 SOP 去重后 {n['runs']} 段。{n['eligible']} 段通过单段条件，{n['triple_studies']} 次检查存在三方向组合。没有一段头信息明确标记右冠。",
        "",
        "先按投照方向、采集顺序和帧数选择候选组，逐段复核裁边低分辨率预览。每段取约 46% 和 67% 处各一帧。以下是影像外观初筛，未遍历其余检查的像素，不能推算三视角出现率。",
        "",
        "| 顺序 | 研究键前缀 | 建议重建 | 建议留出 | 重建夹角 | 最小夹角 | 起始偏移（秒） |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for label, group in zip("ABC", data["groups"]):
        best = group["geometry"]["best"]
        a, b = best["baseline"]["series"]
        starts = " / ".join(f"{x['timing']['offset_s']:.3f}" for x in group["views"])
        lines.append(
            f"| {label} | {group['case_key'][:8]} | S{a} + S{b} | S{best['holdout_series']} | {best['baseline']['patient_x_deg']:.2f}° | {best['min_angle_deg']:.2f}° | {starts} |"
        )
    lines += [
        "",
        "主流程采用 patient_x 的重建夹角，同时复算 rotated_u。最小角取两种约定下所有配对的最小锐角。单段初筛要求至少 8 帧、静态机架及完整几何，三方向要求各对至少 12°。同一检查的序列按研究键和检查键归组，重复方向不充数。",
        "",
    ]
    for label, group in zip("ABC", data["groups"]):
        lines += [
            f"## {label} 组",
            "",
            group["note"],
            "",
            "| 序列 | 主角 / 次角（度） | 帧数 | 预览帧（1 起算） | 源探距（mm） |",
            "| --- | --- | ---: | --- | ---: |",
        ]
        for v in group["views"]:
            frames = "、".join(str(i + 1) for i in v["view_frames"])
            lines.append(
                f"| S{v['series']} | {v['angles'][0]:.2f} / {v['angles'][1]:.2f} | {v['n']} | {frames} | {v['sid_mm']:.0f} |"
            )
        lines += [""]
    lines += [
        "## 证据范围与后续验证",
        "",
        "入选序列的 FrameIncrementPointer 指向 FrameTime，帧间隔按各序列头信息读取。机架与床位段内静止。不同段间可能重新摆位，未发现可验证心电同步的头标记。每组时间均相对于入选三段中的最早采集时间。页面初始帧考虑了可见度，未作同相位匹配。",
        "",
        "三组的 CT 与 XA 患者编号集合均不相等。可能涉及不同编号系统。尚无可信配对证据，CT 不参与本轮。几何结果仅来自设备角度，不能代表标定精度、分叉对应或实际三维误差。",
        "",
        "1. 首选 A 组，核对中段侧支开口、主干走向与远端分支。预览取原片中央 388 × 388 像素，缩至 240 × 240。截断有可能来自裁边。导出的点位仅为预览比例坐标，不能充当原图精确标注。",
        "2. 在服务器内做原片定相和相机估计。拟合仅用 S1 与 S3，保留 S2 的血管和分叉。独立参考骨性结构确定 S2 相机，并事先固定定相规则。不可用 S2 血管误差反向选取相机或帧。",
        "3. 冻结后再比较共同分叉的 S2 像素偏差、可见段中心线距离和跨帧误差分布。当前没有这些误差数据。没有跨模态关联依据前不把该结果叠到同目录 CT。",
        "",
        "研究键、预览和任何导出标注只在本机研究目录保存。网页不加载网络资源。原始 DICOM 和完整序列留在服务器。",
    ]
    return "\n".join(lines) + "\n"


def deliver(folder, out):
    def read(filename):
        return json.loads((folder / filename).read_text("utf8"))

    inv = read("inventory.json")
    blocks = [read(p.name) for p in sorted(folder.glob("headers_*.json"))]
    cases = [c for block in blocks for c in block["cases"]]
    if sorted(c["case_key"] for c in cases) != sorted(inv["available"]):
        raise ValueError("Inventory mismatch")
    studies = [(c, s) for c in cases for s in c["xa_studies"]]
    runs = [r for _, s in studies for r in s["runs"]]
    if len(set(v["run_key"] for v in runs)) != len(runs):
        raise ValueError("Duplicate across cases")
    inventory = dict(
        folders=inv["folders"],
        cases=len(cases),
        studies=len(studies),
        runs=len(runs),
        eligible=sum(not r["flags"] for r in runs),
        side_hints=sum(r["header_hint"] != "unspecified" for r in runs),
        triple_studies=sum(
            geometry_report(s["runs"])["best"] is not None for _, s in studies
        ),
    )
    spec = read("review_selection.json")
    previews = read("pickA_frames.json")
    timing = read("pickA_timing.json")
    request = read("pickA_request.json")
    if len(spec) != 3 or previews["errors"] or inventory["side_hints"] != 0:
        raise ValueError("Expected frozen three-case protocol")
    groups = []
    payload = {}
    for item in spec:
        ck, sk = item["case_key"], item["study_key"]
        ((c, s),) = [
            (c, s) for c, s in studies if c["case_key"] == ck and s["study_key"] == sk
        ]
        if not set(item["keys"]) == set(request["cases"][ck]) or any(
            request["cases"][ck][k] != sk for k in item["keys"]
        ):
            raise ValueError("Changed selection")
        group = compile_study(c, s, item, previews, timing)
        if group["ct_xa_id_equal"] is not False:
            raise ValueError("Review linkage status")
        for row, initial in zip(group["views"], item["initial"], strict=True):
            key = row["run_key"]
            if (
                not re.fullmatch("[0-9a-f]{16}", key)
                or initial not in row["view_frames"]
            ):
                raise ValueError("Frame not available")
            t = row["timing"]
            if not (
                t["frame_time_pointer"]
                and t["frame_time_ms"] is not None and t["frame_time_ms"] > 0
                and not t["has_ecg_markers"]
                and t["positioner_motion"] == t["table_motion"] == "static"
                and t["offset_s"] is not None
            ):
                raise ValueError("Review timing assumptions")
            payload[key] = [f["png"] for f in previews["images"][key]["frames"]]
        groups.append(group)
    if len({x["timing"]["frame_time_ms"] for g in groups for x in g["views"]}) != 1:
        raise ValueError("Frame intervals differ across selected views")
    data = dict(schema=1, counts=inventory, groups=groups)
    root = Path(__file__).resolve().parents[3] / "web" / "rca_shortlist"
    out = reserve_output([folder, root], out)
    for file in ("index.html", "style.css", "app.js"):
        (out / file).write_bytes((root / file).read_bytes())
    write_json(out / "report.json", data)
    with (out / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "group",
                "source_series",
                "target_series",
                "patient_x_deg",
                "rotated_u_deg",
                "use_for_fit",
            ]
        )
        for label, g in zip("ABC", groups):
            for pair in g["geometry"]["pairs"]:
                w.writerow(
                    [
                        label,
                        *pair["series"],
                        round(pair["patient_x_deg"], 4),
                        round(pair["rotated_u_deg"], 4),
                        pair["run_keys"]
                        == g["geometry"]["best"]["baseline"]["run_keys"],
                    ]
                )
    (out / "README.md").write_text(summary(data), encoding="utf8")
    (out / "data.js").write_text(
        "window.REVIEW="
        + json.dumps(
            dict(summary=data, pixels=payload), allow_nan=False, separators=(",", ":")
        )
        + ";\n",
        encoding="utf8",
    )
    write_json(out / "checkpoint.json", {p.name: sha256(p) for p in out.iterdir()})


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out"):
        a.add_argument(name, type=Path)
    deliver(**vars(a.parse_args()))

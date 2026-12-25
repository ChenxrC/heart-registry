"""Recompute a locked two-landmark translation test from native camera parameters."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ctdr_pipeline.heart_mesh_motion.dual_landmark import translation_test
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged, read_bytes_snapshot, read_json_snapshot, reserve_output, sha256, write_json,
)
from ctdr_pipeline.heart_mesh_motion.three_view_landmark import native_point
from .next_calibrate import nominal
from .shade_rca_landmark import validate_header


def verify_export(review, expected_digest):
    if (
        review["schema"] != "rca-second-branch-v1"
        or review["parent_data_sha256"] != expected_digest
        or review["locked"] is not True
        or review["phase_verified"] is not False
        or review["camera_calibrated"] is not False
        or review["crop_xyxy"] != [62, 62, 450, 450]
        or [g["label"] for g in review["groups"]] != ["A", "B"]
    ):
        raise ValueError("Wrong, unsealed or unrelated second-branch review")


def check_value(actual, expected):
    value = np.asarray(actual)
    if (
        value.dtype.kind not in "iuf" or value.shape != np.shape(expected)
        or not np.allclose(value, expected, rtol=0, atol=1e-7)
    ):
        raise ValueError("Coordinates or recomputed metric differ from the saved review")


def read_points(record, parent, crop):
    if record["label"] != parent["label"] or parent["confirmation"]["decision"] != "same":
        raise ValueError("Unverified P1 or wrong group")
    if record["decision"] != "same":
        raise ValueError("P2 needs three confirmed observations")
    clicks = parent["clicks"]
    keys = sorted(clicks, key=lambda k: clicks[k]["series"])
    if len(keys) != 3 or len(record["views"]) != 3:
        raise ValueError("Expected three observations")
    p1, p2, series = {}, {}, {}
    for k, view in zip(keys, record["views"], strict=True):
        original = clicks[k]
        role = "translation_test" if k == parent["held"] else "input"
        if (
            type(view["series"]) is not int or view["series"] != original["series"]
            or type(view["frame_one_based"]) is not int
            or view["frame_one_based"] != original["index"] + 1
            or view["role"] != role
        ):
            raise ValueError("Series, frame or fit role mismatch")
        p1[k] = native_point(crop, original["normalized"])
        p2[k] = native_point(crop, view["p2_normalized"])
        check_value(original["point_xy"], p1[k])
        check_value(view["p1_xy"], p1[k])
        check_value(view["p2_xy"], p2[k])
        if np.linalg.norm(p1[k] - p2[k]) < 388 / 240:
            raise ValueError("P2 repeats P1 within one preview pixel")
        series[k] = view["series"]
    return p1, p2, series


def analyze(record, parent, base, fields, crop):
    p1, p2, series = read_points(record, parent, crop)
    split = base["geometry"]["best"]
    pair, target = split["baseline"]["run_keys"], split["holdout_run_key"]
    if (
        parent["pair"] != pair or parent["held"] != target
        or any(parent[k] != base[k] for k in ("case_key", "study_key"))
    ):
        raise ValueError("Original split changed")
    cams = {}
    for view in base["views"]:
        k = view["run_key"]
        validate_header(view, fields[k])
        if (
            view["series"] != series[k] or view["crop"] != crop
            or view["preview_shape"] != [512, 512]
            or parent["clicks"][k]["index"] not in view["view_frames"]
        ):
            raise ValueError("Base series or preview mismatch")
        cams[k] = nominal(dict(
            primary=view["angles"][0], secondary=view["angles"][1],
            sid=view["sid_mm"], sod=view["sod_mm"], spacing=view["spacing_mm"],
        ), np.zeros(3))
    main = translation_test(cams, p1, p2, pair, target)
    check_value(parent["held_error_px"], main["before_px"])
    check_value(parent["views"][target]["delta_xy"], main["p1_delta_xy"])
    # Browser numbers are checked only after solving from the clicks.
    for key, ref in {
        "p1_delta_xy": main["p1_delta_xy"], "p2_delta_xy": main["p2_delta_xy"],
        "shift_xy": main["shift_xy"], "p1_before_px": main["before_px"],
        "p1_after_px": main["after_px"],
    }.items():
        check_value(record["diagnostic"][key], ref)

    def names(keys):
        return " + ".join(f"S{series[k]}" for k in keys)

    rotations = []
    for other in pair:
        alt = [k for k in series if k != other]
        out = translation_test(cams, p1, p2, alt, other, stress=False)
        rotations.append(dict(inputs=names(alt), target_series=series[other],
                              before_px=out["before_px"], after_px=out["after_px"]))
    return dict(label=record["label"], inputs=names(pair), target_key=target,
                target_series=series[target], target_frame=parent["clicks"][target]["index"]+1,
                views=[dict(series=series[k], frame=parent["clicks"][k]["index"]+1,
                            p1=p1[k].tolist(), p2=p2[k].tolist()) for k in series],
                exploratory_splits=rotations, **main)


def summary(rows):
    lines = [
        "# 第二分叉能否校正原分叉的投影偏差",
        "",
        "两组均确认同一新分叉，已锁定。使用原三视角清单和设备参数独立复算，核对了原标记、裁边坐标、序列、帧号、分工、网页导出值及来源摘要。",
        "",
        "## 主要结果",
        "",
        "保留初次评估指定的两幅输入图。分别由两条射线公垂线的中点重建 P1、P2，将它们回投到第三幅。仅按 P2 的人工位置减去预测位置得到一次二维平移，再检验 P1。第三幅图已经提供 P2，独立检验仅针对 P1 这个点。坐标以 512 × 512 原片像素表示，右、下为正。",
        "",
        "| 组 | 输入 | 检验图 | 平移量 (x, y) | P1 校正前 | 校正后 | 下降 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        dx, dy = r["shift_xy"]
        lines.append(f"| {r['label']} | {r['inputs']} | S{r['target_series']} 第 {r['target_frame']} 帧 | "
                     f"({dx:+.2f}, {dy:+.2f}) | {r['before_px']:.2f} | {r['after_px']:.2f} | {r['reduction_pct']:.2f}% |")
    lines += [
        "", "## 为什么平移后仍有误差", "",
        "平移保持两点间的向量不变。校正后 P1 残差恰好等于两分叉原始回投残差之差。即使把两点都用于拟合，最佳统一平移也只能将这段差向量平分。该下限反映训练点上的拟合能力，不能充当独立验证。方向角按原图顺时针为正，取预测方向减去人工方向。",
        "",
        "| 组 | P1 残差 (x, y) | 人工间距 px | 预测间距 px | 方向差 | 两点共拟合时最小最大误差 px | P1 / P2 输入射线间距（模型 mm） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        x, y = r["after_delta_xy"]
        lines.append(f"| {r['label']} | ({x:+.2f}, {y:+.2f}) | {r['observed_length_px']:.2f} | "
                     f"{r['predicted_length_px']:.2f} | {r['angle_deg']:+.2f}° | {r['two_point_minimax_px']:.2f} | "
                     f"{r['p1']['gap_mm']:.2f} / {r['p2']['gap_mm']:.2f} |")
    lines += [
        "", "## 对点击位置的敏感性", "",
        "每个分叉在三张图各有两个坐标。十二个坐标各独立取 −2、0、+2 个预览像素的偏移，等于原片每轴约 ±3.23 px。每组逐一比较同一套扰动下的校正前后误差。数值均来自离散网格，不能当成连续最坏界、概率或置信区间。实际点击精度尚未测量。",
        "",
        "| 组 | 改善次数 / 总数 | 校正后范围 px | 改善量范围 px | 方向差范围 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        s = r["stress"]
        low, high = s["after_range_px"]
        lo, hi = s["gain_range_px"]
        a, b = s["angle_range_deg"]
        lines.append(f"| {r['label']} | {s['improved']:,} / {s['count']:,} | {low:.2f} 至 {high:.2f} | "
                     f"{lo:+.2f} 至 {hi:+.2f} | {a:+.2f}° 至 {b:+.2f}° |")
    lines += [
        "", "## 更换视角组合后的事后检查", "",
        "保持标记与帧号不变，轮流更换第三幅图。不同组合共享标记，不能作为独立样本。表中的误差不能用于替换预先指定结果。",
        "", "| 组 | 输入 | 检验图 | 校正前 px | 校正后 px |", "|---|---|---|---:|---:|",
    ]
    for r in rows:
        for x in r["exploratory_splits"]:
            lines.append(f"| {r['label']} | {x['inputs']} | S{x['target_series']} | {x['before_px']:.2f} | {x['after_px']:.2f} |")
    lines += [
        "", "## 结论边界", "",
        "这里的平移量作用于预测投影，不更新相机参数。线段方向与长度的差异还可能来自采集时相、投影模型、点位及局部运动。仅凭两点不能辨认成因。原始人工标注来自 240 × 240 裁边预览，尚未完成心动同步、CT 关联或患者三维误差验证。",
        "",
        "下一步可先从骨性背景估计机位，再避开两处标记独立选相。换帧后跟踪并复核同名点，比较原始、单独校正机位、单独定相及两者联合的结果。若根据本轮结果调参，另留新分叉或新病例验证。",
    ]
    return "\n".join(lines)+"\n"


def run(root, review, out):
    parent = root / "rca_landmark_02"
    source = root / "rca_three_view_01"
    headers = root / "rca_server_screen_02" / "pickA_camera_fields.json"
    ui = Path(__file__).resolve().parents[3] / "web" / "rca_dual_result"
    snapshots = {}

    def read(path, expected=None):
        obj, snapshots[path] = read_json_snapshot(path, expected_sha256=expected)
        return obj

    imported = read(review)
    cp = read(parent / "checkpoint.json")
    verify_export(imported, cp["data.js"])
    old = read(parent / "report.json", cp["report.json"])
    js = parent / "data.js"
    raw, snapshots[js] = read_bytes_snapshot(js, expected_sha256=cp["data.js"])
    text = raw.decode("utf8").strip()
    if not text.startswith("window.AUDIT=") or not text.endswith(";"):
        raise ValueError("Unexpected audit format")
    if json.loads(text[len("window.AUDIT="):-1])["result"] != old:
        raise ValueError("Old report and browser data differ")
    hashes = old["sha256"]
    base = read(source / "report.json", hashes["source"])
    fields = read(headers, hashes["headers"])
    groups = []
    for rec in imported["groups"]:
        original, = [t for t in old["groups"] if t["label"] == rec["label"]]
        data, = [t for t in base["groups"] if t["case_key"] == original["case_key"]
                 and t["study_key"] == original["study_key"]]
        groups.append(analyze(rec, original, data, fields, imported["crop_xyxy"]))
    report = dict(schema="rca-dual-analysis-v1", groups=groups, phase_verified=False,
                  camera_calibrated=False, patient_3d_tre_mm=None,
                  sha256=dict(export=snapshots[review], parent_data=cp["data.js"],
                              parent_report=cp["report.json"], source=hashes["source"],
                              headers=hashes["headers"]))
    assets = {}
    for name in ("app.js", "index.html", "style.css"):
        assets[name], snapshots[ui/name] = read_bytes_snapshot(ui/name)
    notes = summary(groups)
    assert_unchanged(snapshots)
    if out.resolve().parent != root.resolve():
        raise ValueError("Result must be a sibling of the original preview folder")
    out = reserve_output([parent, source, review, headers, ui], out)
    for name, raw in assets.items():
        (out/name).write_bytes(raw)
    write_json(out/"report.json", report)
    (out/"result.js").write_text("window.DUAL="+json.dumps(report, allow_nan=False)+";\n", encoding="utf8")
    (out/"README.md").write_text(notes, encoding="utf8")
    with (out/"metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "target_series", "frame_one_based", "shift_x_px", "shift_y_px",
                         "p1_before_px", "p1_after_px", "gain_px", "reduction_pct", "dx_after_px",
                         "dy_after_px", "observed_length_px", "predicted_length_px", "angle_deg",
                         "stress_improved", "stress_count"])
        for r in groups:
            writer.writerow([r["label"], r["target_series"], r["target_frame"], *r["shift_xy"],
                             r["before_px"], r["after_px"], r["gain_px"], r["reduction_pct"],
                             *r["after_delta_xy"], r["observed_length_px"], r["predicted_length_px"],
                             r["angle_deg"], r["stress"]["improved"], r["stress"]["count"]])
    assert_unchanged(snapshots)
    write_json(out/"checkpoint.json", {p.name: sha256(p) for p in out.iterdir()})
    for r in groups:
        print(r["label"], round(r["before_px"], 3), round(r["after_px"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "review", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))

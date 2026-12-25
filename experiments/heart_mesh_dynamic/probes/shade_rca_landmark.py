"""Strict import of a three-view review and post hoc one-point consistency tests."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_json_snapshot,
    read_bytes_snapshot,
    reserve_output,
    write_json,
    sha256,
)
from ctdr_pipeline.heart_mesh_motion.three_view_landmark import evaluate, native_point
from .next_calibrate import nominal
from .shade_rca_report import check_preview


def validate_group(g, record, votes, confirmations):
    if (g["case_key"], g["study_key"]) != (record["case_key"], record["study_key"]):
        raise ValueError("Wrong case or XA study")
    if len(record["views"]) != 3 or len(g["views"]) != 3:
        raise ValueError("Three views required")
    tokens = []
    clicks = {}
    for v, p in zip(g["views"], record["views"], strict=True):
        if (
            p["run_key"] != v["run_key"]
            or p["series"] != v["series"]
            or p["crop_xyxy"] != v["crop"]
        ):
            raise ValueError("Run or crop mismatch")
        if v["preview_shape"] != [512, 512] or v["crop"] != [62, 62, 450, 450]:
            raise ValueError("Unexpected source grid")
        ids = [item["index_zero_based"] for item in p["frames"]]
        j = p["active_index"]
        if (
            type(j) is not int
            or not 0 <= j < v["n"]
            or ids != v["view_frames"]
            or ids.count(j) != 1
        ):
            raise ValueError("Active frame mismatch")
        chosen = p["frames"][ids.index(j)]
        xy = native_point(p["crop_xyxy"], chosen["normalized_xy"])
        tokens.append(v["run_key"] + "_" + str(j))
        clicks[v["run_key"]] = dict(
            index=j,
            point_xy=xy.tolist(),
            normalized=chosen["normalized_xy"],
            series=v["series"],
        )
    if len(clicks) != 3:
        raise ValueError("Duplicate view")
    token = "|".join(tokens)
    if token in votes:
        if votes[token] != "same" or token in confirmations:
            raise ValueError("Unconfirmed or contradictory review")
        provenance = "export"
    elif confirmations.get(token) == "same":
        provenance = "chat"
    else:
        raise ValueError("Missing confirmation for active frames")
    return token, provenance, clicks


def validate_header(v, h):
    values = h["values"]
    expected = dict(
        PositionerPrimaryAngle=[v["angles"][0]],
        PositionerSecondaryAngle=[v["angles"][1]],
        ImagerPixelSpacing=v["spacing_mm"],
        DistanceSourceToDetector=[v["sid_mm"]],
        DistanceSourceToPatient=[v["sod_mm"]],
    )
    for k, ref in expected.items():
        if values.get(k) != ref:
            raise ValueError("Changed camera metadata")
    shutter = dict(
        ShutterLeftVerticalEdge=[1.0],
        ShutterRightVerticalEdge=[512.0],
        ShutterUpperHorizontalEdge=[1.0],
        ShutterLowerHorizontalEdge=[512.0],
    )
    if (
        any(values.get(k) != x for k, x in shutter.items())
        or h["present"]
        or h["flip"] is not None
        or set(values) != set(expected) | set(shutter)
    ):
        raise ValueError("Camera fields changed. Reassess geometry and report.")


def analyze(base, records, votes, confirmations, fields):
    groups = base["groups"]
    out = []
    used = set()
    keys = set()
    if len(groups) != 3 or len(records) != 3:
        raise ValueError("Wrong review length")
    for label, g, record in zip("ABC", groups, records, strict=True):
        token, provenance, clicks = validate_group(g, record, votes, confirmations)
        used.add(token)
        keys.update(clicks)
        cams = {}
        for v in g["views"]:
            k = v["run_key"]
            validate_header(v, fields[k])
            cams[k] = nominal(
                dict(
                    primary=v["angles"][0],
                    secondary=v["angles"][1],
                    sid=v["sid_mm"],
                    sod=v["sod_mm"],
                    spacing=v["spacing_mm"],
                ),
                np.zeros(3),
            )
        best = g["geometry"]["best"]
        pair = best["baseline"]["run_keys"]
        held = best["holdout_run_key"]
        position = {k: np.asarray(x["point_xy"]) for k, x in clicks.items()}
        audit = evaluate(cams, position, pair, held)
        out.append(
            dict(
                label=label,
                case_key=g["case_key"],
                study_key=g["study_key"],
                confirmation=dict(source=provenance, token=token, decision="same"),
                clicks=clicks,
                timing_aligned=False,
                camera_calibrated=False,
                patient_3d_tre_mm=None,
                **audit,
            )
        )
    if (
        len(keys) != 9
        or keys != fields.keys()
        or used != (set(votes) | set(confirmations))
    ):
        raise ValueError("Unexpected reviews or missing runs")
    errors = np.asarray([g["held_error_px"] for g in out])
    return dict(
        schema="xa-one-point-v1",
        groups=out,
        model="Earlier two-view/holdout choice. Nominal patient_x shared origin, mirrored x, original frames.",
        held_mean_px=float(errors.mean()),
        held_rms_px=float(np.sqrt(np.mean(errors**2))),
    )


def summary(report):
    rows = [
        "# 三视角同名分叉的首次回投检查",
        "",
        "每组使用一个分叉点。A、B 的判断来自用户对确切帧号的补充确认，C 的判断来自原始 JSON。点位与帧号全部保留。标注针对同一分叉，未确认同一心动时相。",
        "",
        "## 预先指定的留出结果",
        "",
        "| 组别 | 输入序列与帧 | 留出序列与帧 | 射线锐角 | 两射线间距（模型 mm） | 留出偏差（原图 px） |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for g in report["groups"]:

        def name(k):
            t = g["clicks"][k]
            return f"S{t['series']} 第 {t['index'] + 1} 帧"

        fit = g["fit"]
        rows.append(
            f"| {g['label']} | {' + '.join(map(name, g['pair']))} | {name(g['held'])} | {fit['rays_deg']:.2f}° | {fit['gap_model_mm']:.2f} | {g['held_error_px']:.2f} |"
        )
    rows += [
        "",
        f"三组的留出像素欧氏距离均值为 {report['held_mean_px']:.2f} px，均方根为 {report['held_rms_px']:.2f} px。输入两条射线的间距是当前投影模型下的不一致量。C 组的两条输入射线相距最远，不能仅按留出误差排序。",
        "",
        "## 标注误差能解释多少",
        "",
        "固定相机，考虑每个 x、y 坐标独立变化。让所有投影对应单个静止空间点，最少需要允许多大的单坐标偏差？下表前两列用投影方锥相交的线性可行性检验和二分求解。数值为最大绝对坐标差的最小值，不能直接与欧氏距离相比。这个事后诊断没有改变留出预测。",
        "",
        "| 组别 | 两图最小容差（px） | 三图最小容差（px） | 729 种点位扰动的留出误差范围（px） |",
        "| --- | ---: | ---: | ---: |",
    ]
    for g in report["groups"]:
        lo, hi = g["perturbation"]["range_px"]
        rows.append(
            f"| {g['label']} | {g['pair_component_floor_px'][1]:.2f} | {g['all_component_floor_px'][1]:.2f} | {lo:.2f} – {hi:.2f} |"
        )
    rows += [
        "",
        "假设点击偏差为每轴 ±2 个预览像素，即原图 ±3.23 px。对六个分量分别取负、零、正三档，重算全部 729 种组合。范围仅描述这组离散扰动。±2 是测试设定，未测量实际点击精度。在该假设下，轻微的点击偏差不足以解释本次结果。",
        "",
        "## 使用条件与下一步",
        "",
        "1. 预览为 240 × 240，取自原图 [62,450) 的 388 × 388 区域。零起点原片像素中心坐标等于 61.5 加 388 倍归一化坐标。相机内部采用 x′ = 511 − x，回投后恢复原图。CSV 帧号从 1 开始，JSON 索引从 0 开始。",
        "2. 使用工程已有 patient_x 约定，主点 (255.5,255.5)。9 段的源探距、源到患者距离、方向与像素间距都已复核。可用字段没有给出统一的位置变换。把源到患者距离近似为源到共同等中心距离，仅用于建立未经标定的基线。没有引入 CT。",
        "3. 两输入点的射线公垂线中点用作唯一的三维预测。第三点只参与评分和事后诊断，没有据此调位姿、改帧或切换组合。每组只有一个点，不能单独辨认相机偏移、病人运动和时相差异的贡献。模型坐标的原点未锚定到患者，未测得三维定位误差。",
        "4. 后续优先从 A 组独立估计段间相机位置，核实同源 CT 后可用骨性配准。按预设规则在各段内定相，增加沿主干分布的其他同名点。保留本次共同分叉作检验，不用它调整相机。如根据本次结果反复调参，还需要额外未参与选择的分叉或病例检验泛化。",
    ]
    return "\n".join(rows) + "\n"


def run(parent, review, answers, headers, out):
    frozen = {}

    def read(p, expected=None):
        result, frozen[p] = read_json_snapshot(p, expected_sha256=expected)
        return result

    extra = read(answers)
    if extra["schema"] != "xa-review-confirmations-v1":
        raise ValueError("Unknown confirmation format")
    imported = read(review, extra["export_sha256"])
    if imported["schema"] != "xa-preview-v1":
        raise ValueError("Wrong review type")
    cp = read(parent / "checkpoint.json", extra["parent_checkpoint_sha256"])
    base = read(parent / "report.json", cp["report.json"])
    raw, frozen[parent / "data.js"] = read_bytes_snapshot(
        parent / "data.js", expected_sha256=cp["data.js"]
    )
    text = raw.decode("utf8").strip()
    if not text.startswith("window.REVIEW=") or not text.endswith(";"):
        raise ValueError("Unexpected bundle")
    bundle = json.loads(text[len("window.REVIEW=") : -1])
    if bundle["summary"] != base:
        raise ValueError("Source mismatch")
    records = analyze(
        base,
        imported["records"],
        imported["votes"],
        extra["chat_confirmations"],
        read(headers),
    )
    records["sha256"] = {
        k: frozen[p]
        for k, p in dict(
            review=review,
            confirmations=answers,
            headers=headers,
            source=parent / "report.json",
            checkpoint=parent / "checkpoint.json",
        ).items()
    }
    assets = {}
    for g, src in zip(records["groups"], base["groups"], strict=True):
        for v in src["views"]:
            key = v["run_key"]
            i = v["view_frames"].index(g["clicks"][key]["index"])
            image = bundle["pixels"][key][i]
            check_preview(image)
            assets[key] = image
    ui = Path(__file__).resolve().parents[3] / "web" / "rca_landmark"
    assert_unchanged(frozen)
    out = reserve_output([parent, review, answers, headers, ui], out)
    write_json(out / "report.json", records)
    (out / "README.md").write_text(summary(records), encoding="utf8")
    with (out / "points.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "group",
                "role",
                "series",
                "frame_one_based",
                "decision_source",
                "obs_x",
                "obs_y",
                "pred_x",
                "pred_y",
                "dx",
                "dy",
                "distance_px",
            ]
        )
        for g in records["groups"]:
            for key, pt in g["clicks"].items():
                item = g["views"][key]
                w.writerow(
                    [
                        g["label"],
                        item["role"],
                        pt["series"],
                        pt["index"] + 1,
                        g["confirmation"]["source"],
                        *item["observed_xy"],
                        *item["predicted_xy"],
                        *item["delta_xy"],
                        item["error_px"],
                    ]
                )
    for name in ["index.html", "app.js", "style.css"]:
        (out / name).write_bytes((ui / name).read_bytes())
    (out / "data.js").write_text(
        "window.AUDIT="
        + json.dumps(
            dict(result=records, images=assets), allow_nan=False, separators=(",", ":")
        )
        + ";\n",
        encoding="utf8",
    )
    assert_unchanged(frozen)
    write_json(out / "checkpoint.json", {p.name: sha256(p) for p in out.iterdir()})
    print("held px", [round(x["held_error_px"], 3) for x in records["groups"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["parent", "review", "answers", "headers", "out"]:
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))

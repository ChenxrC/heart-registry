"""Make a portable, local-only S7 review from a verified run."""

import argparse
import base64
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from ctdr_pipeline.heart_mesh_motion.inputs import reserve_output, sha256, write_json
from .next_calibrate import stage


def png(x):
    ok, data = cv2.imencode(".png", np.clip(x, 0, 255).astype("u1"))
    if not ok:
        raise ValueError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(data).decode()


def pack(a):
    # One window per layer for all phases. Never refit the displayed gray values per image.
    def xray(row):
        return png(238.0 - (row - 62.0) * 0.88)

    def soft(row):
        return png(227.0 - row * 1.46)

    def change(row):
        return png(128 + 8 * cv2.GaussianBlur(row, (0, 0), 2.8))

    def layers(full, c, v):
        return dict(
            full=xray(full),
            card=soft(c),
            vessels=soft(v),
            combined=soft(c + v),
            background=xray(full - c - v),
        )

    still = layers(a["full"], a["card"], a["vessels"])
    frames = []
    for i, im in enumerate(a["raw"]):
        real = im.astype("f4") - a["raw"].mean(0, dtype="f4")
        pred = a["pred"][i]
        change_ct = abs(a["slices"][i + 1].astype("f4") - a["slices"][0])
        frames.append(
            dict(
                raw=png(im),
                measured=change(real),
                predicted=change(pred),
                error=change(real - pred),
                ct=png(a["slices"][i + 1]),
                ctdiff=png(change_ct * 2),
                **layers(
                    a["adjusted"][i], a["adjusted_card"][i], a["adjusted_vessels"][i]
                ),
            )
        )
    mask = np.zeros((512, 512, 4), "u1")
    mask[a["held"]] = [95, 166, 255, 105]
    mask[a["train"]] = [229, 157, 82, 72]
    return dict(
        still=still,
        frames=frames,
        mask=png(mask),
        common=xray(a["common"]),
        ct=png(a["slices"][0]),
    )


def phase_matrix(raw, pred, mask):
    from ctdr_pipeline.heart_mesh_motion.shadow_drr import high_motion

    raw = raw.astype("f4")

    def vectors(x):
        return np.stack([high_motion(frame, mask)[mask] for frame in x])

    obs = vectors(raw - raw.mean(0))
    sim = vectors(pred)
    errors = np.sqrt(np.mean((obs[:, None] - sim[None]) ** 2, axis=-1))
    best = errors.argmin(1)
    return dict(
        gray_rmse=errors.tolist(),
        nearest_1based=(best + 1).tolist(),
        own_best_count=int(np.sum(best == np.arange(len(best)))),
    )


def summary(r):
    e = r["evidence"]["mean"]
    f = r["fit"]
    s = f["spatial"]["held"]
    t = f["temporal"]
    h = t["held"]
    o = t["omit"]
    a, b = e["fixed"], e["adjusted"]
    count = sum(x["motion_rmse"] < x["static_rmse"] for x in o["rows"])
    low = min(x["sampled_det_min"] for x in r["jacobian"])
    high = max(x["sampled_det_max"] for x in r["jacobian"])
    return f"""# 从 CT 投影到 S7 可见暗影

固定已有骨性相机，用实拍灰度拟合局部 CT。人工线只用于事后比较。双击同目录 index.html 查看各层。

## 投影能解释哪些暗影

{len(r["phase"]["nearest_1based"])} 帧人工区域平均灰度 {e["raw"]["inside"]:.1f}，外侧 15 至 35 像素环带 {e["raw"]["outside"]:.1f}。固定全胸投影的区内减区外积分差 {a["contrast"]["full"]["contrast"]:.2f}。扣掉心肌、心腔、主动脉和肺动脉后变为 {a["contrast"]["background"]["contrast"]:.2f}。这是数值分解，扣除项没有填入替代组织。

| 对照 | 原 CT | 随帧调整 |
|---|---:|---:|
| 仅心肌与心腔的投影覆盖暗区 | {a["coverage"]["card"]:.1%} | {b["coverage"]["card"]:.1%} |
| 加上大血管的投影覆盖暗区 | {a["coverage"]["combined"]:.1%} | {b["coverage"]["combined"]:.1%} |
| 加上大血管的投影与暗区 Dice | {a["dice"]["combined"]:.3f} | {b["dice"]["combined"]:.3f} |
| 全胸投影在描线带的低频相关 | {a["ncc"]["low"]["full"]:.3f} | {b["ncc"]["low"]["full"]:.3f} |
| 全胸投影在描线带的带通相关 | {a["ncc"]["bandpass"]["full"]:.3f} | {b["ncc"]["bandpass"]["full"]:.3f} |
| 心脏加大血管在描线带的低频相关 | {a["ncc"]["low"]["combined"]:.3f} | {b["ncc"]["low"]["combined"]:.3f} |

上缘带定义为距手绘线小于 15 像素且 y < 250。心肌与心腔在原 CT 的覆盖率为 {a["upper_coverage"]["card"]:.1%}，加入大血管后为 {a["upper_coverage"]["combined"]:.1%}。全胸的匹配改善和分割层的低频相关下降同时存在，图像暗影中有背景结构的贡献。机器分割和手描均未经过解剖学核验。手绘按近闭合区域处理，第三帧的局部交叉已标记。

## 位置与运动的分开检验

沿探测器向右、向下的共同参数为 {f["base"][0]:+.2f}、{f["base"][1]:+.2f} 模型毫米，局部权重和形变使不同体素实际位移不同。共同位置差可能包含呼吸、体位、相机和分割偏差，不等同于收缩幅度。

- 留出 {r["source_counts"][1]} 像素的 3 条横带。原始、共同校正、逐帧调整的带通相关均值分别为 {np.mean(s["original"]):.3f}、{np.mean(s["common"]):.3f}、{np.mean(s["adjusted"]):.3f}。
- 去时间均值并在留出区内归一化平滑后，静止和动态预测 RMSE 为 {h["static_rmse"]:.3f}、{h["motion_rmse"]:.3f} 灰度级。动态相关 {h["ncc"]:.3f}。把预测序列错开 1 至 6 帧后，最佳 RMSE 为 {min(x["motion_rmse"] for x in t["shifted_held"]):.3f}。
- 逐一留出中间帧，用剩余帧估计基准与增益，用前后两帧估计缺帧位移。留出区无运动和插值的 RMSE 为 {o["static_rmse"]:.3f}、{o["motion_rmse"]:.3f} 灰度级，{count}/{len(o["rows"])} 帧改善。详见 frames.csv。首尾不作外推。
- 在留出区交叉比较实拍变化图与模型变化图。以 1 为起点，各行最接近的模型帧依次为 {r["phase"]["nearest_1based"]}，其中 {r["phase"]["own_best_count"]}/{len(r["phase"]["nearest_1based"])} 在对应时刻误差最低。模型来自这段原片，此检查只描述时相歧义，不能给出心电相位。
- 全部帧使用同一既有相机。仅检验新加的软组织步骤。开发中已查看本例并调整搜索范围，属单例探索性验证。以上误差均非三维定位误差。

## 如何使用

前向投影用 clip(1 + HU/1000, 0, 2.5) 的近似线积分。全胸与分割层各用固定窗口，显示灰度不可跨窗口作定量比较。没有标定散射、能谱或后处理。CT 仅有一套静态体积。沿射线深度未估计，也没有 ECG 帮助确定心动相位或对齐 S1/S2。

计算目录中的 ct_ref.nii.gz 和 ct_f00 至 ct_f06 为同一 LPS 空间、同一裁剪框的原始和重采样 CT。support.nii.gz 与 report.json 可复现逆向位移场。所有活跃体素中心的有限差分雅可比行列式范围为 {low:.3f} 至 {high:.3f}，存在较大局部压缩或拉伸。它们是投影驱动的研究模型，仅用于离线复核。

下一步优先核实同一造影检查的三个不同右冠方向及其共同分叉，保留第三方向作回投检查。S7 单视图无法证明沿深度的解剖准确性。
"""


def deliver(source, out):
    cv2.setNumThreads(1)
    r = stage(source)
    cp = json.loads((source / "checkpoint.json").read_text(encoding="utf8"))
    if (
        not {
            "images.npz",
            "report.json",
            "ct_ref.nii.gz",
            "support.nii.gz",
            *(f"ct_f{i:02d}.nii.gz" for i in range(7)),
        }
        <= cp.keys()
    ):
        raise ValueError("Incomplete source")
    with np.load(source / "images.npz", allow_pickle=False) as a:
        archive = {k: a[k] for k in a.files}
        data = pack(archive)
        r["phase"] = phase_matrix(archive["raw"], archive["pred"], archive["held"])
        if not np.isclose(
            np.sqrt(np.mean(np.diag(r["phase"]["gray_rmse"]) ** 2)),
            r["fit"]["temporal"]["held"]["motion_rmse"],
            atol=1.0e-4,
        ):
            raise ValueError("Phase error / report mismatch")
    root = Path(__file__).resolve().parents[3] / "web" / "shadow_review"
    out = reserve_output([source, root], out)
    for file in ("index.html", "app.js", "style.css"):
        (out / file).write_bytes((root / file).read_bytes())
    (out / "data.js").write_text(
        "window.STUDY="
        + json.dumps(dict(r=r, images=data), allow_nan=False, separators=(",", ":"))
        + ";\n",
        encoding="utf8",
    )
    (out / "report.md").write_text(summary(r), encoding="utf8")
    write_json(out / "metrics.json", r)
    with (out / "phase.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            ["real_frame", *[f"model_{j + 1}" for j in range(7)], "nearest_frame"]
        )
        for i, row in enumerate(r["phase"]["gray_rmse"]):
            w.writerow([i + 1, *row, r["phase"]["nearest_1based"][i]])
    f = r["fit"]
    s = f["spatial"]["held"]
    with (out / "frames.csv").open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "frame_1based",
                "time_ms",
                "q_right_mm",
                "q_down_mm",
                "q_right_at_60",
                "q_down_at_60",
                "ncc_raw",
                "ncc_common",
                "ncc_dynamic",
                "omit_static_gray_rmse",
                "omit_motion_gray_rmse",
                "omit_ncc",
                "min_det",
                "max_det",
                "peak_mm",
                "crossings",
            ]
        )
        for i, q in enumerate(f["q"]):
            j = r["jacobian"][i]
            o = next((x for x in f["temporal"]["omit"]["rows"] if x["index"] == i), {})
            w.writerow(
                [
                    i + 1,
                    round(i * r["frame_ms"], 3),
                    *q,
                    s["original"][i],
                    s["common"][i],
                    s["adjusted"][i],
                    o.get("static_rmse"),
                    o.get("motion_rmse"),
                    o.get("ncc"),
                    j["sampled_det_min"],
                    j["sampled_det_max"],
                    j["sampled_peak_mm"],
                    r["evidence"]["frames"][i]["proper_crossings"],
                ]
            )
    if cp != json.loads((source / "checkpoint.json").read_text(encoding="utf8")) or any(
        sha256(source / k) != v for k, v in cp.items()
    ):
        raise ValueError("Input changed")
    write_json(out / "checkpoint.json", {f.name: sha256(f) for f in out.iterdir()})


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("source", type=Path)
    a.add_argument("out", type=Path)
    deliver(**vars(a.parse_args()))

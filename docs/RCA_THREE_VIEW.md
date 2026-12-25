# 从 XA 头信息筛查到多视角分叉复核

先用设备几何排除缺少有效投照角、探测器信息或可靠曝光时间的候选，再查看经批准的局部预览。几何夹角只能说明方向差异，是否拍到同一条冠脉需要复核。对照应包含主干走向、分叉顺序和侧支去向。

## 输入和人工确认

下列命令从源码根目录执行。`$outputRoot` 为受控研究输出根，`$inputFolder` 为已完成筛查和预览的目录。`$export`、`$answers`、`$fields` 分别指向本机导出的人工标注、补充判断和设备字段。`$secondReview` 为追加分叉复核。输出目录均应使用新名称。

```powershell
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$review = Join-Path $outputRoot "rca_three_view_$stamp"
$result = Join-Path $outputRoot "rca_landmark_$stamp"
$out = Join-Path $outputRoot "rca_dual_result_$stamp"
python -B -m experiments.heart_mesh_dynamic.probes.shade_rca_report $inputFolder $review
```

在筛查页逐路标注同名分叉根部，明确选择判断，再导出。只确认两路时，保留第三路为空。复核完第一处分叉后，用以下首条命令生成相机对照。按页面导出第二处分叉复核后再执行第二条命令。

```powershell
python -B -m experiments.heart_mesh_dynamic.probes.shade_rca_landmark $review $export $answers $fields $result
python -B -m experiments.heart_mesh_dynamic.probes.shade_rca_dual $outputRoot $secondReview $out
```

检查射线最近距离、三角化夹角和第三路回投。再对比加入另一处分叉后的平移稳定性，避免用同一标志既校正又宣布验证通过。单点偏差可能来自机位、运动时差或错支。

## 动态定相与三维查看

远程读数需要 Paramiko 和经过核实的主机。以下为授权环境下的操作，已有统计时跳过采集步骤。

```powershell
$summary = Join-Path $outputRoot "rca_phase_summary_$stamp.json"
$report = Join-Path $outputRoot "rca_phase_eval_$stamp"
$scene = Join-Path $outputRoot "rca_camera_$stamp"
python -B tools/collect_rca_cine_signals.py $outputRoot $env:STUDY_HOST $env:STUDY_USER $env:STUDY_ROOT --summary $summary
python -B -m experiments.heart_mesh_dynamic.probes.shade_rca_phase_report $outputRoot $report --summary $summary
python -B -m experiments.heart_mesh_dynamic.probes.shade_rca_camera $outputRoot $scene
node tools/verify_rca_camera.cjs $scene $env:EDGE_PATH
```

查看报告中的有效窗、时间匹配候选和背景漂移。将机位变化与局部血管运动分别记录。只有实际心电或独立时间事件才能支持绝对定相。后续见[中心线复核](RCA_CURVE_REVIEW.md)。

```powershell
python -B -m pytest -q tests/heart_mesh_motion/test_three_view_landmark.py tests/heart_mesh_motion/test_dual_landmark.py
node --test tests/heart_mesh_motion/test_rca_camera_geometry.cjs
```

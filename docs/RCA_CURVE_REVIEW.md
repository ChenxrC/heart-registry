# 右冠中心线与独立投影复核

以[分叉筛查](RCA_THREE_VIEW.md)确认的实拍方向为输入。先按原始采集序列划分拟合和留出组，再对拟合视角提取中心线。人工核实同名分叉时，须区分侧支根部、主干来向及侧支去向。

## 处理流程

1. 记录探测器原图到预览图的裁边与缩放。血管分割在裁图上计算，评价时按像素中心约定还原到原图。
2. 基于 DeepSA 的概率响应生成连通骨架，按可见主干及分支方向选取候选。遮挡、投影交叉和边缘裁断会破坏对应关系。
3. 用拟合视角重建候选并求投影修正。冻结机位与曲线后才在留出视角计分，保留不可见区和失败样本。
4. 比较校正前后相同区间的双向中心线距离、分叉误差和覆盖率。影像里的最近线段未必属于同一分支。

## 本地复算

在仓库根目录设置 `HEART_REGISTRY_OUTPUT_ROOT`，并将 `$deepSA` 指向已有的 DeepSA 源码和权重目录。需要前序机位摘要、单分叉与双分叉复核、筛查清单和骨性核查记录。目标目录应为新的研究子目录。

```powershell
$root = $env:HEART_REGISTRY_OUTPUT_ROOT
$dest = Join-Path $root ('rca_curves_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
python -B -m experiments.heart_mesh_dynamic.probes.shade_rca_curves $root $dest $deepSA
node tools/verify_rca_curves.cjs $dest $env:EDGE_PATH
```

`index.html` 从相邻目录引用原有预览。查看 `summary.json` 的统计，并用检查点复核输入版本。若静态标志或分支身份有疑问，进入[人工复核](RCA_STATIC_REVIEW.md)。

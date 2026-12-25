# 侧支与骨性标志人工复核

在本机复核页对照 XA 预览与同方向的 CT 骨性投影。页面实现见 `web/rca_static_review`。保留原始预览、投影和标注的版本关系。

## 如何标记

- 侧支先标分叉根部，再沿该侧支远离主干点出方向。主干来向需要另作说明。
- 同角度 XA 与 CT 中优先选择清晰且分散的骨性结构。跨角度复核应确认是同一实体点，避免把轮廓切点、重叠投影当作对应点。
- 每项明确选择同名、不同名或不确定。只确认两幅图时，仅用于两路检查。坐标修改后重新判断，最后用页面的导出按钮保存本机标注。

## 导入已确认记录

从仓库根目录运行，`$review` 为本机导出的标注，`$deepSA` 为已配置的模型目录。标注只由本机导入。

```powershell
$root = $env:HEART_REGISTRY_OUTPUT_ROOT
$dest = Join-Path $root ('rca_static_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
python -B -m experiments.heart_mesh_dynamic.probes.shade_rca_apply_review $root $review $dest $deepSA
```

在输出目录按约束类型分别读结果。同角度骨性对应采用留一对检验。跨角度骨点在固定检验相机下轮换留出，核对解的稳定性和覆盖率。已确认侧支用根部和方向估计空间切线。若独立方向或可用点不足，保留不可评价状态。二维差值不能直接作为三维机位修正量。

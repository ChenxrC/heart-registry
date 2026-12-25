# 胸部暗影分解与 CT 局部运动

可见灰度边缘可能同时受到骨性结构、心脏和其他软组织投影的影响。先分解静态背景及目标结构的投影贡献，再检查局部运动是否能解释观察者标记的暗影。

## 运行顺序

在源码根目录准备 `HEART_RCA_PROFILE` 和 `HEART_REGISTRY_OUTPUT_ROOT`。使用 Python 3.11、SimpleITK 和支持 NVRTC 的 CUDA 环境。`$prior` 来自[固定机位链路](FIXED_CAMERA_REVIEW.md)，`$seg` 来自[器官分割](EXPOSURE_REVIEW.md)，两者须使用同一 CT 网格与坐标定义。

```powershell
$tag = 'shade_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$fit = Join-Path $env:HEART_REGISTRY_OUTPUT_ROOT ($tag + '_fit')
$audit = Join-Path $env:HEART_REGISTRY_OUTPUT_ROOT ($tag + '_audit')
$review = Join-Path $env:HEART_REGISTRY_OUTPUT_ROOT ($tag + '_review')
python -B -u -m experiments.heart_mesh_dynamic.probes.shade_fit $prior $seg $fit
python -B -u -m experiments.heart_mesh_dynamic.probes.shade_audit $prior $fit $audit
python -B -u -m experiments.heart_mesh_dynamic.probes.shade_review $fit $review
```

## 核验与解释

1. 核对帧间隔、曝光条件、设备方向和视野漂移。所有解剖分层使用同一射线几何。先看固定 CT 的数字重建投影，再对照局部运动版本。
2. 查看 `$review` 的本地网页，并结合 `$audit` 的检查输出。沿同一采样位置对比灰度变化、轮廓距离及骨影残差，核对拟合区和未参与拟合区。
3. 若骨影和软组织同时发生整幅漂移，先排查机位和坐标。若仅部分边缘与暗影相合，保留观察者对可见边界的判断及不确定区间。灰度贴合无法单独确定心外膜的位置。

多视角候选检查见[右冠实拍筛查](RCA_THREE_VIEW.md)。

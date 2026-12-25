# 右冠曝光间运动与心影复核

在[固定机位实验](FIXED_CAMERA_REVIEW.md)后，区分分次曝光形成的相对位移与可由标定误差解释的残差。跨病例对照只复用算法和设备方向约定，每个病例使用自己的影像、机位和分割。

## 输入与运行

将 `$prior` 指向固定机位实验目录，`$labels`、`$labelsB` 指向各自的 CT 分割结果，`$caseB` 指向独立对照输入，`$guide` 指向本机的追踪提示文件。各路径留在受控环境。选择新的输出标签。

```powershell
$tag = 'refine_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
python -B -u -m experiments.heart_mesh_dynamic.probes.next_chain $tag --prior $prior --labels $labels --b $caseB --bc $labelsB --guide $guide
```

可在同一标签下先运行 `--compute-only`，再用 `--review-only` 生成复核页。重新准备对照输入时先运行 `experiments.heart_mesh_dynamic.probes.next_transfer`，核对切片排序、层间方向和 LPS 一致性。器官分割脚本 `next_chambers.py` 使用独立 TotalSegmentator 环境、GPU、离线权重和有效许可。

## 查看结果

打开对应标签下的 `_review/index.html`。先看原始投影，再切换直接投影与分曝光投影。两视轴叉积确定共同法向，用射线间有符号距离的稳健统计量估计沿法向的相对偏移。保持相机固定，在参考中点两侧对称分配该偏移。

- 三维图展示参考中点。两次曝光各自的估计位置应从对应回投图读取。
- 比较同一组可见管段和同一批标志的残差，同时检查心影与血管是否一致。局部改善可能只解释了分次采集的一种偏差。
- 对照序列只评价可靠显影窗。低对比、遮挡和未提供对应的区段单独标明，避免外推完整心动周期。

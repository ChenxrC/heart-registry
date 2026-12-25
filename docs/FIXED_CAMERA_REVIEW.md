# 固定相机的多视角配准与误差复核

以[双视角重建](RCA_WORKFLOW.md)为起点，先核对每路平面影像和 CT 的坐标变换，再冻结机位，检查回投是否能解释未用于优化的观测。设备参数、观察者标注和模型推断分开保存。

## 输入与运行

在源码根目录使用 Python 3.11。可微投影依赖 Windows、NVIDIA 驱动和 CUDA 12 的 NVRTC。驱动直接编译投影核，CPU 积分器用于数值对照。

- `HEART_RCA_PROFILE` 指向受控研究目录中的回放配置，`HEART_REGISTRY_OUTPUT_ROOT` 指向同一组上游产物的输出根目录。
- 准备原生 CT 与椎体掩膜、心脏参考面、XA 序列及几何、已有掩膜和中心线、骨性与心缘复核结果。
- `RCA_REVIEW` 指向存档的人工分叉记录，`RCA_BASELINE` 指向基线指标文件。下游复核时比较版本与坐标约定，避免误用不同来源的标注。

```powershell
$tag = 'ct_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
python -B -u -m experiments.heart_mesh_dynamic.probes.fixed_chain $tag --review $env:RCA_REVIEW --baseline $env:RCA_BASELINE
python -B -m pytest -q tests/heart_mesh_motion/test_fixed_camera.py tests/heart_mesh_motion/test_fused_motion.py
```

## 阅读输出

1. 先在本地报告核查 LPS 方向、像素中心、图像裁剪、射源距离与角度约定。对照 CT 骨性投影，检查机位与可能的移床。
2. 锁定投影几何后，以两路中心线重建候选，分开报告训练视角和独立方向的误差。对比基线时需保持可见管段与标注版本一致。
3. 复查分叉处的对应关系、局部投影残差和弱三角化方向。分次曝光间的真实运动也会造成视线不相交。投影误差不能直接解释为三维定位精度。
4. 查看器源码见 `web/fixed_review`。将 `$reviewDir` 指向生成的复核目录，`$previewDir` 指向新的本地输出目录，可运行 `node web/fixed_review/verify.cjs $reviewDir $env:EDGE_PATH $previewDir`。

后续可用[曝光间运动实验](EXPOSURE_REVIEW.md)检查时序偏差。保留原基线与人工复核文件，避免覆盖。

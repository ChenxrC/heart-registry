# 时序 DRR 合成实验

[模型设计](TEMPORAL_DRR_DESIGN.md)给出连续三维运动、相机时钟和曝光积分的假设。这里所有形状、运动、投影和真值都由合成器生成，不读取研究病例。

## 基本运行

从源码根目录运行。使用已安装 PyTorch、NumPy、SciPy 和 Pillow 的项目环境。下面的 CPU 数值实验可以单独运行，不需要浏览器资源或模型权重。

```powershell
python -B -m pytest -q -p no:cacheprovider tests/heart_mesh_motion/test_temporal_drr.py
python -B -u -X utf8 tools/temporal_drr.py ../synthetic/temporal --device cpu
```

读取 `score_<seed>.json` 检查生成种子、优化诊断与各方法指标。比较相同留出时刻的三维均方根误差、第三机位的投影误差、加速度误差和影像相关性。训练机位使用不同的拍摄时钟，预测时只能使用估计出的帧移。

## 生成网页与检查

`tools/run_temporal_drr.py` 读取本地 Three.js 与 OrbitControls 打包文件 `three-local.js` 和 `THREE_LICENSE.txt`。按脚本在仓库的 `vendor` 或输出目录同级的 `rca_route_01` 准备资源。生成网页前先核对文件版本与许可。以下示例另用一个输出目录。

```powershell
python -B -u -X utf8 tools/run_temporal_drr.py ../synthetic/replay --device cpu
node tools/verify_temporal_drr.cjs ../synthetic/replay $env:EDGE_PATH
node tools/verify_temporal_drr.cjs ../synthetic/replay $env:EDGE_PATH --software
node tools/export_temporal_drr.cjs ../synthetic/replay $env:EDGE_PATH
```

浏览器检查需要 Node.js、Playwright 和本地浏览器。视频导出另需 FFmpeg 和 FFprobe。使用网页对照可见曝光、时间留出、第三路与合成真值。消融和重复试验见 `sensitivity.json`。

## 如何解释

比较固定参考形状、单纯形状插值和联合时间估计时，应同时检查运动幅度、时钟误差与未见方向的预测。生成和反演共享了主要几何与成像假设。合成结果只能回答这些假设下模型是否可辨识，真实 XA 还存在背景、造影变化、机位漂移和分割误差。

# 快速运动、相对周期与条件 XA 合成

从[整树形变](RCA_G_FOREST.md)延续已有几何、时间定义和观察区间。该阶段分别检验快速运动的实拍证据，以及用几何条件生成可视化外观的可能性。

## 快速运动与周期

- 在造影可见、背景漂移受控的区间，比较局部暗带与分割响应的运动。去除缓慢趋势后搜索周期候选。跨区间复核、留出连续曝光并改变裁边，观察结果是否稳定。
- 检验加强局部约束是否损害邻帧、其他方向、根部连接或表面质量。单个时刻的大残差无法决定是否周期性重复大形变。
- 人工采样使用研究产物根目录中的 `rca_g_pulse_guides.local.json`，由本地人员在灰度预览上独立选择小窗，查看模型投影前冻结。键格式为 `S<序列号>/<帧号>`，按 `rca_g_pulse_audit.py` 的 `GUIDE_KEYS` 核对。每项依次为左侧、弯曲和斜行段的预览像素中心 XY 点列。文件不随代码分发。

## 条件图像

以三维投影、视角和已有运动提供条件，比较简化透射、扩散原始输出和几何引导输出。`rca_g_pulse_train.prompt` 接收角度比例、连续时间步及可选三维曲线。生成纹理仅供视觉对照。不能用合成图作为血管真值或补充独立实拍方向。

## 运行与复核

基础步骤需要已有整树输出、预览、人工采样及相邻实验文件。扩散训练另需 PyTorch 和相应计算环境。仅复核已有统计时无需重训。

```powershell
python -B -X utf8 tools/rca_g_pulse_period.py
python -B -X utf8 tools/rca_g_pulse_run.py
python -B -X utf8 tools/rca_g_forest_display_check.py ../artifacts/rca_g_pulse_01
python -B -X utf8 tools/rca_g_pulse_report.py
python -B -X utf8 tools/rca_g_pulse_train.py --steps 1600
python -B -m pytest -q tests/heart_mesh_motion -k rca_g_pulse
node tools/verify_rca_g_pulse.cjs ../artifacts/rca_g_pulse_01 $env:EDGE_PATH --software
node tools/verify_rca_g_pulse_synthesis.cjs ../artifacts/rca_g_pulse_01 $env:EDGE_PATH --preview
```

在 `index.html` 先看局部周期和约束对照，在 `cine.html` 逐步切换原线与修正线，在 `synthesis.html` 区分已有实拍方向的保留曝光与新角度演示。缺少心电同步时，局部重复运动不足以确认生理周期。

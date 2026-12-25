# 主干运动分解与时间复核

对同一组实拍曝光，比较固定形状、刚体运动、跨期形态和局部弯曲的贡献。以[全帧配对](RCA_G_COUPLED.md)为起点，先固定机位和配对做空间对照，再独立检查时间一致性。输入的三维参考与实际采样间隔由本机研究材料提供。

## 对照如何解释

1. 对运动分量做全组合拟合。各组使用相同的可见范围和质量规则，按真实曝光去重。比较不同加入顺序下的边际降幅，检查单项贡献能否稳定复现。分解结果依赖所选基函数与先验。
2. 保留整段时间窗或一侧投影，评估未见证据上的误差。共享模板、配对、机位或样本库时，逐项说明共享信息。
3. 调整时间网格密度和正则强度，检查运动突跳、错支和速度峰值。观察留出段两端是否仍有充分实拍约束，避免跨缺失区直接解释心动周期。
4. `rca_g_decomp_synthetic.py` 单独生成可控三维曲线和异步观测，用于检查逆问题。合成真值与实拍回投应在不同栏目报告。

## 重放

需先准备相邻目录中的前序实验与图像。脚本使用 `threadpoolctl`。网格尺度参数用于数值敏感性检查。

```powershell
python -B -X utf8 tools/rca_g_decomp_run.py
python -B -X utf8 tools/rca_g_decomp_validate.py
python -B -X utf8 tools/rca_g_decomp_synthetic.py
python -B -X utf8 tools/rca_g_decomp_sensitivity.py
python -B -X utf8 tools/rca_g_decomp_scale.py 2
python -B -X utf8 tools/rca_g_decomp_scale.py 4
foreach ($scale in 1,2,4) { python -B -X utf8 tools/rca_g_decomp_clock.py $scale }
python -B -X utf8 tools/rca_g_decomp_missing.py
python -B -X utf8 tools/rca_g_decomp_clock_test.py
python -B -X utf8 tools/rca_g_decomp_clock_report.py
python -B -X utf8 tools/rca_g_decomp_report.py
node tools/verify_rca_g_decomp.cjs ../artifacts/rca_g_decomp_01 $env:EDGE_PATH
node tools/verify_rca_g_decomp_clock.cjs ../artifacts/rca_g_decomp_01 $env:EDGE_PATH
```

在 `index.html` 比较分量对照，在 `clock.html` 查看曝光时刻、相邻约束和缺帧检查。主干形变结论的适用范围限于当前可见管段。

# 多视角 XA 驱动的右冠整树形变

整树拟合使用[侧支候选](RCA_G_ARMS.md)与[时钟检查](RCA_G_DECOMP.md)的输出。目标是保持树的连接关系，同时利用不同视角、不同实拍时刻能直接观察的线段估计运动。

## 估计与显示

1. 从 XA 灰度与分割信号估计相对时间，记录缺帧和低置信度时段。分组须先于模板、时钟、观测权重和损失计算。
2. 将三维候选投到对应实拍方向，结合可见度、主干排除区和独立分割响应形成侧支对应。复查高响应是否来自邻近血管或重叠主干。
3. `TreeFit` 在固定分支关系下联合优化主干和分支。使用根部连接、局部长度、弯曲、时间变化与管段间距限制。单侧观测对深度约束较弱，两侧均无观测时标记为推断。
4. `rca_g_forest_mesh.py` 从参考树构建固定拓扑的联合表面，将中心线运动传到顶点，通过带锚点的局部近似刚性优化保持局部结构。演示半径为建模参数，XA 通过中心线间接约束表面。
5. `rca_g_forest_display_check.py` 解码显示用的顶点位移，检查连接、形变与面片相交。离散采样只能覆盖被检查的时刻。

## 运行顺序

准备前序技术路线、主干、联合运动、全帧、侧支和时钟输出。`G_FORK_JSON` 指向已冻结的本地人工复核。脚本从仓库根目录运行，保持研究输出的相邻目录布局。

```powershell
python -B -X utf8 tools/rca_g_forest_clock.py
python -B -X utf8 tools/rca_g_forest_run.py
python -B -X utf8 tools/rca_g_forest_validate.py --review $env:G_FORK_JSON
python -B -X utf8 tools/rca_g_forest_synthetic.py
python -B -X utf8 tools/rca_g_forest_display_check.py
python -B -X utf8 tools/rca_g_forest_report.py
python -B -m pytest -q tests/heart_mesh_motion -k rca_g_forest
node tools/verify_rca_g_forest.cjs ../artifacts/rca_g_forest_01 $env:EDGE_PATH --software
node tools/verify_rca_g_forest_report.cjs ../artifacts/rca_g_forest_01 $env:EDGE_PATH
```

## 解读本地结果

在 `cine.html` 切换主干与侧支、直接观测与外推、旧线与当前估计。`index.html` 中分开阅读主干、分支、独立留出和网格检查。查阅误差前先核对有效曝光数、通过率和是否参与优化。曲线平滑、表面闭合不能证明不可见侧支定位准确。

合成对照仅需源码和科学计算依赖。独立运行可指定 `--out` 写入仓库外的新文件。比较双侧可见、遮挡、缺失及不同时段可见等情形，分别查看预测与已知三维真值的差异。

# 冠脉 CTA 与多视角 XA 动态配准研究索引

本页梳理提交 `f1f0267` 之后的研究代码。核心问题是能否用多期 CTA 提供的三维形态和分次采集的 XA 投影估计冠脉运动，并在未参与拟合的实拍方向上检验预测。

- **初次运行**可从下方的合成实验开始。合成数据提供已知三维运动，便于检查误差定义和时间映射。
- **复核已有实验**可按下方索引选择阶段。各阶段的输入、脚本顺序和局限见对应说明。
- **接入新病例**请先读[病例工作流与验证分组](RCA_CASE_WORKFLOW.md)。原有筛查、取点和报告脚本包含特定研究批次的假设，换例时应重新核对。

## 无需病例的起点

在仓库根目录按源码运行。使用 Python 3.11 和 uv。基础环境需要 `pyproject.toml` 指向的本地 DiffDRR 源码。以下命令选择 CPU 环境。

```powershell
uv sync --extra cpu --extra dev
uv run --no-sync python -m heart_registry.paired_demo
uv run --no-sync python -B -m pytest -q tests/heart_mesh_motion/test_paired_demo.py tests/heart_mesh_motion/test_temporal_drr.py
uv run --no-sync python -B -m pytest -q tests/heart_mesh_motion/test_rca_view_split.py tests/heart_mesh_motion/test_rca_h_ct.py tests/heart_mesh_motion/test_rca_h_xa.py tests/heart_mesh_motion/test_rca_h_adjacency.py tests/heart_mesh_motion/test_rca_h_projection.py tests/heart_mesh_motion/test_rca_h_protocol.py
```

这些测试覆盖双视角几何、时序投影、序列隔离、局部追踪、缺帧处理和留出评分。需要完整的合成数值对照时，可在仓库外指定单独的输出目录。运动分解脚本还会导入 `threadpoolctl` 来限制计算线程，运行前需确认当前环境已安装此包。重复运行会更新相应的合成结果。

```powershell
uv run --no-sync python -B tools/temporal_drr.py ../synthetic/temporal --device cpu
uv run --no-sync python -B tools/rca_g_decomp_synthetic.py ../synthetic/decomposition
uv run --no-sync python -B tools/rca_g_forest_synthetic.py --out ../synthetic/tree/metrics.json
```

| 合成实验 | 可以回答的问题 |
| --- | --- |
| [时序 DRR 设计](TEMPORAL_DRR_DESIGN.md)与[实现示例](TEMPORAL_DRR_EXAMPLE.md) | 已知三维运动时，连续时间、曝光积分和机位时差如何影响缺帧预测与第三视角误差 |
| [运动分解](RCA_G_DECOMP.md) | 平移、旋转、局部弯曲和采集不同步会怎样相互混淆 |
| [整树追踪](RCA_G_FOREST.md) | 在缺少已知分支对应时，侧支匹配与保护条件对三维估计有何影响 |

## 按研究步骤找代码

表中 `motion/` 指 `ctdr_pipeline/heart_mesh_motion/`，`probes/` 指 `experiments/heart_mesh_dynamic/probes/`。其余路径从仓库根目录起算。

| 步骤 | 主要入口 | 复核重点 |
| --- | --- | --- |
| 采集配对与分组 | `tools/rca_cycle_headers.py`、`tools/rca_h_screen.py`、`tools/rca_view_split.py` | [多视角筛查](RCA_THREE_VIEW.md)。核对同例、同一冠脉、采集时间信息和原始序列身份 |
| 基准几何与静态结构 | `probes/fixed_chain.py`、`probes/next_chain.py`、`motion/bone_drr_fit.py` | [固定机位](FIXED_CAMERA_REVIEW.md)、[曝光间运动](EXPOSURE_REVIEW.md)、[心影分解](SHADOW_DRR.md)。分开检查骨性背景、心影和血管 |
| CTA 器官与主干 | `tools/rca_g_organ_inference.py`、`tools/rca_h_ct.py`、`tools/rca_e_phase.py` | 确认体素方向、间距、参考期及跨期中心线。局部信号支持率只反映候选管段质量 |
| XA 逐帧分割与补追 | `tools/rca_validation_xa.py`、`tools/rca_h_xa.py`、`tools/rca_h_adjacency.py` | [中心线复核](RCA_CURVE_REVIEW.md)。识别投影交叉、裁边和导管干扰，保留追踪失败的分母 |
| 分叉与机位 | `motion/three_view_landmark.py`、`motion/dual_landmark.py`、`motion/xa_bone_review_fit.py` | [静态标志复核](RCA_STATIC_REVIEW.md)。核对分叉顺序、主干来向和侧支去向 |
| 采集时钟与跨期形态 | `motion/xa_phase_compare.py`、`tools/rca_e_dtw.py`、`tools/rca_e_time_fit.py` | [跨视角验证](RCA_G_VALIDATION.md)。区分图像运动配对、连续形态插值和心电相位 |
| 联合运动与回投 | `tools/rca_g_4d_fit.py`、`tools/rca_g_4d_drr.py`、`tools/rca_g_coupled_run.py` | [联合运动](RCA_G_4D.md)与[全帧对照](RCA_G_COUPLED.md)。逐项加入平移、形态及局部形变，核对平滑与投影误差 |
| 延长、分支与网格 | `tools/rca_g_arms.py`、`tools/rca_g_forest.py`、`tools/rca_g_forest_mesh.py` | [侧支证据](RCA_G_ARMS.md)与[整树形变](RCA_G_FOREST.md)。分开标明直接观测、运动传递和外推 |
| 动态显示与合成 | `tools/rca_g_pulse_period.py`、`tools/rca_g_pulse_diffusion.py`、`tools/rca_g_heart_motion.py`、`tools/rca_g_orbit.py` | [局部周期与合成](RCA_G_PULSE.md)、[虚拟视角](RCA_G_ORBIT.md)。检查器官联动与骨影稳定性，虚拟方向不计入实拍观测数 |
| 新例留出检验 | `tools/rca_h_run.py`、`tools/rca_h_experiment.py`、`tools/rca_h_projection.py`、`tools/rca_h_protocol.py` | [H 组实验](RCA_CASE_WORKFLOW.md)。先锁定双路模型，分报固定回投、最近形态及连续有序匹配 |

## 实拍实验的证据边界

- **A、B** 侧重跨角度同名分叉和骨性标志的可辨认性。只有两幅图确认的标志可用于双路检查，第三路保持缺失。
- **E** 探索多期形态、时间候选和骨性机位。使用目标路轮廓选择最近形态时，需记录这一条件。
- **G** 是运动分解、整树网格和虚拟视角的开发实验。合成图和显示插值不增加独立实拍样本。
- **H** 检验新方向能否复现已拟合的运动。先检查留出路的连续片段是否足够，再比较仅平移与加入形态后的误差。若缺少连续观测，暂不能评价完整心搏。

比较方法时固定实拍帧和可见段，报告原图像素下的双向中心线距离、分叉误差、覆盖率及失败原因。单独列出拟合、微调和留出结果。使用留出路血管选择时刻会改变评估条件。某路一旦参与微调，检验修正后的新方向精度还需要独立实拍方向。缺少三维真值时，二维残差不能证明三维定位精度。

## 外部依赖与本地报告

| 工作 | 需要另备的输入 |
| --- | --- |
| 远程只读筛查与运行 | SSH 客户端脚本额外依赖 Paramiko。准备经授权的数据源、可信主机记录和相应筛查清单 |
| 模型推理 | XA 需要 DeepSA 源码、检查点及校验记录。离线心脏分割需要独立的 TotalSegmentator 环境、可用授权、Dataset301 权重和 CUDA |
| 可选局部血管分割 | 使用 SAM 3.1 时设置 `RCA_SAM31_DIR`，指向受信任的本地引擎目录，其中需有 `engine.py`。加载入口见 `tools/rca_tube_probe.py` |
| 网页与三维演示 | `tools/rca_workflow.py` 和 `tools/rca_h_report.py` 从已有本地材料构建页面。三维时序示例还需要 `three-local.js` 和 `THREE_LICENSE.txt`，查找规则见[示例说明](TEMPORAL_DRR_EXAMPLE.md) |
| 交互与视频检查 | `tools/verify_rca_workflow.cjs`、`tools/verify_rca_h.cjs` 需要 Node.js、Playwright 和兼容的本地浏览器。视频导出另需 FFmpeg 和 FFprobe |

源码仓库保存算法、合成测试、页面模板和复核流程。原片、影像衍生文件、人工标注、三维几何、运行结果和凭据留在各自授权环境。研究演示不用于临床导航。

# 双视角右冠重建、配准与动态显示

要在新病例上复现分割、时序 DRR、实拍视角微调和独立验证，请先读[多视角工作流与验证分组](RCA_CASE_WORKFLOW.md)。本机网页入口位于 `../artifacts/rca_workflow_01/index.html`。

本项目把 CT 的心脏表面、DR/XA 的投影几何和两个 XA 视角的血管中心线放在同一 LPS 坐标系中，生成可以离线旋转、播放和回投对照的研究场景。导丝沿重建中心线按弧长推进。它只演示运动关系，不计算器械受力、碰撞或真实操作轨迹。

三视角可微投影配准、固定相机的右冠重建、阶段对照和误差评估见[固定相机复核说明](FIXED_CAMERA_REVIEW.md)。

## 1. 先跑一个无需病例的例子

在仓库根目录使用 Python 3.11 和 uv。以下命令适用于 CPU。

```powershell
uv sync --extra cpu --extra dev
uv run python -m heart_registry.paired_demo
uv run python -m pytest -q tests/heart_mesh_motion/test_paired_demo.py
```

[示例](../heart_registry/paired_demo.py)做两项独立检查。

1. 在两个正交相机上平移矩形轮廓，拟合共享平移。真值为 `[3, -2, 4]` mm，测试要求每个分量偏差不超过 0.24 mm。
2. 将一条已知三维曲线的 5 帧运动投到两个视角，求射线中点并联合拟合，再用 Hermite 样条采样 33 个时刻。检查原始时刻中心线的最大误差小于 `1e-7` mm。

示例返回 JSON。这里提供了精确相机和已知的点对应，误差只能用于检查软件实现。示例不需要模型权重，也不生成病例查看器。

## 2. 代码与数据流

| 阶段 | 入口 | 输入和作用 |
| --- | --- | --- |
| CT–DR 配准 | [README 的安装和命令](../README.md)、[公开 API](../heart_registry/api.py) | 用 `ctdr prepare-pptx`、`scan-dicom`、`validate`、`run-case` 组织标注、影像匹配和位姿估计。检查配准报告与投影叠加。 |
| CT 表面、XA 预处理 | [心脏网格](HEART_MESH_DYNAMIC.md)、[XA 工具](../tools/) | 从 CT 分割生成参考网格。对每个 XA 序列依次提帧、分割、时间融合、校准。单视角 `xa-build-dynamic-mesh` 使用深度先验。 |
| 相机与多视角轮廓 | `s2_reanchor`、`s2_axes`、`s7_s2_static`、[multiview_static.py](../ctdr_pipeline/heart_mesh_motion/multiview_static.py) | 通过已复核骨性区域检查相机方向、位姿和保留区域残差。可用 S7 与 S2 的开放弧段估计共享平移。 |
| 双视角血管 | `rca_wire`、`rca_cine`、`rca_joint` | 从有序种子追踪主干，在两个相机之间三角化。比较固定帧差和时间重映射，用分叉及侧支支持度检查配对。联合拟合由 `rca_cine` 调用。 |
| 心脏运动 | `selected_heart_edge_review`、`s7_provisional_motion`、`rca_surface`、`rca_fusion` | S7 提供独立的形变样本。去除投影背景平移后，在 XA 的时间轴上结合候选边缘和近血管约束。 |
| 表面与人工配准 | `rca_side`、`rca_attachment`、`rca_bifurcation`、`rca_reviewed` | 计算到闭合网格的有符号距离，约束管壁与分支根部。人工复核后更新共享位姿及血管路径，保留原心脏运动。 |
| 离线交互 | [网页模板](../web/)、[验证脚本](../tools/) | 对照原影像、重投影、三维心脏与血管，切换拟合版本，播放插值并推进模拟导丝。 |

通用几何、优化与插值位于 [ctdr_pipeline/heart_mesh_motion](../ctdr_pipeline/heart_mesh_motion/)。下文的实验命令都是 [probes](../experiments/heart_mesh_dynamic/probes/) 下的模块。请从完整 Git 源码目录运行实验，部分脚本会校验源码、测试和网页模板的快照。

### 适用范围

- 所有图像坐标按原始分辨率记录。帧号从 0 开始，`[x,y]` 表示像素中心，x 向右、y 向下。三维使用 LPS 毫米。报告中的像素残差、模型距离和真实三维误差含义不同。
- 当前右冠回放脚本约定 S1、S2 为 512 × 512，联合窗口为 S1 第 18–24 帧和 S2 第 14–20 帧。S7 采用 7 帧，保留独立时钟。插值只平滑几何，原生影像仍显示采集帧。
- 分叉约束改善的是选中观测与模型的一致性。S7 与 XA 没有经 ECG 确认的同步关系。候选边缘可能来自其他结构，仍需人工复核或独立证据。
- 新病例要重新检查序列、相机方向、分叉可见性、窗口、检测区域和网格拓扑。仅替换病例号无法自动迁移这些实验假设。当前结果仅用于研究展示，不能用作临床导航。

## 3. 准备本地输入

只运行第 1 节时跳过本节。真实序列回放需要本地已审核的上游结果。仓库不分发病例影像、分割、人工点位、检查点、权重或导出的查看器。参见 [数据管理说明](../SECURITY.md)。

将 [空配置](../configs/rca.example.json) 复制到仓库外的受控目录并填写。下面的绝对路径均为占位示例。每个模块在新进程启动时读取配置。

```powershell
$env:HEART_RCA_PROFILE = 'D:/local-study/rca.local.json'
$env:HEART_REGISTRY_OUTPUT_ROOT = 'D:/local-study/runs'
$run = $env:HEART_REGISTRY_OUTPUT_ROOT
$p = 'experiments.heart_mesh_dynamic.probes'
```

输出根目录下每次使用一个**尚不存在的直接子目录**。保留既有运行记录。后续模块通过 `stages` 选择上游目录，使用新名称时需同步更新配置。部分上游快照包含原始绝对路径，移动文件后需重建并复核相关快照。

| 字段 | 填写内容 |
| --- | --- |
| `case_id` | 与本地预检报告一致的数字字符串。 |
| `paths.xa` | 全序列根目录，包含 `series_01`、`series_02`、`series_07` 等。每个序列保留清单、标定、`cine_u8.raw`、`frames/`、`temporal/` 中的掩膜、中心线和质量表。 |
| `paths.preflight`、`paths.calibration` | 含资产哈希和来源链接的预检 JSON，以及带 `xa_linkage` 的 CT–DR 校准报告。 |
| `paths.depth`、`paths.dicom_dir` | 包含椎体掩膜的分割深度目录、获准读取的 XA DICOM 目录。 |
| `paths.vendor` | 本地 Three.js 资源目录，含 `three.core.min.js`、`three.module.min.js`、`addons/controls/OrbitControls.js`、`THREE_LICENSE.txt`。 |
| `stages` | 输出根目录下的子目录名。先核对静态预检、骨性区域复核、S7 证据、S2 相机和已生成的各阶段。 |
| `hints` | 以下研究参数。JSON 对象的序列号和帧号键用数字字符串。多个模块共享输入，请完整填写所依赖的字段。 |
| `sha256` | 核对来源后填写小写、64 位十六进制摘要。空值不会跳过校验。 |
| `review_decisions` | 默认空对象。仅在复核人员另行明确确认时填写，绑定到同一份原始导出文件。 |

### 参数约定

- `anchors` 按 S1、S2 排列，每项为 `[序列号, 参考帧, 有序XY点列]`。`seeds[序列][帧]` 是连续窗口内各帧的主干点列。参考帧需要与静态追踪一致。
- `takeoffs[序列]` 从第 14 帧开始顺序存放 A 的候选根部。`contacts` 按视角排列，各帧包含两个可选侧支提示。`branches[A或B][帧]` 是两视角各自的有序点列。
- `patches_s1` 和 `patches[序列]` 是背景块中心。`edge` 为参考帧候选边缘点列，当前融合步骤使用 y 从 110 到 200、间隔 10 像素的采样行。`screen` 为 S1 和 S6 静态检查弧段。
- `corridor` 依次给出主干索引 `0, 95, 150, 215, 300, 400, 500` 的七个 LPS 三维参考点。
- S7 复跑仅支持已明确选择 `plus1` 的条件位姿。核对 R1/R2/R3 与 T8/T9/T10 的假设后，记录 `s7_hypothesis` 和复核说明 `s7_selection`。该选择不代表绝对几何已验证。

### 文件摘要

在本机用 `(Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant()` 检查原始字节。确认来源和版本后记录以下对应关系。遇到不匹配应先检查输入和上游阶段，避免用新的摘要直接覆盖旧证据。

| 配置键 | 对应文件 |
| --- | --- |
| `selected_trial`、`selected_checkpoint`、`s7_checkpoint` | 分别为 `conditional_static_s7`、`selected_heart_edges_s7`、`s7_provisional_motion` 下的 `checkpoint.json` |
| `s7_review` | `selected_heart_evidence/review_original.json` |
| `s1_manifest`、`s2_manifest`、`s7_manifest`、`calibration` | 三个序列各自的 `series_manifest.json` 和 CT–DR 校准报告 |
| `joint_checkpoint`、`joint_cine` | `rca_joint` 下的 `checkpoint.json`、`cine.js` |
| `surface_checkpoint`、`surface_report` | `rca_surface` 下的 `checkpoint.json`、`report.json` |
| `fusion_checkpoint`、`motion_npz` | `rca_fusion` 下的 `checkpoint.json`、`heart_motion_lps.npz` |
| `attachment_js`、`attachment_npz`、`attachment_report` | `rca_attachment` 下的 `attachment.js`、`attachment_lps.npz`、`report.json` |
| `three`、`license` | 同一 `rca_attachment` 下的 `three-local.js` 和 `THREE_LICENSE.txt` |
| `review` | 浏览器导出的原始右冠分叉复核 JSON，保持原始字节不变 |

## 4. 按阶段回放

已有配准、附着和复核文件时，可直接运行本节最后的 `rca_reviewed`。下列各段展示上游依赖顺序，需在相应阶段确认输出并更新配置后再向下运行。

**上游静态配准和 S7。** 用根目录 README 的 CT–DR 流程完成初始化。需要 S7 运动先验时，先在已复核的条件位姿上生成边缘复核包，逐帧标记可见弧段，再导入原始 JSON。可微求解依赖[独立渲染环境](../experiments/heart_mesh_dynamic/README.md)。以下命令中 `$render` 是该环境的解释器。最后一条仅供明确接受实验性几何和暂定边缘的研究运行使用。

```powershell
uv run python -m "$p.selected_heart_edge_review" --output-dir "$run/selected_heart_edges_s7"
# 完成离线复核后再执行导入
uv run python -m "$p.selected_heart_edge_review" --pack-dir "$run/selected_heart_edges_s7" --review-json 'D:/local-study/s7.json' --output-dir "$run/selected_heart_evidence"
$render = './experiments/heart_mesh_dynamic/.venv/Scripts/python.exe'
& $render -m "$p.s7_provisional_motion" --output-dir "$run/s7_provisional_motion" --allow-unaccepted-geometry --allow-provisional-edges
```

**S2 相机和两视角血管。** 需已有骨性区域对应证据和 S7 的输入快照。`s7_s2_static` 为可选检查，还会读取 S6，不直接更改上游相机。`$xa` 应与配置的 `paths.xa` 一致。

```powershell
$xa = (Get-Content -Raw -Encoding UTF8 $env:HEART_RCA_PROFILE | ConvertFrom-Json).paths.xa
uv run python -m "$p.s2_reanchor" "$run/s2_reanchor_01"
uv run python -m "$p.s2_axes" "$run/s2_reanchor_01" "$run/s2_axes"
uv run python -m "$p.s7_s2_static" "$run/s2_axes" "$run/static_pair"
uv run xa-align-cardiac-phase --series-root $xa --output "$xa/cardiac_phase/phase_alignment.json"
uv run python -m "$p.rca_wire" "$run/rca_wire"
uv run python -m "$p.rca_cine" "$run/rca_joint"
```

检查 `phase.json` 和 `joint.json` 的候选帧差、分叉支持及两视角误差。当前下游实验使用固定窗口。若候选发生变化，先重新核对帧号和分叉对应关系。

**运动融合及血管表面约束。** `rca_edge_check` 和 `rca_fusion_check` 向对应输出目录补充一致性检查。`rca_fusion_export` 必须先导出 `heart_motion_lps.npz`，随后才能运行 `rca_side` 和 `rca_attachment`。

```powershell
uv run python -m "$p.rca_surface" "$run/rca_surface"
uv run python -m "$p.rca_edge_check" "$run/rca_surface"
uv run python -m "$p.rca_fusion" "$run/rca_fusion"
uv run python -m "$p.rca_fusion_check" "$run/rca_fusion"
uv run python -m "$p.rca_fusion_export" "$run/rca_fusion"
uv run python -m "$p.rca_side" "$run/rca_side"
uv run python -m "$p.rca_attachment" "$run/rca_attachment"
uv run python -m "$p.rca_pose_sensitivity" "$run/rca_attachment"
```

**人工分叉复核和重拟合。**

```powershell
uv run python -m "$p.rca_bifurcation" "$run/rca_bifurcation"
```

1. 用本地浏览器打开 `rca_bifurcation/index.html`。核对 A 22/18、B 22/18、A 23/19。先看相邻帧，再回到目标帧，在两幅图上点相同分叉的根部。
2. 复核页允许只标根部。当前三组联合重拟合还要求两幅图均有方向点，与根部至少相距 3 像素。默认标向侧支，标向主干来向时要记录 `upstream`。遮挡、不确定或不同分叉应保留实际判断。
3. 保存每组判断并导出 JSON，将其摘要写入 `sha256.review`。有点位但缺判断的记录不会自动生效。若有另行明确的确认，可在 `review_decisions` 中填写 `review_sha256`、`same` 和 `upstream`。后两项是由 `[分支名, S1帧号, S2帧号]` 组成的数组。补充确认只适用于同一摘要的未判断记录，不能推翻明确的否定判断。
4. 三组对应齐全后运行下列命令。复核文件还必须指向同一 `attachment.js`。更换上游输出后需核对整个来源链。

```powershell
uv run python -m "$p.rca_reviewed" 'D:/local-study/rca_bifurcation_review.json' "$run/rca_reviewed"
```

## 5. 怎么看结果

- **`index.html`** 与同目录的脚本、样式和数据一起打开。查看原始、约束后和复核后的模型，逐帧检查两幅投影、分支根部、心脏轮廓与导丝位置。
- **`report.json`** 记录复核来源、拟合前后投影误差、血管间隙、几何检查和插值检查。应分别检查每个视角的残差。距离闭合表面的符号描述模型内外，管壁间隙还要扣除半径。插值检查只覆盖离散采样的时刻。
- **`reviewed_lps.npz`** 包含 `previous_rca`、`fit_rca`、`fit_A`、`fit_B`、`joint_vertices`、`faces`、切向量、帧对应及共享变换。用 `numpy.load(path, allow_pickle=False)` 读取。保留 `checkpoint.json` 和原始复核文件以便复现。

### 回归检查

```powershell
uv run python -m pytest -q tests experiments/heart_mesh_dynamic/probes
node --test (Get-ChildItem tests/heart_mesh_motion -Filter '*.test.cjs').FullName
```

浏览器回归检查需本地可用的 Node.js、Playwright 与 Chromium 系浏览器。令 `$browser` 指向可执行文件，使用测试输出副本运行。截图和验证结果须留在受控目录内。

```powershell
node tools/verify_rca_bifurcation.cjs "$run/rca_bifurcation" $browser
node tools/verify_rca_reviewed.cjs "$run/rca_reviewed" $browser "$run/rca_reviewed/preview"
```

每个导出目录都可能含有原始影像、可识别的派生数据、标注和本机路径，包括嵌入 JS 或 HTML 的内容。不要把生成目录当作静态网页源码提交。

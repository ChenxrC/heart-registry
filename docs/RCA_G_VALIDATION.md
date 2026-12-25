# 多期 CTA 与双路 XA 投影验证

这一组脚本对照机位校正、主干选期、分叉约束和局部形变。代号 G 表示同一实验系列。研究中的两路造影分别采集，帧号没有天然的对应关系。测试前须明确将哪些影像、时间信息和人工标志提供给拟合器。

## 准备

- 从源码根目录运行。基础依赖见[研究索引](RCA_RESEARCH_GUIDE.md)。远程读取需要 Paramiko、已验证的 SSH 主机及授权的筛查清单。连接参数通过研究环境提供，认证使用交互输入。
- 准备 DeepSA 双模型和校验记录。核对 CTA 层序、相位来源、方向和共同网格，检查 XA 机位几何、裁图坐标和原始帧间隔。配对与去重必须在受控环境完成。
- `$root` 指向已有研究产物根目录，输出应为全新子目录。复核版使用 `G_FORK_JSON` 指向人工导出的本地文件。核对原始预览版本，避免混用不同帧或坐标约定。
- 运行依赖特定研究批次的输入结构。设备几何、预览尺寸、提示与时间窗在换例后均需重新检查。下一例可参考[独立验证工作流](RCA_CASE_WORKFLOW.md)。

```powershell
$root = $env:HEART_REGISTRY_OUTPUT_ROOT
$out = Join-Path $root ('rca_g_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
python -B -u -X utf8 tools/run_rca_g.py $root $env:STUDY_HOST $env:STUDY_USER $env:STUDY_ROOT --out $out --extended
```

## 基线与复核分支

基础实验在交互终端按顺序执行。需要序列参数的命令请在命令后提供已选定的两路编号。实际取点、序列分组和补充判断只保留在授权环境。

| 阶段 | 交互命令 | 复核内容 |
| --- | --- | --- |
| 读取影像 | `ct`、`mip`、`xa` | 校验心脏裁块、局部厚层投影和两路实拍参考图 |
| 时间及分割 | `align`、`process` | 用不同跳过代价的部分动态时间规整寻找一致候选，检查模板、追踪和分割响应 |
| 主干追踪 | `probe`、`review`、`compare` | 只看 CTA 给出沿主干排序的近远端提示。对照跨期位移传递和法向再居中 |
| 检查与汇报 | `qc`、`fit`、`publish`、`finish` | 检查管腔支持、固定机位、跨视角预测和失败分母。会话退出后运行 `python -B tools/rca_g_report.py $out` |

对下列实验分别选用新输出目录。命令行参数追加到基础命令，当前交互步骤以脚本提示为准。

1. **机位**。加 `--pose-run`。检查 `bones` 和 `position` 的结果，使用 `pose_report` 输出对照。骨影与血管分别核验，先排除裁边、移床和方向误差。
2. **同名分叉**。在机位模式追加 `--review $env:G_FORK_JSON`。使用 `--review-study` 检查标注与原始主干的偏离。对照加入标注前后的独立投影，分开报告人工修正与自动估计。
3. **分支与联合拟合**。在机位和复核输入基础上使用 `--tree-study`。通过 `review_inputs` 核对输入，读取 CTA 并完成主干追踪后，再执行 `tree`、`branch`、`joint_check`。使用 `tools/rca_g_tree_report.py` 读取对应研究目录。
4. **局部形变**。继续树研究流程，冻结上一步的位姿。在 `local_check`、`local_control`、`local_report` 中比较固定参考期、插值、邻时刻交换和双路共同拟合。运行 `python -B tools/rca_g_local_report.py $out` 整理报告。

## 两路动态投影

这一步依赖已归档的参考网格、中心线、标注和相邻阶段文件。仅在具备授权和配套输入时复跑。先确认目的目录没有需要保留的旧版输出。

```powershell
$cine = Join-Path $root 'rca_g_cine_01'
python -B -u -X utf8 tools/rca_g_cine_source.py $root $env:STUDY_HOST $env:STUDY_USER $env:STUDY_ROOT
python -B -X utf8 tools/rca_g_cine_segment.py $root (Join-Path $cine 'segments')
python -B -u -X utf8 tools/rca_g_cine_run.py $cine $env:G_FORK_JSON
python -B -X utf8 tools/rca_g_cine_report.py $cine
node tools/verify_rca_g_cine.cjs $cine $env:EDGE_PATH
```

## 解读本地结果

- 对主干按视角和实拍帧汇总双向中心线距离。前景响应还可能来自其他血管，单向前景距离只能提供辅助证据。
- 在跨视角对照中，只让来源视角选期，再在目标路评分。两路曾共享模板、时间初始化或几何参数时，说明共享范围。完全独立的机位评价需要分组前隔离目标序列。
- 对照端点插值与实测中间形态，可检查三期之间的一致性。若参考期参与过对应估计，该检查有共享信息。
- 只有通过身份核验的分支才可作为解剖对应约束。分叉位置接近但去向相反时保留未确认。没有可靠的周期证据时，不据此宣称恢复了绝对心电时相。

后续见[联合运动](RCA_G_4D.md)、[全帧对照](RCA_G_COUPLED.md)和[侧支延长](RCA_G_ARMS.md)。

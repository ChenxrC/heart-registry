# 右冠主干延长与侧支候选

以已有的 CTA 主干、局部器官分割、双路实拍及其追踪检查为输入。先在原有三维参考网格内延长可见管段。对接近裁边的区域使用另行核对的局部窗口，不能把裁边缺口自动连接成血管。

## 方法与证据

1. 沿主干搜索候选侧支，复查根部位置、局部信号、长度和方向在多个阈值下是否稳定。重复出现只提供候选一致性证据。
2. 用已有运动场传递根部和局部方向，检查主干与侧支的连接。受约束保持的长度不参与独立精度评价。
3. 在主干通过质检的曝光上检查邻域分割响应，分别汇总单侧和双侧证据。主干附近的重叠响应与独立远端响应分开记录。每路按真实曝光去重。
4. 在本地 `index.html` 与 `cine.html` 切换主干、远端和候选侧支。优先检查分支末端是否进入视野，区分没有可评价曝光和有曝光但未得到支持。关联不清的分支保留为假设。

## 重建与检查

从源码根目录运行。先准备[基准输入](RCA_G_VALIDATION.md)，将 `$artifacts` 指向研究产物根。前两步用于授权环境中重新准备数据，若已有同版本材料可以直接检查报告。

```powershell
python -B -X utf8 tools/rca_g_arms_source.py $artifacts $env:STUDY_HOST $env:STUDY_USER
python -B -X utf8 tools/rca_g_arms_window.py $artifacts $env:STUDY_HOST $env:STUDY_USER
$arms = Join-Path $artifacts 'rca_g_arms_01'
python -B -X utf8 tools/rca_g_arms_report.py $arms
node tools/verify_rca_g_arms.cjs $arms $env:EDGE_PATH
node tools/verify_rca_g_arms.cjs $arms $env:EDGE_PATH --software
```

合成模型的分支位置和显示半径不能替代独立测量。将根部连接作为运动约束时参照[整树形变](RCA_G_FOREST.md)。

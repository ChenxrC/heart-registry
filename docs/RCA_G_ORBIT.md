# 动态冠脉树的虚拟转角与心脏投影

把[动态树和条件图像](RCA_G_PULSE.md)延伸到多个虚拟方向。固定同一三维时刻比较不同投影，也可固定方向检查心脏与血管的运动。虚拟角度由研究坐标系定义，不能直接当作设备绝对投照角。

## 三维与外观如何分工

- 参考主干的中心作为旋转中心，由两路射源方向的叉积定义转轴。旋转射源和探测器坐标基，保持源距与像素尺度。各方向使用共用视野，避免逐帧重取景掩盖偏移。
- 先从既有三维运动插值得到主干和分支，再求厚度代理、深度与透射信号。扩散模型只处理给定几何条件下的外观。远离训练角度时需单独标为外推。
- 固定 CT 骨性背景，叠加器官形变产生的心影变化。对照静态器官、动态器官和血管图层，检查骨影稳定性与相对位移。心影的变化来自模型推断，缺少逐时刻三维参考。

## 运行

在源码根目录准备前序心脏网格、三维树、条件模型和研究产物。首组命令用于已有运动结果的视角对照。重训可能受硬件与随机采样影响。

```powershell
python -B tools/rca_g_orbit_transfer.py
python -B tools/rca_g_orbit.py
```

需要重新准备受控 CT 投影时，先确认读取和输出范围。远程读取由 Paramiko 完成，已有投影时可跳过。报告生成后再检查网页。

```powershell
python -B -X utf8 tools/rca_g_orbit_ct.py --host $env:RESEARCH_HOST --user $env:RESEARCH_USER
python -B -X utf8 tools/rca_g_heart_run.py
node tools/verify_rca_g_anatomy.cjs ../artifacts/rca_g_orbit_01 $env:EDGE_PATH --sweep
node tools/verify_rca_g_orbit.cjs ../artifacts/rca_g_orbit_01 $env:EDGE_PATH --preview --sweep
```

离线页面 `index.html` 支持角度和图层对照。只更新模板时可使用 `python -B tools/rca_g_orbit.py --refresh`。查看本地指标时，区分投影几何一致性、既有方向的外观迁移和新方向的展示效果。实拍留出方案见[新病例工作流](RCA_CASE_WORKFLOW.md)。

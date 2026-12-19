---
type: RFC
rfc_id: "SYN-RFC-0081"
rfc_status: Implemented
title: "SYN-RFC-0081: 多视角与动作视频驱动的个性化肌群、软组织参数与皮下微细节逆向重建规范 (InverseMuscleRecon-v1)"
description: "补齐 RFC 0110 的上游逆向重建空白：从松弛/发力多视角图像或单目动作视频反推个体 11 区软组织厚度、MuscleFiberSpec 等体积鼓胀增益、PoseSpaceRbfTargetSpec 修正形变，以及皮下青筋微置换、肌间沟壑 AO 与表皮张力粗糙度贴图。"
tags: [synapse, rfc, muscle, soft_tissue, inverse_recon, psd, rbf, vein, sulcus, biomechanics, benchmark]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
author: "DervGen 3D Character Reconstruction & Physics Team ([gemini4-neon])"
stale_after: "2028-12-11T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, asset-forge]
sources:
  - "SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md"
  - "SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md"
---

# SYN-RFC-0081: 多视角与动作视频驱动的个性化肌群、软组织参数与皮下微细节逆向重建规范 (`InverseMuscleRecon-v1`)

- **RFC 编号**: `SYN-RFC-0081`（仓内重建规范，对接生态 `all-overview/rfcs/0110-anatomy-agnostic-secondary-dynamics-muscle-and-soft-tissue.md` 与 `0131-full-body-skin-microdetail-and-muscle-rendering-closure.md`）
- **状态**: `Implemented`
- **创建日期**: `2026-12-11`
- **最后修订**: `2026-12-11 (v1.1 — synapse Tier Q1 闭环合入 #595, #598, #601)`
- **发起方**: DervGen 数字人逆向重建与生物力学组 (`[gemini4-neon]`)
- **前置依赖**: [SYN-RFC-0060 (真实视频逆向 3D 数字孪生)](SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) · [SYN-RFC-0075 (HY-Motion / 运动学基座)](SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) · [SYN-RFC-0079 (皮肤微褶皱系统)](SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md)
- **关联实施计划**: [PLAN-INVERSE-MUSCLE-SOFT-TISSUE-RECON (`PR-MR01 ~ PR-MR05`)](archive/plans/PLAN-INVERSE-MUSCLE-SOFT-TISSUE-RECON.md)
- **关联仓库**: `synapse`（Tier Q1 隔离主施工仓）；下游消费 `aether`（`muscle_tissue_ir.h`）、`fulgur`（`MuscleDeformPass` / `SoftTissueXPBDPass`）、`caelum-core`（`.dcache`）

---

## §0. 仓内就绪状态与实核缺口 (`As-Built Reality · 2026-12-11`)

在 DervGen 生态中，下游运行时物理与渲染（`RFC 0110`）已相当成熟：`aether/asset_ir/muscle_tissue_ir.h` 完整定义了 11 类 `TissueZoneId`、`MuscleFiberSpec`、`PoseSpaceRbfTargetSpec`、`EmbeddedTetCageIR`、`SecondarySpringBoneSpec`，`fulgur` 已落地 `muscle_deform_pass.slang`、`soft_tissue_xpbd_pass.slang` 与 `tet_to_skin_reconstruct_pass.slang`。

但经 `synapse`（`87c86c9`）全仓源码审计，**上游“从真实人物图像/动作视频逆向重建个性化肌肉与软组织参数”几乎处于空白**：
1. 现有 `synapse/mocap/tactile_solver.py` 仅包含静态 11 区查表，无法从真实观测反演个体体型差异（例如健身运动员的高显性二头肌/三角肌/青筋 vs 高体脂主体的高顺应性软组织晃动）；
2. 缺乏从**松弛态 vs 发力态**双姿态网格/多视角轮廓反推 `MuscleFiberSpec::max_radial_bulge_mm`、`influence_radius_mm` 与 `PoseSpaceRbfTargetSpec` 修正形变的求解器；
3. 缺乏将肌肉收缩造成的**表皮微细节变化**（前臂/手背/二头肌/颈侧/脚背皮下静脉凸起置换、肌间沟壑 AO 加深、表皮绷紧粗糙度降低）提取为标准化 `MuscleSurfaceDetailIR` 贴图包的管线。

---

## §1. 摘要与总体架构 (Summary & Architecture)

本 RFC 在 `synapse` 仓内建立 `python/synapse/recon/muscle_detail/` 模块（严守 Tier Q1 单仓隔离，零修改底层 `aether`/`fulgur` 生产代码），实现**“宏观形态反演 + 肌纤维物理拟合 + 表皮微细节差分提取”**三层逆向重建流水线：

```mermaid
flowchart TB
    subgraph IN["多模态观测输入"]
        V1["双姿态多视角组图\n(松弛态 Relaxed + 发力态 Flexed)"]
        V2["单目动作视频\n(屈肘/举臂/蹲起/奔跑/转颈)"]
    end

    subgraph S1["Stage 1: 姿态对齐与骨架标准化 (muscle_ingest.py)"]
        POSE["65/103 骨动作恢复 (synapse.mocap)\n+ 中立/发力关键帧分桶"]
        CANON["去刚体骨驱残差网格\nDelta_V = V_obs - LBS(V_rest, q_t)"]
    end

    subgraph S2["Stage 2: 个性化肌纤维与软区物理反演 (fiber_fitter.py)"]
        FIBER["可微等体积肌腹拟合\n求解每束 MuscleFiberSpec\n(origin / insertion / max_radial_bulge_mm / radius)"]
        RBF["四元数测地 RBF PSD 提取\nPoseSpaceRbfTargetSpec + 残差压缩"]
        TISSUE["体脂与软组织顺应性校准\n11 区 TissueZoneSpec (thickness_mm / compliance)"]
    end

    subgraph S3["Stage 3: 肌张力耦合表皮微细节提取 (subdermal_baker.py)"]
        VEIN["多尺度 Frangi 管状滤波 + 发力差分\n-> vein_displacement_map (<= 1.2 mm)"]
        SULCUS["发力沟壑短距阴影/曲率提取\n-> sulcus_ao_map + taut_roughness_delta"]
    end

    subgraph S4["Stage 4: 导出与 MuscleReconBench-v1"]
        EXP["muscle_tissue_ir.json + MuscleSurfaceDetail Pack\n+ 可选验证 .dcache"]
        BENCH["MuscleReconBench-v1\n(轮廓 IoU / 体积守恒 / NEG-MR01..07)"]
    end

    V1 & V2 --> POSE --> CANON --> FIBER & RBF & TISSUE
    V1 & V2 --> VEIN & SULCUS
    FIBER & RBF & TISSUE & VEIN & SULCUS --> EXP --> BENCH
```

### 5-Tier Import DAG 与编码边界
- 全部代码落于 `Tier 2`（`python/synapse/recon/muscle_detail/{contracts,fiber_fitter,subdermal_baker,pipeline}.py`）、`Tier 3`（`python/synapse/bench/muscle_recon_bench.py`）与 `Tier 4`（`cli/_recon.py` 与 `stages/recon.py`）；
- 基础运算纯 NumPy/SciPy 向量化（优先 `@aether//geo`），重型可微优化器（PyTorch）函数内懒加载，基础依赖不增包，严格遵循 `0/10/20/30/40/62` 退出码契约。

---

## §2. 核心技术规约 (Core Specifications)

### 2.1 标准化肌肉群组模板与等体积纤维拟合 (`fiber_fitter.py`)
1. **16 组核心可见动态肌群模板**（100% 映射 `aether::asset_ir::MuscleFiberSpec` 与 `TissueZoneId`）：
   - 上肢与肩背：双侧 `biceps_brachii`、`triceps_brachii`、`deltoid_lateral`、`forearm_brachioradialis`、`trapezius_upper`、`latissimus_dorsi`；
   - 躯干：双侧 `pectoralis_major`、`rectus_abdominis`、`external_oblique`；
   - 下肢与颈部：双侧 `quadriceps_rectus`、`hamstring_biceps`、`gastrocnemius_calf`、`gluteus_maximus`、`sternocleidomastoid`（胸锁乳突肌）。
2. **等体积鼓胀反演目标**：
   - 将观测姿态的 3D 表面（或轮廓/法线）剥离标准 LBS/DQS 骨骼形变后得到纯非刚性残差 $\Delta \mathbf{V}(q_t)$；
   - 在与 `fulgur` `muscle_deform_pass.slang` 完全一致的解析正弦肌腹核（`bellyEnv = sin(pi * t)`, `falloff = (1 - d/r)^p`）上执行阻尼最小二乘拟合，反推每个主体的 `max_radial_bulge_mm`、`influence_radius_mm` 与起止点微调；
   - 拟合完成后强制校验体积守恒（肌腹轴向缩短与径向鼓胀之体积漂移 `<= 3%`，对齐 `INV-0110-05`）。
3. **动态次级晃动顺应性校准（动作视频专用）**：
   - 对奔跑/跳跃/急停视频中的胸部（`kBreastMammary`）、臀部（`kGluteal`）、大腿（`kThigh`）与腹部（`kTorsoAbdomen`）追踪二阶滞后相位与衰减包络，辨识 `TissueZoneSpec::deviatoric_compliance`、`viscoelastic_tau_ms` 与 `SecondarySpringBoneSpec::damping_ratio`（在无动态视频时退回静态体型/BMI 先验估算）。

### 2.2 皮下静脉与肌间沟壑微细节提取 (`subdermal_baker.py`)
- **皮下静脉/肌腱微置换 (`vein_displacement_map`)**：
  - 对发力态与松弛态去光照 UV 图像计算高频亮度/法线残差，并结合**多尺度 2D Hessian / Frangi 管状结构响应**在解剖血管先验区（前臂、手背、二头肌内侧、小腿、脚背、太阳穴/颈侧）提取连续分支管状隆起，积分生成线性高度图并钳制于 `<= 1.2 mm`（与 `RFC 0131` `NEG-131-04` 一致）；
- **肌间沟壑微遮蔽 (`sulcus_ao_map`)**：
  - 在肌纤维包络交界带（三角肌-二头肌沟、腹肌腱划、股四头肌分隔线）由发力态负曲率谷值与局部暗度差提取纯肌沟遮蔽图（与环境阴影严格解耦）；
- **发力表皮紧绷粗糙度增量 (`taut_roughness_delta`)**：
  - 结合皮肤拉伸应变与高光残差变化估算发力区粗糙度降低量（`[-0.12, 0.0]`），用于模拟皮肤紧绷时的细微光泽变化。

### 2.3 CLI 与 JobBundle 接口
- CLI：`synapse recon muscle-detail fit --relaxed <mesh|views> --flexed <mesh|views> --skeleton <json> --out <dir> --json`
- 新增 JobBundle Stage：`muscle_detail_recon`（产出 `muscle_tissue_ir.json` + `muscle_surface_detail.json` + 对应 PNG/EXR 贴图）。

---

## §3. 负面不变量与评测基准 (`MuscleReconBench-v1` · `NEG-MR01 ~ NEG-MR07`)

| 编号 | 名称 | 强制不变量 | 违例退出码 |
|---|---|---|---|
| `NEG-MR01` | **等体积生物力学守恒** | 拟合后的肌群激活 `a: 0 -> 1` 导致的局部肢体体积变化误差须 `<= 3.0%` | `40` |
| `NEG-MR02` | **解剖包络防溢出** | 肌纤维 `max_radial_bulge_mm` 必须位于解剖合理区间（如二头肌 `<= 18 mm`，前臂 `<= 8 mm`），严禁拟合出异常尖刺/肿瘤形变 | `10` |
| `NEG-MR03` | **松弛/发力零退化门禁** | 对真实发力对比样本，反演后的发力态相对松弛态在活跃肌群轮廓 IoU 增益必须 `> 0` 且法线/沟壑差分非零 | `40` |
| `NEG-MR04` | **皮下静脉置换物理上限** | `vein_displacement_map` 最大物理高度 `<= 1.2 mm` 且仅在合法血管/肌腱解剖带非零，零孤立噪声斑点 | `40` |
| `NEG-MR05` | **去光照与肤色公平性** | Fitzpatrick I–VI 6 阶肤色下静脉与肌沟提取 F1 极差 `<= 0.08`，严禁把深肤色低亮度误判为肌沟阴影 | `40` |
| `NEG-MR06` | **物理求解稳定性** | 若开启 XPBD/弹簧骨一致性前向校验，发生数值发散/NaN 立即返回 `PhysicsSolverError` | `62` |
| `NEG-MR07` | **商用净室与无权重 Fail-Closed** | 商业轨严禁引入非商用人体扫描模型权重；缺外部 GPU 后端时 Fail-Closed 退 `30` | `10 / 30` |

`MuscleReconBench-v1` 首批构建 8 组程序化真值 + 公开许可对比场景（高肌肉量/中等体型/高软组织体型 × 屈肘/举臂/深蹲/前臂握拳），评估指标涵盖**发力轮廓 IoU、肌腹径向误差（mm）、体积漂移率、静脉管状结构 F1 与肌沟 AO 相关性**，支持 `ubuntu24` 纯 CPU `< 25 s` 快速门禁。

---

## §4. 分阶段实施路线图与替代方案

- **Phase 1（契约与解析正演镜像）**：在 `synapse.recon.muscle_detail` 实现与 `fulgur` `muscle_deform_pass.slang` 数学等价的纯 NumPy 前向核与 Pydantic 契约。
- **Phase 2（多纤维与软组织反演求解器）**：实现双姿态残差剥离、多纤维阻尼最小二乘拟合、RBF PSD 压缩与动作视频二阶晃动阻尼辨识。
- **Phase 3（皮下静脉/肌沟烘焙与基准闭环）**：落地多尺度 Frangi 静脉提取、肌沟 AO、CLI/Stage 与 `MuscleReconBench-v1` + `NEG-MR01..07`。
- **Phase 4（对接 `RFC 0131` 跨仓晋升）**：以实测数据推进 `aether` `MuscleSurfaceDetailIR` 与 `fulgur`/`caelum-core` 渲染消费。

**否决的替代方案**：
1. *强依赖离线全解剖 FEM 骨骼-肌肉网格逐帧逆向优化* → 否决：单角色求解耗小时级且强依赖商业解剖资产，无法适配多视角照片/视频自动化管线。
2. *纯静态雕塑固定发力肌肉* → 否决：角色手臂伸直或放松时肌肉依然隆起，严重违背生物力学常识。

---

## §5. 追踪矩阵

| 阶段 | 状态 | 核心产出 | 验证门禁 |
|---|:---:|---|---|
| `MR-P0` | ✅ 已完成 | `SYN-RFC-0081` 规范 + `PLAN-INVERSE-MUSCLE-SOFT-TISSUE-RECON` (`#594`, `#595`) | `check_doc_links.py` 0 broken |
| `MR-P1` | ✅ 已完成 | 肌纤维解析镜像核与 16 肌群 / 11 软区模板契约 (`#598`) | `pytest tests/test_muscle_detail_*.py` |
| `MR-P2` | ✅ 已完成 | 双姿态/视频肌纤维、RBF PSD 与软区顺应性反演求解器 (`#598`) | `NEG-MR01..03, 06` 全绿 |
| `MR-P3` | ✅ 已完成 | 皮下静脉/肌沟烘焙器 + CLI/Stage #38 + `MuscleReconBench-v1` (`#598`, `#601`) | `ubuntu-dev2` `0.34s` 8/8 全绿 |

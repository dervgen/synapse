---
type: Implementation
title: "PLAN-INVERSE-MUSCLE-SOFT-TISSUE-RECON: SYN-RFC-0081 多视角与动作视频驱动的个性化肌群、软组织参数与皮下微细节逆向重建实施计划"
description: "SYN-RFC-0081 (InverseMuscleRecon-v1) 的 4 阶段 5 原子 PR 实施计划（synapse Tier Q1 单仓闭环 PR-MR01..05 + RFC 0110/0131 跨仓晋升交接门禁），涵盖 16 组肌群与 11 区软组织契约、与 fulgur muscle_deform_pass.slang 位级等价的纯 NumPy 前向镜像核、双姿态/视频等体积肌纤维与 RBF PSD 反演求解器、多尺度 Frangi 皮下静脉/肌沟 AO/表皮紧绷烘焙、CLI/Stage #38 及 MuscleReconBench-v1 8 场景基准。"
tags: [synapse, plan, rfc0081, muscle, soft_tissue, inverse_recon, psd, rbf, vein, sulcus, biomechanics, benchmark]
status: completed
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, asset-forge]
sources:
  - "SYN-RFC-0081-INVERSE-MUSCLE-SOFT-TISSUE-AND-SUBDERMAL-DETAIL-RECON.md"
  - "SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md"
  - "SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md"
---

# PLAN-INVERSE-MUSCLE-SOFT-TISSUE-RECON: 个性化肌群、软组织参数与皮下微细节逆向重建实施计划 (`PR-MR01 ~ PR-MR05`)

- **关联规范**: [SYN-RFC-0081 (InverseMuscleRecon-v1)](../../SYN-RFC-0081-INVERSE-MUSCLE-SOFT-TISSUE-AND-SUBDERMAL-DETAIL-RECON.md)
- **前置已封板基线**: [SYN-RFC-0060 (真实视频逆向 3D 数字孪生)](../../SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) · [SYN-RFC-0075 (HY-Motion / 运动学基座)](../../SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) · [SYN-RFC-0079 (SkinWrinkleSystem-v1)](../../SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md)
- **下游晋升规范**: 生态 `all-overview/rfcs/0110-anatomy-agnostic-secondary-dynamics-muscle-and-soft-tissue.md` 与 `0131-full-body-skin-microdetail-and-muscle-rendering-closure.md`（本计划严守 Tier Q1 单仓 PoC 隔离，**零修改** `aether`/`fulgur`/`caelum-core` 生产代码，通过解析等价核与黄金 JSON fixture 确保上游导出与下游运行时 1:1 契合）
- **治理红线**: `1 PR = 1 Repo` · 总计 **5 原子 PR**（$\le 12$ PRs）· `synapse` 仓内严格串行 · 新建单文件严格 $\le 800$ LOC · 重型可微优化器（PyTorch）仅函数内懒加载，基础依赖不增包 · `NEG-MR01 ~ NEG-MR07` 全量自动化门禁（含物理发散退出码 `62`）

> **写作说明**：本计划中所有尚未新建的未来代码/测试/文档路径均采用反引号标示，仅对仓内已存在文件使用相对 Markdown 链接，确保 `scripts/check_doc_links.py` 始终保持 `0 broken`。

---

## 1. `origin/main` 实仓与上游契约基线盘点（复用锚点）

实施前已在 `synapse`（`8d04215`）、`aether`（`6707b16d`）与 `fulgur`（`5acad6bc`）核实以下真实源码，确保上游逆向反演与下游物理/着色器零语义漂移：

| 来源仓库/模块 | 已核实真实文件 | 本计划复用与对齐策略 |
|---|---|---|
| `aether` Layer 0 SSOT（只读对照） | `aether/asset_ir/include/aether/asset_ir/muscle_tissue_ir.h`（`L19–386`） | 1:1 镜像 11 类 `TissueZoneId`（`0..10`：`kCheekLip` .. `kCreatureSoftMass`）、`TissueZoneSpec` 默认表、`MuscleFiberSpec`、`PoseSpaceRbfTargetSpec`、`SecondarySpringBoneSpec` 及对应校验上下界（例如 `poisson_ratio ∈ [0.45, 0.49]`、`max_skin_slide_mm ∈ [2, 8]`、`damping_ratio >= 0`） |
| `fulgur` 着色器数学基准（只读对照） | `fulgur/engine/shader/shaders/muscle_deform_pass.slang`（`L11–92`） | 精确镜像多纤维 GPU 核公式：`t = clamp(dot(pos-orig, seg)/segLenSq, 0, 1)`、`bellyEnv = sin(pi * t)`、`falloff = pow(saturate(1 - d/r), max(falloffPower, 0.25))`、`bulgeDir = normalize(lerp(radialDir, prefDir, 0.35))`、`bulgeMeters = maxRadialBulgeM * max(bulgeGain, 0) * env`（单次上限 `64` 纤维），输出 `(deformed_pos, max_tension)` |
| `synapse.mocap` 骨架与运动学 | [`rig_spec.py`](../../../python/synapse/mocap/rig_spec.py) · [`kinematics.py`](../../../python/synapse/mocap/kinematics.py) · [`tactile_solver.py`](../../../python/synapse/mocap/tactile_solver.py) | 16 组可见肌群严格绑定 `HUMANOID_SKELETON_SPEC` 65 骨索引（`upper_arm_{l,r}`, `forearm_{l,r}`, `clavicle_{l,r}`, `chest`, `spine_01/02`, `pelvis`, `thigh_{l,r}`, `shin_{l,r}`, `neck`, `head`）；复用 `kinematics.py` 四元数测地距离与 LBS 蒙皮；保持 `tactile_solver.py` 现有 7 区接口兼容，新模块提供完整 11 区 `TissueZoneId` 先验与反演 |
| `synapse.recon` 去照与几何核 | [`delight_pbr.py`](../../../python/synapse/recon/face_tex/delight_pbr.py) · [`aether_bridge.py`](../../../python/synapse/bridge/aether_bridge.py) | 复用去光照亮度与 Fitzpatrick I–VI 肤色归一化流程，防止深肤色低亮度被误判为肌沟阴影（`NEG-MR05`）；优先调用 `@aether//geo` 网格体积/曲率算子 |
| CLI / Stage / 守护 | [`_recon_parsers.py`](../../../python/synapse/cli/_recon_parsers.py) · [`_recon_dispatch.py`](../../../python/synapse/cli/_recon_dispatch.py) · [`recon.py`](../../../python/synapse/pipeline/stages/recon.py) · [`job_bundle.v1.0.schema.json`](../../../schemas/job_bundle.v1.0.schema.json) · [`_wire_guard_horizons.py`](../../../tools/_wire_guard_horizons.py) | 新增独立 CLI 模块 `python/synapse/cli/_recon_muscle_detail.py`（避免膨胀 `_recon_cmds_3d.py`）；在 `stages/recon.py` 注册第 **38** 个 Stage `muscle_detail_recon`；零 CDN 报告统一经 `synapse.io.report_kit` 生成 |

---

## 2. 依赖拓扑与推进波次 (DAG)

```mermaid
flowchart TD
    P0["Phase 0 (本 PR · synapse)\nSYN-RFC-0081 + 本实施计划 + 文档索引注册"]

    subgraph PH1["Phase 1: 契约、16 肌群模板与解析前向镜像核"]
        MR01["PR-MR01 [synapse]\nmuscle_detail/{contracts,templates,forward_kernel}.py\n11区软组织 + 16肌群模板 + fulgur 等价纯 NumPy 核\n(NEG-MR01 / NEG-MR02)"]
    end

    subgraph PH2["Phase 2: 肌纤维 / RBF PSD / 软区顺应性反演 + 皮下微细节烘焙"]
        MR02["PR-MR02 [synapse]\nmuscle_detail/{muscle_ingest,fiber_fitter}.py\nLBS 残差剥离 + 等体积阻尼最小二乘拟合\n+ 四元数测地 RBF + 视频二阶晃动辨识 (NEG-MR01..03, 06)"]
        MR03["PR-MR03 [synapse]\nmuscle_detail/{subdermal_baker,verifier}.py\n多尺度 Frangi 静脉置换 (<=1.2mm) + 肌沟 AO + 表皮紧绷粗糙度\n+ NEG-MR01..07 统一校验器"]
    end

    subgraph PH3["Phase 3: CLI / Stage #38 / MuscleReconBench-v1 与晋升准备"]
        MR04["PR-MR04 [synapse]\nmuscle_detail/pipeline.py + CLI _recon_muscle_detail.py\n+ Stage #38 muscle_detail_recon + wire_guard 契约锁"]
        MR05["PR-MR05 [synapse]\nMuscleReconBench-v1 (8 场景 × 3 体型)\n+ report_kit 零 CDN 看板 + RFC 0110/0131 晋升校验"]
    end

    P0 --> MR01 --> MR02 --> MR03 --> MR04 --> MR05
```

> **跨计划调度提示**：`PR-MR01 ~ PR-MR03` 全量落于新建子包 `python/synapse/recon/muscle_detail/`，可与 `SYN-RFC-0080`（`PR-EX01..03`）及 `SYN-RFC-0082`（`PR-OG01..04`）完全并行开发；`PR-MR04` 涉及共享 CLI/Stage/Schema 注册文件，须与 `PR-EX04`、`PR-OG05` 串行合入。

---

## 3. 分阶段原子 PR 清单（`PR-MR01 ~ PR-MR05`）

### Phase 1：契约、16 肌群解剖模板与 `fulgur` 解析正演镜像核

#### `PR-MR01` [`synapse`]：`muscle_detail/{contracts,templates,forward_kernel}.py`
- **目标与设计要点**：
  - **严格 Pydantic 契约（`contracts.py`）**：
    - 1:1 镜像 `aether::asset_ir::muscle_tissue_ir.h`：`TissueZoneId`（0..10）、`ApparelSupportLevel`、`TissueZoneSpec`、`MuscleFiberSpec`、`PoseSpaceRbfTargetSpec`、`SecondarySpringBoneSpec` 及 `MuscleTissueIRBundle`（含 `to_aether_wire_dict()` / `from_aether_wire_dict()`）；
    - 定义 `MuscleSurfaceDetailSpec`（镜像 `RFC 0131 §3.3` `MuscleSurfaceDetailIR` 草案：`vein_displacement_map`、`vein_max_height_mm <= 1.2`、`sulcus_ao_map`、`sulcus_strength ∈ [0, 0.5]`、`taut_roughness_delta ∈ [-0.12, 0.0]`、`sweat_coat_boost ∈ [0, 0.35]`）；
    - 内置 `NEG-MR02` 分肌群解剖包络上限表（如 `biceps_brachii <= 18.0 mm`、`forearm_brachioradialis <= 8.0 mm`、`quadriceps_rectus <= 22.0 mm`、`sternocleidomastoid <= 6.0 mm`），超界直接抛 `ContractValidationError`（退出码 `10`）；
  - **16 组可见动态肌群模板（`templates.py`）**：覆盖双侧 `biceps_brachii`、`triceps_brachii`、`deltoid_lateral`、`forearm_brachioradialis`、`trapezius_upper`、`latissimus_dorsi`、`pectoralis_major`、`rectus_abdominis`、`external_oblique`、`quadriceps_rectus`、`hamstring_biceps`、`gastrocnemius_calf`、`gluteus_maximus` 与 `sternocleidomastoid`，全部绑定至 `rig_spec.py` 65 骨合法 `driver_joint_index`、解剖起止点局部坐标与血管/肌沟 UV 先验带；
  - **纯 NumPy 解析正演镜像核（`forward_kernel.py`）**：向量化实现 `fulgur` `muscle_deform_pass.slang` 多纤维前向形变（含等体积轴向微缩补偿与局部有符号四面体体积计算器），确保单次前向可精确计算 `volume_drift_pct`（`NEG-MR01` `<= 3.0%`）。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/muscle_detail/__init__.py`、`contracts.py`（`<= 450 LOC`）、`templates.py`（`<= 350 LOC`）、`forward_kernel.py`（`<= 350 LOC`）；
  - 新增 `tests/test_muscle_detail_contracts_and_kernel.py`（校验与 `muscle_deform_pass.slang` 公式逐项数值精度 `< 1e-5`、16 肌群索引合法性、`NEG-MR02` 超限拒收与等体积守恒核验）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_muscle_detail_contracts_and_kernel.py -q`。
- **覆盖红线**：`NEG-MR01`、`NEG-MR02`。

---

### Phase 2：肌纤维/软组织反演求解器与皮下静脉/肌沟微细节烘焙器

#### `PR-MR02` [`synapse`]：`muscle_ingest.py` 与 `fiber_fitter.py`（双姿态 + 动作视频反演核）
- **目标与设计要点**：
  - **观测入库与残差剥离（`muscle_ingest.py`）**：
    - 支持两种输入模态：① **双姿态多视角组图 / 网格**（松弛态 `Relaxed` + 发力态 `Flexed`）；② **单目动作视频关键帧序列**（屈肘/举臂/深蹲/奔跑/转颈）；
    - 复用 `synapse.mocap.kinematics` 计算标准 LBS/DQS 骨骼驱动网格，剥离刚体骨架形变得到纯非刚性残差 $\Delta \mathbf{V}(q_t) = \mathbf{V}_{\text{obs}} - \text{LBS}(\mathbf{V}_{\text{rest}}, q_t)$，并按关节转角自动分桶为松弛帧与峰值发力帧；
  - **多纤维阻尼最小二乘与体积约束反演（`fiber_fitter.py`）**：
    - 在 `forward_kernel.py` 基础上实现 Levenberg-Marquardt / 阻尼 Gauss-Newton 迭代求解（纯 NumPy/SciPy 默认基线；可选 PyTorch 细化仅在函数内懒加载），反演每束 `MuscleFiberSpec` 的 `max_radial_bulge_mm`、`influence_radius_mm` 与起止点偏移，并施加软/硬等体积惩罚项确保局部体积漂移 `<= 3.0%`（`NEG-MR01`）；
    - **四元数测地 RBF PSD 提取**：对纤维核拟合后的高阶非线性残差（如肩三角肌折痕、肘窝挤压）提取紧凑 `PoseSpaceRbfTargetSpec`（按测地角半径 $\sigma$ 聚类并剪枝）；
    - **动作视频二阶晃动顺应性辨识**：追踪 `kBreastMammary`、`kGluteal`、`kThigh`、`kTorsoAbdomen` 标记点/轮廓在急停或落地后的二阶欠阻尼衰减包络 $(\omega_n, \zeta)$，反推 `TissueZoneSpec::deviatoric_compliance`、`viscoelastic_tau_ms` 与 `SecondarySpringBoneSpec::damping_ratio`（无动态视频时平滑退回静态体型/BMI 先验）；
    - **前向弹簧/XPBD 数值稳定性校验（`NEG-MR06`）**：执行 60 步 120 Hz 半隐式前向稳定步检，一旦检出 NaN/Inf 或位移发散立即抛出 `PhysicsSolverError`（退出码 `62`）。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/muscle_detail/muscle_ingest.py`（`<= 400 LOC`）；
  - 新增 `python/synapse/recon/muscle_detail/fiber_fitter.py`（`<= 550 LOC`）；
  - 修改 `python/synapse/recon/muscle_detail/__init__.py`；
  - 新增 `tests/test_muscle_detail_fitter.py`（使用已知真值 `MuscleFiberSpec` 生成合成发力网格并验证反演径向误差 `< 1.0 mm`、轮廓 IoU 增益 `> 0`、视频二阶阻尼参数恢复精度及发散刚度触发退出码 `62` 负例）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_muscle_detail_fitter.py -q`。
- **覆盖红线**：`NEG-MR01`、`NEG-MR02`、`NEG-MR03`、`NEG-MR06`。

#### `PR-MR03` [`synapse`]：`subdermal_baker.py` 与 `verifier.py`（青筋置换、肌沟 AO 与表皮张力）
- **目标与设计要点**：
  - **皮下静脉/肌腱微置换（`subdermal_baker.py`）**：
    - 对发力态与松弛态去光照 UV 图像计算高频亮度与切线法线差分；
    - 实现纯 NumPy 向量化**多尺度 2D Hessian / Frangi 管状结构滤波器**（$\sigma \in \{1.0, 2.0, 3.5\}\text{ px}$），仅在合法解剖血管/肌腱先验带（前臂、手背、二头肌内侧、小腿、脚背、颈侧/太阳穴）提取连续分支管状响应，去除孤立噪声斑点后积分生成线性 `vein_displacement_map` 并硬钳制于 `<= 1.2 mm`（`NEG-MR04`）；
  - **肌间沟壑微遮蔽（`sulcus_ao_map`）**：在肌纤维包络交界带（三角肌-二头肌沟、腹直肌腱划、股四头肌分隔线）结合发力网格负主曲率谷值与局部相对亮度差提取纯肌沟 AO，并基于相对局部对比度归一化，杜绝将 Fitzpatrick V–VI 深肤色低绝对亮度误判为肌沟（`NEG-MR05`）；
  - **表皮紧绷粗糙度增量（`taut_roughness_delta`）**：融合皮肤拉伸应变与高光残差估算紧绷区粗糙度降低量，严格钳制于 `[-0.12, 0.0]`；
  - **负面不变量统一校验器（`verifier.py`）**：自动化执行 `NEG-MR01`（体积误差 $\le 3\%$）、`NEG-MR02`（解剖包络上限）、`NEG-MR03`（发力轮廓 IoU 增益 $> 0$ & 差分非零）、`NEG-MR04`（静脉高度 $\le 1.2\text{ mm}$ 且解剖带外均值 $\le 10^{-3}$）、`NEG-MR05`（Fitzpatrick I–VI 静脉/肌沟 F1 极差 $\le 0.08$）、`NEG-MR06`（物理稳定性 `62`）与 `NEG-MR07`（商用净室许可与外部 GPU 后端缺失 Fail-Closed 退 `30`）。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/muscle_detail/subdermal_baker.py`（`<= 500 LOC`）；
  - 新增 `python/synapse/recon/muscle_detail/verifier.py`（`<= 400 LOC`）；
  - 修改 `python/synapse/recon/muscle_detail/__init__.py`；
  - 新增 `tests/test_muscle_detail_subdermal_and_verifier.py`（覆盖合成管状静脉 Frangi F1 验证、Fitzpatrick I–VI 六阶肤色一致性负例、带外噪声斑点拦截与非商用权重拒收）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_muscle_detail_subdermal_and_verifier.py -q`。
- **覆盖红线**：`NEG-MR03`、`NEG-MR04`、`NEG-MR05`、`NEG-MR07`。

---

### Phase 3：端到端流水线、CLI / Stage #38、`MuscleReconBench-v1` 与晋升准备

#### `PR-MR04` [`synapse`]：`pipeline.py`、CLI `_recon_muscle_detail.py`、Stage #38 与 `wire_guard` 锁
- **目标与设计要点**：
  - 实现 `python/synapse/recon/muscle_detail/pipeline.py` 串联 `ingest -> fiber_fitter -> subdermal_baker -> verifier -> export`，输出标准化 `muscle_tissue_ir.json`、`muscle_surface_detail.json` 与对应 PNG/EXR 贴图；
  - 新增 `python/synapse/cli/_recon_muscle_detail.py` 并在 `_recon_parsers.py` / `_recon_dispatch.py` 注册：
    - `synapse recon muscle-detail fit --relaxed <mesh|views> --flexed <mesh|views> --skeleton <json> [--video <dir|json>] [--commercial-only] --out <dir> --json`
    - `synapse recon muscle-detail verify --ir <json> --surface-detail <json> --json`
  - 严格对齐退出码：`0` 成功 / `10` 解剖包络或商用合规错 / `20` 输入缺失 / `30` 外部后端不可达 / `40` `NEG-MR01/03/04/05` 质量门禁失败 / `62` 物理求解发散；
  - 在 [`python/synapse/pipeline/stages/recon.py`](../../../python/synapse/pipeline/stages/recon.py) 注册第 38 个 Stage `muscle_detail_recon`，同步更新 [`python/synapse/pipeline/stages/__init__.py`](../../../python/synapse/pipeline/stages/__init__.py)、[`schemas/job_bundle.v1.0.schema.json`](../../../schemas/job_bundle.v1.0.schema.json) 与 [`tools/_wire_guard_horizons.py`](../../../tools/_wire_guard_horizons.py)。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/muscle_detail/pipeline.py`（`<= 400 LOC`）；
  - 新增 `python/synapse/cli/_recon_muscle_detail.py`（`<= 260 LOC`）；
  - 修改 `python/synapse/cli/_recon_parsers.py`、`python/synapse/cli/_recon_dispatch.py`；
  - 修改 `python/synapse/pipeline/stages/recon.py`、`python/synapse/pipeline/stages/__init__.py`、`schemas/job_bundle.v1.0.schema.json`、`tools/_wire_guard_horizons.py`；
  - 新增 `tests/test_muscle_detail_cli_and_stage.py`。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_muscle_detail_cli_and_stage.py tests/test_wire_schemas.py -q`。

#### `PR-MR05` [`synapse`]：`MuscleReconBench-v1` 8 场景评测套件、零 CDN HTML 看板与 `RFC 0110/0131` 晋升校验
- **目标与设计要点**：
  - 在 `python/synapse/bench/muscle_recon_bench.py` 与 `benchmarks/muscle_recon_bench/` 构建 **8 组评测场景**（覆盖高肌肉量 Athletic / 中等体型 Average / 高软组织体型 High-Adipose × 屈肘 / 举臂 / 深蹲 / 前臂握拳，跨 Fitzpatrick I–VI 肤色分布）；
  - 评估 5 项核心指标：发力轮廓 IoU 增益、肌腹径向误差（mm）、局部体积漂移率（`<= 3.0%`）、皮下静脉管状结构 F1 与肌沟 AO 相关性；
  - 支持 `--mode fast`（`ubuntu24` 纯 CPU `< 25 s` 快速门禁）与 `--mode replay`，通过 `synapse.io.report_kit` 生成零 CDN HTML 对比看板（含肌腹残差热力图、静脉 Frangi 掩码对比、体积守恒与 `NEG-MR01..07` 门禁表）；
  - 在 `justfile` 注册 `just muscle-recon-bench-fast` 与 `just muscle-recon-bench-replay`，并在 `_wire_guard_horizons.py` 增补 8 场景清单校验；
  - 产出 `muscle_tissue_ir.json` 与 `muscle_surface_detail.json` 黄金 fixture，供 `RFC 0110` / `RFC 0131` 下游消费验证。
- **新增 / 修改文件**：
  - 新增 `python/synapse/bench/muscle_recon_bench.py`（`<= 600 LOC`）；
  - 新增 `benchmarks/muscle_recon_bench/README.md`、`benchmarks/muscle_recon_bench/manifest.json`、`benchmarks/muscle_recon_bench/evaluate.py`；
  - 修改 `justfile`、`tools/_wire_guard_horizons.py`；
  - 新增 `tests/test_muscle_recon_bench.py`。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just muscle-recon-bench-fast && just py-test tests/test_muscle_*.py -q`（总耗时 `< 25 s`）。

---

## 4. Phase 4 跨仓晋升交接门禁（对接 `RFC 0110` / `RFC 0131`）

当 `PR-MR01 ~ PR-MR05` 全部合入且满足以下退出条件后，方可推进 `RFC 0131` 下游 `aether` `MuscleSurfaceDetailIR`、`fulgur` 张力传参及 `caelum-core` 静脉细分微置换跨仓实施：

1. `just muscle-recon-bench-fast` 8/8 场景全绿且 `< 25 s`，全部通过 `NEG-MR01..07`；
2. 黄金 `muscle_tissue_ir.json` 与 `aether/asset_ir/muscle_tissue_ir.h` 字段及验证函数 100% 对齐，解析前向核与 `fulgur` `muscle_deform_pass.slang` 误差 `< 1e-5 m`；
3. 动作视频二阶晃动辨识与静态体型先验两种路径均通过 60 步物理稳定校验（零 NaN/发散）；
4. 四问反静默核对留痕签收并回写 [SYN-RFC-0081](../../SYN-RFC-0081-INVERSE-MUSCLE-SOFT-TISSUE-AND-SUBDERMAL-DETAIL-RECON.md)。

---

## 5. `NEG-MR01 ~ NEG-MR07` 负面门禁追踪矩阵

| 红线编号 | 检查内容 | 落地 PR | 违例退出码 | 自动验证方式 |
|---|---|---|:---:|---|
| `NEG-MR01` | 肌群激活 `a: 0 -> 1` 局部肢体体积变化误差 $\le 3.0\%$（对齐 `INV-0110-05`） | `PR-MR01`, `PR-MR02`, `PR-MR05` | `40` | `forward_kernel` + `verifier` 体积膨胀负例测试 |
| `NEG-MR02` | 肌纤维 `max_radial_bulge_mm` 位于分肌群解剖区间（二头肌 $\le 18\text{ mm}$、前臂 $\le 8\text{ mm}$） | `PR-MR01`, `PR-MR02`, `PR-MR04` | `10` | `contracts.py` Pydantic 超界拦截单测 |
| `NEG-MR03` | 发力态相对松弛态活跃肌群轮廓 IoU 增益 $> 0$ 且法线/沟壑差分非零 | `PR-MR02`, `PR-MR03`, `PR-MR05` | `40` | 同图/零发力负例必触发 `40` |
| `NEG-MR04` | `vein_displacement_map` 最大高度 $\le 1.2\text{ mm}$，仅合法血管/肌腱带非零，零孤立噪声斑点 | `PR-MR03`, `PR-MR05` | `40` | 带外噪声/超高度负例拦截测试 |
| `NEG-MR05` | Fitzpatrick I–VI 静脉与肌沟提取 F1 极差 $\le 0.08$，深肤色不被误判为肌沟阴影 | `PR-MR03`, `PR-MR05` | `40` | 6 阶肤色合成测试与基准门禁 |
| `NEG-MR06` | XPBD/弹簧骨前向稳定校验发散或 NaN 立即返回 `PhysicsSolverError` | `PR-MR02`, `PR-MR04` | `62` | 非法刚度/步长故障注入单测（必退 `62`） |
| `NEG-MR07` | 商业轨禁非商用人体扫描模型权重；缺外部 GPU 后端 Fail-Closed 退 `30` | `PR-MR03`, `PR-MR04` | `10 / 30` | `--commercial-only` 许可拦截 + 后端断连测试 |

---

## 6. 落地进度追踪台账 (Landing Ledger)

| 序号 | 阶段 | 仓库 | 主题 | 状态 | PR / Commit |
|---|---|---|---|---|---|
| `Phase 0` | 规划立项 | `synapse` | `SYN-RFC-0081` 规范 + 本实施计划 + 文档索引注册 | ✅ Merged | `dervgen/synapse#594`, `#595` (`35ce91f`) |
| `PR-MR01` | Phase 1 | `synapse` | 11 区/16 肌群契约模板 + `fulgur` 等价纯 NumPy 解析前向核 | ✅ Merged | `dervgen/synapse#598` (`281a02b`) |
| `PR-MR02` | Phase 2 | `synapse` | LBS 残差剥离 + 等体积肌纤维/RBF PSD 反演 + 视频二阶晃动辨识 | ✅ Merged | `dervgen/synapse#598` (`281a02b`) |
| `PR-MR03` | Phase 2 | `synapse` | 多尺度 Frangi 静脉置换 + 肌沟 AO + 表皮紧绷粗糙度 + `NEG-MR01..07` 校验器 | ✅ Merged | `dervgen/synapse#598` (`281a02b`) |
| `PR-MR04` | Phase 3 | `synapse` | 端到端流水线 + CLI `muscle-detail {fit,verify}` + Stage #38 + `wire_guard` 锁 | ✅ Merged | `dervgen/synapse#601` (`bd3e110`) |
| `PR-MR05` | Phase 3 | `synapse` | `MuscleReconBench-v1` 8 场景看板 + `just` 配方 + `RFC 0110/0131` 晋升校验 | ✅ Merged | `dervgen/synapse#601` (`bd3e110`) |

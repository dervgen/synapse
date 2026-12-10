---
type: RFC
rfc_id: "SYN-RFC-0075"
rfc_status: Implemented
title: "SYN-RFC-0075: 面向文本驱动 3D 人体动作生成、纯 NumPy 201 维动捕编译与合规隔离评测的互操作规范 (HY-Motion1.0-Interop)"
description: "遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则与 DervGen 开源合规红线，定义在 synapse 内接入 Tencent HY-Motion 1.0 (1.0B / 0.46B-Lite) 的纯 NumPy 201 维 o6dp 编解码契约、WXYZ→XYZW 四元数与零滑步 Two-Bone IK 桥接、dervgen_serving 两阶段顺序卸载无状态 GPU 侧车、EU-27/UK/KR 地域/MAU 与无条件反蒸馏防火墙 (NEG-HM01) 及 Clean-Room SSAE 语义对齐评测规范。"
tags: [synapse, rfc, hy_motion, motion_generation, text_to_motion, smplh, smpl22, kinematics, ssae, license, benchmark]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: "2028-12-09T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, foundary, all-overview]
sources:
  - resource: "DESIGN_HY_MOTION_INTEGRATION.md"
    title: "DESIGN-SYN-0075-HYMOTION: HY-Motion 1.0 接入详细工程设计"
  - resource: "REVIEW-PR416-HY-MOTION-INTEGRATION.md"
    title: "REVIEW-PR416: PR #416 深度拆解与架构评审报告"
  - resource: "PLAN-HY-MOTION-INTEGRATION.md"
    title: "PLAN-HY-MOTION-INTEGRATION (v2.0): 7-PR 实施计划"
---
# SYN-RFC-0075: 面向文本驱动 3D 人体动作生成、纯 NumPy 201 维动捕编译与合规隔离评测的互操作规范 (`HY-Motion1.0-Interop`)

- **RFC 编号**: `SYN-RFC-0075`（仓内设计规范 · `v1.1`，已吸收 [REVIEW-PR416](archive/audits/REVIEW-PR416-HY-MOTION-INTEGRATION.md) 全部 16 项改进）
- **状态**: `Implemented`（`PR-HM01 ~ PR-HM07` 全部合入且已于 `2026-12-09` 完成 Google Colab NVIDIA L4 真实 `HY-Motion-1.0-Lite` + `Qwen3-8B` + `CLIP-L` 端到端实卡验收，实测数据见 [DESIGN_HY_MOTION_INTEGRATION.md §0.1](DESIGN_HY_MOTION_INTEGRATION.md#01-google-colab-nvidia-l4-真权重实测基线-2026-12-09)）
- **发起方**: DervGen 数字人与动作合成架构组
- **三层治理导航**:
  - **Layer B (详细工程设计)**: [DESIGN_HY_MOTION_INTEGRATION.md](DESIGN_HY_MOTION_INTEGRATION.md)
  - **Layer C (可落地实施计划)**: [PLAN-HY-MOTION-INTEGRATION.md (`v2.0` · `PR-HM01 ~ PR-HM07`)](archive/plans/PLAN-HY-MOTION-INTEGRATION.md)
  - **前序源码评审**: [REVIEW-PR416-HY-MOTION-INTEGRATION.md](archive/audits/REVIEW-PR416-HY-MOTION-INTEGRATION.md)
- **关联规范与已有底座**: [SYN-RFC-0060](SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) · [SYN-RFC-0063](SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md) · [SYN-RFC-0072 §10 (GNM Head)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md#gnm-v3-addendum) · [DESIGN_GNM_HEAD_INTEGRATION.md](DESIGN_GNM_HEAD_INTEGRATION.md) · [PLAN-M88-M91](archive/plans/plan-pipeline-eval-and-dataset-closure.md) · [kinematics.py](../python/synapse/recon/kinematics.py) · [motion_extract.py](../python/synapse/recon/motion_extract.py) · [retargeting.py](../python/synapse/recon/retargeting.py) · [glb_anim_injector.py](../python/synapse/recon/glb_anim_injector.py) · [motion_bench.py](../python/synapse/bench/motion_bench.py) · [profiles.py](../python/synapse/models/profiles.py) · [provider_router.py](../python/synapse/orchestration/provider_router.py)

---

## §1 动机、生态定位与治理边界

### 1.1 问题背景与能力互补

当前 `synapse` 在动作管线已有两条成熟能力：
1. **视频逆向动捕提取 (`Video -> SMPL22`)**：`synapse.recon.motion_extract` 对接 `gvhmr` / `prompthmr` / `wham` / `sam3d_body`，经 [`apply_zero_slip_ik_with_rotations`](../python/synapse/recon/kinematics.py#L976) 零滑步 Heel-Ball-Toe Two-Bone IK 落地，并经 [`retargeting.py`](../python/synapse/recon/retargeting.py) 与 [`glb_anim_injector.py`](../python/synapse/recon/glb_anim_injector.py) 驱动 65 骨 `ComposableHuman` / Hero `.glb`；
2. **多维度动作保真评估 (`MotionBench-v1.1`)**：覆盖世界轨迹（`WA-MPJPE`/`RTE%`）、$SO(3)/SE(3)$ 局部/全局测地误差、足底滑步与重投影指标。

但目前生态缺少**高语义遵从度的原生 Text-to-3D Human Motion 生成前端**，导致 `Synapse-Bench` 人形场景与多视角可控视频生成（FGPP 骨骼/深度前置驱动）仍高度依赖少量预设动作脚本或经典 BVH 库。

**Tencent HY-Motion 1.0**（`Tencent-Hunyuan/HY-Motion-1.0`）将 Diffusion Transformer + Flow Matching 文本生动作扩至十亿参数级（`1.0B` 标准版与 `0.46B` Lite 版），输出标准化 201 维连续全身骨骼表现（`30 fps`，单段 `20 ~ 360` 帧 / `0.67 ~ 12.0 s`），并配套 **SSAE**（VLM 结构化语义对齐评测）及无非商用 `SMPL-NC` `.pkl` 依赖的木偶网格 **WoodenMesh**（52 关节 SMPL-H 层级）。

### 1.2 与 `M88–M91` 及 `GNM Head` 的协同分工

- **与 `PLAN-M88-M91` 的严格正交性与商业防火墙锁步**：`M88–M91` 聚焦既有 V2M 侧车与全栈商业防火墙零盲区（[`test_commercial_firewall_e2e.py`](../tests/test_commercial_firewall_e2e.py)）；本 RFC（`PR-HM01 ~ PR-HM07`）聚焦新增 `Text-to-Motion` 编解码、受控 GPU 侧车、SSAE 语义指标与社区许可隔离，且必须与 `STUDIO_MODEL_PROFILES` / `STUDIO_MESH_OPT_RECIPES` / `SERVING_SERVICES` / `ProviderRouter` 保持 1:1 锁步。
- **与 `SYN-RFC-0072 §10 (GNM Head)` 的单权躯首融合**：`PR-GNM06 (#433)` 已合入 7-Primitive UDIM `1001..1007` 口腔眼眸 GLB（[`export_gnm_head_glb`](../python/synapse/recon/_human_glb_io.py#L834)）与块隔离 `ARKit52`/`15-Viseme` 标定（[`gnm_rig_bridge.py`](../python/synapse/recon/face_tex/gnm_rig_bridge.py)）。在融合导出中，`HY-Motion 1.0` 提供躯干/四肢与颈首姿态，与 `GNM Head` 按单权系数（`w_body_neck + w_gnm_neck == 1.0`）融合，下半身 Two-Bone IK 100% 解耦，并通过 glTF `weights` 轨道驱动逐帧 `ARKit52` 表情。

---

## §2 开源许可证合规分析与隔离防火墙 (`License.txt` 绑定)

经核验 upstream `Tencent-Hunyuan/HY-Motion-1.0/License.txt`（*Tencent HY-MOTION 1.0 Community License Agreement*, Release Date `2025-12-30`），其包含四项刚性法律约束：

| 条款 | 许可证原文核心限制 | `synapse` 架构落位与系统强制门禁 |
|---|---|---|
| **地域排他 (`§1(l), §5(c)`)** | Territory 明示**排除欧盟（EU 全部 27 个成员国）、英国（UK/GB）与韩国（KR）**；域外任何使用/生成结果均无授权 | 在 Tier-1 [`profiles.py`](../python/synapse/models/profiles.py) 固化唯一事实来源 `EU_27_ISO_CODES` + `HY_MOTION_EXCLUDED_TERRITORIES`；在 `ProviderRouter` 与 `dervgen_serving` 双端强制：默认 `commercial_only=True` 一律阻断；研究调用须显式 `allow_restricted_community=True` 且显式声明非排除 `territory`（缺失或命中 EU-27/EU/EEA/UK/GB/KR 均抛 `ExitCode 10` / HTTP `403`） |
| **月活上限 (`§4`)** | 发布时产品月活 **> 1M MAU** 须向 `hunyuan3d@tencent.com` 单独申请书面商业授权 | `ModelProfileV1` 显式标定 `commercial_allowed=False`、`license_id="Tencent-HY-Motion-1.0-Community"`、`max_mau=1_000_000`、`requires_restricted_community_opt_in=True`；`mau_estimate > 1_000_000` 强制阻断 |
| **无条件禁止跨模型蒸馏/训他模 (`§5(b)`)** | *“You must not use the Tencent HY-Motion 1.0 Works or any Output ... to improve any other AI model (other than Tencent HY-MOTION 1.0 or Model Derivatives thereof).”* | **`NEG-HM01` 无条件硬红线**：在 [`_license_guard.py`](../python/synapse/training/_license_guard.py) 新增**先于 `commercial_only` 检查**的无条件反蒸馏守卫（**即使 `commercial_only=False` 仍强制拦截**），全覆盖 `FeatureStoreBuilder` / `LocalDPO` / `trainer` / `ui_causal_distillation` / `jev_trainer` / `packager` (`LoRAManifest`) / `synapse.rl.*` (`FlowGRPO`/`data_mining`/`orchestrator`)；`MocapKinematics` 持久化 `provenance` 与 `license_id` 至 `.npz` |
| **产物归属与非 ML 使用 (`§6(d)`)** | *“Tencent claims no rights in Outputs You generate.”*（仍受 `§5(b)` 禁跨模型训练与 `§5(c)` 地域限制约束） | 允许（在合法地域与 MAU 内）直接用于 3D 场景预演、`fulgur`/`caelum` 动画渲染、推理期 FGPP 条件引导及 `MotionBench` / `SSAE` 评测对照（样本强标 `commercial_allowed=False`） |
| **配套仓库与工具隔离** | 上游代码含 `fbxsdkpy==2020.1.post2`（Autodesk 专有 SDK）；`dump_wooden` 位于社区许可仓内（**非**已验证 MIT） | **`synapse` 主线拒绝引入 `fbxsdkpy` 且严禁将 `dump_wooden` 打入 Git**；默认统一输出 `MocapKinematics`、无 Pickle `.npz` 与 DervGen 原生 `ComposableHuman .glb`；外部 `dump_wooden` 仅作可选外挂并自动继承社区许可溯源；SSAE 算子遵循 `open-source-license-standards.md` 红线 #3 **Clean-Room 自研** |

> [!CAUTION]
> **`NEG-HM01`（地域、MAU 与无条件反蒸馏红线）**：凡检测到来源溯源标记 `provenance` 命中 `hy_motion*` 或 `license_id` 命中 `Tencent-HY-Motion*` 且目标模型族并非 `"hy_motion_derivative"` 时，**无论 `commercial_only` 为 `True` 或 `False`**，所有训练/RL/打包入口必须立即抛出 `ContractValidationError (ExitCode 10)`。

---

## §3 `o6dp` 201 维数学契约与骨骼映射 (`Pure NumPy`, 零 `torch`/零 `scipy`)

严格遵循 `R-PY-01`，[`pyproject.toml`](../pyproject.toml) 核心依赖保持 `[numpy, pydantic]`。所有几何编解码、平滑与 IK 对齐均在 `synapse` 内以 **100% 纯 NumPy** 实现（详细数学公式与边缘防护见 [DESIGN §3](DESIGN_HY_MOTION_INTEGRATION.md#3-纯-numpy-o6dp-201-维编解码与零滑步-ik-规约-hymotion_codecpy)）：

### 3.1 `201` 维连续动作向量布局 (`o6dp`, Right-Handed Y-Up 米制)

| 切片索引 | 维度 | 物理含义 | 数学表示与实核陷阱防御 |
|---|---:|---|---|
| `[0:3]` | `3` | 全局骨盆根位移 `transl` | 单位**米**，右手系 Y-Up、`+Z` 前向、`+X` 角色左侧；与 `Mean.npy`/`Std.npy` (`shape (201,)`, `allow_pickle=False`) 配对反标准化（`std < 1e-3` 掩码防除零） |
| `[3:9]` | `6` | 骨盆全局朝向 `root_rot6d` | Zhou 连续 6D 旋转，取 $3 \times 3$ 旋转矩阵的**前两行 `[R[0,:], R[1,:]]`**；解算按行做 Gram-Schmidt 正交化（含退化/共线回退）并取叉积得第三行 `b3 = cross(b1, b2)` 保证 $\det(R)=+1$（**严禁按列主序重构**） |
| `[9:135]` | `126` | `21` 个局部关节旋转 `body_rot6d` | `21 × 6`，顺序与 [`SMPL22_JOINT_NAMES`](../python/synapse/recon/motion_extract.py#L39-L87) (`joints 1..21`) **1:1 完全一致**（`left_hip..right_wrist`），父子拓扑与 `SMPL22_PARENTS` 零偏差 |
| `[135:201]` | `66` | 骨盆局部 3D 关节位置 | `22 × 3` 辅助坐标头（实核 `Std.npy[135:138] < 1e-3`）；用于中位骨长校准 `rest_local_positions`，规范世界关节坐标统一由 `rot6d` 经 FK 产出以保证骨长恒定 |

### 3.2 时域滤波、四元数序转换与零滑步落地

1. **四元数序强制转换（`WXYZ` ↔ `XYZW` 防呆）**：上游 `hymotion/utils/geometry.py` 输出 **`(w, x, y, z)`**，而 [`MocapKinematics.joint_rotations_xyzw`](../python/synapse/recon/types.py#L147) 与 [`motion_fidelity.py`](../python/synapse/metrics/motion_fidelity.py) 强制要求 **`(x, y, z, w)`**。`hymotion_codec.py` 统一采用 **`XYZW`**，执行相邻帧符号连续性修正、纯 NumPy 4×4 Markley 高斯均值平滑（`sigma=1.0`）及纯 NumPy Vandermonde SavGol 根轨迹平滑（`window=11, poly=5`，零 `scipy`）。
2. **规范骨长对齐、地面校准与零滑步 IK 闭环**：
   - 使用与 HY-Motion 1:1 对齐的 `HYMOTION_SMPL22_REST_LOCAL_POSITIONS_M`（并支持由 `[135:201]` 中位骨长校准），消除与手写 `SMPL22_REST_LOCAL_POSITIONS_M`（`0.92 m`）的尺度偏差；
   - 按双足末端与踝部净空（`ankle_sole_clearance_m = 0.055 m`）将首帧足底校准至 `y = 0 ± 1e-3 m` 并显式推导 `foot_contacts (T, 2)`；
   - 调用 [`apply_zero_slip_ik_with_rotations`](../python/synapse/recon/kinematics.py#L976) 执行 Heel-Ball-Toe 双相接触锁定与 Two-Bone 腿部 IK，满足门禁 `max_foot_slide_cm <= 0.5 cm`、`clamped_foot_slip_cm_s < 0.3 cm/s` 与 `max_bone_length_drift_mm <= 0.02 mm`。
3. **帧率与时长契约 (`NEG-HM06`)**：标准输出固定 `30 fps`，合法单段范围 **`20 ~ 360 frames`（`0.67 s ~ 12.0 s`）**；超出范围或空提示词必须 Fail-Closed 抛出 `ContractValidationError (ExitCode 10)`，严禁静默截断。

---

## §4 推理侧车、L4 显存预算与失败封闭 (`NEG-HM02` / `NEG-HM05`)

| Model ID | 参数量 | 文本编码与条件维度 | 最低显存 (`min_vram_gb`) | `supports_offload` | 推荐运行节点 |
|---|---:|---|---:|:---:|---|
| `hy_motion_1_0` | `1.0B` | `Qwen3-8B` (`4096D`) + `CLIP-L` (`768D`), Euler Flow ODE 50 步 | `26.0 GB`（顺序卸载 `<= 20.0 GB`） | `True` | `foundary` A100 40/80GB |
| `hy_motion_1_0_lite` | `0.46B` | `Qwen3-8B` (`4096D`) + `CLIP-L` (`768D`), Euler Flow ODE 50 步 | `20.5 GB`（两阶段顺序卸载峰值 `< 16.5 GB`） | `True` | Colab L4 (`safe_budget = 22.5 GB`) / A100 |

- **`dervgen_serving` 无状态双路由适配**：新增 `/v1/hy_motion_1_0`（`HyMotion1Adapter`）与 `/v1/hy_motion_1_0_lite`（`HyMotion1LiteAdapter`），受控于 [`VRAMBudgetManager`](../python/dervgen_serving/vram_manager.py) LRU（兼容 `colab-l4` `22.5 GB` 安全预算），通过隔离推理脚本 `scripts/workers/hymotion_worker.py` 执行两阶段顺序卸载（文本编码后立即释放 `Qwen3-8B/CLIP` 显存再运行 DiT ODE）；默认 `USE_HF_MODELS=0` 离线 CAS 目录与 `disable_prompt_engineering=True`；同步在 [`postprocess.py`](../python/dervgen_serving/postprocess.py) 登记 `bypass_t2m`。
- **Fail-Closed (`NEG-HM02`)**：`strict_real_3d=True` 下未配置隔离 Worker / 缺 CAS 权重 / 无可用 CUDA 必须返回 HTTP `503`（客户端/CLI 退码 `30`），严禁返回全零姿态或正弦波假动作；缺本地 `Mean/Std` 或 SHA256 失配退码 `20`；违规商业/地域/MAU 请求返回 HTTP `403`（退码 `10`）。

---

## §5 `SSAE` 语义对齐评测与 `MotionBench-v1.1` 双端闭环

1. **5-Tier DAG 合规的 Clean-Room `SSAE` 拆分**：
   - **Tier 1 (`synapse.metrics.motion_ssae`)**：纯函数、零网络、零 `recon` 导入——覆盖 `daily` / `fitness` / `game` / `locomotion` / `social` / `sports` 六大动作类的原子化 `Yes/No` 检查项（含左右侧性 `left/right`、顺序与步态方向）、严格 JSON 解析器与 `N/A` 计分契约；
   - **Tier 3 (`synapse.bench.motion_ssae_eval`)**：从离屏渲染视频（`fulgur`/`caelum` 或显式 `--allow-cpu-preview`）均匀采样带时间戳与 `L/R` 标注的 `2×4` 关键帧拼图，经 [`ProviderRouter`](../python/synapse/orchestration/provider_router.py) 解析闭源视觉模型端点环境变量（如 `gemini-4-hydrogen` / `gemini-4-pro`）并发起多模态 HTTP 评审，**零 GCS (`gs://`) 绑定**；缺失视觉 API 凭证时 Fail-Closed (`ExitCode 30`)。
2. **`MotionBench-v1.1` 双端交叉闭环与 `FlowHMR` 预研路线**：
   - 在 [`motion_bench.py`](../python/synapse/bench/motion_bench.py) 新增 `tier_h_t2m_roundtrip`、`source_type="text_to_motion"` 与 `ssae_score` 追踪指标（所有 HY-Motion 派生样本强标 `commercial_allowed=False` 以通过商用过滤门禁）；将文本生成并经零滑步 IK 后的 `SMPL22` 动画渲染送入 `gvhmr` / `wham_comm` 反向重建，联合汇总 `SSAE` + 物理滑步 + 闭环自洽误差；
   - `hymotion_codec.py` 暴露与上游解耦的 `o6dp` 数组编解码原语，预留腾讯生态后续工作 [`FlowHMR`](https://github.com/flowhmr/flowhmr)（Video2Motion）的零改造复用槽位。

---

## §6 量化验收门禁与防作弊红线 (`G-HM01 ~ G-HM06` & `NEG-HM01 ~ NEG-HM06`)

### 6.1 正向验收门禁

| Gate ID | 验证项 | 通过标准 |
|---|---|---|
| **`G-HM01`** | `o6dp` 201 维纯 NumPy 编解码等价性 | `encode -> decode` 往返与官方 `HY-Motion` 行主序 6D / FK / `Mean+Std` 数值最大误差 `<= 1e-5`（`WXYZ`↔`XYZW` 零反相、零 `scipy`） |
| **`G-HM02`** | 零滑步与骨骼不变性 | 经 `apply_zero_slip_ik_with_rotations` 落地后 `max_foot_slide_cm <= 0.5 cm`、`clamped_foot_slip_cm_s < 0.3 cm/s`、`max_bone_length_drift_mm <= 0.02 mm`、首帧贴地 `min_y == 0 ± 1e-3 m` |
| **`G-HM03`** | `ComposableHuman + GNM Head` `.glb` 导出与融合 | 无 `fbxsdkpy` 导出合法 `.glb`（65 骨动画 + 7-Primitive GNM Head + 52 `ARKit` `weights` 轨道，单权颈首无双重旋转且下半身 IK 零干扰） |
| **`G-HM04`** | Clean-Room `SSAE` 与 `MotionBench-v1.1` 集成 | 6 类探针解析全绿、零 GCS 依赖；`MotionBench` 报告正确展示 `SSAE` 分数并在缺失时标 `N/A`（禁伪造 `85.0`），商用过滤自动排除社区样本 |
| **`G-HM05`** | 全仓静态与 DAG 门禁 | `ruff`、`mypy --strict`、`tools/import_dag_guard.py --check`、`tools/wire_guard.py --check`、`scripts/check_doc_links.py` 全部 0 错误 |
| **`G-HM06`** | 商业防火墙全栈零盲区 | `test_commercial_firewall_e2e.py`、`test_studio_models_and_weights.py`、`test_postprocess_recon_opt.py`、`test_rfc0116_video_to_asset.py` 100% 绿灯 |

### 6.2 负向防作弊红线 (`NEG-HM01 ~ NEG-HM06`)

- **`NEG-HM01`（地域 EU-27/UK/KR、MAU 与无条件反蒸馏防火墙）**：`commercial_only=True`、缺地域或命中 EU-27 任一国家码/`EU`/`EEA`/`UK`/`GB`/`KR`、`mau_estimate > 1_000_000`，或**无论 `commercial_only` 真假**向训练/RL/打包管线注入 `hy_motion_*` 溯源样本（非 `hy_motion_derivative` 目标）时，均立即抛 `ContractValidationError (ExitCode 10)`（侧车返回 HTTP `403`）。
- **`NEG-HM02`（无权重/无 GPU Fail-Closed）**：`strict_real_3d=True` 下缺权重/缺 Worker/缺 CUDA 必须退码 `30`（侧车 HTTP `503`），严禁静默输出全零姿势或正弦波假动作；缺本地 `Mean/Std` 或 SHA256 失配退码 `20`。
- **`NEG-HM03`（核心包零 Torch/SciPy 膨胀与离线单测）**：`import synapse` 与纯 CPU 单测严禁触发 `import torch`、`import scipy`、`import fbxsdkpy` 或 HuggingFace 网络拉取。
- **`NEG-HM04`（零 `SMPL-NC` `.pkl` 与零 `dump_wooden` 入仓）**：默认骨骼可视化与导出基于 DervGen 内部 `SMPL22`/`ComposableHuman`；不得将 `SMPL-NC` `.pkl` 列为前置依赖，亦不得将社区许可 `dump_wooden` 二进制提交至 `synapse` Git；全链路 `.npy`/`.npz` 强制 `allow_pickle=False`。
- **`NEG-HM05`（L4 `22.5 GB` 预算与两阶段顺序卸载）**：`VRAMBudgetManager.for_profile("colab-l4")` 须可正常调度 `hy_motion_1_0_lite`（`allow_offload=True`），且隔离 Worker 在文本编码后立即卸载 `Qwen3-8B`/`CLIP-L` 释放显存。
- **`NEG-HM06`（时长与提示词越界 Fail-Closed）**：帧数 `< 20` 或 `> 360`（`0.67 s ~ 12.0 s` 之外）、空提示词或 `NaN/Inf` 张量必须抛 `ContractValidationError (ExitCode 10)`，严禁静默截断。

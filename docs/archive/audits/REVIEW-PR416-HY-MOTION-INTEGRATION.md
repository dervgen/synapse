---
type: Review
title: "REVIEW-PR416: PR #416 (Tencent HY-Motion 1.0 接入 RFC & Plan) 深度拆解、源码核验与架构改进评审"
description: "对 dervgen/synapse PR #416 (774a1f8) 进行逐文件拆解与面向当前主干 (0c29292) 的穿透源码评审，识别 7 项 P0 阻断级缺陷、6 项 P1 架构/算法/工程缺口与 3 项 P2 治理改进项，并落地三层文档补齐（SYN-RFC-0075 v1.1 / Layer-B Design / 3-Wave 7-PR 可落地 Plan v2.0）。"
tags: [synapse, review, pr416, hy_motion, motion_generation, text_to_motion, kinematics, ssae, license, serving, benchmark]
status: superseded
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2027-06-09T00:00:00Z
related_repos: [synapse]
sources:
  - resource: "SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md"
    title: "SYN-RFC-0075: HY-Motion 1.0 Text-to-Motion 互操作规范"
  - resource: "PLAN-HY-MOTION-INTEGRATION.md"
    title: "PLAN-HY-MOTION-INTEGRATION: HY-Motion 1.0 接入实施计划"
  - resource: "DESIGN_GNM_HEAD_INTEGRATION.md"
    title: "DESIGN-SYN-0072-GNM: Google GNM-v3 人头接入详细工程设计"
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91: Synapse 全链路闭环与评估数据集计划"
---
# PR #416 (`Tencent HY-Motion 1.0` Text-to-Motion 接入方案) 深度拆解与架构评审报告

- **评审对象**: `dervgen/synapse` **PR #416** (`774a1f8` · `docs(motion): add SYN-RFC-0075 and HY-Motion 1.0 integration plan [gemini4-hydrogen]`)
- **评审基准代码**: `dervgen/synapse` @ `0c29292`（`v7.2.0` + `PR-GNM01..08` + `PR-M88..M91` CPU 闭环 + `PR #416..#449` 已合入主干）
- **评审日期**: `2026-12-09` · **评审方**: `[gemini4-neon]`
- **总体结论**: **技术方向精准（以纯 NumPy `o6dp` 201 维动捕编译 + 受控无状态侧车补齐原生 Text-to-3D Human Motion 能力，并严守 `GOVERNANCE.md §10` Tier Q1 单仓隔离与反蒸馏红线）；但原方案落成于 `f43462d`（早于 `PR-GNM01..07` 与 `PR-M88..M91` 商业防火墙落地），缺少 Layer-B 详细工程设计、4 张 PR 严重超载，且与当前主干源码存在 7 处 P0 级接口/法律/显存/数学冲突，按原表直接开工必然在首张 PR 即击毁 4 套既有单测并出现法律合规漏口与 L4 必崩 OOM。**
- **改进后承接文档**:
  - **Layer A (RFC 契约)**: [SYN-RFC-0075 (`v1.1`)](../../SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md)
  - **Layer B (详细工程设计)**: [DESIGN_HY_MOTION_INTEGRATION.md](../../DESIGN_HY_MOTION_INTEGRATION.md)
  - **Layer C (可落地 7-PR 实施计划)**: [PLAN-HY-MOTION-INTEGRATION.md (`v2.0` · `PR-HM01 ~ PR-HM07`)](../plans/PLAN-HY-MOTION-INTEGRATION.md)

---

## §1 PR #416 变更全量拆解 (`Dissection of 774a1f8`)

PR #416 为纯文档提交（5 个文件，`+199 / -2` 行），在 `synapse` 内立项接入 `Tencent-Hunyuan/HY-Motion-1.0`（`1.0B` / `0.46B-Lite`）：

| # | 变更文件 | 行数变化 | PR #416 实际交付内容 | 拆解定位与完整度评估 |
|:---:|---|:---:|---|---|
| 1 | [docs/SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md](../../SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) | `+122 / -0` | 新建 122 行 RFC：定义动机与 `M88–M91`/`GNM` 协同、`License.txt` 4 项约束表与 `NEG-HM01`、201 维 `o6dp` 切片与 `WXYZ→XYZW`、侧车显存表与 `NEG-HM02`、Clean-Room `SSAE` 构想、`G-HM01..05` 与 `NEG-HM01..04` | 🟡 **主干契约清晰但多处失准**：引用了不存在的 `solve_zero_slip_ik_with_rotations`、缺 YAML `rfc_status`、EU 地域未展开 27 国 ISO 码、L4 `24 GB` 触发 `VRAMBudgetManager` 拒载、误标 `dump_wooden` 为 MIT 样式、未分层隔离 SSAE 的 Import-DAG |
| 2 | [docs/PLAN-HY-MOTION-INTEGRATION.md](../plans/PLAN-HY-MOTION-INTEGRATION.md) | `+71 / -0` | 新建 71 行计划：实核基线防踩坑表、4 节点流程图、4 行摘要表（`PR-HM01 ~ PR-HM04`）与 2 条退出门禁 | 🔴 **不足以直接指导编码**：无 Layer-B 设计与具体 API/数据结构/数学公式/验收命令；预估总行数 `2,060` 低估近 `2×`；漏列至少 14 个必改源码与 4 套必崩门禁单测；瞄错门面文件 `composable_human.py` 且忽略已有 `retargeting.py`/`glb_anim_injector.py` |
| 3 | [docs/IMPLEMENTATION_PLAN.md](../../IMPLEMENTATION_PLAN.md) | `+2 / -1` | 在总台账新增第 28 项指向 `PLAN-HY-MOTION-INTEGRATION.md`，并在规范索引补入 `SYN-RFC-0075` | ✅ 索引已同步（需随 `v2.0` 7-PR、Design 与 Review 更新） |
| 4 | [docs/plans-and-audits-index.md](../../plans-and-audits-index.md) | `+1 / -0` | 新增 `SYN-RFC-0075` 与 `PLAN-HY-MOTION-INTEGRATION.md` 条目 | ✅ 索引已同步（需补充 `v1.1`、Design 与 Review 互链） |
| 5 | [docs/index.md](../../index.md) | `+3 / -1` | 登记新增 2 篇文档并更新计数 `80 -> 82`（当前主干已演进至 `89`） | ✅ 索引已同步（本次纳入 Review + Design 后更新至 `91`） |

### 1.1 PR #416 值得保留并强化的高价值实核资产

评审首先确认 PR #416 中 **6 项经过实盘验证的核心技术判断** 必须完整固化为硬契约：
1. **Tier Q1 单仓隔离合规性**：严守 `all-overview/rfcs/GOVERNANCE.md §10`，在真实权重 L4/A100 全链实证前零修改 `aether` / `fulgur` / `caelum-core` / `foundary`。
2. **`o6dp` 201 维实核布局**：`[0:3]` 米制全局 `transl`（右手 Y-Up `+Z` 前向 `+X` 左侧）、`[3:9]` 行主序前两行 `root_rot6d`、`[9:135]` `21×6` 局部旋转（与 [`SMPL22_JOINT_NAMES`](../../../python/synapse/recon/motion_extract.py#L39-L87) 1:1 对齐）、`[135:201]` 骨盆局部坐标（`Std.npy[135:138] < 1e-3`）。
3. **高危旋转序陷阱预警**：上游 `hymotion/utils/geometry.py` 输出行主序 6D + `WXYZ` 四元数，而 [`MocapKinematics.joint_rotations_xyzw`](../../../python/synapse/recon/types.py#L147) 全链路使用 `XYZW`，必须显式按行 Gram-Schmidt + `WXYZ -> XYZW` 转换。
4. **`License.txt` 合规风险识别**：精准定位 *Tencent HY-Motion 1.0 Community License*（`2025-12-30`）中的地域排他（EU/UK/KR）、`> 1M MAU` 商用授权与 `§5(b)` 禁止跨模型训练/蒸馏条款。
5. **拒绝专有 `fbxsdkpy` 与非商用 `SMPL-NC` `.pkl`**：坚持纯 NumPy + 规范无 Pickle `.npz` + 原生 `.glb` 导出，保持根依赖 `[numpy, pydantic]`（`R-PY-01`）。
6. **去 GCS 绑定的 Clean-Room SSAE 思路**：不照搬上游 `gs://` 上传脚本，转为本地离屏渲染后接入 `synapse` 多模态评审链路，并预留 `FlowHMR` 共用 `o6dp` 编解码底座的演进槽位。

---

## §2 深度源码核验与 16 项评审发现 (`RV-416-01 ~ RV-416-16`)

逐行审计当前主干 `0c29292` 中 [`types.py`](../../../python/synapse/recon/types.py)、[`motion_extract.py`](../../../python/synapse/recon/motion_extract.py)、[`kinematics.py`](../../../python/synapse/recon/kinematics.py)、[`retargeting.py`](../../../python/synapse/recon/retargeting.py)、[`glb_anim_injector.py`](../../../python/synapse/recon/glb_anim_injector.py)、[`_human_glb_io.py`](../../../python/synapse/recon/_human_glb_io.py)、[`_human_rig.py`](../../../python/synapse/recon/_human_rig.py)、[`gnm_rig_bridge.py`](../../../python/synapse/recon/face_tex/gnm_rig_bridge.py)、[`profiles.py`](../../../python/synapse/models/profiles.py)、[`provider_router.py`](../../../python/synapse/orchestration/provider_router.py)、[`_license_guard.py`](../../../python/synapse/training/_license_guard.py)、[`flow_grpo.py`](../../../python/synapse/rl/flow_grpo.py)、[`packager.py`](../../../python/synapse/training/packager.py)、[`vram_manager.py`](../../../python/dervgen_serving/vram_manager.py)、[`postprocess.py`](../../../python/dervgen_serving/postprocess.py)、[`studio_adapters.py`](../../../python/dervgen_serving/studio_adapters.py)、[`server.py`](../../../python/dervgen_serving/server.py)、[`motion_bench.py`](../../../python/synapse/bench/motion_bench.py)、[`motion_report.py`](../../../python/synapse/bench/motion_report.py)、[`import_dag_guard.py`](../../../tools/import_dag_guard.py) 及全量商业防火墙单测，共检出 **16 项结构性缺陷与盲点**：

### 2.1 阻断级缺陷（`P0` · 共 7 项 — 不修复则必然崩溃、破坏现有单测或违反法律/数学契约）

| ID | 缺陷标题 | 真实源码证据 (`file:line`) | 按原案开工的必然故障 | 改进方案与归口 PR |
| :---: | :--- | :--- | :--- | :--- |
| **`RV-416-01`** | **反蒸馏防火墙存在 3 重法律漏洞：`commercial_only=False` 静默放行、`synapse/rl` 与 `packager`/`jev_trainer` 零校验、`MocapKinematics` 丢失溯源字段** | [`_license_guard.py:133-134`](../../../python/synapse/training/_license_guard.py#L133-L134) 首行即 `if not commercial_only: return`；[`synapse/rl/flow_grpo.py`](../../../python/synapse/rl/flow_grpo.py)、`orchestrator.py`、`data_mining.py`、[`training/packager.py`](../../../python/synapse/training/packager.py) 与 `jev_trainer.py` 对 `_license_guard` **零调用**；[`MocapKinematics.to_npz`](../../../python/synapse/recon/types.py#L209-L246) 无 `provenance`/`license_id` 字段 | 1. `License.txt §5(b)` 禁止用 HY-Motion 权重或产出改进任何非 HY-Motion AI 模型，**即使在内部研究模式 (`commercial_only=False`) 亦绝对禁止**；现有 `_license_guard.py` 在 `commercial_only=False` 时直接跳过检查！<br/>2. 动作写入 `.npz` 后溯源信息永久丢失，后续进入 `FlowGRPO`/`LocalDPO`/`JevTrainer`/`LoRAManifest` 无法被拦截 | 1. 在 `_license_guard.py` 新增**无条件**反蒸馏守卫 `assert_anti_distillation_policy()`（先于 `if not commercial_only` 执行，仅当 `target_model_family == "hy_motion_derivative"` 放行），覆盖 `FeatureStoreBuilder`/`LocalDPO`/`trainer`/`ui_causal_distillation`/`jev_trainer`/`packager` 与 `synapse/rl/*` 全部 8 处入口；<br/>2. `MocapKinematics` 增补 `provenance` 与 `license_id` 并持久化至 `.npz` `meta_json`；归口 **`PR-HM01`** |
| **`RV-416-02`** | **新增 `STUDIO_MODEL_PROFILES` / `SERVING_SERVICES` 将直接击毁 4 套既有锁步测试与 `ServingEngine` 启动校验** | [`test_studio_models_and_weights.py:44`](../../../tests/test_studio_models_and_weights.py#L44) 硬编码 `len(STUDIO_MODEL_PROFILES) == 14`；[`postprocess.py:63-160`](../../../python/dervgen_serving/postprocess.py#L63-L160) + [`test_postprocess_recon_opt.py:94`](../../../tests/test_postprocess_recon_opt.py#L94) + [`test_rfc0116_video_to_asset.py:27`](../../../tests/test_rfc0116_video_to_asset.py#L27) 强断言 `STUDIO_MODEL_PROFILES` 与 `STUDIO_MESH_OPT_RECIPES` 1:1 相等；[`test_commercial_firewall_e2e.py:89-175,366-371`](../../../tests/test_commercial_firewall_e2e.py#L89-L175) 强断言 `SERVING_SERVICES == adapters.keys()` 与 `EXPECTED_NC_SERVING_SERVICES` / `EXPECTED_NC_ROUTER_MODELS` 精确相等；[`server.py:60-97`](../../../python/dervgen_serving/server.py#L60-L97) 强制每个 adapter 声明 `commercial_allowed: bool` 与 `assert_commercial_policy(params)` | `PR-HM01` 一旦向 `STUDIO_MODEL_PROFILES` 注册 `hy_motion_1_0` / `hy_motion_1_0_lite`，未同步 `postprocess.py` 与上述 4 套测试将**瞬间导致全仓回归大面积爆红** | 在 **`PR-HM01`** 同步向 `STUDIO_MESH_OPT_RECIPES` 登记 `route="bypass_t2m"` 并同步更新 `test_studio_models_and_weights.py` 与 `test_commercial_firewall_e2e.py` 的路由表断言；在 **`PR-HM03`** 注册服务与 `assert_commercial_policy(params)` 时同步更新 `EXPECTED_NC_SERVING_SERVICES`，保证每张 PR 独立 100% 绿灯 |
| **`RV-416-03`** | **`VRAMBudgetManager` 在 Colab L4 (`22.5 GB` 安全上限) 会直接拒载 `hy_motion_1_0_lite` (`24.0 GB`)** | [`vram_manager.py:53`](../../../python/dervgen_serving/vram_manager.py#L53) 锁定 `"colab-l4": safe_budget_gb = 22.5`（91% 安全上限）；[`vram_manager.py:630-637`](../../../python/dervgen_serving/vram_manager.py#L630-L637) 当 `req_gb > max_vram_gb` 且 `not allow_offload` 时直接抛 `InsufficientVramError`（HTTP 503） | 原案声明 `hy_motion_1_0_lite` 为 `min_vram_gb=24.0` 且推荐 Colab L4，但未设 `supports_offload=True`、未定两阶段顺序卸载协议（`Qwen3-8B` ~16 GB 与 DiT 常驻叠加实测爆显存），导致 L4 节点**一步都跑不起来** | 明确 `supports_offload=True`：`hy_motion_1_0_lite` 设 `min_vram_gb=20.5`（离线 + `disable_prompt_engineering=True` + 两阶段顺序卸载：`Qwen3-8B/CLIP` 编码后卸载至 CPU + `cuda.empty_cache()` 再跑 0.46B Flow ODE，峰值 `< 16 GB`），`hy_motion_1_0` 设 `min_vram_gb=26.0`（支持 offload 降至 `<= 20.0 GB`）；归口 **`PR-HM01`** & **`PR-HM03`** |
| **`RV-416-04`** | **引用不存在的函数 `solve_zero_slip_ik_with_rotations`，且 `SMPL22` 骨长 (`0.92 m`) 与 `dump_wooden` (`1.161 m`) / 踝关节触地阈值 (`0.05 m`) 存在严重尺度错配** | `SYN-RFC-0075 §3.2` 写 `solve_zero_slip_ik_with_rotations`，真实函数为 [`kinematics.py:976`](../../../python/synapse/recon/kinematics.py#L976) **`apply_zero_slip_ik_with_rotations`**；[`motion_extract.py:90-113`](../../../python/synapse/recon/motion_extract.py#L90-L113) `SMPL22_REST_LOCAL_POSITIONS_M` 骨盆到足底仅 `0.92 m`，而 `dump_wooden` 静止足底在 `-1.161 m`；[`kinematics.py:48-87`](../../../python/synapse/recon/kinematics.py#L48-L87) `_extract_hysteresis_stance` 对 `ankle`（贴地网格下踝关节中心约 `0.08–0.11 m`）硬设 `planted_height_m=0.05 m` | 1. 导入即 `ImportError`；<br/>2. 用 `0.92 m` 腿长直接套 HY-Motion `transl` 会导致步幅-腿长失配，产生 `> 10 cm` 假滑步或双足悬空；<br/>3. 仅按网格 `min_y -> 0` 对齐会使踝关节高度 `> 0.05 m`，导致 Schmitt 触地检测失效（0 支撑帧），Two-Bone IK 完全不触发！ | 1. 修正 API 为 `apply_zero_slip_ik_with_rotations`；<br/>2. 在 `hymotion_codec.py` 固化与 HY-Motion 1:1 一致的 `HYMOTION_SMPL22_REST_LOCAL_POSITIONS_M`（并支持直接由 `[135:201]` 中位骨长校准 `rest_local_positions`），确保 `transl` 与 FK 骨长零尺度漂移；<br/>3. 显式计算 `foot_contacts`（结合 `ankle_y - ankle_sole_offset_m`、`left/right_foot` 高度与水平速度 `< 0.08 m/s`）再送入 IK；统一厘清 `<= 0.5 cm` 峰值位移门禁与 `< 0.3 cm/s` 均值速率遥测；归口 **`PR-HM02`** |
| **`RV-416-05`** | **地域排除集合漏掉欧盟 27 国 ISO 码，且 `ModelProfileV1` / `ProviderRouter` / `dervgen_serving` 均缺失 `territory` & `max_mau` 校验字段** | [`profiles.py:27-42`](../../../python/synapse/models/profiles.py#L27-L42) `ModelProfileV1` 无地域/MAU 字段；[`provider_router.py:589-695`](../../../python/synapse/orchestration/provider_router.py#L589-L695) `resolve()` 无 `territory`/`mau_estimate`/`allow_restricted_community` 参数；`SYN-RFC-0075 §6.2` 仅写 `territory in {"EU", "UK", "GB", "KR"}` | 1. 传入 `"DE"` / `"FR"` / `"NL"` / `"IE"` / `"IT"` 等真实 ISO-3166-1 国家码会直接绕过 `{"EU", "UK", "GB", "KR"}` 造成实质欧盟违约！<br/>2. 直连 `dervgen_serving` `/v1/hy_motion_*` 若不同步校验地域与 MAU，则会绕过 `ProviderRouter` | 在 Tier-1 [`profiles.py`](../../../python/synapse/models/profiles.py) 定义唯一事实来源 `EU_27_ISO_CODES`、`HY_MOTION_EXCLUDED_TERRITORIES` 及 `ModelProfileV1` 向后兼容可选字段（`excluded_territories`, `max_mau`, `forbid_cross_model_training`, `requires_restricted_community_opt_in`），并在 `ProviderRouter` 与 `dervgen_serving` 双端统一调用同一策略函数（缺省无合法地域声明时 Fail-Closed `ExitCode 10` / HTTP `403`）；归口 **`PR-HM01`** & **`PR-HM03`** |
| **`RV-416-06`** | **`PR-HM03` 瞄错薄门面 `composable_human.py`、无视已有 `retargeting.py`/`glb_anim_injector.py`/`export_gnm_head_glb`，且缺 GLB `weights` 表情轨道与单权颈首融合协议** | [`composable_human.py:1-164`](../../../python/synapse/recon/composable_human.py) 仅为薄门面；[`retargeting.py`](../../../python/synapse/recon/retargeting.py) 已完整实现 `SMPL22 -> Humanoid65/Mixamo` 重定向；[`glb_anim_injector.py:180-310`](../../../python/synapse/recon/glb_anim_injector.py#L180-L310) 仅支持 `translation`/`rotation` 通道，**不支持 `weights` 表情动画通道**；[`_human_glb_io.py:834`](../../../python/synapse/recon/_human_glb_io.py#L834) 已在 `PR-GNM06 (#433)` 落地 7-Primitive 4 关节 `export_gnm_head_glb` | 1. 按原案修改 `composable_human.py` 与 `motion_extract.py` 会重复造 `retargeting.py` 轮子；<br/>2. 直接把 GNM Head（含 `neck`/`head` 关节与 `(0, 0.275, 0.025) m` 颅骨偏移）叠加到 `Humanoid65` `head`/`neck` 会触发**颈首双重旋转翻倍**或丢失 `ARKit52` 逐帧动画权重 | 1. 复接 `retargeting.retarget_motion_to_rig()` 与 `glb_anim_injector.inject_motion_into_glb()`；<br/>2. 在 `glb_anim_injector.py` 扩展 glTF `weights` morph-target 通道写入（`(T, 52)` float32）；<br/>3. 新增 `human_motion_fusion.py` 实现 `ComposableHuman + GNM Head` 单权颈首融合（强制 `w_body_neck + w_gnm_neck == 1.0`、零双重旋转、下半身 Two-Bone IK 100% 解耦）；归口 **`PR-HM05`** |
| **`RV-416-07`** | **`PR-HM04` `motion_ssae.py` 触发 Import-DAG 越层违规、误将纯路由 `ProviderRouter` 当作 VLM HTTP 客户端，且 `MotionBench` 缺 T2M 轨道与 `ssae_score` 槽位** | [`import_dag_guard.py:43-74`](../../../tools/import_dag_guard.py#L43-L74) 中 `metrics` 为 **Tier 1**、`recon` 为 **Tier 2**、`bench` 为 **Tier 3**；[`provider_router.py:558-728`](../../../python/synapse/orchestration/provider_router.py#L558-L728) 仅返回 `endpoint_hint` 无 HTTP 传输；[`scripts/render_motion_demo.py`](../../../scripts/render_motion_demo.py) 在 `scripts/` 下非可导入库；[`motion_bench.py:57-118`](../../../python/synapse/bench/motion_bench.py#L57-L118) 无 T2M tier/`source_type`/`ssae_score`；[`motion_report.py:13-81`](../../../python/synapse/bench/motion_report.py#L13-L81) 仅 5 轴无 SSAE 列 | 1. 在 Tier-1 `metrics/motion_ssae.py` 中导入 `recon` 渲染或 `MocapKinematics` 会立即被 `import_dag_guard.py --check` 拦截报错；<br/>2. 调 `ProviderRouter` 根本发不出视觉评测 HTTP 请求；<br/>3. `MotionBenchClip` 校验器会直接拒绝 `"text_to_motion"` 样本类型，且原报告无法展示 `SSAE` 或 `N/A` | 严格按 5-Tier DAG 分层：<br/>1. **Tier 1** `synapse/metrics/motion_ssae.py` 仅做零网络纯函数（6 类探针生成、严格 `Yes/No` 解析、侧性/时序加权与 `N/A` 契约，接收可注入 `VlmJudgeCallable`）；<br/>2. **Tier 3** `synapse/bench/motion_ssae_eval.py` 负责离屏关键帧采样拼图 + 通过 `ProviderRouter` 解析环境变量后调用兼容 Gemini/OpenAI 的多模态 HTTP 传输（零 GCS，缺凭证退码 `30`）；<br/>3. 扩展 `motion_bench.py`（`tier_h_t2m_roundtrip`, `source_type="text_to_motion"`, `ssae_score`, `commercial_allowed=False`）与 `motion_report.py`；归口 **`PR-HM06`** |

---

### 2.2 架构、算法与工程缺口（`P1` · 共 6 项）

| ID | 缺口标题 | 问题分析与源码定位 | 改进设计 | 归口 PR |
| :---: | :--- | :--- | :--- | :---: |
| **`RV-416-08`** | **核心包无 `scipy` 却要求 SavGol(`11,5`)，且缺 `Mean/Std` `allow_pickle=False` 安全读取与 6D 退化防护** | [`pyproject.toml`](../../../pyproject.toml) 根依赖仅 `[numpy, pydantic]`，不含 `scipy`；`SYN-RFC-0075 §3.2` 直接要求 SavGol(`window=11, poly=5`) + 高斯 Markley 均值平滑；未定义 `Mean.npy`/`Std.npy` 路径优先级、SHA256 校验、`allow_pickle=False` 与退化 6D 向量（共线/零范数）防护 | 用纯 NumPy Vandermonde 最小二乘闭式求解 SavGol(`11,5`) 核与 `np.linalg.eigh` 4×4 Markley 均值（零 `scipy`）；`resolve_hymotion_stats_dir()` 按显式参数 → `SYNAPSE_HYMOTION_STATS_DIR` → CAS 解析，强制 `allow_pickle=False` 并严格区分 `ExitCode 20`（缺失/哈希错）与 `ExitCode 10`（形状/NaN 错）；6D Gram-Schmidt 退化回退单位阵并断言 `det(R) == +1` | **`PR-HM02`** |
| **`RV-416-09`** | **`dervgen_serving` 一适配双档位映射、`HyMotionParamsV1` 契约与 `strict_real_3d` 隔离 Worker 协议缺失** | [`studio_adapters.py:2455-2550`](../../../python/dervgen_serving/studio_adapters.py#L2455-L2550) 默认 `strict_real_3d=True` 且要求 `ReconModelRunnerRegistry` 或受控 `DERVGEN_RECON_WORKER_*` 子进程；PR #416 仅写单类 `HYMotion1Adapter`，未定义 `/v1/hy_motion_1_0` 与 `/v1/hy_motion_1_0_lite` 双路由、请求 Schema、`encode_ndarray` 线格式及独立推理 Worker 脚本 | 新增 `HyMotionParamsV1` 至 `dervgen_serving/schemas.py`；在 `hymotion_adapter.py` 定义 `_BaseHyMotionAdapter` + `HyMotion1Adapter` (`1.0B`) + `HyMotion1LiteAdapter` (`0.46B`) 并注册双路由至 `SERVING_SERVICES`/`STUDIO_ADAPTER_CLASSES`；新增隔离推理脚本 `scripts/workers/hymotion_worker.py`（隔离 `torch`/`torchdiffeq`/`transformers`/`Qwen3-8B` 依赖），严守 `strict_real_3d=True` 缺权重退 HTTP `503` / CLI `ExitCode 30` | **`PR-HM03`** |
| **`RV-416-10`** | **`text_to_motion` Stage 注册、CLI 子命令分发与 `wire_guard` 接线漏列** | [`pipeline/stages/__init__.py:23-35`](../../../python/synapse/pipeline/stages/__init__.py#L23-L35) 必须显式导入新 handler 才能触发 `@register_stage("text_to_motion")`；[`pipeline/manifest.py:19-47`](../../../python/synapse/pipeline/manifest.py#L19-L47) `ClosureType` 绑定跨仓 Go 契约（Tier Q1 不得擅改）；[`cli/_recon.py`](../../../python/synapse/cli/_recon.py) 需同时注册子命令与分发函数 | 在 `PR-HM04` 完整接线 `hymotion_client.py` + `cli/_recon.py` (`synapse recon text-to-motion --json`) + `stages/recon.py` + `stages/__init__.py`（显式声明 Tier Q1 阶段暂不改 `ClosureType` 跨仓枚举），并补全 `wire_guard.py --check` 回归验证 | **`PR-HM04`** |
| **`RV-416-11`** | **`dump_wooden` 许可证误标为“MIT 样式”且缺二进制安全解析契约 (`NEG-HM04`)** | `SYN-RFC-0075 §2` 将上游仓内 `dump_wooden` 简称为“MIT 样式”，但 `Tencent-Hunyuan/HY-Motion-1.0` 顶层许可证为 *Tencent HY-Motion 1.0 Community License*；若未逐目录核验即打入 `synapse` Git，将引入严重合规污染；同时原案未定义二进制读取边界检查 | **严禁**将 `dump_wooden` 纳入 `synapse` Git；默认导出与渲染统一使用 DervGen 内部 `ComposableHuman` 65 骨网格或 Hero GLB；外部 `dump_wooden` 加载器仅作可选外挂输入，强制二进制边界校验、零 pickle、自动打标 `license_id="Tencent-HY-Motion-1.0-Community"` 并受 `NEG-HM01` 管控 | **`PR-HM05`** |
| **`RV-416-12`** | **4 张 PR 严重超载（真实工程量 `~3,300` 行 vs 原估 `2,060` 行）且职责混杂** | `PR-HM01` 混塞全局防火墙（涉及 12+ 文件）与完整纯 NumPy `o6dp` 数学编解码；`PR-HM02` 混塞 Serving 侧车、隔离 Worker、HTTP 客户端与 CLI/Stage；`PR-HM04` 混塞 Tier-1 指标、Tier-3 VLM 评测、MotionBench 改造与 Colab 实卡烟测 | 重构为 **3 Waves × 7 张高内聚原子 PR (`PR-HM01 ~ PR-HM07`)**，每张 `340–540` 行、单一职责、独立通过 Tier-1 全门禁，并开放 `PR-HM03`/`PR-HM05` 等并行窗口 | 全计划 **`v2.0`** |
| **`RV-416-13`** | **缺少三权重离线 CAS 拉取校验脚手架 (`HY-Motion` + `Qwen3-8B` + `CLIP-L`) 与 `justfile` 快捷门禁** | `HY-Motion 1.0` 运行依赖 3 组独立权重（主模型 + `stats/`、`Qwen3-8B` ~16 GB、`CLIP-ViT-L/14` ~1.7 GB），但原案缺少类似 `fetch_gnm_assets.py` 的 `--verify` 只读校验器与 Colab `MyDrive/dervgen/` 算存分离挂载协议 | 在 `PR-HM04` 新增 `scripts/fetch_hymotion_assets.py`（支持 `--verify` 只读核验、CAS 目录布局与 SHA256 清单）；在 `PR-HM07` 补齐 `just hymotion-test` / `just hymotion-bench-fast` 与 Colab L4/A100 `runtime.unassign` 闭环脚本 | **`PR-HM04`** & **`PR-HM07`** |

---

### 2.3 文档治理与可演进性改进（`P2` · 共 3 项）

| ID | 问题点 | 具体表现 | 改进措施 |
| :---: | :--- | :--- | :--- |
| **`RV-416-14`** | **缺少 Layer-B 详细设计且 `SYN-RFC-0075` 治理元数据与指标口径未对齐** | 违背 `rfc-design-governance` 三层治理（RFC ↔ Design ↔ Plan）；YAML 缺 `rfc_status`；`PLAN` 滞留旧基线 `f43462d` 并硬编码单一执行模型；`G-HM02` 未厘清 `foot_sliding_cm <= 0.5 cm`（`TRACK_A/B`）与 `clamped_foot_slip_cm_s < 0.3 cm/s`（`MocapKinematics`）及 `RSI_PROMOTION: 0.2 cm` 的关系 | 新建 [DESIGN_HY_MOTION_INTEGRATION.md](../../DESIGN_HY_MOTION_INTEGRATION.md) 含 `As-Built vs Target` 看板；修订 [SYN-RFC-0075](../../SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) 至 **`v1.1`**（补齐 `rfc_status: Proposed`、三层互链、扩展 `G-HM06` 与 `NEG-HM05..06`）；更新 `IMPLEMENTATION_PLAN.md`、`plans-and-audits-index.md` 与 `index.md` |
| **`RV-416-15`** | **时长边界 (`0.67s..12.0s` / `20..360` 帧) 与非法提示词缺 Fail-Closed 规约** | `SYN-RFC-0075 §3.2` 仅说明标准输出范围并推迟超长拼接，未规定越界输入（如 `duration_sec=0.2` 或 `duration_sec=20.0` 或空文本）是否抛错或静默截断 | 在 [DESIGN §3.1](../../DESIGN_HY_MOTION_INTEGRATION.md#31-201-维-o6dp-切片与输入边界契约) 与 `NEG-HM06` 强制约定：帧数 `< 20` 或 `> 360`、空/纯空白提示词、非有限值均抛出 `ContractValidationError(ExitCode 10)`，严禁静默截断 |
| **`RV-416-16`** | **`MotionBench` 商用过滤协同与 `FlowHMR` 复用边界未钉死** | [`motion_bench.py:151-159`](../../../python/synapse/bench/motion_bench.py#L151-L159) 对 `commercial_allowed=True` 强校验 `COMMERCIAL_MOTION_SPDX_ALLOWLIST`；未显式声明 T2M 生成样本的 `commercial_allowed=False` 标注与 `FlowHMR` 共享 `o6dp` 的接口边界 | 锁定所有 `HY-Motion` 派生 `MotionBenchClip` 必须标注 `license="Tencent-HY-Motion-1.0-Community"`、`commercial_allowed=False`，确保 `select_clips(commercial_only=True)` 零污染；在 `hymotion_codec.py` 暴露与上游解耦的 `decode_o6dp_array()` / `encode_o6dp_array()` 原语供后续 `FlowHMR` 直接复用 |

---

## §3 关键架构改进前后对比 (`Before vs After`)

| 维度 | PR #416 原案 (`v1.0`) | 改进后方案 (`v2.0` · 本评审落地) |
|---|---|---|
| **文档三层结构** | RFC（122 行）+ 粗略 Plan（71 行），无 Design、无 Review | Layer A [SYN-RFC-0075 v1.1](../../SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) + Layer B [DESIGN_HY_MOTION_INTEGRATION.md](../../DESIGN_HY_MOTION_INTEGRATION.md) + Layer C [PLAN-HY-MOTION-INTEGRATION.md v2.0](../plans/PLAN-HY-MOTION-INTEGRATION.md) + 本 Review |
| **PR 拆分粒度** | 4 张重载 PR（隐性破坏 4 套既有单测，实估 `~3,300` 行） | **3 Waves · 7 张原子 PR (`PR-HM01 ~ PR-HM07`)**，单 PR `340–540` 行，每 PR 独立 100% 绿灯 |
| **反蒸馏与地域防火墙 (`NEG-HM01`)** | 仅列 `{"EU","UK","GB","KR"}`；依赖现有 `_license_guard.py`（`commercial_only=False` 会跳过）；`synapse/rl` 零接线；`.npz` 丢溯源 | Tier-1 `EU_27_ISO_CODES` + `HY_MOTION_EXCLUDED_TERRITORIES` SSOT；`ProviderRouter` + `dervgen_serving` 双端强制；`_license_guard.py` **无条件**反蒸馏守卫覆盖全部 8 处训练/RL/打包入口；`MocapKinematics` `.npz` 持久化 `provenance`/`license_id` |
| **Colab L4 显存预算** | 标称 `24.0 GB` 却要求跑在 `safe_budget_gb = 22.5 GB` 的 L4 上（必抛 `InsufficientVramError`） | `supports_offload=True` + 两阶段顺序卸载协议（`Qwen3-8B/CLIP` 编码后释放显存 → DiT Flow ODE，L4 峰值 `< 16 GB`，`min_vram_gb = 20.5`） |
| **`o6dp` 数学与零滑步 IK** | 引用不存在函数 `solve_zero_slip_ik_with_rotations`；忽略 `0.92 m` vs `1.161 m` 骨长差与 `0.05 m` 踝高阈值；隐含 `scipy` SavGol 依赖 | 修正为 `apply_zero_slip_ik_with_rotations`；100% 纯 NumPy Vandermonde SavGol(`11,5`) + Markley 4×4；固化 HY-Motion SMPL-H 规范骨长与踝/足跟触地检测 |
| **`ComposableHuman + GNM` 融合** | 瞄错 `composable_human.py`；忽视 `retargeting.py`/`glb_anim_injector.py`/`export_gnm_head_glb`；无 `weights` 轨道与颈首单权约束 | 复接 `retargeting.py` + 扩展 `glb_anim_injector.py` `weights` 轨道 + 新增 `human_motion_fusion.py` 单权颈首融合（`w_body_neck + w_gnm_neck == 1.0`）与零 `dump_wooden` 入仓 |
| **Clean-Room `SSAE` & `MotionBench`** | `metrics/motion_ssae.py` 越层调用渲染/路由；误把 `ProviderRouter` 当 HTTP 客户端；`MotionBench` 无 T2M 轨道与 `ssae_score` | Tier-1 纯算子 (`metrics/motion_ssae.py`) + Tier-3 关键帧拼图/多模态 HTTP 评审 (`bench/motion_ssae_eval.py`)，零 DAG 违规、零 GCS；扩展 `MotionBench-v1.1` 与 HTML 报告 |

---

## §4 评审签收状态

- [x] PR #416 5 份变更文件全部逐行核验完毕
- [x] `synapse` 相关 20+ 核心源码及商业防火墙/锁步单测完成交叉对照（基准 `@ 0c29292`）
- [x] 16 项发现（`RV-416-01 ~ RV-416-16`）全部映射至 [DESIGN_HY_MOTION_INTEGRATION.md](../../DESIGN_HY_MOTION_INTEGRATION.md) 与 [PLAN-HY-MOTION-INTEGRATION.md](../plans/PLAN-HY-MOTION-INTEGRATION.md)（`v2.0`）
- [x] [SYN-RFC-0075](../../SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) 同步升级至 `v1.1` 并补齐三层治理索引互链

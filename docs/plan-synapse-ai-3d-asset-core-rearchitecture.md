---
type: Implementation
plan_id: "PLAN-0239-SYNAPSE"
ecosystem_plan: "PLAN-0239"
title: "Synapse AI 3D 资产构建算法核转型、经典核绑定合流与边界收敛改造实施计划 (v1.1 复审硬化版)"
description: "承接跨仓主计划 PLAN-0239 v1.1 与 v9.0 目标架构设计 (v1.1)，闭环跨 9 仓对抗式设计复审 R239-F01..F08：复用 @aether//geo 既有 C++20 几何核补齐绑定、对齐 RFC 0144 多节点层级输出、严守 Topic 04/08 生产推理与后训练隔离、双模渲染契约、严格有界 [0, 1) C1 有理双射软肩及 11/11 跨仓契约锁步，分阶段落地 Batch 1 三张核心卡（PR-239-02/10/11）与 Batch 2 后训练队列（DEFER-239-B2-01..04）。"
tags: [synapse, plan, plan_0239, ai_3d_asset, rearchitecture, wgp, aether, forgekit, tier_g, evaluation]
status: draft
created_date: "2026-12-13"
last_revised: "2026-12-13"
stale_after: 2027-06-13T00:00:00Z
related_repos: [synapse, aether, wgp, fulgur, caelum-core, forgekit, asset-forge, foundary, render-farm, all-overview]
sources:
  - resource: "../ARCHITECTURE.md"
    title: "Synapse 系统架构与跨文档对齐总纲 (SSOT)"
  - resource: "design-synapse-v9-ai-3d-asset-core.md"
    title: "Synapse v9.0 目标架构设计 (v1.1 复审硬化版)"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
  - resource: "plan-pipeline-model-refresh-and-gdrive-sync.md"
    title: "PLAN-0236: 全链路候选模型升级、许可边界纠偏与 Google Drive 资产同步计划"
---

# Synapse AI 3D 资产构建算法核转型、经典核绑定合流与边界收敛改造实施计划 (`PLAN-0239 v1.1`)

> **跨仓主档关联**：生态级 9 仓 12 卡主计划见 `all-overview/docs/tasks/plan-0239-synapse-ai-3d-asset-core-rearchitecture.md`（`PLAN-0239 v1.1` · `status: draft`，严守 `GOVERNANCE.md §10.3` 跨仓 `WIP <= 5`）；`v9.0` 目标设计纲领见 [design-synapse-v9-ai-3d-asset-core.md](design-synapse-v9-ai-3d-asset-core.md)；前置模型升级与 Drive 资产同步计划见 [plan-pipeline-model-refresh-and-gdrive-sync.md](plan-pipeline-model-refresh-and-gdrive-sync.md)（`PLAN-0236`）。
>
> **审计与复审基线 (`v1.1` · `R239-F01..F08`)**：基于 `synapse@v8.1.3`（`HEAD = 92baaba`，`943` `.py` / `369,859` LOC；`40` Stage / `43` Serving 服务 / `8` Schema；Google Drive 实盘 `647.71 GiB` / `951` 文件真实 AI 权重）及上下游 `aether`、`wgp`、`fulgur`、`forgekit`、`foundary`、`render-farm` 实盘代码复审修订。

---

## 1. 复审硬化后的五项实施准则 (`R239-F01..F08`)

1. **零重复建设 `@aether//geo` C++20 核 (`R239-F01`)**：`@aether//geo` 已具备 `mesh_boolean.h`、`profile_sweep.h`（`revolve_profile`/`extrude_polygon_2d`/`bevel_creases`）、`convex_decomposer.h`、`lod_selector.h`、`mesh_baker.h`（`BakingCageSpec` + `use_mikktspace_tangents`）与 `mikktspace.h`。上游 `PR-239-03` 仅补齐 `aether_geo`/`aether_animation` Python/Worker 绑定，本仓 `PR-239-10` 直接切换至 `aether_bridge.py` / `AetherGeoWorkerClient` 并删除仓内纯 NumPy 复写。
2. **原生接入 `wgp` 五维中间语言并协同 `RFC 0144` / `PLAN-0238` 多节点输出 (`R239-F02`)**：`recon/wgp_geo/` 原生 `import wgp` 消费场景/定位/镜头/世界设定/情节与 `EXT_wgp_affordance` 契约，编译输出**保留父子层级与 `socket_*` 插槽的多节点 `.glb + SceneStageIR v3.0 + EXT_wgp_affordance`**（绝不压扁为单 `MeshData`）。
3. **严守 `11/11` 跨仓契约零断裂锁步 (`R239-F03` / `X239-06`)**：每张 PR 合入必须跑通 `scripts/verify_cross_repo_contracts.py --require-siblings`——`dervgen_serving.server` 保持 `--host/--service/--port 8080` 与 `43/43` `SERVING_SERVICES` ↔ `foundary` 双向相等（`NEG-227-05`）；保留纯无状态 `to_tecton_command_group_ir()` 数据映射函数（仅将交互式 HITL 状态机与审批 UI 迁至 `forgekit`）；`synapse.video_legacy` 保持 `ClosureType` 可路由（未启用时返回确定性 Exit `50`）。
4. **`Topic 04` 生产推理与 `Topic 08` 离线后训练物理隔离 + 分批控量 (`R239-F04 / F05`)**：生产侧车与流水线 `D1` 严禁导入 `synapse.{training,rl,rsi}`；Batch 1（本仓 `PR-239-02` / `10` / `11`）完成边界净化、反假绿清零与 `3D-VS1..3D-VS3` + 冻结 `Visual-JEV` 实卡 `Tier-G` 基线；重型离线后训练（`Visual-JEV` QLoRA `ECE <= 0.05`、在线 `wgp_geo_reward` GRPO/RLVR）归入 Batch 2（`DEFER-239-B2-01..04`）。
5. **双模渲染契约与 $[0, 1)$ 严格有界 $C^1$ 有理软肩 (`R239-F07 / F08`)**：删除 11 套散落业务软光栅，仅留唯一 `render_core.rasterizer` 供 `Tier-S/C` 纯 CPU 几何单测，严禁将其灰模输出送入 `DINOv2`/`LPIPS`/`CLIP`/`Visual-JEV`；`aces_color.py` 升级为闭式 $[0, 1)$ 有界 $C^1$ 有理双射软肩 $T_{\text{bounded}}(y)$。

---

## 2. 仓内文件级模块处置总矩阵（Keep / Refactor / Bind-Upstream / Move / Isolate）

| 现行模块 / 文件路径 | 现存核心问题（源码核验） | 处置策略 | 目标归属 / 替换方案 | 对应卡号 |
| :--- | :--- | :---: | :--- | :---: |
| `python/synapse/pipeline/stages/{blueprint,human_detail,recon}.py` | 10/40 Stage 漏填 `output_paths`；2 个基准 Stage 返回 `exit_code=40` 被 worker 吞为 Exit `0`；`CLOSURE_TYPE_MAP` 仅覆 9/40 | **修复** | 补齐结构化 `output_paths`、门禁失败统一抛异常退出 `40`、协同 `render-farm` 补齐 40 Stage 映射 | `PR-239-02` / `09` |
| `python/synapse/pipeline/sandbox.py` | 路径归一化误破坏合法 URL 与含 `/` 参数字符串 | **修复** | 严格区分 URI scheme 与本地路径并保留路径穿越拦截 | `PR-239-02` |
| `python/synapse/fgpp/frame.py` & `style/aces_color.py` | `CameraConvention.detect` 对有限远近平面 Vulkan RH_ZO（$p_{22} < -1.0$）判定反向；二次逆根软肩无界（$T(4.0)=2.16 > 1.0$） | **闭式修复** | 修正 Vulkan 投影判定；升级为 $[0, 1)$ 严格有界 $C^1$ 有理双射 $T_{\text{bounded}}(y)$ 并对齐 `@aether//color` | `PR-239-02` / `03` |
| `python/dervgen_serving/server.py`, `clip_embedding.py`, `adapters.py` | `ThreadingHTTPServer` 内存 1024 队列、无界线程、`asset-vault` Webhook、`SAM2ImagePredictor` 无锁竞态、`nonverbal_audio_synth` 桩误标 `production_ready` | **拆出 + 薄化** | 队列/Webhook/上传迁 Go `foundary`；仓内保持 `--host/--service/--port 8080` 与 `43/43` 服务名锁步，加单卡推理锁并瘦身为无状态薄侧车（零 `training`/`rl`/`rsi` 导入）；未实现桩标 `experimental` (Exit `50`) | `PR-239-02` / `08` / `10` |
| `python/dervgen_serving/morph_http.py` & `python/synapse/morph/controller.py` | 拉起 Node.js `forgekit-mcp-server` 子进程、输出前端 camelCase DTO | **外迁 + 留核** | MCP 会话控制与 UI DTO 迁 `forgekit` (`forgekit-spatial-agent` / `:8086`) 与 `asset-forge`；仓内仅留 `DualEllipseRevolveCalibrator` / `OmniDiffEngine` 纯视觉几何感知核 | `PR-239-06` / `07` / `10` |
| `python/synapse/pipeline/video_to_asset.py` & `_v2a_*.py` | 直连 `asset-vault`/`render-farm`/`forgekit-gateway`/`foundary` 执行业务 HTTP 编排（违背 `NG-4`） | **外迁** | 跨服务多阶段编排迁 Go `render-farm` DAG；`synapse` 仅保留纯单步无状态算法 Stage | `PR-239-09` / `10` |
| `python/synapse/training/ui_causal_distillation.py`, `bridge/hitl.py`, `viewer/` | HITL 状态机与 13 套交互看板滞留算法仓 | **拆出 + 留契约** | HITL 审批流状态机迁 `forgekit-journal-bridge`，交互检视迁 `asset-forge`；`synapse` 保留纯无状态 `to_tecton_command_group_ir()` 数据转换确保 `tecton_command_ir` 契约全绿 | `PR-239-06` / `07` / `10` |
| `python/synapse/recon/gravity_dermal/gravity_inversion.py`, `recon/muscle_detail/` | 稠密 `(3N, 3N)` float64 FEM 对 `GNM-v3` 需 `22.9 GB` | **切下层绑定** | 切换至 `fulgur_py` (`fulgur::dynamics` 稀疏 XPBD/Jolt 求解绑定)；无真实神经权重部分标 `experimental` | `PR-239-02` / `05` / `10` |
| `python/synapse/recon/wgp_geo/{schema,operators}.py` | 对 `wgp` 仓 **0 导入**；`eval_boolean_op` 采用 `36³` 体素化近似布尔 | **原生接入** | 原生 `import wgp` 校验五维中间语言与 `EXT_wgp_affordance`；切换至 `aether_geo` 既有 `MeshBoolean` / `profile_sweep` 绑定；输出多节点层级 `.glb + SceneStageIR v3.0` | `PR-239-03` / `04` / `10` |
| `python/synapse/recon/{geometry,multiview,loop/texture_extractor}.py`, `inspect/auto_fix.py` | 纯 NumPy 32³ Visual Hull、伪 MikkTSpace、未接 Cage 烘焙/LOD/CoACD | **切下层绑定** | 切换至 `aether_geo` 既有 `ConvexDecomposer`/LOD/`MeshBaker` (`BakingCageSpec` + `use_mikktspace_tangents=true`)；稠密重建接真 `MapAnything` | `PR-239-03` / `10` / `11` |
| `python/synapse/render_core/rasterizer.py` vs 11 套业务软光栅 | 12 处重复软光栅，且将灰模喂给 `DINOv2`/`LPIPS`/`Visual-JEV` | **12→1 + 禁喂判官** | 删除 11 套业务重复软光栅，仅留 `render_core.rasterizer` 供 `Tier-S/C` CPU 单测；感知判官与 `Tier-G` 强制走 `fulgur_py` / `caelum_bridge` 真 PBR（缺失 Exit `30`） | `PR-239-05` / `10` |
| `python/synapse/mocap/kinematics.py` & `physics/{analytical,mujoco}_evaluator.py` | 浮空角色得 `0.98`、MuJoCo 无驱动器惩罚正常行走 | **切下层绑定 + 接真权** | 零滑步 IK 切 `aether_animation`，接触/防浮空校验切 `fulgur_py`；接通真 `AllTracker` / `Kimodo` / `HY-Motion` | `PR-239-03` / `05` / `10` / `11` |
| `python/dervgen_serving/workers/{trellis2,couture_synth}_worker.py` | `trellis2_worker` 实跑 TRELLIS v1；`couture_synth` 输出未分件单网格 | **实装替换** | 真加载 Drive `trellis2_4b` / `direct3d_v3` / `map_anything_apache` / `marigold_iid` 并输出多部件分件 `.glb` | `PR-239-11` |
| `python/synapse/{adapters,composite,refine}/` & 视频版 `training`/`rl`/`bench` | 历史 CG↔视频生成栈占据主干 | **隔离命名空间** | 隔离至 `synapse.video_legacy`（保留 `ClosureType` 兼容路由，禁用时确定性返回 Exit `50`）；Batch 2 评估独立拆包或退役 | `PR-239-02` / `DEFER-239-B2-04` |
| `python/synapse/bench/{recon_runner,face_tex_bench,motion_bench}.py`, `rl/reward_model.py` | 6 类评测漏洞（perturbed-GT、`cross_renderer_iou=1.0`、8×8 假 `id_cosine_sim`、IK 幂等自测、空指标得 `0.76–0.82`） | **彻底清零** | 全部替换为真权重推理输出、真 `fulgur` vs `caelum-core` 双渲染对拍与空值/NaN Fail-Closed 硬拦截 | `PR-239-11` |

---

## 3. 本仓 Batch 1 三张原子卡执行细案（`PR-239-02` / `10` / `11`）与 Batch 2 队列

### 3.1 `PR-239-02`（Wave `W0` · P0 止血、有界软肩/Vulkan 投影修正与隔离）
1. **Worker 与沙箱止血**：补齐 `blueprint.py`（6 处）、`human_detail.py`（3 处）、`recon.py`（1 处）`output_paths`；修复基准 Stage 返回 `exit_code: 40` 未抛异常被吞为 Exit `0` 的假绿；修复 `sandbox.py` 误改 URL。
2. **闭式数学与单卡并发锁**：修复 `fgpp/frame.py` 有限远近平面 Vulkan RH_ZO（$p_{22} < -1.0$）判定；将 `style/aces_color.py` 升级为 $[0, 1)$ 有界 $C^1$ 有理双射软肩 $T_{\text{bounded}}(y)$；为 `dervgen_serving` GPU 推理主入口加单卡序列化锁。
3. **诚实标定与命名空间隔离**：将 `nonverbal_audio_synth` 桩与 `SYN-RFC-0077`/`0079..0083` 无真权重启发式标为 `experimental`（默认生产 Exit `50`）；隔离历史视频模块至 `synapse.video_legacy` 并保持 `11/11` 跨仓契约测试全绿。

### 3.2 `PR-239-10`（Wave `W3` · 消费 `F239-1/2`、清退经典复写与越界工具、原生 `import wgp`）
1. **经典复写与重复软光栅清退**：消费 `F239-1`（`aether` / `wgp` / `fulgur`），删除稠密 `(3N, 3N)` FEM、36³ 体素布尔、伪 MikkTSpace 及 **11 套业务重复软光栅**，统一绑定 `aether_geo`、`aether_animation` 与 `fulgur_py`；机械拦截软光栅灰模流入神经感知判官。
2. **原生 `import wgp` 与多节点层级输出**：`recon/wgp_geo/` 接入真实 `wgp` 五维中间语言校验与 `EXT_wgp_affordance` 插槽，编译导出保留父子层级的多节点 `.glb + SceneStageIR v3.0`。
3. **工具/队列清退与生产侧车防火墙**：移除已迁至 `forgekit`/`asset-forge`/Go `foundary`/`render-farm` 的 `morph_http.py`、Node.js MCP 子进程调用、`video_to_asset` 跨服务 HTTP 编排与进程内 1024 队列；保留无状态 `to_tecton_command_group_ir()` 与 `43/43` `SERVING_SERVICES` CLI 契约；在 `import_dag_guard.py` 中锁死 `dervgen_serving` 零 `synapse.{training,rl,rsi}` 导入。

### 3.3 `PR-239-11`（Wave `W4` · 7→4 混合流水线合流、6 类反假绿清零与 Colab `Tier-G` 建基）
1. **7→4 混合流水线与 647 GiB 真实商用权重接线**：合流为 `A/B/C/D1` 四条生产流水线，真加载 Drive `trellis2_4b`、`direct3d_v3`、`map_anything_apache`、`marigold_iid`、`alltracker`、`kimodo`、`gnm-v3`、`Qwen4-35B-A3B-FP8`、`DeepSeek-V4.1-Flash-1017` 并打通 `judge_solver_hybrid` `Best-of-N`。
2. **清零 6 类评测漏洞**：移除 `ReconBench` perturbed-GT 与 `cross_renderer_iou=1.0` 硬编码、`FaceTexBench` 8×8 假 `id_cosine_sim`、`MotionBench` IK 幂等自测，并在 `CompositeRewardModel` 对空指标/`NaN` 强制 Fail-Closed。
3. **实卡 `Tier-G` 归档与 `F239-3` 发版**：在 Colab L4/A100 跑通 `3D-VS1..3D-VS3` 与冻结 `Visual-JEV` 真 PBR 零 Mock 评测（`"mock_fallbacks_used": []`，`colab status` 归零），发布私有 PyPI `v9.0.0`。

### 3.4 Batch 2 递进后训练队列（`DEFER-239-B2-01..04` · `Topic 08` 隔离推进）
- **`DEFER-239-B2-01`**：`Visual-JEV` QLoRA 校准训练（真 PBR 缺陷集，`ECE <= 0.05`）与 `3D-VS4` 晋升；
- **`DEFER-239-B2-02`**：`wgp_geo_reward` 可验证几何奖励驱动的大模型直接建模在线 GRPO/RLVR 后训练；
- **`DEFER-239-B2-03`**：`PartCrafter` 原生分件与 `UniRig` 跨品类精调 + `asset-forge` 真实 `CommandIR` 3D DPO 回流；
- **`DEFER-239-B2-04`**：`synapse.video_legacy` 独立拆包或彻底归档退场。

---

## 4. 本仓验证与负向防退化门禁 (`NEG-239-*`)

| 验收维度 | 正向执行指令 / 量化门槛 | 负向变异拦截要求 |
| :--- | :--- | :--- |
| **静态架构与 `Topic 04/08` 防火墙** | `just py-lint` 0 违规；`just py-typecheck`（`mypy --strict`）0 错误 | AST 守卫检出直连 `asset-vault`、拉起 Node.js MCP 子进程、`dervgen_serving` 导入 `synapse.{training,rl,rsi}` 或软光栅灰模送入神经判官时立即红灯（`NEG-239-10`） |
| **跨仓 `11/11` 契约锁步** | `python3 scripts/verify_cross_repo_contracts.py --require-siblings` Exit `0`（`11/11 passed`） | `SERVING_SERVICES` 与 `foundary` 任一服务漂移或 `CommandIR` 字段失配立即返回 Exit `10`（`NEG-239-08`） |
| **Worker 与闭式数学契约** | `pytest tests/test_bundle_worker*.py tests/test_fgpp*.py tests/test_style*.py` 全绿 | 注入基准 `exit_code=40` 必退 `40`；注入 $y=16.0$ 必有 $T_{\text{bounded}}(16.0) \in (t_{\text{knee}}, 1.0)$ 且逆变换误差 $< 10^{-6}$；生产调未实现桩必退 `50`（`NEG-239-02`） |
| **反假绿与 Colab `Tier-G`** | Colab L4/A100 归档 `3D-VS1..3D-VS3` `Tier-G` 报告（`mock_fallbacks_used=[]`、`foot_sliding_cm <= 0.3`、`chamfer_mm <= 5.0`、`colab stop` 归零） | 空指标/`NaN` 入 `CompositeRewardModel` 必 Fail-Closed；`--strict-real` 触发任意 proxy/Mock/perturbed-GT 必退 `30`/`60`（`NEG-239-11`） |

---
type: Architecture
title: "Synapse v9.0 目标架构设计 (v1.1 复审硬化版)：面向电影与游戏的 AI 原生 3D 资产构建流水线算法核"
description: "确立 synapse (Layer 2.5) 向面向电影与游戏的 AI 原生 3D 资产构建流水线算法核转型的 v9.0 目标架构（v1.1 闭环跨 9 仓穿透审查 R239-F01..F08）：明确五方生态边界、与 RFC 0144 的三层代码建模正交协同、Topic 04 生产推理与 Topic 08 离线后训练物理防火墙、@aether//geo 既有 C++20 核零重复绑定复用、双模渲染契约、严格有界 [0, 1) C1 有理双射软肩公式及 3D-VS1..3D-VS4 Tier-G 签收门禁。"
tags: [synapse, architecture, design_goals, ai_3d_asset, v9, plan_0239, wgp, aether, forgekit, evaluation]
status: active
created_date: "2026-12-13"
last_revised: "2026-12-13"
stale_after: "2027-12-13T00:00:00Z"
related_repos: [synapse, aether, wgp, fulgur, caelum-core, forgekit, grand-studio, foundary, render-farm, asset-vault, all-overview]
sources:
  - resource: "../ARCHITECTURE.md"
    title: "Synapse 系统架构与跨文档对齐总纲 (SSOT)"
  - resource: "DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md"
    title: "Synapse v8.0 改进设计目标与北极星 (历史基线)"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
  - resource: "plan-synapse-ai-3d-asset-core-rearchitecture.md"
    title: "Synapse AI 3D 资产算法核转型与边界收敛改造计划 (PLAN-0239 v1.1)"
---

# Synapse `v9.0` 目标架构设计 (`v1.1` 复审硬化版)：面向电影与游戏的 AI 原生 3D 资产构建流水线算法核

> **文档定位**：本文件确立 `synapse` 从历史 `v8.1.3`（“3D CG ↔ 神经视频生成互操作巨石”）向 **`v9.0`（面向电影与游戏的 AI 原生 3D 资产构建流水线算法核）**演进的顶层设计纲领，承接并升级 [DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md](DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md)，配套改造实施计划见 [plan-synapse-ai-3d-asset-core-rearchitecture.md](plan-synapse-ai-3d-asset-core-rearchitecture.md)（跨仓主档见 `all-overview/docs/tasks/plan-0239-synapse-ai-3d-asset-core-rearchitecture.md` `PLAN-0239 v1.1`）。
>
> **设计复审硬化说明 (`v1.1` · `R239-F01..F08`)**：本版已完成跨 `synapse`、`aether`、`wgp`、`fulgur`、`forgekit`、`asset-forge`、`foundary`、`render-farm` 与 `all-overview`（含 `RFC 0144`、`Topic 04/08` 隔离边界与 `11/11` 跨仓契约脚本）的源码穿透复审，修正了初版中“误以为 `@aether//geo` 缺 C++20 布尔/烘焙核”、“未对齐 `RFC 0144` 代码建模”、“混淆 `Topic 04` 生产推理与 `Topic 08` 离线后训练”、“一刀切软光栅破坏纯 CPU 单测”及“软肩色调映射缺闭式方程”等 8 项隐患。

---

## 1. 战略使命重塑与五方生态边界

### 1.1 `synapse` 的新核心使命

> **`synapse`（Layer 2.5）的唯一核心目标是：面向电影、游戏等工业内容生产，构建基于前沿 AI 进展的 3D 资产构建流水线算法核心。**

1. **聚焦前沿 AI 原生 3D 资产范式（非传统手工 CG 流程）**：
   - 围绕生成式/前馈 3D 重建与原生部件生成、单目/多视角 AI 运动捕捉与文本动作生成、神经自动绑骨、LLM/VLM 大模型直接 3D 建模、神经去光照与写实数字人 PBR 重建、以及基于多模态大模型的 3D 质检、Test-Time Scaling 与离线 3D RLVR 后训练构建核心算法流水线。
2. **有机融合下层经典确定性核——零重复建设 C++20 / 纯 NumPy 经典轮子（`R239-F01`）**：
   - AI 模型输出的网格、贴图、骨骼轨迹天然伴随流形破损、非水密、尺度漂移、足底滑步或穿模；`synapse` 必须在流水线内编排调用下层 `aether` / `fulgur` / `caelum-core` 经典核；
   - **关键源码事实**：`@aether//geo` 已在 C++20 层完整实现了 `mesh_boolean.h`（Manifold 精确布尔）、`profile_sweep.h`（`revolve_profile` / `extrude_polygon_2d` / `bevel_creases`）、`convex_decomposer.h`、`lod_selector.h`、`mesh_baker.h`（`BakingCageSpec` + `use_mikktspace_tangents` 8K 烘焙）与 `mikktspace.h`。因此 `v9.0` **严禁在 `@aether//geo` 重复新建同类 C++ 几何类，也严禁在 `synapse` 保留平行的纯 NumPy 经典复写**，而是通过补齐 `aether_geo` / `aether_animation` Python/IPC 绑定实现单一真值源直连。
3. **交互工具彻底归位 `forgekit` 及其派生工坊**：
   - `synapse` 仅交付无状态算法 SDK、单次退出 `JobBundleWorker` CLI、受控薄推理侧车（`dervgen_serving`）与客观 3D 基准评测；
   - 全部交互式 3D 编辑工具、WebGPU 视口、QuickJS-NG `ForgeScript v2` / `ForgeSceneDSL` 交互沙箱（`RFC 0144`）、审阅面板、MCP 工具集与 Agent 空间会话控制、HITL `CommandIR` 审批流与工坊 BFF，一律归属 `forgekit` 及其派生工坊。

### 1.2 全生态五方职责切分矩阵

| 生态归属 | 架构层级 | 唯一核心定位 | 承载内容（实核源码边界） | 严禁越界放入的内容 |
| :--- | :---: | :--- | :--- | :--- |
| **`aether` / `fulgur` / `caelum-core`** | `L0` / `L1` / `L2` | **传统经典确定性算法与双轨渲染核** | `@aether//geo`（既有 `MeshBoolean`/`profile_sweep`/`ConvexDecomposer`/Quad 重拓扑/UV/LOD/`MeshBaker`+MikkTSpace）、`@aether//animation`（骨骼/IK/DQS/Motion Matching）、`@aether//color` & `metrics`（ACEScg/有界软肩/CIEDE2000/Chamfer/FLIP）、`@aether//asset_ir`（`SceneStageIR v3.0`）、`fulgur`（实时 PBR/AOV、Jolt/XPBD 物理、WebGPU WASM）、`caelum-core`（离线 GPU 路径追踪与 OpenPBR 真值） | 生成式 AI 权重、PyTorch 训练/推理、交互式 DCC UI；且 `caelum-core` 零物理求解器、严禁 `fulgur` 与 `caelum-core` 互相依赖 |
| **`wgp`** | `L0.5` | **描述场景、定位、镜头、世界设定、情节的中间语言库** | C++20 / `@dervgen/wgp-wasm` / Python / JSON Schema 确定性中间语言（IR/DSL）：**场景**（`SceneTopology`/`Zone`/`Portal`/`ModelAffordance`/`Assembly`）、**空间定位**（`SnapAnchor`/`StagingDiagram`/布局与走位约束）、**镜头**（机位/运镜/180° 轴线/`CueSheet`/`TakeSpec`）、**世界设定**（世界观本体/`Machinations` 经济/`StateLedger` 守恒账本）、**情节**（`MissionGraph`/`ActionStatechart`/`Sequencer`）；向下单向编译至 `SceneStageIR` | 具体 AI 模型权重、出站网络请求、重型 GPU 推理或交互式编辑器 UI |
| **`synapse`** | `L2.5` | **面向电影与游戏的 AI 原生 3D 资产构建流水线算法核** | 4 条 AI+经典混合 3D 资产流水线（AI 3D 重建与原生生成、AI 动捕/自动绑骨/数字人 PBR、LLM/VLM 视觉闭环直接建模、`D1` 生产级 3D 质检/`Best-of-N` + `D2` 隔离态离线 3D RLVR 后训练）、受控单卡薄推理侧车 `dervgen_serving`、无状态 `JobBundleWorker` 与 3D 评测基准 | 重复造纯 NumPy 经典几何/稠密 FEM/11 套业务软光栅、交互式工具/MCP 会话编排/桌面 UI、业务队列/Webhook/数据库 BFF、直连 `asset-vault` |
| **`forgekit` 及其上层工坊宿主** | `L2.5` / `L4` | **交互式 3D 工具与创作工作台** | `forgekit`（WebGPU 视口、Gizmo、NodeGraph、QuickJS-NG `ForgeScript v2` & `ForgeSceneDSL`、157 MCP 工具与 `<= 64` 活跃路由、`forgekit-spatial-agent`、`:8086` `forgekit-gateway`）；统一宿主 `grand-studio`（`:8091` Gateway/BFF，依 RFC 0152 整合原 `asset-forge` / `scene-forge` / `avatar-stage` / `film-studio` / `loreforge` 为 `packages/workshop-*` 并保留 `SceneGraph` 多部件导入）、`game-recon`、`kalpa` | 重型 PyTorch 运行时、大模型权重推理或本地训练循环 |
| **`foundary` / `render-farm` / `asset-vault`** | `L1` / `L2` / `L3` | **Go 云端算力、DAG 调度与资产 DAM 基础设施** | `foundary`（GPU 算力池、1024+ 作业排队、Webhook、隔离 `bpy`/`build123d` 代码转码容器）、`render-farm`（多阶段 DAG 编排与 `JobBundle` 派发）、`asset-vault`（OpenUSD/GLB/贴图 DAM 版本库、pgvector 检索与 Presigned URL） | Python 常驻业务微服务、算法模型细节或前端 3D 编辑内核 |

---

## 2. 硬化后的八条架构红线与精密工程契约

### 2.1 七条负向边界 (`NG-1` .. `NG-7`) + `Topic 04/08` 运行时防火墙

| 编号 | 负向边界红线 | 机械守卫手段 |
| :---: | :--- | :--- |
| **NG-1** | 严禁常驻 Python 业务服务、进程内任务队列、Webhook 回调或反向导入 `dervgen_serving`；`dervgen_serving` 保持 `--host/--service/--port 8080` CLI 兼容并退化为带单卡推理锁的无状态薄执行器 | `import_dag_guard.py` + `verify_cross_repo_contracts.py` (`NEG-227-05`) |
| **NG-2** | 严禁脱离上游契约另起炉灶：`FGPP` 锁定 `@aether//fgpp`，`StyleProfile` 锁定 `@aether//style`，`SceneStageIR`/`MeshIR` 锁定 `@aether//asset_ir`，**场景/定位/镜头/世界设定/情节与 `EXT_wgp_affordance` 语义锁定 `wgp`** | `wire_guard.py` + `verify_cross_repo_contracts.py` |
| **NG-3** | 严禁在生产路径保留纯 NumPy 经典几何循环、36³ 体素布尔、稠密 `(3N, 3N)` FEM、伪 MikkTSpace 或 11 套业务软光栅；统一绑定调用 `@aether` / `fulgur` / `caelum-core` | `architecture_hygiene_guard.py` + 双轨单测 |
| **NG-4** | 严禁直连 `asset-vault` / `render-farm` / `forgekit-gateway` REST API 或拉起 Node.js MCP 子进程；外部读写一律走 `JobBundle` / Presigned URL | AST 静态守卫 + `test_sandbox_security` |
| **NG-5** | 严禁在桌面客户端与工坊前端内嵌 PyTorch 或暴露无鉴权 `*` CORS 端点 | `dervgen_serving` 安全单测 + `forgekit` 边界测试 |
| **NG-6** | 严禁自对比、perturbed-GT 冒充预测、代数捏造指标、软光栅灰模送入神经判官、空指标得高分、或允许客户端覆写服务端安全/Fail-Closed 开关 | `NEG-239-*` 负向变异单测 + `Tier-S/C/G` 强分表 |
| **NG-7** | 严禁在 `synapse` 中承载交互式编辑工具、MCP Agent 会话状态机、HITL 审批 UI（仅留纯无状态 `to_tecton_command_group_ir()` 数据映射）或业务仪表盘；历史视频栈隔离于 `synapse.video_legacy`；**生产推理镜像（`Topic 04`）严禁导入 `synapse.{training,rl,rsi}`（`Topic 08`）** | `import_dag_guard.py` 域隔离 + 容器镜像导入审计 |

### 2.2 三项关键精密契约（闭环 `R239-F02 / F07 / F08`）

1. **与 `RFC 0144` 的三层大模型直接建模正交协同（`R239-F02`）**：
   - **Layer 0.5 `wgp`**：定义场景、定位（`SnapAnchor`/`StagingDiagram`）、镜头（`CueSheet`/`TakeSpec`）、世界设定（`Machinations`/`StateLedger`）、情节（`MissionGraph`/`ActionStatechart`）及部件插槽语义（`ModelAffordance`/`Assembly` → `EXT_wgp_affordance`）。
   - **Layer 2.5 `synapse`（流水线 C · AI 视觉闭环与后训练层）**：驱动多模态大模型（`Qwen4` / `DeepSeek-V4.1` / `Gemini`）生成原生 `.wgp`（`WGP-Geo`）或调度 `foundary` 隔离代码转码容器（`bpy`/`build123d`），调用 `@aether//geo` 编译、`fulgur` 真实 PBR 多视角渲染与 `OmniDiffEngine`/`Visual-JEV` 轮廓残差评估执行多轮自纠错，**强制输出保留父子层级与 `socket_*` 锚点的多节点 `.glb + SceneStageIR v3.0 + EXT_wgp_affordance`（绝不压扁为单网格）**。
   - **Layer 2.5/4 `forgekit` & `grand-studio`（`RFC 0144` 交互与沙箱层）**：负责浏览器端 QuickJS-NG WASM `ForgeScript v2`、`ForgeSceneDSL` 交互式编写预览、保留 `SceneGraph` 层级的资产/场景分流摄取（`workshop-asset` / `workshop-scene`）及 `<= 64` 活跃 MCP 工具路由。
2. **双模渲染契约：保护纯 CPU CI 同时根除“灰模喂神经判官”（`R239-F07`）**：
   - 删除散落在 `recon/`、`bench/`、`inspect/`、`morph/` 的 **11 套重复软光栅器**，仅保留唯一权威 `synapse.render_core.rasterizer` 专供 `ubuntu24` 无卡 `Tier-S`/`Tier-C` 几何剪影/深度单测；
   - 凡涉及 `DINOv2`、`LPIPS`、`CLIP`、`Visual-JEV`、`FaceJevCritic` 或 `Tier-G` 基准的感知与材质评估，**强制要求调用 `fulgur`（无头 PBR）或 `caelum-core`（离线光追）真实着色图像**，不可用时立即 Fail-Closed 返回 Exit `30`。
3. **严格有界 $[0, 1)$ 的 $C^1$ 有理双射软肩色调映射公式（`R239-F08`）**：
   - `v8.1` 的二次逆根软肩 $T(y) = t_{\text{knee}} + \frac{2v}{1 + \sqrt{1 + 4av}}$ 当 $y \to \infty$ 时发散至 $+\infty$（$t_{\text{knee}}=0.8, a=1.0$ 时 $T(1.04)=1.0, T(4.0) \approx 2.157$），导致下游 `[0, 1]` 显示空间裁剪丢失全部 $> 1.04$ 的 HDR 高光并破坏逆变换；
   - `v9.0` 统一与 `@aether//color` 锁步升级为**严格有界 $[0, 1)$ 的 $C^1$ 有理双射软肩**（拐点 $t_{\text{knee}} \in (0, 1)$，默认 $0.8$）：
     $$T_{\text{bounded}}(y) = \begin{cases}
     y, & 0 \le y \le t_{\text{knee}} \\
     1 - \dfrac{(1 - t_{\text{knee}})^2}{(1 - t_{\text{knee}}) + (y - t_{\text{knee}})}, & y > t_{\text{knee}}
     \end{cases}$$
     精确解析逆变换（定义域 $x \in [0, 1)$，零截断误差还原全部正域 HDR 线光）：
     $$T_{\text{bounded}}^{-1}(x) = \begin{cases}
     x, & 0 \le x \le t_{\text{knee}} \\
     t_{\text{knee}} + \dfrac{(1 - t_{\text{knee}})(x - t_{\text{knee}})}{1 - x}, & t_{\text{knee}} < x < 1
     \end{cases}$$
     满足 $T_{\text{bounded}}(t_{\text{knee}}) = t_{\text{knee}}$、左导数 $=$ 右导数 $= 1$（严格 $C^1$ 连续）、$\lim_{y \to +\infty} T_{\text{bounded}}(y) = 1^-$。

---

## 3. 四条 AI 原生 + 经典融合 3D 资产构建流水线（含 `D1/D2` 生产-科研隔离）

```mermaid
flowchart TB
    subgraph L0_L2["下层确定性经典核与中间语言底座"]
        WGP["wgp (L0.5 中间语言库)<br/>场景/空间定位/镜头/世界设定/情节 & EXT_wgp_affordance"]
        AET["@aether (L0 既有 C++20 经典核绑定)<br/>geo: MeshBoolean/profile_sweep/ConvexDecomposer/LOD/MeshBaker+MikkTSpace<br/>animation: 骨骼/零滑步 IK · color: 有界软肩 ACEScg · metrics"]
        FUL["fulgur (L1) & caelum-core (L2)<br/>无头 PBR 多视角 AOV · 稀疏 XPBD/Jolt 接触校验 · 离线光追真值"]
    end

    subgraph SYN_PROD["synapse 生产推理平面 (Topic 04 · 零 training/rl/rsi 导入)"]
        PA["流水线 A · AI 3D 重建与原生/部件生成<br/>SAM2.1/BiRefNet → TRELLIS.2-4B / Direct3D-V3 / Part3D / MapAnything<br/>→ MeshAnythingV2 / Marigold-IID → aether_geo 精修烘焙"]
        PB["流水线 B · AI 动捕、自动绑骨与数字人<br/>AllTracker / Kimodo / HY-Motion / UniRig / GNM-v3<br/>→ 神经人脸 PBR + aether_animation 零滑步 IK + fulgur 接触校验"]
        PC["流水线 C · LLM/VLM 视觉闭环直接 3D 建模 (协同 RFC 0144 / PLAN-0238)<br/>Qwen4 / DeepSeek-V4.1 / Gemini 生成原生 wgp/WGP-Geo<br/>→ aether_geo 精确布尔/倒角/扫掠 → fulgur PBR 渲染 → 轮廓残差迭代"]
        PD1["流水线 D1 · 生产级 AI 3D 质检与 Test-Time Scaling<br/>Tier-0 几何硬门禁 + fulgur 真 PBR 图 + 冻结 Visual-JEV + Best-of-N"]
    end

    subgraph SYN_TRAIN["synapse 离线后训练平面 (Topic 08 · 仅 [train] extra)"]
        PD2["流水线 D2 · 离线 3D RLVR / QLoRA / DPO 飞轮<br/>wgp_geo_reward GRPO · Visual-JEV QLoRA (ECE<=0.05) · CommandIR 3D DPO<br/>→ promotion_gate + SPDX 净室核签后单向导出冻结权重"]
    end

    PA & PB & PC --> AET
    PA & PB & PC --> FUL
    PC --> WGP
    PD1 --> AET
    PD1 --> FUL
    PD1 -.->|"Best-of-N 选优"| PA
    PD1 -.->|"Best-of-N 选优"| PC
    PD2 -.->|"单向发布冻结权重"| PD1
    PD2 -.->|"单向发布冻结适配器"| PC
```

### 3.1 流水线 A：AI 3D 重建与原生/部件资产生成
- **AI 核心**：`SAM 2.1` / `BiRefNet-V2`（显式标注 `DIS5K-TR` 溯源边界）抠像、真接线 Google Drive 已入库的 **`TRELLIS.2-4B`**（修复 `trellis2_worker.py` 实跑 v1 问题）、**`Direct3D-V3`**、**`Hi3DGen`**、**`Step1X-3D`**、原生部件级分件（`Part3D` / `PartCrafter` 统一 `DomainPack` 与 `Couture`）、**`MapAnything-Apache`** 多视角稠密重建、**`MeshAnythingV2`**（`VAST-AI`）与 **`Marigold-IID`** / `PBRFusion4` 本征材质分解。
- **调用的既有 `@aether//geo` 绑定**：流形修复、开放壳保护、Quad 重拓扑、`LSCM/ABF++` UV、`LOD0–LOD3`、`ConvexDecomposer` 碰撞体与 `MeshBaker`（`BakingCageSpec` + 真 MikkTSpace）。

### 3.2 流水线 B：AI 运动捕捉、文本动作生成、自动绑骨与数字人
- **AI 核心**：**`AllTracker`** 稠密追踪、世界系单目/多视角动捕（商业轨与 `Track-R` 非商 `WHAM`/`Multi-HMR`/`BUDDI` 严格物理隔离）、**`NVIDIA Kimodo (SOMA-30/77)`** 商用主力动作生成、**`tencent/HY-Motion-1.0`**（`NEG-HM01` 护栏）、真实 **`UniRig`** 神经自动绑骨、以及 **`Google GNM-v3`**（7-UDIM `Apache-2.0`）+ 神经人脸 PBR（将 `SYN-RFC-0079..0083` 中无真实神经权重的正弦波/启发式降级为 `experimental`）。
- **调用的既有下层绑定**：`aether_animation` 零滑步 IK（$< 0.3\text{ cm/s}$）与 `fulgur_py` 稀疏 XPBD/Jolt 接触防浮空/防穿模校验。

### 3.3 流水线 C：LLM/VLM 视觉闭环直接 3D 建模（原生 `wgp` + 协同 `RFC 0144` / `PLAN-0238`）
- **AI 核心**：`Qwen/Qwen4-35B-A3B-FP8`（`Apache-2.0`）、`DeepSeek-V4.1-Flash-1017`（`MIT`）及受控 `cloud_http` VLM（`Gemini` / `Qwen4-Max` 禁入训练）驱动声明式建模与轮廓残差多轮自纠错（保留 `DualEllipseRevolveCalibrator` 与 `OmniDiffEngine` 纯视觉几何感知核）。
- **原生接入 `wgp` 与 `@aether//geo`**：原生 `import wgp` 校验五维中间语言与 `EXT_wgp_affordance` 插槽，调用 `aether_geo` `MeshBoolean` / `profile_sweep`（零体素锯齿）编译多节点层级 `.glb + SceneStageIR v3.0`，经 `fulgur_py` 渲染多视角 PBR 图完成闭环。

### 3.4 流水线 D：`D1` 生产级 AI 3D 质检/Test-Time Scaling 与 `D2` 离线 3D 后训练飞轮
- **`D1`（`Topic 04` 生产推理平面）**：`@aether//geo` Tier-0 硬门禁 + `fulgur_py` 真 PBR 多视角图 + 冻结 `Visual-JEV` / `FaceJevCritic` + `judge_solver_hybrid` `Best-of-N` 采样择优（VLM 满分亦不可覆盖 Tier-0 硬门禁）。
- **`D2`（`Topic 08` 离线后训练平面，Batch 2 `DEFER-239-B2-01..03` 演进）**：在 `[train]` 隔离环境中运行 `wgp_geo_reward.py` 在线 GRPO/RLVR、`Visual-JEV` QLoRA 校准（`ECE <= 0.05`）与 `CommandIR` 3D DPO，通过 `promotion_gate` 与 SPDX 净室核签后单向发布冻结权重。

---

## 4. 新版黄金垂直切片（`3D-VS1` .. `3D-VS4`）与分批 `Tier-G` 签收门槛

| 切片编号 | 归属批次 | 端到端链路（AI + 下层经典核） | `L3` `Tier-G` 实卡签收硬门槛 |
| :---: | :---: | :--- | :--- |
| **`3D-VS1`** | **Batch 1 (`PR-239-11`)** | 单图/多视角 → `SAM2.1/BiRefNet` → `TRELLIS.2-4B` / `Direct3D-V3` / `MapAnything` + `Marigold-IID` → `aether_geo`（重拓扑/UV/LOD/CoACD/Cage 烘焙）→ `fulgur` & `caelum-core` 双渲染校验 | `ReconBench-v1` 实卡 `Tier-G` 归档（`mock_fallbacks_used=[]`）；移除 perturbed-GT 与 `cross_renderer_iou=1.0` 硬编码；`non_manifold_edges == 0`、`chamfer_mm <= 5.0`、真双渲染器对拍通过 |
| **`3D-VS2`** | **Batch 1 (`PR-239-11`)** | 视频/文本/人像 → `AllTracker` / `Kimodo` / `HY-Motion` / `GNM-v3` → `aether_animation` 零滑步 IK + `fulgur_py` 接触校验 → 7-UDIM/绑骨动画 `.glb` | `FaceTexBench-v2` GPU 轨 & `MotionBench` 实卡 `Tier-G` 归档；移除 8×8 假 `id_cosine_sim` 与 IK 幂等自测；`foot_sliding_cm <= 0.3`、Fitzpatrick `I–VI` 极差 `<= 2.5` |
| **`3D-VS3`** | **Batch 1 (`PR-239-11`)** | 文本/参考图 → `Qwen4-35B-A3B-FP8` / `DeepSeek-V4.1` 生成原生 `wgp` + `WGP-Geo` → `aether_geo` `MeshBoolean`/`profile_sweep` 编译多节点 `.glb` → `fulgur_py` PBR 渲染 → VLM 残差迭代 + `Best-of-N` | `WGP-RoundTrip-Bench v1` 24 例真 VLM 实跑 `Tier-G` 归档；100% 原生 `import wgp` 校验、零体素布尔、保留多节点层级与 `EXT_wgp_affordance`；冻结 `Visual-JEV` 真 PBR 零 Mock 评测与 `Best-of-N` 增益可复现 |
| **`3D-VS4`** | **Batch 2 (`DEFER-239-B2-01/02`)** | `Topic 08` 离线训练平面：`fulgur` 真 PBR 缺陷集 → `Visual-JEV` QLoRA 校准 + `wgp_geo_reward` 在线 GRPO/RLVR → `promotion_gate` 晋升 | 实训 `Visual-JEV` 盲测 `ECE <= 0.05`；`CompositeRewardModel` 空输入/NaN 零容忍拦截；RLVR 后训练模型在 24 例往返盲测集上单调超越基座 |

---

## 5. 配套实施路线

- **本仓文件级实施细案（`v1.1`）**：[plan-synapse-ai-3d-asset-core-rearchitecture.md](plan-synapse-ai-3d-asset-core-rearchitecture.md)
- **跨仓 9 仓 12 卡主计划（`all-overview` `v1.1`）**：`all-overview/docs/tasks/plan-0239-synapse-ai-3d-asset-core-rearchitecture.md`
- **协同候选模型与 Drive 同步计划**：[plan-pipeline-model-refresh-and-gdrive-sync.md](plan-pipeline-model-refresh-and-gdrive-sync.md)（`PLAN-0236`）

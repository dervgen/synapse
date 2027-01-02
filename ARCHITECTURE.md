---
type: Architecture
title: "synapse 架构设计文档 (Layer 2.5 · AI 原生 3D 资产构建流水线算法核)"
description: "DervGen Layer 2.5 合法 Python 保留域 AI 3D 资产构建流水线算法核 synapse 与 dervgen-serving 的统一四支柱架构文档，涵盖 28 子包 5-Tier DAG、46 推理服务、FGPP 线格式与防蒸馏硬锁。"
tags: [architecture, synapse, layer2.5, python, ai-3d, serving, fgpp, spdx]
status: active
last_revised: 2027-01-02
stale_after: 2027-07-02T00:00:00Z
related_repos: [synapse, all-overview, aether, wgp, fulgur, caelum-core, foundary, render-farm, asset-vault, grand-studio]
---

# `synapse` 架构设计文档（Layer 2.5 · AI 原生 3D 资产构建流水线算法核）

> **定位**：DervGen **Layer 2.5** 合法 Python 3.12 保留域（`synapse@9.2.2` + 单向推理伴生包 `dervgen-serving@1.1.2`），整合 AI 3D 重建/生成、AI 动捕/绑骨/皮肤 PBR、`WGP-Geo` 大模型建模与 `Visual-JEV` / 3D RLVR 飞轮，并严格调用 `aether`/`fulgur`/`caelum-core` 原生经典内核。
> **核心手册**：[`docs/core-handbook.md`](docs/core-handbook.md) · **专属 Review 技能**：[`.agents/skills/synapse-review/SKILL.md`](.agents/skills/synapse-review/SKILL.md)

---

## 1. 顶层设计 (Top-Level Design)

`synapse` 严守 **“纯算法与推理核、零常驻业务微服务、经典计算回归 C++20 原生内核、RFC 0039 资产解耦”** 边界：不建业务 DB/任务队列，不重造纯 Python 3D/物理引擎，不直连 `asset-vault` DB，严禁被桌面端（`grand-studio`/`kalpa`）直接 `import`；`dervgen-serving` 严格单向依赖 `synapse` 并受 Go `foundary (:8082)` 编排。

```text
Upstream Base : aether-py@1.0.5 (私有 PyPI · uv.lock) + fulgur/caelum-core 原生子进程桥 + wgp
                   │ (严禁纯 Python 3D/物理库 · 严禁退役 PyPI 包 · import synapse 零 GPU/网络 IO)
                   ▼
Layer 2.5     : synapse@9.2.2 (28 子包 · T0..T4 严格 5-Tier DAG · 43 无状态 Stage · 11 退出码)
                  ├── T0–T1 基础与契约 : render_core / fgpp(15-ch 34B/px) / bridge(coord_bridge) / io / style / metrics / models(SPDX)
                  ├── T2–T3 领域与飞轮 : recon / refine / mocap / physics / reverse / morph / rl / rsi / training
                  ├── T4 编排入口      : pipeline (43 无状态 Stage) / viewer / cli
                  └── python/dervgen_serving (单向伴生) : 46 推理服务 (46:46 锁步 foundary) + VRAMBudgetManager
                   │ (预签名 URL / JobBundle)
                   ▼
Orchestrators : foundary (:8082) / render-farm (:8084) -> asset-vault (:8083)
```

---

## 2. 核心概念 (Core Concepts)

| 核心概念 | 权威载体 | 全局统一语义与边界 |
|---|---|---|
| **28 子包 5-Tier DAG & 43 无状态 Stage** | `python/synapse/` · `import_dag_guard.py` | 4 大混合管线（AI 3D 重建+`@aether//geo`、AI 动捕+`@aether//animation`/`fulgur::dynamics`、`WGP-Geo`、`Visual-JEV`/RLVR）。 |
| **`dervgen-serving` 46 服务锁步** | `python/dervgen_serving/` | 由 `foundary` 在 `127.0.0.1:8080` 控制，与 `foundary/internal/service/serving_recipes.go` 46:46 精确锁步 + 91% 显存上限。 |
| **FGPP 15-ch 线格式与 `coord_bridge`** | `fgpp/` · `bridge/` · `wire_guard.py` | FGPP v1.0 15 通道 EXR（34 B/px）对齐 `aether/fgpp/fgpp_types.h`；坐标变换全量委托 `aether.coord.with_coord_system`。 |
| **SPDX 与 RFC 0146 防蒸馏硬锁** | `synapse.models.spdx` · `SceneLayerNb3Bridge` | 46 适配器全声明 `commercial_allowed`；`training_allowed=false` 资产进入 4 条训练摄取管线一律返退出码 **`42`**。 |

---

## 3. 核心模块 (Core Modules)

| 目录 / 模块 | 核心职责 |
|---|---|
| **`python/synapse/` (T0–T4 28 子包)** | 核心桥接、FGPP、43 无状态生产 Stage、3DGS/COLMAP、动捕、逆向提取、Visual-JEV 与 RLVR 训练。 |
| **`python/dervgen_serving/`** | 46 个规范单 GPU 推理 Sidecar、`VRAMBudgetManager` 与服务鉴权守卫。 |
| **`tools/` & `tests/`** | `import_dag_guard.py`、`architecture_hygiene_guard.py`、`wire_guard.py`、`verify_cross_repo_contracts.py` 与 `test_python_native_boundary.py`。 |

---

## 4. 关键约定与工程红线 (Conventions & Invariants)

1. **原生内核边界与懒导入**：禁引 `pyrender`/`moderngl`/`pybullet`/`pythreejs` 与退役 PyPI 包；`pyproject.toml` 禁 `file://`；基础依赖仅 `numpy`/`pydantic`/`jsonschema`；`SYNAPSE-ONLY` CPU 参考光栅仅限 `Tier-S/C` 单测，禁入 `DINOv2`/`LPIPS`/`Visual-JEV`/`Tier-G`；非回环 `--host` 缺 `DERVGEN_SERVING_AUTH_TOKEN` Fail-Closed；禁客户端覆写 `strict_real_3d`/`allow_mock`。
2. **3DGS 实球谐与 COLMAP 坐标约定**：`evaluate_real_sh_basis_l3` 无 Condon-Shortley `(-1)^m` 相位；`GaussianSplatCloud`/`_spz_v2.py` 四元数为 `(w,x,y,z)` 而 `RelightableGaussianSplatIR` 线格式为 `(x,y,z,w)`；`CameraExtrinsics.transform` 存 OpenCV `w2c (+Z 前)`，USD 打包取逆 `c2w`。
3. **11 确定性退出码与 Colab `cp312`/VRAM 硬门槛**：锁定 `0/10/20/30/40/42/43/50/60/61/62`；Colab 必建 `/content/venv312` 匹配预编 `cp312` `.so` 且退出清 `0600` rclone 与验 `SESS == 0`；`TRELLIS2_MIN_VRAM_GB = 18.0` 拒收 T4；`TripoSG` 必传 `use_flash_decoder=False` 防 NaN。
4. **门禁与 Review 入口**：提交前必跑 `just pre-pr`（`ruff` + `mypy --strict`）、`just py-test tests/ -q`、`just verify-cross-repo`、`just serving-parity`；详见 [`docs/core-handbook.md`](docs/core-handbook.md) 与 [`.agents/skills/synapse-review/SKILL.md`](.agents/skills/synapse-review/SKILL.md)。

---

## 5. 既有深度架构参考（保留附录）

- **文档状态**: `Approved Architecture Baseline (v9.0.2 — PLAN-0239 AI 3D Asset Core + Wave R Real Cross-Repo Integration, RFC 0145 46-Service & RFC 0146 NB3/Anti-Distillation Sealed)`
- **操作模型标识**: `[opus4.6]` / `[gemini4-hydrogen]` / `[gemini4-neon]` / `[gpt-5.2]`
- **权威范围**:
  - `synapse` 仓库整体目标、系统分层架构、代码基线命名与跨仓定界；
  - 整合并替代已归档的历史审计 `docs/archive/audits/AUDIT_AND_ARCHITECTURE.md` 与 `docs/archive/audits/DESIGN_REVIEW_AND_ALIGNMENT.md`，作为 Layer 2.5 唯一的架构与设计权威事实源（SSOT）；
  - 关联线格式与跨仓协议详见 [docs/WIRE_CONTRACTS.md](docs/WIRE_CONTRACTS.md)；
  - 关联主实施计划与全域规划索引详见 [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) 与 [docs/plans-and-audits-index.md](docs/plans-and-audits-index.md)；
  - 历史阶段计划与审计详见 [docs/archive/](docs/archive/README.md)。

---

### 1. 核心定位与生态边界

#### 1.1 仓库定位（Layer 2.5 AI 原生 3D 资产构建流水线算法核 · `v9.0.2` 基线）
> **`synapse` 是 DervGen 生态 Layer 2.5 的“面向电影与游戏生产的 AI 原生 3D 资产构建流水线算法核心（Python 算法 SDK、无状态 `JobBundleWorker` 执行核、受控单卡 GPU 推理侧车与 3D 资产评测基准）”。**

> [!IMPORTANT]
> **战略定位校准 (`2026-12-13` · `PLAN-0239` / [design-synapse-v9-ai-3d-asset-core.md](docs/design-synapse-v9-ai-3d-asset-core.md))**：
> - **`synapse` 核心目的**：构建面向电影、游戏等工业生产的 3D 资产，聚焦**基于最新 AI 进展的 3D 资产流水线算法核心**（AI 3D 模型重建与原生生成、AI 运动捕捉/文本动作生成/自动绑骨、LLM/VLM 大模型直接 3D 建模、神经去光照与写实数字人 PBR、AI 3D 质检 `Visual-JEV` / Test-Time Scaling 与 3D RLVR 后训练），**并在流水线内按需综合调用下层经典确定性算法与渲染核**；
> - **生态五方硬边界**：
>   1. **传统经典确定性算法与双轨渲染核 → `aether` / `fulgur` / `caelum-core`**：经典几何/流形/精确布尔/重拓扑/UV/LOD/CoACD/烘焙、骨骼/IK/Motion Matching、物理仿真（Jolt/VBD-XPBD）、ACEScg 色彩与实时/离线渲染核全部归属下层，严禁在 `synapse` 内重复造经典轮子；
>   2. **场景/空间定位/镜头/世界设定/情节中间语言库 → `wgp` (Layer 0.5)**：作为全生态统一语义中间语言库，向下编译为 `SceneStageIR`，并作为 `synapse` 大模型直接建模（`WGP-Geo`）的原生语义基底；
>   3. **交互式 3D 工具与创作工作台 → `forgekit` 及其上层工坊宿主**（`grand-studio` [已依 RFC 0152 整合原 `asset-forge` / `scene-forge` / `avatar-stage` / `film-studio` / `loreforge` 为 `packages/workshop-*`] / `game-recon` / `kalpa`）：全部视口、交互编辑、审阅面板、MCP 工具与 Agent 会话编排、HITL `CommandIR` 录制审批与工坊 BFF 均归属工坊工具层；
>   4. **云端算力、DAG 调度与资产 DAM → Go `foundary` / `render-farm` / `asset-vault`**；
>   5. **历史 CG↔神经视频生成互操作栈**：已通过 `synapse.video_legacy` 隔离命名空间对外收口，不再作为 `synapse` 主定位。

在生态中，`synapse` 以四种严格形态被调用：
1. **Python 算法库 (`import synapse`)**：提供 AI 3D 重建与原生生成、AI 动捕与自动绑骨、LLM/VLM 大模型直接建模、写实人脸/数字人神经 PBR 与 AI 3D 质检等纯算法流水线 API，并在关键环节调用 `@aether` / `fulgur` / `caelum-core` 经典核与 `wgp` 中间语言；
2. **无状态作业执行 CLI (`synapse worker run --bundle ...`)**：由 `render-farm`（Go）下发自洽 `JobBundle` 闭包启动单次容器进程，执行 3D 资产构建、质检或后训练阶段计算并退出；遵循确定性退出状态码（`0 / 10 / 20 / 30 / 40 / 42 / 43 / 50 / 60 / 61 / 62`）；
3. **离线 3D 评测 CLI (`synapse-bench ...`)**：在 `ubuntu24` 或 GPU 节点上执行 `ReconBench-v1`、`FaceTexBench-v2`、`MotionBench`、`WGP-RoundTrip-Bench` 及历史往返评测，输出纯 JSON 与自包含 HTML 诊断报告；
4. **受控单卡 GPU 容器推理侧车 (`python/dervgen_serving/`, `v1.1.2` · `RFC 0093/0099/0116`)**：受控于 Go `foundary` 的单卡 GPU 推理适配侧车（容器内回环 `127.0.0.1:8080`，非宿主机常驻服务端口；Bearer 鉴权 + CORS 白名单 + 服务端权威 `strict_real_3d=True` Fail-Closed + `VRAMBudgetManager` LRU），严禁承担有状态业务 BFF/数据库/队列，且单向依赖 `synapse`。

#### 1.2 跨仓协同拓扑与职责切分

```mermaid
flowchart TD
    subgraph L4_L3 ["Layer 4 & 3: 交互式 DCC 派生工坊与资产中枢 (TypeScript / Go)"]
        GS["grand-studio (packages/workshop-{asset,scene,avatar,film,lore}) / kalpa<br/>交互工具 / WebGPU 视口 / MCP 会话 / HITL 审阅 / 资产精修"]
        FG["forgekit (Layer 2.5 交互工具底座 + :8086 Go 网关)<br/>151 shipped / 161 manifest MCP 工具 · Gizmo · 雕刻会话池 · Agent 空间会话编排"]
        AV["asset-vault (Go :8083)<br/>OpenUSD/GLB 资产库 / pgvector 检索 / 训练样本归档"]
    end

    subgraph L25_Interop ["Layer 2.5: AI 原生 3D 资产构建流水线算法核 (Python SDK / Worker / Thin Serving)"]
        SYN["★ synapse (AI 3D Asset Pipeline Core & dervgen_serving)<br/>流水线 A: AI 3D 重建与原生生成 (TRELLIS.2/Direct3D/Part3D/神经 PBR)<br/>流水线 B: AI 动捕/自动绑骨/数字人 (AllTracker/Kimodo/UniRig/GNM-v3)<br/>流水线 C: LLM/VLM 大模型直接 3D 建模 (WGP-Geo + Qwen4/DeepSeek)<br/>流水线 D: AI 3D 质检 (Visual-JEV) / Best-of-N / 3D RLVR 后训练"]
    end

    subgraph L2_Compute ["Layer 2: 离线经典光追核与分布式计算调度"]
        RF["render-farm (Go :8084)<br/>多阶段 DAG 编排与 JobBundle 派发"]
        CC["caelum-core (C++20/CUDA)<br/>传统经典离线路径追踪 & OpenPBR 真值渲染"]
    end

    subgraph L1_Engine ["Layer 1: 实时经典渲染/物理运行时与算力平台"]
        FUL["fulgur (C++20)<br/>传统经典实时 PBR/AOV 渲染 · Jolt/XPBD 物理 · 骨骼动画"]
        FD["foundary (Go :8082)<br/>GPU 算力池 / 队列 / Webhook / 容器调度"]
    end

    subgraph L05_L0 ["Layer 0.5 & 0: 语义中间语言库与传统经典确定性算法底座"]
        WGP["wgp (Layer 0.5 中间语言库)<br/>描述场景 / 空间定位 / 镜头 / 世界设定 / 情节"]
        GEO["@aether (Layer 0 经典确定性算法与契约 SSOT)<br/>//geo 流形/布尔/重拓扑/UV/LOD/烘焙 · //animation IK · //color ACEScg · //fgpp · //style · //asset_ir"]
    end

    GS --> FG
    GS -->|"提交 JobBundle"| RF
    RF -->|"容器单步调度"| FD
    FD -->|"运行无状态容器 / Serving"| SYN
    SYN -->|"消费语义中间语言"| WGP
    SYN -->|"委托经典几何/IK/色彩/度量"| GEO
    SYN -->|"实时 PBR/AOV 渲染与物理校验"| FUL
    SYN -->|"离线光追真值校验"| CC
    FUL -.-> GEO
    CC -.-> GEO
    WGP -.-> GEO
    GS -->|"归档 OpenUSD/GLB & CommandIR"| AV
```

---

### 2. 五条绝对负向边界（Non-Goals & Hard Redlines）

| 编号 | 严禁越界行为 | 正确归属仓库 | 违反的生态铁律 |
| :---: | :--- | :--- | :--- |
| **NG-1** | ❌ **严禁将 `synapse` 写成常驻 HTTP/gRPC 业务微服务或分布式任务队列** | `render-farm` (Go) / `foundary` (Go) | **`R-GO-01` / `R-OPS-04`（服务端零 Python 规范）** |
| **NG-2** | ❌ **严禁在 `synapse` 中另起炉灶重新定义 FGPP 线格式字段或脱离 `@aether//fgpp` 演进** | `@aether//fgpp` (`fgpp_types.h`) 为唯一跨语言 Wire SSOT | **`rfc-design-governance` §5.1**（跨语言契约收敛至 Layer 0 `aether`） |
| **NG-3** | ❌ **严禁在生产管线手写低效几何循环**；核心拓扑、流形闭合与网格 IO 已全面收口至 Layer 0 **`@aether//geo` / `@aether//math`**（由 `synapse.bridge.aether_bridge` 零拷贝绑定 `aether_geo` 与 `aether_metrics`）并保留 `synapse.recon.geometry` 纯 Python 参考 Oracle；重型四边面重拓扑由 `synapse.recon` 或 `@aether//tools:aether_geo_worker` 委托处理 | `@aether//geo` (`aether_geo`) + `synapse.recon` | **零外部强依赖与跨仓能力复用铁律** |
| **NG-4** | ❌ **严禁在 `synapse` 内直连 `asset-vault` 数据库/API 或硬编码存储凭证** | 通过 `JobBundle` 传入本地挂载路径或 Presigned URLs | **RFC 0039**（资产/算力解耦与自洽作业闭包） |
| **NG-5** | ❌ **严禁在桌面客户端（`grand-studio` / `kalpa`；含已归档 `scene-forge` / `asset-forge`）内直接 `import synapse` 拉起 PyTorch** | 客户端仅组装 JSON `JobBundle` 发往远端 `render-farm` | **RFC 0044 §3.1**（桌面端零重型 Python 依赖） |
| **NG-6** | ❌ **严禁自对比、代数捏造指标、跨子系统拼分排行或允许客户端覆写服务端安全/Fail-Closed 开关** | 严格分表 `Tier-S/C/G`，服务端策略唯一权威 | **`R-GOV-03`（零静默假绿与反自证）** |
| **NG-7** | ❌ **严禁在 `synapse` 内重复编写传统经典几何/FEM/光栅引擎，或承载交互式 3D 编辑工具/MCP 会话编排/UI 仪表盘** | 经典算法归 `aether`/`fulgur`/`caelum-core`；中间语言归 `wgp`；交互工具与 MCP 会话归 `forgekit` 及其派生工坊 | **`PLAN-0239`（AI 3D 资产算法核单责边界）** |

> [!NOTE]
> **NG-1 落地执行**：`synapse.viewer` 模块为纯静态自包含 HTML 报告导出器（`export_static_html`），零常驻服务进程；同仓独立子包 `python/dervgen_serving/`（`v1.1.2`，`RFC 0093 / 0099 / 0116 / 0128 / 0145`，**46 项 Serving 服务**）仅作受控于 Go `foundary` 的单卡 GPU 推理侧车（容器内回环 `127.0.0.1:8080`，非宿主机常驻服务端口；无数据库与业务编排，单向依赖 `synapse`）。
>
> **v8.0 北极星目标与诚信分级 (`DG-1..DG-6` / `R-GOV-03`)**：所有评测基线强制标注 `provenance_tier ∈ {"Tier-S", "Tier-C", "Tier-G"}`（禁止将合成/CPU 代理结果写入 `Tier-G`），能力就绪度按 `L0–L3` 诚实分级（当前仓库基线为 `v9.0.2`，`PLAN-M104-M108` / `v9.1` 草案推进中；历史 `v8.0` 垂直切片 `VS-1..VS-4` 达成 `L2` CPU + 6/6 核心跨仓函数签收，见 [v8_l3_signoff_report.json](data/manifests/v8_l3_signoff_report.json)，现行 `scripts/verify_cross_repo_contracts.py` 已扩展为 **11 项子检查（6 个核心函数 + 5 个扩展检查，即 11/11 实仓契约验证）**；`Tier-G` 云端 Colab L4/A100 GPU 任务见 [gpu_tier_g_execution_status.json](data/manifests/gpu_tier_g_execution_status.json)），由 `tools/architecture_hygiene_guard.py`、`scripts/verify_cross_repo_contracts.py` 与 `scripts/verify_v8_vertical_slices.py` 自动化守门。

---

### 3. 全仓唯一事实源（Canonical SSOT Contracts）

#### 3.1 权威模块目录树（Canonical Module Tree）

```text
synapse/
├── AGENTS.md / CLAUDE.md                # Agent 行为铁律与云端测试规范
├── ARCHITECTURE.md                      # 全系统权威架构与设计总纲 (Layer 2.5 SSOT)
├── README.md                            # 仓库总览与导航
├── pyproject.toml                       # 依赖分层: core / image / mesh / metrics / gpu / train / invrender / physics / traceboard / dev
├── schemas/                             # 10 个 JSON Schema 契约（FGPP, Bundle, JobBundle, Inspection v2.1.0, LoRA, Refine, StyleProfile v2.1.0, AssetReconSpec, ReverseOutline v1, TerrainIR v1）
├── tools/
│   ├── avatar_assets/                   # 研究资产 Git 隔离校验与 WGP 舞台同步工装 (check_git_isolation fail-closed)
│   ├── forge_assets/                    # 占位 GLB 生成 (--output-dir, synapse.io.glb) 与 AI 网格校验工装
│   ├── wire_guard.py                    # 从 @aether//fgpp (fgpp_types.h) & @aether//style 校验跨语言契约（拆分 _wire_guard_horizons / _wire_guard_schemas / _cross_repo_ext_checks）
│   ├── import_dag_guard.py              # 5-Tier 架构导入分层守护器 (含 dervgen_serving 单向约束与 PLAN-0239 红线)
│   ├── architecture_hygiene_guard.py    # AST 安全守卫、SPDX 单源守卫、LOC 熵增棘轮 (loc_entropy_ratchet.json) 与基线 Tier-S/C/G 诚信守卫
│   ├── sync_ruff_ssot.py                # 同步并校验 @rules_dervgen_env//config/ruff.toml SSOT
│   └── (data-inspector/ 已于 PR-M96-01 彻底清理移除，见 docs/archive/RETIREMENT-DATA-INSPECTOR.md)
├── python/dervgen_serving/              # [独立子包 v1.1.2] 受控于 Go foundary 的 GPU 推理侧车 (46 项 Serving 服务，单向依赖 synapse)
├── ../aether/                           # [Layer 0 跨仓原生核] `aether_geo` / `aether_metrics` / `@aether//fgpp` / `@aether//render_math` / `@aether//io`
├── python/synapse/
│   ├── py.typed                         # PEP 561 强类型标记
│   ├── errors.py                        # SynapseError 异常族、退出码 (0/10/20/30/40/42/43/50/60/61/62)、agent_fix_hint
│   ├── telemetry.py                     # W3C traceparent/tracestate 解析与 MemoryForecaster 显存预检
│   ├── observability.py                 # [Tier 0] Traceboard 可选集成薄封装 (init/probe/stage/shutdown)
│   ├── render_core/                     # [Tier 0] 无状态底层纯 CPU 软光栅化、相机投影、网格与基础几何原语
│   │   ├── rasterizer.py                # 纯 NumPy 向量化光栅化主路径 (entity_hash, 深度/法线/光流)
│   │   ├── camera.py                    # CameraParams、轨迹生成 (6 类轨迹，无奇异点)
│   │   ├── mesh.py                      # 统一 MeshData 数据结构与 load_obj 解析器
│   │   ├── procedural.py                # 基础几何体 + Humanoid-53 (>=1500 顶点) 铰接代理白模
│   │   ├── conditions.py                # 11 维正交渲染条件因子
│   │   ├── morphology.py                # 欧氏距离变换 (EDT)、膨胀/腐蚀
│   │   ├── pyramid.py                   # 拉普拉斯/高斯金字塔无损分解与重构
│   │   └── backend.py                   # VgBackend 与 MockVgBackend 抽象
│   ├── fgpp/                            # [Tier 0] @aether//fgpp Python 官方镜像 SDK
│   │   ├── schema.py                    # 15 标量通道规格、34B/px、Log-Depth、Coarseness Floor、Anchor
│   │   ├── frame.py                     # CameraParams (行列主序无损互转)、FGPPFrame、FGPPSequence
│   │   ├── io.py                        # OpenEXR 2.0 异构通道读写、消毒器、Cryptomatte Nearest 缩放
│   │   └── torch_bridge.py              # NumPy <-> PyTorch DLPack 零拷贝桥接
│   ├── bridge/                          # [Tier 0] 跨仓原生桥接层（@aether/fulgur/caelum）与 foundary 容器传输
│   │   ├── aether_bridge.py             # 直连 aether_metrics / aether_geo / aether_animation / aether_compress
│   │   ├── caelum_bridge.py             # 可选桥接 caelum-core MC 诊断、OCIO 与 FGPPBatchSession
│   │   ├── fulgur_bridge.py             # 桥接 fulgur 无头 AOV/R32_UINT 回读、FGPP 导出与 3DGS SSBO（拒 Backend.NULL）
│   │   ├── backend.py                   # Tier-0 后端接口与注册表（统一委派 SynapseReconBackend 与白模门禁）
│   │   ├── foundary_client.py           # 调用 foundary (TRELLIS/Hunyuan3D/SAM2/GVHMR/Visual-Jev) 客户端
│   │   └── hitl.py                      # RFC 0020 CommandIRRecord 与 15 分钟 (900s) 熔断状态机
│   ├── io/                              # [Tier 1] 公共 I/O 基础层 (GLB/OBJ/SHA256/Video 加载 SSOT)
│   ├── style/                           # [Tier 1] 风格提取、C1 二次双射软肩 ACEScg 与 RFC 0043 映射
│   │   ├── aces_color.py                # sRGB <-> ACEScg 变换、C1 二次双射软肩 T(y)/T⁻¹(x)、CIEDE2000
│   │   ├── descriptor.py                # StyleDescriptor 强类型数据模型
│   │   ├── extractor.py                 # histogram_optical & fgpp_intrinsic 球谐主光提取
│   │   └── profile_mapper.py            # 导出 @aether//style StyleProfile v2.1.0 (YAML/JSON)
│   ├── metrics/                         # [Tier 1] 四维 16+ 项评测指标与三级门禁档位
│   │   ├── profiles.py                  # 三级门禁阈值定义 (track_b_video / track_a_asset / rsi_promotion)
│   │   ├── temporal.py                  # temporal_warp_error, flicker_score, fvd
│   │   ├── fgpp_fidelity.py             # depth_rmse, normal_angular_error_deg, flow_endpoint_error_px, silhouette_iou
│   │   ├── roundtrip.py                 # chamfer_mm, f_score_1mm, volume_breathing_pct, foot_sliding_cm, bone_drift
│   │   └── style_consistency.py         # ciede2000, light_dir_error_deg, tone_curve_rmse, histogram_intersection
│   ├── models/                          # [Tier 1] 资产加载、spdx.py 商用防火墙与同级 .meta.json 防蒸馏自动发现 (ExitCode 42)、Studio/ARKit52/Wearable 档案 SSOT (`profiles.py`)
│   ├── adapters/                        # [Tier 2] 双轨视频生成适配、运行时 Multi-LoRA 与 RFC 0146 3D 场景层 NB3 双向桥接
│   │   ├── base.py                      # VideoModelAdapter 抽象基类、VideoResult、注册表
│   │   ├── mock.py                      # 零 GPU 确定性合成器 + 可控缺陷注入器 (DefectInjectionConfig)
│   │   ├── scheduler.py                 # W=97/S=64/Δ=33 因果滑窗(含3帧暖启动)、Sigmoid 退火、突变重锚定
│   │   ├── wan.py                       # Tier-1 白盒: Wan 2.1 + ControlNeXt + 软光流偏置 + MultiLoRA 挂载
│   │   ├── cloud.py                     # Tier-2 黑盒: Seedance 2.5 / Kling 1.5 / Veo 锚定帧降级适配
│   │   ├── scene_layer_nb3_bridge.py    # [RFC 0146] SceneLayerNb3Bridge 3D 场景层 ↔ NB3 桥接 (decal/uv_bake, ExitCode 42/43, >127 掩膜, .meta.json 侧车)
│   │   ├── _nb3_image_ops.py            # [RFC 0146] 对称 EXIF 归一化、Lanczos-3 4K 重采样与 NB3 标准宽高比量化
│   │   └── lora/                        # 运行时 LoRA 加载与隔离 (Manifest, Manager, Patcher)
│   ├── composite/                       # [Tier 2] 3D+SAM2 局部手术刀合成
│   │   ├── detector.py                  # 闪烁、轮廓漂移、浮空穿地自动异常区域检测
│   │   ├── mask.py                      # M_3D ∪ M_SAM2 联合掩膜 + 光流自适应膨胀算子
│   │   └── blend.py                     # 16px 环带 CIE LAB 直方图匹配、时域泊松融合、Cryptomatte 引导光学合成
│   ├── mocap/                           # [Tier 2] [PR-M95-02] 动捕提取、足底零滑步 IK、重定向、BVH/HY-Motion 与 GLB 动画注入
│   │   ├── motion_extract.py / multi_person.py / combat_tracking.py / aquatic_mocap_distill.py
│   │   ├── kinematics.py / retargeting.py / bvh_loader.py / glb_anim_injector.py / human_motion_fusion.py
│   │   ├── mocap_library.py / open_motion_datasets.py / hymotion_codec.py / hymotion_client.py
│   │   └── types.py / rig_spec.py / flow_ingest.py / tactile_solver.py
│   ├── recon/                           # [Tier 2] [RFC 0060/0062/0072/0074/0077/0078/0116] Video-to-3D、蓝图生长、WGP-Geo 确定性建模与闭环
│   │   ├── blueprint/                   # [SYN-RFC-0077] Nano Banana 3 512 层切片 SDF 生长、4 色布线投影与 4 大连接器组装
│   │   ├── wgp_geo/                     # [SYN-RFC-0078] WGP-Geo v1.0 确定性几何编译器、contour_snap 与 inverse_decomposer 逆向闭环
│   │   ├── geometry/                    # 2-流形/水密闭合/简并面/自相交 Python Oracle (双轨真值基准)
│   │   ├── domains/                     # 公共骨架 + 品类特化 DomainPack (hair_groom/apparel/footwear/jewelry/face_pbr/generic_rigid)
│   │   ├── face_tex/                    # [SYN-RFC-0072] FaceTexRecon-v1 写实人脸 OpenPBR 贴图重建管线
│   │   ├── compositional_scene/         # [RFC 0145] 多物体日常组合场景与铰接轴重建
│   │   ├── skin_detail/ & muscle_detail/ & gravity_dermal/  # [SYN-RFC-0079..0083] 皮肤微皱纹、肌肉软组织、无重力静止态与妆容解耦
│   │   ├── multiview.py                 # MultiViewInitializer (轮廓刻蚀/TSDF 初始化)
│   │   ├── delight.py                   # Retinex & 球谐本征去光照
│   │   ├── tracking.py                  # 4D 稠密点追踪与 6-DoF 相机位姿轨迹求解
│   │   ├── interaction_solver.py / viseme_performance.py / composable_human.py / trellis2.py
│   │   ├── pipeline.py                  # ReconPipeline 端到端逆向反演串联器
│   │   └── loop/                        # 可微逆向与主动协同闭环 (Mitsuba 3 + AnalyticUV)
│   ├── couture/                         # [Tier 2] [SYN-RFC-0073 / RFC 0120] 部件感知高定服饰/鞋履/珠宝英雄资产合成 (`synth.py`) 与 Couture-Bench `G-CHS-01..06` (`bench.py`)
│   ├── morph/                           # [Tier 3] [RFC 0124 / PLAN-0192] OmniMorph-Forge 多模态参考形态迁移、双椭圆标定、5D 归因与 46 用例基准
│   │   ├── schemas.py                   # MorphTargetSpec, OmniDiffReport, DualLevelFreezeSpec 与退出码 0/10/20/30/40/50
│   │   ├── sanitizer.py                 # ReferenceSanitizer, 双轨 SPDX 检查, 双层冻结编译与冲突仲裁
│   │   ├── revolve_calibrator.py        # DualEllipseRevolveCalibrator (旋转对称截面偏心/倾角校正与 5 地标)
│   │   ├── diff_engine.py               # OmniDiffEngine (轮廓 Chamfer / 径向轮廓 RMSE / 拓扑切换提示)
│   │   ├── attribution.py               # 5 维空域归因 (UV Albedo / 7 区遮挡 / 3D 比例 / 姿态分层 / 冻结域静默)
│   │   ├── controller.py                # OmniMorphController (5 路由 M1-A..D/M2 状态机与 15m/8轮熔断)
│   │   ├── benchmarks.py                # Slice-0 双先导切片 (S0-1..6) 与 46 用例黄金基准 (Glassware/Face/Character)
│   │   └── cli.py                       # `synapse morph` CLI 子命令与 JSON 契约分发
│   ├── orchestration/                   # [Tier 1] [RFC 0116] 云端 HTTP 与 Foundary GPU 商业合规路由编排 (`provider_router.py`)
│   ├── refine/                          # [Tier 2] [RFC 0061] 局部解剖修正与多模型手术刀融合
│   │   ├── types.py                     # RefinementROI (crop_acescg), FusionMethod, RefinementResult
│   │   ├── roi_tracker.py               # Kalman 平滑 BBox + 2x3 仿射矩阵 M / M⁻¹
│   │   ├── tiled_executor.py            # 512x512 Tile Bypass 调度器
│   │   ├── hand.py / face.py            # FGPP 手部先验/MANO + CanonicalAnchorGallery 面部身份保持
│   │   ├── fusion.py                    # MultiModelRefineFusion (频域金字塔/级联/潜切换/置信度/泊松)
│   │   ├── stitcher.py                  # ACEScg 手术刀缝合 (M⁻¹ + LAB 环匹配 + 光流 Warp EMA)
│   │   └── pipeline.py                  # LocalRefinementPipeline 总控编排器
│   ├── inspect/                         # [Tier 2] 3D 智能质检、Visual Jev 判别与 RL 飞轮样本导出
│   │   ├── geometry_gate.py             # Tier 0 确定性几何硬防线门禁 (双轨 C++/Python validate_mesh_geometry)
│   │   ├── auto_fix.py                  # L1 网格确定性自愈修复 (`default_mesh_auto_fix`)
│   │   ├── schemas.py                   # CameraPose, DefectAnnotation3D, InspectionReport, GeometricValidationResult
│   │   ├── align.py                     # Fibonacci 球面 DINOv2 粗检索 + 6DoF 精配准
│   │   ├── macro.py                     # 多通道残差热力图定位 + 虚拟微距相机 3D 反投解算
│   │   ├── jev_critic.py                # Visual Jev 共享视觉上下文批量质检与校准 Logits 置信度提取
│   │   └── flywheel_exporter.py         # 对接 RFC 0020/0021 导出 IntentGroup / PRM / Undo-DPO JSONL
│   ├── audio_physio/                    # [Tier 2] [SYN-RFC-0083] 48 kHz AudioSampleClock 锁相副语言声学-生理反演器 (F0/HNR/呼吸/喉结/微颤)
│   ├── physics/                         # [Tier 2] [SYN-RFC-0070] 骨骼恢复、运动学与 Y-up ZMP 物理仿真评估
│   │   ├── skeleton_recovery.py         # Apache-2.0 Humanoid53 骨骼恢复 (+可选 SMPL-X 隔离适配器)
│   │   ├── analytical_evaluator.py      # 零 MuJoCo 解析式 Y-up ZMP 稳定裕度与连续穿透深度评估
│   │   └── mujoco_evaluator.py          # 可选 [physics] MuJoCo 刚体仿真评估 (惰性导入, Exit 30/62)
│   ├── bench/                           # [Tier 3] Synapse-Bench (50 场景)、ReconBench-v1、FaceTexBench-v2、MotionBench、WGP-RoundTrip & WGP-Calib-v1
│   │   ├── scenarios/*.json             # T1–T5 共 50 个标准场景 JSON
│   │   ├── scenario.py                  # Scenario 模型 (含 temporal_mode 与资源寻址)
│   │   ├── registry.py                  # 外部测试资产 SHA256 缓存拉取器
│   │   ├── domain_randomizer.py         # 11 因子课程域随机化场景生成器
│   │   ├── bundle_exporter.py           # 导出标准化 InspectionBundle
│   │   ├── compare.py                   # 4 轨道行业横向对比排行聚合 (`4track.v2` Real/Mock 双区隔离)
│   │   ├── recon_bench.py / recon_runner.py / recon_report.py / domain_recon_bench.py  # 3D 重建与多品类评测基准
│   │   ├── face_tex_bench.py / face_tex_ablation.py / face_tex_report.py  # 写实人脸 PBR 贴图双轨评测基准
│   │   ├── motion_bench.py / motion_report.py  # MotionBench 世界系动作评测与报告（含 eval_subset_v1 分层动捕切片）
│   │   ├── wgp_roundtrip_gt.py / wgp_roundtrip_bench.py / wgp_roundtrip_staging.py / wgp_roundtrip_catalog.py  # [SYN-RFC-0078] 24 例真值往返基准 (Gate A/B/C)
│   │   ├── wgp_calib_models.py / wgp_calib_verifier.py / wgp_calib_report.py  # [WGP-Calib-v1] 10 件套四重独立裁判与零 CDN 体检看板
│   │   ├── report.py                    # 零外部依赖自包含离线 HTML 报告生成器
│   │   └── traceboard_export.py         # Benchmark 报告向 Traceboard .tbevt 双轨导出器
│   ├── rsi/                             # [Tier 3] 物理驱动递归自我提升 (RSI) 无状态阶段算子
│   │   ├── curriculum.py                # 自博弈课程域随机化参数采样器
│   │   ├── dual_verifier.py             # 融合物理硬判决与 Visual Jev 的双重验算器
│   │   ├── domain_flywheel.py           # 品类级难例挖掘与微调准出回放门禁
│   │   ├── pair_builder.py              # D_self / D_human 偏好对提纯与 >=20% L0 黄金锚点回放
│   │   └── promotion_gate.py            # Synapse-Bench T1-T5 全量单调递增防退化准出守门器
│   ├── training/                        # [Tier 3] 无状态 LoRA 离线特征预编码与 PEFT 训练核
│   │   ├── feature_store.py             # 3D Causal VAE + T5 + FGPP Min-Depth 离线预编码与 WebDataset 成对分片
│   │   ├── _license_guard.py            # 商业训练池 SPDX 许可守卫 (禁止 NC/Academic 语料进入商用训练)
│   │   ├── losses.py                    # Flow-Matching + Sobel 深度边缘对齐 + 参考锚定 DPO / M-DPO 损失
│   │   ├── local_dpo.py                 # 双轨时空局部腐蚀 (VaceAdapter / 程序化) 与 ROI 覆盖门禁
│   │   ├── dense_dpo.py                 # 4k+1 段落化 / t:0->1 对齐 Dense-DPO 与 R7 静止惩罚
│   │   ├── dataset_ingestion.py         # 6 大外部 permissive-license 3D 语料统一接入 + 同级 .meta.json 防蒸馏硬锁 (ExitCode 42)
│   │   ├── jev_defect_factory.py        # Visual-JEV 缺陷样本工厂 + 同级 .meta.json 防蒸馏硬锁 (ExitCode 42)
│   │   ├── quad_corpus_ingestor.py      # Quad 语料入库器 + 同级 .meta.json 防蒸馏硬锁 (ExitCode 42)
│   │   ├── quadforge_tracks.py          # QuadForge 训练轨道 + 同级 .meta.json 防蒸馏硬锁 (ExitCode 42)
│   │   ├── trainer.py                   # 5 类正交 LoRA 训练器
│   │   └── packager.py                  # Safetensors 导出、Manifest 封装与准出门禁评估
│   ├── rl/                              # [Tier 3] [SYN-RFC-0070] RL 增强奖励、防作弊、Flow-GRPO 与闭环飞轮
│   │   ├── reward_model.py              # 四层词典序复合奖励 (L0 硬门禁 -> L1/L2 物理指标 -> L3 神经评判)
│   │   ├── reward_scheduler.py          # 4 维自步进权重课程表 (迟滞 + 冷却状态机)
│   │   ├── hacking_detector.py          # 4 信号奖励破解检测与 R5 L0+L2 自动增权干预
│   │   ├── denoising_reduction.py       # 降噪步约减与截断重要性权重调度
│   │   ├── sde_explorer.py              # t:0->1 锁定 SDE 探索器与维均值 KL/对数似然比
│   │   ├── flow_grpo.py                 # 三阶段内存安全在线 Flow-GRPO LoRA 训练器 (含 QLoRA 与微批梯度累积)
│   │   ├── data_mining.py               # 多随机种子偏好对挖掘与 4 因子主动学习样本选择器
│   │   ├── wgp_geo_reward.py            # [SYN-RFC-0078] 商用合规 (NEG-BP03) WGP-Geo 零偏见物理 GRPO 奖励与晋级门禁
│   │   └── orchestrator.py              # 50 场景 RL+RSI 闭环自演进与单调回滚总控编排器
│   ├── video_legacy/                    # [Tier 3] PLAN-0239 遗留视频生成管线隔离开关与严格生产模式 Fail-Closed 门禁
│   ├── pipeline/                        # [Tier 4] 无状态单步 Worker 与离线评测串联器
│   │   ├── bench_runner.py              # BenchPipelineRunner (本地/CI 场景串联与 Bundle 导出)
│   │   ├── bundle_worker.py             # JobBundleWorker (消费 RFC 0039 bundle_manifest.json)
│   │   ├── video_to_asset.py            # RFC 0116 video-to-asset 编排引擎 (下沉至 pipeline 破除 cli↔pipeline 环路)
│   │   └── stages/                      # 解耦的 Stage 适配器 (blueprint, core, human_detail, inspect, recon, refine, rl, rsi, training, workflow — 共 43 个注册阶段，Topic 08 惰性加载)
│   ├── reverse/                         # [Tier 2] RFC 0104 反向世界设定与大纲提取 (DERVGEN_AI_GATEWAY_URL, 分层 Prompt Profile, 零宿主机 CLI subprocess)
│   ├── terrain/                         # [Tier 2] 确定性 TerrainIR / .flst v1 地形合成基线 (procedural_fbm_baseline)
│   ├── viewer/                          # [Tier 4] 纯静态自包含 HTML 报告导出器 (零常驻服务)
│   └── cli/                             # [Tier 4] 统一 CLI 路由层
│       ├── _app.py                      # `synapse` 与 `synapse-bench` 双入口分发与参数树构建
│       └── ...                          # 领域子命令处理器 (_fgpp, _bench, _worker, _lora, _rl, _inspect, _rsi, _recon, _refine, _video_to_asset, _couture, _morph, _audio_physio, _reverse, _terrain, _nb3_bridge, _generate)
├── python/dervgen_serving/              # RFC 0093/0099/0116/0128/0145 无状态单卡 GPU 推理侧车 (v1.1.2，46 项 Serving 服务含 clip_embed、nonverbal_audio_synth 与 audio_to_viseme / fauna_pose_recon / compositional_scene_recon，单向依赖 synapse)
├── tests/                               # 单元、跨语言黄金契约与端到端回归套件 (357 个 test_*.py 文件 / 3,200+ 项测试)
└── scripts/
    ├── prepare_datasets.py               # FGPP 黄金数据集准备与 --verify 校验
    ├── run_cpu_verification.py            # E1–E7 全覆盖无卡 CPU + 原生 @aether//geo 验收脚本
    ├── colab_runner.py                    # Google Colab E1–E7 实卡/CPU 隔离实验执行器 (mock_fallbacks_used 门禁)
    ├── run_serving_parity_suite.py        # 离线库 vs HTTP dervgen_serving 实卡数值 Parity 与 CUDA VRAM LRU 压测
    ├── run_couture_bench.py               # Couture-Bench (SYN-RFC-0073 G-CHS-01..06) 批量评测入口
    ├── run_wgp_roundtrip_bench.py         # WGP-RoundTrip-Bench v1 (SYN-RFC-0078) 24 例三门禁往返评测入口
    ├── stage_wgp_roundtrip_gdrive.py      # Google Drive 真值四元组暂存与 DecontamLock 去污锁脚本
    └── run_wgp_calib_suite.py             # WGP-Calib-v1 10 件套四重独立标定验证与零 CDN HTML 体检看板入口
```

#### 3.2 统一 CLI 双入口语法树（Unified CLI Grammar）

所有子命令统一参数命名规范（统一输入视频为 `--video`，输出路径为 `--output`），强制支持 `--json`（纯 JSON `stdout`，零杂散日志）与统一退出状态码（`0 / 10 / 20 / 30 / 40 / 42 / 43 / 50 / 60 / 61 / 62`）：

| 顶层入口 | 子命令族 | 具体命令签名 | 核心语义说明 |
| :--- | :--- | :--- | :--- |
| **`synapse`** | `fgpp` | `synapse fgpp validate <dir> [--json]`<br/>`synapse fgpp inspect <dir> [--export-vis <out>] [--json]` | 校验 FGPP 15 通道 OpenEXR 与 metadata.json 规格 |
| **`synapse`** | `worker` | `synapse worker run --bundle <manifest_or_dir> [--json]` | 消费 RFC 0039 JobBundle 执行单步计算并退出 |
| **`synapse`** | `lora` | `synapse lora prepare-data --video <path> --fgpp-dir <dir> --output <wds> [--json]`<br/>`synapse lora train --config <json> --mode sft\|dpo\|mdpo\|local-dpo\|dense-dpo\|grpo [--json]`<br/>`synapse lora eval --lora-bundle <dir> --scenario <id> [--json]`<br/>`synapse lora merge --base <ckpt> --lora <dir:scale>... --output <ckpt> [--json]` | LoRA 潜空间分片打包、SFT/DPO/GRPO 训练、评测与权重合并 |
| **`synapse`** | `rl` | `synapse rl eval-reward --sample-json <json> [--mode hard_veto\|grpo_shaped] [--json]`<br/>`synapse rl construct-local --strategy procedural\|model_inpaint [--json]`<br/>`synapse rl train-grpo --config <json> [--mock-backbone\|--base-model <p>] [--json]`<br/>`synapse rl mine-pairs --groups-json <json> [--golden-json <json>] [--json]`<br/>`synapse rl schedule --pass-rates <csv> [--r5-boost <k>] [--json]` | 4 层复合奖励评判、局部 DPO 构建、Flow-GRPO 在线微调、偏好对挖掘与课程调度 |
| **`synapse`** | `inspect` | `synapse inspect mesh <mesh_path> [--backend native\|python] [--require-watertight] [--report <json>] [--json]`<br/>`synapse inspect align --mesh <glb> --image <img> [--json]`<br/>`synapse inspect eval --asset-id <id> [--mock] [--json]`<br/>`synapse inspect refine --mesh <glb> --report <rep.json> --output <glb> [--json]`<br/>`synapse inspect export-rl-data --journal-dir <dir> --format dpo\|prm --output <jsonl> [--json]`<br/>`synapse inspect evaluate --input-dir <dir> --output-dir <dir> --gate-profile <p> [--json]` | Tier 0 拓扑门禁、`Visual Jev` 3D 质检、精配准、自愈修线与 RL 数据导出 |
| **`synapse`** | `rsi` | `synapse rsi sample-curriculum --round <t> --count <n> --output <dir> [--json]`<br/>`synapse rsi verify --candidate-dir <dir> --fgpp-dir <dir> [--json]`<br/>`synapse rsi build-pairs --verified-dir <dir> --l0-golden <dir> --output <dir> [--json]`<br/>`synapse rsi gate-promote --baseline <json> --candidate <json> [--json]` | 课程域随机化采样、物理+PRM 双验算与单调晋级门禁 |
| **`synapse`** | `recon` | `synapse recon invert-video ...` / `closed-loop ...` / `eval-e2e ...`<br/>`synapse recon compress-3dgs ...` / `export-gltf-3dgs ...` / `convert-3dgs ...` / `export-glb ...`<br/>`synapse recon run-interaction-experiment ...` / `track-combat-weapons ...` / `extract-motion ...`<br/>`synapse recon blueprint <validate\|grow-part\|project-guides\|assemble> ... [--json]`<br/>`synapse recon wgp-geo <verify\|compile\|snap-contour\|decompose> ... [--json]`<br/>`synapse recon face-texture -i <input> [--mode single_image\|multi_view\|video] [--recipe cpu_classical\|gpu_commercial\|gpu_sota_research] [--json]`<br/>`synapse recon list-domains [--json]`<br/>`synapse recon run-domain --spec <json> [--inject-degradation] [-o <dir>] [--json]` | 视频逆向 3D 数字孪生、蓝图 512 层生长组装、WGP-Geo 确定性编译与逆向拆解、3DGS 导出、世界系动作提取、人脸 PBR 贴图与多品类 3D 重建 |
| **`synapse`** | `refine` | `synapse refine anatomical --video <mp4\|dir> --region <face\|left_hand\|right_hand\|all> [--output <dir>] [--fgpp-dir <dir>] [--json]` | 手部/面部局部解剖高保真瓦片修正与手术刀缝合 |
| **`synapse`** | `video-to-asset` | `synapse video-to-asset <plan\|probe\|run> [--models ...] [--commercial-only] [--input <path>] [--foundary-url <url>] [--asset-vault-url <url>] [--forgekit-gateway-url <url>] [--render-farm-url <url>] [--require-live-gpu] [--output-dir <dir>] [--json]` | RFC 0116 视频转影视资产商业合规路由、Clay 探针与 Live HTTP 管线编排 |
| **`synapse`** | `couture-synth` | `synapse couture-synth --category <cat> --ref <path_or_prompt> --out <dir> [--backend trellis2_4b\|hunyuan3d_part] [--serving-url <url> \| --dry-run-contract] [--json]` | SYN-RFC-0073 / RFC 0120 部件感知高定英雄资产合成、微表面质检与 Fail-Closed GPU 门禁 |
| **`synapse`** | `morph` | `synapse morph [--spec <json> --dry-run \| --slice0 \| --benchmark --suite all\|glassware\|face\|character] [--out <json>] [--json]` | RFC 0124 OmniMorph-Forge 多模态参考形态迁移、Slice-0 先导切片与 46 用例黄金基准 |
| **`synapse`** | `audio-physio` | `synapse audio-physio ... [--json]` | SYN-RFC-0083 48 kHz 锁相副语言声学-生理反演与重力/妆容解耦 |
| **`synapse`** | `reverse` | `synapse reverse <extract\|distill\|bench> [--corpus <path>] [--out <dir>] [--json]` | RFC 0104 反向世界设定与大纲提取、世界蒸馏及 Tier-0 基准（AI Egress 网关出站） |
| **`synapse`** | `terrain` | `synapse terrain generate [--terrain-id <id>] [--out <dir>] [--json]` | 确定性 `TerrainIR` / `.flst` v1 地形合成基线（`procedural_fbm_baseline`） |
| **`synapse`** | `nb3-bridge` | `synapse nb3-bridge <reproject-decal\|uv-bake\|recomposite\|blocking> --stack-id <id> --target <png> [--json]` | RFC 0146 3D 场景层 ↔ Nano Banana 3 双向桥接（强制 `.meta.json` 与 `ExitCode 42/43`） |
| **`synapse`** | `bench` / `generate` / `view` | `synapse bench <list\|export-fgpp\|run\|evaluate\|compare\|recon\|recon-domain> ... [--json]`<br/>`synapse generate ...`（离线生成合成数据集）<br/>`synapse view [dataset] [--output <html_file>]`（导出纯静态自包含 HTML 报告） | 复用 `synapse-bench` 全量评测子命令树、离线合成与静态报告导出 |
| **`synapse-bench`** | 评测基准套件 | `synapse-bench list [--tier T1..T5] [--json]`<br/>`synapse-bench export-fgpp --scenario <id> --output <dir> [--json]`<br/>`synapse-bench run [--scenario <id> \| --tier <T> \| --all] --adapter <id> [--profile <p>] [--report <html_path>] [--output-bundle <dir>] [--json]`<br/>`synapse-bench evaluate --bundle <inspection_bundle_dir> [--profile <p>] [--json]`<br/>`synapse-bench compare --inputs <a.json> <b.json>... [--output-html <html>] [--json]`<br/>`synapse-bench recon [--mode fast\|cpu-replay\|gpu-nightly\|gpu-weekly-all] [--models <csv>] [--recipes <csv>] [--json]`<br/>`synapse-bench recon-domain [--domain <all\|csv>] [--mode fast\|full] [--inject-degradation] [--json]` | 跨引擎/跨模态正向生成、4 轨道横向对比、ReconBench-v1 与多品类 3D 重建全链路评测 |

#### 3.3 `JobBundleWorker` 统一无状态容器阶段契约（RFC 0039）

`render-farm`（Go）通过 `synapse worker run --bundle <dir> --json` 统一调度全部 **43 个已注册**单次容器计算阶段（`python/synapse/pipeline/stages/`）：

| `stage` 枚举值 | 核心输入载荷 (`inputs`) | 核心输出产物 (`outputs`) | 落地模块 |
| :--- | :--- | :--- | :---: |
| `fgpp_validate` | `fgpp_dir` | 校验摘要与通道统计 (`result_manifest.json`) | `synapse.fgpp` |
| `neural_video_generate` | `fgpp_dir`, `prompt`, `adapter_config`, `lora_bundles[]` | `generated_video.mp4`, 逐帧 PNG, `reanchor_requests[]` | `synapse.adapters` |
| `style_extract_and_map` | `video_or_frames`, `fgpp_dir` (可选) | `style_profile.yaml` (RFC 0043 v2.1.0), `usd_light_overrides.json` | `synapse.style` |
| `surgical_composite` | `base_video`, `patch_video`, `fgpp_new`, `sam2_mask`, `caelum_aov` | `composited_video.mp4`, 环带色差诊断 | `synapse.composite` |
| `lora_preencode` | `fgpp_dir`, `target_video`, `caption` | `WebDataset` 潜空间分片 (`shard-*.tar`) | `synapse.training` |
| `lora_train` | `wds_shards[]`, `lora_train_config.yaml`, `base_checkpoint` | `lora_bundle/` (`adapter_model.safetensors` + `lora_manifest.json`) | `synapse.training` |
| `lora_package` | `lora_train_dir`, `manifest_meta` | 签名与准出评估封装的 `lora_bundle/` | `synapse.training` |
| `asset_inspect_3d` | `mesh_glb`, `ref_image`, `rendered_gbuffer_dir` | `inspection_report.json` (`DefectAnnotation3D[]`) | `synapse.inspect` |
| `inspect_refine` | `mesh_glb`, `inspection_report` | `refined_mesh.glb` (L1 算法自愈修线) | `synapse.inspect` |
| `inspect_export_rl` | `journal_dir`, `format` (`dpo`\|`prm`) | `rl_dataset.jsonl` (RFC 0020/0021 训练对) | `synapse.inspect` |
| `rsi_dual_verify` | `candidate_dir`, `gt_fgpp_dir`, `l0_anchor_manifest` | `verification_verdict.json` + 提纯偏好对记录 | `synapse.rsi` |
| `video_to_3d_invert` | `video_path`, `sam2_mask_dir`, `rig_type` | `character_asset.usda`, `canonical_mesh.obj`, PBR maps | `synapse.recon` |
| `kinematic_distill` | `skeleton`, `foot_contacts` | `ik_solved_skeleton.json` (零足底滑动 IK 骨骼) | `synapse.recon` |
| `delight_albedo` | `video_frames` (`.npy`) | `delighted_albedo.npy` (多视角本征去光照反照率) | `synapse.recon` |
| `anatomical_refine` | `video_frames`, `fgpp_dir`, `anchor_gallery`, `command_ir[]` | `refined_video.mp4`, `refine_session.json`, `hard_negatives.jsonl` | `synapse.refine` |
| `inverse_render_loop` | `mesh_obj`, `camera_traj`, `target_video`, `preroll_spec` | `optimized_pbr_maps/`, `patched_video.mp4`, `closed_loop_report.json` | `synapse.recon.loop` |
| `rl_reward_eval` | `candidate` / `candidate_json`, `reference`, `mode` | `reward_report.json`, 4 层词典序拆解与 Layer-0 判决 | `synapse.rl` |
| `rl_local_dpo_construct` | `video` (可选), `strategy`, `seed` | `pairs_dir/` (`chosen.npy`, `rejected.npy`, `region_masks.npy`) | `synapse.training` |
| `rl_flow_grpo_train` | `category`, `rank`, `steps`, `base_model`/`mock_backbone` | `weights_dir/adapter_model.safetensors`, Flow-GRPO 步遥测 | `synapse.rl` |
| `rl_pair_mine` | `rollout_groups` / `groups_json`, `min_margin` | `pairs.jsonl` (受 Layer-0 底线与 R2 黄金锚保护) | `synapse.rl` |
| `composable_human_export` | `recon_input` (`.json`/`.npz`/目录) | `composable_human.glb`, `wearable_manifest.json` | `synapse.recon` |
| `judge_solver_hybrid` | `candidates` / `candidates_json`, `w_jev` | `selection_report.json` (H1 Best-of-N 物理+Jev 排序) | `synapse.recon` |
| `rsi_quadforge_round` | `round_payload_json` (双判官/候选/基线报告) | `round_ledger.json`, 可选 `quarantine_manifest.json` | `synapse.pipeline` |
| `recon_bench_eval` | `manifest`, `recipes`, `models[]`, `tiers[]` | ReconBench-v1 消融评测 JSON 与 HTML/Traceboard 报告 | `synapse.bench` |
| `face_texture_recon` | `face_input` / `video_frames` / `image`, `human_glb` (可选) | `face_texture_dir/` (MaterialIR v2 贴图包 + ARKit52 皱纹法线) | `synapse.recon.face_tex` |
| `domain_recon_run` | `spec` (`AssetReconSpec` JSON) | `domain_run_result.json` (6 阶段品类特化重建与 L1 修复报告) | `synapse.recon.domains` |
| `domain_recon_bench` | `suite_paths` / `suites_dir` (`*_suite_v1.json`) | `domain_bench_dir/` (4 品类套件对比评测结果) | `synapse.bench` |
| `couture_synth` | `category`, `reference` / `prompt`, `serving_url` / `dry_run_contract` | `couture_synth/` (高定部件网格、微表面质检与报告) | `synapse.couture` |
| `morph_run` | `spec` / `slice0` / `benchmark_suite`, `live` / `simulate` | `morph_run/` (OmniMorph 形态迁移报告与指标) | `synapse.morph` |
| `video_to_asset` | `action` (`plan`\|`probe`\|`run`), `input`, `models[]`, `commercial_only` | `video_to_asset/` (RFC 0116 商业合规路由与 Live 执行产物) | `synapse.pipeline` |
| `text_to_motion` | `prompt`, `duration_sec`, `serving_url` / `model_id` | `text_to_motion/` (SYN-RFC-0075 HY-Motion `o6dp` 201D 骨骼动作轨迹) | `synapse.mocap` |
| `blueprint_grow_part` | `blueprint_dir`, `mode` (`single`\|`triplanar`\|`quad_loft`), `layers` | `part_mesh.glb`, `growth_report.json` (SYN-RFC-0077 512 层蓝图生长) | `synapse.recon.blueprint` |
| `blueprint_assemble` | `assembly_blueprint`, `parts_dir` | `assembled.glb`, `assembly_report.json` (SYN-RFC-0077 四类连接器组装) | `synapse.recon.blueprint` |
| `wgp_geo_compile` | `blueprint_path`, `params`, `strict_determinism` | `compiled.glb`, `compile_summary.json` (SYN-RFC-0078 确定性编译) | `synapse.recon.wgp_geo` |
| `wgp_geo_decompose` | `views_dir`, `blueprint_id`, `max_rounds`, `backend` | `decomposed.wgp`, `decomposed.glb`, `decompose_report.json` (SYN-RFC-0078 逆向拆解) | `synapse.recon.wgp_geo` |
| `skin_detail_bake` | `neutral_plate`, `flexed_plate`, `landmarks_json` (可选) | `skin_wrinkle_bank.json` 与双态法线/毛孔/微置换贴图 (SYN-RFC-0079) | `synapse.recon.skin_detail` |
| `extremity_skin_bake` | `neutral_plate`, `flexed_plate`, `domain` (`hand_full`\|`foot_ankle`\|`elbow_knee`) | `extremity_wrinkle_bank.json`、`nail_subpack.json` 与多图集贴图 (SYN-RFC-0080) | `synapse.recon.skin_detail` |
| `muscle_detail_recon` | `relaxed_mesh`, `flexed_mesh`, `body_profile` | `muscle_tissue_ir.json`、`muscle_surface_detail.json` 与静脉/肌沟贴图 (SYN-RFC-0081) | `synapse.recon.muscle_detail` |
| `oral_auricular_micro_groom` | `input_manifest`, `mesh_path`, `modes` | `oral_groom_bundle.json`、FACS12/耳廓/口腔/`CurveGroomIR v2` 产物 (SYN-RFC-0082) | `synapse.recon.domains` |
| `physio_av_gravity_dermal` | `audio_wav`, `mesh_npz`, `makeup_npz` (至少一项) | `autonomic_physio_track.{json,npz}`、`gravity_free_rest_pose.npz`、`makeup_decouple_pack.npz` 与汇总报告 (SYN-RFC-0083) | `synapse.audio_physio` / `synapse.recon.gravity_dermal` |
| `reverse_extract` | `corpus` | `book_structure.json`、`chapter_outlines.json`、`reverse_outline_bundle.json` (`synapse.reverse_outline.v1`) | `synapse.reverse` |
| `terrain_generate` | `terrain_id`, `tiles_per_axis`, `tile_cells` (参数) | `<id>.terrain_ir.json` (`synapse.terrain_ir.v1`)、`<id>.flst` 及共享 Halo 瓦片 | `synapse.terrain` |
| `scene_layer_nb3_edit` | `target_layer_rgba`, `cryptomatte_mask` (可选) | 编辑后 RGBA PNG 与强制 `.meta.json` 防蒸馏侧车（`ExitCode 42/43` 硬锁） | `synapse.adapters.scene_layer_nb3_bridge` |

#### 3.3.1 `dervgen_serving` 46 项 Serving 服务（`v1.1.2`）与 RFC 0145 / RFC 0146 契约增量

`python/dervgen_serving/`（`v1.1.2`）共注册 **46 项 Serving 服务**（`SERVING_SERVICES` 与 `foundary/internal/service/serving_recipes.go` 1:1 锁步），在既有 43 项服务（含 `clip_embed`、`nonverbal_audio_synth` 与 4 项 `experimental_proxy`）基础上于 `v8.3.0`（`RFC 0145`）新增 3 项商用洁净室服务（`NEG-240-04` SPDX 防火墙 + `NEG-240-05` 缺真权重 Fail-Closed `ExitCode 30`）：

| Serving 服务名 | 显存预算 / 许可 | 核心职责与落点 |
| :--- | :---: | :--- |
| `audio_to_viseme` | `4 GiB` / `Apache-2.0` | 48 kHz 锁相 `AudioViseme52` 与舌/舌骨驱动（`synapse.audio_physio.viseme_neural`） |
| `fauna_pose_recon` | `8 GiB` / `Apache-2.0` | 四足/鸟类 3D 骨骼、网格与双层毛发重建（`synapse.mocap.fauna_track` / `synapse.recon.domains.fauna`） |
| `compositional_scene_recon` | `16 GiB` / `MIT` | 多物体日常组合场景与铰接轴重建（`synapse.recon.compositional_scene`） |

**RFC 0146 (`v8.3.1` / `PLAN-0241`) 双向场景层 NB3 桥接与防蒸馏硬锁**：
- **`SceneLayerNb3Bridge` (`python/synapse/adapters/scene_layer_nb3_bridge.py` + `_nb3_image_ops.py`)**：3D 场景层 ↔ Nano Banana 3 云端 HTTP 桥接（`gpu_slots_allocated = 0`），支持 `camera_reproject_decal_3d` / `uv_bake_patch_3d` / `hard_mask_recomposite_2d` / `multiplane_2_5d_blocking`；强制 `> 127` 掩膜阈值、对称 EXIF 归一化、Lanczos-3 4K/8K 重采样、10 档 NB3 标准宽高比量化、零未遮罩像素漂移锁（`max_abs_diff == 0`, `ΔE00 == 0.0`）、运动镜头缺 `camera_view_proj` 或逐帧 2D 重合成拒绝（`ExitCode 43`），以及强制输出 `.meta.json` 防蒸馏侧车（`training_allowed = false`）。
- **四管线 `.meta.json` 防蒸馏硬锁 (`ExitCode 42`)**：`synapse.models.spdx`（`discover_sidecar_meta_paths` / `assert_asset_sidecar_training_allowed`）全量接入 `dataset_ingestion.py`、`jev_defect_factory.py`、`quad_corpus_ingestor.py` 与 `quadforge_tracks.py`，自动扫描同级 `.meta.json` 侧车并阻断任何 `training_allowed=false` 或 `gemini-nano-banana-3` 来源产物进入训练/蒸馏语料。

#### 3.4 三级质量门禁统一阈值矩阵（Reconciled Quality Gate Profiles）

> [!NOTE]
> **SSOT 落地确认**：`python/synapse/metrics/profiles.py` 与下表三级门禁值 100% 字节级对齐，并通过 `tests/test_profiles_doc_sync.py` 自动化测试进行代码-文档双向程序化锁死。原先更严苛的实验性远期指标独立保存在 `RSI_PROMOTION_TARGET` 档位中。

| 指标名称 | 物理意义 | `track_b_video`<br/>(快速白模视频预演) | `track_a_asset`<br/>(高保真 3D 资产准出) | `rsi_promotion`<br/>(LoRA/RSI 演进硬门禁) |
| :--- | :--- | :---: | :---: | :---: |
| `temporal_warp_error` | 光流对齐帧间扭曲残差 | $\le 0.020$ | $\le 0.015$ | $\le 0.015$ (且不劣于上代) |
| `flicker_score` | 高频时域拉普拉斯闪烁 | $\le 0.025$ | $\le 0.020$ | $\le 0.018$ |
| `depth_rmse_m` | 米制线性深度均方根误差 | $\le 0.05\text{ m}$ | $\le 0.04\text{ m}$ | $\le 0.03\text{ m}$ |
| `normal_angular_error_deg` | 表面法线平均余弦夹角 | $\le 15.0^\circ$ | $\le 12.0^\circ$ | $\le 12.0^\circ$ |
| `silhouette_iou` | 前景剪影交并比 | $\ge 0.85$ | $\ge 0.88$ | $\ge 0.90$ |
| `chamfer_mm` | 双边采样点云倒角距离 | $\le 8.0\text{ mm}$ | $\le 5.0\text{ mm}$ | $\le 4.0\text{ mm}$ |
| `volume_breathing_pct` | 跨帧/精修前后体积变化率 | $\le 5.0\%$ | $\le 3.0\%$ | $\le 2.5\%$ |
| `foot_sliding_cm` | 触地相足底水平位移 | $\le 0.5\text{ cm}$ | $\le 0.3\text{ cm}$ | $\le 0.2\text{ cm}$ |
| `albedo_delta_e00` | 去光照固有色 CIEDE2000 | $\le 5.0$ | $\le 2.5$ | $\le 2.5$ |
| `border_ring_ciede2000` | 16px 合成环带边界色差 | $\le 3.0$ | $\le 2.5$ | $\le 2.0$ |
| `dino_cosine_sim` | 语义视觉嵌入余弦相似度 (DINOv2) | $\ge 0.75$ | $\ge 0.85$ | $\ge 0.88$ |
| `lpips_vgg` | VGG 深层感知特征距离 | $\le 0.25$ | $\le 0.15$ | $\le 0.12$ |
| `non_manifold_edges` | 非流形边数量（3D 网格） | N/A | $\equiv 0$ | $\equiv 0$ |
| `uv_area_distortion_ratio` | UV 面积伸展畸变比 ($\ge 1.0$) | N/A | $\le 1.5$ | $\le 1.4$ |
| `seam_discontinuity_deg` | 跨 UV 接缝法线跳变角 | N/A | $\le 5.0^\circ$ | $\le 4.0^\circ$ |
| `texel_density_variance` | 纹理像素密度变异系数 CV | N/A | $\le 0.30$ | $\le 0.25$ |

---

#### 3.5 禁止迁出白名单（`SYNAPSE-ONLY` Architectural Allowlist — Horizon 15 Locked）

为防止跨仓去重越界侵蚀零 GPU CI 可用性或反向把 PyTorch / 生成式领域管线塞入 C++ 基础库，以下模块**永久锁定留在 `synapse`**：

| 白名单分组 | 模块路径 | 锁定留存理由（Architectural Invariant） |
| :--- | :--- | :--- |
| **CPU 零依赖参考光栅器** | `python/synapse/render_core/rasterizer.py` | 纯 NumPy/CPU 测试替身与算法 Oracle（`fulgur` `Backend.NULL` 不产生像素且纯 CPU CI 不可强依 Vulkan；**`PLAN-0239` 双模契约**：仅保留此唯一 CPU 光栅器专供 `Tier-S`/`Tier-C` 几何单测，清理其余 11 套业务重复软光栅，并严禁将灰模输出送入 `DINOv2`/`LPIPS`/`Visual-JEV` 或 `Tier-G` 评测） |
| **视觉与体素重建前端** | `python/synapse/recon/tracking.py`<br/>`python/synapse/recon/multiview.py`<br/>`python/synapse/recon/loop/texture_extractor.py` | Harris+LK+PnP 稀疏追踪、TSDF/Visual Hull 初始化及 UV 烘焙/TV 正则等高层 Python 重建前端 |
| **3DGS / OpenUSD 资产编解码** | `python/synapse/recon/gltf_splat.py`<br/>`python/synapse/recon/usd_packager.py` | `.glb`/SPZ v2/`.ply` 二进制编解码与 `UsdGeom.Mesh` + OpenPBR + `UsdSkel` 打包（与 `fulgur::asset::UsdSubsetComposer` LIVRPS 覆盖层正交） |
| **全量生成与评测业务层** | `adapters/`, `composite/`, `refine/`, `rsi/`, `training/`, `inspect/`, `bench/`<br/>`python/synapse/render_core/pyramid.py`<br/>`python/synapse/render_core/morphology.py` | 神经视频适配、16px 手术刀合成、局部解剖精修、LoRA 训练、Visual Jev 质检、RSI 飞轮及 50+ 场景往返评测 |

---

### 4. 核心算法创新与物理防漂移机制

#### 4.1 3D Causal VAE $T=4k+1$ 相位锁定与 3 帧前导暖启动
针对 `Wan 2.1` 等 $4\times 8\times 8$ 3D 因果 VAE 在非首窗口由于缺少前序因果卷积上下文导致的接缝闪烁问题，`ConditionScheduler` 锁死 $W=97, S=64, \Delta=33$ 滑窗规范：
- 首窗口（帧 `0..96`）：包含第 0 帧独立单帧编码与 24 个 4 帧潜步；
- 后续窗口 $k \ge 1$（名义区间 $[64k, 64k+96]$）：强制喂入前序 3 帧 `[64k-3, 64k-2, 64k-1]` 激活因果缓存，并对首潜步施加 $\alpha(0)=0$ 掩膜，确保潜变量在同相时间网格上执行 Sigmoid 融合。

#### 4.2 拓扑突变重锚定（Topological Discontinuity Protection）
通过几何-光学梯度突变指数 $\kappa(t)$ 实时监控网格大形变与遮挡。当 $\kappa(t) > 0.65$ 时触发两级响应：
1. **Level-A 容器自愈**：将当前帧提升为动态物理强锚点，清空潜空间光流积分缓冲；
2. **Level-B 调度重算**：若超出单帧自愈容限，上报 `reanchor_requests` 请求 Go 调度层重算子帧 FGPP。

#### 4.3 线性 ACEScg 色彩主链与 C1 二次双射软肩色调映射
全链路严格在 ACEScg (AP1 Linear) 色彩空间中运算（实现于 `synapse.style.aces_color`）。针对高光溢出，摒弃造成色偏的 `tanh` 算子，采用物理保真且**严格解析可逆**的 C1 二次双射软肩算子（默认拐点 $t_{\text{knee}} = 0.8$，压缩强度 $a = 1.0$）：
$$T(y) = \begin{cases}
y, & y \le t_{\text{knee}} \\
t_{\text{knee}} + \frac{2 v}{1 + \sqrt{1 + 4 a v}}, & v = y - t_{\text{knee}} > 0
\end{cases}$$
精确逆变换 $T^{-1}(x)$（用于还原线光亮度）：
$$T^{-1}(x) = \begin{cases}
x, & x \le t_{\text{knee}} \\
t_{\text{knee}} + u + a u^2, & u = x - t_{\text{knee}} > 0
\end{cases}$$
保证全正域严格递增、$T(y) \in [0, \infty)$ 在 $t_{\text{knee}}$ 处 $C^1$ 连续（$T'(t_{\text{knee}}) = 1$）且可零误差还原线光。（注：`v8.3.1` 实装基线已同时在 `synapse.style.aces_color` 中提供上述无界二次软肩与 [`PLAN-0239` / `v9.0` 目标设计](docs/design-synapse-v9-ai-3d-asset-core.md) 锁步 `@aether//color` 引入的严格有界 $[0, 1)$ $C^1$ 有理双射软肩 `soft_knee_bounded_forward_tonemap` / `soft_knee_bounded_inverse_tonemap`：$T_{\text{bounded}}(y) = 1 - \frac{(1 - t_{\text{knee}})^2}{(1 - t_{\text{knee}}) + (y - t_{\text{knee}})}$。）

#### 4.4 跨仓双轨计算与闭环反演
为兼顾无 GPU CI 确定性与生产高性能：
- **Tier 0 原生核桥接 (`synapse.bridge`)**：直接绑定 `@aether//geo`（L2 SH、`meshoptimizer` QEM 与 `@aether//io`）、`@aether//metrics`、`caelum.engine.FGPPBatchSession` 与 `fulgur.RenderGraph` / `diff_raster` / `GaussianSplatPass`；
- **Python Oracle (`synapse.recon.geometry` / `render_core/rasterizer.py`)**：纯 Python/NumPy 零依赖参考基准，与原生算子互为对照镜像；
- **自包含逆向反演 (`synapse.recon`)**：内置 4D 稠密点追踪、6-DoF 运镜求解、TSDF 初始化与 TwoBoneIK。

---

### 5. 文档三层体系与生态规约导航

全仓文档划分为清晰的三层治理拓扑，严禁同类内容多头维护：

```mermaid
flowchart TD
    subgraph TopLevel ["第一层：核心权威活文档 (Living SSOT)"]
        ARCH["ARCHITECTURE.md<br/>(系统分层、目录树、CLI、三级门禁 SSOT)"]
        WIRE["docs/WIRE_CONTRACTS.md<br/>(FGPP 15ch EXR、JobBundle、SHM Seqlock)"]
        README["README.md<br/>(项目总览、模块就绪矩阵、导航入口)"]
        AGENTS["AGENTS.md<br/>(行为准则、机器分工、测试规范)"]
    end

    subgraph SpecLevel ["第二层：领域设计规约 (Domain RFCs & Specs)"]
        RFC60["SYN-RFC-0060..0063<br/>(逆向孪生 / 局部修正 / 闭环 / 横向基准)"]
        RFC70["SYN-RFC-0070..0078<br/>(RL-RSI / ReconBench / FaceTex / Couture / Hair / HY-Motion / EvalExpand / Blueprint / WGP-Geo)"]
        DOM["DESIGN_DOMAIN_AWARE &<br/>DESIGN_OMNIMORPH / FACE_TEX / TRACEBOARD"]
        PLAN["IMPLEMENTATION_PLAN.md &<br/>plans-and-audits-index.md"]
    end

    subgraph ArchiveLevel ["第三层：历史封板归档 (Historical Archive)"]
        ARCH_PLANS["docs/archive/plans/<br/>(M1–M87 已封板实施子计划)"]
        ARCH_AUDITS["docs/archive/audits/<br/>(历史审查、评审与审计报告)"]
        ARCH_README["docs/archive/README.md<br/>(归档总索引与历史里程碑检索)"]
    end

    ARCH --> WIRE
    ARCH --> RFC60
    ARCH --> RFC70
    ARCH --> DOM
    ARCH --> PLAN
    PLAN --> ARCH_PLANS
    ARCH --> ARCH_README
```

- **第一层：核心权威活文档 (Living SSOT)**
  - [ARCHITECTURE.md](ARCHITECTURE.md)：全系统架构与设计总纲（本文档）；
  - [docs/WIRE_CONTRACTS.md](docs/WIRE_CONTRACTS.md)：底层跨语言线格式与协议规范；
  - [README.md](README.md)：仓库介绍与最新就绪矩阵；
  - [AGENTS.md](AGENTS.md)：开发者与 Agent 最高准则；
  - [docs/index.md](docs/index.md)：全仓文档总索引；[docs/plans-and-audits-index.md](docs/plans-and-audits-index.md)：全仓计划/审计/RFC 索引。
- **第二层：领域设计规约 (Domain Specs)**
  - [SYN-RFC-0060](docs/SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) · [详细设计](docs/DESIGN_REAL_VIDEO_TO_3D_INVERSE_RENDERING.md)
  - [SYN-RFC-0061](docs/SYN-RFC-0061-LOCAL-REFINEMENT-AND-MULTI-MODEL-FUSION.md) · [详细设计](docs/DESIGN_LOCAL_REFINEMENT_AND_MULTI_MODEL_FUSION.md) · [ForgeKit 工具链](docs/DESIGN_FORGEKIT_ANATOMICAL_REFINE_TOOLING.md)
  - [SYN-RFC-0062](docs/SYN-RFC-0062-INVERSE-RENDERING-AND-3D-NEURAL-CLOSED-LOOP.md) · [详细设计](docs/DESIGN_INVERSE_RENDERING_CLOSED_LOOP.md)
  - [SYN-RFC-0063](docs/SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md) · [行业对比设计](docs/DESIGN_INDUSTRY_GAP_AND_COMPENSATION.md)
  - [SYN-RFC-0070](docs/SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md) · [SYN-RFC-0071](docs/SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · [SYN-RFC-0072](docs/SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [SYN-RFC-0073](docs/SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md) · [SYN-RFC-0074](docs/SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md) · [SYN-RFC-0075](docs/SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) · [SYN-RFC-0076 (`EvalExpand-v1`)](docs/SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md) · [SYN-RFC-0077 (`BlueprintAssembly-v1`)](docs/SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md)（[交付手册](docs/SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md)） · [SYN-RFC-0078 (`WgpGeoRoundTrip-v1` & `WGP-Calib-v1`)](docs/SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md)（[交付手册](docs/SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md)）
  - [3D 建模全景流水线设计](docs/DESIGN_3D_MODELING_PIPELINE_PANORAMA.md) · [Nano Banana 3 Web 评估数据制造手册与计划](docs/guide-nano-banana3-web-eval-data-and-plan.md) · [评估扩展详细设计 (`DESIGN-SYN-0076`)](docs/DESIGN_EVAL_CAPABILITY_EXPANSION.md) · [评估扩展实施计划 (`v2.0` · 13 PRs)](docs/archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md) · [PR #469 源码评审](docs/archive/audits/REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md) · [多品类 3D 重建架构](docs/DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md) · [OmniMorph 多模态形态迁移 (`RFC 0124`)](docs/DESIGN_OMNIMORPH_ASSET_MORPHING.md) · [人脸贴图评测体系](docs/DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md) · [Traceboard 集成](docs/DESIGN_TRACEBOARD_INTEGRATION.md) · [3D 质检与修线](docs/DESIGN_3D_INSPECTION_AND_REFINEMENT.md) · [3D 增强与数据契约](docs/DESIGN_3D_MODEL_ENHANCEMENT_AND_DATA_SPEC.md)
  - [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) · [Synapse v9.0 AI 3D 资产算法核目标设计](docs/design-synapse-v9-ai-3d-asset-core.md) · [PLAN-0239 转型与边界收敛改造计划 (Draft)](docs/plan-synapse-ai-3d-asset-core-rearchitecture.md)
  - [2026-12 `v8.0` 封板后全维度深度审查与 48 项差距台账 (`48c96d5`)](docs/archive/audits/audit-synapse-v8-post-landing-review-2026-12.md) · [PLAN-M97-M101 `v8.1` 止血、跨仓合龙、去冗余与文档瘦身实施计划 (`24 PRs`)](docs/archive/plans/plan-m97-m101-synapse-v8-1-consolidation-and-hygiene.md)
  - [2026-12 全仓深度审查与差距台账](docs/archive/audits/AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md) · [Synapse v8.0 改进设计目标](docs/DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md) · [PLAN-M92-M96 实施计划](docs/archive/plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md)
- **第三层：历史封板归档 (Historical Archive)**
  - [docs/archive/README.md](docs/archive/README.md)：已封板阶段计划（`M1–M101`）与历史审计报告总索引。

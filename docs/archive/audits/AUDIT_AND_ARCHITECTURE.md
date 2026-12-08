---
type: Audit
title: "Synapse 整体目标审查与生态架构定界报告 (Architecture & Goal Audit)"
description: "历史归档文档：Synapse 整体目标审查与生态架构定界报告 (Architecture & Goal Audit)。"
tags: [synapse]
status: deprecated
superseded_by: [../../../ARCHITECTURE.md]
stale_after: 2027-11-19T00:00:00Z
last_revised: "2026-12-08"
---
# Synapse 整体目标审查与生态架构定界报告 (Architecture & Goal Audit)

> [!WARNING]
> **Historical Document (`status: deprecated`)**: 本文档已被根目录权威架构总纲 **[ARCHITECTURE.md](../../../ARCHITECTURE.md)** 取代，仅保留作历史阶段审计参考。

- **文档状态**: Accepted Baseline (`v1.2 — Horizon-8 Release v3.6.0 Sealed`)
- **审查范围**: `synapse` 仓库整体目标、代码基线架构、继承自 `RFC 0044` 与 `RFC 0059` 的演进计划
- **关联落地计划**: [docs/IMPLEMENTATION_PLAN.md](../../IMPLEMENTATION_PLAN.md) (`v3.6`, M1–M32, 129 PRs ✅ 全部完成)
- **关联跨文档评审与对齐决议**: [docs/DESIGN_REVIEW_AND_ALIGNMENT.md](DESIGN_REVIEW_AND_ALIGNMENT.md) (`RV-01~RV-17` 契约锁死)
- **关联重构后深度审计**: [docs/audits/AUDIT-POST-REFACTOR-2026-11.md](AUDIT-POST-REFACTOR-2026-11.md)
- **关联设计规范**:
  - **行业差距与代偿设计规范**: [docs/DESIGN_INDUSTRY_GAP_AND_COMPENSATION.md](../../DESIGN_INDUSTRY_GAP_AND_COMPENSATION.md)
  - **全系统设计增强规范**: [docs/DESIGN_SYSTEM_ENHANCEMENT.md](../../DESIGN_SYSTEM_ENHANCEMENT.md)
  - **LoRA 微调流水线设计**: [docs/DESIGN_LORA_PIPELINE.md](../../DESIGN_LORA_PIPELINE.md)
  - **数据检查器方案**: [docs/DESIGN_DATA_INSPECTOR.md](../../DESIGN_DATA_INSPECTOR.md)
  - **3D 质检与精修飞轮**: [docs/DESIGN_3D_INSPECTION_AND_REFINEMENT.md](../../DESIGN_3D_INSPECTION_AND_REFINEMENT.md)
  - **递归自我提升 RSI 飞轮**: [docs/DESIGN_RSI_FLYWHEEL.md](../../DESIGN_RSI_FLYWHEEL.md)
  - **3D 逆向反演 (RFC 0060)**: [docs/DESIGN_REAL_VIDEO_TO_3D_INVERSE_RENDERING.md](../../DESIGN_REAL_VIDEO_TO_3D_INVERSE_RENDERING.md)
  - **局部解剖精修 (RFC 0061)**: [docs/DESIGN_LOCAL_REFINEMENT_AND_MULTI_MODEL_FUSION.md](../../DESIGN_LOCAL_REFINEMENT_AND_MULTI_MODEL_FUSION.md) · [docs/DESIGN_FORGEKIT_ANATOMICAL_REFINE_TOOLING.md](../../DESIGN_FORGEKIT_ANATOMICAL_REFINE_TOOLING.md)
  - **可微闭环 (RFC 0062)**: [docs/DESIGN_INVERSE_RENDERING_CLOSED_LOOP.md](../../DESIGN_INVERSE_RENDERING_CLOSED_LOOP.md)
- **关联生态规约**:
  - **RFC 0039**: 资产解耦、自洽作业闭包 (`JobBundle`) 与 DCC 连接器架构
  - **RFC 0043**: 全生态同场景多风格渲染架构与 `aether//style` `StyleProfile` SSOT（规划中；当前由 `synapse.style` 镜像维护 Schema）
  - **RFC 0044**: 神经-物理混合工业流水线、特征引导协议 (`FGPP`) 与人机协同 (`HITL`) 跨仓编排规约
  - **RFC 0048**: `aether` 基础底座归一（原 `nexus` 全量合入 Layer 0 `aether`）
  - **RFC 0052**: Forge 工具链矩阵收敛（`grand-studio` / `scene-forge` / `asset-forge`）
  - **RFC 0057**: 全生态统一世界图谱协议 (`wgp`)
  - **RFC 0058**: OpenUSD Hydra、MaterialX / OpenPBR 1.0 与 ACEScg 跨平台架构
  - **RFC 0060**: 真实视频逆向 3D 动态数字孪生与联合反演架构规范
  - **RFC 0061**: 局部解剖智能修正、多模型协同融合与手术刀逆向缝合规范
  - **RFC 0062**: 3D 动画引导生成、可微逆向渲染与局部修补双向闭环规范

---

## 1. 整体目标审查结论 (Executive Summary)

### 1.1 核心价值评估：方向正确，切中痛点
`synapse` 从 `vg-core` 独立拆出（对应原 `vg.interop` / `RFC 0059`），致力于解决 **“确定性 3D 物理渲染”** 与 **“潜空间神经视频扩散模型”** 之间的表示鸿沟。这一独立建仓决策完全符合生态架构原则：
1. **守护 `vg-core` 纯 C++20/CUDA 算子纯洁性**：`vg-core` 要求 100% 几何/材质/运动学核心算法在 C++20/CUDA 层实现，Python 薄绑定代码量严格 `< 5%`。将面向 PyTorch / Diffusers / `Wan 2.1` / `SAM2` / 商业视频 API 的重型张量适配、潜空间光流偏置与跨模态评测拆入 `synapse`，避免了污染 `vg-core`。
2. **填补 RFC 0044 的算法与评测执行层空白**：RFC 0044 定义了跨仓编排拓扑，而 `synapse` 提供了实际在 GPU 推理容器内运行的 Python SDK、风格提取对齐模块以及可量化回归的 `Synapse-Bench` 往返评测集。

### 1.2 核心风险诊断：存在 4 项 P0 级架构越界与契约漂移
在审查当前仓库（`README.md`、`python/synapse/*`、`data/scenarios/*`）及原 `RFC 0059` 草案时，发现若直接按原计划推进实现，将触发 **跨语言契约断裂、与 Go 调度层职责冲突、与 C++ 核心库重复造轮子、以及色彩/风格体系脱节** 四大系统性风险。

本报告在 §2 确立 `synapse` 的严格生态边界，并在 §3 逐项列出 **10 项审计发现（4×P0 + 4×P1 + 2×P2）** 及其纠偏决议，作为 [IMPLEMENTATION_PLAN.md](../../IMPLEMENTATION_PLAN.md) 的架构前提。

---

## 2. 生态精准定界：Synapse 做什么 vs 不做什么

### 2.1 核心定位（Layer 2 Python GPU Worker & Interop SDK）
> **`synapse` 是 DervGen 生态 Layer 2 的“3D↔神经视频互操作算法 SDK、无状态推理容器执行核（Worker Runtime）与跨模态往返基准套件（`Synapse-Bench`）”。**

它只以三种形态被调用：
1. **Python 算法库 (`import synapse`)**：供 `foundary` 上的 GPU 推理容器（`Wan 2.1`、`SAM2`、风格提取、局部修复合成）与逆向重建反演管线直接调用；
2. **无状态作业执行 CLI (`synapse worker run --bundle ...`)**：由 `render-farm`（Go）下发自洽 `JobBundle` 闭包启动单次容器进程，读取输入 EXR/视频、执行张量计算、写出结果并退出；遵循确定性退出状态码（`0 / 10 / 20 / 30 / 40 / 50`）；
3. **离线评测 CLI (`synapse-bench ...`)**：在 `ubuntu24` 或 GPU 节点上执行 T1–T5 场景正向生成与逆向重建往返评测，输出纯 JSON 与自包含 HTML 诊断报告。

### 2.2 跨仓协同拓扑与职责切分

```mermaid
flowchart TD
    subgraph L4_L3 ["Layer 4 & 3: 创作工作台与业务编排 (Go / TypeScript)"]
        GS["grand-studio (DervGen Studio)<br/>HITL 审阅面板 / JobBundle 签发"]
        FS_SF["film-studio + scene-forge + wgp<br/>阶段①: 白模布景 / 运镜规划 / metadata.json"]
        AF["asset-forge<br/>阶段③: 水密重拓扑修线 / 去光照笔刷修脏"]
        NR["narrative-rail (Go)<br/>13 阶段影视双轨生产编排 & API 网关"]
        AV["asset-vault (Go)<br/>OpenUSD 资产库 / D_pair 训练对归档"]
    end

    subgraph L2_Compute ["Layer 2: 渲染内核、C++ 视觉核与分布式农场"]
        RF["render-farm (Go)<br/>NewHybridVideoRenderDAG 分布式调度"]
        FUL["fulgur (C++20)<br/>Track B 毫秒级 (<2ms) 光栅 FGPP EXR 导出"]
        CC["caelum-core (C++20/CUDA)<br/>Track A 16-64 SPP 光追 FGPP & 光学增量层"]
        VG["vg-core (C++20/CUDA + pybind11)<br/>去光照 / Graph-Cut / Quad 重拓扑 / Humanoid-53 IK"]
        SYN["★ synapse (Python SDK & Stateless Worker)<br/>FGPP PySDK · 双轨模型 Adapter · 风格提取对齐<br/>3D+SAM2 局部合成 · 物理驱动 RSI 闭环 · Synapse-Bench 评测"]
    end

    subgraph L1_L0 ["Layer 1 & 0: 算力底座与跨语言契约 SSOT"]
        FD["foundary (Go)<br/>Wan 2.1 / TRELLIS / SAM2 容器池调度"]
        AE["@aether//fgpp (已落地) & @aether//style (规划中)<br/>FGPP 15 通道 EXR 线格式 SSOT & StyleProfile Schema 镜像"]
    end

    GS --> FS_SF
    GS -->|"提交 JobBundle"| RF
    NR -->|"提交 JobBundle"| RF
    RF -->|"Track B 烘焙"| FUL
    RF -->|"Track A 烘焙"| CC
    RF -->|"容器单步调度"| FD
    FD -->|"运行无状态容器"| SYN
    SYN -->|"零拷贝 FFI 调用 C++ 算子"| VG
    VG -->|"导出待精修资产"| AF
    FUL -.->|"严格遵循线格式"| AE
    CC -.->|"严格遵循线格式"| AE
    SYN -.->|"严格镜像线格式与校验"| AE
    GS -->|"归档 OpenUSD & CommandIR"| AV
```

### 2.3 五条绝对负向边界（Non-Goals & Hard Redlines）

| 编号 | 严禁越界行为 | 正确归属仓库 | 违反的生态铁律 |
| :---: | :--- | :--- | :--- |
| **NG-1** | ❌ **严禁将 `synapse` 写成常驻 HTTP/gRPC 业务微服务或分布式任务队列** | `narrative-rail` (Go) / `render-farm` (Go) / `foundary` (Go) | **Rule 11: Server-side Zero-Python**（服务端全面禁 Python） |
| **NG-2** | ❌ **严禁在 `synapse` 中另起炉灶重新定义 FGPP 线格式字段或脱离 `@aether//fgpp` 演进** | `@aether//fgpp` (`fgpp_types.h`) 为唯一跨语言 Wire SSOT | **`rfc-design-governance` §5.1**（跨语言契约收敛至 Layer 0 `aether`） |
| **NG-3** | ❌ **严禁在生产管线手写低效几何循环**；核心拓扑、流形闭合、SH 与网格加载已收口至 Layer 0 **`@aether//geo` / `@aether//math`**（由 `synapse.bridge.aether_bridge` 绑定 `aether_geo` 与 `aether_metrics`）及 Python Oracle（`synapse.recon.geometry`），确保零外部依赖即可完成 CI 门禁；原外部 `vg-core` 已退役，重型四边面重拓扑由 `synapse.recon` 或 `@aether//tools:aether_geo_worker` 委托处理 | `@aether//geo` (`aether_geo`) + `synapse.recon` | **跨仓复用铁律** & 零外部强依赖原则 |
| **NG-4** | ❌ **严禁在 `synapse` 内直连 `asset-vault` 数据库/API 或硬编码存储凭证** | 通过 `JobBundle` 传入本地挂载路径或 Presigned URLs | **RFC 0039**（资产/算力解耦与自洽作业闭包） |
| **NG-5** | ❌ **严禁在桌面客户端（`grand-studio` / `scene-forge` / `asset-forge`）内直接 `import synapse` 拉起 PyTorch** | 客户端仅组装 JSON `JobBundle` 发往远端 `render-farm` | **RFC 0044 §3.1**（桌面端零重型 Python 依赖） |

> [!NOTE]
> **NG-1 落地执行**：原 `synapse.viewer` 本地 HTTP 预览服务器已彻底重构为纯静态自包含 HTML 报告导出器（`export_static_html`），零常驻服务进程，100% 恪守 NG-1 的“Server-side Zero-Python”红线。

---

## 3. 现状深度审计与 10 大问题纠偏清单 (Detailed Audit Findings)

### 🔴 P0 级（架构契约冲突与阻塞性缺陷）

#### [P0-1] FGPP SSOT 双头分裂与现存代码静默契约漂移
- **现状问题**：
  1. 在清理历史 `nexus` 引用时（提交 `194987c`），`synapse` 注释被改为 *"synapse is now the authoritative SSOT for the FGPP specification"*。但实际上根据 **RFC 0048**，原 `nexus//fgpp` 已正式迁入 Layer 0 **`aether/fgpp/include/aether/fgpp/fgpp_types.h`**，且已被 `caelum-core`（`fgpp_batch_session.cc`）、`fulgur` 与 `render-farm`（Go EXR 合成器）直接引用。Layer 0 C++ 绝不可能反向依赖 Layer 2 Python。
  2. **代码已发生严重静默漂移**：对比 `aether/fgpp/fgpp_types.h`（及 `DESIGN-0044-01`）与当前 [`python/synapse/fgpp/frame.py`](../../../python/synapse/fgpp/frame.py)：
     - **EXR 通道命名不一致**：`aether::fgpp` 规定了严格的 7 个逻辑组（如 `CameraLinearDepth.Z`、`WorldNormal.XYZ`、`DirectRadiance.RGB`）及按 ASCII 字典序排列的 **15 个 OpenEXR 标量通道**（`BaseColor.B/G/R`, `CameraLinearDepth.Z`, `Cryptomatte.ID`, ... 共 `34 Bytes/pixel`）；而 `frame.py` 使用 Python 属性名（`depth`, `direct_radiance`）写入 `metadata.json` 的 `channels` 字段，且完全缺失 OpenEXR 读写实现。
     - **`metadata.json` Schema 与矩阵主序冲突**：`DESIGN-0044-01` 与 `aether::fgpp::CameraFrameMetadata` 规定顶层字段为 `schema_version: "fgpp.v1.0"`、`total_frames`、`resolution`、`z_near_meters`、`z_far_meters`、`anchor_interval_frames: 48` 及逐帧 `is_physical_anchor`、**列主序（Column-Major）** `view_matrix_col_major` / `proj_matrix_col_major`；而 `frame.py` 输出 `version: "1.0"`、`num_frames`，存的是 **行主序（Row-Major）** `view_matrix` / `world_matrix`，且无锚点帧标记——直接对接 `caelum-core` 或 `fulgur` 会导致相机旋转转置、平移丢失！
     - **缺失核心物理守卫函数**：未实现 `linear_to_log_normalized_depth`、白模粗糙度下限校验（角色顶点数 $\ge 1500$ 且含独立四肢）以及 `Cryptomatte.ID` 禁止线性滤波（`allow_spatial_filtering = False`）契约。
- **纠偏决议**：
  - 明确分工：**`@aether//fgpp` 为全生态跨语言线格式（Wire Format）唯一 SSOT**；**`synapse.fgpp` 为 Python 端官方参考 SDK 实现**，通过自动化跨语言黄金契约测试（直接解析对比 `aether/fgpp/include/aether/fgpp/fgpp_types.h` 常量与 `caelum-core` 导出的真实 EXR 样本）保证 100% 字节级一致。

#### [P0-2] `synapse.pipeline` 职责定义越界，存在与 `narrative-rail` / `render-farm` 撞车风险
- **现状问题**：
  - `README.md` 与 `python/synapse/pipeline/__init__.py` 将 `pipeline` 描述为“5 阶段混合渲染生产管线编排调度”。但在生产架构中，阶段①（`scene-forge`/`film-studio`）、阶段③人工精修（`asset-forge`）、跨阶段异步持久化与 GPU 分配已由 **`narrative-rail`（Go）** 与 **`render-farm`（Go `NewHybridVideoRenderDAG`）** 承载。
- **纠偏决议**：
  - 将 `synapse.pipeline` 严格重定义为 **单机无状态阶段执行器 (`StageWorker`) + 离线评测串联器 (`BenchPipelineRunner`)**：
    1. 在生产环境：仅解析单阶段 `JobBundle`（如 `stage="fgpp_to_video"`、`stage="surgical_composite"`、`stage="style_extract"`），无数据库、无队列、无长连接；
    2. 在评测环境：在本地或 `ubuntu24` 串联跑通 `Synapse-Bench` 的“正向条件生成 → 逆向重建/合成 → 指标打分”闭环。

#### [P0-3] 逆向重建与去光照模块存在与上游仓库重复造轮子风险
> **[Horizon 15 / PR-RU09 状态注记]**：下文中早期审计提及的 `vg-core` 以及 `caelum-core` 中的 `computeDelightPrior` / `SubFrustumMaskBaker` 均已正式退役并由上游/Layer-0 能力替代：L2 SH 与 `meshoptimizer` 简化/网格 IO 已下沉收敛至 **`@aether//geo` (`aether_geo`)**，可微光栅与 3DGS SSBO 已接入 **`fulgur` (`diff_raster`, `GaussianSplatPass`, `FgppPackager`)**，Offline Path-Traced FGPP 已接入 **`caelum.engine.FGPPBatchSession`**，`SynapseReconBackend` 与 Python Oracle 作为独立参考基准保留。

- **现状问题**：
  - 原 `RFC 0059` §5 规划在 Python 中实现几何重建、物理比值+残差去光照、多视角材质提取与运动蒸馏，而在拆出 `synapse` 时甚至遗漏了 `inverse` 与 `hitl` 目录。与此同时，（历史上）`vg-core` 与 `caelum-core`（已退役的 `computeDelightPrior` / `SubFrustumMaskBaker`）曾承载同类原生算子。
- **纠偏与终态决议**：
  - 通过薄桥接层 `synapse.bridge`（`aether_bridge` / `caelum_bridge` / `fulgur_bridge` / `foundary_client`）统一委托 `@aether` / `fulgur` / `caelum-core` 原生能力与 `foundary` 容器服务（`TRELLIS` / `GVHMR` / `SAM2`），不再引用已退役的 `vg-core` 或 `caelum` 废弃算子。
  - **永久留存白名单（`SYNAPSE-ONLY`）**：`render_core/rasterizer.py`（零 GPU 测试替身）、`recon/tracking.py`、`recon/multiview.py`、`recon/loop/texture_extractor.py`、`recon/gltf_splat.py`、`recon/usd_packager.py`、`render_core/{pyramid,morphology}.py` 以及 `adapters/`、`composite/`、`refine/`、`rsi/`、`training/`、`inspect/`、`bench/` 永久保留在 `synapse`（详见 [ARCHITECTURE.md](../../ARCHITECTURE.md#35-禁止迁出白名单synapse-only-architectural-allowlist--horizon-15-locked)）。
  - 强制内置 **RFC 0044 §4.4 白模反投防呆门禁**：在 Track B（粗白模流）下，严禁直接将生成视频反投回粗糙白模 UV，必须先经过 `Gen3D` 高模生成 + 重拓扑步骤后才允许进入贴图烘焙。

#### [P0-4] `synapse.style` 与生态 `StyleProfile`（RFC 0043）及 ACEScg 色彩空间（RFC 0058）脱节
- **现状问题**：
  - 原 `RFC 0059` §6 设计了孤立的扁平 `StyleDescriptor` 与私有 `RenderOverrides`，未对齐 `@aether//style`（`DESIGN-0043-01` 四层 `StyleProfile`：L1 Shading / L2 MaterialRemap / L3 PostProcess / L4 Step），也未遵循 `DESIGN-0044-02` §3.3 的 **LDR → 逆色调映射（Inverse Tonemapping）→ ACEScg 线性 HDR** 物理合成规范。
- **纠偏决议**：
  - `StyleDescriptor` 必须内建色彩空间元数据（默认工作空间 `ACEScg`，显示空间 `sRGB`），并提供无损双向映射器 `to_aether_style_profile()` / `to_usd_overrides()`，使提取出的色温、曝光、主光方向、粗糙度偏置、3D LUT、胶片颗粒能直接被 `fulgur` 与 `caelum-core` 原生加载。

---

### 🟠 P1 级（工程实现缺陷与协议细节失配）

#### [P1-5] 防静默失败三问核对：6/8 子模块当前为空桩
按 `rfc-design-governance` **防静默失败三问（存在问、接线问、执行问）** 核对当前代码库（共 2,277 行）：

| 子模块 | 存在状态 | 接线状态 | 执行状态 | 真实就绪评估 |
| :--- | :---: | :---: | :---: | :--- |
| `synapse.bench` | ✅ 4 个文件 (1,346 行) | ⚠️ `conditions` 未接入 `camera` | ✅ 33 个单测通过（含 4 处边界 Bug） | 🟡 **M0 原型可用（需修 Bug）** |
| `synapse.fgpp` | ⚠️ 仅内存类 `frame.py` (192 行) | ❌ 无 EXR 读写，Schema 漂移 | ⚠️ 仅测了内存构造与私有 JSON | 🔴 **仅骨架（未与 C++ 互通）** |
| `synapse.adapters` | ❌ 仅 1 行空文档字符串 | ❌ 未接线 | ❌ 无可执行逻辑 | ⚪ **空桩 (`Stub`)** |
| `synapse.pipeline` | ❌ 仅 1 行空文档字符串 | ❌ 未接线 | ❌ 无可执行逻辑 | ⚪ **空桩 (`Stub`)** |
| `synapse.style` | ❌ 仅 1 行空文档字符串 | ❌ 未接线 | ❌ 无可执行逻辑 | ⚪ **空桩 (`Stub`)** |
| `synapse.composite` | ❌ 仅 1 行空文档字符串 | ❌ 未接线 | ❌ 无可执行逻辑 | ⚪ **空桩 (`Stub`)** |
| `synapse.metrics` | ❌ 仅 1 行空文档字符串 | ❌ 未接线 | ❌ 无可执行逻辑 | ⚪ **空桩 (`Stub`)** |
| `synapse.cli` | ❌ 仅 4 行 `print("synapse CLI")` | ⚠️ `pyproject.toml` 已注册入口 | ❌ 无子命令与退出码实现 | ⚪ **空桩 (`Stub`)** |

#### [P1-6] `Wan 2.1` 3D Causal VAE 帧数法则 (`T = 4k + 1`) 与 48 帧物理锚点失配
- **现状问题**：
  - Tier-1 主力基座 `Wan 2.1` 采用 $4 \times 8 \times 8$ 3D 因果 VAE，要求输入总帧数满足 $T = 4k + 1$（如 `17, 33, 49, 81, 97, 121`），从而精确映射为潜空间时间步 $\tau = 1 + (T - 1)/4$；同时 RFC 0044 §4.2 要求每 **48 帧** 注入物理锚定帧（即帧索引 `0, 48, 96` 恰好对应 $T = 97$ 帧！）。
  - 当前 `data/scenarios/*.json` 与 `camera.py` 默认帧数全部设为 `120`、`90` 或 `8`（均不满足 $4k+1$），进入 `Wan 2.1` 时会触发尾部截断或重复填充，导致潜空间光流积分 $\mathcal{W}_{\tau \to \tau'}^{\text{latent}}$ 与帧级锚点错位。
- **纠偏决议**：
  - 标准连续镜头基准帧数统一调整为 **`97` 帧**（24fps 下约 4.04 秒，$\tau = 25$，完美对齐 `0 / 48 / 96` 三个物理锚点帧）或短镜头 **`49` 帧**（`0 / 48` 双端物理锚点）；离散多视角重建（如 `sparse_8view`）在 `Scenario` 中显式标记 `temporal_mode: "discrete_views"` 与 `temporal_mode: "continuous_clip"` 区分处理。

#### [P1-7] 现存 `synapse.bench` 代码中的 4 处具体实现缺陷（已定位，列入 Phase M1 首要修复）
1. **环绕轨迹首尾帧重合 Bug**（`bench/camera.py:114`，已迁至 [`render_core/camera.py`](../../../python/synapse/render_core/camera.py) 修复）：
   `_generate_orbit` 使用 `t = i / max(num_frames - 1, 1)` 计算方位角。当 `azimuth_range_deg = 360.0` 时，第 `0` 帧（`0°`）与最后一帧（`360°`）相机位姿 **100% 重合**！这不仅导致 `t1_rigid_sphere_sparse.json`（`num_frames=8`）实际只有 **7 个独立视角**（间隔 `51.4°` 而非 `conditions.py` 定义的 8 视角间隔 `45°`），还导致循环视频在接缝处停顿 1 帧。满圈 `360°` 应默认 `endpoint=False`（`t = i / num_frames`），部分圆弧（`< 360°`）才使用 `endpoint=True`。
2. **天顶/天底奇异矩阵崩溃 Bug**（`bench/camera.py:50`，现位于 [`render_core/camera.py`](../../../python/synapse/render_core/camera.py)）：
   `_look_at` 中固定 `up = [0, 1, 0]`，当 `_generate_arc` 仰角达到 `±90°` 时，`forward` 与 `up` 共线，`np.cross(forward, up)` 退化为零向量，随后 `bench/camera.py:73` 的 `np.linalg.inv(view)` 直接抛出 `LinAlgError: Singular matrix`。需引入共线检测与备用正交 `up` 轴（如 `[0, 0, 1]` 或局部切向连续标架）。
3. **渲染条件因子与轨迹生成器断联 Bug**（`bench/camera.py:308-314`，现位于 [`render_core/camera.py`](../../../python/synapse/render_core/camera.py)）：
   `generate_cameras(scenario)` 完全忽略了 `scenario.conditions`！在场景 JSON 中配置 `{"F01_viewpoint": "L3", "F08_scale": "L2", "F09_dof": "L3"}` 不会改变生成的相机帧数、距离倍率（`camera_distance_multiplier`）或景深光圈（`aperture`），且 `Scenario.from_dict` 未校验非法因子键名。
4. **非 Editable 安装时场景目录寻址失效 Bug**（[`scenario.py:168-171`](../../../python/synapse/bench/scenario.py#L168-L171)）：
   `_scenarios_dir()` 通过 `Path(__file__).resolve().parent.parent.parent.parent / "data" / "scenarios"` 硬编码回溯源码仓库根目录。一旦在 `foundary` 容器中通过 `pip install .`（wheel 包）安装，`data/scenarios` 既未被打包进 wheel，路径也会指飞到 `/usr/local/lib/data/scenarios`，导致 `list_scenarios()` 静默返回空列表 `[]`！必须迁移至包内资源 + `importlib.resources` 并开启严格存在性断言。

#### [P1-8] 角色白模粗糙度下限（Coarseness Floor）数据集与门禁缺失
- **现状问题**：
  - 当前仅有简单几何基元（立方体、球、圆柱、圆环、平面）。根据 RFC 0044 §4.1，T2/T3 动态角色场景严禁用球/柱体拼凑角色，必须满足顶点数 $\ge 1500$ 且具备独立躯干四肢铰接结构（Humanoid-53 代理网格），否则扩散模型会产生“贴皮假人”伪影。

---

### 🟡 P2 级（Agent 友好度、治理文档与工程规范）

#### [P2-9] Agent-Friendly 仓库基础设施缺失
- 缺少根级 `AGENTS.md`（及 `CLAUDE.md` 软链），未声明测试优先调度至云端主力机 `ubuntu24` 的铁律；
- 缺少 PEP 561 `py.typed` 标记文件与 `mypy --strict` / `ruff` 门禁配置；
- CLI 缺少 `--json` 机器可读输出模式、确定性退出码（`0` 成功 / `10` 参数与契约校验错误 / `20` 资产或 EXR 缺失 / `30` GPU 或推理后端不可达 / `40` HITL 15 分钟熔断触发）以及结构化 `agent_fix_hint`；
- 缺少无需 40GB 模型权重的 CPU 确定性 `MockVideoAdapter`，若不补齐则无法在常规 CI 上做端到端管线回归。

#### [P2-10] 文档中残留已收敛/重命名的历史仓库术语
- `README.md` 仍引用已升级收敛的 `StageForge`（按 RFC 0052 现已统一升级为 `scene-forge`，原 `moldforge`/`glazeforge`/`castforge` 已收敛为 `asset-forge`，原 `grandforge` 已正名为 `grand-studio`，原 `transmute`/`actor-core`/`cg-recon`/`reverse-render` 已合并为 `vg-core`）。

---

## 4. 重构后的 Synapse 目标模块全景

修正上述 10 项问题后，`synapse` 的最终模块职责与上下游契约锁定如下：

```text
synapse/
├── AGENTS.md                        # Agent 与开发者最高行为准则 (含 CLAUDE.md 软链)
├── README.md                        # 项目总览、边界声明与快速导航
├── pyproject.toml                   # 包构建、严格类型检查与可选依赖分层 (core/image/metrics/gpu/dev)
├── docs/
│   ├── AUDIT_AND_ARCHITECTURE.md    # 整体目标审查与跨仓边界定界报告 (本文档)
│   └── IMPLEMENTATION_PLAN.md       # 全景可落地工程实施计划 (M1-M32, 129 个原子 PR, v3.6)
├── python/synapse/
│   ├── py.typed                     # PEP 561 强类型包标记
│   ├── errors.py                    # 结构化错误码、退出码 (0/10/20/30/40) 与 agent_fix_hint
│   ├── fgpp/                        # 镜像 @aether//fgpp Wire SSOT 的 Python SDK
│   │   ├── schema.py                # 15 标量 EXR 通道常量、34B/px 校验、Log-Depth、Coarseness Floor
│   │   ├── frame.py                 # CameraParams (支持行列主序无损互转)、FGPPFrame、FGPPSequence
│   │   ├── io.py                    # OpenEXR 2.0 多通道读写 (Cryptomatte Nearest 保护 + memmap)
│   │   └── torch_bridge.py          # NumPy <-> PyTorch DLPack 零拷贝张量桥接
│   ├── adapters/                    # 视频生成模型双轨统一适配器 (RFC 0044 §4.2)
│   │   ├── base.py                  # VideoModelAdapter 抽象基类、VideoResult 与注册表
│   │   ├── mock.py                  # 零 GPU 确定性合成视频与可控伪影注入器 (供 CI 回归)
│   │   ├── scheduler.py             # 48 帧锚点调度、96f/16f 滑窗、3D Causal VAE 光流积分池化
│   │   ├── wan.py                   # Tier-1 白盒: Wan 2.1 14B + ControlNeXt/VACE + 软光流偏置
│   │   └── cloud.py                 # Tier-2 黑盒: Seedance 2.5 / Kling 1.5 / Veo 锚定帧降级适配
│   ├── style/                       # 风格提取、ACEScg 色彩对齐与 RFC 0043 StyleProfile 映射
│   │   ├── descriptor.py            # StyleDescriptor 数据结构与序列化
│   │   ├── aces_color.py            # LDR <-> Linear sRGB <-> ACEScg 逆色调映射与色度学转换
│   │   ├── extractor.py             # histogram_optical & fgpp_intrinsic 光照/色调提取器
│   │   └── profile_mapper.py        # 1:1 导出 @aether//style StyleProfile (YAML/JSON) & USD 覆盖
│   ├── composite/                   # 3D+SAM2 局部手术刀合成 (RFC 0044 §4.3)
│   │   ├── detector.py              # 穿模、闪烁、浮空穿地异常区域自动检测
│   │   ├── mask.py                  # 3D 掩膜 ∪ SAM2 掩膜 + 光流运动膨胀算子
│   │   └── blend.py                 # 16px 环带 CIE LAB 直方图匹配、时域泊松融合、Cryptomatte 引导滤波
│   ├── bridge/                      # 跨库/跨容器薄桥接层 (严禁在此重写 C++ 核心算法)
│   │   ├── vg_bridge.py             # 零拷贝调用 vg-core (去光照/Graph-Cut/重拓扑/Humanoid-53 IK)
│   │   ├── foundary_client.py       # 调用 foundary 托管的 TRELLIS / Hunyuan3D / SAM2 / GVHMR 契约
│   │   └── hitl.py                  # CommandIR 五元组序列化与 15 分钟人工精修熔断器状态机
│   ├── metrics/                     # 四维跨模态评测指标体系
│   │   ├── temporal.py              # temporal_warp_error, flicker_score, fvd
│   │   ├── fgpp_fidelity.py         # depth_rmse, normal_angular_error, flow_endpoint_error
│   │   ├── roundtrip.py             # chamfer_mm, volume_breathing, foot_sliding_cm, bone_drift
│   │   └── style_consistency.py     # ciede2000, light_dir_error_deg, tone_curve_rmse, hist_inter
│   ├── pipeline/                    # 无状态单步 Worker 与离线基准串联器 (非服务端编排器)
│   │   ├── bundle_worker.py         # 消费 RFC 0039 JobBundle 执行容器内单阶段计算任务
│   │   └── bench_runner.py          # Synapse-Bench 本地/CI 全链路往返评测驱动器
│   ├── bench/                       # Synapse-Bench 评测数据集、条件因子与 HTML 报告
│   │   ├── scenario.py              # T1-T5 Scenario 模型 (内置包资源寻址 + temporal_mode)
│   │   ├── conditions.py            # 11 维 × L1-L4 正交渲染条件因子及相机/场景参数绑定
│   │   ├── camera.py                # 6 类轨迹生成 (修复 360° endpoint 与 ±90° 奇异点)
│   │   ├── procedural.py            # 基础几何基元 + Humanoid-53 (>=1500 顶点) 铰接代理白模
│   │   ├── registry.py              # 按需拉取重型测试资产 (SHA256 强校验 + 本地缓存)
│   │   └── report.py                # 自包含 HTML 评估仪表盘与差分热力图生成
│   ├── cli/                         # CLI-First 工具链 (--json, 确定性退出码, agent_fix_hint)
│   │   └── __init__.py              # `synapse` (fgpp/worker/lora/inspect/rsi) 与 `synapse-bench`
│   ├── generators/                  # [v1.1 整合规划] 已有软光栅数据集生成器 → PR-01 整合至 bench/
│   │   ├── rasterizer.py            # 多通道 FGPP 软光栅核心 → bench/rasterizer.py
│   │   ├── dataset.py               # 多角度数据集生成 → 有价值部分迁入 bench/
│   │   └── visualizer.py            # 接触表可视化 → 迁入 viewer/ 或 bench/
│   ├── models/                      # [v1.1 整合规划] 已有 3D 模型加载器 → PR-01 整合至 bench/
│   │   ├── asset.py                 # 资产数据模型 → bench/model_loader.py
│   │   └── loader.py                # glTF/OBJ 加载 → bench/model_loader.py
│   └── viewer/                      # [已收敛] 纯静态自包含 HTML 报告导出器 (Zero-Server，无常驻微服务)
│       ├── server.py                # 本地数据集预览 HTTP 服务（仅开发调试用途，绑定 127.0.0.1）
│       └── static_html.py           # 自包含 HTML 单页预览模板
├── data/scenarios/                  # T1-T5 标准化场景定义 JSON (同步挂载进 wheel package-data)
└── tests/                           # 单元测试、@aether//fgpp 跨语言黄金契约测试与 Mock E2E 测试
```

> **v2.0 全域统一目录树（含 Phase M5–M8 扩展模块 `lora/`、`inspect/`、`rsi/`、`telemetry/` 与 `tools/data-inspector/`）**：详见 **[docs/DESIGN_REVIEW_AND_ALIGNMENT.md](DESIGN_REVIEW_AND_ALIGNMENT.md) §3**。

---

## 5. Synapse 2.0 系统设计增强与工业级鲁棒性演进

为确保从原型研发向工业级生产环境平稳演进，针对长视频时序生成、极端拓扑形变、显存 OOM 弹性容错与跨语言黄金守卫等深水区挑战，全系统正式确立 **[docs/DESIGN_SYSTEM_ENHANCEMENT.md](../../DESIGN_SYSTEM_ENHANCEMENT.md)** 作为架构级增强规范：

1. **长镜头因果流式切片 (`Causal Latent Streaming`)**：以 $W=97$ 因果滑动窗口、$S=64$ 步长与 $\Delta=33$ 帧因果重叠带打破显存限制，采用 Sigmoid 因果退火实现长视频无缝融合；
2. **拓扑突变检测与自适应重锚定 (`Topological Discontinuity Protection`)**：通过几何-光学梯度突变指数 $\kappa_{\text{frame}}$ 实时检测网格剧烈变形与遮挡，动态插入物理强锚点并重置光流累积，彻底消除局部伪影；
3. **跨语言 Wire Guard 自动化契约守卫 (`Wire Guard Codegen`)**：从 Layer 0 `@aether//fgpp`（`fgpp_types.h`）自动生成 Python 强类型 Schema，通过 CI 黄金断言 100% 锁死 15 通道 ASCII 字典序与 34B/px 布局；
4. **显存前瞻预测与三级自适应弹性降级 (`Proactive OOM Defense`)**：解析式精确建模 DiT 峰值显存，自动触发空间 Tiling 或短因果窗口降级，消除未捕获的 CUDA OOM 崩溃；
5. **双曲正切软肩逆色调映射 (`Soft-Knee HDR Regularization`)**：对极端高光执行连续软钳位，确保线性 ACEScg 辐射能量守恒，杜绝 NaN/Inf 浮点污染；
6. **全链路 W3C 分布式追踪与 Agent 自愈闭环 (`Unified Telemetry`)**：贯穿 `traceparent` / `tracestate`，统一确定性退出码 `0/10/20/30/40` 并输出标准化 `agent_fix_hint`。

---

## 6. 行业成熟流水线对比、核心差距与当前范围内的代偿性架构设计

对标 Wonder Studio、Unreal Engine 5、Runway Gen-3 与 TRELLIS 等行业成熟生产体系，本系统客观剖析六大核心差距（底模先验、几何度量控制、双向往返闭环误差累积、DCC 视口交互、工业抗压覆盖、基础代码成熟度），并正式确立 **[docs/DESIGN_INDUSTRY_GAP_AND_COMPENSATION.md](../../DESIGN_INDUSTRY_GAP_AND_COMPENSATION.md)** 作为当前工程范围内的代偿性架构设计基线：

1. **合成数据反哺飞轮 (`Synthetic Data Loop`)**：以 `fulgur` 毫秒级 15 通道 FGPP 生成无穷成对数据，通过 5 维解耦 LoRA 定向提升开源 DiT 的几何服从度，绕开通用千万卡底模军备竞赛；
2. **48 帧物理强锚点与因果光流积分 (`Physical Anchors & Latent Flow Warping`)**：以 48 帧硬性重置截断误差累积，以 $W=97, S=64, \Delta=33$ 因果滑动窗口突破时间限制；
3. **同位解耦多通道与 Visual Jev 强类型质检门禁 (`Decoupled Macro Jev QA`)**：视锥微距放大聚焦，百毫秒 Logits 校准置信度，守死 RFC 0044 §4.4 反投防呆门禁；
4. **双曲正切软肩逆色调映射 (`Soft-Knee HDR Guard`)**：软约束最大辐射度在 12.0 内，保持全链路 ACEScg 辐射能量守恒，杜绝高光溢出与 NaN/Inf 浮点污染；
5. **无状态自洽作业闭包与自愈总线 (`Stateless JobBundle & Remediation Bus`)**：坚守 Rule 11（Server-side Zero-Python），确立 `0/10/20/30/40/50` 确定性退出状态码与可操作 `agent_fix_hint`；
6. **现存具体工程实现缺陷修补规范 (`Concrete Defect Remediation`)**：全量锁死 `camera.py` 360° 环绕无重复、仰角 $\pm 90^\circ$ 正交非奇异、Conditions 因子绑定、Wan 2.1 $T=4k+1$ 与 Wheel 打包资源多级寻址规范。

---

## 7. 全域架构对齐、重构后审计与分阶段落地总纲 (`v3.6` Master Plan — ✅ Sealed)

针对多篇专项设计与重构演进过程中产生的跨文档契约对齐与架构硬化问题，全仓通过以下四层治理体系完成架构收口与原子化排期：

- **全域设计审查与契约对齐总纲**：**[docs/DESIGN_REVIEW_AND_ALIGNMENT.md](DESIGN_REVIEW_AND_ALIGNMENT.md)**（识别并解决 `RV-01` ~ `RV-17` 共 17 项关键架构决议，锁定唯一目录树、双入口 CLI 语法、`JobBundleWorker` 契约与三级分级评测门禁）。
- **重构后全库架构与技术债务深度审计报告**：**[docs/audits/AUDIT-POST-REFACTOR-2026-11.md](AUDIT-POST-REFACTOR-2026-11.md)**（针对 Horizon 1–3 全量代码基线的多维 AST 静态审计与技术债务诊断）。
- **全景三十二阶段 129-PR 实施总计划 (`v3.6` ✅ Sealed)**：**[docs/IMPLEMENTATION_PLAN.md](../../IMPLEMENTATION_PLAN.md)** 与 `docs/plans/` 下的 11 份精细化子计划（覆盖 `M1`–`M32`，共 `129` 个可独立合入的原子 PR，Horizon 1–8 全部完成）。
- **重构后解耦与工程硬化子计划**：**[docs/plans/PLAN-M13-M16-POST-REFACTOR-REMEDIATION.md](../plans/PLAN-M13-M16-POST-REFACTOR-REMEDIATION.md)**（覆盖 M13–M16 共 14 个原子 PR，全面落实防静默失败清零、包级 DAG 解耦、原生多边形算子修复与严苛 CI 门禁）。

---

## 8. RFC 编号对照与仓内专项规约说明 (RFC Specification Registry)

为消除仓内专项 RFC（`SYN-RFC-0060 ~ 0063`）与生态顶层标准（`all-overview/rfcs/`）之间的混淆，特明确以下定界与上下游对应关系：`SYN-RFC-0060 ~ 0063` 均为 Synapse 仓内专用领域架构规约（Domain-Specific RFCs），非生态全局顶层 RFC 编号，其设计承接并对齐生态顶层标准（如 RFC 0039 `JobBundle`、RFC 0044 神经-物理混合管线）：

| 仓内专项规约 | 规约文档文件名 | 权威状态 | 核心规约职责与生态标准承接 |
|---|---|---|---|
| `SYN-RFC-0060` | [SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md](../../SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) | Accepted | 真实视频逆向 3D 动态数字孪生与联合反演架构规范（承接 RFC 0044 §4.1/§4.4 反投防呆与 3D 重建） |
| `SYN-RFC-0061` | [SYN-RFC-0061-LOCAL-REFINEMENT-AND-MULTI-MODEL-FUSION.md](../../SYN-RFC-0061-LOCAL-REFINEMENT-AND-MULTI-MODEL-FUSION.md) | Accepted | 局部解剖智能修正、多模型协同融合与手术刀逆向缝合规范（承接 RFC 0044 §4.2 局部精修与 ForgeKit） |
| `SYN-RFC-0062` | [SYN-RFC-0062-INVERSE-RENDERING-AND-3D-NEURAL-CLOSED-LOOP.md](../../SYN-RFC-0062-INVERSE-RENDERING-AND-3D-NEURAL-CLOSED-LOOP.md) | Accepted | 3D 动画引导生成、可微逆向渲染与局部修补双向闭环设计规范（承接 RFC 0039 容器作业与 RFC 0044 闭环） |
| `SYN-RFC-0063` | [SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md](../../SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md) | Accepted (v1.1) | 质量保障、测试验证机制与行业横向评测基准规范（承接 Horizon-5 落地与 4 轨道行业评测） |


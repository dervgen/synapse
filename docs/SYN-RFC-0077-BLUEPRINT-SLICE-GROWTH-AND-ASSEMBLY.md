---
type: RFC
rfc_id: "SYN-RFC-0077"
rfc_status: Implementing
title: "SYN-RFC-0077: 基于 2D 线框蓝图的 512 层切片生长、语义布线重拓扑与多部件组装建模规范 (BlueprintAssembly-v1)"
description: "定义基于 Nano Banana 3 生成的多视角消隐线框、4K Contact Sheet 关键切片与 4 色语义布线基准图，在 aether -> synapse -> forgekit -> asset-forge 四仓实现单/三轴 512 层体素 SDF 生长、规则部件原生 Quad Lofting、2D->3D 折痕与循环边引导四边面重拓扑，以及面向人体/复杂资产的多部件高分辨率独立生成与四大组装连接器（躯干/手臂/手掌无缝焊接、确定性对称镜像、独立头发 HairGroom 吸附防穿模、刚性挂点装配）的顶层架构契约与防呆红线。"
tags: [synapse, rfc, 3d_modeling, blueprint, slice_sdf, retopology, assembly, hair_groom, nano_banana_3, forgekit, asset_forge]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-11"
author: "DervGen 3D 重建与数字人工具链架构组"
stale_after: "2028-12-10T00:00:00Z"
related_repos: [synapse, aether, forgekit, asset-forge, fulgur]
sources:
  - resource: "PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
    title: "PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY: 5-Phase 14-PR 跨仓原子实施计划"
  - resource: "guide-nano-banana3-blueprint-assembly-sop.md"
    title: "Nano Banana 3 多视角线框、4K Contact Sheet 切片与分件组装出图手册"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
  - resource: "guide-nano-banana3-web-eval-data-and-plan.md"
    title: "Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划"
  - resource: "SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md"
    title: "SYN-RFC-0071: ReconBench-v1"
  - resource: "SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md"
    title: "SYN-RFC-0074: HairGroomPack-v1"
---
# SYN-RFC-0077: 基于 2D 线框蓝图的 512 层切片生长、语义布线重拓扑与多部件组装建模规范 (`BlueprintAssembly-v1`)

> **Namespace Alias**: `SYN-RFC-0077` (repo-local design RFC for `synapse` & cross-repo blueprint modeling workflow). Not to be confused with any ecosystem-canonical `all-overview/rfcs/0077` document.

- **RFC 编号**: `SYN-RFC-0077`（`v1.0`）
- **标题**: 基于 2D 线框蓝图的 512 层切片生长、语义布线重拓扑与多部件组装建模规范 (`BlueprintAssembly-v1`)
- **状态**: `Implementing`（四仓主干已落地；Nano Banana 3 实践审查与 SOP/契约纠偏见 [review-nano-banana3-practices-and-adoption.md](review-nano-banana3-practices-and-adoption.md)）
- **创建日期**: `2026-12-10`
- **最后修订**: `2026-12-11`
- **发起方**: DervGen 3D 重建与数字人工具链架构组
- **三层治理导航**:
  - **Layer A (本 RFC — 理想目标与跨仓契约)**: `SYN-RFC-0077`
  - **Layer C (可落地实施计划)**: [PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md](PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md)（5 Phases · 15 Atomic PRs）
  - **操作手册与 Prompt 模板**: [guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md)
  - **黄金测试集合与题库**: [BlueprintBench-v1 README](../benchmarks/blueprint_bench/README.md) · [Nano Banana 3 10 例 Prompt 题库](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml) · [测试集清单 `manifest_v1.json`](../benchmarks/blueprint_bench/manifest_v1.json)
- **前置规范衔接**: [DESIGN_3D_MODELING_PIPELINE_PANORAMA.md](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md) · [guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md) · [SYN-RFC-0071](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · [SYN-RFC-0074 (`HairGroomPack-v1`)](SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md) · [DESIGN_FORGEKIT_ANATOMICAL_REFINE_TOOLING.md](DESIGN_FORGEKIT_ANATOMICAL_REFINE_TOOLING.md)
- **关联核心仓库**: `aether`（Layer 0）、`synapse`（Layer 2.5）、`forgekit`（Layer 2.5）、`asset-forge`（Layer 3）

---

## §1 摘要 (Summary)

多模态高分辨率生图模型（如 Google Nano Banana 3 Web / AI Studio）已具备生成**多角度正交消隐线框、多截面切片图与语义布线提示图**的极高视觉能力。本提案在现有 [guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md)（偏评估造数与贴图）的基础上，将其系统化拓展至 **可控 3D 几何起型、拓扑布线与多部件组装建模**，并原生落地于 `forgekit` / `asset-forge`：

1. **抗抖动 512 层切片生长范式**：以**单张 4K Contact Sheet（`4×4` 16 层或 `8×8` 64 层关键切片，支持单轴与 X/Y/Z 三轴互锁）**替代直接逐张生 512 图，经正交视图外包络反锁去抖后，由 2D 有符号距离场（EDT）插值上采样至 **512 层连续 SDF 体积栈**，在 `asset-forge` 提供 `0 → 511` 逐层生长预览与关键帧切片交互修型。
2. **语义布线引导与双模式拓扑成模**：从 4 色语义布线图提取 3D 折痕、关键循环边与 UV 接缝引导曲线（`TopologyGuideBundle`），驱动 `@aether//geo` 的 Guided QuadriFlow 重拓扑；同时对臂/腿/器皿等单连通规则件提供**原生全四边面扫掠（`QuadLoft`）**引擎。
3. **分部件高精度独立生成与四大组装连接器**：允许将人体/复杂英雄资产拆分为独立局部包围盒与独立切片主轴（如躯干、头部、左臂、高精 0.39mm 左手、独立非水密头发、服饰配饰），通过 `SeamLoopBridge` / `SdfSmoothUnion`（无缝焊缝）、`MirrorSocketClone`（确定性左右对称）、`ScalpSurfaceAttach`（复用 `HairGroomPack` 头皮吸附零穿模）与 `RigidSocketMount` 组装为统一可绑定资产。
4. **原生 `forgekit` / `asset-forge` 闭环**：严守无重型 Python 前端、零 Three.js（统一 `@dervgen/fulgur-wasm` WebGPU）与 `CommandIR` 非破坏事务栈铁律，通过 Go `forgekit-gateway` (`:8086`) 与 MCP `asset_blueprint_*` / `asset_assembly_*` 工具向美术师与 AI Agent 双轨开放。

---

## §2 背景与现状痛点 (Context & Problem Statement)

当前基于单图/多视角 RGB 的生成式 3D 重建流水线（`TRELLIS.2-4B`、`Hunyuan3D-2mv`、`VGGT-1B`）在生产级角色与硬表面建模中存在四类结构性痛点：

| 痛点级别 | 现状缺口 | 根因分析 |
| :---: | :--- | :--- |
| **P0** | **内腔、镂空与壁厚实心化塌陷** | 外部 RGB 视角对遮挡凹腔、指缝间隙与机械内部结构信息严重不足，隐式场倾向生成实心团块。 |
| **P0** | **整人单一尺度导致手/脸分辨率崩溃** | 对 1.75 m 整人做全局 512 体素切片时步进达 `3.4 mm`，直径 `12–16 mm` 的手指必然粘连成“手套”；头发与皮肤混合重建会产生不可用的“实心头盔”。 |
| **P1** | **AI 网格为三角汤，无法直接蒙皮/展 UV** | Marching Cubes 产物缺乏关节循环边（Edge Loops）与锐边折痕（Creases）；上游 `aether_geo_worker --algorithm quadriflow` 仍为 `NEG-100-08` stub。 |
| **P1** | **直接让 2D 生图模型生成 512 张独立切片必然抖动崩溃** | 2D 扩散模型分 512 次独立前向推理无法保持 `0.2%` 高度步进的亚像素一致性，直接堆叠会出现严重 Z 轴锯齿、平移错位与悬挑水平面撕裂。 |

---

## §3 总体架构设计 (Architecture Proposal)

### 3.1 四仓单向依赖拓扑（严守 `R-ARCH-01`）

```mermaid
flowchart TB
    subgraph SRC["0. 蓝图基准输入 (Nano Banana 3 Web / 手工图包)"]
        PACK["AssemblyBlueprintPack v1.0\n宏观全身参考 + 分部件正交消隐线框\n+ 4K Contact Sheet 关键切片 + 4色语义布线 + 头发独立图"]
    end

    subgraph AET["Layer 0 · aether (C++20 契约 SSOT 与生产几何核)"]
        AET_IR["@aether//asset_ir\nBlueprintAssemblyIR / WearableSlot / HierarchyTier SSOT"]
        AET_GEO["@aether//geo:aether_geo_worker\nGuided QuadriFlow (折痕/循环边锁) + 局部 SDF Smooth-Union 焊缝 + 流形硬检"]
    end

    subgraph SYN["Layer 2.5 · synapse (无状态算法 SDK · 5-Tier DAG)"]
        ING["Tier 2: recon/blueprint/ingest.py\nContact Sheet 切格 + 外包络去抖 + NEG-BP01..03 体检"]
        GROW["Tier 2: recon/blueprint/slice_sdf.py & quad_loft.py\n单/三轴 512层 SDF 体积生长 + 规则件 QuadLoft"]
        GUIDE["Tier 2: recon/blueprint/guide_project.py & retopo_bridge.py\n4色布线骨架化 -> 3D 表面 Raycast 曲线 -> Guided Remesh"]
        HAIR["Tier 2: recon/domains/hair_groom.py (已有复用)\n2D Gabor 方向场 -> strand_curves / hair_cards"]
        ASM["Tier 2: recon/blueprint/assembler.py\n4大连接器: SeamLoopBridge / SdfSmoothUnion / MirrorSocketClone / ScalpSurfaceAttach"]
        PACK --> ING --> GROW --> GUIDE --> ASM
        PACK --> HAIR --> ASM
        GUIDE --> AET_GEO
        ASM --> AET_GEO
    end

    subgraph FK["Layer 2.5 · forgekit (共享无头 TS + React 19 组件 + Go 网关)"]
        FK_IR["Level 2: @dervgen/forgekit-asset-ir\nblueprint-assembly-ir.ts (镜像 aether SSOT)"]
        FK_MC["Level 2: @dervgen/forgekit-mesh-core\nInterfaceRingSocket & 无头关键切片状态"]
        FK_BP["Level 3: @dervgen/forgekit-blueprint (新增包)\nOrthoRefPlanes / Slice512GrowthScrubber / KeyframeSliceCanvas / GuideOverlay / SocketGizmo"]
        FK_GW["Server: forgekit-gateway (Go :8086)\n/v1/blueprint/* & /v1/assembly/* 异步编排"]
        AET_IR -.-> FK_IR
        FK_IR --> FK_MC --> FK_BP
        FK_BP <--> FK_GW
        FK_GW <--> SYN
        FK_GW <--> AET_GEO
    end

    subgraph AF["Layer 3 · asset-forge (原生原子资产工坊 · Fulgur WebGPU)"]
        AF_UI["Blueprint & Assembly 工作台\n扩展 MeshHierarchy (Assembly/Part 树) + 512层生长条 + 接口焊接面板"]
        AF_BFF["Go Web Studio BFF (:8087) + MCP Server (asset_blueprint_* / asset_assembly_*)"]
        FK_BP --> AF_UI
        AF_UI <--> AF_BFF <--> FK_GW
    end
```

### 3.2 分部件独立精度与异构表达矩阵

| 部件角色 | 局部切片轴向 | 局部物理尺寸 | 512 层物理精度 | 推荐成模引擎 | 默认连接器与槽位 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **躯干主体 (`torso_base`)** | 局部 `Y` 轴 | `~0.80 m` | `1.56 mm` | `slice_sdf_512` + 布线重拓扑 | 根节点（暴露颈/肩/髋开放接口环 Socket） |
| **头部 (`head_main`)** | `Y` 或三轴 `XYZ` | `~0.26 m` | **`0.51 mm`** | `slice_triplanar_512`（或对接 `GNM-v3`） | `seam_loop_bridge` → `socket_neck_top` |
| **左臂 (`arm_l`)** | **沿臂骨主轴** | `~0.65 m` | `1.27 mm` | `slice_sdf_512` 或 `quad_loft` | `seam_loop_bridge` → `socket_shoulder_l` |
| **左手 (`hand_l`)** | **三轴 `XYZ`** | `~0.20 m` | **`0.39 mm`** | `slice_triplanar_512`（五指高精分离） | `seam_loop_bridge` / `sdf_smooth_union` → `socket_wrist_l` |
| **右臂 / 右手 (`arm_r`, `hand_r`)** | 自动继承左侧 | 同左侧 | 同左侧 | `mirror_clone`（复用 `mirror_mesh_x`） | 确定性翻转绕序与切线手性，挂接 `*_r` |
| **独立头发 (`hair_main`)** | 基于头皮 Proxy | 头颅局部 | 亚毫米发丝/发片 | 双轨：`hair_groom_pack`（发丝/发片）或 `hair_clumps`（风格化分块发簇） | **`scalp_surface_attach`**（`WearableSlot.HairScalp`）：发根吸附 + 颅骨零穿模，**严禁与皮肤布尔融合** |
| **服饰 / 鞋履 / 配件** | 单品局部轴 | 按单品 | 按单品 | 服饰强锁 `open_surface_allowed`；鞋履单脚镜像 | `rigid_socket_mount` / `WearableSlot.*` |

---

## §4 核心契约与技术原则 (Technical Principles & Contracts)

### 4.1 标准化蓝图包契约 (`AssemblyBlueprintPack v1.0`)
- **目录与主清单**：采用 `assembly_blueprint.v1.json` 描述装配树、母子 Socket 接口配对（复用 `forgekit-mesh-core` `normalizeSocketName` 约定 `socket_<name>`）、左右镜像映射与 `WearableSlot` 槽位；每个独立部件位于 `parts/<part_id>/part_manifest.v1.json`，遵循 `wireframe_blueprint_pack.v1` schema。
- **Contact Sheet 网格约定**：单张 `4K (4096×4096)` 无损 PNG 排布 `4×4`（16 格）或 `8×8`（64 格）均分网格（`4px #CCCCCC` 分隔框 + `1px #E8E8E8` 中心准星），生成时推荐直接将程序生成的空白 4K 网格底板 PNG 作为 `Ref 3` 锚定结构（`NB3-OPT-02`）；按自底向上从左至右顺序排布；每张关键切片强制以同部件正交视图的外轮廓包络反锁其 X/Z 边界与质心，再经 2D Signed EDT → PCHIP 单调样条插值上采样为 **512 层**连续 SDF 体积（预览档 `128` 供交互拖拽，精算档 `512` 供出模）。单格错位返修支持截取 `2×2` 邻域（`2048×2048`, 2K）做 `v1beta` Hard-Mask 单格重绘回贴（`NB3-OPT-03`）。
- **4 色正交语义布线槽**：`#000000` 主轮廓与基础四边面、`#FF0000` 硬折痕/分件线/接口断口、`#0066FF` 关键形变循环边（关节/腕/指节/眼眶）、`#00B84C` UV 接缝与对称中线；解析时按 HSV 连通域主色相投票而非逐像素硬阈值，规避抗锯齿混色。鉴于图生图不保证 100% 比特像素恒等（`NB3-FIX-01` / `RQ-02`），入库须对照同视角 `ortho_envelopes[view_id]` 校验外包络漂移（硬门禁 **`<= 0.05`**，阈值内确定性仿射对齐、超限退码 `10`）。

### 4.2 四大组装连接器语义契约
1. **`sdf_smooth_union`（体素阶段无缝融合）**：按配对 Socket 求解 `Sim(3)` 贴合，仅在接口 `±blend_radius_mm` 局部包围盒内做多项式 `smin(d1, d2, k)` 软融合并重提等值面，根除肩口/腕口/颈口台阶与自穿插。
2. **`seam_loop_bridge`（四边面双环拓扑桥接）**：在已重拓扑或 `QuadLoft` 部件的开放接口环（顶点数同为 `ring_vertex_count`，如腕口 `16`、肩/颈口 `24`）间执行最小扭转索引匹配与 Hermite 切向桥接，保留原有高质量布线与 UV 岛；颈首权重无缝兼容 `NeckHeadBlendConfig`。
3. **`scalp_surface_attach`（头发非水密零穿模装配）**：以已生成 `head_main` 为实时头皮 Proxy SDF，强制经 `HairGroomPack` 执行发根吸附（`G-HR-01`）与颅骨内腔外推（`G-HR-02`），保持独立 Primitive 与 `openpbr_hair_marschner` 材质槽。
4. **`mirror_socket_clone` & `rigid_socket_mount`**：左右对称肢体确定性镜像翻转绕序/切线手性并自动重命名 `*_l → *_r`；刚性件/配件复用 `HierarchyTier.Assembly` + `ArticulationJointIR` + `WearablePartMetadata`。

### 4.3 架构红线与防作弊门禁 (`NEG-BP01 ~ NEG-BP08`)

| 红线 ID | 强制约束与验收准则 | 违例退出码 |
| :--- | :--- | :---: |
| **`NEG-BP01`** | **跨视角与切格对齐硬门禁**：正交视图间尺寸冲突 `> 8%` 或单格切片偏离外包络 `> 10%` 立即拒收，在 `--json` 的 `agent_fix_hint` 指明具体视图或 `(row, col)` 格号 | `10` |
| **`NEG-BP02`** | **透视线混叠与漏气拦截**：检出高密度背面透视线干扰或未闭合切片漏气超阈值时拦截，禁止静默产出破洞网格 | `10` |
| **`NEG-BP03`** | **ToS 反蒸馏与防污染锁**：Nano Banana 图包强制 `training_allowed=false` 且执行 2D `SimHash64` 检索（`dist < 6` 撞库拦截，复用 `_license_guard.py` 与 `decontam.py`） | `10` / `60` |
| **`NEG-BP04`** | **重拓扑严禁静默假绿 (`NEG-100-08`)**：`--strict-native` 下 `@aether//geo` Guided QuadriFlow 未就绪或失败时严禁静默回退无引导三角面 | `50` / `30` |
| **`NEG-BP05`** | **开放曲面与接口环免误封**：声明 `open_boundary_ring` 或 `open_surface_allowed`（待焊接腕/肩/颈口、服饰领口袖口）的端面严禁被体素算子自动封口 | `40` |
| **`NEG-BP06`** | **头发非水密隔离红线 (`SYN-RFC-0074`)**：头发部件严禁与身体皮肤做实心布尔合并，必须走 `WearableSlot.HairScalp` 且满足 `G-HR-01/02`（穿模率 `0%`） | `10` / `40` |
| **`NEG-BP07`** | **焊缝拓扑健康硬检**：`seam_loop_bridge` / `sdf_smooth_union` 后过渡带必须满足 100% 2-流形、零简并面、零局部自穿插 | `40` |
| **`NEG-BP08`** | **前端与层级纯净红线**：`forgekit` Level 2 包禁引入 React/DOM；`asset-forge/src/components` 禁引入 `electron`/`fs`/Three.js/Python；`synapse` 严守 5-Tier Import DAG | Lint / CI Fail |
| **`NEG-BP09`** | **测试集人工核查准入红线 (`Curated Gold Gate`)**：`BlueprintBench-v1` 正式回归集仅采纳经过「Prompt 生图 → 3D 生成 → 6 项人工 Rubric 签核 (`APPROVED`)」且锁定 `SHA256` / `SimHash64` / `training_allowed=false` 的样本，未签核草稿严禁冒充 Gold 集 | `10` |

### 4.4 人工核查准入测试集合契约 (`BlueprintBench-v1 Curated Gold Testset`)
为避免系统仅靠程序化合成几何自证，确立与本 RFC 同源的 **三步闭环测试集构建规范**（详见 [BlueprintBench-v1 README](../benchmarks/blueprint_bench/README.md)）：
1. **Step 1 · 标准化 Prompt 题库与生图**：维护 [nano_banana3_prompts_v1.yaml](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml)（10 例覆盖 `Tier S1` 单件/内腔、`Tier S2` 臂/五指手/头、`Tier S3` 独立头发、`Tier S4` 全身模块化分件组装），按统一规范在 Nano Banana 3 生成基准图并落盘至本地 `data/blueprints_staging/<slot_id>/`。
2. **Step 2 · 蓝图生成 3D 模型与审核包打包**：对每组图运行 `synapse recon blueprint` 自动体检、512 层生长/组装与几何预检，输出 `.glb` 与零 CDN 交互式人工核查 HTML 看板（6 视角转台、切片叠加对照、五指/焊缝微距截图与流形/穿模指标）。
3. **Step 3 · 人工核查质量准入与锁死**：人工按 6 项标准 Rubric（`R1` 源图规范、`R2` 剪影比例、`R3` 内腔/五指分离、`R4` 表面无 Z 轴阶梯抖动、`R5` 布线与焊缝质量、`R6` 头发隔离零穿模）逐项签核；仅 `APPROVED` 样本允许通过签核工具锁定 `SHA256` 与 `SimHash64` 写入 [manifest_v1.json](../benchmarks/blueprint_bench/manifest_v1.json) 并归档 `Tier-Drive`，未通过项标 `NEEDS_REGEN` 回炉微调 Prompt。

### 4.5 非目标 (Non-Goals)
- **不直接把 2D 像素线框矢量化为最终 CAD 精密三角网**：所有 2D 线框仅作为带置信度校验的体素/曲线先验，最终几何拓扑受 `@aether//geo` 与 `synapse.inspect` 确定性校验。
- **不在 `asset-forge` 或 `forgekit` 前端内嵌 Python/PyTorch**：所有重计算通过 Go `forgekit-gateway` (`:8086`) / `JobBundle` 无状态委托 `synapse` CLI 与 `@aether//geo`。
- **本期不建设独立 Blender 插件作为主交付**：主交互工作台直接原生落位于 `forgekit` + `asset-forge`（Fulgur WebGPU 视口）。

---

## §5 分阶段实施路线图 (Implementation Roadmap)

详细逐 PR 文件映射、锁步单测与验收命令见 [PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md](PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md)（共 **5 个 Phase · 15 张原子 PR**）：

```mermaid
flowchart LR
    P0["Phase 0 (1周)\nSYN-RFC-0077 + PLAN + 出图手册\n+ 1套人体分件先导图包"]
    P1["Phase 1 (2-3周 · synapse)\nPR-BP01..03: 蓝图契约/切格去抖\n+ 单/三轴512层SDF生长 + QuadLoft"]
    P2["Phase 2 (2-3周 · synapse + aether)\nPR-BP04..06: 3D布线投影 + Guided QuadriFlow\n+ 4大组装连接器与头发独立装配"]
    P3["Phase 3 (2-3周 · forgekit)\nPR-BP07..10: asset-ir/mesh-core契约\n+ @dervgen/forgekit-blueprint + Go网关"]
    P4["Phase 4 (2周 · asset-forge + 评测)\nPR-BP11..14: AssetForge生长与组装台\n+ Go BFF + MCP + BlueprintBench封板"]
    P0 --> P1 --> P2 --> P3 --> P4
```

---

## §6 替代方案对比 (Alternatives Considered)

| 备选方案 | 优点 | 否决原因 / 定位调整 |
| :--- | :--- | :--- |
| **方案 A：让 Nano Banana 逐张生成 512 张独立切片** | 概念最直观 | 2D 生图模型 512 次独立采样必然出现严重跨层平移/缩放抖动与悬挑撕裂，且单次改造型需重画数十张图；已被 **4K Contact Sheet（16–64 关键层）+ 外包络锁框 + SDF 512 层插值** 取代。 |
| **方案 B：整个人体用单一 512 体素网格整体重建** | 无需组装接口 | 1.75 m 整人单层步进 `3.4 mm`，五指必然粘连且头发被实心化；已被 **分部件局部高精坐标系 + 四大组装连接器** 取代。 |
| **方案 C：仅依赖外部多视角 RGB（无切片/无布线）** | 复用现有 `TRELLIS.2` | 无法解决镂空/内腔实心化及无可控布线问题；保留为可选外骨先验，与本方案的切片刻蚀和引导重拓扑互补融合。 |

---

## §7 开放决策与跨仓依赖矩阵 (Decisions & Cross-Repo Matrix)

### 7.1 已达成共识的架构决议
1. **基准图来源**：首期直接消费用户在 Nano Banana 3 Web 端生成的标准分件基准图包（本地暂存 + CAS 上传）；预留 `provider_router.py` `cloud_http` 路由供后续自动化扩展。
2. **工具宿主收敛**：优先直接原生落地于 `forgekit`（`@dervgen/forgekit-blueprint` + `forgekit-gateway :8086`）与 `asset-forge`（Fulgur WebGPU 视口 + MCP `asset_blueprint_*` / `asset_assembly_*`）。
3. **人体分件优先级**：首套先导验收样本锁定**人体模块化装配**（`躯干 + 头 + 左臂 + 高精三轴左手 + 自动镜像右臂/右手 + 独立非水密头发`）。

### 7.2 跨仓依赖矩阵（严格单向向下）

| 仓库 | 层级 | 消费上游 | 本 RFC 新增/扩展职责 |
| :--- | :---: | :--- | :--- |
| **`aether`** | Layer 0 | 无 | `BlueprintAssemblyIR` 线格式 SSOT；`aether_geo_worker` 补齐 Guided QuadriFlow 与局部 `sdf_smooth_union` |
| **`synapse`** | Layer 2.5 | `aether` | `synapse.recon.blueprint`（切格/去抖/512 层生长/`QuadLoft`/布线投影/4 大组装器）、`HairGroomPack` 桥接、`BlueprintBench-v1` 与 CLI/Stage |
| **`forgekit`** | Layer 2.5 | `aether`, `tecton`, `fulgur-wasm` | `forgekit-asset-ir` 契约镜像、`forgekit-mesh-core` 接口环、`@dervgen/forgekit-blueprint` 交互包、`forgekit-gateway :8086` 调度路由 |
| **`asset-forge`** | Layer 3 | `forgekit`, `fulgur-wasm` | `Blueprint & Assembly` 原生工作台、`MeshHierarchy` 分件装配树、`blueprintGatewayClient.ts`、Go BFF (`:8087`) 与 MCP 自动化工具 |

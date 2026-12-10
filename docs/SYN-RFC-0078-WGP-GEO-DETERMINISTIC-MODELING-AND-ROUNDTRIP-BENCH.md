---
type: RFC
rfc_id: "SYN-RFC-0078"
rfc_status: Implemented
title: "SYN-RFC-0078: 基于 WGP-Geo 确定性建模语言、逆向视觉拆解与 Google Drive 真值往返评测规范 (WgpGeoRoundTrip-v1)"
description: "在 SYN-RFC-0077 (BlueprintAssembly-v1) 基础上，引入 @wgp 声明式 3D 几何与混合装配建模语言 (WGP-Geo v1.0)、确定性几何编译器，以及基于 Google Drive 24 例四梯度电影/高精度真值模型的三门禁往返评测基准 (WGP-RoundTrip-Bench v1)，将 3D 重建拆解为可验证的『Image -> WGP 逆向拆解 + WGP -> 3D 100% 确定性编译』闭环。"
tags: [synapse, rfc, wgp, wgp_geo, 3d_modeling, deterministic_compiler, inverse_procedural, roundtrip_bench, google_drive, nano_banana_3]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
author: "DervGen 3D 重建与世界图谱工具链架构组"
stale_after: "2028-12-10T00:00:00Z"
related_repos: [synapse, wgp, aether, forgekit, asset-forge]
sources:
  - resource: "PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md"
    title: "PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH: 4-Phase 10-PR 跨仓原子实施计划"
  - resource: "SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
    title: "SYN-RFC-0077: BlueprintAssembly-v1"
  - resource: "SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md"
    title: "SYN-RFC-0076: EvalExpand-v1"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
---
# SYN-RFC-0078: 基于 `WGP-Geo` 确定性建模语言、逆向视觉拆解与 Google Drive 真值往返评测规范 (`WgpGeoRoundTrip-v1`)

> **Namespace Alias**: `SYN-RFC-0078` (repo-local design RFC for `synapse` & `@wgp` deterministic 3D modeling and GT round-trip evaluation). Not to be confused with any ecosystem-canonical `all-overview/rfcs/0078` document.

- **RFC 编号**: `SYN-RFC-0078`（`v1.0`）
- **标题**: 基于 `WGP-Geo` 确定性建模语言、逆向视觉拆解与 Google Drive 真值往返评测规范 (`WgpGeoRoundTrip-v1`)
- **状态**: `Implemented`（4 Phases · `PR-WG01 ~ PR-WG10` 跨 `wgp` / `aether` / `synapse` / `forgekit` 全部落地并通过 `ubuntu24` 验收）
- **创建日期**: `2026-12-10`
- **最后修订**: `2026-12-10`
- **发起方**: DervGen 3D 重建与世界图谱工具链架构组
- **三层治理导航**:
  - **Layer A (本 RFC — 理想目标与跨仓契约)**: `SYN-RFC-0078`
  - **交付与操作手册**: [SYN-RFC-0078 交付与使用说明](SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md)
  - **Layer C (可落地实施计划)**: [PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md](archive/plans/PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md)（4 Phases · `PR-WG01..10`）· [PLAN-WGP-CALIB-VERIFICATION-SUITE.md](archive/plans/PLAN-WGP-CALIB-VERIFICATION-SUITE.md)（四重标定验证 `PR-WC01..03`）
  - **真值往返与标定测试集**: [WGP-RoundTrip-Bench v1 README](../benchmarks/wgp_roundtrip_bench/README.md) · [24 例清单 `manifest_v1.json`](../benchmarks/wgp_roundtrip_bench/manifest_v1.json) · [WGP-Calib-v1 10 件套 README](../benchmarks/wgp_calib_v1/README.md)
  - **衔接前置规范**: [SYN-RFC-0077 (`BlueprintAssembly-v1`)](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [SYN-RFC-0076 (`EvalExpand-v1`)](SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md) · [SYN-RFC-0071 (`ReconBench-v1`)](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md)
- **关联核心仓库**: `aether`（Layer 0）、`wgp`（Layer 0.5）、`synapse`（Layer 2.5）、`forgekit`（Layer 2.5）、`asset-forge`（Layer 3）

---

## §1 摘要 (Summary)

[SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) 已跑通基于 Nano Banana 3 线框与 4K 切片的 512 层生长与四大连接器组装，但仍存在两项根本瓶颈：（1）`BlueprintBench-v1` 为「Prompt → 生图 → 生模 → 人工 Rubric」正向流程，**缺乏 3D 真值（Ground Truth）**，无法定量剥离生图误差与重建误差；（2）对大量硬表面、内腔器皿与铰接机械资产，用 2D 扩散模型画 16–64 张切片仍是舍近求远。

本提案将单/多图 3D 建模范式系统化拆解为 **「逆向视觉程序解析（`Image → WGP-Geo`）+ 100% 确定性几何编译（`WGP-Geo → 3D`）」**，并优先构建基于 Google Drive 现存电影级/高精度 3D 模型的真值往返评估体系：

1. **`WGP-Geo v1.0` 分层混合建模语言**：在 `@wgp`（Layer 0.5）定义 `wgp_geo_blueprint.schema.json`，以 **8 类正交确定性几何算子**（`prim`、`revolve`、`extrude`、`quad_loft`、`boolean`、`modifier`、`template_prior`、`field_leaf`）统一表达硬表面参数化建模与受控有机场叶子（局部锁框调用 `GNM-v3`、Nano Banana 3 三轴切片或 `HairGroomPack`）。
2. **100% 确定性编译与形式化预校验**：编译前执行参数域、X-1 约束表达式、壁厚防刺穿、装配 DAG 无环、Socket 环顶点数匹配与有机品类防退化静态校验；编译期确定性产出零漂移（$\Delta V_{\max} = 0.0\text{ m}$）、保留独立语义子部件与 `socket_*` 层级的 `.glb` 资产。
3. **Google Drive 24 例四梯度真值往返基准（`WGP-RoundTrip-Bench v1`）**：从已入库 Google Drive 实盘（`PolyHaven CC0`、`USDCraft Apache-2.0`、`GarmentCode`、`Blender CC0 Human v1.4.1`、`DPEL ALab & Noa`、`Ten24 8K`）精选 24 例母版 $M_{\text{GT}}$，自动派生输入图 $I_{\text{GT}}$、8 隔离评测新视角 $V_{\text{holdout}}$、程序化零抖动真值切片 $B_{\text{GT}}$ 与参考程序 $W_{\text{GT}}$。
4. **三门禁正交归因与渲染残差闭环**：以 **Gate A（编译器表达力上限）**、**Gate B（匈牙利部件图匹配 F1 逆向拆解准度）** 与 **Gate C（端到端往返 + 连续参数/GraphPatch 多轮闭环增益）** 彻底解耦各环节瓶颈，并为后续 GRPO 强化学习提供零人工偏见的精确物理奖励。

---

## §2 背景与现状痛点 (Context & Problem Statement)

| 级别 | 现状缺口 | 根因分析 |
| :---: | :--- | :--- |
| **P0** | **`BlueprintBench-v1` 无 3D 真值模型，无法做误差归因** | 从文本 Prompt 出发无参考网格 $M_{\text{GT}}$，只能测 2D 自洽轮廓 IoU 与人工主观打分，无法定量度量壁厚、内腔深度与未观测视角误差。 |
| **P0** | **规则硬表面与旋转体依赖 2D 扩散切片，效率低且边缘有像素噪声** | 马克杯、法兰支架、轮毂、柜体等本可用 150–400 Token 的 `@revolve` / `@extrude` / `@boolean` 100% 解析精确生成，走图像切片反而引入抗锯齿台阶。 |
| **P1** | **纯文本 CAD DSL 在电影级有机角色上存在符号带宽天花板** | 纯 CSG 无法紧凑表达写实人脸、五指指蹼与发丝；若不设路由护栏，VLM 会用廉价胶囊体拼成“积木火柴人”糊弄角色资产。 |
| **P1** | **VLM 单次直出浮点尺寸存在 `15%–25%` 比例偏差** | 多模态模型擅长拓扑结构判断但弱于连续三维坐标回归，缺乏基于快速重渲染轮廓残差的确定性参数精调闭环。 |

---

## §3 总体架构设计 (Architecture Proposal)

```mermaid
flowchart LR
    subgraph GDRIVE["1. Google Drive 24 例真值库"]
        MGT["母版 3D 模型 M_GT\n(G1 硬表面 / G2 铰接装配\nG3 服饰薄壳 / G4 电影角色)"]
        EXTR["自动真值派生器\n输入视图 I_GT + 8 隔离视角 V_holdout\n+ 精确网格切片 B_GT + 参考程序 W_GT"]
        MGT --> EXTR
    end

    subgraph INVERSE["2. 逆向视觉拆解与闭环 (synapse)"]
        PARSE["VLM 结构与路由解析\n相对比例锚点 + Socket 树\n+ 按需局部 Banana 3 切片叶子"]
        OPT["渲染残差精调闭环\nSoftwareRasterizer 轮廓残差\nPowell 连续参数优化 + GraphPatch"]
        EXTR --> PARSE --> OPT
    end

    subgraph COMPILER["3. 确定性验证与编译器 (wgp + aether + synapse)"]
        VER["@wgp 形式化不变量校验\nNEG-WG01..05 静态拦截"]
        COMP["WgpGeoCompiler (零随机漂移)\nRevolve / Extrude / CSG / QuadLoft\n+ SliceSDF-512 / GNM-v3 / 4大连接器"]
        OPT --> VER --> COMP
        COMP -.->|"50-300ms CPU 重渲染"| OPT
    end

    subgraph BENCH["4. 三门禁正交评测 (WGP-RoundTrip-Bench)"]
        GA["Gate A: Compile(W_GT) vs M_GT\n(测语言与编译器上限)"]
        GB["Gate B: W_hat vs W_GT\n(匈牙利 3D 部件图匹配 F1)"]
        GC["Gate C: Compile(W_hat) vs M_GT\n(端到端 Chamfer / F1@2mm / Holdout SSIM)"]
        COMP --> GA
        COMP --> GB
        COMP --> GC
    end
```

### §3.1 跨仓分层职责（严守 `R-ARCH-01` 单向依赖）

| 仓库 | 层级 | 本规范职责边界 |
| :--- | :---: | :--- |
| **`aether`** | Layer 0 | `@aether//geo` 确定性基元、Manifold 布尔、轮廓旋转/挤出与流形检查 C++20 核 |
| **`wgp`** | Layer 0.5 | `schema/wgp_geo_blueprint.schema.json` SSOT 与零网格/零网络静态形式化校验器（`verify_geo_blueprint`） |
| **`synapse`** | Layer 2.5 | `synapse.recon.wgp_geo`（DSL 解析与确定性 3D 编译器）、逆向拆解与渲染残差参数精调、`WGP-RoundTrip-Bench v1` |
| **`forgekit` / `asset-forge`** | Layer 2.5 / 3 | 复用 `@dervgen/forgekit-blueprint` 与 `:8086` 网关，支持参数级实时改型与混合叶子装配预览 |

---

## §4 核心契约与防呆红线 (Technical Contracts & Guards)

### §4.1 `WGP-Geo v1.0` 八大构建算子与路由契约
1. **符号确定性算子（G1/G2 主力）**：`prim`（解析基元）、`revolve`（含内腔壁厚旋转体）、`extrude`（带多内孔 2D 轮廓挤出与锥度）、`quad_loft`（3D 脊线纯四边面扫掠）、`boolean`（`union` / `difference` / `intersection` / `sdf_smooth_union`）、`modifier`（`mirror` / `linear_array` / `circular_array` / `shell`）。
2. **有机受控叶子算子（G3/G4 专职）**：`template_prior`（如 `Apache-2.0` `gnm_v3_head`、`parametric_gem_cut`）与 `field_leaf`（在 WGP 锁死的局部包围盒与开放接口环内调用 `slice_sdf_512`、`slice_triplanar_512` 或 `hair_groom_pack`）。

### §4.2 强制红线与防作弊门禁 (`NEG-WG01 ~ NEG-WG06`)

| 红线 ID | 强制约束与验收准则 | 违例退出码 |
| :--- | :--- | :---: |
| **`NEG-WG01`** | **Schema 与参数约束硬门禁**：违反 `wgp_geo_blueprint.schema.json`、参数越界或违反 X-1 `@constraint` 表达式立即拒收并给出 `agent_fix_hint` | `10` |
| **`NEG-WG02`** | **有机细节防积木化退化门禁**：`head_detail`、`hand_detail`、`hair_groom`、`hair_clumps` 严禁退化为裸解析 `prim` / `extrude` / `revolve` 玩具几何，必须路由至 `template_prior` 或 `field_leaf`（或合法有机件的 `mirror`） | `10` |
| **`NEG-WG03`** | **装配 DAG 无环与接口环顶点数一致性**：部件附着/镜像/连接图存在环路，或 `seam_loop_bridge` 两端 `ring_vertex_count` 不一致时编译前拦截 | `10` |
| **`NEG-WG04`** | **最小壁厚、开放环防误封与毛发非布尔隔离**：旋转体实际壁厚低于 `min_wall_mm`、开放接口环被两端封口（`NEG-BP05`）或毛发走皮肤布尔融合（`NEG-BP06`）立即拦截 | `10` / `40` |
| **`NEG-WG05`** | **比特级编译确定性门禁**：同一份 `(W, B)` 双次编译产出的顶点坐标最大漂移必须满足 $\Delta V_{\max} \le 10^{-7}\text{ m}$ 且拓扑索引哈希一致 | `40` |
| **`NEG-WG06`** | **非唯一性公平评测与许可证防火墙**：Gate B 必须基于编译后 3D 部件 IoU 匈牙利匹配评分（禁纯 AST 字面比对）；Google Drive 中 `ASWF/Pixar/Ten24` 评测资产与 Nano Banana 产物强制 `training_allowed=false`（`NEG-BP03`） | `10` / `60` |

### §4.3 非目标 (Non-Goals)
- **不在 `@wgp` Layer 0.5 引入重型网格布尔、OpenEXR、GPU 渲染或 VLM 网络请求**：`@wgp` 仅承载 JSON Schema 与纯标量/图拓扑形式化不变量校验。
- **不强求纯文本 CSG 表达角色毛孔或微米衣褶**：高频微几何明确交由受 WGP 锁框的连续场叶子与 OpenPBR 法线/位移贴图承载。

---

## §5 分阶段实施路线图 (Implementation Roadmap)

详细逐 PR 文件映射与 `ubuntu24` 验收命令见 [PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md](archive/plans/PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md)：
- **Phase 1（`PR-WG01..03`）**：`@wgp` Schema 与静态校验器 + `synapse` `WgpGeoCompiler` 确定性几何编译器 + 8 例先导资产 **Gate A** 验证。
- **Phase 2（`PR-WG04..06`）**：Google Drive 24 例 `WGP-RoundTrip-Bench v1` 清单、程序化真值网格切片器（$B_{\text{GT}}$）与 Gate A/B/C 三门禁评测看板。
- **Phase 3（`PR-WG07..09`）**：`Image → WGP-Geo` 逆向拆解器、Powell 渲染轮廓连续参数精调闭环与 `forgekit` 参数联动。
- **Phase 4（`PR-WG10`）**：基于确定性编译器 3D IoU 物理奖励的开源 VLM GRPO 自演进飞轮（严守 `NEG-BP03` 商用/CC0 隔离）。

---

## §6 替代方案对比 (Alternatives Considered)

| 备选方案 | 优点 | 否决原因 / 定位调整 |
| :--- | :--- | :--- |
| **方案 A：仅使用端到端 Image-to-3D（`TRELLIS.2`）** | 单步前向推理快 | 内腔实心化、无语义分件、无参数可编辑性、无关节循环边。 |
| **方案 B：纯文本 CAD DSL 一刀切覆盖全部角色资产** | 纯符号极简 | 符号带宽无法承载写实人脸、五指手与发丝，必然退化为低幼积木人；已改为「符号骨架 + 受控连续场叶子」双层架构。 |
| **方案 C：仅用无真值 Prompt 题库评测（`BlueprintBench-v1`）** | 无需准备 3D 母版 | 无法定量测量未观测面、壁厚及编译器自身损耗；保留为生成式探索集，主回归基准升级为有 3D 真值的 `WGP-RoundTrip-Bench v1`。 |

---

## §7 落地交付与实测结果汇总 (Delivery Summary)

截至 `2026-12-10`，本规范全部 4 个阶段 `10` 张原子 PR（`PR-WG01..10`）及配套非自对比标定套件 `WGP-Calib-v1` `3` 张原子 PR（`PR-WC01..03`）已在四仓库合入 `main` 并完成 `ubuntu24` 实测验收（完整命令与操作指南见 [SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md](SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md)）：

- **四仓合入清单**：`dervgen/wgp#112`（Schema + `NEG-WG01..04`）、`dervgen/aether#940` & `#943`（无异常 C++20 `profile_sweep` 与差分裁判 `//tools:wgp_profile_sweep_oracle`）、`dervgen/synapse#538, #539, #542, #543, #545, #547`（编译器、24 例真值往返基准、轮廓捕捉与逆向拆解 CLI、商用 GRPO 物理奖励与 `WGP-Calib-v1` 10 件套）、`dervgen/forgekit#517`（`wgp-geo-ir.ts` 与无状态 `POST /v1/blueprint/wgp-compile`）。
- **真值往返实测 (`WGP-RoundTrip-Bench v1`)**：`just wgp-roundtrip-bench-replay` **24/24 PASS**（`G1..G4` 各 `6/6`，`mean_f1_at_2mm = 1.0`，`mean_holdout_ssim = 1.0`）；`RT01` Gate C 渲染轮廓残差闭环精调实现 Chamfer `7.72 → 0.32 mm`、Holdout SSIM `0.628 → 0.995`。
- **四重非自对比标定 (`WGP-Calib-v1`)**：10 件套标定模型 `WC01..WC10` **10/10 PASS**；14 个 `@aether` C++20 差分部件全部达成精确点到面 `CD = 0.0000 mm`、`vol_diff = 0.000%`、欧拉示性数 100% 一致；10 份二进制 `.glb` 经外部 `trimesh` 回读漂移 `0.0 m`。

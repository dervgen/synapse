---
type: Implementation
title: "PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY: SYN-RFC-0077 5-Phase 15-PR 跨仓原子实施计划 (PR-BP01 ~ PR-BP14, 含 BlueprintBench 测试集建设)"
description: "将 SYN-RFC-0077 (BlueprintAssembly-v1) 拆解为 5 个阶段、15 张跨仓原子 PR（覆盖 synapse、aether、forgekit 与 asset-forge），完整涵盖 512 层切片生长、多部件组装、Nano Banana 3 10 例标准 Prompt 题库生图 -> 3D 生成 -> 6 项人工核查准入测试集闭环（NEG-BP01..09）与 ubuntu24/WebGPU 可执行门禁命令。"
tags: [synapse, plan, rfc0077, blueprint, slice_sdf, retopology, assembly, hair_groom, forgekit, asset_forge, aether]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-06-10T00:00:00Z"
related_repos: [synapse, aether, forgekit, asset-forge]
sources:
  - resource: "SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
    title: "SYN-RFC-0077: 基于 2D 线框蓝图的 512 层切片生长、语义布线重拓扑与多部件组装建模规范"
  - resource: "guide-nano-banana3-blueprint-assembly-sop.md"
    title: "Nano Banana 3 多视角线框、4K Contact Sheet 切片与分件组装出图手册"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
---
# PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY (`v1.1`): `SYN-RFC-0077` 5-Phase 15-PR 跨仓原子实施计划

- **计划版本**: `v1.2`（与 [SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) `Implemented`、[交付与使用说明](SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md)、[Nano Banana 3 蓝图分件出图手册](guide-nano-banana3-blueprint-assembly-sop.md) 及 [BlueprintBench-v1 测试集与 10 例 Prompt 题库](../benchmarks/blueprint_bench/README.md) 同步对齐）
- **当前落地进展 (`2026-12-10`)**：✅ **Phase 0–3 全四仓核心能力（`PR-BP01 ~ PR-BP13B`）已合入并经 `PR-M97-04`/`PR-M97-06` 加固**（覆盖 `aether` `BlueprintAssemblyIR` + Guided QuadriFlow、`synapse` `recon/blueprint/*` + `blueprint_curator`/`blueprint_bench`、`forgekit` IR/React/Go 网关、`asset-forge` Studio 工作台/BFF/MCP）；仅余 **`PR-BP14`（10 例真实 Nano Banana 3 生图 → 生长 → 人工 6 项 Rubric 签收入库）** 与 **`PR-M98-01`（三仓 `blueprint_guides.v1` 线格式对齐）** 待收口。
- **基线起点**:
  - `dervgen/synapse` @ `origin/main` (`f250831`, `v8.0.0`, 已合入 `PR #528` Phase 0 立项基线)
  - 协同仓基线：`aether`（Layer 0）、`forgekit` (`v0.22.5` · 22 个工作区子包)、`asset-forge`（Layer 3 React 19 + Fulgur WebGPU + Go BFF `:8087` + MCP Server）
- **交付规模**: **5 个 Phase（`Phase 0 ~ Phase 4`）· 15 张原子 PR（`PR-BP01 ~ PR-BP12`, `PR-BP13A`, `PR-BP13B`, `PR-BP14`）**，单仓隔离分支 + `git worktree` + Squash Merge，遵守单 PLAN 每日 `<= 12 PR`（`R-GIT-02`）与每 PR 自跑 Tier-1 门禁（`R-GIT-03`）。

> [!IMPORTANT]
> **执行铁律（与 `AGENTS.md` / `00-global-core.md` 对齐）**：
> 1. **现状与规划严格区分**：以下所有尚未创建的新模块路径一律使用反引号标注，确保 `scripts/check_doc_links.py` 始终 `0 broken`。
> 2. **零重复造轮子**：充分复用 `synapse` 已有 [multiview.py](../python/synapse/recon/multiview.py)（256-entry `_marching_cubes`）、[hair_groom.py](../python/synapse/recon/domains/hair_groom.py)（`HairGroomPack`）、[footwear.py](../python/synapse/recon/domains/footwear.py)（`mirror_mesh_x`）、[composable_human.py](../python/synapse/recon/composable_human.py)（`NeckHeadBlendConfig`）以及 `forgekit` 已有 `wearable-ir.ts`、`wgp-socket.ts` 与 `asset-forge` 的 `scene_graph.ts` (`HierarchyTier.Part/Assembly`)。
> 3. **全作用域 5-Tier Import DAG 洁净**：`synapse` 每张 PR 合入前必须通过 `python tools/import_dag_guard.py --check`、`just py-lint` 与 `mypy --strict`。
> 4. **前端纯净与无重型 Python 铁律 (`NEG-BP08`)**：`forgekit` Level 2 包零 React/DOM；`asset-forge/src/components` 零 `electron`/`fs`/Three.js/Python；重量级计算走 Go `forgekit-gateway` (`:8086`) 无状态调用 `synapse` 与 `@aether//geo`。

---

## §1 现有实装基线盘点 (`As-Built Reality vs Gap`)

| 能力域 | ✅ 已实装基线 (`As-Built`) | 🚧 本计划补齐缺口 (`Tracked Delta`) |
| :--- | :--- | :--- |
| **体素提取与去污染** | `synapse` 已有 [multiview.py](../python/synapse/recon/multiview.py)（`_marching_cubes`）、[web_data_ingest.py](../python/synapse/bench/web_data_ingest.py)（纯 stdlib PNG/假 Alpha 校验）、[decontam.py](../python/synapse/models/decontam.py)（2D `SimHash64`） | 缺 `AssemblyBlueprintPack v1.0` 解析、4K Contact Sheet 自动切格、正交外包络去抖与 512 层单/三轴 SDF 插值生长引擎（`PR-BP01..02`） |
| **四边面重拓扑** | [remesh.py](../python/synapse/recon/geometry/remesh.py) 含纯 Python 共面配对 Oracle；[aether_geo_worker_client.py](../python/synapse/bridge/aether_geo_worker_client.py) 含 `.fmesh.bin` 编码与 `NEG-100-08` Fail-Closed 客户端 | `aether_geo_worker --algorithm quadriflow` 当前上游仍为 stub（退码 `50`）；缺 2D 布线→3D 表面曲线投影与 Guided QuadriFlow 真实实现（`PR-BP04..05`） |
| **分件组装与独立头发** | `synapse` 已有 `HairGroomPack`、`FootwearPack.mirror_mesh_x`、`NeckHeadBlendConfig`；`forgekit` 已有 `WearableSlot`、`MeshSocket`、`HierarchyTier.Part/Assembly`、`ArticulationJointIR` | 缺跨部件接口环（`InterfaceRingSocket`）定义与统一组装器（`SeamLoopBridge` / `SdfSmoothUnion` / `ScalpSurfaceAttach` / `MirrorSocketClone`）（`PR-BP06..07`） |
| **交互视口与网关** | `forgekit` 已有 `@dervgen/forgekit-viewport` (`fulgur-wasm` WebGPU)、`forgekit-gateway` (`:8086`)；`asset-forge` 已有 `MeshHierarchy.tsx`、`ForgeViewportWrapper.tsx`、`sculptGatewayClient.ts`、Go BFF (`:8087`) 与 MCP Server | 缺 `@dervgen/forgekit-blueprint` 交互包（正交参考板、512 层生长条、关键切片 2D 精修画布、布线与 Socket Gizmo）及 `asset-forge` 蓝图组装工作台与 MCP 工具（`PR-BP08..12`） |
| **黄金测试集合与人工准入** | 已落盘 [BlueprintBench-v1 README](../benchmarks/blueprint_bench/README.md)、10 例标准 Prompt 题库 [nano_banana3_prompts_v1.yaml](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml) 与初始清单 [manifest_v1.json](../benchmarks/blueprint_bench/manifest_v1.json)（10/10 `pending_generation`） | 缺自动化审核包生成器、6 项 Rubric 人工签收入库 CLI（`PR-BP13A`）、`BlueprintBench-v1` 指标与 4 组消融评测器（`PR-BP13B`）及真实 10 例生图→生模→人工签收填充（`PR-BP14`） |

---

## §2 跨仓全局依赖拓扑 (`5 Phases · 15 Atomic PRs`)

```mermaid
flowchart TB
    subgraph PH0["Phase 0 · 立项与出图规范 (已完成/本PR)"]
        BP00["Phase 0 PR (synapse)\nSYN-RFC-0077 + 本 PLAN + Nano Banana 3 出图手册\n+ 1套人体分件先导图包试产"]
    end

    subgraph PH1["Phase 1 · synapse 512层生长核心 (2-3周)"]
        BP01["PR-BP01 [synapse · Tier 2/4]\nschema/ingest + Contact Sheet 切格\n+ 外包络去抖 + CLI validate"]
        BP02["PR-BP02 [synapse · Tier 2/4]\nslice_sdf.py 单/三轴 512层 SDF 生长\n+ 开放接口环保护 + CLI grow-part"]
        BP03["PR-BP03 [synapse · Tier 2]\nquad_loft.py 规则件原生四边面扫掠\n+ preprocess/postprocess Stage 注册"]
        BP01 --> BP02 --> BP03
    end

    subgraph PH2["Phase 2 · 布线重拓扑与四大组装引擎 (2-3周)"]
        BP04["PR-BP04 [synapse · Tier 2/4]\nguide_project.py 4色布线骨架化\n-> 3D Raycast 表面曲线 + guides.v1.json"]
        BP05["PR-BP05 [aether + synapse]\n@aether//geo Guided QuadriFlow & 局部 SDF 融合\n+ synapse retopo_bridge.py 对接"]
        BP06["PR-BP06 [synapse · Tier 2/4]\nassembler.py 4大连接器 (焊缝/镜像/头发HairGroom/刚性)\n+ CLI assemble & JobBundle Stage"]
        BP02 --> BP04 --> BP05 --> BP06
        BP03 --> BP06
    end

    subgraph PH3["Phase 3 · forgekit 共享内核与网关 (2-3周)"]
        BP07["PR-BP07 [forgekit · Level 2]\nasset-ir: blueprint-assembly-ir.ts\nmesh-core: InterfaceRingSocket & 切片态"]
        BP08["PR-BP08 [forgekit · Level 3]\n新建 @dervgen/forgekit-blueprint\nOrthoPlanes + Slice512Scrubber + KeyframeCanvas"]
        BP09["PR-BP09 [forgekit · Level 3]\n@dervgen/forgekit-blueprint 补齐\nGuideCurveOverlay + AssemblySocketGizmo"]
        BP10["PR-BP10 [forgekit · Server Go :8086]\nforgekit-gateway /v1/blueprint/* & /v1/assembly/*\n无状态调度 synapse + aether_geo_worker"]
        BP07 --> BP08 --> BP09
        BP07 --> BP10
    end

    subgraph PH4["Phase 4 · asset-forge 原生工坊、测试集人工准入与验收 (2-3周)"]
        BP11["PR-BP11 [asset-forge · React/Core]\nBlueprint & Assembly 工作台 UI\n+ MeshHierarchy 扩展 + blueprintGatewayClient.ts"]
        BP12["PR-BP12 [asset-forge · Go BFF & MCP]\ninternal/bff 蓝图代理 + src/mcp/tools\nasset_blueprint_* & asset_assembly_*"]
        BP13A["PR-BP13A [synapse · Tier 3/4]\nblueprint_curator.py + curate CLI\n图包生模 -> 零CDN审核HTML看板 -> 人工6项Rubric签核锁Hash"]
        BP13B["PR-BP13B [synapse · Tier 1/3]\nmetrics/blueprint_fidelity.py + bench/blueprint_bench.py\n+ NEG-BP09强门禁 + just blueprint-bench-fast"]
        BP14["PR-BP14 [跨仓集成封板]\n10例 Nano Banana 3 测试集完成生图/生模/人工核查入库\n+ asset-forge 全链路验收与基线固化"]
        BP09 --> BP11
        BP10 --> BP11 --> BP12 --> BP14
        BP06 --> BP10
        BP06 --> BP13A --> BP13B --> BP14
    end

    BP00 --> BP01
    BP00 --> BP07
```

---

## §3 逐 PR 详细拆解与交付契约

### Phase 0：规范立项与先导图包试产（1 周）

| 交付项 | 归属仓库 | 交付内容与 Done Definition |
| :--- | :---: | :--- |
| **`Phase 0 PR`（已合入 `#528` + 本测试集补充 PR）** | `synapse` | 落盘 [SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md)、本 `PLAN`、[Nano Banana 3 蓝图分件出图手册](guide-nano-banana3-blueprint-assembly-sop.md) 与 [BlueprintBench-v1 测试集骨架及 10 例 Prompt 题库](../benchmarks/blueprint_bench/README.md)，更新索引与 `.gitignore`；`scripts/check_doc_links.py` 0 broken。 |
| **Step 1：先导与 10 例基准图生成（人工 / Web）** | 本地暂存 | 按 [nano_banana3_prompts_v1.yaml](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml) 在 Nano Banana 3 生成首批代表图包（先跑 `BP01`/`BP05`/`BP09` 先导 3 例，再补齐全部 `BP01..BP10`），落盘于 `data/blueprints_staging/<slot_id>/`（不入 Git）。 |

---

### Phase 1：`synapse` 512 层切片生长与 `QuadLoft` 核心引擎（2–3 周）

#### `PR-BP01`：蓝图契约模型、Contact Sheet 切格与外包络去抖体检（`synapse` · Tier 2/4）
- **新增文件**：
  - `python/synapse/recon/blueprint/__init__.py`
  - `python/synapse/recon/blueprint/schema.py`（`AssemblyBlueprintPack`, `BlueprintPartSpec`, `SliceSheetSpec`, `InterfaceSocketSpec`, `AssemblyConnectionSpec`, `TopologyGuideBundle`）
  - `python/synapse/recon/blueprint/ingest.py`（无损 PNG 体检、`4×4`/`6×6`/`8×8` Contact Sheet 自动切格、正交外包络边界提取与仿射去抖、`NEG-BP01/BP02/BP03` 强门禁、HSV 语义 4 色通道分离）
  - `tests/test_blueprint_ingest.py`
- **修改文件**：`python/synapse/cli/_recon_parsers.py`、`python/synapse/cli/_recon_cmds_3d.py`（新增 `synapse recon blueprint validate <pack_dir> --json`）
- **验收标准 (`ubuntu24`)**：
  - 合法合成 Contact Sheet + 正交包返回退出码 `0` 并输出逐格偏移统计 JSON；
  - 注入 `> 8%` 跨视角高度冲突或 `> 10%` 单格漂移返回退出码 `10` 且 `agent_fix_hint` 精确标出异常视图或 `(row, col)`；
  - 注入 `training_allowed=true` 或 2D `SimHash64` 撞库分别返回 `10` / `60`。

#### `PR-BP02`：单轴与三轴 512 层 SDF 体积生长引擎（`synapse` · Tier 2/4）
- **新增文件**：
  - `python/synapse/recon/blueprint/slice_sdf.py`（轮廓闭环修补、内外环/孔洞分层提取、2D Signed EDT、单轴 PCHIP 512 层插值、三轴正交互锁反演、128 预览 / 512 精算双档体素栈导出、复用 [multiview.py](../python/synapse/recon/multiview.py) `_marching_cubes`、开放接口环端面保护 `NEG-BP05`）
  - `tests/test_blueprint_slice_sdf.py`
- **修改文件**：`python/synapse/cli/_recon_parsers.py`、`python/synapse/cli/_recon_cmds_3d.py`（新增 `synapse recon blueprint grow-part <part_dir> --layers 512 --mode single|triplanar --out <dir> --json`）
- **验收标准 (`ubuntu24`)**：
  - 程序化合成“带 5 指空隙的简化手掌”三轴 `4×4` 关键切片经 `512` 层生长后，五指连通域分离完整（零指缝粘连）、`slice_section_iou >= 0.90`、100% 2-流形；
  - 声明 `open_boundary_ring` 的袖口/腕口端面保留精确开放边界环，绝不被自动封口（`NEG-BP05`）。

#### `PR-BP03`：规则/肢体原生 `QuadLoft` 扫掠与可插拔 Stage 注册（`synapse` · Tier 2）
- **新增文件**：
  - `python/synapse/recon/blueprint/quad_loft.py`（闭合轮廓环提取、最小扭转标架/纵向特征轨对齐、固定顶点数 `K` 重采样、原生全四边面带扫掠，保证接口环顶点数与 `ring_vertex_count` 严格一致）
  - `tests/test_blueprint_quad_loft_and_stages.py`
- **修改文件**：
  - [preprocess.py](../python/synapse/recon/preprocess.py)（向后兼容扩展 `ReconStageContext` 可选 `blueprint_pack` / `slice_sdf_volume` / `topology_guides` 字段；注册 `blueprint_ortho_calibrate`）
  - [postprocess_pipeline.py](../python/synapse/recon/postprocess_pipeline.py)（注册 `blueprint_slice_sdf_carve`、`blueprint_silhouette_refine`）
- **验收标准 (`ubuntu24`)**：柱状肢体合成切片走 `QuadLoft` 产出 100% 四边面（`quad_ratio == 1.0`）且两端开放环顶点数严格等于配置值；既有 `ReconBench-v1` 全量单测 0 回归。

---

### Phase 2：2D 布线引导重拓扑与四大组装引擎（2–3 周，跨 `synapse` + `aether`）

#### `PR-BP04`：4 色语义布线 → 3D 表面引导曲线投影引擎（`synapse` · Tier 2/4）
- **新增文件**：
  - `python/synapse/recon/blueprint/guide_project.py`（HSV 连通域色槽聚类、Zhang-Suen 细化骨架、Douglas-Peucker 折线矢量化、标定正交相机多视角正面 Raycast 投影、掠射角 `|dot| < 0.25` 过滤、3D 测地线聚类拟合，导出 `guides.v1.json` 与调试 `.obj`）
  - `tests/test_blueprint_guide_project.py`
- **修改文件**：`python/synapse/cli/_recon_parsers.py`、`python/synapse/cli/_recon_cmds_3d.py`（新增 `synapse recon blueprint project-guides <part_dir> --mesh <glb> --out <guides.v1.json> --json`）
- **验收标准 (`ubuntu24`)**：已知带折痕/环线的合成网格正交渲染 4 色布线图后回投，3D 折痕吸附距离 `crease_snap_distance_mm <= 1.5 mm`，主循环边方向角误差 `<= 12°`。

#### `PR-BP05`（跨仓协同）：`@aether//geo` Guided QuadriFlow / 局部 SDF 融合 + `synapse` 桥接
- **上游 `aether` 仓库 PR**：
  - 在 `aether/asset_ir/` 落地 `blueprint_assembly_ir.h` SSOT 契约；
  - 在 `aether/geo/` 补齐 `aether_geo_worker --algorithm quadriflow` 真实 C++20 实现（支持 `--guide-curves <guides.v1.json>`、`--crease-angle`、`--symmetry-axis`）与局部接口 `sdf_smooth_union` 算子；通过 `clang-format`、`clang-tidy` 与 Bazel C++ 单测。
- **`synapse` 仓库 PR**：
  - 扩展 [aether_geo_worker_client.py](../python/synapse/bridge/aether_geo_worker_client.py) 支持 `guide_curves_path` / `symmetry_axis` 参数传递与局部 SDF 融合调用；
  - 新增 `python/synapse/recon/blueprint/retopo_bridge.py` 与 `tests/test_blueprint_retopo_bridge.py`；严格锁定 `NEG-BP04`（`--strict-native` 在 worker 不可用时必退码 `50`/`30`）。

#### `PR-BP06`：多部件组装引擎（4 大连接器 + 独立头发 `HairGroomPack` 桥接）与无状态 Stage（`synapse` · Tier 2/4）
- **新增文件**：
  - `python/synapse/recon/blueprint/assembler.py`：
    1. `assemble_sdf_smooth_union()`（接口局部包围盒 `smin` 软融合 + 重提过渡带等值面）
    2. `assemble_seam_loop_bridge()`（开放接口环最小扭转匹配 + Hermite 四边面桥接 + 颈首兼容 `NeckHeadBlendConfig`）
    3. `assemble_scalp_hair()`（复用 [hair_groom.py](../python/synapse/recon/domains/hair_groom.py) 与 `compute_signed_distances_to_proxy`，支持 `hair_groom_pack` 与 `hair_clumps` 双轨，严守 `NEG-BP06` 零穿模、零布尔合并）
    4. `clone_mirror_part()`（复用 [footwear.py](../python/synapse/recon/domains/footwear.py) `mirror_mesh_x`，自动翻转绕序/手性并映射 `*_l → *_r`）
    5. `mount_rigid_socket()`（输出 `HierarchyTier.Assembly` + `ArticulationJointIR` + `WearablePartMetadata` 多 Prim GLB）
  - `tests/test_blueprint_assembler.py`
- **修改文件**：
  - `python/synapse/cli/_recon_cmds_3d.py`（新增 `synapse recon blueprint assemble <assembly_dir> --out <glb> --json`）
  - `python/synapse/pipeline/stages/recon.py`（注册无状态 `blueprint_grow_part` 与 `blueprint_assemble` Stage 供 `JobBundleWorker` 调度）
- **验收标准 (`ubuntu24`)**：合成“躯干 + 左臂 + 左手 + 头部 + 镜像右臂/右手 + 独立头发”整机组装后，皮肤主体 100% 2-流形水密且接口无裂痕（`NEG-BP07`），头发作为独立 `WearableSlot.HairScalp` Primitive 保持发根吸附且颅骨穿透率 `0%`（`NEG-BP06`）。

---

### Phase 3：`forgekit` 共享内核、交互组件与 Go 调度网关（2–3 周）

#### `PR-BP07`：`forgekit` Level 2 无头契约与接口环扩展（`forgekit`）
- **修改/新增文件**：
  - `packages/asset-ir/src/blueprint-assembly-ir.ts`（镜像 `aether` `BlueprintAssemblyIR`、导出全部 TypeScript 接口与 Schema 校验器）
  - `packages/mesh-core/src/wgp-socket.ts`（扩展 `InterfaceRingSocket` 与左右对称名称映射）
  - `packages/mesh-core/src/blueprint-slice-state.ts`（纯 TS 无头 512 层生长状态、关键帧切片轮廓样条与 `CommandIR` 不可变载荷定义）
  - 对应 Vitest 单测
- **验收标准**：`pnpm test` 全绿；`scripts/gen-architecture-facts.mjs` 校验 DAG 严格无环且 Level 2 零 React/DOM 依赖（`NEG-BP08`）。

#### `PR-BP08`：新建 Level 3 包 `@dervgen/forgekit-blueprint`（参考板、512 层生长条与关键切片编辑）（`forgekit`）
- **新增包目录**：`packages/blueprint/`（严格遵循 `borderless` Anti-Nesting 规范与 `--tk-*` 暗色令牌）：
  - `<OrthoBlueprintPlanes />`（基于 `ForgeViewport` / `fulgur-wasm` WebGPU 渲染锁定公制尺寸的正交参考板）
  - `<Slice512GrowthScrubber />`（`0..511` 生长进度条 + 生长动画播放 + 实时联动 WebGPU Clip Plane 与当前切片叠图）
  - `<KeyframeSliceCanvas />`（2D 关键帧切片轮廓画笔/橡皮/贝塞尔修补器，全部操作封装为 `CommandIR` 接入 `forgekit-journal-bridge` 支持无限 Undo/Redo）
- **验收标准**：包级 Vitest + 组件交互单测全绿；`eslint` 0 error；无 Three.js 依赖。

#### `PR-BP09`：`@dervgen/forgekit-blueprint` 布线叠加与 Socket 组装 Gizmo（`forgekit`）
- **新增组件**：
  - `<GuideCurveOverlay />`（3D 视口渲染红/蓝/绿语义布线引导曲线，支持控制点拖拽吸附表面与 `CommandIR` 撤销）
  - `<AssemblySocketGizmo />`（显示各部件母子接口靶心与法向环，支持拖放吸附、滑块调 `blend_radius_mm`、一键触发焊接/镜像/头发穿模热力检视）
- **验收标准**：组件单测与 DAG 审计通过；窄侧栏（200px–360px）布局无溢出。

#### `PR-BP10`：`forgekit-gateway`（Go `:8086`）蓝图与组装任务路由（`forgekit`）
- **新增/修改文件**：`server/forgekit-gateway/` 新增 `/v1/blueprint/validate`、`/v1/blueprint/grow-part`、`/v1/blueprint/project-guides`、`/v1/assembly/assemble` 端点（遵循 `passport` JWT 校验、CAS 产物存储、Fail-Closed 错误码映射，无状态调用 `synapse` CLI 与 `@aether//geo:aether_geo_worker`）。
- **验收标准**：`golangci-lint` + `go test ./...` 全绿；worker 不可用时严格返回结构化 HTTP `503` / `501`（零静默假绿）。

---

### Phase 4：`asset-forge` 原生工作台集成、MCP 工具与基准封板（2 周）

#### `PR-BP11`：`asset-forge` 原生 `Blueprint & Assembly` 工作台 UI（`asset-forge`）
- **新增/修改文件**：
  - `src/core/blueprintGatewayClient.ts`（对齐 `sculptGatewayClient.ts` 的 Fail-Closed HTTP 客户端 + `LeaseStateMachine` / `frozenScopePaths` 写锁保护）
  - `src/components/BlueprintAssemblyWorkspace.tsx`（整合 `@dervgen/forgekit-blueprint` 组件、复用 `ForgeViewportWrapper.tsx` 与 `ModelInspector.tsx`）
  - 扩展 `src/components/MeshHierarchy.tsx` 支持 `Assembly → Part` 蓝图生长状态徽章、一键隔离精修与镜像/焊接触发
- **验收标准**：`pnpm test`、`eslint` 与 `vite.lib.config.ts` 纯 Web 库构建全绿（确认 `src/components/` 零 `electron`/`fs`/Three.js 泄漏）。

#### `PR-BP12`：`asset-forge` Go BFF (`:8087`) 与 MCP Agent 工具集（`asset-forge`）
- **新增/修改文件**：
  - `internal/bff/blueprint_proxy.go`（蓝图图包上传缓存与 `:8086` 透传代理）
  - `src/mcp/tools/blueprintTools.ts`（注册 `asset_blueprint_load_pack`、`asset_blueprint_grow_part`、`asset_blueprint_edit_slice_keyframe`、`asset_assembly_attach_part`、`asset_assembly_inspect`，全带 `agent_fix_hint`）
- **验收标准**：`go test ./...` + `src/mcp/` 合约单测全绿。

#### `PR-BP13A`：测试集自动化生模、审核看板生成与人工签核入库工具（`synapse` · Tier 3/4）
- **新增文件**：
  - `python/synapse/bench/blueprint_curator.py`（实现三步闭环的 Step 2 & Step 3：对 `data/blueprints_staging/<slot_id>/` 批量调用蓝图验证与 3D 生长/组装生成 `.glb`；渲染 6 视角转台图、关键切片叠图、五指/焊缝微距图并打包为零 CDN 交互式人工核查 HTML 看板；提供 6 项 Rubric 签核写入 `human_review.json`、计算并锁定 `input_pack_sha256` / `reference_mesh_sha256` / 2D `simhash64`、自动更新 [manifest_v1.json](../benchmarks/blueprint_bench/manifest_v1.json) 与生成 `Tier-Drive` 归档包）
  - `scripts/curate_blueprint_testset.py`
  - `tests/test_blueprint_curator.py`
- **修改文件**：`python/synapse/cli/_recon_parsers.py`、`python/synapse/cli/_recon_cmds_3d.py`（新增 `synapse recon blueprint curate {build-review, approve, reject}` 子命令）
- **验收标准 (`ubuntu24`)**：
  - 合成候选图包一键跑通 `build-review`（产出 `.glb` + 零 CDN HTML 审核看板）→ `approve --reviewer <id> --rubric-all-pass` 锁定哈希更新 manifest；
  - 任一项 Rubric 为 `fail` 时强拒准入 `curated_gold` 并标记 `needs_regen`；`training_allowed=true` 触发 `NEG-BP03` 拦截退码 `10`。

#### `PR-BP13B`：`BlueprintBench-v1` 指标体系、消融评测与 `inspect` 接入（`synapse` · Tier 1/3）
- **新增文件**：
  - `python/synapse/metrics/blueprint_fidelity.py`（纯 NumPy：`ortho_silhouette_iou`、`slice_section_iou`、`crease_snap_distance_mm`、`edge_flow_alignment_deg`、`seam_continuity_mm`、`finger_separation_score`、`hair_penetration_ratio`）
  - `python/synapse/bench/blueprint_bench.py`（4 组消融：`R0 单体基线` / `R1 +正交与512单轴切片` / `R2 +三轴分件高精` / `R3 +布线重拓扑与整机组装` + 零 CDN HTML 报告；强制执行 `NEG-BP09` 拦截未经过人工签核却声明为 `curated_gold` 的条目）
  - `tests/test_blueprint_bench.py`
- **修改文件**：`python/synapse/inspect/`（可选蓝图与焊缝健康检查接入 L0/L1/L2 分流）、[justfile](../justfile)（新增 `just blueprint-bench-fast`）。
- **验收标准 (`ubuntu24`)**：`just blueprint-bench-fast` `< 20s` 纯 CPU 全绿；`NEG-BP09` 未签核注入单测稳定退码 `10`；`import_dag_guard.py --check` 0 越层/0 环。

#### `PR-BP14`：10 例测试集人工核查入库与跨仓端到端封板（跨仓验收）
- 完成 [nano_banana3_prompts_v1.yaml](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml) `BP01..BP10`（首期至少完成 `S1/S2/S3/S4` 全覆盖代表子集并逐步补齐 10/10）的三步闭环：
  1. **Step 1**：Nano Banana 3 按题库产出无损 PNG 蓝图包；
  2. **Step 2**：经 `synapse` + `asset-forge` 生成 3D 模型与审核看板（验证 512 层生长、关键切片修补、五指分离、左右镜像、头发吸附与接口焊接）；
  3. **Step 3**：人工逐项完成 6 项 Rubric 核查并通过 `curate approve` 锁死哈希入库 [manifest_v1.json](../benchmarks/blueprint_bench/manifest_v1.json) 与 `Tier-Drive` 归档，固化 `benchmarks/blueprint_bench/baseline_v1.json` 并更新 [SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) 状态。

---

## §4 统一验收门禁命令清单 (`R-ENV-03` / `R-GIT-03`)

```bash
# 1. synapse (ubuntu24 P0 主力机)
just py-lint
mypy --strict python/synapse tests/ scripts/ tools/
python3 tools/import_dag_guard.py --check
python3 tools/wire_guard.py --check --require-aether
python3 scripts/check_doc_links.py
pytest tests/test_blueprint_*.py -q

# 2. forgekit (ubuntu24)
pnpm test && pnpm lint
node scripts/gen-architecture-facts.mjs --check
cd server/forgekit-gateway && go test ./...

# 3. asset-forge (ubuntu24)
pnpm test && pnpm lint && pnpm build:lib
go test ./...
```

---
type: Guide
title: "SYN-RFC-0077 蓝图 512 层切片生长、语义布线与模块化组装交付与使用说明"
description: "Google Nano Banana 3 多视角线框 + 512 层切片体素生长 + 4 色语义布线重拓扑 + 多组件模块化组装 + BlueprintBench-v1 三步人工精核测试集的端到端架构、使用手册、实测验收结果与质量加固记录。"
tags:
  [
    synapse,
    guide,
    rfc0077,
    blueprint,
    nano_banana_3,
    slice_sdf,
    retopology,
    assembly,
    hair_groom,
    blueprint_bench,
    forgekit,
    asset_forge,
    aether,
    delivery,
  ]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2027-12-10T00:00:00Z"
---

# SYN-RFC-0077 蓝图 512 层切片生长、语义布线与模块化组装交付与使用说明

> **适用范围**：`aether`（Layer 0）· `synapse`（Layer 2.5）· `forgekit`（Layer 3）· `asset-forge`（Layer 4）  
> **规范与计划源**：[SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY](PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [Nano Banana 3 出图手册](guide-nano-banana3-blueprint-assembly-sop.md) · [BlueprintBench-v1 README](../benchmarks/blueprint_bench/README.md)

---

## 1. 能力全景与跨仓架构

本交付将 **Google Nano Banana 3** 生成的多视角正交消隐线框图、4K Contact Sheet 断面切片图与 4 色语义布线提示图，升级为 DervGen 生态内**可复现、可分件组装、可人工精核评测**的工业级 3D 建模工作流：

```mermaid
flowchart LR
  NB3["Nano Banana 3<br/>2K 正交线框 + 4K 4x4/8x8 切片 + 4色布线图"] --> VAL["synapse validate<br/>外框裁剪 / NEG-BP01 防抖 / NEG-BP02 消隐 / NEG-BP03 合规"]
  VAL --> GROW["synapse grow-part<br/>512 层单轴/三轴中位数 SDF 或纯四边 QuadLoft"]
  GROW --> PROJ["synapse project-guides<br/>4 色 2D→3D guides.v1.json"]
  PROJ --> AETHER["@aether//tools:aether_geo_worker<br/>C++20 Guided Cross-Field QuadriFlow"]
  GROW --> ASM["synapse assemble<br/>SeamLoopBridge / SdfSmoothUnion / MirrorSocketClone / ScalpSurfaceAttach"]
  ASM --> GW["forgekit-gateway :8086<br/>无状态 CLI 分发 + 沙箱/超时/JSON Fail-Closed"]
  GW --> BFF["grand-studio BFF :8091 (workshop-asset)<br/>Passport JWT 鉴权代理 + 16 MiB 防截断"]
  BFF --> UI["asset-forge Studio UI & 5 MCP 工具<br/>512 层生长滑块 / 分件组装 / NEG-BP06 头发隔离"]
  ASM --> CUR["BlueprintBench-v1 Curator<br/>零 CDN HTML 6 视角审查面板 + R1..R6 人工签收 (NEG-BP09)"]
```

### 1.1 四仓库职责与核心入口

| 层级 | 仓库 | 核心交付模块 | 职责边界 |
| :--- | :--- | :--- | :--- |
| **Layer 0** | `aether` | `asset_ir/include/aether/asset_ir/blueprint_assembly_ir.h`<br/>`tools/geo_worker_mesh_ops.cc` | `BlueprintAssemblyIR` C++20 SSOT（`NEG-BP03/BP06`、自镜像/自连接/接口名校验）；`aether_geo_worker --algorithm quadriflow` 原生消费 `guides.v1.json` 与 `symmetry_axis` |
| **Layer 2.5** | `synapse` | `python/synapse/recon/blueprint/{schema,_vision,ingest,slice_sdf,quad_loft,guide_project,retopo_bridge,_connectors,assembler,stages}.py`<br/>`python/synapse/bridge/aether_geo_worker_client.py`<br/>`python/synapse/bench/{blueprint_curator,_blueprint_review_html,blueprint_bench}.py`<br/>`python/synapse/metrics/blueprint_fidelity.py` | 2D 蓝图校验、外框自动裁剪与双轴包络对齐、512 层 SDF/QuadLoft 生长、4 色布线投影、4 类连接器多组件组装、`.fmesh.bin` `kFaceCounts` 解码、`BlueprintBench-v1` 精核与消融评测 |
| **Layer 3** | `forgekit` | `packages/asset-ir/src/blueprint-assembly-ir.ts`<br/>`packages/mesh-core/src/{wgp-socket,blueprint-slice-state}.ts`<br/>`packages/mesh-react/src/react/blueprint/*.tsx`<br/>`server/forgekit-gateway/internal/gateway/blueprint_handler.go` | 零新包 Headless IR 与 512 层不可变切片状态机；5 个 Studio React 组件；Go 1.27.4 `:8086` 无状态网关（沙箱/防注入/504 超时/502 非 JSON Fail-Closed） |
| **Layer 4** | `asset-forge` | `src/core/blueprintGatewayClient.ts`<br/>`src/components/{BlueprintAssemblyWorkspace,MeshHierarchy}.tsx`<br/>`internal/bff/blueprint_proxy.go`<br/>`src/mcp/tools/blueprintTools.ts` | 纯 Web/React 19 Studio 工作台（SWMR Lease + `frozenScopePaths` 守卫）、Go BFF `:8087` Passport 鉴权代理、5 个 `asset_blueprint_*` / `asset_assembly_*` MCP 工具 |

---

## 2. 快速上手指南

### 2.1 单部件：从 Nano Banana 3 蓝图长出 512 层 3D 模型

1. **按 Prompt 题库出图**（参考 [nano_banana3_prompts_v1.yaml](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml) 与 [出图 SOP](guide-nano-banana3-blueprint-assembly-sop.md)）：
   - 2K 正交消隐线框（`ortho_front.png`、`ortho_side.png`、`ortho_top.png`），外框使用 `2px #CCCCCC` 留白校准框；
   - 4K 4×4 或 8×8 Contact Sheet 断面切片（`slices_y_4x4_4k.png`），实心 `#404040`、空腔纯白 `#FFFFFF`；**强烈建议在每格内加极淡 `1px #E8E8E8` 固定中心十字准星**，避免把手/手臂等非对称凸起拉偏主体圆心；
   - 4 色语义布线图（`guides_front.png`）：`#FF0000` 硬折痕/接口环、`#0066FF` 主循环边、`#00B84C` 对称/UV 接缝、`#000000` 基础轮廓。
2. **校验蓝图包（`NEG-BP01/02/03`）**：
   ```bash
   uv run synapse recon blueprint validate data/blueprints_staging/BP01_ceramic_mug_hollow --json
   ```
3. **执行 512 层 SDF 生长（或纯四边 `quad-loft` / 三轴 `triplanar`）**：
   ```bash
   # 单轴 512 层体积生长（适合杯体/容器/器物）
   uv run synapse recon blueprint grow-part data/blueprints_staging/BP01_ceramic_mug_hollow \
     --mode single --layers 512 --grid-res 128 --save-volume -o output/bp01 --json

   # 三轴中位数共识生长（适合五指人手、多孔支架，彻底消除悬垂粘连）
   uv run synapse recon blueprint grow-part data/blueprints_staging/BP05_human_hand_five_fingers \
     --mode triplanar --layers 512 --grid-res 128 -o output/bp05 --json

   # 纯四边截面放样（quad_ratio == 1.0，适合肢体/躯干/护甲）
   uv run synapse recon blueprint grow-part data/blueprints_staging/BP07_human_arm_quad_loft \
     --mode quad-loft --ring-vertices 24 --num-rings 48 -o output/bp07 --json
   ```
4. **4 色布线投影与 C++20 Guided QuadriFlow 重拓扑**：
   ```bash
   uv run synapse recon blueprint project-guides data/blueprints_staging/BP01_ceramic_mug_hollow \
     --mesh output/bp01/BP01_ceramic_mug_hollow.glb -o output/bp01/guides --json
   ```

### 2.2 多组件组装：人体躯干 + 独立高精度手臂/五指手 + 独立头发

在 `assembly_blueprint.v1.json` 中声明独立子件与 4 类连接器：
- **`seam_loop_bridge`**：肩/腕/颈/踝开放边界环按相同顶点数无缝缝合（保留开放环 `NEG-BP05`）；
- **`sdf_smooth_union`**：关节过渡区局部 C1 平滑过渡融合；
- **`mirror_clone`（`MirrorSocketClone`）**：左臂/左手确定性 X 轴镜像生成右臂/右手并自动翻面与 `socket_*_l ↔ socket_*_r` 接口重映射；
- **`scalp_surface_attach`**：独立头发挂载至 `WearableSlot.HairScalp`（**`NEG-BP06` 强制禁止与皮肤发生布尔合并**，并输出 `max_hair_penetration_ratio` 穿插检测）。

```bash
uv run synapse recon blueprint assemble data/blueprints_staging/BP09_humanoid_modular_assembly \
  --layers 256 --grid-res 64 -o output/bp09_assembly --json
```

### 2.3 `BlueprintBench-v1` 三步人工精核测试集工作流

```bash
# Step 1: 将 Nano Banana 3 生成图按 slot_id 放入 data/blueprints_staging/<slot_id>/

# Step 2: 一键校验 + 3D 生长 + 4色布线投影 + 生成 Antigravity 原生 Markdown 审查报告 (review_dashboard.md)
uv run synapse recon blueprint curate build-review BP01_ceramic_mug_hollow \
  data/blueprints_staging/BP01_ceramic_mug_hollow \
  -o data/blueprints_staging/BP01_ceramic_mug_hollow/review \
  --layers 128 --grid-res 64 --json

# Step 3a: 在 Antigravity 中直接打开 review/review_dashboard.md 目视核查 R1..R6（含 6 视角 PNG 与切片条带）；合格则签收入库
uv run synapse recon blueprint curate approve BP01_ceramic_mug_hollow \
  --manifest benchmarks/blueprint_bench/manifest_v1.json \
  --bundle-dir data/blueprints_staging/BP01_ceramic_mug_hollow/review \
  --reviewer <your_name> --pass-all --r6-na

# Step 3b: 若发现源图漂移/分层阶梯/粘连等缺陷，驳回并记录重绘原因
uv run synapse recon blueprint curate reject BP01_ceramic_mug_hollow \
  --manifest benchmarks/blueprint_bench/manifest_v1.json \
  --reviewer <your_name> --status needs_regen --notes "固定中心十字准星重绘"

# 运行 Tier-3 快速 4 配方消融门禁（< 7s CPU）
just blueprint-bench-fast
```

### 2.4 Studio UI 与 MCP 接入

- **服务端启动链路**：`asset-forge` BFF (`:8087`, Passport JWT 鉴权) → `FORGEKIT_GATEWAY_URL=http://127.0.0.1:8086` (`forgekit-gateway`, 配置 `SYNAPSE_CLI_BIN` 与 `SANDBOX_DIR`) → 无状态 `synapse` CLI。
- **5 个 Agent MCP 工具**（位于 `asset-forge/src/mcp/tools/blueprintTools.ts`）：
  1. `asset_blueprint_load_pack`（校验 `NEG-BP03` 并初始化会话）
  2. `asset_blueprint_grow_part`（调度远程 512 层生长）
  3. `asset_blueprint_edit_slice_keyframe`（编辑 2D 切片外轮廓/内腔孔洞控制点）
  4. `asset_assembly_attach_part`（组装连接器并强制校验 `NEG-BP06` 与规范 `socket_<stem>`）
  5. `asset_assembly_inspect`（读取装配图与可选远程组装结果）

---

## 3. 质量评审、实测改进与验证记录（2026-12-10）

在完成初始 15 个 PR 后，我们对全部 4 仓库进行了深度源码审计与真机闭环试跑（真实 Nano Banana 3 `BP01_ceramic_mug_hollow` + 真实编译 `@aether//tools:aether_geo_worker`），定位并修复了以下 P0/P1 问题：

| 级别 | 仓库 | 发现问题 | 修复与实测改进 |
| :--- | :--- | :--- | :--- |
| **P0** | `synapse` | Contact Sheet 切片拆分前未先裁剪外层 `#CCCCCC` 校准框，导致真实 Nano Banana 3 4×4 切片图 4 行系统性错位、杯身出现水平裂隙与把手断裂；且未叠加侧视图深度（Z）对齐 | `split_contact_sheet_and_align` 接入 `detect_and_crop_calibration_frame` + 侧视 Y/Z 轴对齐 + 阈值收紧至 `160`；真实 `BP01` `mean_slice_section_iou` 从 **`0.9614` 跃升至 `0.9966`**，杯体与 D 形把手完整连续 |
| **P0** | `synapse` | 审查面板 6 视角预览光栅化器用 `np.concatenate` 拼接 7 采样点，导致远处三角质心覆盖近处三角顶点并产生黑点噪点 | 改为按三角交错的 10 点重心网格（`np.repeat` + 严格后向前排序）并扩大精确重心光栅化上限；高密网格内部 0 针孔黑点 |
| **P0** | `synapse` | 真机联调 `synapse ↔ aether_geo_worker` 时，`guides.v1.json` 位于独立临时目录触发 worker 沙箱 `rc=4`；且 `read_fmesh_bin` 未解码 `kFaceCounts`（`semantic_id=13`）四边形流 | `AetherGeoWorkerClient` 自动将 `guides.v1.json` 暂存至 worker 同级沙箱目录，并支持纯四边/纯三角/混合多边形流解码；实机往返 `edge_flow_alignment_deg=10.37°`（PR `#541`） |
| **P0** | `forgekit` | `forgekit-gateway` 在 `synapse` 退出码 `0` 但 stdout 非 JSON 或超 16 MiB 截断时返回 HTTP `200`；超时先命中 `*exec.ExitError` 导致 `504` 死代码；缺少前导 `-` 参数注入与符号链接逃逸防护 | 强制非 JSON/截断回落 `502`、优先检查 `runCtx.Err()` 返回 `504`、拦截 `-` 开头路径与 `EvalSymlinks` 沙箱逃逸、补齐 `ring_vertices`/`num_rings`/漂移参数边界（`forgekit#518`） |
| **P0** | `asset-forge` | `BlueprintGatewayClient` 在 `200 OK` 非 JSON 时静默返回 `{ ok: true, data: {} }`；默认指向 `:8086` 绕过 BFF 鉴权；`blueprint_proxy.go` 响应超 16 MiB 静默截断；MCP 工具允许非法 `mode` 绕过 `NEG-BP06` 且未限制 `gateway_url`（SSRF） | 全链路 Fail-Closed（`502 INVALID_JSON_RESPONSE` / `RESPONSE_TOO_LARGE` / `504 GATEWAY_TIMEOUT`）、默认指向 `:8087` BFF、MCP 强制 `mode` 白名单 / `socket_<stem>` / 回环 SSRF 校验 / `NaN` 防护、Studio UI 补齐 `try/finally` 与 props 同步 |
| **P1** | `aether` & `forgekit` | C++ 与 TS `BlueprintAssemblyIR` 校验未统一拦截自镜像、自连接、重复 `connector_id`、裸 `"socket_"` 及空 `part_id`，TS 缺少 `normalizeSocketName()` | C++ (`aether#942`) 与 TS (`forgekit#518`) 校验规则 100% 对齐并通过全量单测 |

---

## 4. 安全与合规红线速查

- **`NEG-BP01`（跨视角/跨切片防抖）**：正交视图高度/宽度漂移默认 `<= 8%`，Contact Sheet 格间包络漂移默认 `<= 10%`（试跑审查可通过 `--max-slice-drift` 放宽以诊断源图，但黄金入库须通过人工 `R1`）。
- **`NEG-BP02`（消隐防污染）**：拒绝无消隐背面透视线灰雾与实心阴影干扰。
- **`NEG-BP03`（反蒸馏合规）**：凡 Nano Banana 3 / Gemini Web 产出的蓝图包，强制锁定 `training_allowed = false`，严禁进入任何模型训练/微调集。
- **`NEG-BP04`（零静默退化）**：生产轨道 `strict_native=True` 缺失 `@aether//tools:aether_geo_worker` 时强制返回退出码 `50`。
- **`NEG-BP05`（开放环保护）**：组装部件的肩/腕/颈/踝开放边界环严禁在切片生长阶段被错误封口。
- **`NEG-BP06`（独立头发隔离）**：`WearableSlot.HairScalp` / `hair_groom` / `hair_clumps` 严禁与皮肤做布尔合并（`seam_loop_bridge` / `sdf_smooth_union`），必须使用 `scalp_surface_attach`。
- **`NEG-BP09`（人工精核门禁）**：`BlueprintBench-v1` 黄金评测加载器强制拒绝任何未完成 `R1..R6` 人工签收与哈希锁定的资产。

---

## 5. `SYN-RFC-0078` 融合扩展：`Image → WGP-Geo → 3D` 参数化程序化建模

在 `SYN-RFC-0077`（512 层体素切片生长 + 模块化装配）基础上，`SYN-RFC-0078` 进一步引入 **WGP-Geo v1.0（`wgp_geo_blueprint.v1`）** 混合几何程序中间层，将刚体/对称器物（`revolve` / `extrude` / `quad_loft` / `bevel` / `boolean`）与有机细节叶节点（`field_leaf` 复用 512 层 `slice_triplanar_512` / `hair_groom_pack`）收敛到同一份可参数化编辑的 `.wgp` 蓝图，并与五仓工具链全面打通：

### 5.1 五仓协同与统一入口

| 仓库 | WGP-Geo 融合能力 | 关键入口 |
| :--- | :--- | :--- |
| **`wgp`** (`#113`) | `wgp_geo_blueprint.schema.json` + 形式化静态验证器（配对扫描线最小壁厚校验、`NEG-BP03` 溯源、`wearable_slot`、`bevel` 修饰器、裸 `socket_` 拦截） | `schema/wgp_geo_blueprint.schema.json` · `python/wgp/geo_verifier.py` |
| **`aether`** (`#945`) | `aether_geo_worker` 新增原生 C++20 `--algorithm bevel_creases` 与 `--algorithm profile_sweep`（`revolve` / `extrude`，支持无 `--input` 直接生成） | `tools/geo_worker_mesh_ops.cc` · `tools/worker_cli.cc` |
| **`synapse`** | 编译器拓扑排序融合 `connections`、并查集多跳链式装配、`open_boundary_ring` 边界环吸附、`bevel` 修饰器、块最小下采样+外围漫水填充真实线框图接入、不对称核心+凸起自动拆解（如陶瓷杯身+把手）、JobBundle Stage (`wgp_geo_compile`/`wgp_geo_decompose`)、Antigravity 原生 Markdown 报告（`review_dashboard.md` / `wgp_calib_report.md` / `wgp_roundtrip_24slot_replay.md`） | `python/synapse/recon/wgp_geo/` · `python/synapse/cli/_recon_wgp_geo.py` |
| **`forgekit`** (`#523`) | `WgpGeoBlueprintIR` TS 校验全量对齐 + `forgekit-gateway` 新增 `POST /api/v1/blueprint/wgp-{compile,verify,decompose}`（含 `/v1/*` 别名） | `packages/asset-ir/src/wgp-geo-ir.ts` · `server/forgekit-gateway/internal/gateway/blueprint_handler.go` |
| **`asset-forge`** (`#210`) | BFF `:8087` 鉴权代理 `/api/v1/blueprint/wgp-{compile,verify,decompose}` + `BlueprintGatewayClient` SWMR Lease 守卫 + 3 个 MCP 工具（`asset_wgp_compile` / `asset_wgp_decompose` / `asset_wgp_set_params`）+ `BlueprintAssemblyWorkspace` 参数滑块面板 | `internal/bff/blueprint_proxy.go` · `src/mcp/tools/blueprintTools.ts` · `src/components/BlueprintAssemblyWorkspace.tsx` |

### 5.2 快速命令行示例（`Image → WGP-Geo → 3D`）

```bash
# 1. 从真实 Nano Banana 3 正交线框图逆向拆解为参数化 .wgp + 流形 .glb + Antigravity review_dashboard.md
PYTHONPATH=python python -m synapse.cli recon wgp-geo decompose \
  --views-dir data/blueprints_staging/BP01_ceramic_mug_hollow \
  --blueprint-id BP01_wgp_mug \
  --category prop.vessel \
  --bbox 0.12,0.10,0.09 \
  --max-rounds 2 \
  -o data/blueprints_staging/BP01_ceramic_mug_hollow/wgp_decompose \
  --json

# 2. 修改 @param 参数并确定性重编译（NEG-WG05 零漂移校验）
PYTHONPATH=python python -m synapse.cli recon wgp-geo compile \
  data/blueprints_staging/BP01_ceramic_mug_hollow/wgp_decompose/BP01_wgp_mug.wgp \
  --param primary_body_r_scale=1.08 \
  --strict-determinism \
  -o /tmp/bp01_wgp_recompiled --json
```

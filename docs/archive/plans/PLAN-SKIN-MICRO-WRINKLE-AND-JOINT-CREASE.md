---
type: Implementation
title: "PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE: SYN-RFC-0079 皮肤微褶皱与手部/全身关节动态折痕跨仓实施计划"
description: "SYN-RFC-0079 (SkinWrinkleSystem-v1) 的 4 阶段 10 原子 PR 跨仓实施计划（aether / synapse / fulgur / forgekit / asset-forge），涵盖 Layer 0 SSOT、Nano Banana 3 双姿态微结构烘焙、Fulgur 实时应变与双态 RNM 混合、Studio/MCP 检视工具与 SkinWrinkleBench-v1 验收。"
tags: [synapse, plan, rfc0079, skin_wrinkle, joint_crease, hand_anatomy, micro_displacement, openpbr, aether, fulgur, forgekit, asset_forge]
status: completed
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
related_repos: [aether, synapse, fulgur, forgekit, asset-forge]
sources:
  - "SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md"
  - "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
  - "SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
---

# PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE: 皮肤微褶皱与关节动态折痕跨仓实施计划

- **关联规范**: [SYN-RFC-0079 (SkinWrinkleSystem-v1)](../../SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md)
- **前置已封板基线**: [SYN-RFC-0072 (人脸 PBR 贴图)](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [SYN-RFC-0077 (蓝图切片生长与分件组装)](../../SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [SYN-RFC-0078 (WGP-Geo 确定性建模)](../../SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md)
- **治理红线**: 严格遵循 `R-ARCH-01`（跨仓契约收归 Layer 0 `aether`）、`1 PR = 1 Repo`、总计 **10 原子 PR**（$\le 12$ PRs）、同 Wave 内零同仓并发 PR、全量反静默失败核对与 `NEG-SW01 ~ NEG-SW08` 门禁。

> **写作说明**：本计划中所有尚未新建的未来代码/测试/文档路径均采用反引号标示，仅对仓内已存在文件使用相对 Markdown 链接，确保 `scripts/check_doc_links.py` 始终保持 `0 broken`。

---

## 1. `origin/main` 实仓基线盘点（复用锚点）

实施前已在五仓 `origin/main` 核实以下真实模块，本计划严禁重复造轮子，全部采用增量扩展与复用：

| 仓库 | 已核实真实文件（`origin/main`） | 本计划复用策略 |
|---|---|---|
| `aether` | `asset_ir/include/aether/asset_ir/material_ir.h` (`L289–403`)<br>`asset_ir/include/aether/asset_ir/material_layers.h` (`L48–221`)<br>`asset_ir/include/aether/asset_ir/texture_ir.h` (`L273`) | 保留既有 `wrinkle_map`、`wrinkle_tension_weight`、`displacement_map` 与 `max_subdiv_level (0..6)`；新增 `skin_wrinkle_ir.h` 并在 `MaterialIR` / `MaterialLayers` 增量挂载 `std::optional<SkinWrinkleBankIR>` |
| `synapse` | `python/synapse/recon/face_tex/packager.py` (`DynamicWrinkleBank`)<br>`python/synapse/recon/face_tex/delight.py`<br>`python/synapse/recon/blueprint/guide_project.py` | 复用 `face_tex.delight` 去照与 `DynamicWrinkleBank` 打包约定；复用 `blueprint.guide_project` 的 `#0066FF` `deformation_loop` 检验手部 MCP/PIP/DIP 3-Loop 环线 |
| `fulgur` | `engine/shader/shaders/skin_slide_crease_pass.slang`<br>`engine/shader/shaders/morph_skinning_pass.slang`<br>`tools/effect-showcase/effects_animation.cc` (`L905–966`) | 保留 `skin_slide_crease_pass.slang` 既有筋膜切向滑移与 `dstPhysioState.w` (`creaseStrain`)，扩展骨骼转角 + 逐顶点边应变融合输入与 OpenPBR Skin 双态 RNM/Toksvig 混合 |
| `forgekit` | `packages/asset-ir/src/` · `gateway/` (`:8086`) | 与 `aether` `skin_wrinkle_ir.h` 1:1 对齐 TS 类型，复用 `:8086` Blueprint 网关路由模式 |
| `asset-forge` | BFF `:8087` · Studio Blueprint Inspector · MCP Server | 沿用 `BlueprintGatewayClient` 代理模式与 `asset_wgp_*` MCP 注册模式 |

---

## 2. 跨仓依赖拓扑与并行波次 (DAG)

```mermaid
flowchart TD
    P0["Phase 0 (本 PR · synapse)\nSYN-RFC-0079 + PLAN + 索引注册"]

    subgraph W1["Phase 1: Layer 0 / TS SSOT 契约"]
        SW01["PR-SW01 [aether]\nskin_wrinkle_ir.h + MaterialIR/Layers + C++ 单测"]
        SW02["PR-SW02 [forgekit]\n@dervgen/forgekit-asset-ir TS 镜像与校验器"]
    end

    subgraph W2["Phase 2: Synapse 双姿态烘焙与评测基准"]
        SW03["PR-SW03 [synapse]\npart_manifest.v1 detail_reference\n+ 手部 3-Loop 拓扑门禁 (NEG-SW01/02/06)"]
        SW04["PR-SW04 [synapse]\nsynapse.recon.skin_detail\n双姿态 TPS 配准 + 三频分解烘焙"]
        SW05["PR-SW05 [synapse]\nCLI skin-detail + Stage skin_detail_bake\n+ BP02 手部试点"]
        SW06["PR-SW06 [synapse]\nSkinWrinkleBench-v1 (6 资产 × I-VI 肤色)\n+ Antigravity Markdown 看板"]
    end

    subgraph W3["Phase 3: Fulgur 实时应变与双态混合"]
        SW07["PR-SW07 [fulgur]\n骨骼转角 + 逐顶点边应变 ε_i\n+ skin_slide_crease_pass 融合 + 双态 RNM/Toksvig"]
        SW08["PR-SW08 [fulgur]\nHero 手部 0°↔90° 动态褶皱\n视觉回归 + 性能门禁 (<0.35ms)"]
    end

    subgraph W4["Phase 4: ForgeKit Gateway & Asset-Forge Studio/MCP"]
        SW09["PR-SW09 [forgekit]\n:8086 /api/v1/blueprint/skin-detail-bake\n+ Studio 关节弯曲状态模型"]
        SW10["PR-SW10 [asset-forge]\nBFF :8087 + Studio 0-100% 弯曲滑块\n+ MCP asset_skin_{bake_wrinkles,preview_tension}"]
    end

    P0 --> SW01
    SW01 --> SW02
    SW01 --> SW03
    SW03 --> SW04
    SW04 --> SW05
    SW05 --> SW06
    SW01 --> SW07
    SW05 --> SW08
    SW07 --> SW08
    SW02 --> SW09
    SW05 --> SW09
    SW08 --> SW10
    SW09 --> SW10
```

> **并行调度提示**：
> - `PR-SW02 [forgekit]`、`PR-SW03 [synapse]` 与 `PR-SW07 [fulgur]` 在 `PR-SW01 [aether]` 合入后可跨仓完全并行；
> - 同一仓库内严格串行（例如 `PR-SW03 → SW04 → SW05 → SW06` 串行合入 `synapse`，杜绝合并冲突）。

---

## 3. 分阶段原子 PR 清单（`PR-SW01 ~ PR-SW10`）

### Phase 1：Layer 0 与 TypeScript SSOT 契约落地

#### `PR-SW01` [`aether`]：`SkinWrinkleBankIR` 与 `JointWrinkleBinding` SSOT + `MaterialIR` 集成
- **新增/修改文件**：
  - 新增 `asset_ir/include/aether/asset_ir/skin_wrinkle_ir.h`（定义 `SkinWrinkleRegion`、`WrinkleDriverMode`、`JointWrinkleBinding`、`SkinWrinkleBankIR` 与 `ValidateSkinWrinkleBank()`）；
  - 修改 `asset_ir/include/aether/asset_ir/material_ir.h` 与 `material_layers.h`（`MaterialIR` 增量挂载 `std::optional<SkinWrinkleBankIR> skin_wrinkle_bank`，层混合正确传播 `displacement_max_mm` 与绑定表，100% 兼容旧 `wrinkle_map`）；
  - 新增 `asset_ir/tests/skin_wrinkle_ir_test.cc`（覆盖合法/非法通道索引 `>3`、越界 `displacement_max_mm > 2.0mm`、重名冲突与 JSON 往返序列化）。
- **验证门禁（`ubuntu-dev2`）**：
  - `bazel test //asset_ir/... --config=clang` 全绿；
  - `clang-format --dry-run --Werror` & `clang-tidy` 0 error。
- **覆盖红线**：`NEG-SW07`（位移上限静态/运行时校验）。

#### `PR-SW02` [`forgekit`]：`@dervgen/forgekit-asset-ir` TypeScript 镜像与校验器
- **新增/修改文件**：
  - 新增 `packages/asset-ir/src/skin-wrinkle-ir.ts`（1:1 镜像 `SkinWrinkleBankIR`、`JointWrinkleBinding`、`SkinWrinkleRegion`、`WrinkleDriverMode` 与 `validateSkinWrinkleBankIR()`）；
  - 修改 `packages/asset-ir/src/index.ts` 与 `packages/asset-ir/src/material-ir.ts`；
  - 新增 `packages/asset-ir/src/__tests__/skin-wrinkle-ir.test.ts`（含 `aether` 黄金 JSON fixture 双向一致校验）。
- **验证门禁（`ubuntu24`）**：
  - `pnpm --filter @dervgen/forgekit-asset-ir test && pnpm --filter @dervgen/forgekit-asset-ir lint`。

---

### Phase 2：Synapse 双姿态细节入库、烘焙引擎与评测基准

#### `PR-SW03` [`synapse`]：`part_manifest.v1` 双姿态特写扩展与关节 3-Loop 拓扑门禁
- **新增/修改文件**：
  - 修改 `schemas/part_manifest.v1.json` 与 `python/synapse/recon/blueprint/manifest.py`（新增可选 `detail_reference` 字段，校验 `mode=dual_pose_macro_plates`、`training_allowed=false` 溯源锁与双姿态图路径）；
  - 新增 `python/synapse/recon/skin_detail/__init__.py`、`python/synapse/recon/skin_detail/topology_guard.py`（复用 `guide_project.py` 检测手部 `MCP/PIP/DIP` 关节 $\pm 4\text{ mm}$ 范围内闭合 `deformation_loop` $\ge 3$ 环及单手面数 $\le 15,000$ quads）；
  - 新增 `tests/test_skin_detail_manifest_and_topology.py`（含正例与缺失 3-Loop / 超过面数上限 / `training_allowed=true` 拒收负例）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_skin_detail_manifest_and_topology.py -q`。
- **覆盖红线**：`NEG-SW01`、`NEG-SW02`、`NEG-SW06`。

#### `PR-SW04` [`synapse`]：`synapse.recon.skin_detail` 双姿态配准与三频带微结构烘焙器
- **新增/修改文件**：
  - 新增 `python/synapse/recon/skin_detail/contracts.py`（Pydantic 严格模型，1:1 对齐 `aether` `SkinWrinkleBankIR`）；
  - 新增 `python/synapse/recon/skin_detail/dual_pose_align.py`（手部 21 点/肢体解剖地标薄板样条 TPS 配准，将弯曲态特写对齐至中立态 UV）；
  - 新增 `python/synapse/recon/skin_detail/baker.py`（复用 `synapse.recon.face_tex.delight` 去照 + 三频带频域分解 + Poisson 梯度积分生成 `displacement.exr` + RNM 逆差解算 `compress_normal_map` / `stretch_normal_map` / `compress_cavity_map` / `micro_pore_normal_map` + 自动 `region_mask_rgba`）；
  - 新增 `python/synapse/recon/skin_detail/verifier.py`（强校验 `NEG-SW03` 切线 Z 均值 $\ge 0.92$ & 去照左右亮度均衡、`NEG-SW04` 双态角差 $\ge 3.5^\circ$、`NEG-SW07` 位移上限）；
  - 新增 `tests/test_skin_detail_baker.py`（合成双姿态纹样 + 人工退化复制贴图必触发 `NEG-SW04` 失败测试）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_skin_detail_baker.py -q`。
- **覆盖红线**：`NEG-SW03`、`NEG-SW04`、`NEG-SW07`、`NEG-SW08`。

#### `PR-SW05` [`synapse`]：CLI `synapse recon skin-detail`、JobBundle Stage 与 `BP02` 手部试点
- **新增/修改文件**：
  - 修改 `python/synapse/cli/recon.py`（新增 `synapse recon skin-detail bake` 与 `synapse recon skin-detail verify`，支持 `--json` 与确定性退出码 `0/10/20/30/40`）；
  - 修改 `python/synapse/orchestration/stages.py` 与 `schemas/job_bundle.v1.json`（注册第 37 个 Stage `skin_detail_bake`，串联于 `blueprint_assemble` 之后）；
  - 更新 `docs/guide-nano-banana3-blueprint-assembly-sop.md`（补充第 7 节：Nano Banana 3 双姿态手背/掌心特写板 Prompt 模板与拍摄打光红线）；
  - 新增 `benchmarks/blueprint_bench/cases/bp02_hand/detail_reference_pilot.json` 与 `tests/test_skin_detail_cli_and_stage.py`。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_skin_detail_cli_and_stage.py tests/test_orchestration_stages.py -q`；
  - 真实 CLI 冒烟验证 `BP02` 手部网格产出合法 `skin_wrinkle_bank.json` 与全套贴图（退出码 `0`）。

#### `PR-SW06` [`synapse`]：`SkinWrinkleBench-v1` 评测基准与 Antigravity Markdown 看板
- **新增/修改文件**：
  - 新增 `benchmarks/skin_wrinkle_bench/README.md`、`benchmarks/skin_wrinkle_bench/manifest.json`（6 组标定样本：左/右手 × Fitzpatrick I–II / III–IV / V–VI + 肘/膝/颈对照）；
  - 新增 `benchmarks/skin_wrinkle_bench/evaluate.py`（计算 3-Loop 覆盖率、双态法线角差、握拳掌纹 Acutance 增益、去照 $\Delta E_{2000}$ 与 Fitzpatrick 极差，生成 Antigravity 原生可浏览 Markdown 对比报告与法线/应变热力图拼板）；
  - 修改 `justfile`（新增 `just skin-wrinkle-bench-fast` 与 `just skin-wrinkle-bench-replay`）；
  - 新增 `tests/test_skin_wrinkle_bench.py`。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just skin-wrinkle-bench-fast`。
- **覆盖红线**：`NEG-SW05`（Fitzpatrick I–VI 肤色公平性极差 $\le 1.5$）。

---

### Phase 3：Fulgur 实时应变驱动与双态 OpenPBR 着色

#### `PR-SW07` [`fulgur`]：骨骼转角 + 逐顶点边应变 $\epsilon_i$ + 双态 RNM/Toksvig 混合
- **新增/修改文件**：
  - 新增 `engine/shader/shaders/skin_edge_strain_pass.slang`（1-ring 邻接静止边长 $L_{ij}^0$ vs 蒙皮后边长 $L_{ij}$ 计算逐顶点压缩/拉伸应变 $\epsilon_i$）；
  - 修改 `engine/shader/shaders/skin_slide_crease_pass.slang`（向后兼容扩展 `SkinSlideCreasePC`，新增可选 `jointStrainBuffer` 输入，融合筋膜滑移、骨骼转角激活与边应变输出双通道 `(w_compress, w_stretch)`）；
  - 修改 `engine/render/material/openpbr_skin_shading.slang`（接入 `SkinWrinkleBankIR` 采样：RNM 双态法线叠加 + 高频 `micro_pore_normal` 拉伸平滑淡化 + Toksvig 法线方差粗糙度抗锯齿 + 近景自适应微置换）；
  - 修改 `engine/animation/wrinkle_controller.cc`（推广 `computeWrinkleActivation` 支持 `SkinWrinkleRegion` 全量手部与四肢关节绑定）。
- **验证门禁（`ubuntu-dev2`）**：
  - `bazel test //engine/animation/... //engine/shader/... --config=clang` 全绿；
  - `slangc` 全量着色器编译零 warning/error；`clang-format` & `clang-tidy` 0 error。
- **覆盖红线**：`NEG-SW07`（Toksvig 抗锯齿与位移限幅）。

#### `PR-SW08` [`fulgur`]：Hero 手部 `0° 张开 ↔ 90° 握拳` 视觉回归与帧耗门禁
- **新增/修改文件**：
  - 新增 `tests/render/skin_wrinkle_hand_regression_test.cc`（加载 `BP02` 手部 + `SkinWrinkleBankIR`，分别在 `flex=0.0 / 0.5 / 1.0` 三姿态下无头渲染，断言非黑帧、握拳态掌心折痕梯度能量单调递增、指背拉伸区高光平滑、远景 `1.5 m` 闪点方差增幅 $\le 5\%$）；
  - 新增性能微基准测量 `GpuProfiler` 皮肤褶皱 Pass 耗时（`< 0.35 ms @ 1080p`）。
- **验证门禁（`ubuntu-dev2` / `win-dev` GPU）**：
  - `bazel test //tests/render:skin_wrinkle_hand_regression_test` 实卡通过并保存对比截图。

---

### Phase 4：ForgeKit Gateway 与 Asset-Forge Studio / MCP 闭环

#### `PR-SW09` [`forgekit`]：`forgekit-gateway` `:8086` 皮肤烘焙路由与 Studio 关节弯曲状态
- **新增/修改文件**：
  - 新增 `gateway/internal/handler/skin_detail_handler.go`（注册 `POST /api/v1/blueprint/skin-detail-bake` 与 `POST /api/v1/blueprint/skin-detail-verify`，Fail-Closed 透传 `synapse recon skin-detail` 与退出码映射）；
  - 新增 `gateway/internal/handler/skin_detail_handler_test.go`；
  - 修改 `packages/studio-core/src/blueprint/skin-wrinkle-state.ts`（管理 `flexRatio [0,1]`、`overlayMode: shaded | normal | strain_heatmap | mask` 与单指独立弯曲滑块状态）。
- **验证门禁（`ubuntu24`）**：
  - `go test ./... && golangci-lint run`；`pnpm --filter @dervgen/forgekit-studio-core test && lint`。

#### `PR-SW10` [`asset-forge`]：BFF `:8087` 代理、Studio 关节褶皱检视器与 MCP 工具
- **新增/修改文件**：
  - 修改 `packages/bff/src/routes/blueprint.ts` 与 `BlueprintGatewayClient`（代理 `:8086` `skin-detail-bake` / `skin-detail-verify`，默认 fail-closed）；
  - 新增 `packages/studio/src/components/SkinWrinkleInspectorPanel.tsx`（遵循 `forge-ui-design` 200–360px 窄侧边栏规范：提供手部握拳 `0–100%` 实时滑块、单指 MCP/PIP/DIP 联动调节、应变热力图/双态法线对比视图与一键重烘焙按钮）；
  - 新增 `packages/mcp/src/tools/skin-detail-tools.ts`（注册 `asset_skin_bake_wrinkles` 与 `asset_skin_preview_tension` 两个 Agent MCP 工具，返回确定性 JSON 与预览图路径）；
  - 新增 `packages/mcp/src/tools/__tests__/skin-detail-tools.test.ts` 与 Studio 组件单测。
- **验证门禁（`ubuntu24`）**：
  - `pnpm test && pnpm lint && pnpm typecheck` 全绿；
  - 端到端 MCP 调用验证：`asset_skin_bake_wrinkles` → `asset_skin_preview_tension(flex=0.0/0.5/1.0)` 均成功且单调变化。

---

## 4. `NEG-SW01 ~ NEG-SW08` 负面门禁追踪矩阵

| 红线编号 | 检查内容 | 落地 PR | 自动验证方式 |
|---|---|---|---|
| `NEG-SW01` | L1 手部基础网格 $\le 15,000$ quads、切片 $\le 512$ | `PR-SW03` | `topology_guard.py` 单元测试（超标退出码 `10`） |
| `NEG-SW02` | 手指 MCP/PIP/DIP 关节 $\pm 4\text{ mm}$ 内 $\ge 3$ 条闭合 `deformation_loop` | `PR-SW03` | `topology_guard.py` 缺失环线必拒收 |
| `NEG-SW03` | 切线空间法线 Z 均值 $\ge 0.92$、去照左右亮度均衡 $\le 8\%$ | `PR-SW04` | `verifier.py` 合成偏光负例测试 |
| `NEG-SW04` | 双态法线活跃区平均角差 $\ge 3.5^\circ$（禁复制静态贴图） | `PR-SW04` | `verifier.py` 同图复制负例测试（退出码 `40`） |
| `NEG-SW05` | Fitzpatrick I–VI 肤色公平性 $\Delta E_{2000}$ 跨组极差 $\le 1.5$ | `PR-SW06` | `just skin-wrinkle-bench-fast` 门禁 |
| `NEG-SW06` | Nano Banana 3 特写板强制 `training_allowed: false` (`NEG-BP03`) | `PR-SW03` | `part_manifest.v1` schema + 单元测试 |
| `NEG-SW07` | 位移上限（手部 $\le 2.0\text{ mm}$）+ 远景闪点方差增幅 $\le 5\%$ | `PR-SW01`, `SW04`, `SW07`, `SW08` | C++/Python 契约校验 + `fulgur` 远景回归测试 |
| `NEG-SW08` | `strict_native=true` 缺失原生核立即报错退出 `30` | `PR-SW04`, `SW05` | 故障注入单元测试 |

---

## 5. 落地进度追踪台账 (Landing Ledger)

| 序号 | 阶段 | 仓库 | 主题 | 状态 | PR / Commit |
|---|---|---|---|---|---|
| `Phase 0` | 规划立项 | `synapse` | `SYN-RFC-0079` 规范 + 本实施计划 + 文档索引注册 | ✅ Merged | `dervgen/synapse#583` (`579a0e4`) |
| `PR-SW01` | Phase 1 | `aether` | `skin_wrinkle_ir.h` SSOT + `MaterialIR`/`Layers` 集成 | ✅ Merged | `dervgen/aether#952` (`6707b16d`) |
| `PR-SW02` | Phase 1 | `forgekit` | `@dervgen/forgekit-asset-ir` TS 镜像与校验器 | ✅ Merged | `dervgen/forgekit#525` (`4c756fb5`) |
| `PR-SW03` | Phase 2 | `synapse` | `part_manifest.v1` 双姿态特写 + 手部 3-Loop 拓扑门禁 | ✅ Merged | `dervgen/synapse#587` (`57c313a`) |
| `PR-SW04` | Phase 2 | `synapse` | `synapse.recon.skin_detail` 双姿态配准与三频烘焙器 | ✅ Merged | `dervgen/synapse#588` (`167e143`) |
| `PR-SW05` | Phase 2 | `synapse` | CLI `skin-detail` + Stage `skin_detail_bake` + `BP02` 试点 | ✅ Merged | `dervgen/synapse#589` (`3f5d902`) |
| `PR-SW06` | Phase 2 | `synapse` | `SkinWrinkleBench-v1` 与 Antigravity Markdown 看板 | ✅ Merged | `dervgen/synapse#590` (`853d665`) |
| `PR-SW07` | Phase 3 | `fulgur` | 骨骼转角 + 逐顶点边应变 + 双态 RNM/Toksvig 混合 | ✅ Merged | `dervgen/fulgur#1044` (`0c05b108`) |
| `PR-SW08` | Phase 3 | `fulgur` | Hero 手部 `0°↔90°` 视觉回归与 `<0.35ms` 性能门禁 | ✅ Merged | `dervgen/fulgur#1046` (`1885cb77`) |
| `PR-SW09` | Phase 4 | `forgekit` | `:8086` `skin-detail-bake` 路由 + Studio 弯曲状态模型 | ✅ Merged | `dervgen/forgekit#526` (`3337aafe`) |
| `PR-SW10` | Phase 4 | `asset-forge` | BFF `:8087` + Studio 0–100% 滑块 + 2 项 MCP 工具 | ✅ Merged | `dervgen/asset-forge#215` (`1fcefb0`) |

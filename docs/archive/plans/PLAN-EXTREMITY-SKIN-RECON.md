---
type: Implementation
title: "PLAN-EXTREMITY-SKIN-RECON: SYN-RFC-0080 末端肢体（五指全关节、指甲、脚/脚趾/足底与脚踝）高精皮肤纹理与动态折痕实施计划"
description: "SYN-RFC-0080 (ExtremitySkinRecon-v1) 的 4 阶段 5 原子 PR 实施计划（synapse Tier Q1 单仓闭环 PR-EX01..05 + RFC 0131 跨仓晋升交接门禁），涵盖五指 18 分区与足踝 8 分区 103 骨契约、全指/五趾 3-Loop 拓扑守卫、手 21 点/脚 24 点分段 TPS 与多视角 UV 融合、足跟厚角质粗糙度先验与 kNailKeratin 指/趾甲子包烘焙、CLI/Stage #37 及 ExtremitySkinBench-v1 12 例评测看板。"
tags: [synapse, plan, rfc0080, skin_detail, extremity, hand, fingers, nail, foot, ankle, plantar, wrinkle, openpbr, benchmark]
status: completed
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, forgekit, asset-forge]
sources:
  - "SYN-RFC-0080-EXTREMITY-FOOT-ANKLE-NAIL-AND-MULTI-FINGER-SKIN-RECON.md"
  - "SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md"
  - "PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE.md"
---

# PLAN-EXTREMITY-SKIN-RECON: 末端肢体高精皮肤纹理与动态折痕实施计划 (`PR-EX01 ~ PR-EX05`)

- **关联规范**: [SYN-RFC-0080 (ExtremitySkinRecon-v1)](../../SYN-RFC-0080-EXTREMITY-FOOT-ANKLE-NAIL-AND-MULTI-FINGER-SKIN-RECON.md)
- **前置已封板基线**: [SYN-RFC-0079 (SkinWrinkleSystem-v1)](../../SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md) · [PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE](PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE.md) · [SYN-RFC-0072 (人脸 PBR 贴图)](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md)
- **下游晋升规范**: 生态跨仓渲染规范 `all-overview/rfcs/0131-full-body-skin-microdetail-and-muscle-rendering-closure.md`（本计划严守 Tier Q1 单仓 PoC 隔离，**零修改** `aether`/`fulgur`/`caelum-core` 生产代码，仅在 Phase 4 输出验证通过的晋升数据包与契约对齐报告）
- **治理红线**: `1 PR = 1 Repo` · 总计 **5 原子 PR**（$\le 12$ PRs）· `synapse` 仓内严格串行 · 新建单文件严格 $\le 800$ LOC（遵守 `tools/loc_entropy_ratchet.json`）· 零纯 Python 逐像素循环 · `NEG-EX01 ~ NEG-EX07` 全量自动化门禁

> **写作说明**：本计划中所有尚未新建的未来代码/测试/文档路径均采用反引号标示，仅对仓内已存在文件使用相对 Markdown 链接，确保 `scripts/check_doc_links.py` 始终保持 `0 broken`。

---

## 1. `origin/main` 实仓基线盘点（复用锚点与纠偏）

基于 `synapse` 主干（`8d04215`）逐行源码实核，本计划严格增量扩展既有模块，**严禁重复造轮子**，并提前纠正一处骨骼命名对齐细节：

| 仓库/模块 | 已核实真实文件（`origin/main`） | 本计划复用策略与实核纠偏 |
|---|---|---|
| `skin_detail` 核心 | [`contracts.py`](../../../python/synapse/recon/skin_detail/contracts.py) · [`topology_guard.py`](../../../python/synapse/recon/skin_detail/topology_guard.py) · [`dual_pose_align.py`](../../../python/synapse/recon/skin_detail/dual_pose_align.py) · [`baker.py`](../../../python/synapse/recon/skin_detail/baker.py) · [`verifier.py`](../../../python/synapse/recon/skin_detail/verifier.py) | 完整保留 v1 `SkinWrinkleBankSpec`（16 区/4 图集/16 绑定）与 `bake_dual_pose_from_files()` 向后兼容；在同包增量新增 `extremity_*` 与 `nail_pbr` 模块，复用已有前景去背景皮肤掩码（`87c86c9`）、三频分解与 Poisson 梯度积分 |
| 103 骨骨架 SSOT | [`rig_spec.py`](../../../python/synapse/mocap/rig_spec.py)（`HUMANOID_SKELETON_SPEC` 65 骨 + `CINEMA_FULL_BODY_SKELETON_SPEC` 103 骨） | **实核纠偏**：`SYN-RFC-0080 §2.1` 简记为 `toe_{1..5}_{l,r}`，实仓 `rig_spec.py:91-121` 的权威骨骼名为 `toe_hallux_01..03_{l,r}`、`toe_index_01..03_{l,r}`、`toe_middle_01..03_{l,r}`、`toe_ring_01..03_{l,r}`、`toe_pinky_01..03_{l,r}`，搭配 `ankle_{l,r}`、`foot_{l,r}`、`heel_{l,r}`、`ball_{l,r}`；手部五指为 `thumb_01..03_{l,r}`、`index/middle/ring/pinky_01..03_{l,r}`、`hand_{l,r}`。本计划 100% 采用 `rig_spec.py` 权威骨名 |
| 足部比例与去光照 | [`footwear.py`](../../../python/synapse/recon/domains/footwear.py) · [`delight_pbr.py`](../../../python/synapse/recon/face_tex/delight_pbr.py) | 复用 `delight_pbr` 去照亮度均衡与 Fitzpatrick I–VI 肤色评估方法；参考 `footwear.py` 足背/跖屈比例参数 |
| CLI 与 Stage 接线 | [`_recon_skin_detail.py`](../../../python/synapse/cli/_recon_skin_detail.py) · [`_recon_parsers.py`](../../../python/synapse/cli/_recon_parsers.py) · [`_recon_dispatch.py`](../../../python/synapse/cli/_recon_dispatch.py) · [`blueprint.py`](../../../python/synapse/pipeline/stages/blueprint.py) · [`job_bundle.v1.0.schema.json`](../../../schemas/job_bundle.v1.0.schema.json) | 当前 `synapse` 共有 **36 个注册 Stage**（`skin_detail_bake` 为第 36 个）；本计划在 `_recon_skin_detail.py` 增补 `extremity-bake` / `extremity-verify`，并注册第 **37** 个 Stage `extremity_skin_bake` |
| 基准看板与守护 | [`skin_wrinkle_bench/evaluate.py`](../../../benchmarks/skin_wrinkle_bench/evaluate.py) · [`_wire_guard_horizons.py`](../../../tools/_wire_guard_horizons.py) · [`justfile`](../../../justfile) | 统一采用 `synapse.io.report_kit` 生成零 CDN HTML 4× 微距对比看板；在 `_wire_guard_horizons.py` 追加 `SYN-RFC-0080` 契约与 12 例清单校验 |

---

## 2. 依赖拓扑与推进波次 (DAG)

```mermaid
flowchart TD
    P0["Phase 0 (本 PR · synapse)\nSYN-RFC-0080 + 本实施计划 + 文档索引注册"]

    subgraph PH1["Phase 1: 末端解剖契约与 3-Loop 拓扑守卫"]
        EX01["PR-EX01 [synapse]\nextremity_contracts.py (五指18区 + 足踝8区 + NailSubPack)\n+ topology_guard.py 全指/五趾 3-Loop 扩展\n(NEG-EX01 / NEG-EX06 / NEG-EX07)"]
    end

    subgraph PH2["Phase 2: 21/24 点对齐与末端/指甲烘焙核"]
        EX02["PR-EX02 [synapse]\nextremity_ingest.py (手21点/脚24点地标解析)\n+ extremity_align.py (分段骨骼引导 TPS + Z-Buffer 多视角 UV 融合)"]
        EX03["PR-EX03 [synapse]\nextremity_baker.py (五指/足踝/足跟角质 PBR)\n+ nail_pbr.py (kNailKeratin 三区分割与烘焙)\n+ extremity_verifier.py (NEG-EX02..07)"]
    end

    subgraph PH3["Phase 3: CLI / Stage #37 / 评测看板与晋升准备"]
        EX04["PR-EX04 [synapse]\nCLI skin-detail extremity-{bake,verify}\n+ Stage #37 extremity_skin_bake + wire_guard 契约锁"]
        EX05["PR-EX05 [synapse]\nExtremitySkinBench-v1 (12 例 × I-VI 肤色)\n+ report_kit 零 CDN 4× 微距看板 + RFC 0131 晋升校验"]
    end

    P0 --> EX01 --> EX02 --> EX03 --> EX04 --> EX05
```

> **与姊妹计划（`SYN-RFC-0081` / `SYN-RFC-0082`）跨计划并行调度说明**：
> - `PR-EX01 ~ PR-EX03` 全部收敛于 `python/synapse/recon/skin_detail/`，与 `SYN-RFC-0081`（`recon/muscle_detail/`）和 `SYN-RFC-0082`（`recon/face_tex/` + `recon/domains/micro_groom.py`）零文件冲突，可在独立 `git worktree` 中与另两项计划的 Tier-2 PR 并行研发；
> - `PR-EX04` 涉及共享注册文件（`schemas/job_bundle.v1.0.schema.json`、`pipeline/stages/__init__.py`、`tools/_wire_guard_horizons.py`），须与 `PR-MR04`、`PR-OG05` 串行合入 `main` 以消除合并冲突。

---

## 3. 分阶段原子 PR 清单（`PR-EX01 ~ PR-EX05`）

### Phase 1：末端解剖契约、103 骨精确绑定与全指/五趾 3-Loop 拓扑守卫

#### `PR-EX01` [`synapse`]：`extremity_contracts.py`（v2 契约镜像）与全指/五趾 3-Loop 拓扑守卫
- **目标与设计要点**：
  - 按 `RFC 0131 §3.1` 草案在 `synapse` 侧先行建立严格 Pydantic v2 模型，100% 兼容 `SYN-RFC-0079` v1（`schema_version: Literal[1, 2]`），并将绑定上限扩至 `32`、掩码图集上限扩至 `8` 张 RGBA；
  - 定义**手部五指 18 分区**（`hand_thumb_cmc/mcp/ip`、`hand_{index,middle,ring,pinky}_{mcp,pip,dip}`、`hand_palmar_flexion`、`hand_thenar`、`hand_hypothenar`、`hand_nail_cuticle`）、**足踝 8 分区**（`ankle_anterior_crease`、`ankle_achilles_fold`、`ankle_malleolus_stretch`、`foot_dorsum_tendon`、`foot_toe_mtp`、`foot_toe_ip`、`foot_plantar_arch`、`foot_heel_callus`）及 `NailPBRSubPackSpec`（对齐 `aether` `MaterialCategory::kNailKeratin`）；
  - 提供 `default_full_hand_wrinkle_bindings(side)`（绑定 `rig_spec.py` 全部 15 节指骨 + `hand_{l,r}`）与 `default_foot_ankle_wrinkle_bindings(side)`（绑定 `ankle_{l,r}`、`foot_{l,r}`、`heel_{l,r}`、`ball_{l,r}` 与 `toe_{hallux,index,middle,ring,pinky}_01..02_{l,r}`），并在导入/构造期断言全部骨名存在于 `CINEMA_FULL_BODY_SKELETON_SPEC`；
  - 固化物理置换硬上限校验（`NEG-EX06`：手部 `<= 2.0 mm`、足踝 `<= 3.0 mm`、指甲微棱 `<= 0.25 mm`）与外部参考板 `training_allowed: false` 溯源锁（`NEG-EX07`）；
  - 扩展 `topology_guard.py` 支持批量核验五指全部 15 关节与足踝/五趾 `MTP` 关节 $\pm 4\text{ mm}$ 范围内 $\ge 3$ 条闭合 `deformation_loop` 且零非流形边（`NEG-EX01`，违例退出码 `10`）。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/skin_detail/extremity_contracts.py`（`<= 450 LOC`）；
  - 修改 `python/synapse/recon/skin_detail/topology_guard.py`（增量新增 `EXTREMITY_JOINT_REGIONS_REQUIRING_3_LOOPS`、`audit_extremity_joint_topology()`）；
  - 修改 `python/synapse/recon/skin_detail/__init__.py`（导出新增公开类型）；
  - 新增 `tests/test_extremity_skin_contracts_and_topology.py`（覆盖 103 骨名校验、位移超限负例、缺失单指/单趾 3-Loop 必退 `10`、非流形边负例、`training_allowed=True` 拒收负例）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_extremity_skin_contracts_and_topology.py tests/test_skin_detail_manifest_and_topology.py -q`。
- **覆盖红线**：`NEG-EX01`、`NEG-EX06`、`NEG-EX07`。

---

### Phase 2：手 21 点/脚 24 点地标对齐、多视角 UV 融合、足跟角质与指甲 PBR 烘焙核

#### `PR-EX02` [`synapse`]：`extremity_ingest.py` 与 `extremity_align.py`（双模态配准引擎）
- **目标与设计要点**：
  - **解剖地标与语义解析（`extremity_ingest.py`）**：定义并校验手部 21 点规范地标（腕点 + 5 指 × 4 关节/指尖）与足踝 24 点规范地标（内外踝、跟腱、脚跟底、足弓、5 跖趾 `MTP`、5 趾间 `IP`、5 趾尖 + 5 趾甲床锚点）；支持从外部 JSON 载入或基于规范 UV 模板生成确定性先验，同时基于地标自动生成**非重叠柔边多图集 RGBA 分区掩码**（取代 v1 横向条带近似），以及解剖先验掩码（`glabrous_mask` 无毛厚皮区：掌心/指腹/足底/脚跟；`nail_plate_mask` 甲板区；`callus_mask` 足跟与前掌角质区）；
  - **双模态对齐引擎（`extremity_align.py`）**：
    - *模态 A（2D 双姿态微距板）*：分段骨骼引导薄板样条（Piecewise Bone-Guided TPS Warp），按指骨/趾骨/踝骨分段局部刚体预对齐后再施加平滑 TPS 残差形变，避免手指大角度握拳（`0° ↔ 90°`）或踮脚跖屈时跨指粘连；
    - *模态 B（多视角 3D UV 光度烘焙）*：优先调用 `@aether//geo`（缺原生核且 `strict_native=True` 立即抛 `BackendUnavailableError` 退出码 `30`，履行 `NEG-EX07`），否则使用向量化 NumPy Z-Buffer + 掠射角加权（$\cos^\gamma \theta$）将多视角图像反投并融合至规范 UV，严禁逐像素 Python 循环。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/skin_detail/extremity_ingest.py`（`<= 400 LOC`）；
  - 新增 `python/synapse/recon/skin_detail/extremity_align.py`（`<= 450 LOC`）；
  - 修改 `python/synapse/recon/skin_detail/__init__.py`；
  - 新增 `tests/test_extremity_skin_align.py`（验证五指大角度弯曲 TPS 零跨指重影、多视角 Z-Buffer 融合确定性、柔边掩码非重叠与 `strict_native=True` 缺原生核必退 `30`）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_extremity_skin_align.py -q`。
- **覆盖红线**：`NEG-EX07`。

#### `PR-EX03` [`synapse`]：`extremity_baker.py`、`nail_pbr.py` 与 `extremity_verifier.py`
- **目标与设计要点**：
  - **末端特化皮肤与角质烘焙（`extremity_baker.py`）**：
    - 复用去照算法并对掌心/足底与手背/脚背实施**分区肤色保护**：保证去光照在 Fitzpatrick I–VI 下 $\Delta E_{2000} \le 4.0$、跨肤色极差 $\le 1.5$，且**保留人类自然的掌跖色素较浅对比**不被误抹平（`NEG-EX05`）；
    - 三频带分解产出 `base_normal_map`、`compress_normal_map`、`stretch_normal_map`、`micro_pore_normal_map`、`compress_cavity_map`（掌心三大主纹/足底沟壑）与物理钳制 `displacement_map`（手 `<= 2.0 mm`，足 `<= 3.0 mm`）；
    - **薄皮 vs 厚角质无毛区 PBR 分化**：生成 `roughness_map`（薄皮 `0.42–0.52`，足跟/前掌厚角质 `0.62–0.88`，保证 `delta_roughness >= 0.12` 满足 `NEG-EX04`）与 `fuzz_mask_map`（掌心/指腹/足底/脚跟/指趾甲区域严格置零，均值 `<= 0.01` 满足 `NEG-EX02`），并在脚背伸肌腱区叠加微置换特征；
  - **指/趾甲 `kNailKeratin` 子包重建（`nail_pbr.py`）**：
    - 执行甲床（nail bed）- 甲半月（lunula）- 游离缘（free edge）- 甲小皮（cuticle）四区语义分割；
    - 输出高光剥离后的 `nail_albedo`、`nail_free_edge_thickness`（驱动 `fulgur` `evaluateNailPlateOptics`）、沿指甲生长轴的纵向微棱 `nail_micro_normal`（切线 `z_mean >= 0.96`，微棱高度 `<= 0.25 mm`）与甲沟 `cuticle_ao_cavity`；
  - **负面不变量统一核验器（`extremity_verifier.py`）**：集中校验 `NEG-EX02`（无毛厚皮零毳毛）、`NEG-EX03`（双态活跃区角差 $\ge 3.5^\circ$）、`NEG-EX04`（角质粗糙度解剖单调性 $\ge 0.12$）、`NEG-EX05`（Fitzpatrick 去照与掌跖对比）、`NEG-EX06`（物理置换上限）与指甲 `z_mean >= 0.96`。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/skin_detail/extremity_baker.py`（`<= 550 LOC`）；
  - 新增 `python/synapse/recon/skin_detail/nail_pbr.py`（`<= 350 LOC`）；
  - 新增 `python/synapse/recon/skin_detail/extremity_verifier.py`（`<= 350 LOC`）；
  - 修改 `python/synapse/recon/skin_detail/__init__.py`；
  - 新增 `tests/test_extremity_skin_baker_and_nail.py`（合成五指+指甲与足踝+足跟双姿态样本，并针对每条 `NEG-EX02..07` 构造故障注入负例测试确保必拒收）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_extremity_skin_baker_and_nail.py tests/test_skin_detail_baker.py -q`。
- **覆盖红线**：`NEG-EX02`、`NEG-EX03`、`NEG-EX04`、`NEG-EX05`、`NEG-EX06`、`NEG-EX07`。

---

### Phase 3：CLI / JobBundle Stage #37 接线、`ExtremitySkinBench-v1` 12 例评测看板与晋升交接

#### `PR-EX04` [`synapse`]：CLI `extremity-bake/verify`、Stage #37 `extremity_skin_bake` 与 `wire_guard` 锁
- **目标与设计要点**：
  - 扩展 [`_recon_skin_detail.py`](../../../python/synapse/cli/_recon_skin_detail.py) 新增两个子命令：
    - `synapse recon skin-detail extremity-bake --domain {hand_full,foot_ankle,elbow_knee} --side {l,r} --neutral <dir|img> --flexed <dir|img> [--landmarks <json>] [--strict-native] --out <dir> --json`
    - `synapse recon skin-detail extremity-verify --bank <json> --json`
  - 严格遵守 `AGENTS.md` 退出码契约（`0` 成功 / `10` 参数与位移/拓扑契约错 / `20` 输入缺失 / `30` 缺原生核 / `40` `NEG-EX02..05` 质量熔断）与 `--json` 纯 JSON stdout（报错附带 `"agent_fix_hint"`）；
  - 在 [`python/synapse/pipeline/stages/blueprint.py`](../../../python/synapse/pipeline/stages/blueprint.py) 注册第 37 个 Stage `extremity_skin_bake`（可串联于 `blueprint_assemble` 之后，输出严格镜像 `RFC 0131` `SkinWrinkleBankIR` v2 JSON + `nail_subpack.json`），同步更新 [`python/synapse/pipeline/stages/__init__.py`](../../../python/synapse/pipeline/stages/__init__.py) 与 [`schemas/job_bundle.v1.0.schema.json`](../../../schemas/job_bundle.v1.0.schema.json)；
  - 在 [`tools/_wire_guard_horizons.py`](../../../tools/_wire_guard_horizons.py) 新增 `_check_syn_rfc_0080_extremity_contracts()`（校验五指 18 区/足踝 8 区枚举、103 骨映射完整性、位移上限与 Wire JSON 关键字段）。
- **新增 / 修改文件**：
  - 修改 `python/synapse/cli/_recon_skin_detail.py`（确保修改后仍 `< 400 LOC`）；
  - 修改 `python/synapse/pipeline/stages/blueprint.py`、`python/synapse/pipeline/stages/__init__.py`、`schemas/job_bundle.v1.0.schema.json`；
  - 修改 `tools/_wire_guard_horizons.py`；
  - 新增 `tests/test_extremity_skin_cli_and_stage.py`（端到端验证 `hand_full` 与 `foot_ankle` CLI `--json`、退出码 `0/10/20/30/40` 与 Stage `extremity_skin_bake` 执行）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_extremity_skin_cli_and_stage.py tests/test_wire_schemas.py -q`。

#### `PR-EX05` [`synapse`]：`ExtremitySkinBench-v1` 12 例基准、零 CDN 4× 微距 HTML 看板与 `RFC 0131` 晋升就绪检查
- **目标与设计要点**：
  - 在 `python/synapse/bench/extremity_skin_bench.py` 与 `benchmarks/extremity_skin_bench/` 构建 **12 组标准用例**：
    - 左/右手（五指全关节 + 指甲）× 3 肤色组（Fitzpatrick `I-II` / `III-IV` / `V-VI`）= 6 例；
    - 左/右足踝（脚踝 + 五趾 + 足底 + 脚跟角质 + 趾甲）× 3 肤色组 = 6 例；
  - 支持 `--mode fast`（纯 CPU 回归 `< 30 s` on `ubuntu24`）与 `--mode replay`（高分辨率全量重放），逐项评估并强制断言 `NEG-EX01..07`、Fitzpatrick 跨肤色极差 $\le 1.5\ \Delta E_{2000}$、掌跖色差保留率、足跟角质粗糙度增益 $\ge 0.12$ 与指甲法线 `z_mean >= 0.96`；
  - 复用 `synapse.io.report_kit` 生成**零 CDN 4× 微距对比 HTML 看板**（内嵌双态法线、应变掩码、粗糙度分布、甲板/甲小皮切片与指标门禁表）；
  - 在 `justfile` 注册 `just extremity-skin-bench-fast` 与 `just extremity-skin-bench-replay`，并在 `_wire_guard_horizons.py` 增补 12 例清单覆盖校验；
  - 封板同步回写 [SYN-RFC-0080](../../SYN-RFC-0080-EXTREMITY-FOOT-ANKLE-NAIL-AND-MULTI-FINGER-SKIN-RECON.md) 追踪矩阵并生成面向 `RFC 0131` 的黄金 Wire JSON fixture 供后续 `aether`/`fulgur`/`caelum-core` 消费对齐。
- **新增 / 修改文件**：
  - 新增 `python/synapse/bench/extremity_skin_bench.py`（`<= 600 LOC`）；
  - 新增 `benchmarks/extremity_skin_bench/README.md`、`benchmarks/extremity_skin_bench/manifest.json`、`benchmarks/extremity_skin_bench/evaluate.py`；
  - 修改 `justfile`、`tools/_wire_guard_horizons.py`；
  - 新增 `tests/test_extremity_skin_bench.py`。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just extremity-skin-bench-fast && just py-test tests/test_extremity_skin_*.py -q`（总耗时 `< 30 s`）。

---

## 4. Phase 4 跨仓晋升交接门禁（对接 `RFC 0131`）

本计划遵循 `GOVERNANCE.md §10.1` Tier Q1 科研/重建隔离红线，**不直接跨仓修改底层引擎**。当 `PR-EX01 ~ PR-EX05` 全部合入且满足以下 4 条退出条件后，再向 `all-overview` 提报 `RFC 0131` 晋升 `Accepted` 并立项下游跨仓 `PLAN`：

1. `just extremity-skin-bench-fast` 与 `just extremity-skin-bench-replay` 在 `ubuntu24` 100% 绿灯，12/12 用例全部通过 `NEG-EX01..07`；
2. 导出 `SkinWrinkleBankIR` v2 + `NailPBRSubPack` 黄金 JSON fixture 与 `RFC 0131 §3.1` 枚举（`30..42`, `50..57`）逐字段比对 0 漂移；
3. 提供至少 2 组真实或高保真合成手/足双姿态特写资产的 4× 微距 HTML 视觉验片；
4. 四问反静默核对（存在问、内聚问、接线问、执行问）全部留痕签收。

---

## 5. `NEG-EX01 ~ NEG-EX07` 负面门禁追踪矩阵

| 红线编号 | 检查内容 | 落地 PR | 违例退出码 | 自动验证方式 |
|---|---|---|:---:|---|
| `NEG-EX01` | 五指/五趾声明关节 $\pm 4\text{ mm}$ 内 $\ge 3$ 条闭合 `deformation_loop` 且零非流形边 | `PR-EX01`, `PR-EX05` | `10` | `topology_guard.py` 缺环/非流形负例单测 |
| `NEG-EX02` | 掌心、指腹、足底、脚跟与指/趾甲区域 `fuzz_mask` 均值 $\le 0.01$ | `PR-EX03`, `PR-EX05` | `40` | `extremity_verifier.py` 注入高毳毛负例必拒收 |
| `NEG-EX03` | 伸直 vs 握拳（手）、立姿 vs 跖屈/背屈（足踝）活跃区双态法线平均角差 $\ge 3.5^\circ$ | `PR-EX03`, `PR-EX05` | `40` | `extremity_verifier.py` 同图复制负例必退 `40` |
| `NEG-EX04` | 足跟/足底角质区粗糙度均值显著高于脚背皮肤区（`delta_roughness >= 0.12`） | `PR-EX03`, `PR-EX05` | `40` | `extremity_verifier.py` 平坦粗糙度负例必退 `40` |
| `NEG-EX05` | Fitzpatrick I–VI 去光照 $\Delta E_{2000} \le 4.0$、跨肤色极差 $\le 1.5$、保留手背/掌心自然色差 | `PR-EX03`, `PR-EX05` | `40` | `just extremity-skin-bench-fast` 12 例公平性断言 |
| `NEG-EX06` | 物理置换安全上限：手 $\le 2.0\text{ mm}$、足踝 $\le 3.0\text{ mm}$、指甲微棱 $\le 0.25\text{ mm}$ | `PR-EX01`, `PR-EX03`, `PR-EX04` | `10` | Pydantic 契约校验 + 烘焙钳制单测 |
| `NEG-EX07` | 外部生图参考板强制 `training_allowed: false`；`strict_native=True` 缺 `aether_geo` 立即退 `30` | `PR-EX01`, `PR-EX02`, `PR-EX04` | `10 / 30` | Schema 拒收 + 原生核缺失故障注入单测 |

---

## 6. 落地进度追踪台账 (Landing Ledger)

| 序号 | 阶段 | 仓库 | 主题 | 状态 | PR / Commit |
|---|---|---|---|---|---|
| `Phase 0` | 规划立项 | `synapse` | `SYN-RFC-0080` 规范 + 本实施计划 + 文档索引注册 | ✅ Merged | `dervgen/synapse#594`, `#595` (`35ce91f`) |
| `PR-EX01` | Phase 1 | `synapse` | `extremity_contracts.py` (五指18区/足踝8区/指甲/103骨) + 全指/五趾 3-Loop 守卫 | ✅ Merged | `dervgen/synapse#597` (`11d9864`) |
| `PR-EX02` | Phase 2 | `synapse` | 手 21 点/脚 24 点地标解析 + 分段 TPS 与 Z-Buffer 多视角 UV 对齐 | ✅ Merged | `dervgen/synapse#597` (`11d9864`) |
| `PR-EX03` | Phase 2 | `synapse` | 末端特化 PBR 烘焙器 + 足跟角质 + `nail_pbr` (`kNailKeratin`) + `NEG-EX02..07` 校验器 | ✅ Merged | `dervgen/synapse#597` (`11d9864`) |
| `PR-EX04` | Phase 3 | `synapse` | CLI `extremity-{bake,verify}` + Stage #37 `extremity_skin_bake` + `wire_guard` 锁 | ✅ Merged | `dervgen/synapse#600` (`4c8f96d`) |
| `PR-EX05` | Phase 3 | `synapse` | `ExtremitySkinBench-v1` 12 例看板 + `just` 配方 + `RFC 0131` 晋升就绪校验 | ✅ Merged | `dervgen/synapse#600` (`4c8f96d`) |

---
type: Design
title: "DESIGN: OmniMorph-Forge 多模态参考形态迁移、解剖适配与一致性闭环 (RFC 0124 Layer 2.5 详设)"
description: "synapse.morph (RFC 0124 / PLAN-0192 / Release v7.2.0) 仓库级设计规范：覆盖 Phase 0 ReferenceSanitizer 与双层冻结编译、Phase 1/2 双椭圆透视标定与 5 维空域归因、Phase 3-4 五路由 OmniMorphController 状态机、synapse morph CLI 退出码契约、Slice-0 先导切片与 46 用例基准，以及仿真执行器 vs 跨仓联调的诚实边界。"
tags: [synapse, design, rfc_0124, omnimorph, morph, evaluation, benchmark, revolve, face, anatomy, spdx]
status: active
created_date: "2026-12-08"
last_revised: "2026-12-08"
stale_after: "2027-06-08T00:00:00Z"
related_repos: [synapse, all-overview, aether, tecton, foundary, asset-vault, forgekit, caelum-core, fulgur, anima, asset-forge, grand-studio]
---
# OmniMorph-Forge 多模态参考形态迁移、解剖适配与一致性闭环 (`synapse.morph`)

- **生态上行规范 SSOT (`R-ARCH-01`)**：跨仓顶层 RFC 与四份系统详设归档于 `all-overview`（`rfcs/0124-photo-guided-asset-morphing-and-parity.md` · `designs/0124-photo-guided-asset-morphing/` · `docs/implementation/rfc-0124-landing.md`）。本文档聚焦 **`synapse` Layer 2.5 SDK、控制器、CLI 与 46 用例基准** 的仓内实现与边界。
- **关联交付 PR & 版本**：`PR #405` (`PLAN-0192 PR-192-06`, Phase 0–2 核) · `PR #407` (`PLAN-0192 PR-192-12`, 控制器/CLI/`Slice-0`/46 用例基准) · `PR #408` (**`Release v7.2.0`**)。
- **权威代码落点**：[`python/synapse/morph/`](../python/synapse/morph/__init__.py)（共 9 个模块）· [`tests/test_omnimorph_controller_and_benchmarks.py`](../tests/test_omnimorph_controller_and_benchmarks.py) · `tests/test_omnimorph_phase0_to_2.py`。

---

## §1 架构定位与 9 模块职责矩阵

`synapse.morph` 面向「既有 3D 供体资产 + 多模态参考（照片 / 草图 / 文本约束 / 参考 3D 模型）」的可控形态迁移与一致性闭环，覆盖 7 类目标资产域：
`axisymmetric_prop`、`rigid_prop`、`character_face`、`character_hand`、`character_foot`、`character_hair`、`character_fullbody`。

| 模块 | Phase / 职责 | 核心符号与契约 |
|---|---|---|
| [`morph/schemas.py`](../python/synapse/morph/schemas.py) | 核心契约与退出码 | `MorphTargetSpec`, `NormalizedTargetPack`, `OmniDiffReport`, `DualLevelFreezeSpec`, `OmniMorphExitError`, 退出码 `0/10/20/30/40/50` |
| [`morph/sanitizer.py`](../python/synapse/morph/sanitizer.py) | Phase 0 引用净化、SPDX 与冲突仲裁 | `ReferenceSanitizer`, `check_morph_license_compliance`, `compile_dual_level_freeze`, `arbitrate_conflicts` |
| [`morph/revolve_calibrator.py`](../python/synapse/morph/revolve_calibrator.py) | Phase 1/2-A 旋转体双椭圆透视标定 | `DualEllipseRevolveCalibrator`, `estimate_roll_ransac`, `derotate_mask`, `extract_5_landmarks`, `assert_calibrated_revolve_input` |
| [`morph/diff_engine.py`](../python/synapse/morph/diff_engine.py) | Phase 2 统一差分与拓扑提示引擎 | `OmniDiffEngine`, `OmniDiffGateVerdict`, `compute_contour_chamfer_norm`, `compare_radial_profiles`, `TopologySwitchHint` |
| [`morph/attribution.py`](../python/synapse/morph/attribution.py) | Phase 2-B 5 维空域归因与人类/姿态校验 | `compute_uv_albedo_attribution`, `compute_feathered_occlusion_attribution` (7 区), `evaluate_3d_facial_proportions`, `PoseBracketedIdResult`, `VisibilityBaResult`, `ExpressionAuDecouplingResult`, `DualDomainFreezeResult` |
| [`morph/controller.py`](../python/synapse/morph/controller.py) | Phase 3–4 五路由事务编排与三级门禁 | `OmniMorphController`, `ForgeKitRouteExecutor` (`Protocol`), `SimulatedForgeKitExecutor`, `DualLevelFreezeContract`, `Tier0AnatomyReport`, `Tier2OpticalReport`, `evaluate_domain_gates` |
| [`morph/benchmarks.py`](../python/synapse/morph/benchmarks.py) | `Slice-0` 先导切片与 46 用例基准库 | `run_slice0_pilots` (`S0-1..6`), `build_rfc0124_benchmark_catalog`, `run_benchmark_suite` |
| [`cli/_morph.py`](../python/synapse/cli/_morph.py) | `synapse morph` CLI 分发器 | `register_morph_subparser`, `load_morph_spec_payload`, `dispatch_morph` |
| [`morph/__init__.py`](../python/synapse/morph/__init__.py) | 统一公开 API 门面与零重量级懒导入约束 | 重导出 Phase 0–4 契约、引擎与基准接口 |

---

## §2 Phase 0–2：引用净化、标定、差分与 5 维归因流水线

```mermaid
flowchart LR
    SPEC["MorphTargetSpec<br/>(image / model / text_delta / provenance)"] --> SAN["Phase 0: ReferenceSanitizer<br/>双轨 SPDX + DualLevelFreeze + ConflictArbitration"]
    SAN --> CAL["Phase 1/2-A: DualEllipseRevolveCalibrator<br/>RANSAC 滚转角 + 上下椭圆倾角校正 (NEG-124-01)"]
    SAN --> DIFF["Phase 2: OmniDiffEngine<br/>轮廓 Chamfer + 径向轮廓 r_true(y) RMSE + 拓扑提示"]
    DIFF --> ATTR["Phase 2-B: 5D Attribution<br/>UV Albedo · 7 区遮挡 · 3D 比例 · 姿态分层 · 冻结域静默"]
    CAL --> CTRL["Phase 3-4: OmniMorphController"]
    ATTR --> CTRL
```

1. **双轨 SPDX 与去污消毒 (`ReferenceSanitizer`)**：
   - 输入来源显式标注 `SourceProvenance`（`studio_scan | real_photo | curated_asset | ai_generated | unknown`）；
   - 双许可轨 `EvalLicenseLane`（`commercial` vs `research_eval`）：商用轨下引用研究限定模型（如 `arcface_r100`、`flame_2023`）或非商业 SPDX 供体时，严格触发 `ExitCode 10`（`EXIT_CONTRACT_OR_SPDX_VIOLATION`）；
   - 通过 `compile_dual_level_freeze` 生成几何不可变集合（如人脸变形时锁定 `/meshes/head/rest_positions` 与对称轴），冲突约束经 `arbitrate_conflicts` 裁决，无法调和时触发 `ExitCode 20`（`AbortConflict`）。
2. **双椭圆透视标定 (`DualEllipseRevolveCalibrator`)**：
   - 解决俯仰角与滚转角导致的 1D 半径轮廓系统偏差（`NEG-124-01`），对旋转对称器皿（如波尔多杯→香槟笛）提取滚转 RANSAC、双水平截面椭圆轴比与 5 地标高度对齐。
3. **5 维空域归因 (`attribution.py`)**：
   - `UV Albedo ΔE₀₀`；
   - 基于 `FACE_SEVEN_REGIONS` 的高斯羽化遮挡归因（面积归一化评分）；
   - 3D 面部比例评估与多视角（`0°/±35°/±70°`）姿态分层身份（`PoseBracketedIdResult`）；
   - 可见点重投影 BA（`VisibilityBaResult`）、表情 AU 解耦（`ExpressionAuDecouplingResult`）与双域冻结静默检验（`DualDomainFreezeResult`）。

---

## §3 Phase 3–4：五路由状态机、硬门禁与熔断契约

`OmniMorphController` 协调 5 条标准化操作路由与三级门禁评价：

- **5 路由策略 (`MorphRouteId`)**：`M1-A`（参数化旋转轮廓 / 对称迁移）、`M1-B`（硬表面刚体分件重塑）、`M1-C`（解剖保持面部/肢体局部形变）、`M1-D`（发卡/发丝开放曲面迁移）、`M2`（生成式结构重塑；受 `NEG-124-07` 硬守卫，当 AI 缺陷置信度为 `0.0` 时严格阻断升级至 `M2`）。
- **工具盘与 Profile 约束**：每阶段活跃 Domain Profile 硬上限 `MAX_ACTIVE_DOMAIN_PROFILES <= 2`（LRU 上限 `LRU_PROFILE_CAP <= 3`），严格遵守 `FORGEKIT_MANIFEST_TOOL_COUNT` 零净增工具约束（157 项）。
- **三级不可覆写门禁**：
  - **Tier 0（拓扑与解剖底线）**：`Tier0AnatomyReport`（流形、零退化/负雅可比、双壁净空 `>= 1.2 mm`、`isOpenSurface` 毛发豁免、手/足解剖不变量）；
  - **Tier 1（几何与双域静默）**：轮廓 IoU / 径向轮廓 `r_true(y)` / 姿态分层 3-view ID / 可见 BA / AU 解耦 / 冻结顶点位移与冻结 UV `ΔE₀₀`；
  - **Tier 2（光学与 VLM 审校）**：`Tier2OpticalReport`（`SimCachePin`、`thin_walled=false`、`medium_priority`、`B=256` 微表面分档）+ `FaceJevCritic`（**高分绝不可覆盖 Tier 0/1 硬门禁**）。
- **确定性熔断与退出码 (`NEG-124-05`)**：`MAX_ITERATIONS_HARD_CAP = 8`、`MAX_WALL_CLOCK_SEC_HARD_CAP = 900.0s`、连续 `MAX_CONSECUTIVE_NON_IMPROVING = 2` 轮无改善自动回滚并中止（触发 `ExitCode 40`）。

| 退出码 | 常量 (`morph/schemas.py`) | 语义说明 |
|:---:|---|---|
| `0` | `EXIT_OK` | 全门禁通过或 `--dry-run` 校验合法 |
| `10` | `EXIT_CONTRACT_OR_SPDX_VIOLATION` | Spec 契约、输入合法性、双轨商业 SPDX 或 `DualLevelFreeze` 违规 |
| `20` | `EXIT_CONFLICT_OR_GATE_ABORT` | 不可调和 `AbortConflict`、Spec 文件缺失或终态门禁中止 |
| `30` | `EXIT_BACKEND_UNAVAILABLE` | 推理或几何执行后端不可用（Fail-Closed） |
| `40` | `EXIT_BUDGET_CIRCUIT_BREAKER` | 轮次 (`> 8`)、2 轮停滞或 15 分钟 (`900s`) 熔断超时 |
| `50` | `EXIT_INTERNAL_ERROR` | 非预期内部运行时错误 |

---

## §4 CLI 接口、`Slice-0` 与 46 用例黄金基准 (`benchmarks.py`)

```bash
# 1. Phase 0-2 契约/SPDX/冻结域干跑验证
synapse morph --spec specs/morph_case.json --dry-run --json

# 2. 执行 Slice-0 双先导切片 (S0-1..6: Pilot A 波尔多杯->香槟笛 M1-A + Pilot B 三视角人脸微翘嘴角 M1-C)
synapse morph --slice0 --out /tmp/slice0_report.json --json

# 3. 执行 46 用例 RFC 0124 黄金基准（支持 all | glassware | face | character）
synapse morph --benchmark --suite all --out /tmp/omnimorph_bench.json --json
```

基准目录 `build_rfc0124_benchmark_catalog()` 包含 **`46` 项无真实 PII、符合 `Tier-Git <= 15 MiB` 约束的场景与负向防作弊样例**：
1. **`Glassware-Morph-Bench` (`12` 例)**：双椭圆透视标定、旋转体廓形变形与双壁净空检验；
2. **`Face-Expr-3View-Bench` (`16` 例)**：合成/授权数字人 `0°/+35°/+70°` 表情拟合、7 区羽化归因与冻结域零漂移；
3. **`Character-Morph-Bench` (`18` 例)**：手/足/发解剖形态迁移，含显式 AI 噪声负例与 `NEG-124-06..10` 100% 阻断回归。

---

## §5 诚实边界说明 (`R-GOV-03`)

1. **仓内自测载体 vs 跨仓在线执行**：`synapse.morph` 内置了 `ForgeKitRouteExecutor` 抽象协议与确定性纯进程内执行器 **`SimulatedForgeKitExecutor`** + **`MockFaceJevTransport`**，用于无 GPU `ubuntu24` 确定性验证策略路由、冻结合约、`Slice-0` 与 46 用例门禁；跨仓真实 3D 视口网格变形与 CUDA 路径追踪由 `forgekit` / `caelum-core` / `fulgur` / `anima` 各自实装并经由生态 `IMPL-0124` 集成联调。
2. **DAG 层级注册（已收口）**：`synapse.morph` 在 `tools/import_dag_guard.py` 中已正式登记为 **Tier 3**（Evaluation, training, generation — 仅向下依赖 `bench`、`inspect`、`recon`、`metrics`、`models`、`style`、`errors`、`telemetry`，禁止反向依赖），并通过零周期、零层级违例静态校验。

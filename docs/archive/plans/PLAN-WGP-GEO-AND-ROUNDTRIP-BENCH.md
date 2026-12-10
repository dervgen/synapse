---
type: Implementation
title: "PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH: SYN-RFC-0078 4-Phase 10-PR 跨仓原子实施计划 (PR-WG01 ~ PR-WG10)"
description: "将 SYN-RFC-0078 (WgpGeoRoundTrip-v1) 拆解为 4 个阶段、10 张跨仓原子 PR（覆盖 wgp、synapse、aether 与 forgekit），落地 WGP-Geo v1.0 确定性 3D 几何编译器、Google Drive 24 例分层真值往返基准 (Gate A/B/C) 以及渲染残差参数精调闭环。"
tags: [synapse, plan, rfc0078, wgp, wgp_geo, deterministic_compiler, roundtrip_bench, google_drive, evaluation]
status: superseded
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-06-10T00:00:00Z"
related_repos: [synapse, wgp, aether, forgekit]
sources:
  - resource: "SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md"
    title: "SYN-RFC-0078: WgpGeoRoundTrip-v1 架构规范"
  - resource: "SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
    title: "SYN-RFC-0077: BlueprintAssembly-v1"
  - resource: "PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
    title: "SYN-RFC-0077 实施计划"
---
# PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH (`v1.0`): `SYN-RFC-0078` 4-Phase 10-PR 跨仓原子实施计划

- **计划版本**: `v1.0`（对应 [SYN-RFC-0078](../../SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md) · [交付与使用手册](../../SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md) · [WGP-Calib-v1 四重标定验证计划](PLAN-WGP-CALIB-VERIFICATION-SUITE.md)，无缝衔接已落地的 [SYN-RFC-0077](../../SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) `PR-BP01..04, 06, 07, 13A, 13B`）
- **核心策略**: 先在 **零 AI 介入下跑通 Gate A（`W_GT → 确定性 3D 编译 == M_GT`）** 钉死语言表达力与编译器确定性，再固化 **Google Drive 24 例四梯度真值四元组**，最后推进 `Image → WGP-Geo` 逆向拆解、渲染轮廓残差连续参数精调与 GRPO 强化学习飞轮。
- **工程铁律**:
  1. 尚未创建的文件路径统一以反引号包裹，确保 `python3 scripts/check_doc_links.py` 始终 `0 broken`。
  2. `synapse` 新建 Python 模块严格 `<= 800 LOC`、脚本 `<= 300 LOC`（`tools/architecture_hygiene_guard.py`），全作用域遵守 5-Tier Import DAG（`tools/import_dag_guard.py --check`）与 `mypy --strict`。
  3. `@wgp` 严守 Layer 0.5 零网格依赖、零网络请求与 C++20 核心隔离（`tools/audit_wgp_core_purity.py`）。

---

## §1 四阶段原子 PR 矩阵 (`PR-WG01 ~ PR-WG10` — 全部落地)

| Phase | PR 编号 | 目标仓库与层级 | 落地状态与 PR | 核心交付内容 | 实测验收 (`ubuntu24`) |
| :---: | :---: | :--- | :---: | :--- | :--- |
| **Phase 1**<br>确定性语言与编译器 MVP | **`PR-WG01`** | `wgp` (`L0.5`) | ✅ `dervgen/wgp#112` | `schema/wgp_geo_blueprint.schema.json` + `python/wgp/geo_verifier.py`（`NEG-WG01..04` 静态校验） | `53/53` pytest + `audit_wgp_core_purity` + `bazel build //cmd:wgp_cli` |
| **Phase 1** | **`PR-WG02`** | `synapse` (`L2.5` · Tier 2) | ✅ `dervgen/synapse#538` | [SYN-RFC-0078](../../SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md) + `python/synapse/recon/wgp_geo/`（8 大确定性算子、`WgpGeoCompiler` 与紧凑 DSL） | `4/4` pytest + `mypy --strict` + `NEG-WG05` 双次编译 `0.0 m` 零漂移 |
| **Phase 1** | **`PR-WG03`** | `aether` (`L0`) | ✅ `dervgen/aether#940` | `@aether//geo` 新增无异常 C++20 `profile_sweep.h/.cc`（`revolve_profile` / 带内孔 `extrude_polygon_2d` / `bevel_creases`） | `clang-format --Werror` 0 error + `3/3` Bazel 测试通过 |
| **Phase 2**<br>Google Drive 真值往返基准 | **`PR-WG04`** | `synapse` (`L2.5` · Tier 3/4) | ✅ `dervgen/synapse#539` | [manifest_v1.json](../../../benchmarks/wgp_roundtrip_bench/manifest_v1.json)（24 例 `G1..G4`）+ [wgp_roundtrip_gt.py](../../../python/synapse/bench/wgp_roundtrip_gt.py) + [wgp_roundtrip_bench.py](../../../python/synapse/bench/wgp_roundtrip_bench.py) + `just wgp-roundtrip-bench-fast` | `7/7` pytest；Gate C 闭环实测 `RT01` CD `7.72→0.32 mm`、SSIM `0.628→0.995` |
| **Phase 2** | **`PR-WG05`** | `synapse` (`L2.5`) | ✅ `dervgen/synapse#542` | [wgp_roundtrip_staging.py](../../../python/synapse/bench/wgp_roundtrip_staging.py) + [stage_wgp_roundtrip_gdrive.py](../../../scripts/stage_wgp_roundtrip_gdrive.py)（`.glb/.obj/.npz` 暂存、PNG 四元组与 `DecontamLock`） | `NEG-WG06` + `SimHash64` 去污锁全绿 |
| **Phase 2** | **`PR-WG06`** | `synapse` (`L2.5`) | ✅ `dervgen/synapse#542` | [wgp_roundtrip_catalog.py](../../../python/synapse/bench/wgp_roundtrip_catalog.py) + `just wgp-roundtrip-bench-replay`（24 例 `RT01..RT24` 参考 $W_{\text{GT}}$ 与零 CDN 看板） | `24/24` 全通过（`G1..G4` 各 `6/6`，`F1@2mm = 1.0`，`Holdout SSIM = 1.0`） |
| **Phase 3**<br>逆向视觉拆解与闭环 | **`PR-WG07`** | `synapse` (`L2.5` · Tier 2) | ✅ `dervgen/synapse#543` | [contour_snap.py](../../../python/synapse/recon/wgp_geo/contour_snap.py)（无 OpenCV 边界追踪、RDP 简化、旋转对称内腔与带孔挤出捕捉） | 旋转体与多内孔挤出轮廓 IoU `>= 0.94` |
| **Phase 3** | **`PR-WG08`** | `synapse` (`L2.5` · Tier 2/4) | ✅ `dervgen/synapse#543` | [inverse_decomposer.py](../../../python/synapse/recon/wgp_geo/inverse_decomposer.py) + [_recon_wgp_geo.py](../../../python/synapse/cli/_recon_wgp_geo.py)（`synapse recon wgp-geo {verify,compile,snap-contour,decompose}`） | `7/7` pytest；Gate B `Part_Graph_F1 >= 0.80`；3 轮闭环正向增益 |
| **Phase 3** | **`PR-WG09`** | `forgekit` (`L2.5`) | ✅ `dervgen/forgekit#517` | `@dervgen/forgekit-asset-ir` `wgp-geo-ir.ts` 与 `forgekit-gateway` 无状态 `POST /v1/blueprint/wgp-compile` 路由 | `17/17` Vitest (`156/156`) + `tsc --build` + `eslint` + `go test -race` 全绿 |
| **Phase 4**<br>物理奖励 RL 飞轮 | **`PR-WG10`** | `synapse` (`L2.5` · Tier 3) | ✅ `dervgen/synapse#545` | [wgp_geo_reward.py](../../../python/synapse/rl/wgp_geo_reward.py)（纯商业 SPDX 参数变异生成 + 零 VLM 偏见物理 GRPO 奖励 + `promotion_gate` 联调） | `5/5` pytest + `NEG-BP03` 非商/Web 硬拦截 + 单调晋级门禁全绿 |

---
type: Implementation
title: "PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH: SYN-RFC-0078 4-Phase 10-PR 跨仓原子实施计划 (PR-WG01 ~ PR-WG10)"
description: "将 SYN-RFC-0078 (WgpGeoRoundTrip-v1) 拆解为 4 个阶段、10 张跨仓原子 PR（覆盖 wgp、synapse、aether 与 forgekit），落地 WGP-Geo v1.0 确定性 3D 几何编译器、Google Drive 24 例分层真值往返基准 (Gate A/B/C) 以及渲染残差参数精调闭环。"
tags: [synapse, plan, rfc0078, wgp, wgp_geo, deterministic_compiler, roundtrip_bench, google_drive, evaluation]
status: active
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

- **计划版本**: `v1.0`（对应 [SYN-RFC-0078](SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md)，无缝衔接已落地的 [SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) `PR-BP01..04, 06, 07, 13A, 13B`）
- **核心策略**: 先在 **零 AI 介入下跑通 Gate A（`W_GT → 确定性 3D 编译 == M_GT`）** 钉死语言表达力与编译器确定性，再固化 **Google Drive 24 例四梯度真值四元组**，最后推进 `Image → WGP-Geo` 逆向拆解、渲染轮廓残差连续参数精调与 GRPO 强化学习飞轮。
- **工程铁律**:
  1. 尚未创建的文件路径统一以反引号包裹，确保 `python3 scripts/check_doc_links.py` 始终 `0 broken`。
  2. `synapse` 新建 Python 模块严格 `<= 800 LOC`、脚本 `<= 300 LOC`（`tools/architecture_hygiene_guard.py`），全作用域遵守 5-Tier Import DAG（`tools/import_dag_guard.py --check`）与 `mypy --strict`。
  3. `@wgp` 严守 Layer 0.5 零网格依赖、零网络请求与 C++20 核心隔离（`tools/audit_wgp_core_purity.py`）。

---

## §1 四阶段原子 PR 矩阵 (`PR-WG01 ~ PR-WG10`)

| Phase | PR 编号 | 目标仓库与层级 | 核心交付内容 | 关键门禁与验收命令 (`ubuntu24`) |
| :---: | :---: | :--- | :--- | :--- |
| **Phase 1**<br>确定性语言与编译器 MVP | **`PR-WG01`** | `wgp` (`L0.5`) | `schema/wgp_geo_blueprint.schema.json` + `python/wgp/geo_verifier.py`（`NEG-WG01..04` 参数约束、有机防退化、DAG 无环、壁厚与接口环静态校验） | `pytest tests/python/test_geo_blueprint_schema.py tests/python/test_schema_ssot.py -q` |
| **Phase 1** | **`PR-WG02`** | `synapse` (`L2.5` · Tier 2) | 立项 [SYN-RFC-0078](SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md) + 本计划 + `python/synapse/recon/wgp_geo/`（Pydantic 契约、紧凑 `@blueprint` DSL 解析器、8 大确定性几何算子与 `WgpGeoCompiler` 多部件 GLB 编译器，复用 [quad_loft.py](../python/synapse/recon/blueprint/quad_loft.py)、[slice_sdf.py](../python/synapse/recon/blueprint/slice_sdf.py) 与 [assembler.py](../python/synapse/recon/blueprint/assembler.py)） | `pytest tests/test_wgp_geo_compiler.py -q` + `mypy --strict` + `NEG-WG05` 双次编译漂移 `0.0 m` |
| **Phase 1** | **`PR-WG03`** | `aether` (`L0`) | `@aether//geo` 新增 `profile_sweep.h`（原生 C++20 `revolve_profile` / 带内孔 `extrude_polygon_2d` / `bevel_creases`）并接入 `aether_bridge.py` 双轨互验 | `bazel test //geo/...` + Python Oracle 几何一致性 `< 1e-5 m` |
| **Phase 2**<br>Google Drive 真值往返基准 | **`PR-WG04`** | `synapse` (`L2.5` · Tier 3/4) | `benchmarks/wgp_roundtrip_bench/manifest_v1.json`（Google Drive 24 例 `G1..G4` 母版清单与 SPDX 隔离锁）+ `wgp_roundtrip_gt.py`（精确网格平面相交切片器 $B_{\text{GT}}$ 与多视角/8 隔离新视角渲染器）+ `wgp_roundtrip_bench.py`（**Gate A / Gate B 匈牙利部件匹配 F1 / Gate C 渲染轮廓连续参数闭环精调**）+ `just wgp-roundtrip-bench-fast` | `just wgp-roundtrip-bench-fast` + `pytest tests/test_wgp_roundtrip_bench.py -q` |
| **Phase 2** | **`PR-WG05`** | `synapse` (`L2.5`) | `scripts/stage_wgp_roundtrip_gdrive.py`：在 Colab / `ubuntu24` 从 `gdrive:dervgen/data/` 批量抽取 `RT01..RT24` 真值四元组并归档至 `gdrive:dervgen/data/benchmarks/wgp_roundtrip_bench_v1/` | 24/24 SHA-256 校验通过且 `NEG-BP03` 许可证零越界 |
| **Phase 2** | **`PR-WG06`** | `synapse` (`L2.5`) | 锁死 24 例人工复核参考程序 $W_{\text{GT}}$，输出 Gate A 四梯度基线报告与零 CDN 3D/切片对比看板 | Gate A: G1/G2 `F1@2mm >= 0.92`，G3/G4 `>= 0.85` |
| **Phase 3**<br>逆向视觉拆解与闭环 | **`PR-WG07`** | `synapse` (`L2.5` · Tier 2) | `python/synapse/recon/wgp_geo/contour_snap.py`（2D 对称旋转轴半剖轮廓与带孔多边形自动折线提取，消除 VLM 曲线控制点盲猜） | 旋转体与挤出件轮廓 IoU `>= 0.94` |
| **Phase 3** | **`PR-WG08`** | `synapse` (`L2.5` · Tier 2/4) | `python/synapse/recon/wgp_geo/inverse_decomposer.py`（VLM 结构拆解 + 按需局部锁框调用 Nano Banana 3 切片叶子 + 3 轮渲染残差 `wgp_graph_patch` 与 Powell 参数优化闭环） | Gate B `Compile_Pass_Rate >= 95%`、`Part_Graph_F1 >= 0.80`；Gate C 3 轮闭环正向增益 |
| **Phase 3** | **`PR-WG09`** | `forgekit` (`L2.5`) | `@dervgen/forgekit-asset-ir` 与 `forgekit-gateway` (`:8086`) 接入 `/v1/blueprint/wgp-compile`，支持参数拖拽毫秒级确定性重编译预览 | `pnpm test` & `go test ./...` 全绿 |
| **Phase 4**<br>物理奖励 RL 飞轮 | **`PR-WG10`** | `synapse` (`L2.5` · Tier 3) | 对接 `synapse.rl` / `synapse.rsi`：基于 `CC0 / Apache-2.0` 参数化变异生成训练对，以 `WgpGeoCompiler` 编译后 3D IoU + `Part_Graph_F1` 作为精确无偏 GRPO 奖励 | 严守 `NEG-BP03`（零非商/Web 图入训练）并通过 `promotion_gate` 单调晋级 |

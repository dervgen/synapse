---
type: Implementation
title: "PLAN-WGP-CALIB-VERIFICATION-SUITE: WGP-Calib-v1 标准标定模型库与四重非自对比验证计划 (PR-WC01 ~ PR-WC03)"
description: "构建 10 件套标准 WGP-Geo 标定模型 (WC01..WC10) 与四重独立裁判（闭式数学解析真值、@aether C++20 跨内核差分、trimesh GLB 独立回读、参数区间扫描），辅以含法线诊断与中央剖面切开的零 CDN HTML 工程体检看板，彻底消除 WGP -> 3D 编译器的自对比盲区。"
tags: [synapse, aether, wgp_geo, calibration, verification, oracle, plan]
status: superseded
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-06-10T00:00:00Z"
related_repos: [aether, synapse, wgp]
sources:
  - resource: "SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md"
    title: "SYN-RFC-0078: WgpGeoRoundTrip-v1 架构规范"
  - resource: "PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md"
    title: "SYN-RFC-0078 10-PR 实施计划"
---
# PLAN-WGP-CALIB-VERIFICATION-SUITE (`v1.0`): `WGP-Calib-v1` 标准标定模型与四重独立验证计划

- **目标**：证明 `WGP-Geo → 3D` 编译器（`synapse.recon.wgp_geo` + `@aether//geo`）在**数学尺寸、流形拓扑、左右手系绕序、内腔壁厚、多件装配与 GLB 序列化**上全部真实正确，彻底消除自对比（tautology）盲区（端到端操作说明见 [SYN-RFC-0078 交付与使用手册](../../SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md) · [WGP-Calib-v1 模型库 README](../../../benchmarks/wgp_calib_v1/README.md)）。
- **四重独立裁判（Non-Tautological Multi-Oracle Architecture）**：
  1. **Oracle 1 — 闭式数学解析真值**：独立手算体积 $V$、表面积 $A$、质心 $\mathbf{c}$、欧拉示性数 $\chi = V - E + F = 2 - 2g$、开放边界环数与中截面实心环面积，任何缩放错/反法线/漏焊/误封孔立即失败。
  2. **Oracle 2 — `@aether//geo` C++20 原生跨内核差分**：调用 `//tools:wgp_profile_sweep_oracle` 独立 C++20 编译 `prim`/`revolve`/`extrude`，与 Python 编译器做双向 Chamfer（`<= 1.2 mm`）、体积误差（`<= 2.0%`）与 $\chi$ 一致性比对（离线未传二进制时显式报 `SKIPPED`，传 `--require-aether-oracle` 时 Fail-Closed）。
  3. **Oracle 3 — 第三方 `trimesh` GLB 独立回读验证**：将导出的二进制 `.glb` 交由外部 `trimesh`（纯 NumPy glTF 2.0 回退）重新加载，校验二进制完整、顶点数/面数一致、闭合体 watertight 与正体积。
  4. **Oracle 4 — 参数空间连续扫描**：在每个 `@param` 的 `[min, default, max]` 区间扫描，验证全参数空间均保持流形、正体积且满足 `@constraint`。

## §1 3-PR 原子落地矩阵 (`PR-WC01 ~ PR-WC03`)

| PR 编号 | 仓库 | 状态 | 核心交付 | 实测验收 (`ubuntu24`) |
| :---: | :--- | :---: | :--- | :--- |
| **`PR-WC01`** | `aether` (`L0`) | ✅ `dervgen/aether#943` | `tools/wgp_profile_sweep_oracle.cc` + `//tools:wgp_profile_sweep_oracle`（无异常 C++20 JSON 差分裁判二进制，覆盖 `prim`/`revolve`/`extrude`） | `clang-format --Werror` + `bazel build //tools:wgp_profile_sweep_oracle` + 实时 JSON 校验通过 |
| **`PR-WC02`** | `synapse` (`L2.5`) | ✅ `dervgen/synapse#547` | 10 件套标准标定件 `WC01..WC10`（[wgp_calib_models.py](../../../python/synapse/bench/wgp_calib_models.py) + `benchmarks/wgp_calib_v1/*.wgp`）+ 四重独立裁判引擎（[wgp_calib_verifier.py](../../../python/synapse/bench/wgp_calib_verifier.py)） | **10/10 PASS**：14 个部件 C++20 差分 `CD = 0.0000 mm` / `vol_diff = 0.000%` / `chi` 全精确匹配；10 个 `.glb` 经 `trimesh` 回读 `drift = 0.0 m` |
| **`PR-WC03`** | `synapse` (`L2.5`) | ✅ `dervgen/synapse#547` | 零 CDN 工程体检 HTML 看板（[wgp_calib_report.py](../../../python/synapse/bench/wgp_calib_report.py)）+ [run_wgp_calib_suite.py](../../../scripts/run_wgp_calib_suite.py) + `just wgp-calib-verify` | `3/3` pytest + `ruff` / `mypy --strict` / `import_dag_guard` / `check_doc_links` (0 断链) 全绿 |

## §2 10 件套标准标定件 (`WC01 ~ WC10`)

| ID | 名称 | 覆盖算子 | 核心真值不变量 |
| :--- | :--- | :--- | :--- |
| `WC01` | 解析原语组合件（盒/球/圆环） | `prim` (`box`, `sphere`, `torus`) | 精确解析体积、表面积、圆环亏格 $g=1 \Rightarrow \chi=0$ |
| `WC02` | 中空标定马克杯 | `revolve` + `quad_loft` | 空心精确体积 $\pi(R_o^2 H - R_i^2(H-t))$、中截面内腔环面积 |
| `WC03` | 六孔工业法兰盘 | `extrude` (6 holes) + `prim` | 6 通孔亏格 $g=6 \Rightarrow \chi_{\text{plate}}=-10$、精确减孔体积 |
| `WC04` | 15° 拔模斜度壳体 | `extrude` (`taper_deg=15`) | 精确棱台体积 $\frac{h}{3}(A_0 + A_1 + \sqrt{A_0 A_1})$ |
| `WC05` | 布尔通孔方体 | `boolean` (`difference`) | $LWH - \pi r^2 H$、中央截面可见圆形通孔 |
| `WC06` | 五辐环形阵列轮毂 | `revolve` + `circular_array(5)` + `prim` | 5 重对称质心归零、总体积 $= V_{\text{rim}} + 5V_{\text{spoke}} + V_{\text{hub}}$ |
| `WC07` | 镜像平行机械爪 | `extrude` + `mirror(X)` | 左右爪均严格 `signed_volume > 0`（防镜像反法线）、X 轴镜像对称 |
| `WC08` | 三级 Socket 铰接台灯 | `prim` + `quad_loft` + `revolve` + `attach_to` | 接地 `min_y ≈ 0`、参数全区间扫描保持连通与流形 |
| `WC09` | 开放薄壳夹克袖筒 | `extrude` (open) + `quad_loft` (open) + `mirror` | `NEG-BP05` 精确保留 6 个开放边界环、零非流形边 |
| `WC10` | 凹多边形多孔与 3.2 mm 薄壁压力件 | 凹 `extrude` (2 holes) + 薄壁 `revolve` + `@constraint` | 凹多边形精确面积、3.2 mm 薄壁不穿刺、`@constraint` 联动 |

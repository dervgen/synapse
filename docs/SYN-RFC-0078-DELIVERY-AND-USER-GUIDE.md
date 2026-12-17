---
type: Guide
title: "SYN-RFC-0078 WGP-Geo 确定性建模、往返基准与 WGP-Calib-v1 四重验证交付与使用说明"
description: "SYN-RFC-0078 (WgpGeoRoundTrip-v1, PR-WG01..10) 与 PLAN-WGP-CALIB-V1 (WGP-Calib-v1, PR-WC01..03) 的跨四仓端到端架构、CLI/Justfile 使用手册、.wgp 建模语法速查与 ubuntu24 实测验收报告。"
tags:
  [
    synapse,
    guide,
    rfc0078,
    wgp,
    wgp_geo,
    deterministic_compiler,
    roundtrip_bench,
    wgp_calib,
    aether,
    forgekit,
    delivery,
  ]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-12-10T00:00:00Z"
related_repos: [wgp, aether, synapse, forgekit]
---

# SYN-RFC-0078 `WGP-Geo` 确定性建模、往返基准与 `WGP-Calib-v1` 交付与使用说明

> **适用范围**：`wgp`（Layer 0.5）· `aether`（Layer 0）· `synapse`（Layer 2.5）· `forgekit`（Layer 3）  
> **规范与计划源**：[SYN-RFC-0078](SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md) · [PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH](archive/plans/PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md) · [PLAN-WGP-CALIB-VERIFICATION-SUITE](archive/plans/PLAN-WGP-CALIB-VERIFICATION-SUITE.md) · [WGP-RoundTrip-Bench v1](../benchmarks/wgp_roundtrip_bench/README.md) · [WGP-Calib-v1](../benchmarks/wgp_calib_v1/README.md)

---

## 1. 核心理念与四仓端到端架构

本交付将复杂的 `Image → 3D` 重建任务正交拆解为两段可独立度量的闭环：

1. **后端确定性编译 (`WGP-Geo → 3D`)**：通过声明式 `WGP-Geo v1.0` 语言（8 类正交算子 + 参数约束 + Socket 装配图）确定性编译出保留独立语义子部件、流形闭合且零漂移（$\Delta V_{\max} = 0.0\text{ m}$）的 `.glb` 资产，并由 **`WGP-Calib-v1` 四重非自对比独立裁判** 证明编译器本身 100% 物理与数学正确。
2. **前端逆向视觉拆解与真值往返闭环 (`Image → WGP-Geo`)**：从 Google Drive 24 例四梯度（`G1..G4`）电影级/高精真值母版 $M_{\text{GT}}$ 出发，自动派生输入图 $I_{\text{GT}}$、8 隔离新视角 $V_{\text{holdout}}$ 与程序化真值切片 $B_{\text{GT}}$，通过轮廓捕捉 + 渲染轮廓残差连续参数精调（Powell/坐标搜索）与商业合规物理奖励 GRPO 飞轮实现持续提分。

```mermaid
flowchart LR
  IMG["多视角图 I_GT / 实拍图"] --> SNAP["synapse recon wgp-geo<br/>snap-contour & decompose<br/>轮廓捕捉 + 3 轮渲染残差精调"]
  SNAP --> VER["synapse verify_wgp_geo_blueprint<br/>NEG-WG01..04 静态形式化拦截<br/>(对齐 @wgp schema; PR-M98-02 合龙)"]
  VER --> COMP["WgpGeoCompiler (synapse)<br/>8 大算子 + 4 大连接器<br/>ΔV_max = 0.0 m 确定性编译"]
  COMP --> GLB["多部件语义 .glb<br/>+ socket_* 装配层级"]
  COMP -.->|"Oracle 2 差分校验"| AETHER["@aether//geo C++20<br/>profile_sweep + wgp_profile_sweep_oracle"]
  GLB --> CALIB["WGP-Calib-v1 四重独立裁判<br/>闭式解析 + C++20 + trimesh + 参数扫描"]
  GLB --> RT["WGP-RoundTrip-Bench v1<br/>Gate A / B / C (24 例 RT01..RT24)"]
  GLB --> GW["forgekit-gateway :8086<br/>POST /v1/blueprint/wgp-compile"]
  RT --> RL["wgp_geo_reward.py (NEG-BP03)<br/>商用合规零偏见物理 GRPO 奖励"]
```

### 1.1 四仓库交付矩阵（共 13 张原子 PR，100% 合入 `main`）

| 体系 | PR 编号 | 仓库与层级 | 已合入 PR | 核心交付模块 | `ubuntu24` 实测结果 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`SYN-RFC-0078`** | `PR-WG01` | `wgp` (`L0.5`) | `dervgen/wgp#112` | `schema/wgp_geo_blueprint.schema.json`、`python/wgp/geo_verifier.py` (`NEG-WG01..04`) | `53/53` pytest + `audit_wgp_core_purity` + `//cmd:wgp_cli` |
| **`SYN-RFC-0078`** | `PR-WG02` | `synapse` (`L2.5`) | `dervgen/synapse#538` | `python/synapse/recon/wgp_geo/`（8 类算子、`WgpGeoCompiler`、紧凑 `.wgp` DSL） | `4/4` pytest + `mypy --strict` + 双次编译 `0.0 m` 漂移 |
| **`SYN-RFC-0078`** | `PR-WG03` | `aether` (`L0`) | `dervgen/aether#940` | `geo/include/aether/geo/profile_sweep.h` + `geo/src/profile_sweep.cc`（无异常 C++20 `revolve` / 带孔 `extrude` / `bevel`） | `clang-format --Werror` 0 error + `3/3` Bazel 测试全绿 |
| **`SYN-RFC-0078`** | `PR-WG04` | `synapse` (`L2.5`) | `dervgen/synapse#539` | `benchmarks/wgp_roundtrip_bench/manifest_v1.json`、`wgp_roundtrip_gt.py`、`wgp_roundtrip_bench.py` | `7/7` pytest；`RT01` Gate C 闭环 CD `7.72→0.32 mm`、SSIM `0.628→0.995` |
| **`SYN-RFC-0078`** | `PR-WG05/06` | `synapse` (`L2.5`) | `dervgen/synapse#542` | `wgp_roundtrip_staging.py`、`stage_wgp_roundtrip_gdrive.py`、`wgp_roundtrip_catalog.py`（24 例 `RT01..RT24`） | 默认无 `--staged-dir` 为 **`Tier-S` 编译器自检**（`tautological_self_check=true`, `staged_gt_count=0`, `24/24 PASS`）；真实 GT 评测须传 `--staged-dir` |
| **`SYN-RFC-0078`** | `PR-WG07/08` | `synapse` (`L2.5`) | `dervgen/synapse#543` | `contour_snap.py`、`inverse_decomposer.py`、`_recon_wgp_geo.py` CLI 家族 | `7/7` pytest；轮廓 IoU `>= 0.94`，Gate B `Part_Graph_F1 >= 0.80` |
| **`SYN-RFC-0078`** | `PR-WG09` | `forgekit` (`L3`) | `dervgen/forgekit#517` | `packages/asset-ir/src/wgp-geo-ir.ts` + Go 无状态 `POST /v1/blueprint/wgp-compile` | `17/17` Vitest (`156/156`) + `tsc` + `eslint` + `CGO_ENABLED=1 go test -race` |
| **`SYN-RFC-0078`** | `PR-WG10` | `synapse` (`L2.5`) | `dervgen/synapse#545` | `python/synapse/rl/wgp_geo_reward.py`（商用 SPDX 过滤 + 物理 GRPO 奖励 + `promotion_gate`） | `5/5` pytest；`NEG-BP03` 非商/Web 语料硬拦截 |
| **`WGP-Calib-v1`** | `PR-WC01` | `aether` (`L0`) | `dervgen/aether#943` | `tools/wgp_profile_sweep_oracle.cc`（`//tools:wgp_profile_sweep_oracle` C++20 差分裁判） | `bazel build //tools:wgp_profile_sweep_oracle` + 实时 JSON 差分通过 |
| **`WGP-Calib-v1`** | `PR-WC02/03` | `synapse` (`L2.5`) | `dervgen/synapse#547` | `benchmarks/wgp_calib_v1/WC01..WC10.wgp`、`wgp_calib_verifier.py`、`wgp_calib_report.py`、`run_wgp_calib_suite.py` | **10/10 PASS**：14 个 C++20 差分部件 `CD = 0.0000 mm` / `vol_diff = 0.000%`；10 个 GLB `trimesh` 回读 `drift = 0.0 m` |

---

## 2. 快速上手指南

### 2.1 `synapse recon wgp-geo` CLI 四大核心子命令

所有子命令均支持 `--json` 纯 JSON 输出，违例按 `NEG-WG01..06` 返回确定性退出码（`10` / `20` / `40`）并附带 `agent_fix_hint`：

```bash
# 1. 静态形式化校验（Schema / 参数域 / @constraint / DAG 无环 / NEG-WG01..04）
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo verify \
  benchmarks/wgp_calib_v1/WC02_hollow_ceramic_mug_calib.wgp --json

# 2. 确定性编译为多部件 .glb（-o/--output 为输出目录，写出 <blueprint_id>.glb 与 compile_summary.json）
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo compile \
  benchmarks/wgp_calib_v1/WC02_hollow_ceramic_mug_calib.wgp \
  -o outputs/wc02_mug --strict-determinism --json

# 3. 从前景掩膜 PNG/NPY 自动提取带内孔的 2D 挤出或旋转轮廓
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo snap-contour \
  --mask path/to/mask.png --mode extrude --json

# 4. 从正交多视角掩膜目录逆向拆解为 WGP-Geo 并执行多轮渲染轮廓残差精调
#    （--backend 可选 analytical 或 gemini；--views-dir 含 front/right/top .npy 或 .png）
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo decompose \
  --views-dir path/to/ortho_views --max-rounds 3 --backend analytical \
  -o outputs/decomposed --json
```

### 2.2 一键运行 `WGP-Calib-v1` 四重独立验证与工程体检看板

`WGP-Calib-v1` 通过 **10 件标准标定模型 (`WC01..WC10`)** + **四重独立裁判（闭式数学解析真值 · `@aether` C++20 跨内核差分 · 外部 `trimesh` GLB 回读 · 参数区间扫描）**，在不依赖任何自对比的前提下证明 `WGP → 3D` 正确无误：

```bash
# 纯 Python 三重裁判快速门禁（未传 --aether-oracle 时 Oracle 2 显式标 SKIPPED）
just wgp-calib-verify

# 启用 @aether C++20 差分裁判（--require-aether-oracle 缺失时 Fail-Closed）并生成零 CDN 工程体检 HTML 看板
# 需先在 aether 仓构建: bazel build //tools:wgp_profile_sweep_oracle
PYTHONPATH=python python3 scripts/run_wgp_calib_suite.py \
  --aether-oracle ../aether/bazel-bin/tools/wgp_profile_sweep_oracle \
  --require-aether-oracle --html --output outputs/wgp_calib_v1 --json
```

> **看板检查要点**：生成的 `outputs/wgp_calib_v1/wgp_calib_report.html`（零外部 CDN）为每件标定模型渲染 **4 面板可视化诊断**——`3/4 Iso Shaded`（等轴阴影视图）、`Front Ortho`（正视图）、`Normals (Green=Out / Red=Inv)`（外法线着色诊断，绿=正常，红=翻面）与 **`Cutaway` 中央剖面切开图**（实心壁面青色 + 封闭内腔琥珀色，可直视中空杯壁厚度、6 通孔法兰内壁与通孔方体通道）。

### 2.3 一键运行 `WGP-RoundTrip-Bench v1` 三门禁真值往返基准

```bash
# 快速四梯度先导门禁（Gate A + Gate B + Gate C 闭环，< 10s 纯 CPU）
just wgp-roundtrip-bench-fast

# 全量 24 例 RT01..RT24 (G1..G4 各 6 例) 往返基准与零 CDN HTML 报告
just wgp-roundtrip-bench-replay

# 从 Google Drive 实盘网格（.glb / .obj / .npz）暂存真值四元组与去污锁 (DecontamLock)
PYTHONPATH=python python3 scripts/stage_wgp_roundtrip_gdrive.py \
  --manifest benchmarks/wgp_roundtrip_bench/manifest_v1.json \
  --asset-id RT01_ceramic_mug_polyhaven \
  --source-mesh /path/to/gdrive/ceramic_mug.glb \
  --output-root data/wgp_roundtrip_staged --json
```

### 2.4 调用 `forgekit-gateway` 无状态 HTTP 编译接口

`forgekit-gateway`（Go 1.27.4，`:8086`）提供无状态沙箱路由 `POST /v1/blueprint/wgp-compile`，供 `grand-studio`（已整合原 `asset-forge`）或上游 Studio 工具在参数滑块拖动时调用 `synapse recon wgp-geo compile`：

```json
// POST /v1/blueprint/wgp-compile
{
  "blueprint_path": "benchmarks/wgp_calib_v1/WC02_hollow_ceramic_mug_calib.wgp",
  "output_dir": "outputs/wc02_preview",
  "params": { "h_scale": 1.05 },
  "strict_determinism": true
}
```

### 2.5 商用合规物理奖励 GRPO 飞轮 (`wgp_geo_reward.py`)

`python/synapse/rl/wgp_geo_reward.py` 对接入训练池的样本强制执行 **`NEG-BP03` 商业合规防火墙**（仅允许 `CC0-1.0` / `Apache-2.0` / `MIT` / `BSD-3-Clause` / `internal_procedural`，硬拦截 `ASWF` / `Pixar` / `Ten24` 与 Nano Banana Web 产物），并基于编译后精确 3D 指标（`F1@2mm`、`Chamfer`、`Part_Graph_F1`、流形率与开放环守恒）输出零人工/零 VLM 偏见的标量奖励，无缝对接 `synapse.rsi.promotion_gate` 的单调晋级门禁。

---

## 3. `.wgp` 紧凑 DSL 与八大确定性算子速查

`WGP-Geo v1.0` 同时支持标准 JSON（对齐 `wgp/schema/wgp_geo_blueprint.schema.json`）与人类/LLM 友好的 `.wgp` 紧凑文本语法：

```wgp
@blueprint WC02_hollow_ceramic_mug_example [category: "calibration.vessel", bbox_m: [0.13, 0.1, 0.1]] {
  @param r_scale {"name": "r_scale", "default_value": 1.0, "min_value": 0.8, "max_value": 1.25, "unit": ""}
  @param h_scale {"name": "h_scale", "default_value": 1.0, "min_value": 0.8, "max_value": 1.25, "unit": ""}
  @constraint {"expression": "r_scale >= 0.80 && h_scale >= 0.80", "message": "scale within physical bounds"}
  @part cup_body {"domain_category": "generic_rigid", "local_offset_m": [0.0, 0.0, 0.0], "local_rotation_quat": [0.0, 0.0, 0.0, 1.0], "operator": {"angle_deg": 360.0, "axis": "Y", "height_scale_param": "h_scale", "min_wall_mm": 3.5, "op": "revolve", "profile_rz": [[0.0, 0.0], [0.046, 0.0], [0.046, 0.095], [0.0415, 0.095], [0.0415, 0.008], [0.0, 0.008]], "radial_scale_param": "r_scale", "radial_segments": 48}, "part_id": "cup_body", "sockets": [{"socket_name": "socket_handle_top", "kind": "open_boundary_ring", "axis": "X", "ring_vertex_count": 16}], "topology_policy": "strict"}
}
```

| 算子 `kind` | 定位与适用梯度 | 关键几何特性与不变量 |
| :--- | :--- | :--- |
| `prim` | G1/G2 解析原语 | `box` / `sphere` / `cylinder` / `cone` / `torus`，支持精确解析体积与亏格校验 |
| `revolve` | G1/G2 旋转体与中空容器 | 2D 轮廓绕 Y 轴闭环旋转，内置 `min_wall_mm` 薄壁防穿刺检测，与 `@aether//geo` C++20 核 `0.0000 mm` 对齐 |
| `extrude` | G1/G2/G3 轮廓与多孔板件 | 支持凹多边形 Ear-Clipping、多内孔桥接（如 6 孔法兰 $\chi=-10$）、拔模斜度 `taper_deg` 与开放壳体 `cap_ends=false` |
| `quad_loft` | G1/G2/G3 曲面扫掠与把手/袖筒 | 沿 3D 脊线进行纯四边面（`quad_ratio=1.0`）截面放样，支持两端开放接口环（`NEG-BP05`） |
| `boolean` | G1/G2 实体布尔运算 | `union` / `difference` / `intersection` / `sdf_smooth_union`，自动维护水密闭合与外法线绕序 |
| `modifier` | G1/G2/G3 对称与阵列 | `mirror`（含负行列式三角绕序自动翻转，保证 `signed_volume > 0`）、`linear_array`、`circular_array`、`shell` |
| `template_prior` | G4 写实人脸/宝石先验 | 在 WGP 锁框内绑定合规先验（如 `Apache-2.0` `gnm_v3_head`），满足 `NEG-WG02` 防积木退化 |
| `field_leaf` | G3/G4 受控有机场叶子 | 在开放接口环与包围盒内路由至 `slice_sdf_512` / `slice_triplanar_512` / `hair_groom_pack`（严守 `NEG-BP06` 毛发隔离） |

---

## 4. `ubuntu24` 实测验收基线摘要

- **`WGP-Calib-v1` 四重独立裁判（10/10 PASS，入库 `WC01..WC10.wgp` 实解析验收）**：
  - **Oracle 1（闭式数学解析真值）**：校验体积、表面积、质心、欧拉示性数（$\chi \in \{4, 2, -10, 0, -2\}$）、中截面内腔环面积（`expected_cavity_ring_area_m2`）与开放边界环数。
  - **Oracle 2（`@aether//geo` C++20 跨内核差分）**：硬门禁阈值为 **`Chamfer <= 1.2 mm`**、**`vol_diff <= 2.0%`** 且欧拉示性数精确一致（未传 `--aether-oracle` 时显式报 `SKIPPED`，传 `--require-aether-oracle` 则 Fail-Closed）；在 `ubuntu24` 启用 `@aether` 二进制实测 14 部件 `CD = 0.0000 mm`、`vol_diff = 0.000%`。
  - **Oracle 3（外部 `trimesh` GLB 回读）**：校验 glTF magic、顶点数/面数一致、最大顶点漂移 `<= 1e-5 m`（实测 `0.0 m`）、闭合体 `watertight` 与正有符号体积（`trimesh` 异常时直接失败，禁静默回退自对比）。
  - **Oracle 4（参数区间扫描）**：`[min, default, max]` 区间扫描保持 2-流形、闭合体正体积、缩放参数体积单调性与 `@constraint` 约束。
- **`WGP-RoundTrip-Bench v1`**：
  - **默认 `just wgp-roundtrip-bench-replay`（无 `--staged-dir`）**：运行在 **`Tier-S` 编译器自检模式**（`provenance_tier="Tier-S"`, `tautological_self_check=true`, `staged_gt_count=0`，24/24 编译与 Gate B DSL 闭环解析自检通过，不等同于外部真值评测）；
  - **真实外部 GT 评测**：需先通过 `stage_wgp_roundtrip_gdrive.py` 暂存 Google Drive 实盘 `.glb` 并传入 `--staged-dir` 执行非自对比 Gate A / B / C 评测（`RT01` 3 轮闭环轮廓残差精调 Chamfer `7.72 mm → 0.32 mm`、Holdout SSIM `0.628 → 0.995`）。

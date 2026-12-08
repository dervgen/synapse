---
type: Implementation
title: "M77–M81 ReconBench-v1 白模多视角与视频 3D 重建评测基准落地计划 (PR-RB01 ~ PR-RB14)"
description: "承接 SYN-RFC-0071，将 ReconBench-v1 拆解为 5 个里程碑（M77–M81 · Waves W64–W68）共 14 个可独立评审与合入的原子 PR（PR-RB01 ~ PR-RB14），覆盖 6 级 24 模型 GT 资产集、双渲染器白模渲染工厂、Sim(3) 配准与双维指标、可插拔前后处理消融管线、HTML/Traceboard 仪表盘、CLI/Worker 集成及 Colab GPU Nightly/Weekly 闭环。"
tags: [synapse, plan, benchmark, 3d_reconstruction, recon_bench, whitebox, ablation]
status: superseded
created_date: "2026-12-07"
last_revised: "2026-12-08"
stale_after: 2028-12-07T00:00:00Z
---
# M77–M81 `ReconBench-v1` 白模多视角与视频 3D 重建评测基准落地计划

> **Namespace Alias**: 关联仓库内架构规约 [`SYN-RFC-0071`](../../SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md)（区别于生态 `all-overview/rfcs/0071`）。

- **计划版本**: `v1.0`
- **基线起点**: `sautille-stroke/synapse` @ `b031612`（`MotionBench-v1` `PR #364–#372` 落地后主干）
- **前置架构规约**: [`SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md`](../../SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md)
- **参照工程标杆**: [`MotionBench-v1`](../../../benchmarks/motion_bench/README.md)（`motion_bench.py` / `build_motion_bench_dataset.py` / `run_motion_bench.py` / `run_motion_bench_nightly_gpu.py`）
- **创建日期**: `2026-12-07` · **操作模型标识**: `[gemini4-neon]`
- **交付规模**: **5 个里程碑（`M77–M81` · Waves `W64–W68`）· `14` 个原子 PR（`PR-RB01 ~ PR-RB14`，单 PR 净增 `300~600` 行）· 目标封板 `Release v7.2.0`**

> [!IMPORTANT]
> **执行铁律（对齐 [`AGENTS.md`](../../../AGENTS.md) 与全局 `00-global-core`）**：
> 1. **Worktree 隔离与提交契约 (`R-GIT-01`~`03`)**：每张卡在独立 `git worktree` 中开发，禁直推 `main`；Commit 与 PR 标题严格遵循 `<type>(<scope>): <desc> [PLAN-M77-M81 PR-RBxx] [<model-tag>]`，PR 正文首行写 ``> **Operated by**: `<model-tag>` ``；单日同一 PLAN `<= 12 PR`；合入前自跑 `ubuntu24` Tier-1 全套静态门禁与单测（忽略 GitHub Actions CI 状态）。
> 2. **轻量基础依赖与零 Python 网格热循环 (`R-PY-01`)**：[`pyproject.toml`](../../../pyproject.toml) 基础依赖保持 `[numpy, pydantic]`；重型/可选库（`cv2`, `scipy`, `torch`, `trimesh`, `skimage`）全部函数内懒加载；网格清洗/重网格/BVH/Quad 指标优先调 `@aether//geo` / `@aether//metrics`，严禁纯 Python 逐顶点/逐面大循环。
> 3. **5-Tier Import DAG 严格合规**：每次改动必须通过 [`tools/import_dag_guard.py`](../../../tools/import_dag_guard.py) `--check` 与 [`tools/wire_guard.py`](../../../tools/wire_guard.py) `--check`，零逆向依赖、零循环依赖。
> 4. **Fail-Closed 与防静默失败三问 (`R-GOV-03`)**：严禁 `gpu-*` 模式下缺失真实模型静默回退假网格；严禁泄露隔离评估视角 `rig_eval_novel_12v`；每个 PR 标 `✅` 前须同时满足存在问、接线问与执行问。
> 5. **文档链接卫生**：尚未落地的代码/配置文件路径在文档中统一使用反引号标注，确保 [`scripts/check_doc_links.py`](../../../scripts/check_doc_links.py) 始终保持 `0 broken links`。

---

## 1. 全局依赖拓扑图 (`Global Dependency DAG`)

```mermaid
flowchart LR
    classDef m77 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef m78 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef m79 fill:#312e81,stroke:#6366f1,color:#eef2ff
    classDef m80 fill:#7c2d12,stroke:#f97316,color:#fff7ed
    classDef m81 fill:#7f1d1d,stroke:#ef4444,color:#fef2f2

    subgraph W64 ["Wave 64 - M77: 清单契约、Sim(3)配准与双维指标底座"]
        RB01["PR-RB01: ReconBench Schema/Manifest/GatePolicy"]:::m77
        RB02["PR-RB02: Sim(3)/SE(3)规范配准与GT对比指标"]:::m77
        RB03["PR-RB03: 独立3D质量聚合与5支柱综合评分"]:::m77
    end

    subgraph W65 ["Wave 65 - M78: 6级GT模型集与确定性白模渲染工厂"]
        RB04["PR-RB04: 24模型6级目录、SPDX/SimHash64与拉取脚本"]:::m78
        RB05["PR-RB05: fulgur/caelum白模多视角与环绕视频渲染器"]:::m78
        RB06["PR-RB06: 双渲染器一致性检验与CPU回放包生成器"]:::m78
    end

    subgraph W66 ["Wave 66 - M79: 可插拔前处理 -> 多模型重建 -> 后处理消融"]
        RB07["PR-RB07: 经典+神经PreprocessStage注册表"]:::m79
        RB08["PR-RB08: 统一ReconModelAdapter与CPU VisualHull基线"]:::m79
        RB09["PR-RB09: MeshOpt/Hybrid PostprocessStage与Recipe消融"]:::m79
    end

    subgraph W67 ["Wave 67 - M80: 统一执行器、仪表盘与CLI/Worker集成"]
        RB10["PR-RB10: 统一run_recon_bench.py与基线回归对比"]:::m80
        RB11["PR-RB11: 5维SVG雷达/消融热力HTML报告与Traceboard"]:::m80
        RB12["PR-RB12: synapse bench recon CLI / JobBundle / justfile"]:::m80
    end

    subgraph W68 ["Wave 68 - M81: Colab GPU调度、真机基线锚定与封板"]
        RB13["PR-RB13: Colab GPU Nightly/Weekly无状态调度包装"]:::m81
        RB14["PR-RB14: 真机基线锚定、反作弊负向套件与v7.2.0封板"]:::m81
    end

    RB01 --> RB02 --> RB03
    RB01 --> RB04 --> RB05 --> RB06
    RB02 --> RB08
    RB03 & RB06 --> RB07 --> RB08 --> RB09
    RB03 & RB06 & RB09 --> RB10 --> RB11 --> RB12
    RB12 --> RB13 --> RB14
```

---

## 2. 14 原子 PR 排期矩阵 (`PR-RB01 ~ PR-RB14`)

> **并行度提示**：`M77` (`PR-RB02~03`) 与 `M78` (`PR-RB04~06`) 在 `PR-RB01` 合并后可并行推进；`PR-RB07`（前处理）可与 `PR-RB06` 同期启动。并发推进约 **10–12 个工作日**（串行约 **20 人日**）。

| PR 编号 | 里程碑 / Wave | Worktree 分支名 | 前置依赖 | 预估规模 | 工时 | 核心文件范围 | 验收门禁命令 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **[`PR-RB01`](#pr-rb01)** | M77 / W64 | `feat/rb01-recon-bench-schema-and-gates` | `b031612` | ~480 行 | 1.5d | `` `python/synapse/bench/recon_bench.py` ``, `` `benchmarks/recon_bench/README.md` ``, `` `tests/test_recon_bench_schema.py` `` | `pytest tests/test_recon_bench_schema.py -v` |
| **[`PR-RB02`](#pr-rb02)** | M77 / W64 | `feat/rb02-sim3-align-and-gt-comparison-metrics` | `PR-RB01` | ~560 行 | 2.0d | `` `python/synapse/inspect/mesh_align_3d.py` ``, `` `python/synapse/metrics/recon_fidelity.py` ``, `` `tests/test_recon_align_and_metrics.py` `` | `pytest tests/test_recon_align_and_metrics.py -v` |
| **[`PR-RB03`](#pr-rb03)** | M77 / W64 | `feat/rb03-intrinsic-quality-and-pillar-scorer` | `PR-RB02` | ~440 行 | 1.5d | `` `python/synapse/metrics/recon_fidelity.py` ``, `` `python/synapse/bench/recon_bench.py` ``, `` `tests/test_recon_intrinsic_and_pillars.py` `` | `pytest tests/test_recon_intrinsic_and_pillars.py -v` |
| **[`PR-RB04`](#pr-rb04)** | M78 / W65 | `feat/rb04-6tier-gt-catalog-and-asset-fetcher` | `PR-RB01` | ~520 行 | 1.5d | `` `benchmarks/recon_bench/gt_asset_catalog.json` ``, `` `benchmarks/recon_bench/manifest_v1.json` ``, `` `scripts/fetch_recon_bench_assets.py` ``, `` `tests/test_recon_bench_catalog.py` `` | `pytest tests/test_recon_bench_catalog.py -v` |
| **[`PR-RB05`](#pr-rb05)** | M78 / W65 | `feat/rb05-whitebox-multiview-and-orbit-renderer` | `PR-RB04` | ~580 行 | 2.0d | `` `scripts/build_recon_bench_dataset.py` ``, `` `python/synapse/bench/whitebox_rig.py` ``, `` `tests/test_recon_whitebox_renderer.py` `` | `pytest tests/test_recon_whitebox_renderer.py -v` |
| **[`PR-RB06`](#pr-rb06)** | M78 / W65 | `feat/rb06-dual-renderer-parity-and-replay-pack` | `PR-RB05` | ~380 行 | 1.0d | `` `scripts/build_recon_bench_dataset.py` ``, `` `benchmarks/recon_bench/fast_replay_fixtures.json` ``, `` `tests/test_recon_parity_and_replay.py` `` | `pytest tests/test_recon_parity_and_replay.py -v` |
| **[`PR-RB07`](#pr-rb07)** | M79 / W66 | `feat/rb07-pluggable-preprocess-stage-registry` | `PR-RB03` | ~480 行 | 1.5d | `` `python/synapse/recon/preprocess.py` ``, `` `tests/test_recon_preprocess_stages.py` `` | `pytest tests/test_recon_preprocess_stages.py -v` |
| **[`PR-RB08`](#pr-rb08)** | M79 / W66 | `feat/rb08-recon-model-adapters-and-visual-hull` | `PR-RB02`, `PR-RB07` | ~580 行 | 2.0d | `` `python/synapse/recon/bench_adapters.py` ``, `` `tests/test_recon_bench_adapters.py` `` | `pytest tests/test_recon_bench_adapters.py -v` |
| **[`PR-RB09`](#pr-rb09)** | M79 / W66 | `feat/rb09-postprocess-ablation-and-recipes` | `PR-RB08` | ~520 行 | 1.5d | `` `python/synapse/recon/postprocess_pipeline.py` ``, `` `benchmarks/recon_bench/recipes_v1.yaml` ``, `` `tests/test_recon_postprocess_ablation.py` `` | `pytest tests/test_recon_postprocess_ablation.py -v` |
| **[`PR-RB10`](#pr-rb10)** | M80 / W67 | `feat/rb10-unified-recon-bench-runner` | `PR-RB03`, `PR-RB06`, `PR-RB09` | ~560 行 | 2.0d | `` `scripts/run_recon_bench.py` ``, `` `benchmarks/recon_bench/baseline_v1.json` ``, `` `tests/test_recon_bench_runner.py` `` | `pytest tests/test_recon_bench_runner.py -v` |
| **[`PR-RB11`](#pr-rb11)** | M80 / W67 | `feat/rb11-recon-html-dashboard-and-traceboard` | `PR-RB10` | ~500 行 | 1.5d | `` `python/synapse/bench/recon_report.py` ``, `` `tests/test_recon_bench_report.py` `` | `pytest tests/test_recon_bench_report.py -v` |
| **[`PR-RB12`](#pr-rb12)** | M80 / W67 | `feat/rb12-recon-bench-cli-stage-and-justfile` | `PR-RB11` | ~380 行 | 1.0d | `python/synapse/cli/_bench.py`, `python/synapse/pipeline/stages/`, `justfile`, `tools/wire_guard.py`, `` `tests/test_recon_bench_cli.py` `` | `just recon-bench-fast && python tools/import_dag_guard.py --check` |
| **[`PR-RB13`](#pr-rb13)** | M81 / W68 | `feat/rb13-colab-gpu-nightly-weekly-wrapper` | `PR-RB12` | ~420 行 | 1.0d | `` `scripts/run_recon_bench_nightly_gpu.py` ``, `` `tests/test_recon_bench_nightly_gpu.py` `` | `pytest tests/test_recon_bench_nightly_gpu.py -v` |
| **[`PR-RB14`](#pr-rb14)** | M81 / W68 | `chore/rb14-baseline-anchor-anticheat-and-seal` | `PR-RB13` | ~360 行 | 1.0d | `` `benchmarks/recon_bench/baseline_v1.json` ``, `` `tests/test_recon_bench_anticheat.py` ``, `docs/SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md`, `AGENTS.md` | 全套 `G-RB01 ~ G-RB08` + `NEG-RB01 ~ NEG-RB07` + `ubuntu24` & Colab 验证 |

---

<a id="m77"></a>
## 3. M77 (Wave 64)：清单契约、`Sim(3)` 配准与双维指标底座 (`PR-RB01 ~ PR-RB03`)

<a id="pr-rb01"></a>
### `PR-RB01`: `ReconBench-v1` Manifest Schema、Hard Gate 与基线对比器
- **分支**: `feat/rb01-recon-bench-schema-and-gates` · 预估 ~480 行 · 1.5d
- **核心交付**:
  1. 新增 `` `python/synapse/bench/recon_bench.py` ``（结构 1:1 对标 [`motion_bench.py`](../../../python/synapse/bench/motion_bench.py)）：
     - `ReconBenchTier = Literal["tier_a_primitives", "tier_b_hardsurface", "tier_c_thin_and_topo", "tier_d_organic_sculpt", "tier_e_humanoid", "tier_f_adversarial"]`；
     - `ReconBenchSuiteMode = Literal["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"]`；
     - `ReconBenchRenderer = Literal["fulgur", "caelum", "both"]`；
     - `ReconShadingMode = Literal["clay_matte", "clay_normal", "textured_pbr"]`；
     - `TRACKED_RECON_METRICS: dict[str, tuple[MetricDirection, float]]`（覆盖 `SYN-RFC-0071 §7.2–7.3` 全量追踪指标及默认退化容差）；
     - `ReconBenchAsset`、`ReconBenchManifest`（含 `select_assets(suite_mode, tiers=..., commercial_only=...)`、`verify_local_assets(data_root)` SHA256 校验、SPDX 白名单校验与 `SimHash64` 零泄露钩子）；
     - `ReconBenchGatePolicy`（按 `Tier` 与 `topology_policy` 区分水密/开放表面规则，输出结构化 `hard_violations`）；
     - `AssetEvalOutcome`、`ReconBenchScorecard`（含 `model_id`、`recipe_id`、`aggregate_metrics`、`tier_scores`、`ablation_deltas`）与 `compare_recon_scorecard_to_baseline()`（通过返回 `0`，违规/退化返回 `40`）。
  2. 新增 `` `benchmarks/recon_bench/README.md` ``（对标 [`benchmarks/motion_bench/README.md`](../../../benchmarks/motion_bench/README.md)）。
  3. 新增 `` `tests/test_recon_bench_schema.py` ``：覆盖清单反序列化、SHA256 失配（退出 `20`）、SPDX 违规拦截（`NEG-RB01`，退出 `10`）、`kOpenSurfaceAllowed` 豁免（`NEG-RB06`）、Hard Gate 与 Baseline Delta Gate（`improved` / `stable` / `regressed` → 退出 `40`）。
- **验收命令**: `pytest tests/test_recon_bench_schema.py -v && ruff check python/synapse/bench/recon_bench.py tests/test_recon_bench_schema.py && mypy --strict python/synapse/bench/recon_bench.py`

<a id="pr-rb02"></a>
### `PR-RB02`: 3D 规范 `Sim(3)`/`SE(3)` 配准与有参考 GT 对比指标核
- **分支**: `feat/rb02-sim3-align-and-gt-comparison-metrics` · 预估 ~560 行 · 2.0d
- **核心交付**:
  1. 新增 Tier-2 `` `python/synapse/inspect/mesh_align_3d.py` ``：
     - `align_mesh_to_gt(pred_verts, pred_faces, gt_verts, gt_faces, *, n_samples=10000, max_icp_iters=40, trim_ratio=0.90)`；
     - 阶段 A：面积加权均匀采样（复用 [`sample_mesh_surface`](../../../python/synapse/metrics/roundtrip.py)）+ 质心/RMS 尺度初估 + `24` 组八面体主轴旋转群并行粗搜索（对称模糊时辅以 [`synapse.inspect.align`](../../../python/synapse/inspect/align.py) 轮廓 IoU 消歧），保留 Top-3；
     - 阶段 B：Top-3 Multi-Start Umeyama `SE(3)` 刚体 ICP 与 `Sim(3)` 相似 ICP，返回 `MeshAlignmentResult`（`se3_matrix`, `sim3_matrix`, `estimated_scale`, `metric_scale_abs_err`, `rotation_err_deg`, `aligned_verts_se3`, `aligned_verts_sim3`, `converged`）。
  2. 新增 Tier-1 `` `python/synapse/metrics/recon_fidelity.py` ``（Axis 1 部分）：
     - `compute_surface_comparison_metrics(pred_verts, pred_faces, gt_verts, gt_faces)`：输出 `sim3_chamfer_mm`、`chamfer_sum_mm`、`accuracy_p2s_mm`、`completeness_p2s_mm`、`hd95_bbox_pct`、`f_score_1pct`、`f_score_2pct`、`normal_consistency_cos`、`volumetric_iou_3d`（$64^3$ 射线/体素占空比，优先调 `aether_geo` BVH 加速）；
     - `compute_novel_view_visual_metrics(pred_views, gt_views, pred_masks, gt_masks, ...)`：复用 `image_quality.py` / `perceptual.py` 计算 `novel_silhouette_iou`、`novel_depth_l1_norm`、`novel_normal_err_deg`、`novel_ssim`、`novel_psnr_db` 与可选 `novel_dino_cos_sim`；
     - `compute_humanoid_anatomy_metrics(aligned_pred, gt_mesh, roi_boxes)`：计算 `roi_head_hand_foot_chamfer_mm`、`bilateral_symmetry_err_mm`、`limb_proportion_err_pct` 与 `whitebox_coarseness_pass`（复用 `synapse.fgpp.validate_whitebox_coarseness_floor`）。
  3. 新增 `` `tests/test_recon_align_and_metrics.py` ``：覆盖 `G-RB03`（对 GT 施加随机 $SO(3)$ 旋转 + $0.3\times \sim 3.0\times$ 缩放 + 平移，验证配准后 `sim3_chamfer_mm <= 0.5 mm`、`normal_consistency_cos >= 0.995`、`estimated_scale` 精度 `< 1%`）、刻意截去右手手指的退化人体检验 `roi_head_hand_foot_chamfer_mm` 灵敏度高于全局 Chamfer `> 3×`。
- **验收命令**: `pytest tests/test_recon_align_and_metrics.py -v && python tools/import_dag_guard.py --check`

<a id="pr-rb03"></a>
### `PR-RB03`: 独立无参考 3D 质量聚合与 5 大支柱评分引擎
- **分支**: `feat/rb03-intrinsic-quality-and-pillar-scorer` · 预估 ~440 行 · 1.5d
- **核心交付**:
  1. 扩展 `` `python/synapse/metrics/recon_fidelity.py` ``：
     - `compute_intrinsic_mesh_quality(verts, faces, *, topology_policy="strict", jev_report=None)`：整合 `validate_mesh_geometry`、`aether_bridge`（`QuadScore`/内壳比例/狭长面比例/`acmr`）、`surface_roughness_var`、`glb_export_contract_pass` 及可选 `QuadJevCritic` 13 探针得分（按 `clay_matte` / `textured_pbr` 自动过滤不适用探针，落实 `OQ-RB-02`）；
     - `ReconFidelityReport` 统一数据模型 + `compute_recon_pillar_scores(report)`（5 支柱 `0..100` 与加权 `composite_score`，缺失可选子项自动重归一化并显式记录 `measured_pillars`）；
     - 严格实现 `NEG-RB05`：当 Tier-0 硬拓扑门禁失败时，即便 `jev_cleanliness_score = 1.0`，综合门禁仍强制判 `passed = False`。
  2. 新增 `` `tests/test_recon_intrinsic_and_pillars.py` ``：覆盖水密/开放表面双策略、`NEG-RB05` 反作弊校验、完美 GT 自对比得分 `>= 98`、注入自交+浮游碎屑+阶梯噪声网格得分显著下降。
- **验收命令**: `pytest tests/test_recon_intrinsic_and_pillars.py -v && mypy --strict python/synapse/metrics/recon_fidelity.py`

---

<a id="m78"></a>
## 4. M78 (Wave 65)：6 级高质量 GT 资产集与确定性白模渲染工厂 (`PR-RB04 ~ PR-RB06`)

<a id="pr-rb04"></a>
### `PR-RB04`: 24 模型 6 级 GT 资产目录、SPDX/SimHash64 审核与拉取脚本
- **分支**: `feat/rb04-6tier-gt-catalog-and-asset-fetcher` · 预估 ~520 行 · 1.5d
- **核心交付**:
  1. 新增 `` `benchmarks/recon_bench/gt_asset_catalog.json` `` 与 `` `benchmarks/recon_bench/manifest_v1.json` ``：
     - 完整定义 `R01–R24`（`Tier A` 4 例程序化 + `Tier B` 4 例硬表面 + `Tier C` 3 例薄壁开放表面 + `Tier D` 3 例有机雕刻 + `Tier E` 7 例全谱系人体含解剖 ROI 框 + `Tier F` 3 例对抗压力）；
     - 每项声明 `asset_id`、`tier`、`topology_policy` (`strict` | `open_surface_allowed`)、`source_uri`、`license_spdx`、`metric_height_m`、`anatomy_rois`、`default_camera_rig`、`suites` (`fast`, `cpu-replay`, `gpu-nightly`, `gpu-weekly-all`)、`simhash64`、`gt_mesh_sha256`。
  2. 新增 `` `scripts/fetch_recon_bench_assets.py` ``（对标 [`scripts/fetch_classic_mocap_bvh.py`](../../../scripts/fetch_classic_mocap_bvh.py) & [`scripts/prepare_benchmark_assets.py`](../../../scripts/prepare_benchmark_assets.py)）：
     - 支持 `--source-root`（本地 NAS/`DERVGEN_OPEN_DATA`）、`--drive-root`（Google Drive `rclone`）与 `--procedural-only`（纯离线生成 `Tier A` + `R22/R23/R24` 确定性程序化网格及 `humanoid_53` 人偶）；
     - 入库前自动执行 `normalize_external_mesh`（Y-Up + `Y_min=0` 贴地）、`filter_stage0_quality`、`ALLOWED_TIER_GIT_SPDX` 检查与 `compute_geometry_simhash64` 计算，导出标准化 `.glb` 与无损 `.fmesh.bin`。
  3. 新增 `` `tests/test_recon_bench_catalog.py` ``：校验 24 条目 Schema 完整性、SPDX 100% 合规、`Tier E` 全含 `anatomy_rois`、纯离线 `--procedural-only` 零网络全绿。
- **验收命令**: `pytest tests/test_recon_bench_catalog.py -v`

<a id="pr-rb05"></a>
### `PR-RB05`: 确定性白模多视角与环绕视频渲染工厂 (`fulgur` 默认 + `caelum`)
- **分支**: `feat/rb05-whitebox-multiview-and-orbit-renderer` · 预估 ~580 行 · 2.0d
- **核心交付**:
  1. 新增 Tier-3 `` `python/synapse/bench/whitebox_rig.py` ``：
     - 确定性相机阵列生成器：`build_camera_rig(rig_preset, bbox_center, bsphere_radius, width=512, height=512, fov_deg=40.0)`，完整支持 `rig_1v_front`、`rig_4v_ortho`、`rig_6v_hex`、`rig_8v_studio`、`rig_12v_multielev`、`rig_orbit_60f` 及隔离评估视角 `rig_eval_novel_12v`；
     - 强制校验隔离约束 `assert_novel_views_disjoint(input_rig, eval_rig, min_angle_deg=15.0)`（落实 `NEG-RB03`）。
  2. 新增 `` `scripts/build_recon_bench_dataset.py` ``（结构 1:1 对标 [`scripts/build_motion_bench_dataset.py`](../../../scripts/build_motion_bench_dataset.py)）：
     - `--renderer fulgur|caelum|both`（默认 `fulgur`，自动探测 `asset-viewer` 并调用 `--headless --require-rhi --camera-path-json --diag-mode clay_normal|pbr`）；
     - `--shading-mode clay_matte|clay_normal|textured_pbr`（默认 `clay_matte` 中性灰陶白模）；
     - 输出目录结构：`<out>/gt/<id>_gt.glb`、`<out>/gt/<id>_camera_rig.json`、`<out>/views/<id>/<rig>/view_XX_rgba.png`、`<out>/views_eval/<id>/eval_XX_rgba.png`（物理目录隔离！）、`<out>/videos/<id>_orbit_60f.mp4`、`<out>/fgpp/<id>/`（深度/法线/轮廓辅助图）及带全量 SHA256 的 `manifest_v1.json`；
     - `--allow-software-fast` 仅允许为 `fast` 套件用 `SoftwareRasterizer` 生成确定性白模渲染并显式标记 `renderer_fidelity="preview_sw"`。
  3. 新增 `` `tests/test_recon_whitebox_renderer.py` ``：覆盖全部 7 种相机阵列几何正交性、视角隔离断言（`NEG-RB03`）、`fulgur` CLI 协议参数拼装测试与 `SoftwareRasterizer` 端到端白模多视角生成 + 方差非空断言（`Var > 1e-4`）。
- **验收命令**: `pytest tests/test_recon_whitebox_renderer.py -v`

<a id="pr-rb06"></a>
### `PR-RB06`: 双渲染器一致性校验与 CPU 回放包生成器
- **分支**: `feat/rb06-dual-renderer-parity-and-replay-pack` · 预估 ~380 行 · 1.0d
- **核心交付**:
  1. 在 `` `scripts/build_recon_bench_dataset.py` `` 补充 `--renderer both` 跨渲染器一致性检验逻辑：对同资产同相机阵列比对 `fulgur` 与 `caelum-core` 的轮廓 IoU（要求 `>= 0.95`）与白模明暗 SSIM，并记录至 `parity_report.json`；
  2. 新增 `--emit-replay-pack` 模式：将选定资产的轻量回放重建网格（含精确噪声/退化对照样本，供 `cpu-replay` 与 `fast` 回归）打包为 `<out>/replay/<id>_<model>_<recipe>.npz/.glb` 并生成 `` `benchmarks/recon_bench/fast_replay_fixtures.json` ``；
  3. 新增 `` `tests/test_recon_parity_and_replay.py` ``：验证双渲染器一致性判定、失配告警及回放包 SHA256 端到端加载。
- **验收命令**: `pytest tests/test_recon_parity_and_replay.py -v`

---

<a id="m79"></a>
## 5. M79 (Wave 66)：可插拔「前处理 → 多模型重建 → 后处理」消融引擎 (`PR-RB07 ~ PR-RB09`)

<a id="pr-rb07"></a>
### `PR-RB07`: 可插拔 `PreprocessStage` 注册表（经典 CV + 神经模型前处理）
- **分支**: `feat/rb07-pluggable-preprocess-stage-registry` · 预估 ~480 行 · 1.5d
- **核心交付**:
  1. 新增 Tier-2 `` `python/synapse/recon/preprocess.py` ``：
     - 定义 `ReconStageContext` 与 `PreprocessStage` 协议及 `PREPROCESS_REGISTRY`；
     - 实装 7 项零/轻依赖**经典前处理算子**：`alpha_crop_center`、`bg_chroma_flood`、`d65_exposure_norm`、`clahe_clay_enhance`、`bilateral_denoise`、`video_sharp_keyframe`（60 帧环绕视频按拉普拉斯清晰度 + 方位角均匀性选出 $K$ 帧）、`pose_noise_inject`；
     - 实装 4 项**神经模型前处理适配器**（经 `dervgen_serving` 或懒加载权重，缺失严格抛 `BackendUnavailableError(30)`）：`rembg_birefnet` / `sam2_mask`、`mv_expand_zero123` / `mv_adapter`、`sr_upscale_2x`、`intrinsic_delight_pre`；
     - 提供 `run_preprocess_chain(ctx, stage_specs)`，自动记录每阶段耗时 `stage_timings_sec["pre:<id>"]` 与变换审计元数据（同步更新裁剪后的相机内参 `cx, cy, fx, fy`！）。
  2. 新增 `` `tests/test_recon_preprocess_stages.py` ``：验证裁剪后相机内参重投影一致性（误差 `< 1e-4 px`）、关键帧均匀覆盖、各经典算子数值稳定性及缺失神经服务时 Fail-Closed 退 `30`。
- **验收命令**: `pytest tests/test_recon_preprocess_stages.py -v && python tools/import_dag_guard.py --check`

<a id="pr-rb08"></a>
### `PR-RB08`: 统一 `ReconModelAdapter` 注册表与纯 CPU `visual_hull_sdf` 几何基线
- **分支**: `feat/rb08-recon-model-adapters-and-visual-hull` · 预估 ~580 行 · 2.0d
- **核心交付**:
  1. 新增 Tier-2 `` `python/synapse/recon/bench_adapters.py` ``：
     - 定义 `ReconModelAdapter` 协议与 `RECON_ADAPTER_REGISTRY`，自动关联 [`STUDIO_MODEL_PROFILES`](../../../python/synapse/models/profiles.py) 权限与 `commercial_allowed` 字段；
     - 实装 **`visual_hull_sdf` 纯 CPU 经典 3D 重建基线**：利用多视角 RGBA 剪影掩码 + 精确 `camera_rig` 执行 $64^3$ 向量化视觉外壳体素雕刻（Visual Hull Occupancy）+ 表面等值面提取（Marching Cubes / Surface Nets，复用已有 `_tri_table.py`），使无卡 CPU 环境也能端到端跑通**真实从多视角图到 3D 网格**的重建闭环；
     - 实装 **`replay`** 确定性回放适配器；
     - 实装 **`synapse_recon`**（对接原生 `synapse.recon.ReconPipeline`）及 **`dervgen_serving` 统一推理适配器**（支持 `instantmesh`, `triposg`, `trellis`, `trellis2`, `hunyuan3d`, `dust3r_sam2`, `composable_human`，同时支持本地 HTTP `127.0.0.1:8080` 与进程内 `ServingEngine` 直调，缺失权重严格抛 `BackendUnavailableError(30)`，`NEG-RB04`）。
  2. 新增 `` `tests/test_recon_bench_adapters.py` ``：覆盖 `G-RB04`（`visual_hull_sdf` 从 8 视角白模图重建 `R01`/`R02` 达到 `novel_silhouette_iou >= 0.85`）、`commercial_only` 过滤拦截 `hunyuan3d`/`dust3r_sam2`、`NEG-RB04` 严格退 `30`。
- **验收命令**: `pytest tests/test_recon_bench_adapters.py -v`

<a id="pr-rb09"></a>
### `PR-RB09`: 可插拔 `PostprocessStage`（`MeshOpt-Pipe` + 神经混合）与声明式消融配方
- **分支**: `feat/rb09-postprocess-ablation-and-recipes` · 预估 ~520 行 · 1.5d
- **核心交付**:
  1. 新增 Tier-2 `` `python/synapse/recon/postprocess_pipeline.py` ``：
     - 定义 `PostprocessStage` 协议、`POSTPROCESS_REGISTRY` 与 `ReconPipelineRecipe`（声明式组合 `pre_stages[] -> model_id -> post_stages[]`）；
     - 经典几何后处理全部经 `aether_bridge` / `aether_geo` 执行（遵循 `RFC 0100`）：`pca_canonicalize_ground`、`sanitize_cull_shells`（自动遵循资产 `topology_policy`）、`taubin_isotropic_remesh`、`cross_field_quad_retopo`、`guided_anatomy_quad_retopo`、`qem_simplify_normals`、`bilateral_symmetry_snap` 及 `meshopt_preset:{game_ready,sculpt_quad,print_watertight,foliage_open,lookdev_high}`；
     - 神经/混合后处理桥接：`uv_space_delight`（复用 `delight.py`）、`hybrid_h1_best_of_n` & `hybrid_h3_macro_surgery`（复用 `recon/judge_solver_hybrid.py`）、`unirig_deform_audit`；
     - 实装 `run_ablation_matrix(asset, models, recipes)`：同一输入复用前处理缓存并输出每项配方相对 `raw_baseline` 的逐指标 $\Delta$ 增益。
  2. 新增 `` `benchmarks/recon_bench/recipes_v1.yaml` ``（6 组标准消融配方：`raw_baseline`, `pre_classical`, `post_meshopt_game`, `post_meshopt_quad`, `full_classical`, `full_hybrid_jev`）。
  3. 新增 `` `tests/test_recon_postprocess_ablation.py` ``：验证 `G-RB05`（对注入非流形/浮游碎屑/阶梯噪声的重建网执行后处理后，硬拓扑违例清零且综合分正提升）及 `kOpenSurfaceAllowed` 边界保护（`NEG-RB06`）。
- **验收命令**: `pytest tests/test_recon_postprocess_ablation.py -v && python tools/import_dag_guard.py --check`

---

<a id="m80"></a>
## 6. M80 (Wave 67)：统一执行器、HTML/Traceboard 仪表盘与 CLI/Worker 集成 (`PR-RB10 ~ PR-RB12`)

<a id="pr-rb10"></a>
### `PR-RB10`: 统一多模型/多配方评测执行器 (`scripts/run_recon_bench.py`)
- **分支**: `feat/rb10-unified-recon-bench-runner` · 预估 ~560 行 · 2.0d
- **核心交付**:
  1. 新增 `` `scripts/run_recon_bench.py` ``（结构 1:1 对标 [`scripts/run_motion_bench.py`](../../../scripts/run_motion_bench.py)）：
     - CLI 参数：`--manifest`、`--data-dir`、`--mode fast|cpu-replay|gpu-nightly|gpu-weekly-all`、`--renderer fulgur|caelum|both`、`--shading-mode clay_matte|clay_normal|textured_pbr`、`--models <csv>`、`--recipes <csv>`、`--tiers <csv>`、`--commercial-only`、`--enable-jev`、`--baseline`、`--output-dir`、`--json`；
     - 严格执行：资产 SHA256 验证（退 `20`）→ 可选 `SimHash64` 防污染审计（退 `60`）→ 模型×配方笛卡尔积评测 → 隔离 `rig_eval_novel_12v` 重渲染对比 → Hard Gate + Baseline Delta Gate（退 `40`）→ 输出 `scorecard_<model>_<recipe>.json`、`ablation_summary.json`、`report.html` 与 Traceboard `.tbevt`；
     - 确定性退出码：`0` / `10` / `20` / `30` / `40` / `60`，`--json` 纯 JSON stdout 且错误含 `"agent_fix_hint"`。
  2. 初始化 `` `benchmarks/recon_bench/baseline_v1.json` ``（包含 `fast` 与 `cpu-replay` 初始 CPU 基线锚点，GPU 锚点在 `PR-RB14` 实测回填）。
  3. 新增 `` `tests/test_recon_bench_runner.py` ``：覆盖 4 种模式参数路由、`--json` 信封格式、退化基线触发 `ExitCode=40`、缺失资产触发 `20`、缺失 GPU 后端触发 `30`、污染指纹触发 `60`、`fast` 套件端到端耗时 `< 30s`。
- **验收命令**: `pytest tests/test_recon_bench_runner.py -v`

<a id="pr-rb11"></a>
### `PR-RB11`: 自包含 HTML 消融仪表盘与 Traceboard `.tbevt` 导出器
- **分支**: `feat/rb11-recon-html-dashboard-and-traceboard` · 预估 ~500 行 · 1.5d
- **核心交付**:
  1. 新增 Tier-3 `` `python/synapse/bench/recon_report.py` ``（对标 `motion_report.py` 与 [`eval_report.py`](../../../python/synapse/inspect/eval_report.py)）：
     - `render_recon_bench_html(scorecards, comparison, history=..., output_path=...)`：零外部依赖单文件 HTML，包含：
       1. **5 维内联 SVG 雷达图**（`3D Geometry` / `Multi-View Fidelity` / `Topology & Mesh Health` / `Anatomy & Detail` / `Visual-JEV & Readiness`）；
       2. **模型 × 前/后处理配方消融热力榜单**（自动高亮相对 `raw_baseline` 的绿色提升 / 红色退化 $\Delta$ 徽章）；
       3. **分 Tier（`Tier A–F`，突出 `Tier E` 人体）细分得分表**；
       4. **逐资产 GT vs Reconstructed 多视角对比图带**（Base64 内联缩略图：输入白模、GT 新视角、重建新视角与法线/轮廓残差热图）；
       5. **历史提交趋势折线图（SVG Sparkline）** 与 Hard Gate 违例清单；
     - `export_recon_scorecard_to_traceboard(scorecard, log_dir, ...)`：复用 [`traceboard_export.py`](../../../python/synapse/bench/traceboard_export.py) 风格写出统一 `recon_bench/asset/{id}/*`、`recon_bench/pillar/*` 与 `recon_bench/ablation/{model}/{recipe}/*` 标量事件。
  2. 新增 `` `tests/test_recon_bench_report.py` ``：覆盖 HTML 结构自包含性（零外链 CDN、Base64 消毒）、多模型×多配方消融表渲染、历史趋势图与无 `aether-traceboard` 时的安全降级返回 `False`。
- **验收命令**: `pytest tests/test_recon_bench_report.py -v`

<a id="pr-rb12"></a>
### `PR-RB12`: `synapse bench recon` CLI、`JobBundleWorker` Stage、`justfile` 与守卫接线
- **分支**: `feat/rb12-recon-bench-cli-stage-and-justfile` · 预估 ~380 行 · 1.0d
- **核心交付**:
  1. 在 `python/synapse/cli/_bench.py` 新增 `synapse bench recon` 子命令（完整透传 `--mode` / `--models` / `--recipes` / `--renderer` / `--json` 并遵循统一退出码契约）；
  2. 在 `python/synapse/pipeline/stages/` 注册无状态 `recon_bench_eval` Stage，供 `render-farm` / `foundary` 通过 `RFC 0039 JobBundle` 单步触发；
  3. 在 [`justfile`](../../../justfile) 新增 3 条对称快捷指令：
     - `just recon-bench-fast`（`< 30s` PR 快检）；
     - `just recon-bench-replay`（24 模型全量 CPU 回放 + 经典后处理消融）；
     - `just recon-bench-weekly`（全量 GPU 消融入口）；
  4. 在 `tools/wire_guard.py` 增补 `ReconBench-v1` 契约守卫检查，确保 `manifest_v1.json` / `recipes_v1.yaml` 与 `STUDIO_MODEL_PROFILES` 保持 100% 同步；
  5. 新增 `` `tests/test_recon_bench_cli.py` ``：端到端验证 CLI `--json` 输出、`JobBundleWorker` Stage 路由与 `just recon-bench-fast`。
- **验收命令**: `just recon-bench-fast && pytest tests/test_recon_bench_cli.py -v && python tools/import_dag_guard.py --check && python tools/wire_guard.py --check`

---

<a id="m81"></a>
## 7. M81 (Wave 68)：Colab GPU Nightly/Weekly 调度、真机基线锚定与封板 (`PR-RB13 ~ PR-RB14`)

<a id="pr-rb13"></a>
### `PR-RB13`: 无状态 Colab GPU Nightly/Weekly 调度包装器 (`scripts/run_recon_bench_nightly_gpu.py`)
- **分支**: `feat/rb13-colab-gpu-nightly-weekly-wrapper` · 预估 ~420 行 · 1.0d
- **核心交付**:
  1. 新增 `` `scripts/run_recon_bench_nightly_gpu.py` ``（结构 1:1 对标 [`scripts/run_motion_bench_nightly_gpu.py`](../../../scripts/run_motion_bench_nightly_gpu.py)）：
     - 支持 `--suite nightly-6`（6 跨层代表模型 × `triposg,trellis2` × `raw_baseline,post_meshopt_game`）与 `--suite weekly-all`（全量 24 模型 × 全模型族 × 6 配方消融）；
     - 支持 `--renderer fulgur|caelum|both`、`--skip-if-unchanged`（对比 Drive 归档最新 `git_sha` 防空转）、`--max-wall-minutes`（硬超时）；
     - 远端驱动脚本复用 `/content/venv312`（含 `ubuntu24` 编译的 `aether_geo` `cp312` wheel）与 `VRAMBudgetManager` 单卡按模型族批处理（先跑完某模型全部资产再切换下一模型，最大化热槽命中率）；
     - 严格 `try ... finally` 清理：强制删 `/content/.rclone_drive.conf`（`chmod 0600` 瞬时挂载）、执行 `colab --auth=adc stop -s <session>` 与 `colab --auth=adc usage`（`NEG-RB07`）。
  2. 新增 `` `tests/test_recon_bench_nightly_gpu.py` ``：基于 subprocess mock 全面验证计划解析、`--skip-if-unchanged` 短路、远端脚本生成及异常路径下的 `finally` 强清/停机不变量。
- **验收命令**: `pytest tests/test_recon_bench_nightly_gpu.py -v`

<a id="pr-rb14"></a>
### `PR-RB14`: 真机 GPU 基线锚定、反作弊负向套件与 `v7.2.0` 封板
- **分支**: `chore/rb14-baseline-anchor-anticheat-and-seal` · 预估 ~360 行 · 1.0d
- **核心交付**:
  1. 在 Google Colab GPU 上执行 `run_recon_bench_nightly_gpu.py --suite nightly-6` 实测，回填真实 GPU 基线指标至 `` `benchmarks/recon_bench/baseline_v1.json` `` 并归档首份 HTML 消融报告至 Drive；
  2. 新增 `` `tests/test_recon_bench_anticheat.py` ``，集中固化全部 7 条负向防作弊红线（`NEG-RB01 ~ NEG-RB07`）与 8 条正向门禁（`G-RB01 ~ G-RB08`）；
  3. 回填 [`SYN-RFC-0071`](../../SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) §10.3 实施追踪矩阵状态为 `✅ 已完成`，并同步更新 [`AGENTS.md`](../../../AGENTS.md)、`docs/plans-and-audits-index.md` 与 `docs/index.md`；
  4. 在 `ubuntu24` 执行全仓 Tier-1 门禁回归封板 `Release v7.2.0`。
- **验收命令**:
  ```bash
  # ubuntu24 全量封板回归
  pytest tests/ -m 'not slow' -n auto -q
  just py-lint
  mypy --strict python/synapse tests/ scripts/ tools/
  python tools/import_dag_guard.py --check
  python tools/wire_guard.py --check
  python scripts/check_doc_links.py
  just recon-bench-fast
  ```

---

## 8. 门禁与负向红线核对总表 (`Closure Verification Matrix`)

| 验收项 | 覆盖 PR | 验证方式 | 状态 |
|---|---|---|:---:|
| `G-RB01` 清单 / SPDX / `SimHash64` / SHA256 | `PR-RB01`, `PR-RB04` | `test_recon_bench_schema.py` + `test_recon_bench_catalog.py` | ✅ |
| `G-RB02` 双渲染器白模多视角与环绕视频 | `PR-RB05`, `PR-RB06` | `test_recon_whitebox_renderer.py` + `test_recon_parity_and_replay.py` | ✅ |
| `G-RB03` `Sim(3)`/`SE(3)` 规范配准精度 | `PR-RB02` | `test_recon_align_and_metrics.py`（自配准 `<= 0.5 mm`） | ✅ |
| `G-RB04` 纯 CPU `visual_hull_sdf` 重建闭环 | `PR-RB08` | `test_recon_bench_adapters.py`（`novel_silhouette_iou >= 0.85`） | ✅ |
| `G-RB05` 前/后处理消融可观测净增益 | `PR-RB07`, `PR-RB09` | `test_recon_preprocess_stages.py` + `test_recon_postprocess_ablation.py` | ✅ |
| `G-RB06` `< 30s` PR Fast Gate 与退出码契约 | `PR-RB10`, `PR-RB12` | `just recon-bench-fast` + `test_recon_bench_runner.py` | ✅ |
| `G-RB07` 自包含 HTML 仪表盘与 Traceboard | `PR-RB11` | `test_recon_bench_report.py` | ✅ |
| `G-RB08` 全套 Lint / Mypy / DAG / 链接门禁 | 全 PR / `PR-RB14` | `just py-lint && mypy --strict && import_dag_guard && check_doc_links` | ✅ |
| `NEG-RB01 ~ NEG-RB07` 7 项负向防作弊红线 | `PR-RB01..14` | `test_recon_bench_anticheat.py` 集中回归 | ✅ |

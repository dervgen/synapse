---
type: Implementation
title: "PLAN-M90: 评估指标 SSOT 统一、去程序化自测与非 Mock 真基线重建实施子计划 (PR-M90-01 ~ PR-M90-06)"
description: "承接 PLAN-M88-M91 v2.0 与 PR #414 评审决议，将 M90 拆解为 Waves W73–W74 共 6 张原子 PR（PR-M90-01 ~ PR-M90-06）：统一 14/16/22 指标与 100x 量纲、修复 spatial_memory 崩溃与 EXR 读取、彻底终结跳项假绿与程序化自测、接线 PR #413 OmniMorph Live MCP、补齐 Couture-Bench 与 9 大 justfile 入口并固化真实非 Mock 排行榜。"
tags: [synapse, plan, evaluation, benchmark, metrics, gate, leaderboard, justfile, m90]
status: superseded
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2027-06-09T00:00:00Z
related_repos: [synapse, aether]
sources:
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91 Master Umbrella Plan (v2.0)"
  - resource: "REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md"
    title: "PR #414 深度源码复核与架构改善报告"
---
# PLAN-M90: 评估指标 SSOT 统一、去程序化自测与非 Mock 真基线重建实施子计划

- **所属总计划**: [PLAN-M88-M91 (v2.0)](plan-pipeline-eval-and-dataset-closure.md) · **评审依据**: [REVIEW-PR414](../audits/REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md)
- **执行波次**: **Wave W73 (`PR-M90-01 ~ 03`) + Wave W74 (`PR-M90-04 ~ 06`)** · 共 **6 张原子 PR**（前 5 张在 `ubuntu24` 纯 CPU 闭环，第 6 张 `PR-M90-06` 在 Colab L4/A100 GPU 窗口固化真实行业基线）
- **协同边界**: `PR-M90-03` 修改 [face_tex_ablation.py](../../../python/synapse/bench/face_tex_ablation.py) 与 [run_face_tex_bench.py](../../../scripts/run_face_tex_bench.py) 时保留 `PLAN-GNM-HEAD-INTEGRATION` (`PR-GNM03`) 的 `recipes_v2.yaml` GNM 扩展位（`ADR-M88-08`）。

---

## 1. 依赖拓扑与并行排程 (Waves W73–W74)

```mermaid
flowchart LR
    classDef w73 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef w74 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef gpu fill:#7f1d1d,stroke:#ef4444,color:#fef2f2

    subgraph W73 ["Wave W73: 指标SSOT、反跳项门禁与三大基准去自测"]
        M90_01["PR-M90-01<br/>指标SSOT/100x量纲桥/真EXR读取<br/>+ 修复spatial_memory崩溃"]:::w73
        M90_02["PR-M90-02<br/>14+全量指标实算 + 防跳项假绿<br/>+ 场景条件与真VGG/DINO/R3D18"]:::w73
        M90_03["PR-M90-03<br/>Recon-E2E / FaceTex Track B<br/>/ Domain Recon 去程序化自测"]:::w73
    end

    subgraph W74 ["Wave W74: OmniMorph接线、Couture基准、治理演进与GPU真榜"]
        M90_04["PR-M90-04<br/>OmniMorph接PR#413 Live MCP<br/>+ Couture-Bench + justfile 9套件"]:::w74
        M90_05["PR-M90-05<br/>leaderboard双区兼容test_m51<br/>+ NEG-M90-01..06 反作弊套件"]:::w74
        M90_06["PR-M90-06 [Colab GPU]<br/>固化6大真实非Mock行业排行榜基线"]:::gpu
    end

    M90_01 --> M90_02 --> M90_05 --> M90_06
    M90_03 & M90_04 --> M90_05
```

| PR 编号 | 波次 | 建议分支名 | 前置依赖 | 预估规模 | 核心文件范围 | 执行环境 | 落地状态 |
| :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **`PR-M90-01`** | W73 | `fix/m90-01-metrics-ssot-exr-and-spatia-crash` | `M88-01` | ~420 行 | `metrics/profiles.py`, `metrics/roundtrip.py`, `pipeline/_bench_bundle_eval.py`, `adapters/wan.py`, `bench/scenarios/t5_spatia_corridor_200f_memory.json`, `ARCHITECTURE.md` | `ubuntu24` | ✅ `#430` |
| **`PR-M90-02`** | W73 | `feat/m90-02-full-metrics-and-strict-gates` | `M90-01, M88-02` | ~580 行 | `pipeline/_bench_bundle_eval.py`, `pipeline/bench_runner.py`, `bench/compare.py`, `metrics/perceptual.py`, `metrics/temporal.py` | `ubuntu24` | ✅ `#434` |
| **`PR-M90-03`** | W73 | `fix/m90-03-deproceduralize-e2e-facetex-domain` | `M88-05, M89-04, M89-05` | ~560 行 | `pipeline/recon_e2e_eval.py`, `scripts/evaluate_recon_e2e.py`, `bench/face_tex_ablation.py`, `scripts/run_face_tex_bench.py`, `bench/domain_recon_bench.py` | `ubuntu24` | ✅ `#447` |
| **`PR-M90-04`** | W74 | `feat/m90-04-morph-live-couture-bench-justfile` | `M88-05, M89-06` | ~560 行 | `morph/benchmarks.py`, `morph/cli.py`, `couture/bench.py` (新), `benchmarks/couture_bench/` (新), `scripts/run_couture_bench.py` (新), `justfile` (小写) | `ubuntu24` | ✅ `#445` |
| **`PR-M90-05`** | W74 | `feat/m90-05-leaderboard-schema-and-anticheat` | `M90-02, 03, 04` | ~440 行 | `scripts/run_4track_baseline.py`, `bench/compare.py`, `data/baselines/synapse_bench_4track/leaderboard.json`, `tests/test_m51_governance.py`, `tests/test_m52_consolidation_and_compare.py`, `tests/test_m90_anticheat_gates.py` (新) | `ubuntu24` | ✅ `#443` |
| **`PR-M90-06`** | W74 | `chore/m90-06-real-gpu-baselines-anchor` | `M90-05, M89-02..06` | ~380 行 | `data/baselines/synapse_bench_4track/leaderboard.json`, `benchmarks/{motion,recon,face_tex,couture,jev_eval}_bench/baseline_*.json` | **Colab GPU** | ⏳ 待 Colab L4/A100 实卡窗口 |

---

## 2. 逐张原子 PR 详细规格

### `PR-M90-01`: 指标 SSOT 统一、100× 量纲桥接、真 `.exr` 读取与 `spatial_memory` 崩溃修复
- **根治缺陷**：`R414-P0-06` + `R414-P1-04`（14/16/22 口径分裂、`watertight_pct` vs `is_watertight` 100× 量纲冲突、`uv_stretch` 零实现、`_try_load_exr_sequence` 从未读 `.exr`、`t5_spatia_corridor_200f_memory.json` 传 `bool` 给 `ConditionScheduler` 实跑崩溃）。
- **核心改动**：
  1. [python/synapse/metrics/profiles.py](../../../python/synapse/metrics/profiles.py) & [python/synapse/metrics/roundtrip.py](../../../python/synapse/metrics/roundtrip.py)：
     - 新增统一规范化函数 `normalize_metric_dict(raw: dict[str, float]) -> dict[str, float]`：处理 `is_watertight` (`[0, 1]`) ↔ `watertight_pct` (`[0, 100]`) 的 **100× 显式换算**（拒绝把 `1.0` 当作 `1%` 比较！）；将 `uv_stretch` 映射到 `uv_area_distortion_ratio` 并补齐 `compute_uv_area_distortion_ratio(verts, faces, uvs)` 实算函数；
     - 在 `_METRIC_DIRECTIONS`、`TRACK_B_VIDEO`/`TRACK_A_ASSET`/`RSI_PROMOTION`/`RSI_PROMOTION_TARGET` 中同步登记感知指标阈值（如 `dino_cosine_sim`, `lpips_vgg`），并同步更新 [ARCHITECTURE.md](../../../ARCHITECTURE.md) §3.4 确保 [test_profiles_doc_sync.py](../../../tests/test_profiles_doc_sync.py) 全绿；
  2. [python/synapse/pipeline/_bench_bundle_eval.py](../../../python/synapse/pipeline/_bench_bundle_eval.py#L485-L510)：
     - 重写 `_try_load_exr_sequence()`：优先通过 `synapse.fgpp.import_fgpp(fgpp_dir)` 真正读取 `.exr` 15 通道序列，仅当目录仅有 `.npy` 回放切片时兼容读取 `.npy`；
  3. **修复 `spatial_memory` 运行时崩溃**：在 [python/synapse/adapters/wan.py](../../../python/synapse/adapters/wan.py#L850-L860) 检查 `isinstance(ext_spatial_mem, bool)`——当 `config.extra.get("spatial_memory") is True` 时构造真实 `SpatialMemory()` 实例（或设置 `enable_spatial_memory=True`），严禁把 `bool` 传进 `ConditionScheduler`，同时对齐 [t5_spatia_corridor_200f_memory.json](../../../python/synapse/bench/scenarios/t5_spatia_corridor_200f_memory.json#L27)。
- **验收标准 (DoD & `NEG-M90-01`)**：
  - `normalize_metric_dict({"is_watertight": 1.0})` 产出 `watertight_pct == 100.0`；`_try_load_exr_sequence` 在纯 `.exr` 目录（0 个 `.npy`）成功解码深度/法线/运动向量；`WanAdapter` 实跑 `t5_spatia_corridor_200f_memory` 零 `AttributeError`；`pytest tests/test_profiles_doc_sync.py` 100% 通过。
- **验证命令**：`uv run pytest tests/test_profiles_doc_sync.py tests/test_metrics.py tests/test_wan_adapter.py tests/test_bench_runner.py -v`

### `PR-M90-02`: 打通 `Synapse-Bench` 全量指标实算、消除“跳项假绿”与真感知特征模式
- **根治缺陷**：G-E1 + G-E2 + `R414-P1-04`（`_compute_metrics` 丢弃 `mesh`/`tier`、`evaluate_bundle` 只检已存在键、`aggregate_four_track_scores` 跳空赛道、`bench_runner.py:496` 丢弃 `dino_cosine_sim`/`lpips_vgg`、场景条件未接线、`perceptual.py` `"auto"` 恒走 HOG/Sobel 代理）。
- **核心改动**：
  1. [python/synapse/pipeline/_bench_bundle_eval.py](../../../python/synapse/pipeline/_bench_bundle_eval.py#L84-L444)：
     - 消费 GT `mesh` 与 `tier`：当 `video_result` 提供重建网格/骨骼/反照率/光流时，调用 `synapse.metrics.roundtrip` 与 `fgpp_fidelity` 与 `temporal` 实算全部缺失指标（`chamfer_mm`、`f_score_1mm`、`uv_area_distortion_ratio`/`uv_stretch`、`watertight_pct`、`fvd`、`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct`、`albedo_delta_e00`、`flow_endpoint_error_px`、`dino_cosine_sim`、`lpips_vgg`）；修复 L403/L418 传给 `extract_style_optical` 的浮点/uint8 范围不一致；
     - 重构 `evaluate_bundle()`：按 `profile` 强制校验全部必测指标（废除 `if k in resolved_metrics` 自过滤！），缺失必测键即标红 `passed=False` 并记录 `missing_required_metrics` 与 `coverage_ratio`；
  2. [python/synapse/pipeline/bench_runner.py](../../../python/synapse/pipeline/bench_runner.py#L390-L505)：
     - 接线场景条件：`vace_mode`（路由至 `VaceAdapter`）、`sam2_vos`（校验非零前景掩码与重锚）、`inverse_backend`（路由至 `FoundaryDiffusionRendererBackend` / 双轨逆渲染）、`spatial_memory`（校验 201 帧空间记忆一致性）；
     - 修复 L496：`scenario.expected` 显式声明的所有键（含 `dino_cosine_sim`、`lpips_vgg`）均强制进入 `required_keys`，禁止被静默裁剪；
  3. [python/synapse/bench/compare.py](../../../python/synapse/bench/compare.py#L23-L185)：
     - `aggregate_four_track_scores()` 禁止跳过缺失指标与空赛道：按总定义项计算 `coverage_ratio`，未测指标按 `0.0` 计入惩罚（或 `strict_coverage=True` 时直接拒收/标注 `incomplete: true`），严禁仅凭 1 项指标拉出 `overall_score=1.0`；
  4. [python/synapse/metrics/perceptual.py](../../../python/synapse/metrics/perceptual.py) & [python/synapse/metrics/temporal.py](../../../python/synapse/metrics/temporal.py)：
     - 新增 `strict_neural_features: bool = False`（生产/GPU 基准默认 `True`）：真实加载 `VGG16` LPIPS、`facebook/dinov2-small` 与 `torchvision.models.video.r3d_18`（明确记录为 **R3D-18** 而非 I3D），权重不可用时抛 `BackendUnavailableError(30)` 严禁静默退化到 HOG/统计代理；代理结果强制打标 `is_proxy_metric=True`。
- **验收标准 (DoD & `NEG-M90-02`)**：
  - 故意删除任意 1 项必测指标（如 `chamfer_mm` 或 `fvd`），`evaluate_bundle()` 必判 `FAIL` 且 `compare_runs()` 不再跳过空赛道拉高均分；`fvd_is_proxy=True` 被 `evaluate_gate` 硬拦截。
- **验证命令**：`uv run pytest tests/test_bench_runner.py tests/test_bench_full_suite.py tests/test_metrics.py tests/test_metrics_image_quality.py -v`

### `PR-M90-03`: 消除 `Recon-E2E`、`FaceTexBench-v2` Track B 与 `Domain Recon` 程序化自测
- **根治缺陷**：G-E4 + `R414-P1-04`（`run_e2e_eval` 不执行 Stage 1–5 且 1/5 阶段即可判 `passed=True`、`run_face_tex_bench.py` `_run_v2` 忽略 `--data-dir`、`evaluate_track_b_real_capture` 合成假头并硬编码 `light_flip_de=1.5` 且 B1/B3 漏传 `renderer`、`domain_recon_bench` 硬跑球/柱/环）。
- **核心改动**：
  1. [python/synapse/pipeline/recon_e2e_eval.py](../../../python/synapse/pipeline/recon_e2e_eval.py#L159-L277) & [scripts/evaluate_recon_e2e.py](../../../scripts/evaluate_recon_e2e.py)：
     - 在 `run_e2e_eval()` 实装真实 Stage 1→5 串联执行模式（当未传 `--stage-metrics-json` 或设置 `execute_live=True` 时，实际驱动 `video_to_asset` / `recon` / `quad_retopo` / `composable_human` / `fulgur_render` 并采样算分）；
     - 取消“仅测 1/5 阶段即可 `passed=True`”的宽容漏洞：默认要求 5/5 阶段全覆盖（否则 `passed=False` + `missing_stages`），`--stage-metrics-json` 仅作离线汇总模式并显式标注 `execution_mode="override_summary"`。
  2. [python/synapse/bench/face_tex_ablation.py](../../../python/synapse/bench/face_tex_ablation.py#L923-L1128) & [scripts/run_face_tex_bench.py](../../../scripts/run_face_tex_bench.py#L223-L310)：
     - 在 `_run_v2` 透传 `args.data_dir` 至 `evaluate_track_b_real_capture(..., data_dir=data_dir, allow_synthetic_fallback=...)`；
     - `strict` 模式下强制从 `data_dir` 按 `manifest_v2.json` 校验并加载真实双侧光图像与 Holdout 视频（缺文件退出 `20`），彻底移除 `tier_b2_holdout_video` 分支第 1002 行的 `light_flip_de = 1.5` 硬编码（改为真实计算跨视角/跨光照反照率一致性或标注 `N/A_single_light` 不注水）；
     - 修复第 1045–1051 行 B1/B3 分支漏传 `renderer=renderer` 的 Bug。
  3. [python/synapse/bench/domain_recon_bench.py](../../../python/synapse/bench/domain_recon_bench.py#L489-L561)：
     - 新增 `data_dir: Path | None = None`、`generator_fn` 与 `allow_procedural_fallback: bool = False`（默认仅 `--mode fast` 允许程序化冒烟）；在 `cpu-replay` / `gpu-*` 模式下加载 `PR-M89-04` 真实 4 域资产并驱动真实重建适配器。
- **验收标准 (DoD & `NEG-M90-03`)**：
  - `FaceTexBench-v2` Track B 在缺失实拍数据 + 严格模式下退码 `20`；B2 输出不再恒等 `1.5`；`run_e2e_eval` 仅给 1/5 阶段时必判 `passed=False`；`domain_recon_bench` 在 `gpu-*` 模式缺真实资产退码 `20`。
- **验证命令**：`uv run pytest tests/test_recon_e2e_eval.py tests/test_face_tex_ablation.py tests/test_domain_recon_pipeline.py -v`

### `PR-M90-04`: `OmniMorph` 接线 `PR #413` `LiveForgeKitMcpExecutor`、新建 `Couture-Bench` 与 `justfile` 9 大套件入口
- **根治缺陷**：`R414-P1-02`（复用 PR #413 已有实网执行栈而非重造）、G-E4（`Couture` 无独立基准与 `G-CHS-01..06` 批量评估器）、`R414-P0-01` & `R414-P2-02`（小写 `justfile` 缺 6 大套件入口，实为 9 大套件）。
- **核心改动**：
  1. [python/synapse/morph/benchmarks.py](../../../python/synapse/morph/benchmarks.py#L259-L355) & [python/synapse/morph/benchmarks.py](../../../python/synapse/morph/benchmarks.py#L1760-L1800)：
     - 接线 PR #413 已交付的 [LiveForgeKitMcpExecutor](../../../python/synapse/morph/mcp_executor.py) + [glb_io.py](../../../python/synapse/morph/glb_io.py) + [renderer.py](../../../python/synapse/morph/renderer.py) + [perception.py](../../../python/synapse/morph/perception.py) 作为 `run_slice0_pilots()` 与 `run_benchmark_suite()` 的真实网格驱动执行路径（读取 `PR-M89-06` 的真实 `.glb`/PNG 夹具）；
     - 保留 `SimulatedForgeKitExecutor` 仅在显式 `simulate=True` / `--simulate` 单元测试模式下运行，并在输出 JSON 强制标注 `"execution_mode": "live_mcp" | "simulated"`。
  2. 新建 `python/synapse/couture/bench.py`、`scripts/run_couture_bench.py` 与 `benchmarks/couture_bench/manifest_v1.json`：
     - 严格落实 [SYN-RFC-0073](../../SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md#L193-L198) 全部 6 项硬门禁 **`G-CHS-01 .. G-CHS-06`**（部件数/边界流形、粗糙度熵/局部方差、Albedometer 反射率安全域、MikkTSpace 切空间连续性、Texel 密度一致性、商用许可合规），输出标准化 Scorecard JSON 与退码 `0/20/30/40`。
  3. 补齐根目录小写 [justfile](../../../justfile) 全部 **9 大评测套件**入口（补齐缺失的 6 组）：
     - `synapse-bench-fast` / `synapse-bench-replay` / `synapse-bench-weekly`
     - `domain-recon-bench-fast` / `domain-recon-bench-replay` / `domain-recon-bench-weekly`
     - `jev-eval-bench`
     - `recon-e2e-eval`
     - `couture-bench-fast` / `couture-bench-replay`
     - `morph-bench-sim` / `morph-bench-live`
- **验收标准 (DoD & `NEG-M90-04`)**：
  - `just --list` 完整覆盖 9 大套件（`Synapse-Bench`, `ReconBench`, `DomainRecon`, `FaceTexBench`, `MotionBench`, `E2E-ReconRig`, `Jev-Eval-Bench`, `Couture-Bench`, `OmniMorph`）；`morph/benchmarks.py` 走 live 模式时调用 `LiveForgeKitMcpExecutor`（缺 MCP 进程退出 `30`）；`couture-bench` 注入恒定平滑粗糙度网格触发 `G-CHS-02` 失败退出 `40`。
- **验证命令**：`uv run pytest tests/test_omnimorph_controller_and_benchmarks.py tests/test_omnimorph_live_e2e.py tests/test_rfc0120_couture_and_viseme.py -v`

### `PR-M90-05`: `leaderboard.json` 双区演进兼容治理测试与 `NEG-M90-01..06` 反作弊套件
- **根治缺陷**：`R414-P0-06`（[test_m51_governance.py](../../../tests/test_m51_governance.py#L331-L355) 硬锁定 `mock_clean` 为冠军且断言 `is_watertight == 1.0`；[run_4track_baseline.py](../../../scripts/run_4track_baseline.py) 在 `32×32, 4f` 忽略 `gate_verdict` 并在 `cube/sphere/torus` 自对比注入完美几何分）。
- **核心改动**：
  1. [python/synapse/bench/compare.py](../../../python/synapse/bench/compare.py) & [scripts/run_4track_baseline.py](../../../scripts/run_4track_baseline.py)：
     - 为 `leaderboard.json` 引入 `schema_version: "4track.v2"`：清晰分离 `"real_models": [...]`（含 `git_sha`, `timestamp_utc`, `hardware`, `coverage_ratio`, `is_mock: false`）与 `"mock_references": [...]`（保留 `mock_clean` / `mock_perturbed_baseline` 作合成回归参照，明确标 `is_mock: true`）；`overall_winner` 仅从真实非 Mock 模型中评选（无真模型时显式置 `null` 而非推举 `mock_clean`！）；
     - 升级 `run_4track_baseline.py` 遵守 `T=4k+1`（默认 `5f` 而非 `4f`）、汇总真实 `gate_verdict` 通过率，禁止把自对比 `perturbation_m=0.0` 冒充真实模型几何指标；
  2. 同步更新 [tests/test_m51_governance.py](../../../tests/test_m51_governance.py) 与 [tests/test_m52_consolidation_and_compare.py](../../../tests/test_m52_consolidation_and_compare.py)，并新建 `tests/test_m90_anticheat_gates.py` 锁定 **`NEG-M90-01 .. NEG-M90-06`** 六大反假绿负向用例。
- **验收标准 (DoD)**：全套既有治理单测与新增 `NEG-M90-01..06` 在 `ubuntu24` 100% 绿灯。
- **验证命令**：`uv run pytest tests/test_m51_governance.py tests/test_m52_consolidation_and_compare.py tests/test_m90_anticheat_gates.py -v`

### `PR-M90-06` `[Colab GPU Window]`: 实卡重跑并固化 6 大非 Mock 行业基线排行榜
- **前置条件**：`PR-M90-05` + `M88` + `M89` 对应资产在 Google Drive 就绪；遵循 `distributed-render-calibration` 三阶段校准规范（先低分少帧抽检 → 目标分辨率成本校准 → 批量运行，结束立即 `runtime.unassign()`）。
- **核心交付（真实 GPU 运行并回写带 Git SHA / 时间戳 / 覆盖率 / 硬件指纹的基线 JSON）**：
  1. [data/baselines/synapse_bench_4track/leaderboard.json](../../../data/baselines/synapse_bench_4track/leaderboard.json)：在 Colab L4/A100 跑通 `Synapse-Bench` 50 场景（真实 `Wan2.1` + `VACE` + 至少 1 路云端适配器，开启 `strict_neural_features=True` 计算真 VGG LPIPS / DINOv2 / R3D-18 FVD），刷新 `real_models` 榜单与 `leaderboard.html`；
  2. [benchmarks/motion_bench/baseline_v1.json](../../../benchmarks/motion_bench/baseline_v1.json)：扩展至全 22 片段（含 `gvhmr` 学术对照 + `wham_comm` 商用轨）；
  3. [benchmarks/recon_bench/baseline_v1.json](../../../benchmarks/recon_bench/baseline_v1.json)：在现有 CPU `replay` 行基础上新增真实 GPU 模型锚点（`trellis2_4b`, `hunyuan3d_2mv`, `hi3dgen`, `vggt_1b`）；
  4. [benchmarks/face_tex_bench/baseline_v2.json](../../../benchmarks/face_tex_bench/baseline_v2.json)：新增真实 Track B 实拍与 GPU 轨锚点（与 `PLAN-GNM-HEAD-INTEGRATION` `PR-GNM03` 协同）；
  5. 新建 `benchmarks/jev_eval_bench/baseline_v1.json` 与 `benchmarks/couture_bench/baseline_v1.json` 真实 GPU 锚点。
- **验收标准 (DoD)**：6 份排行榜 JSON 均含非空 `real_models` / GPU 实测行，且全部字段满足 `is_mock == false`、`coverage_ratio == 1.0`、`git_sha` 非空、`fvd_is_proxy == false`。

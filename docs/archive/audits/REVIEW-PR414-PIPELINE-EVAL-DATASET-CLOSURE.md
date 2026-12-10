---
type: Review
title: "PR #414 (PLAN-M88-M91 全链路闭环、评估与数据集计划) 深度源码复核、问题评审与架构改善报告"
description: "对 synapse PR #414 (docs/plan-pipeline-eval-and-dataset-closure.md) 全文逐条对照主干代码 (HEAD f43462d, 含 PR #409/#410/#413/#415) 的实证评审报告：检出 6 P0 / 4 P1 / 3 P2 共 13 项关键问题，提出 8 项架构改善决议 (ADR-M88-01..08) 并将 12 张巨型 PR 拆解重构为 24 张可独立落地的原子 PR。"
tags: [synapse, review, audit, pr414, plan, pipeline, evaluation, dataset, serving, m88, m89, m90, m91]
status: superseded
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2027-06-09T00:00:00Z
related_repos: [synapse, aether, foundary, fulgur, caelum-core, all-overview]
sources:
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91: Synapse 全链路工程闭环、评估基准补齐与数据集建设实施计划"
  - resource: "PLAN-GNM-HEAD-INTEGRATION.md"
    title: "PLAN-GNM-HEAD-INTEGRATION: Google GNM (gnm-v3) 商用 SOTA 人头接入计划"
---
# PR #414 (`PLAN-M88-M91`) 深度源码复核、问题评审与架构改善报告

- **评审对象**: `dervgen/synapse` PR #414（`6187882`，新增 [plan-pipeline-eval-and-dataset-closure.md](../plans/plan-pipeline-eval-and-dataset-closure.md) 及索引更新）
- **源码核验基线**: `main` @ `f43462d`（含 `PR #409`、`#410`、`#412`、`#413`、`#414`、`#415`）
- **评审日期**: `2026-12-09`
- **关联重构产物**:
  - ↳ 总控伞状计划（v2.0）：[plan-pipeline-eval-and-dataset-closure.md](../plans/plan-pipeline-eval-and-dataset-closure.md)
  - ↳ 拆解落地子计划：[M88 主干与 Serving 闭环](../plans/PLAN-M88-PIPELINE-AND-SERVING-CLOSURE.md) · [M89 数据集与合规治理](../plans/PLAN-M89-DATASETS-ASSETS-AND-LICENSE-CLOSURE.md) · [M90 评估指标与真基线](../plans/PLAN-M90-EVAL-METRICS-AND-BASELINES-CLOSURE.md) · [M91 全真验证与封板](../plans/PLAN-M91-VERIFICATION-PARITY-AND-SEAL.md)

---

## 1. 执行摘要与综合判定 (Executive Summary)

### 1.1 肯定之处（Directionally Right）
PR #414 抓住了 `synapse` 在 `v7.2.0` 之后最真实的三类结构性瓶颈：
1. **Serving 与主干断链真实存在**：`SAM2Adapter` 仍调合成测试网 `SAM2SegNet`，6 个 RFC 0116 适配器以 `_project_primary_weight` 做标量投影，`FoundaryDiffusionRendererBackend` 直接抛 `30`，`style_extract_and_map` / `surgical_composite` / `lora_preencode` / `rl_flow_grpo_train` / `inspect_refine` 均存在真实接线断点；
2. **评估门禁“跳项假绿”真实存在**：`aggregate_four_track_scores` 跳过空赛道、`evaluate_bundle` 仅校对已存在键、`_compute_metrics` 丢弃 `mesh`/`tier`、`run_e2e_eval` 不跑真实流水线、`colab_runner.py` 在 `real-gpu` 下退回 CPU 或 `build_mock_dit_backbone`；
3. **数据集与清单缺口真实存在**：10 个外部场景无 URL/SHA256、`ReconBench` 24 资产无轨道视频、`FaceTexBench-v2` 缺 Track B 实拍路径、`MotionBench` 22 片段缺 `video_sha256`、`OmniMorph` 46 用例仍引用虚构 `vault://` 与 `file:///fixtures/`。

### 1.2 核心问题与重构必要性（Why Decomposition & Revision Are Mandatory）
经三路并行源码穿透核验，**PR #414 当前版本不可直接按原表执行**，共检出 **13 项缺陷（`6×P0` 阻断 / `4×P1` 重大 / `3×P2` 治理）**：

| 严重级 | 编号 | 核心结论摘要 |
| :---: | :--- | :--- |
| **`P0`** | **`R414-P0-01`** | **PR #414 自身已击穿 `check_doc_links.py`**：正文 2 处将 `Justfile` 链接写成 `../Justfile` 大小写断链（实为小写 `justfile`），实测 `EXIT=1`；且 `PR-M90-01` 错链 `bench/recon_runner.py`、`PR-M91-02` 错链 `test_profiles_doc_sync.py`。 |
| **`P0`** | **`R414-P0-02`** | **`PR-M88-03` 直接触发 5-Tier DAG 环路死锁**：`video-to-asset` 逻辑全在 `cli/_video_to_asset.py`，直接注册进 `pipeline/stages/` 会制造 `cli ↔ pipeline` 环路，被 `import_dag_guard.py --check` 拦截。 |
| **`P0`** | **`R414-P0-03`** | **G-P2 误判根因且遗漏核心 API 缺口**：`stages/recon.py` 与 `cli/_recon.py` 对单个 `.exr` 调用 `import_fgpp(exr_file)` 必抛异常被静默吞掉（`fgpp_conditioning` 恒为 `{}`）；`ReconPipeline.run` 与 `MultiViewInitializer.reconstruct` 根本没有 `normals` 参数，且 `depths` 路径忽略 `masks`、`cameras` 注入被重跑覆盖。 |
| **`P0`** | **`R414-P0-04`** | **`dervgen_serving` 替身/死代码/契约分裂面被严重低估**：`adapters.py` 全部 12 个旧适配器均用 `neural_models.py` 合成网；PR #410/#413 新增的 `CoutureSynthAdapter`/`Dinov2EmbedAdapter`/`ArcfaceR100Adapter` 存在伪真推理与硬桩；4 个适配器未覆写 `weights_ready()` 导致配置外部 worker 仍不可达；`Rfc0116ServingAdapter` 旁路 `strict_real_3d`；`FoundaryDiffusionRendererBackend`（4D+depth+forward）与 `DiffusionRendererAdapter`（单帧+无 depth+无 forward）契约不兼容。 |
| **`P0`** | **`R414-P0-05`** | **商用许可证严重错标与污染缺口**：`motion_bench/manifest_v1.json` 缺 `commercial_allowed` 且将 7 条 `CC-BY-NC-ND-4.0`/`SFU-Academic` 片段错标为 `Apache-2.0`；`assets/assets_manifest.json` 违规在公网 HF 托管 Mixamo FBX；`training/{feature_store,local_dpo,ui_causal_distillation,trainer}.py` 与旧 RFC-0094 serving 适配器零商业隔离校验。 |
| **`P0`** | **`R414-P0-06`** | **`Synapse-Bench` 指标 100× 量纲分裂、隐藏崩溃 Bug 与测试锁死**：`watertight_pct` (`0..100`) vs `is_watertight` (`0..1`) 存在 100× 量纲差；`uv_stretch` 全仓零实现；`t5_spatia_corridor_200f_memory.json` 设 `"spatial_memory": true`（bool）导致 `wan.py:854 → scheduler.py:580` 实跑崩溃；`tests/test_m51_governance.py:331-355` 硬锁定 `mock_clean` 为排行榜冠军。 |
| **`P1`** | **`R414-P1-01`** | **巨型 PR 过度聚合**：12 张 PR 实际将 24+ 项高耦合子系统硬塞在一起（如单张 `PR-M88-03` 横跨 12+ 文件 7 个领域，预估 `3,500+` 行），完全违背 `300~600 LOC` 原子 PR 规范。 |
| **`P1`** | **`R414-P1-02`** | **滞后于已合入的 `PR #409 / #410 / #413 / #415`**：PR #413 已交付 1,244 行 `LiveForgeKitMcpExecutor` 及全套实网/感知/规划栈，`morph/benchmarks.py` 只需接线而非重写；PR #410 留下的 `couture/synth.py` 会在设置 `DERVGEN_SERVING_URL` 时静默返回静态模板却标注 `live_inference`；PR #415 新增 `PLAN-GNM-HEAD-INTEGRATION` 需对齐 `FaceTexBench-v2` 与 `studio_adapters.py` 边界。 |
| **`P1`** | **`R414-P1-03`** | **数据集实态倒置、漏修 `AssetRegistry` 与采集可行性盲区**：把 `.gitignore` 算存分离误作“本地缺失”；PR-M89-01 将 Track A/B 倒置（Track A 已有 Beauty GT，Track B 缺 Beauty GT 且 `97f` 有 `idx % 17` 相机像素错位 Bug）；`damaged_helmet_orbit_60f` 仓库不存在；`AssetRegistry` 丢弃 `asset.url` 且搜索路径与 `prepare_benchmark_assets.py` 脱节；`MotionBench` `D01` 非视频；外部采集未正视 OpenXLab/Mixamo/真实人像肖像权瓶颈。 |
| **`P1`** | **`R414-P1-04`** | **多项真实代码缺口漏网**：`VaceAdapter` 实卡后端在 M88 中沦为孤儿需求；`wan.py` 未透传 `reanchor_requests`；`local_dpo.py:597` 与 `flow_grpo.py:650` 硬编码忽略外部适配器/Oracle；CLI 与 Stage 同源缺陷漏修；`_try_load_exr_sequence` 从未读 `.exr`；`run_face_tex_bench.py` v2 忽略 `--data-dir`、`face_tex_ablation.py` B1/B3 漏 `renderer`；`colab_runner.py` `EXPERIMENTS` 漏 `e5`/`e6` 且 `e7` 用 `build_mock_dit_backbone(dim=16)`；`decontam_simhash.lock.json` 缺失；`PR-M91-02` 未区分已有测试与真 Parity 缺口。 |
| **`P2`** | **`R414-P2-01`** | **文档粒度不可落地**：111 行单表缺少依赖 DAG、文件级改动、接口签名、Worktree 并行波次、CPU/GPU 轨解耦与负向反作弊测试清单。 |
| **`P2`** | **`R414-P2-02`** | **索引与套件统计偏差**：`IMPLEMENTATION_PLAN.md` §1 子计划列表遗漏 `PLAN-M88-M91`；PR-M90-02 称“8 大套件”实为 9 大套件（遗漏 `couture-bench-*` 与 `morph-bench-*`）。 |
| **`P2`** | **`R414-P2-03`** | **单仓可闭环项与跨仓/GPU 窗口未分层**：未隔离可在 `ubuntu24` 立即落地验证的 19 张单仓 PR 与依赖 Colab GPU 实卡 / 跨仓资产烘培的 5 张重算力任务。 |

---

## 2. 逐项源码实证详单 (`R414-P0-01` ~ `R414-P2-03`)

### 2.1 P0 阻断级问题详证

#### `R414-P0-01` 文档断链与错链（当前主干 `check_doc_links.py` 已红灯）
- **实测证据**：在 `HEAD = f43462d` 运行 `python3 scripts/check_doc_links.py` 实测输出：
  ```text
  Found 2 broken local link(s):
    docs/plan-pipeline-eval-and-dataset-closure.md: ../Justfile
    docs/plan-pipeline-eval-and-dataset-closure.md: ../Justfile
  EXIT=1
  ```
  原因为仓库根目录文件名为全小写 [justfile](../../../justfile)，而 PR #414 第 46、84 行写成 `../Justfile`。
- **错链位置**：
  - `PR-M90-01`（第 83 行）链接了 `bench/recon_runner.py`（`ReconBench-v1` 运行器），正确目标是 [pipeline/bench_runner.py](../../../python/synapse/pipeline/bench_runner.py)；
  - `PR-M91-02`（第 92 行）将 `[tests/]` 链接到 `tests/test_profiles_doc_sync.py`（仅测门禁阈值同步，与 Serving Parity 无关）。

#### `R414-P0-02` `video-to-asset` Stage 注册触犯 5-Tier Import DAG 死锁
- **源码证据**：
  - [import_dag_guard.py](../../../tools/import_dag_guard.py#L14-L16) 规定：函数内懒导入仍计入 Tarjan SCC 环路检测，严禁任何跨包循环依赖；
  - [cli/_worker.py](../../../python/synapse/cli/_worker.py#L57) 导入 `synapse.pipeline.bundle_worker`（形成 `cli -> pipeline` 有向边）；
  - `video-to-asset` 的完整 4 阶段编排逻辑目前全部写在 [cli/_video_to_asset.py](../../../python/synapse/cli/_video_to_asset.py#L183-L1052) 中。若 `pipeline/stages/` 新增 `video_to_asset` 处理器直接导入 `synapse.cli._video_to_asset`，立刻构成 `pipeline <-> cli` 强连通环，触发门禁失败。
- **改善方案 (`ADR-M88-01`)**：在 `PR-M88-06` 先将执行核心抽离至 Tier 1/2/3 模块（推荐 `python/synapse/orchestration/video_to_asset.py` 或 `python/synapse/recon/video_to_asset.py`，视所依赖算法层级定为 Tier 3 或 Tier 2/3 解耦），再由 `cli/_video_to_asset.py`（Tier 4）与 `pipeline/stages/recon.py`（Tier 4）共同单向调用。

#### `R414-P0-03` FGPP 加载全链路静默失败与 `ReconPipeline` 缺口
- **源码证据**：
  1. [stages/recon.py](../../../python/synapse/pipeline/stages/recon.py#L57-L63) 与 [cli/_recon.py](../../../python/synapse/cli/_recon.py#L261-L268) 对目录下每个 `.exr` 文件循环调用 `import_fgpp(exr_file)`；而 [fgpp/io.py](../../../python/synapse/fgpp/io.py#L561-L596) 要求传入包含 `metadata.json` 的目录路径（内部调用 `FGPPSequence.load_metadata(inp)` 读取 `inp / "metadata.json"`），单文件传入必抛 `ContractValidationError` 并被外层 `except Exception` 吞掉，故 `fgpp_conditioning` 恒为空 `{}`；
  2. [recon/pipeline.py](../../../python/synapse/recon/pipeline.py#L77-L102) 与 [recon/multiview.py](../../../python/synapse/recon/multiview.py#L271-L277) 虽已接收 `depths` / `masks` / `cameras`，但完全没有 `normals` 参数；
  3. [recon/multiview.py](../../../python/synapse/recon/multiview.py#L295-L299) 在 `depths is not None` 分支调用 `_reconstruct_tsdf(frames, cameras, depths)` 时忽略 `masks`；
  4. [recon/pipeline.py](../../../python/synapse/recon/pipeline.py#L140-L146) 与第 526 行无条件运行 `solve_camera_trajectory(...)` 并返回求解结果，丢弃外部注入的 FGPP `cameras`；
  5. [stages/recon.py](../../../python/synapse/pipeline/stages/recon.py#L132-L137) 在 `pipe.run()` 内部 Step 5 完成去光照后，又重复调用了一次 `delight_multiview_albedo`。

#### `R414-P0-04` `dervgen_serving` 替身泛滥、死代码门控与跨端契约断裂
- **源码证据（覆盖 `adapters.py` 17 项 + `studio_adapters.py` 19 项 = 36 个服务适配器）**：
  1. **12 个旧适配器全部挂靠合成测试网**：[neural_models.py](../../../python/dervgen_serving/neural_models.py#L34-L320) 共有 12 个测试网（`sam2`, `human_parsing`, `trellis`, `wham`, `unirig`, `gvhmr` fallback, `hamer`, `smirk`, `multi_hmr`, `buddi`, `mv_adapter`, `decloth`）；其中 `SAM2SegNet` 是 4 层 Conv2d + 2 GroupNorm、5 输入通道（PR 414 误记为“5 层测试网”），且 `trellis` 继承 `BaseServingAdapter` 而非 `Base3DModelAdapter`，缺少 `strict_real_3d` 守卫；
  2. **PR #410 / #413 新增 5 个适配器的隐蔽缺陷**：
     - [adapters.py](../../../python/dervgen_serving/adapters.py#L1494-L1565) `CoutureSynthAdapter._infer_torch` 仅检测权重目录存在后即调用静态模板版 `run_couture_synth`，却返回 `"weights_loaded": True`；
     - [adapters.py](../../../python/dervgen_serving/adapters.py#L1665-L1743) `Dinov2EmbedAdapter` 与 `ArcfaceR100Adapter` 在导入包后直接丢弃并无条件抛 `ServiceWeightsUnavailableError`（硬编码永不执行桩）；
     - `GvhmrAdapter`、`MotionExtractAdapter`、`CoutureSynthAdapter`、`FaceLandmarkBaAdapter` 均未覆写 `weights_ready()`，被基类 [adapters.py](../../../python/dervgen_serving/adapters.py#L276-L287) 的 `_find_weight_file()` 前置拦截，导致配置了外部 worker 或权重目录仍无法触达 `_infer_torch()`；
     - `FaceLandmarkBaAdapter._infer_torch`（L1640）直接读取 `image_uri`，绕过 `_resolve_safe_image_path` 目录穿越沙箱；
  3. **`studio_adapters.py` 隐藏旁路与崩溃**：
     - [studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py#L1268-L1335) `Rfc0116ServingAdapter._infer_with_weights` 完全绕过 `_is_strict_real_3d(params)`，仅看默认 `False` 的 `require_native_runtime`；
     - [studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py#L1089-L1091) `FluxConceptAdapter` 未登记在 `_RECON_MODEL_SPECS`，独立权重文件落入 `Base3DModelAdapter` 时竟给 2D 文生图输出 60 顶点圆柱网格；
     - [studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py#L308-L350) `_invoke_native_3d_package` 对 HF `SegformerForSemanticSegmentation` / Diffusers `StableDiffusionPipeline` / `dust3r.inference.inference` / `InstantMesh` 强行调用 `cls.from_pretrained(...)` + `pipe(inputs)` 并期待自定义 `dict`，真包环境下必崩；
  4. **客户端与服务端契约不兼容**：[diffusion_renderer.py](../../../python/synapse/bridge/diffusion_renderer.py#L60-L80) `FoundaryDiffusionRendererBackend` 需要 4D 时序 `[T,H,W,...]` 输出 + `depth` 通道 + `forward_render()` 重打光，而 [studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py#L1509-L1577) `DiffusionRendererAdapter` 取第 0 帧丢弃时间维、无 `depth` 输出、无 `forward` 模式且默认启用商用 403 防火墙。

#### `R414-P0-05` 商用许可证错标与训练分片污染风险
- **源码证据**：
  1. [motion_bench/manifest_v1.json](../../../benchmarks/motion_bench/manifest_v1.json) 缺少 `commercial_allowed` 字段，把 `A06, C01–C03, E01–E03` 全部标为 `Apache-2.0`，而 [build_motion_bench_dataset.py](../../../scripts/build_motion_bench_dataset.py#L80-L158) 实际从 Bandai/LAFAN1（**`CC-BY-NC-ND-4.0`**，非商用且禁止衍生）与 `SFU-Academic` 构建这些片段；
  2. [assets/assets_manifest.json](../../../assets/assets_manifest.json#L48-L65) 将 `Action_Idle_To_Standing_Idle.fbx`（Mixamo）标为 `"Royalty-Free"` 并指向公网 HF 仓，直接违背 [workenv/google-colab/benchmarks.json](../../../workenv/google-colab/benchmarks.json#L116-L131) 规定的 `Adobe-Mixamo-ToS` / `non_commercial_drive_only`；
  3. [recipes_domains_v1.yaml](../../../benchmarks/recon_bench/domains/recipes_domains_v1.yaml) 全部 4 域默认配方依赖非商用模型（`hairstep_strand_v1`, `hunyuan3d_part`, `diffusion_renderer_cosmos_7b`）且缺商用安全配方轨；
  4. [jev_defect_factory.py](../../../python/synapse/training/jev_defect_factory.py#L85-L90) `_NON_RECON_STUDIO_SERVICES` 遗漏 `wan4_open` / `vdm_upscaler_8k`；
  5. [feature_store.py](../../../python/synapse/training/feature_store.py)、[local_dpo.py](../../../python/synapse/training/local_dpo.py)、[ui_causal_distillation.py](../../../python/synapse/training/ui_causal_distillation.py)、[trainer.py](../../../python/synapse/training/trainer.py) 均无 SPDX/商用准入门禁；[provider_router.py](../../../python/synapse/orchestration/provider_router.py) 未并入 `FACE_TEX_MODEL_PROFILES`，且旧 RFC-0094 `gvhmr`/`smirk`/`hamer`/`decloth` 适配器未挂载 `assert_commercial_policy()`。

#### `R414-P0-06` `Synapse-Bench` 指标口径/100×量纲分裂、运行时崩溃与测试锁定
- **源码证据**：
  1. **三套口径并存**：[compare.py](../../../python/synapse/bench/compare.py#L23-L58) 定义 14 项指标，[profiles.py](../../../python/synapse/metrics/profiles.py#L88-L180) 定义 16 项（`TRACK_B_VIDEO`）和 22 项（`TRACK_A_ASSET`/`RSI_PROMOTION`），[test_profiles_doc_sync.py](../../../tests/test_profiles_doc_sync.py#L73-L84) 仅校验其中 10 项；
  2. **100× 量纲冲突与空键**：`profiles.py` 使用 `watertight_pct`（`0..100`），而 `compare.py` / `run_4track_baseline.py` 使用 `is_watertight`（`0..1`），不可直接简单别名映射；`compare.py` 要求的 `uv_stretch` 在 `synapse/metrics/` 中零实现（`profiles.py` 对应 `uv_area_distortion_ratio`）；
  3. **真实场景崩溃 Bug**：[t5_spatia_corridor_200f_memory.json](../../../python/synapse/bench/scenarios/t5_spatia_corridor_200f_memory.json#L27) 设置 `"spatial_memory": true`（bool），经 [bench_runner.py](../../../python/synapse/pipeline/bench_runner.py#L400) 传入 `config.extra` 后，[wan.py](../../../python/synapse/adapters/wan.py#L854) 将布尔值 `True` 作为 `SpatialMemory` 实例传给 `ConditionScheduler`，在 [scheduler.py](../../../python/synapse/adapters/scheduler.py#L580) 访问 `self._spatial_memory.num_points` 时直接抛 `AttributeError` 崩溃；
  4. **既有单测强锁 `mock_clean`**：[test_m51_governance.py](../../../tests/test_m51_governance.py#L331-L355) 硬断言 `leaderboard.json` 中 `overall_winner == "mock_clean"` 且 `clean_data["metrics"]["is_watertight"] == 1.0`。

---

### 2.2 P1 重大失准与漏项汇总

1. **巨无霸 PR 风险 (`R414-P1-01`)**：`PR-M88-03` 单卡打包 7 个高耦合子系统、`PR-M88-02` 打包 36 个适配器、`PR-M89-02/03` 打包 8+ 外部数据集与合规清理、`PR-M90-02` 打包 6 大基准重写。拆分后 24 张原子 PR 每张可控制在 `300~600 LOC`，单卡职责单一、可回滚、支持 3 Worktree 并行。
2. **与 `PR #409 / #410 / #413 / #415` 对账偏差 (`R414-P1-02`)**：
   - `PR #413` 已交付 [mcp_executor.py](../../../python/synapse/morph/mcp_executor.py) (`LiveForgeKitMcpExecutor`, 1,244 行)、[glb_io.py](../../../python/synapse/morph/glb_io.py)、[renderer.py](../../../python/synapse/morph/renderer.py)、[perception.py](../../../python/synapse/morph/perception.py)、[ai_planner.py](../../../python/synapse/morph/ai_planner.py)，并已在 [morph/cli.py](../../../python/synapse/morph/cli.py#L568-L583) 默认启用 live MCP；仅 [morph/benchmarks.py](../../../python/synapse/morph/benchmarks.py#L275) 仍硬编码 `SimulatedForgeKitExecutor` 与虚构 URI，无需重造执行器；
   - `PR #410` 的 [couture/synth.py](../../../python/synapse/couture/synth.py#L402-L499) 存在高危伪装：传了 `DERVGEN_SERVING_URL` 仍不发起 HTTP 请求、继续吐出静态模板，却在 `provenance.json` 写 `"execution_mode": "live_inference"`；
   - `PR #415` 新引入 [PLAN-GNM-HEAD-INTEGRATION.md](../plans/PLAN-GNM-HEAD-INTEGRATION.md)（`PR-GNM01..04`），须在 `FaceTexBench-v2` 与 `dervgen_serving/studio_adapters.py` 划清并发修改边界（见 §3 ADR-M88-08）。
3. **数据集实态与采集合规盲区 (`R414-P1-03`)**：
   - `golden_dataset_manifest.json` 的 Track A (`cornell_spheres_17f`) 已有 `"has_beauty_gt": true`，缺 Beauty GT 的是 Track B；且 [_prepare_fulgur.py](../../../scripts/_prepare_fulgur.py#L658-L717) 把 17 帧 EXR 按 `idx % 17` 重复平铺为 97 帧，与 97 帧相机矩阵错位；
   - `data/datasets/damaged_helmet_orbit_60f` 不在仓库内；真根因是 [dataset_gen.py](../../../python/synapse/bench/dataset_gen.py#L34) 默认 `num_frames=60` 且 [L338-L343](../../../python/synapse/bench/dataset_gen.py#L338-L343) 吞掉缺失 OpenEXR 异常；
   - [registry.py](../../../python/synapse/bench/registry.py#L341) 在 `strict_external=True` 时禁用下载、[L408-L433](../../../python/synapse/bench/registry.py#L408-L433) 丢弃 `asset.url` 且只扫描 `data/external/`（而 `prepare_benchmark_assets.py` 写入 `data/benchmarks/`）；
   - `assets/assets_manifest.json` 与 `data/manifests/benchmark_assets_manifest.json` 存在 3 处 SHA-256 冲突；
   - `MotionBench` `D01`（[run_motion_bench.py](../../../scripts/run_motion_bench.py#L434-L446)）为纯骨骼重定向用例，不读视频；
   - `FaceTexBench-v2` Track B 8 位全肤色真人实拍、`OmniObject3D`（OpenXLab 需鉴权）、`Domain Recon` 开源 `.abc` 毛发/鞋楦及 `MotionBench` `G01–G04`（Veo 3）均需明确 **DervGen Drive/Mirror 托管协议与授权分层**。
4. **遗漏的深层代码缺陷 (`R414-P1-04`)**：
   - `VaceAdapter` 实卡 `VaceBackendTransport` 无 PR 认领，且 [local_dpo.py](../../../python/synapse/training/local_dpo.py#L597) 硬编码 `vace_adapter=None`；
   - [wan.py](../../../python/synapse/adapters/wan.py#L1092-L1097) 返回空 `metadata={}`，未透传 `ConditionScheduler` 重锚点；
   - [flow_grpo.py](../../../python/synapse/rl/flow_grpo.py#L463) 生成 2D `torch.randn(1, dim)` 且 `run_flow_grpo_training`（L650）不收 `candidate_builder`；
   - CLI 同源缺陷未纳入：`cli/_recon.py`（`domain-run`）、`cli/_inspect.py`（`refine`, `align`）、`cli/_lora.py`（`prepare-data`, `train --track c_jev`）；
   - [_bench_bundle_eval.py](../../../python/synapse/pipeline/_bench_bundle_eval.py#L485-L510) `_try_load_exr_sequence` 只读 `.npy` 不读 `.exr`；[bench_runner.py](../../../python/synapse/pipeline/bench_runner.py#L496) 静默丢弃 `scenario.expected` 里的 `dino_cosine_sim`/`lpips_vgg`；`temporal.py` 实际实现为 **R3D-18**（非 I3D）；
   - [run_face_tex_bench.py](../../../scripts/run_face_tex_bench.py#L223-L310) `_run_v2` 忽略 `--data-dir`；[face_tex_ablation.py](../../../python/synapse/bench/face_tex_ablation.py#L1045) B1/B3 漏传 `renderer=renderer`；[face_tex_bench/manifest_v2.json](../../../benchmarks/face_tex_bench/manifest_v2.json) 28 条 `simhash64` 全为顺序假占位符；
   - [colab_runner.py](../../../scripts/colab_runner.py#L39) `EXPERIMENTS` 遗漏 `e5`/`e6`、E7（L568-580）同样使用 `build_mock_dit_backbone(dim=16)`、未知 stage（L785/807）静默返回 `"PASS"`；
   - `decontam_simhash.lock.json` 全仓不存在（阻断 `jev_defect_factory.py` 与 `quad_corpus_ingestor.py`）。

---

## 3. 核心架构与工程改善决议 (`ADR-M88-01` ~ `ADR-M88-08`)

| 决议编号 | 改善主题 | 强制工程设计约束 |
| :--- | :--- | :--- |
| **`ADR-M88-01`** | **打破 `cli ↔ pipeline` DAG 环路** | 将 `video-to-asset` 4 阶段核心执行引擎从 `cli/_video_to_asset.py` 下沉至 `synapse/orchestration/video_to_asset.py`（或 Tier 3 执行器模块），`cli` 与 `pipeline/stages/` 仅作薄参数绑定与状态码封包；保持 `import_dag_guard.py --check` 零违例。 |
| **`ADR-M88-02`** | **Serving 统一两级契约（Real-Runtime vs Explicit-Mock）** | `BaseServingAdapter` 统一抽象 `runtime_ready()`（覆盖 CAS 权重、外部 Worker 二进制、weights_dir 与原生包四类就绪判据），所有 36 个适配器统一走 `strict_real_3d` / `allow_mock=False` Fail-Closed；`neural_models.py` 合成网与 `_project_primary_weight` 仅限 `allow_mock=True` 显式测试开关触发，且输出必须带 `"is_mock": true` 不可伪造 `"live_inference"`。 |
| **`ADR-M88-03`** | **`FoundaryDiffusionRenderer` 4D 双向契约对齐** | 将 `DiffusionRendererAdapter` 与 `OpenDelightAdapter` 升级支持 `mode in {"inverse", "forward"}`、4D 序列批处理 `[T,H,W,3]` 及 `depth` 输出槽，客户端 `FoundaryDiffusionRendererBackend` 透传 `commercial_only` 策略并严格按 `ExitCode 30 / HTTP 403` 分流。 |
| **`ADR-M88-04`** | **三级存储分层（Git / Mirror / Drive）与许可证零穿透** | 严守 `R-ENV-03`：Git 仅存放 `<= 15 MiB` 最小契约夹具与 `decontam_simhash.lock.json`（`Tier-Git`）；公开可商用第三方资产走 SHA-256 镜像（`Tier-Mirror`）；大型渲染真值/非商用/受限人像走私有 Google Drive（`Tier-Drive`）+ `--verify` 强校验。全局补齐 SPDX/商业防火墙至 `motion_bench`、`recipes_domains_v1`、`training/*` 与旧 RFC-0094 serving 适配器。 |
| **`ADR-M88-05`** | **指标唯一契约与零量纲漂移** | 建立 `synapse.metrics.profiles` 为全仓唯一指标字典 SSOT：为 `watertight_pct` (`0..100`) 与 `is_watertight` (`0..1`) 提供带显式缩放因子的规范化桥接，实装 `uv_area_distortion_ratio` 并在 `compare.py` 对齐 `uv_stretch`；新增 `coverage_ratio` 与必测集合 Fail-Closed，彻底终结“跳项假绿”；保持 `leaderboard.json` 分离 `mock_reference` 与 `real_models` 兼容既有治理测试。 |
| **`ADR-M88-06`** | **复用 PR #413 资产而非重复造轮子** | `OmniMorph` 46 用例基准直接复用 PR #413 已交付的 `LiveForgeKitMcpExecutor` / `glb_io` / `renderer` / `perception` / `ai_planner`，将 9 个 `vault://` + 21 个 `file:///fixtures/` 替换为确定性 `<= 15 MiB` Tier-Git 最小真网格+图像包，并保留 `--simulate` 供快速单测。 |
| **`ADR-M88-07`** | **CPU 单仓即时闭环 vs Colab GPU 实卡窗口解耦** | 将 24 张原子 PR 显式标注运行环境：`19` 张 PR 在 `ubuntu24` 纯 CPU + `@aether//geo` 即可完成 100% 闭环验证（不阻塞主干演进）；`5` 张重算力/实拍/跨仓窗口 PR（`M89` 远端数据烘培、`M90-06` 实卡排行榜、`M91-02/03/05` GPU 烟测/Parity/封板）在独立 Colab L4/A100 窗口收口并遵循 `runtime.unassign()` 防空转铁律。 |
| **`ADR-M88-08`** | **与 `PLAN-GNM-HEAD-INTEGRATION` (`PR #415`) 零冲突协同** | `M89-05`（`FaceTexBench-v2` 清单升级）与 `M90-03`（`face_tex_ablation.py` Track B 实拍加载与 B1/B3 `renderer` 修复）只扩展 `manifest_v2.json` 资产路径与 `evaluate_track_b_real_capture` 读取逻辑，不改动 `recipes_v2.yaml` 的 GNM 轨与 `gnm_model.py`；`M88-04` 在 `studio_adapters.py` 改动基类时保留 `FACE_TEX_ADAPTER_CLASSES` 扩展槽兼容 `PR-GNM02` 的 `face_gnm_fit`。 |

---

## 4. 原 12 PR → 改善后 24 原子 PR 拆解映射表

| 原 PR 编号 | 原主要问题 | 拆解后原子 PR | 归属子计划文档 | 验收环境 |
| :--- | :--- | :--- | :--- | :---: |
| `PR-M88-01` | 遗漏 `import_fgpp` 目录 Bug、`ReconPipeline` 无 `normals`、`wan.py` 未透传重锚点、`VaceAdapter` 孤儿化 | **`PR-M88-01`**（FGPP→Recon 全链）<br>**`PR-M88-02`**（Core 阶段 + `wan.py` 重锚点 + `VaceAdapter` 真后端） | [PLAN-M88](../plans/PLAN-M88-PIPELINE-AND-SERVING-CLOSURE.md) | `ubuntu24` |
| `PR-M88-02` | 横跨 36 适配器、`weights_ready()` 死代码、PR #410/#413 桩与 4D DiffusionRenderer 契约不兼容 | **`PR-M88-03`**（`adapters.py` 17 适配器去替身与 `weights_ready`）<br>**`PR-M88-04`**（`studio_adapters.py` 去伪投影 + `FoundaryDiffusionRenderer` 4D 契约） | [PLAN-M88](../plans/PLAN-M88-PIPELINE-AND-SERVING-CLOSURE.md) | `ubuntu24` |
| `PR-M88-03` | 3,500+ 行巨无霸 + `cli ↔ pipeline` DAG 死锁 + 漏 CLI 同源 Bug + 漏 `feature_store`/`local_dpo`/`flow_grpo` | **`PR-M88-05`**（`couture`/`domain_recon`/`inspect` 真推理与自动修复）<br>**`PR-M88-06`**（`video-to-asset` 下沉破环 + `cloud_http`/DINOv2 真帧 + 3 新 Stage）<br>**`PR-M88-07`**（Wan VAE/T5 + `local_dpo` VACE + `flow_grpo` 5D Oracle + 训练许可守卫） | [PLAN-M88](../plans/PLAN-M88-PIPELINE-AND-SERVING-CLOSURE.md) | `ubuntu24` |
| `PR-M89-01` | Track A/B 倒置、漏 `97f` 相机错位与 `AssetRegistry` 接线断裂、混入 Mixamo/SHA256 冲突 | **`PR-M89-01`**（全仓许可证错标止血 + SHA256 对账 + `decontam_simhash.lock.json`）<br>**`PR-M89-02`**（FGPP Track B Beauty GT + 修复 `97f` 错位 + `4k+1` 黄金包）<br>**`PR-M89-03`**（`AssetRegistry` 接线修复 + `Synapse-Bench` 10 外部资产镜像） | [PLAN-M89](../plans/PLAN-M89-DATASETS-ASSETS-AND-LICENSE-CLOSURE.md) | `ubuntu24` + Mirror/Fulgur |
| `PR-M89-02` | 缺 `--verify`、缺 `orbit_video` 渲染代码、假 `simhash64`、真人肖像授权未定界 | **`PR-M89-04`**（`ReconBench` 60f 轨道视频 + `Domain Recon` 4 域拉取与最小实样）<br>**`PR-M89-05`**（`FaceTexBench-v2` 真实 `simhash64` + Track B 路径/授权分层 + `--verify`） | [PLAN-M89](../plans/PLAN-M89-DATASETS-ASSETS-AND-LICENSE-CLOSURE.md) | `ubuntu24` + Drive |
| `PR-M89-03` | `D01` 误判、6 语料合塞一卡、无 `<=15 MiB` Tier-Git 约束 | **`PR-M89-06`**（`MotionBench` 21 视频 SHA-256 + `Jev`/`QuadMesh`/`DPO`/`Couture`/`OmniMorph` 最小实样包） | [PLAN-M89](../plans/PLAN-M89-DATASETS-ASSETS-AND-LICENSE-CLOSURE.md) | `ubuntu24` + Drive |
| `PR-M90-01` | 14/16/22 口径分裂、100× 量纲差、错链 `recon_runner.py`、隐藏 `spatial_memory` 崩溃、`_try_load_exr_sequence` 不读 EXR | **`PR-M90-01`**（指标 SSOT + 100× 量纲桥 + 真 EXR 读取 + 修复 `spatial_memory` 崩溃）<br>**`PR-M90-02`**（`_bench_bundle_eval`/`bench_runner`/`compare` 14+ 指标实算 + 防跳项假绿 + 真 VGG/DINOv2/R3D-18） | [PLAN-M90](../plans/PLAN-M90-EVAL-METRICS-AND-BASELINES-CLOSURE.md) | `ubuntu24` |
| `PR-M90-02` | 重复造 `OmniMorph` 执行器、`Justfile` 断链、漏 2 套 `justfile` 入口、6 基准过载 | **`PR-M90-03`**（`Recon-E2E` + `FaceTexBench` Track B + `Domain Recon` 去程序化自测）<br>**`PR-M90-04`**（`OmniMorph` 接线 PR #413 `LiveForgeKitMcpExecutor` + `Couture-Bench` + `justfile` 9 套件）<br>**`PR-M90-05`**（`leaderboard.json` 双区演进兼容 `test_m51_governance` + `NEG-M90-01..06` 反作弊套件） | [PLAN-M90](../plans/PLAN-M90-EVAL-METRICS-AND-BASELINES-CLOSURE.md) | `ubuntu24` |
| `PR-M90-03` | 依赖真实 GPU 窗口，需与代码改动解耦 | **`PR-M90-06`**（Colab L4/A100 固化 6 大真实非 Mock 行业基线榜单） | [PLAN-M90](../plans/PLAN-M90-EVAL-METRICS-AND-BASELINES-CLOSURE.md) | Colab GPU |
| `PR-M91-01` | 遗漏 `colab_runner.py` `e5`/`e6` 缺失、E7 假 DiT、静默 `"PASS"` | **`PR-M91-01`**（`run_cpu_verification.py` E1–E7 全覆盖真跑）<br>**`PR-M91-02`**（`colab_runner.py` & `run_gpu_smoke.py` E1–E7 实卡彻底去 Mock） | [PLAN-M91](../plans/PLAN-M91-VERIFICATION-PARITY-AND-SEAL.md) | `ubuntu24` + Colab GPU |
| `PR-M91-02` | 错链测试文件、未聚焦真 Parity & 旧适配器防火墙缺口 | **`PR-M91-03`**（离线库 vs HTTP `dervgen_serving` 实卡 Parity + 真 CUDA VRAM LRU 压测）<br>**`PR-M91-04`**（全域商用防火墙终审回归：补齐 `ProviderRouter` + 旧 RFC-0094 + 训练 SPDX） | [PLAN-M91](../plans/PLAN-M91-VERIFICATION-PARITY-AND-SEAL.md) | Colab GPU + `ubuntu24` |
| `PR-M91-03` | 需在双端全量实测后封板 | **`PR-M91-05`**（刷新 `ubuntu24` / Colab 报告、全文档/技能同步与 `M88–M91` 封板） | [PLAN-M91](../plans/PLAN-M91-VERIFICATION-PARITY-AND-SEAL.md) | `ubuntu24` + Colab GPU |

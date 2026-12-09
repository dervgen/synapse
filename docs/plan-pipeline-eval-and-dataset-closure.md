---
type: Implementation
title: "PLAN-M88-M91: Synapse 全链路工程闭环、评估基准补齐与数据集建设实施计划"
description: "针对 Synapse 全流程工程断点（Serving 合成替身、FGPP 透传丢弃、代理编码/奖励）、评估体系缺失与假绿门禁、以及本地/黄金数据集缺口的系统性整改实施计划（M88–M91）。"
tags: [synapse, plan, pipeline, evaluation, benchmark, dataset, serving, testing, m88, m89, m90, m91]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2027-06-09T00:00:00Z
related_repos: [synapse, aether, foundary, fulgur, caelum-core, all-overview]
---
# PLAN-M88-M91: Synapse 全链路工程闭环、评估基准补齐与数据集建设实施计划

> **上游基线**：[ARCHITECTURE.md](../ARCHITECTURE.md) · [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) · [WIRE_CONTRACTS.md](WIRE_CONTRACTS.md)
> **审计基准日期**：`2026-12-09`（基于 `ef5b1a0` 主干静态审查与实盘资产盘点）

---

## 1. 背景与目标界定

截至 `v7.2.0` (`ef5b1a0`)，`synapse` 的五层 DAG 架构（[import_dag_guard.py](../tools/import_dag_guard.py)）、CLI 接口树（[_app.py](../python/synapse/cli/_app.py)）、28 个 `JobBundleWorker` Stage 注册体系及 14 项 `Synapse-Bench` / `ReconBench` / `FaceTexBench` / `MotionBench` 指标框架已搭建完毕。

然而面向真实生产闭环的端到端审查找出三大结构性缺口：**外围契约完备，但关键主干链路、真实评测门禁与配套数据集仍大量依赖合成/代理/程序化替身**。本计划制定 **`M88–M91`** 四个里程碑（共 **12 个原子 PR**），实现从“框架骨架与程序化冒烟”向“真实模型推理、真实全指标门禁与真值数据集驱动”收敛。

---

## 2. 现状缺口审计基线（Verified Findings）

### 2.1 整体流程与工程链路断点

| 序号 | 断点环节 | 当前真实行为与问题 | 关联代码位置 |
| :---: | :--- | :--- | :--- |
| **G-P1** | **`dervgen_serving` GPU 侧车模型替身** | `SAM2Adapter._infer_torch` 调用 `neural_models.py` 的 5 层测试网 `SAM2SegNet`（`IS_SYNTHETIC_REFERENCE_MODULE = True`），并非真 `sam2.1`；`Wan4OpenAdapter`、`VdmUpscaler8kAdapter`、`DiffusionRendererAdapter`、`OpenDelightAdapter`、`GvhmrMotionAdapter`、`WhamCommercialAdapter` 即使加载 CAS 权重也仅做 `_project_primary_weight` 标量投影与正弦/渐变网格生成（运动适配器完全不读 `inputs`）；客户端 `FoundaryDiffusionRendererBackend` 直接抛 `BackendUnavailableError` | [adapters.py](../python/dervgen_serving/adapters.py#L256-L381)<br>[neural_models.py](../python/dervgen_serving/neural_models.py#L20-L55)<br>[studio_adapters.py](../python/dervgen_serving/studio_adapters.py#L1406-L1639)<br>[diffusion_renderer.py](../python/synapse/bridge/diffusion_renderer.py#L358-L411) |
| **G-P2** | **Video → 3D 丢失 FGPP 条件透传** | `handle_video_to_3d_invert` 与 `synapse recon invert-video` 已解析 `fgpp_conditioning`，但调用 `ReconPipeline.run(frames, skeleton_template=..., fps=...)` 时未把深度、法线、相机与掩码传入管线 | [recon.py](../python/synapse/pipeline/stages/recon.py#L50-L90)<br>[_recon.py](../python/synapse/cli/_recon.py#L54-L87) |
| **G-P3** | **风格提取与手术刀合成降级** | `style_extract_and_map` 忽略 `fgpp_dir`，仅用 PNG 调用 `extract_style_optical`；`surgical_composite` 忽略 `sam2_mask`/`caelum_aov`/`style_profile`，缺 `.npy` 掩码时退化为帧差阈值 `diff > 10.0`；`neural_video_generate` Stage 返回 `reanchor_requests: None`；`VaceAdapter` 默认 `backend=None` 且无内置实卡后端 | [core.py](../python/synapse/pipeline/stages/core.py#L221-L419)<br>[vace.py](../python/synapse/adapters/vace.py#L292-L305) |
| **G-P4** | **多域重建 / 高定 / `video-to-asset` / 质检修复断点** | `domain_recon_run` 强行生成程序化夹具且 `generator_fn=None` 不触发模型；`couture-synth` 始终使用 `_PART_TEMPLATES` 与探测粗糙度网格，未发起实模型推理；`video-to-asset` 在 Stage 1 过滤丢弃 `cloud_http` 路由且向 `dinov2_torch` 喂入随机噪声，无网关则跳过 Stage 2–4；`asset_inspect_3d` 缺 URL 时用 Mock，`inspect_refine` 未注入 `auto_fix_fn` 遇缺陷必退码 `50` | [recon.py](../python/synapse/pipeline/stages/recon.py#L644-L662)<br>[orchestrator.py](../python/synapse/recon/domains/orchestrator.py#L81-L83)<br>[synth.py](../python/synapse/couture/synth.py#L402-L444)<br>[_video_to_asset.py](../python/synapse/cli/_video_to_asset.py#L208-L726)<br>[inspect.py](../python/synapse/pipeline/stages/inspect.py#L37-L94) |
| **G-P5** | **LoRA 预编码 / RL 奖励代理与编排孤岛** | `lora_preencode` 硬编码测试编码器 `LinearProjectionEncoder` / `LinearProjectionTextEncoder`；`rl_local_dpo_construct` 默认 `procedural_artifact`（32×32）；`rl_flow_grpo_train` 默认使用 `_build_default_latent_candidate` 潜变量代理奖励；`couture`/`morph`/`video-to-asset` 尚未纳入 `JobBundleWorker` 主 Stage DAG | [training.py](../python/synapse/pipeline/stages/training.py#L63-L65)<br>[feature_store.py](../python/synapse/training/feature_store.py#L116-L200)<br>[rl.py](../python/synapse/pipeline/stages/rl.py#L78-L89)<br>[flow_grpo.py](../python/synapse/rl/flow_grpo.py#L86-L100) |

### 2.2 评估体系（Evaluation / Benchmark / Gate）缺口

| 序号 | 评估缺口 | 具体表现与风险 | 关联位置 |
| :---: | :--- | :--- | :--- |
| **G-E1** | **`Synapse-Bench` 4-Track 缺真实模型与指标断链** | 排行榜仅有 `mock_clean`（`0.349523`，`track2=0.0`）和 `mock_perturbed_baseline`；`_compute_metrics` 丢弃 `mesh`/`tier` 参数，未算 `fvd`、`chamfer_mm`、`f_score_1mm`、`uv_stretch`、`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct`、`albedo_delta_e00`、`flow_endpoint_error_px` 且 `watertight_pct` 与 `is_watertight` 命名不匹配 | [leaderboard.json](../data/baselines/synapse_bench_4track/leaderboard.json)<br>[compare.py](../python/synapse/bench/compare.py#L23-L58)<br>[_bench_bundle_eval.py](../python/synapse/pipeline/_bench_bundle_eval.py#L204-L444) |
| **G-E2** | **门禁“跳项假绿”与代理特征** | `aggregate_four_track_scores` 跳过空赛道，`evaluate_bundle` 仅对“已测到的键”校验门禁（漏项也可通过）；`perceptual.py` 与 `fvd` 默认采用统计代理（`backend="auto"`）；50 场景中 `vace_mode`/`sam2_vos`/`diffusion_renderer`/`spatial_memory` 条件未在端到端算分中被真实核算 | [compare.py](../python/synapse/bench/compare.py#L159-L174)<br>[_bench_bundle_eval.py](../python/synapse/pipeline/_bench_bundle_eval.py#L171-L178)<br>[perceptual.py](../python/synapse/metrics/perceptual.py#L1-L7) |
| **G-E3** | **E1–E7 报告陈旧与实卡 Mock** | `ubuntu24_cpu_verification_report.json` 缺 E6/E7 且 E5 记录 30 场景（实际已 50）；`run_cpu_verification.py` 跳过 `e6`、E5 仅数文件、E7 含合成报告/fallback；`colab_runner.py` 在 `real-gpu` 下 E1 不算保真度消融、E2/E3 回跑 CPU 函数、E4 用 `build_mock_dit_backbone(dim=64)`、E6 默认 48×48 正弦+球体+`python` 后端 | [ubuntu24_cpu_verification_report.json](../data/manifests/ubuntu24_cpu_verification_report.json)<br>[run_cpu_verification.py](../scripts/run_cpu_verification.py)<br>[colab_runner.py](../scripts/colab_runner.py) |
| **G-E4** | **下游 Bench“程序化自测”与空壳评测** | `run_e2e_eval`（Stage 1→5）仅汇总外部注入 JSON，不跑真实执行；`domain_recon_bench` 全程跑程序化球/柱/环；`FaceTexBench-v2` Track B `evaluate_track_b_real_capture` 无本地实拍读取路径，仍合成 `build_gt_facial_head` 并硬编码 `light_flip_de=1.5`；`MotionBench-v1` 基准只锚定 `gvhmr` 与 `A01` 单片段；`OmniMorph` 46 用例靠 `SimulatedForgeKitExecutor` 静态硬编码；`Couture` 缺独立基准与 `Justfile` 入口 | [recon_e2e_eval.py](../python/synapse/pipeline/recon_e2e_eval.py#L186-L226)<br>[domain_recon_bench.py](../python/synapse/bench/domain_recon_bench.py#L489-L509)<br>[face_tex_ablation.py](../python/synapse/bench/face_tex_ablation.py#L923-L1020)<br>[motion_bench baseline](../benchmarks/motion_bench/baseline_v1.json)<br>[morph/benchmarks.py](../python/synapse/morph/benchmarks.py#L259-L313)<br>[Justfile](../Justfile) |

### 2.3 数据集合（Datasets & Ground Truth）缺口

| 序号 | 数据集合 | 当前本地/清单实态 | 关联清单 |
| :---: | :--- | :--- | :--- |
| **G-D1** | **FGPP 黄金渲染集与轨道包** | `golden_dataset_manifest.json` 声明的 3 套数据集本地 `0/3` 存在（`data/golden_datasets/` 不存在），且 Track B 缺 Beauty GT；唯一本地未入库样本 `data/datasets/damaged_helmet_orbit_60f/manifest.json` 为 60 帧（违反 `T=4k+1`），`fgpp/` 仅 61 个 4 键 `.npz`，**0 `.exr` 文件** | [golden_dataset_manifest.json](../data/manifests/golden_dataset_manifest.json) |
| **G-D2** | **`Synapse-Bench` 10 外部场景资产** | `gso`（3）、`abo`（3）、`omniobject3d`（2）、`thingi10k`（2）共 10 个外部 ID 在 `data/benchmarks/` `0` 命中、`data/external/` 缺失且 `url`/`sha256` 为空，全部回退基本几何体 | [scenarios/](../python/synapse/bench/scenarios) |
| **G-D3** | **`ReconBench` / `Domain` / `FaceTex` / `Motion` 实资产** | `ReconBench-v1` 120 条声明路径本地 `0/120` 且 `orbit_video_relpath` 全为空；`Domain Recon` 4 套件（32 条）零真实视图/扫描/`.abc`/鞋楦；`FaceTexBench-v2` 28 资产清单 `0` 本地路径声明；`MotionBench-v1` 77 条声明路径本地 `0/77` 且所有 `video_sha256` 为空 | [recon_bench manifest](../benchmarks/recon_bench/manifest_v1.json)<br>[face_tex manifest](../benchmarks/face_tex_bench/manifest_v2.json)<br>[motion_bench manifest](../benchmarks/motion_bench/manifest_v1.json) |
| **G-D4** | **训练 / RL / 质检 / 变形 语料** | 本地与清单均无落盘样本用于：`LoRA` `.tar` 预编码分片、`Jev-Eval-Bench` / `Jev-3D-Defect-Corpus`、`Local-DPO` / `UI-Distillation`、`QuadMesh-Corpus`、`Couture` 分件集，以及 `OmniMorph`（使用虚构 `vault://` / `file:///fixtures/`） | [jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py)<br>[ui_causal_distillation.py](../python/synapse/training/ui_causal_distillation.py) |

---

## 3. 分阶段实施路线图（M88–M91 · Waves & Atomic PRs）

> 执行遵循生态 Git 契约：严禁直推 `main`，全部通过 `git worktree` → 原子 PR（每日单 Plan `<= 12 PR`）→ Tier-1 静态/单测全绿后 Squash Merge。跨仓模型 Repo 修正与百 GB 权重同步由模型刷新专项协同推进，本计划聚焦 **SDK/Serving 真实接线、数据集建设与评估门禁去假绿**。

### Milestone M88（Wave 1）：核心管线真实接线与 `dervgen_serving` 去替身

| PR 编号 | 核心交付与改造内容 | 涉及主要文件 | 验收标准 (DoD) |
| :--- | :--- | :--- | :--- |
| **`PR-M88-01`** | **打通 FGPP → Recon / Style / Surgical 全链路透传**：`video_to_3d_invert` 与 `cli/_recon.py` 将 FGPP 深度/法线/掩码/相机注入 `ReconPipeline.run`；`style_extract_and_map` 在 `fgpp_dir` 存在时调用 `extract_style_fgpp_intrinsic`；`surgical_composite` 消费 `sam2_mask`、`caelum_aov`、`style_profile` 并在缺失时严格按契约报错或执行显式策略；`neural_video_generate` 透传 `ConditionScheduler` 重锚点列表 | [stages/recon.py](../python/synapse/pipeline/stages/recon.py)<br>[cli/_recon.py](../python/synapse/cli/_recon.py)<br>[stages/core.py](../python/synapse/pipeline/stages/core.py) | 端到端测试证明传入非零 FGPP 深度/法线可改变 `ReconPipeline` 重建尺度与 `StyleProfile` 内参估计；`diff > 10.0` 帧差兜底逻辑不再静默覆盖 `sam2_mask` |
| **`PR-M88-02`** | **消除 `dervgen_serving` 与客户端桥接合成替身**：为 `SAM2Adapter` 增加真实 Meta `sam2` 推理后端（仅当 `allow_mock=True` 时退回 `SAM2SegNet`）；将 `studio_adapters.py` 中 RFC-0116 适配器由 `_project_primary_weight` 标量投影重构为对接真实扩散/逆渲染/动捕执行器或孤立 Worker（无真实引擎时 strictly fail-closed `503`，`inputs` 必须被实际校验与消费）；打通 `FoundaryDiffusionRendererBackend` HTTP 调用 | [dervgen_serving/adapters.py](../python/dervgen_serving/adapters.py)<br>[dervgen_serving/studio_adapters.py](../python/dervgen_serving/studio_adapters.py)<br>[diffusion_renderer.py](../python/synapse/bridge/diffusion_renderer.py) | `strict_real_3d` / 非 mock 模式下严禁调用 `SAM2SegNet` 或 `_project_primary_weight` 伪推理；空/损坏图像输入不再产生正弦/渐变有效输出；HTTP 联调测试全绿 |
| **`PR-M88-03`** | **补齐子管线可执行后端、训练真编码与 Stage 注册**：为 `lora_preencode` 注册基于 Wan VAE / T5 的真实特征编码器路由（测试模型仅限 `--mock-encoder`）；`rl_local_dpo_construct` 支持默认接入 `VaceAdapter` MV2V；`rl_flow_grpo_train` 支持绑定渲染/物理 Reward Oracle；打通 `couture-synth`（真服务模型输出，非仅 probe 网格）、`domain_recon_run`（传实输入 + `generator_fn`）、`video-to-asset`（保留 `cloud_http` 执行通道 + 真实 DINOv2 图像嵌入）与 `inspect_refine`（注入默认 `auto_fix_fn`），并将 `couture`/`morph`/`video-to-asset` 接入 `JobBundleWorker` Stages | [stages/training.py](../python/synapse/pipeline/stages/training.py)<br>[stages/rl.py](../python/synapse/pipeline/stages/rl.py)<br>[stages/inspect.py](../python/synapse/pipeline/stages/inspect.py)<br>[couture/synth.py](../python/synapse/couture/synth.py)<br>[_video_to_asset.py](../python/synapse/cli/_video_to_asset.py)<br>[stages/__init__.py](../python/synapse/pipeline/stages/__init__.py) | `import_dag_guard.py --check` 通过；`JobBundleWorker` 可单链执行 `couture`/`morph`/`v2a`；`inspect_refine` 遇自动修复缺陷时能实际触发网格重拓扑并产出对比增量 |

### Milestone M89（Wave 2）：多模态黄金数据集与基准真值补齐

| PR 编号 | 核心交付与改造内容 | 涉及主要文件 / 资产目录 | 验收标准 (DoD) |
| :--- | :--- | :--- | :--- |
| **`PR-M89-01`** | **FGPP 黄金最小包 & `Synapse-Bench` 10 外部资产落盘与脚本化 staging**：补齐/重建合法 `4k+1` 帧（17f/49f）含完整 15 通道 `34 B/px` OpenEXR + Beauty GT 的黄金测试集（升级 `damaged_helmet_orbit` 为 `49f`/`17f` 真 EXR，为 `golden_dataset_manifest.json` 增补 Track-A 渲染 GT 对）；补全 `Synapse-Bench` 10 个外部场景（`GSO`/`ABO`/`OmniObject3D`/`Thingi10K`）的免审批/Permissive 源 URL 与 SHA-256，并在 CI/Colab 缓存脚手架 `prepare_benchmark_assets.py` 实现一键检验落盘 | [golden_dataset_manifest.json](../data/manifests/golden_dataset_manifest.json)<br>[prepare_datasets.py](../scripts/prepare_datasets.py)<br>[prepare_benchmark_assets.py](../scripts/prepare_benchmark_assets.py)<br>[bench/scenarios/](../python/synapse/bench/scenarios) | 本地验证脚本确认 15 通道 EXR 精确解码、Track A/B Beauty GT 齐全，且 `strict_external=True` 下 10 个外部场景 `0` 回退至 `fallback_procedural` |
| **`PR-M89-02`** | **3D 重建与人脸贴图实景数据包建设**：为 `ReconBench-v1` 24 资产补全多视角/轨道视频 (`orbit_video_relpath` + SHA-256) 与 Drive 校验清单；为 `Domain Recon` 四域（Hair `.abc` 曲线、Apparel 悬垂、Footwear 鞋楦、Jewelry 微距）构建可分发的最小开源样品套包及拉取脚本；升级 `FaceTexBench-v2` `manifest_v2.json` 结构，登记 Track B 8 例实拍配对照片与 Holdout 视频相对路径及哈希 | [benchmarks/recon_bench/](../benchmarks/recon_bench/manifest_v1.json)<br>[domains/](../benchmarks/recon_bench/domains/recipes_domains_v1.yaml)<br>[face_tex manifest](../benchmarks/face_tex_bench/manifest_v2.json)<br>[fetch_recon_bench_assets.py](../scripts/fetch_recon_bench_assets.py)<br>[fetch_face_tex_bench_assets.py](../scripts/fetch_face_tex_bench_assets.py) | `ReconBench`、`Domain Recon` 与 `FaceTexBench-v2` 数据 staging 脚本通过 `--verify` 完整性校验；Track B 可离线/Drive 加载真实拍摄多图而非合成网格 |
| **`PR-M89-03`** | **动捕、RL/LoRA、缺陷标注、四边面与 Morph 语料补齐**：补全 `MotionBench-v1` 全 22 片段 `video_sha256`、`D01` 视频、Google Flow 生成槽位，严格隔离非商用与商用训练池；生成/沉淀开源许可安全的样例数据集：`Jev-3D-Defect-Corpus`（带人工/几何标签的多视角错误图集）、`QuadMesh-Corpus`（标准化四边面样例）、`Local-DPO` 成对修复与 `UI-Distillation` 轨迹样例、`Couture` 分件评估样例，并将 `morph/benchmarks.py` 的虚构 `vault://`/`file:///fixtures/` 替换为实际可加载样例包 | [motion_bench manifest](../benchmarks/motion_bench/manifest_v1.json)<br>[jev_defect_factory.py](../python/synapse/training/jev_defect_factory.py)<br>[quad_corpus_ingestor.py](../python/synapse/training/quad_corpus_ingestor.py)<br>[morph/benchmarks.py](../python/synapse/morph/benchmarks.py) | 所有数据加载器在对应 `--data-dir` 下 `0` 报错完成抽样读取；许可证审计保证非商用语料绝不流入商业训练分片 |

### Milestone M90（Wave 3）：评估指标修复、去“程序化自测”与真实基线重建

| PR 编号 | 核心交付与改造内容 | 涉及主要文件 | 验收标准 (DoD) |
| :--- | :--- | :--- | :--- |
| **`PR-M90-01`** | **打通 `Synapse-Bench` 14 项全量指标与严格门禁**：修复 `_bench_bundle_eval.py` `_compute_metrics` 丢弃 `mesh`/`tier` 的缺陷，接入并实算 `chamfer_mm`、`f_score_1mm`、`uv_stretch`、`fvd`、`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct`、`albedo_delta_e00`、`flow_endpoint_error_px`，统一 `is_watertight` 键名；重构 `compare.py` 与 `evaluate_bundle`，取消对空赛道/未测指标的宽容跳过，新增 `coverage_ratio` 与强制必测列表 fail-closed；接线场景级 `vace_mode`/`sam2_vos`/`diffusion_renderer`/`spatial_memory` 条件与真实 VGG/DINOv2/I3D 特征模式 | [_bench_bundle_eval.py](../python/synapse/pipeline/_bench_bundle_eval.py)<br>[bench/compare.py](../python/synapse/bench/compare.py)<br>[metrics/profiles.py](../python/synapse/metrics/profiles.py)<br>[bench/recon_runner.py](../python/synapse/bench/recon_runner.py) | `Synapse-Bench` 报告覆盖 4 条赛道全部 14 项指标；故意遗漏任意必测指标时门禁必须判 `FAIL`（零“跳项假绿”） |
| **`PR-M90-02`** | **消除下游基准“程序化自产自测”并统一评测 CLI/Just 入口**：重造 `recon_e2e_eval.py` 使其真正编排执行 Stage 1–5 并采样算分；更新 `evaluate_track_b_real_capture` 强制从 `--data-dir` 读入实拍数据并移除 `light_flip_de = 1.5` 硬编码；接通 `domain_recon_bench` 的真实生成/重建后端路径；为 `morph/benchmarks.py` 新增实网格驱动执行器（保留 `SimulatedForgeKitExecutor` 仅作单元测试）；建立 `benchmarks/couture_bench/` 与 `G-CHS-01..06` 批量评估器；在 `Justfile` 补充 `synapse-bench-*`、`domain-recon-bench-*`、`jev-eval-bench-*`、`recon-e2e-eval` 命令 | [recon_e2e_eval.py](../python/synapse/pipeline/recon_e2e_eval.py)<br>[face_tex_ablation.py](../python/synapse/bench/face_tex_ablation.py)<br>[domain_recon_bench.py](../python/synapse/bench/domain_recon_bench.py)<br>[morph/benchmarks.py](../python/synapse/morph/benchmarks.py)<br>[Justfile](../Justfile) | `FaceTexBench-v2` Track B 在缺失实拍数据 + 严格模式下退码 `20`；`just --list` 覆盖所有 8 大评测套件且无静态模拟数值替代实算 |
| **`PR-M90-03`** | **重跑并固化非 Mock 行业基线排行榜**：在 GPU 节点使用真实 `Wan2.1` + `VACE` + 至少 1 个云端适配器跑通 `Synapse-Bench` 50 场景（含真实特征 LPIPS/DINOv2/FVD），刷新 `data/baselines/synapse_bench_4track/leaderboard.json`；扩展 `MotionBench-v1` `baseline_v1.json` 覆盖全 22 片段及 `wham_comm`/`gvhmr` 多后端；为 `ReconBench-v1`、`FaceTexBench-v2` Track B、`Jev-Eval-Bench` 与 `Couture` 固化真实 GPU 基线 JSON | [leaderboard.json](../data/baselines/synapse_bench_4track/leaderboard.json)<br>[motion_bench baseline](../benchmarks/motion_bench/baseline_v1.json)<br>[recon_bench baseline](../benchmarks/recon_bench/baseline_v1.json)<br>[face_tex baseline_v2](../benchmarks/face_tex_bench/baseline_v2.json) | 所有核心排行榜文件中存在真实模型非 Mock 基线记录与可复现运行时间戳、Git SHA 及覆盖率字段 |

### Milestone M91（Wave 4）：E1–E7 全真验证、Serving Parity 门禁与收口

| PR 编号 | 核心交付与改造内容 | 涉及主要文件 | 验收标准 (DoD) |
| :--- | :--- | :--- | :--- |
| **`PR-M91-01`** | **升级 E1–E7 CPU 与 Colab GPU 实卡验证脚手架**：修复 `run_cpu_verification.py` 漏测 `e6`、E5 只数文件与 E7 走 fallback 的缺陷；彻底重写 `colab_runner.py` 实卡模式：E1 执行 A/B/C/D 四组真实条件生成并计算定量指标对比，E2/E3 走真实 GPU 推理与 201 帧长滑窗调度，E4 使用真 Wan DiT 与真编码分片训练 >10 步并验证 Loss 下降，E6 使用真实轨道图像与原生 `@aether//geo` 后端 | [run_cpu_verification.py](../scripts/run_cpu_verification.py)<br>[colab_runner.py](../scripts/colab_runner.py)<br>[run_gpu_smoke.py](../scripts/run_gpu_smoke.py) | `run_cpu_verification.py --exp all` 全覆盖 E1–E7 及 50 场景；Colab 实卡运行产物中禁止出现 `build_mock_dit_backbone` 或 48×48 正弦替代帧 |
| **`PR-M91-02`** | **建立 `dervgen_serving` 实卡 Parity & 许可证隔离自动化门禁**：增加离线/Serving 一致性测试（校验本地库推理与 HTTP 侧车在 `SAM2`/`TRELLIS.2`/`DiffusionRenderer`/`GVHMR` 上精度误差在容限内），并验证商业合规防火墙 (`commercial_only=True`) 与 15 分钟 HITL 熔断机制端到端生效 | [tests/](../tests/test_profiles_doc_sync.py)<br>[provider_router.py](../python/synapse/orchestration/provider_router.py) | Serving Parity 测试与商用防火墙回归门禁全绿，单卡 VRAM LRU 驱逐压测无 OOM/泄漏 |
| **`PR-M91-03`** | **全量验证报告刷新与 `M88–M91` 封板收口**：在 `ubuntu24`（CPU + `@aether//geo`）与 Colab GPU（L4/A100）完成全量测试、基准回归，刷新 `data/manifests/ubuntu24_cpu_verification_report.json`（完整记录 E1–E7 与 50 场景）；同步更新 `ARCHITECTURE.md`、`IMPLEMENTATION_PLAN.md`、`docs/index.md`、`docs/plans-and-audits-index.md` 与技能文档 | [ubuntu24_cpu_verification_report.json](../data/manifests/ubuntu24_cpu_verification_report.json)<br>[ARCHITECTURE.md](../ARCHITECTURE.md)<br>[IMPLEMENTATION_PLAN.md](../docs/IMPLEMENTATION_PLAN.md) | `just py-lint`、`mypy --strict`、`just py-test`、`import_dag_guard.py --check`、`wire_guard.py --check`、`check_doc_links.py` 全部零错误通过 |

---

## 4. 关键红线与反作弊约束（Verification Invariants）

1. **禁止无真值“自我对表”（`R-GOV-03`）**：`FaceTexBench` Track B、`Domain Recon`、`OmniMorph` 46-case 与 `E2E-ReconRig` 在严格评测模式下不得回退至自身程序化网格生成器充当真值。
2. **禁止隐式跳过未测指标与赛道**：`Synapse-Bench` 4-Track 汇总与 `evaluate_bundle` 门禁必须显式校验必测指标完整性，缺失必须标红失败，禁止按“已测均值”拉高总分。
3. **测试模型与生产服务严格物理隔离**：`dervgen_serving` 中轻量 `neural_models.py`（`IS_SYNTHETIC_REFERENCE_MODULE = True`）、`LinearProjectionEncoder`、`MockJevTransport` 仅允许在显式测试标志（`allow_mock=True` / `--mock-backbone`）下触发，生产默认路径一律 Fail-Closed。
4. **商用许可证物理隔离**：开源学术动捕（`Mixamo`/`LAFAN1`/`SFU`）及非商用权重（`DiffusionRenderer`/`GVHMR`/`Hunyuan3D-Part`/`HairStep`）严禁进入 `commercial_only=True` 的训练分片与默认商业路由池。

---

## 5. 本计划总验收完成定义（Overall DoD）

- [ ] **全流程零断链**：FGPP → 视频生成/编辑 → 手术刀合成 → Video-to-3D → 重拓扑/质检/精修 → LoRA/RL 飞轮，全主干在真实权重/数据集下无静默丢弃输入或必抛 `50` 桩。
- [ ] **评估体系无假绿**：`Synapse-Bench`（50 场景 × 4 赛道 14 指标）、`ReconBench-v1`、`Domain Recon`、`FaceTexBench-v2`、`MotionBench-v1`、`E2E-ReconRig`、`Jev-Eval-Bench`、`Couture` 与 `OmniMorph` 均通过 `Justfile` 一键可复现运行，且均具备非 Mock 基线榜单。
- [ ] **数据集合齐备且可复现**：`4k+1` 帧 15 通道 EXR 黄金最小集、`Synapse-Bench` 10 个外部资产、`ReconBench` 轨道视频、四域实样、Track B 实拍脸部数据集、`MotionBench` 全 SHA-256 片段与训练/质检语料均可通过仓库脚本确定性拉取与校验。
- [ ] **静态与回归门禁全绿**：`just py-lint`、`mypy --strict`、`just py-test`、`tools/import_dag_guard.py --check`、`tools/wire_guard.py --check`、`scripts/check_doc_links.py` 均 100% 通过。

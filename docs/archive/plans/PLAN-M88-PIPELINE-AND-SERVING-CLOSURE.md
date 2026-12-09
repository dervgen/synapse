---
type: Implementation
title: "PLAN-M88: 核心管线真实接线、dervgen_serving 去替身与 DAG 闭环实施子计划 (PR-M88-01 ~ PR-M88-07)"
description: "承接 PLAN-M88-M91 v2.0 与 PR #414 深度评审决议，将 M88 拆解为 Waves W69–W70 共 7 个可独立评审与合入的原子 PR（PR-M88-01 ~ PR-M88-07），彻底打通 FGPP 透传、Core 阶段与 VaceAdapter、dervgen_serving 36 个适配器去替身、FoundaryDiffusionRenderer 4D 契约、子管线真推理、video-to-asset 下沉破环与 LoRA/RL 真编码器。"
tags: [synapse, plan, pipeline, serving, fgpp, recon, lora, rl, m88]
status: completed
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2027-06-09T00:00:00Z
related_repos: [synapse, foundary, aether]
sources:
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91 Master Umbrella Plan (v2.0)"
  - resource: "REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md"
    title: "PR #414 深度源码复核与架构改善报告"
---
# PLAN-M88: 核心管线真实接线、`dervgen_serving` 去替身与 DAG 闭环实施子计划

- **所属总计划**: [PLAN-M88-M91 (v2.0)](../../plan-pipeline-eval-and-dataset-closure.md) · **评审依据**: [REVIEW-PR414](../../REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md)
- **执行波次**: **Wave W69 (`PR-M88-01 ~ 04`) + Wave W70 (`PR-M88-05 ~ 07`)** · 共 **7 张原子 PR**（单 PR `350~580 LOC`，全量可在 `ubuntu24` 纯 CPU + `@aether//geo` 闭环验证）
- **协同边界**: 遵循 `ADR-M88-08`，修改 [studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py) 时保留 `FACE_TEX_ADAPTER_CLASSES` 扩展槽兼容 [PLAN-GNM-HEAD-INTEGRATION.md](PLAN-GNM-HEAD-INTEGRATION.md) (`PR-GNM02`)。

> [!IMPORTANT]
> **执行铁律**：严禁直推 `main`，每张卡在独立 `git worktree` 中开发；Commit/PR 标题采用 `<type>(<scope>): <desc> [PLAN-M88 PR-M88-0x] [<model-tag>]`，合入前必须通过 `just py-lint`、`mypy --strict`、`just py-test`、`python3 tools/import_dag_guard.py --check`、`python3 tools/wire_guard.py --check --require-aether` 与 `python3 scripts/check_doc_links.py`。

---

## 1. 依赖拓扑与并行排程 (Waves W69–W70)

```mermaid
flowchart LR
    classDef w69 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef w70 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff

    subgraph W69 ["Wave W69: 主干条件透传与 Serving 去替身 (4路正交并行)"]
        M88_01["PR-M88-01<br/>FGPP目录加载 + ReconPipeline<br/>深度/法线/掩码/相机全透传"]:::w69
        M88_02["PR-M88-02<br/>Core阶段真接线 + wan重锚点<br/>+ VaceAdapter实卡后端"]:::w69
        M88_03["PR-M88-03<br/>dervgen_serving/adapters.py<br/>17适配器去替身与weights_ready"]:::w69
        M88_04["PR-M88-04<br/>studio_adapters去伪投影<br/>+ DiffusionRenderer 4D契约"]:::w69
    end

    subgraph W70 ["Wave W70: 子管线真推理、破环注册与训练/RL真核 (3路并行)"]
        M88_05["PR-M88-05<br/>couture/domain/inspect真推理<br/>与默认auto_fix_fn"]:::w70
        M88_06["PR-M88-06<br/>video-to-asset下沉破环<br/>+ cloud_http/DINOv2 + 3新Stage"]:::w70
        M88_07["PR-M88-07<br/>Wan VAE/T5 + local_dpo VACE<br/>+ flow_grpo 5D Oracle + 许可守卫"]:::w70
    end

    M88_03 & M88_04 --> M88_05
    M88_03 & M88_04 --> M88_06
    M88_02 --> M88_07
```

| PR 编号 | 波次 | 建议分支名 | 前置依赖 | 预估规模 | 核心文件范围 | 必过门禁 | 落地状态 |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :---: |
| **`PR-M88-01`** | W69 | `fix/m88-01-fgpp-recon-passthrough` | `main` | ~420 行 | `stages/recon.py`, `cli/_recon.py`, `recon/pipeline.py`, `recon/multiview.py` | `NEG-M88-01` | ✅ `#425` |
| **`PR-M88-02`** | W69 | `fix/m88-02-core-stages-wan-vace` | `main` | ~520 行 | `stages/core.py`, `adapters/wan.py`, `adapters/vace.py`, `stages/_core_io.py` | `NEG-M88-02` | ✅ `#422` |
| **`PR-M88-03`** | W69 | `fix/m88-03-serving-adapters-deproxy` | `main` | ~560 行 | `dervgen_serving/adapters.py`, `dervgen_serving/neural_models.py`, `dervgen_serving/server.py` | `NEG-M88-03` | ✅ `#421` |
| **`PR-M88-04`** | W69 | `fix/m88-04-studio-adapters-and-dr-4d` | `main` | ~580 行 | `dervgen_serving/studio_adapters.py`, `synapse/bridge/diffusion_renderer.py`, `dervgen_serving/schemas.py` | `NEG-M88-04` | ✅ `#424` |
| **`PR-M88-05`** | W70 | `fix/m88-05-subpipelines-real-exec` | `M88-03, 04` | ~540 行 | `couture/synth.py`, `recon/domains/orchestrator.py`, `stages/recon.py`, `cli/_recon.py`, `stages/inspect.py`, `cli/_inspect.py`, `inspect/auto_fix.py` | `NEG-M88-05` | ✅ `#431` |
| **`PR-M88-06`** | W70 | `feat/m88-06-v2a-decouple-and-stages` | `M88-03, 04` | ~560 行 | `pipeline/video_to_asset.py`, `cli/_video_to_asset.py`, `pipeline/stages/workflow.py`, `pipeline/stages/__init__.py`, `pipeline/manifest.py` | `import_dag_guard` + `NEG-M88-06` | ✅ `#428` |
| **`PR-M88-07`** | W70 | `feat/m88-07-training-rl-real-encoders` | `M88-02` | ~580 行 | `training/feature_store.py`, `training/_license_guard.py`, `stages/training.py`, `cli/_lora.py`, `training/local_dpo.py`, `rl/flow_grpo.py`, `stages/rl.py`, `cli/_rl.py` | `NEG-M88-07` | ✅ `#432` |

---

## 2. 逐张原子 PR 详细规格

### `PR-M88-01`: 修复 FGPP 目录加载并打通 `ReconPipeline` 深度/法线/掩码/相机全链透传
- **根治缺陷**：`R414-P0-03`（单 `.exr` 传 `import_fgpp()` 必抛异常被吞、`ReconPipeline.run` 无 `normals`、`depths` 忽略 `masks`、`cameras` 被覆盖、`stages/recon.py` 重复 delighting）。
- **核心改动**：
  1. [stages/recon.py](../../../python/synapse/pipeline/stages/recon.py#L50-L140) & [cli/_recon.py](../../../python/synapse/cli/_recon.py#L54-L90) & [cli/_recon.py](../../../python/synapse/cli/_recon.py#L261-L268)：
     - 废除逐 `.exr` 循环调 `import_fgpp(exr_file)`，改为对目录整体调用 `import_fgpp(fgpp_dir, lazy=False)`；若指定了 `fgpp_dir` 但缺少 `metadata.json` 或 EXR 损坏，**Fail-Closed 抛 `ContractValidationError(10)` / `AssetNotFoundError(20)`**，禁止 `except Exception` 静默回空 `{}`；
     - 将 `FGPPFrame.camera`（`CameraParams`）通过新增辅助函数 `fgpp_camera_to_extrinsics()` 转换为 `CameraExtrinsics`，连同 `depths`、`normals`、`masks`（由非零 `cryptomatte_id` 导出）完整传入 `ReconPipeline.run(...)`；
     - 删除 `stages/recon.py:132-137` 的重复 `delight_multiview_albedo` 调用，直接复用 `result.delight`（无时再按需计算）。
  2. [recon/pipeline.py](../../../python/synapse/recon/pipeline.py#L77-L175) & [recon/multiview.py](../../../python/synapse/recon/multiview.py#L271-L320)：
     - 为 `ReconPipeline.run(...)` 与 `MultiViewInitializer.reconstruct(...)` 新增可选参数 `normals: np.ndarray | None = None`；
     - 当外部传入 `cameras` 时，跳过退化的单目 `solve_camera_trajectory` 覆盖，将注入的精确相机位姿直接保留为 `result.camera_trajectory`；
     - 在 `_reconstruct_tsdf(frames, cameras, depths, masks=None, normals=None)` 中：(a) 用 `masks` 过滤背景深度零污染前景体素；(b) 用 `normals` 约束 TSDF 符号一致性与表面梯度定向，并在 Step 5 `delight` 中将 FGPP 法线传给球谐去光照。
- **验收标准 (DoD & `NEG-M88-01`)**：
  - 正向：端到端测试传入 15 通道 FGPP 目录，断言：(1) 注入 `depth × 2.0` 时重建网格尺度显著随深度变化；(2) 注入前景 `masks` 时背景杂波被掩码剔除；(3) 注入 `normals` 时球谐去光照与网格法向一致率提升；(4) 返回的 `camera_trajectory` 精确等于注入的 FGPP 相机；
  - 负向 `NEG-M88-01`：传入损坏/无 `metadata.json` 的 `fgpp_dir` 必须返回退出码 `10`/`20`，严禁静默退化为空字典返回 `0`。
- **验证命令**：`uv run pytest tests/test_recon.py tests/test_recon_multiview.py tests/test_recon_invert_cli.py tests/test_pipeline_stage_adapters.py -v`

### `PR-M88-02`: `core` 阶段真接线、`WanAdapter` 重锚点透传与 `VaceAdapter` 实卡后端
- **根治缺陷**：G-P3（`style_extract_and_map` 忽略 `fgpp_dir`、`surgical_composite` 忽略 `sam2_mask`/`caelum_aov`/`style_profile`、`neural_video_generate` 丢弃 `reanchor_requests`、`VaceAdapter` 无真实后端）。
- **核心改动**：
  1. [stages/core.py](../../../python/synapse/pipeline/stages/core.py#L79-L432)：
     - `handle_style_extract_and_map`：当 `fgpp_dir` 存在时调用 `import_fgpp(fgpp_dir)` + `extract_style_fgpp_intrinsic(frames_srgb, fgpp_seq)`；若仅给 `fgpp_dir` 无 `frames_dir`，通过 `direct_radiance` 色调映射导出 sRGB 或在 `strict=True` 下抛 `20`；
     - `handle_surgical_composite`：显式读取 `sam2_mask`、`fgpp_dir`（提取 `cryptomatte_id` 与 `motion_vectors`）、`caelum_aov` 与 `style_profile`；经 `generate_surgical_mask_sequence` 构建真手术刀掩码；当 `caelum_aov` 存在时串联 `composite_optical_increments`；当 `style_profile` 存在时做 ACEScg 曝光/色温对齐；仅当 `params.get("allow_frame_diff_fallback") is True` 时允许 `diff > 10.0` 兜底，默认缺失掩码抛 `20`；
     - `handle_neural_video_generate`：按 `manifest.params` 构造真实后端（`DiffusersWanBackend` / `FoundaryHttpTransport` / `FoundaryVaceBackend`，仅显式 `adapter="mock"` 走 `MockVideoAdapter`），并将 `result.metadata.get("reanchor_requests")` 写入输出 JSON。
  2. [adapters/wan.py](../../../python/synapse/adapters/wan.py#L998-L1097)：收集所有因果滑窗产生的 `sw.reanchor_requests` 序列化写入 `VideoResult.metadata["reanchor_requests"]`。
  3. [adapters/vace.py](../../../python/synapse/adapters/vace.py#L145-L310)：新增真实后端实现 `FoundaryVaceBackend(VaceBackendTransport)`（经 HTTP 对接 `dervgen_serving` `/v1/wan4_open` 或 `/v1/vace`，复用 `http_security` 防 SSRF）与可选本地 `DiffusersVaceBackend`（懒加载 `diffusers`，缺权重 Fail-Closed 抛 `30`），彻底结束 `VaceAdapter` 仅有 `MockVaceBackend` 的孤儿状态。
- **验收标准 (DoD & `NEG-M88-02`)**：
  - `style_extract_and_map` 传入 `fgpp_dir` 时结果与光学模式有可验证差异；`surgical_composite` 消费 `sam2_mask` + `caelum_aov` 后 `diff > 10.0` 不再静默覆盖；`WanAdapter` 97 帧含切镜时 `reanchor_requests` 非空透传；`FoundaryVaceBackend` 经本地测试 HTTP Server 端到端跑通 `r2v/v2v/mv2v` 且断连抛 `30`。
- **验证命令**：`uv run pytest tests/test_bundle_worker.py tests/test_pipeline_stage_adapters.py tests/test_wan_adapter.py tests/test_vace_adapter.py -v`

### `PR-M88-03`: `dervgen_serving/adapters.py` 全量 17 适配器去替身、修 `weights_ready()` 与安全/合规加固
- **根治缺陷**：`R414-P0-04`（12 旧适配器调 `neural_models.py`、`trellis` 无 `strict_real_3d`、PR #410/#413 3 个硬桩/伪装适配器、4 个适配器未覆写 `weights_ready()` 死代码、`FaceLandmarkBa` 路径穿越与旧 RFC-0094 缺商业防火墙）。
- **核心改动**：
  1. [dervgen_serving/adapters.py](../../../python/dervgen_serving/adapters.py) & [dervgen_serving/server.py](../../../python/dervgen_serving/server.py)：
     - 统一在 `BaseServingAdapter` 引入 `runtime_ready() -> bool`（默认回退 `weights_ready()`，允许外部 Worker / 权重目录 / 原生包适配器覆写），彻底修复 `GvhmrAdapter`、`MotionExtractAdapter`、`CoutureSynthAdapter`、`FaceLandmarkBaAdapter` 永远被基类 `_find_weight_file()` 拦死的死代码 Bug；
     - `SAM2Adapter` 优先调用真实 Meta `sam2`（`sam2.build_sam.build_sam2` + `SAM2ImagePredictor`/`SAM2VideoPredictor`），所有 12 个依赖 `neural_models.build_adapter_module()` 的旧适配器在 `allow_mock=False`（生产默认）下若无真实上游库或隔离 Worker 一律 **Fail-Closed 抛 `ServiceWeightsUnavailableError`（HTTP 503）**，严禁静默落回 `SAM2SegNet` 等测试网；返回载荷在 mock 模式下强制带 `"is_mock": True`；
     - `TrellisAdapter` 纳入 `strict_real_3d` 校验体系；
     - 修复 `Dinov2EmbedAdapter` 与 `ArcfaceR100Adapter`：实装真实本地权重前向（复用 `DonorProbeRouter` DINOv2 ViT-B/14 加载器与 InsightFace/ONNX ArcFace-R100 加载器），仅当权重缺失时抛 `ServiceWeightsUnavailableError`（不再无条件抛错）；
     - 修复 `CoutureSynthAdapter`：真实调用已加载部件生成与材质微表面推理执行器，禁止在未加载真实模型时标注 `"weights_loaded": True`；
     - 修复 `FaceLandmarkBaAdapter._infer_torch`：对 `image_uri` 强制调用 `_resolve_safe_image_path` 阻断路径穿越；
     - 为旧 RFC-0094 非商用适配器（`gvhmr`, `smirk`, `hamer`, `decloth`）补充 `commercial_allowed = False` 与 `assert_commercial_policy()`，确保 `ServingEngine(commercial_only=True)` 返回 HTTP 403；同时在 `ServingEngine.list_models()` 中完整列出所有已注册适配器。
- **验收标准 (DoD & `NEG-M88-03`)**：
  - 非 mock 模式下，调用 `sam2`/`trellis`/`gvhmr`/`dinov2_embed`/`arcface_r100` 缺真上游库时 100% 返回 HTTP 503 且绝不调用 `neural_models.py`；配置 `DERVGEN_RECON_WORKER_GVHMR` 时无需在 CAS 放假权重即可进入 worker 路径；`FaceLandmarkBaAdapter` 拒收 `../../etc/passwd` 返回 HTTP 400；`ServingEngine(commercial_only=True)` 拦截 `/v1/gvhmr`、`/v1/smirk` 返回 HTTP 403。
- **验证命令**：`uv run pytest tests/test_dervgen_serving.py tests/test_dervgen_serving_rfc0094.py tests/test_m74_wave2_vram_strict_and_trainers.py -v`

### `PR-M88-04`: `studio_adapters.py` 消除 `_project_primary_weight` 伪前向并打通 `FoundaryDiffusionRenderer` 4D 契约
- **根治缺陷**：`R414-P0-04`（6 个 RFC 0116 适配器伪前向与旁路 `strict_real_3d`、`FluxConceptAdapter` 吐 60 顶点圆柱、`FACE_TEX`/`dust3r`/`instantmesh` 原生调用必崩、`FoundaryDiffusionRendererBackend` 永远抛 `30` 且契约失配）。
- **核心改动**：
  1. [dervgen_serving/studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py) & [dervgen_serving/schemas.py](../../../python/dervgen_serving/schemas.py)：
     - `Rfc0116ServingAdapter._infer_with_weights` 恢复尊重 `self._is_strict_real_3d(params)`（默认 `True`），**严禁默认执行 `_project_primary_weight` 标量投影与正弦/渐变网格生成**；仅当显式 `allow_mock=True` 时允许走合成参考路径（并强制校验 `inputs` 非空/合法，禁止像 `_BaseWorldMotionAdapter` 一样完全不读 `inputs`！）；
     - 为 6 个 RFC 0116 适配器对接真实执行器/隔离 Worker 协议（`gvhmr_motion` 复用 [scripts/workers/gvhmr_worker.py](../../../scripts/workers/gvhmr_worker.py)，`wan4_open`/`vdm_upscaler_8k`/`diffusion_renderer`/`open_delight`/`wham_comm` 通过统一 `SubprocessWorkerSpec` 或真实 Diffusers/PyTorch Runner 调用，无真实引擎时 strictly Fail-Closed HTTP 503）；
     - 将 `FluxConceptAdapter` 移出 3D 网格投影 fallback 路径（改为独立 2D Diffusers `FluxPipeline` 执行器，缺失抛 503）；
     - 修正 `_invoke_native_3d_package` 对 `transformers`（`SegformerForSemanticSegmentation` + `AutoImageProcessor`）、`diffusers`（`StableDiffusionPipeline` / `ControlNetInpaintPipeline`）、`dust3r` 与 `instantmesh` 的分派适配器（保留 `FACE_TEX_ADAPTER_CLASSES` 兼容 `PR-GNM02`）；
     - 扩展 `DiffusionRendererAdapter` 与 `OpenDelightAdapter` 支持 `mode="inverse"|"forward"`、4D `[T,H,W,3]` 批帧、以及 `depth` 通道输出。
  2. [synapse/bridge/diffusion_renderer.py](../../../python/synapse/bridge/diffusion_renderer.py#L358-L412)：
     - 实现 `FoundaryDiffusionRendererBackend.inverse_render()`、`forward_render()` 与 `is_available()`（通过 `http_security` 校验端点健康 `/health` 并 POST `/v1/diffusion_renderer` 或商用模式下自动切 `/v1/open_delight`，严格反序列化 4D `depth`/`normals`/`albedo`/`roughness`/`metallic` 与 relit RGB，断连/503 抛 `BackendUnavailableError(30)`，商用 403 抛 `ContractValidationError(10)`）。
- **验收标准 (DoD & `NEG-M88-04`)**：
  - `strict_real_3d=True` 下传入空/损坏图像或未装真引擎时 6 个 RFC 0116 适配器 100% 返回 400/503，绝不返回正弦/渐变伪输出；`FoundaryDiffusionRendererBackend` 对接本地模拟 HTTP 侧车完成 `inverse_render` + `forward_render` 4D 端到端往返测试。
- **验证命令**：`uv run pytest tests/test_plan0196_serving_dinov2_and_live_cli.py tests/test_diffusion_renderer.py -v`

### `PR-M88-05`: `couture-synth`、`domain_recon_run` 与 `inspect` 全链路真推理与自动修复闭环
- **根治缺陷**：G-P4 + `R414-P1-02`（`couture/synth.py` 伪装 `live_inference`、`domain_recon_run` 与 CLI 硬用程序化夹具且 `generator_fn=None`、`asset_inspect_3d` 静默 Mock、`inspect_refine` 与 CLI 缺 `auto_fix_fn` 必退 `50`）。
- **核心改动**：
  1. [couture/synth.py](../../../python/synapse/couture/synth.py#L369-L540) & [cli/_couture.py](../../../python/synapse/cli/_couture.py)：
     - 当配置 `serving_url` / `DERVGEN_SERVING_URL` 时，通过安全 HTTP 客户端**真实调用** `/v1/couture_synth`（或 `/v1/trellis2_4b` + `/v1/hunyuan3d_part`），对全部部件（而非仅 `parts[0]`）执行真实微表面粗糙度与 `MikkTSpace` 切空间校验；仅当 `dry_run_contract=True` 时走探针网格并诚实标注 `"execution_mode": "dry_run_contract"`，严禁未调用模型却写 `"live_inference"`。
  2. [recon/domains/orchestrator.py](../../../python/synapse/recon/domains/orchestrator.py#L51-L98)、[stages/recon.py](../../../python/synapse/pipeline/stages/recon.py#L644-L673) & [cli/_recon.py](../../../python/synapse/cli/_recon.py#L1726-L1761)：
     - `run_domain_recon_pipeline` 在 `allow_procedural_fallback=False`（默认）且 `generator_fn is None` 且上下文不含真实输入网格/视图时，**Fail-Closed 抛 `BackendUnavailableError(30)`**（兑现其 docstring 承诺）；
     - `handle_domain_recon_run` 与 `synapse recon run-domain` 支持传入 `--input-dir` / `--serving-url`，默认构造对接 `dervgen_serving` 的真实 `generator_fn`，仅显式 `--procedural-smoke` 时构造程序化上下文。
  3. [stages/inspect.py](../../../python/synapse/pipeline/stages/inspect.py#L27-L107) & [cli/_inspect.py](../../../python/synapse/cli/_inspect.py#L108-L286)：
     - `handle_asset_inspect_3d` 对齐 `NEG-106-02`：缺 `vlm_endpoint_url` 且未显式设 `allow_mock=True` 时抛 `BackendUnavailableError(30)`；
     - 新增共享默认修复函数 `default_mesh_auto_fix(mesh_path, defects, out_dir)`（基于 `@aether//geo` / `synapse.recon.geometry` 执行水密修补 + 简并面剔除 + Taubin/QEM 重拓扑并输出前后拓扑对比增量），同时注入 `handle_inspect_refine` 与 `synapse inspect refine`（并补齐 `manifest.inputs["mesh"]` 与 `manifold_check_fn` 接线）；明确 `synapse inspect align` 接入 `align_mesh_to_gt` 或显式声明输入契约。
- **验收标准 (DoD & `NEG-M88-05`)**：
  - `couture-synth` 指向不可达 `serving_url` 必须抛 `30`（不再静默落回模板标 `live_inference`）；`domain_recon_run` 无输入且无 `--procedural-smoke` 抛 `30`；`inspect_refine` 对含非流形/退化面的真实 `.obj` 自动触发重拓扑并输出 `delta_non_manifold < 0`。
- **验证命令**：`uv run pytest tests/test_rfc0120_couture_and_viseme.py tests/test_domain_recon_pipeline.py tests/test_inspect_flywheel.py tests/test_pipeline_stage_adapters.py -v`

### `PR-M88-06`: `video-to-asset` 架构下沉破环、云端/DINOv2 真帧修复与 3 新 Worker Stage 注册
- **根治缺陷**：`R414-P0-02`（`cli ↔ pipeline` 环路风险）+ G-P4（`video-to-asset` 丢弃 `cloud_http`、给 `dinov2_torch` 喂随机噪声、Stage 1 请求体与 `dervgen_serving` 不兼容、无网关静默跳过 Stage 2–4）+ G-P5（缺 `couture`/`morph`/`video-to-asset` Stage）。
- **核心改动**：
  1. 新建 `python/synapse/orchestration/video_to_asset.py`（或按实际导入层级放在 Tier 3 `python/synapse/bench/` 旁 / 新建 Tier 3 兼容服务，须过 `import_dag_guard.py --check`）：
     - 将 [cli/_video_to_asset.py](../../../python/synapse/cli/_video_to_asset.py#L183-L760) 中的 4 阶段执行引擎完整抽离下沉，`cli/_video_to_asset.py` 仅保留参数解析与 `--json` 输出；
     - 保留并执行 `cloud_http` 路由（通过安全 HTTP 客户端按 `DERVGEN_GEMINI_ENDPOINT` / `DERVGEN_DEEPSEEK_ENDPOINT` 发起调用，未配置且非 dry-run 时 Fail-Closed 抛 `30`）；
     - 修复 `dinov2_torch` 探针（Stage 1 与 `v2a probe` 两处）：从输入视频/图像解码真实关键帧（OpenCV/PIL，禁止 `np.random.default_rng` 喂 32×32 随机噪声！）；
     - 对齐 Stage 1 POST 载荷与 `dervgen_serving` 服务契约（`/v1/dinov2_embed` 取 `probe_embedding`，`/v1/wan4_open` / `/v1/trellis2_4b` 传规范 `image_path`/`prompt`）；
     - 修复 `aether_geo_worker` 子进程参数遗漏 `--input <src>`、分离 `--stage stage2` vs `--stage stage3`、以及无网关时默认 Fail-Closed 抛 `30`（仅 `--allow-partial-skip` 时跳过）。
  2. 注册 3 个新 `JobBundleWorker` Stage（`28 → 31` 个）并补齐导出：
     - 新增 `couture_synth`、`morph_run`、`video_to_asset` 三个 Stage（分别在 `stages/recon.py` 或新 `stages/couture_morph.py` 中注册），同步在 [stages/__init__.py](../../../python/synapse/pipeline/stages/__init__.py) 补齐全部已有导出与 `__all__`，并在 [pipeline/manifest.py](../../../python/synapse/pipeline/manifest.py#L19-L40) `CLOSURE_TYPE_MAP` 增补映射。
- **验收标准 (DoD & `NEG-M88-06`)**：
  - `python3 tools/import_dag_guard.py --check` 零环路零越层；`JobBundleWorker` 可单链执行 `couture_synth`、`morph_run`、`video_to_asset`；`video-to-asset` 传入真实图片时 `dinov2_torch` 嵌入对不同图片余弦相似度 `< 0.99` 且与随机噪声无关；`cloud_http` 路由不再被 `execution_plane == "foundary_gpu"` 过滤丢弃。
- **验证命令**：`uv run pytest tests/test_plan0196_serving_dinov2_and_live_cli.py tests/test_rfc0116_video_to_asset.py tests/test_architecture_dag.py tests/test_bundle_worker.py -v && python3 tools/import_dag_guard.py --check`

### `PR-M88-07`: LoRA 真编码器、Local-DPO VACE、Flow-GRPO 5D Oracle 与训练许可守卫
- **根治缺陷**：G-P5 + `R414-P0-05` + `R414-P1-04`（`lora_preencode` 与 CLI 硬编码线性投影测试器、`feature_store.py` 缺真编码器、`local_dpo.py:597` 硬编码 `vace_adapter=None`、`flow_grpo.py:650` 不收 `candidate_builder` 且仅产 2D 噪声、训练包零 SPDX 隔离）。
- **核心改动**：
  1. [training/feature_store.py](../../../python/synapse/training/feature_store.py)、[stages/training.py](../../../python/synapse/pipeline/stages/training.py) & [cli/_lora.py](../../../python/synapse/cli/_lora.py)：
     - 在 `feature_store.py` 实现 `WanCausalVAEEncoder(LatentEncoderProtocol)` 与 `UMT5TextEncoder(TextEncoderProtocol)`（懒加载 `diffusers`/`transformers`，支持本地权重路径，缺失 Fail-Closed 抛 `30`），保留 `LinearProjectionEncoder` 仅在显式 `allow_mock_encoder=True` / `--mock-encoder` 时启用；
     - 在 `stages/training.py` 与 `cli/_lora.py` 接入新编码器路由，修复 `num_frames` 丢弃并补传 `fgpp_cond` 与 `camera_matrices`；为 `cli/_lora.py` `--track c_jev` 接入真实 `JevTwoStageTrainer`（不再返回静态配置字典）。
  2. [training/local_dpo.py](../../../python/synapse/training/local_dpo.py#L559-L620)、[stages/rl.py](../../../python/synapse/pipeline/stages/rl.py#L67-L96) & [cli/_rl.py](../../../python/synapse/cli/_rl.py#L104-L119)：
     - 为 `run_local_dpo_construct_job()` 增加 `vace_adapter: VaceAdapter | None = None` 与真实视频帧读取路径，默认从 `params`/`--serving-url` 构造 `VaceAdapter(backend=FoundaryVaceBackend(...))` 执行 MV2V 局部腐蚀，仅 `--strategy procedural_artifact` 走程序化退化。
  3. [rl/flow_grpo.py](../../../python/synapse/rl/flow_grpo.py#L86-L147) & [rl/flow_grpo.py](../../../python/synapse/rl/flow_grpo.py#L455-L679)、[stages/rl.py](../../../python/synapse/pipeline/stages/rl.py#L99-L136) & [cli/_rl.py](../../../python/synapse/cli/_rl.py#L120-L150)：
     - 为 `run_flow_grpo_training()` 开放 `candidate_builder` / `reward_oracle` 与 `latent_shape: tuple[int, ...] | None = None`（支持 5D `[B, C, T, H, W]` Wan DiT 与 2D 单测回归双轨），接入真实渲染/物理 Reward Oracle 回调；`_build_default_latent_candidate` 仅限 `allow_proxy_candidate=True` 测试开关。
  4. **训练流水线 SPDX 商业隔离守卫**：在 `feature_store.py`、`local_dpo.py`、`ui_causal_distillation.py` 与 `trainer.py` 统一接入共享 `assert_commercial_training_license(spdx, source_model_id, commercial_only=True)`，阻断非商用资产/模型进入商业训练分片（退出码 `10`）。
- **验收标准 (DoD & `NEG-M88-07`)**：
  - 不传 `--mock-encoder` 且无本地 Wan/T5 权重时 `lora_preencode` 严格退 `30`；`rl_local_dpo_construct` 经 Mock HTTP `FoundaryVaceBackend` 完整走通 `model_inpaint`；`FlowGRPOTrainer` 支持 5D `[1, 16, 5, 8, 8]` 张量 + 外部物理 Reward Oracle 完成多步更新；向 `FeatureStoreBuilder(commercial_only=True)` 喂入 `CC-BY-NC-ND-4.0` 或 `gvhmr_motion` 样本必抛 `ContractValidationError(10)`。
- **验证命令**：`uv run pytest tests/test_lora_feature_store.py tests/test_rl_local_and_dense_dpo.py tests/test_rl_flow_grpo.py tests/test_rl_cli_and_stages.py -v`

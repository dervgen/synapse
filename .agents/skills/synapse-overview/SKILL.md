---
name: synapse-overview
description: >-
  Synapse（Layer 2.5，v9.0.2）面向电影与游戏的 AI 原生 3D 资产构建流水线算法核 SDK、无状态推理容器执行核与 3D 资产评测基准全景指南。涵盖五方架构边界、4 条标准 AI-3D 混合主线（`hybrid_3d_pipelines`）、`aether_bridge`/`aether_classical_ops`/`fulgur_bridge`/`wgp_bridge` 跨仓原生桥接、`synapse.recon`/`synapse.mocap`/`synapse.couture`、`synapse.video_legacy` 隔离域、`SceneLayerNb3Bridge` 与防蒸馏 `.meta.json` 硬锁、CLI 确定性状态码（0/10/20/30/40/42/43/50/60/61/62）以及 ubuntu24 + Google Colab 双阶段实验工作流。在进入 synapse 开发、定位模块或执行测试前必读。
---

# Synapse 架构全景与开发指南

> `synapse`（`v9.0.2`）是 DervGen 生态 **Layer 2.5** 的 **面向电影与游戏的 AI 原生 3D 资产构建流水线算法核心 SDK、无状态推理容器执行核（Worker Runtime）与 3D 资产评测基准**。

---

## 一、上下游生态协同边界（SSOT）

| 协同方向 | 目标仓库 | 职责边界与交互契约 |
| :--- | :--- | :--- |
| **底层跨语言契约 SSOT** | `aether` (`@aether//fgpp` & `@aether//style v2.1.0` 均已落地) | Layer 0 C++20 已落地 `@aether//fgpp`（15 标量 EXR 通道与 `fgpp.v1.0` `metadata.json`）及 `@aether//style` (`v2.1.0` `StyleProfile`)；`synapse` 在 Python 端严格镜像并通过 `tools/wire_guard.py` 与 `scripts/verify_cross_repo_contracts.py` 双重门禁锁死。 |
| **实时光栅 FGPP 生产端 (Track B)** | `fulgur` (`//engine/fgpp_export`) | 导出 15 通道 OpenEXR 序列 + `metadata.json`；当开启 `--export-fgpp` 时，`SampleApp` 自动挂载 `PickingPass` (`Editor_PickingEntityId`, `R32_UINT`) 生成非零 `Cryptomatte.ID`。 |
| **离线光追 FGPP + 真值生产端 (Track A)** | `caelum-core` (`synapse.bridge.caelum_bridge` + `@aether//fgpp`) | 基于 C++20/CUDA 离线路径追踪引擎，将 `AOVBuffer` 与 `Camera` 导出为 15 通道 `frame_XXXXXX.exr` (`render_track = "offline_pathtraced"`) + 配对路径追踪 `beauty_XXXXXX.exr` Ground Truth；在无卡/CI 纯 CPU 环境由 `prepare_datasets.py` 软光栅生成 `synthetic_track_a_reference` 回退。 |
| **全仓自包含原生算法与逆向重建核** | `synapse` (`aether_bridge` + `synapse.recon`) | Layer 0 `@aether//geo` / `@aether//math` 现代 C++20 原生几何算子（通过 `scripts/build_native.py` 委托编译安装 `aether_geo`/`aether_metrics`）与 Python Ground Truth Oracle（`synapse.recon.geometry`）100% 双轨互验；实现 2-流形/水密闭合校验、简并面剔除、共面 2D SAT + Möller–Trumbore 自穿插检测、4D 点追踪、6-DoF 运镜解算、足底防滑零位移 IK 与本征去光照（RFC 0060）。 |
| **跨仓 FFI 与 DCC 精修委托** | `synapse.bridge` (`vg_bridge`, `foundary_client`, `hitl`) | 通过薄桥接层按需调用 `foundary`（`HttpFoundaryTransport` 对接 TRELLIS/SAM2）或通过 `SynapseReconBackend` 执行自包含原生几何逆向与重拓扑；内建 `MockVgBackend` 保证脱离外部环境时全套测试与门禁 100% 跑通；通过 `PersistentHitlLedger` 维护 15 分钟（900s）HITL 熔断账本。 |
| **分布式调度、推理侧车与上层工坊** | `render-farm` / `foundary` / `grand-studio` / `dervgen-serving` | 服务端由 Go 承载；`synapse` 主干仅作为纯算法 SDK 与单次退出的无状态 CLI Worker（遵循 `R-GO-01`）；同仓独立子包 `python/dervgen_serving/` (`v1.1.0`，**46 项注册服务**含 `clip_embed`、`nonverbal_audio_synth` 与 RFC 0145 `audio_to_viseme`/`fauna_pose_recon`/`compositional_scene_recon`) 仅作受控于 `foundary` 的单卡 GPU 推理适配侧车（单向依赖 `synapse`，非回环 Fail-Closed Bearer 鉴权 + localhost 端口 CORS 白名单 + 启动强校验全部适配器显式声明 `commercial_allowed: bool`）。 |

---

## 二、核心模块地图（`python/synapse/` 与 `tools/`）

| 模块路径 | 核心类 / 函数 | 职责说明 |
| :--- | :--- | :--- |
| `synapse.bridge.aether_bridge` | `get_aether_geo`, `get_aether_metrics`, `get_aether_color`, `has_aether_*` | Layer 0 `@aether//geo`、`@aether//metrics`、`@aether//color` C++20 原生扩展统一桥接，提供单线程毫秒级流形/闭合/自交/颜色/指标算子与纯 Python Oracle 自动回退。 |
| `synapse.render_core` | `SoftwareRasterizer`, `CameraParams`, `procedural`, `pyramid` (Gaussian/Laplacian), `conditions` | 纯 CPU 离线软光栅核、相机投影数学模型、拉普拉斯多分辨率金字塔无损分解/重构算子、几何基元与评测环境基底。 |
| `synapse.io` | `glb`, `obj`, `hashing` | Tier-1 公共 I/O 基础层：全仓统一 GLB/OBJ 解析与写出、SHA-256 校验 SSOT。 |
| `synapse.mocap` | `motion_extract`, `hymotion_codec`, `hymotion_client`, `kinematics`, `retargeting`, `bvh_loader`, `glb_anim_injector`, `human_motion_fusion` | Tier-2 动捕提取、HY-Motion 201D `o6dp` 编解码、足底零滑步 IK（$<0.3\text{ cm/s}$）、重定向与 GLB 动画注入。 |
| `synapse.cli` | `_app`, `_bench` (`video`/`recon`/`face`/`motion`/`quality`), `_couture`, `_fgpp`, `_inspect`, `_lora`, `_recon`, `_recon_blueprint`, `_recon_wgp_geo`, `_refine`, `_rl`, `_rsi`, `_video_to_asset`, `_worker`, `common` | 模块化解耦 CLI 领域分发核（含 5 大标准 `synapse bench <domain>`、`synapse recon blueprint` 与 `synapse recon wgp-geo` 套件），遵循确定性退出状态码（`0/10/20/30/40/42/43/50/60/61/62`）与机器可读 `--json` 信封。 |
| `synapse.recon` | `ReconPipeline`, `blueprint/` (`SYN-RFC-0077`), `wgp_geo/` (`WgpGeoCompiler`, `contour_snap`, `inverse_decomposer`, `SYN-RFC-0078`), `domains` (`DomainPack`, `run_domain_recon_pipeline`), `face_tex` (`FaceTexturePipeline`), `geometry/`, `preprocess`, `bench_adapters`, `postprocess_pipeline`, `motion_extract`, `hymotion_codec`, `hymotion_client`, `human_motion_fusion`, `composable_human`, `judge_solver_hybrid`, `loop/` | Video-to-3D 几何逆向重建、**蓝图 512 层切片生长与组装 (`SYN-RFC-0077`)**、**`WGP-Geo v1.0` 确定性几何编译与渲染残差逆向拆解 (`SYN-RFC-0078`)**、**多品类重建 DomainPack（毛发/服饰/鞋履/珠宝）**、**写实人脸 OpenPBR 贴图 (`SYN-RFC-0072`)**、**Tencent HY-Motion 1.0 Text-to-Motion (`SYN-RFC-0075`)**、`ReconBench-v1` 前后处理与适配器、世界系动作提取、足底防滑零位移 IK 与可微闭环。 |
| `synapse.couture` | `CoutureSynthConfig`, `COUTURE_CATEGORIES` (`synth`), `run_couture_bench` (`bench`) | `SYN-RFC-0073` / `RFC 0120` 部件感知高定服饰、鞋履与微距珠宝英雄资产合成管线（`synapse couture-synth`）与 `Couture-Bench` (`G-CHS-01..06`) 批量评测器。 |
| `synapse.orchestration` | `provider_router` | `RFC 0116` 云端 HTTP 与 `foundary` GPU 商业合规路由编排（`synapse video-to-asset`）。 |
| `synapse.refine` | `RefinementROI`, `roi_tracker`, `tiled_executor`, `hand`, `face`, `MultiModelRefineFusion`, `ScalpelStitcher`, `LocalRefinementPipeline` | 局部解剖智能修正与多模型手术刀融合（RFC 0061）：MANO 手部先验、Canonical 肖像面部 ID 保持、5 大模型融合算子、512x512 瓦片与光流 Warp 手术刀逆向缝合。 |
| `synapse.bridge` | `VgBackend`, `MockVgBackend`, `SynapseReconBackend`, `FoundaryTransport`, `HttpFoundaryTransport`, `PersistentHitlLedger` | 跨库/跨容器薄桥接层，含 15 分钟（900s）HITL 熔断账本（`PersistentHitlLedger`）与无外部依赖 Mock 回退。 |
| `synapse.fgpp` | `FGPPFrame`, `FGPPSequence`, `CameraParams`, `export_fgpp`, `import_fgpp`, `sanitize_fgpp_frame`, `resize_fgpp_frame`, `validate_whitebox_coarseness_floor` | 15 通道 OpenEXR 读写、通道净化、分辨率缩放、PyTorch 张量桥接与白模底线门禁（$\ge 1500$ 顶点 + 铰接四肢）。 |
| `synapse.adapters` | `WanAdapter`, `MockVideoAdapter`, `KlingAdapter`, `SeedanceAdapter`, `VeoAdapter`, `SceneLayerNb3Bridge`, `ConditionScheduler`, `CausalWindowPlan`, `DiscontinuityDetector`, `fuse_overlapping_latents` | 视频生成模型适配器、7 通道控制张量构建（`[7, T, H, W]`）、$W=97, S=64, \Delta=33$ 因果滑窗调度、潜空间保方差 Sigmoid 融合、切镜 $\kappa$ 重锚定，以及 RFC 0146 `SceneLayerNb3Bridge` 3D 场景层 NB3 双向桥接（`camera_reproject_decal_3d`/`uv_bake_patch_3d`、`ExitCode 42/43`、对称 EXIF、Lanczos 4K、`> 127` 掩膜与 `.meta.json` 防蒸馏侧车）。 |
| `synapse.adapters.lora` | `LoRAManifest`, `MultiLoRAManager`, `LoRAPatchHook`, `patch_wan_adapter_with_lora` | `synapse.lora.v1.0` 安全清单（强制 `.safetensors` + SHA256 + 模块白名单）、Gram-Schmidt 正交化与 `Cryptomatte.ID` 空域注意力掩码门控。 |
| `synapse.style` | `StyleDescriptor`, `extract_style_optical`, `extract_style_fgpp_intrinsic`, `to_style_profile_dict`, `to_engine_light_overrides`, `aces_color` | ACEScg 对数色度内蕴风格提取、解析可逆 $C^1$ 二次双射软肩色调映射（$t_{\text{knee}}=0.8, a=1.0$）与 `StyleProfile v2.1.0` 引擎灯光回写。 |
| `synapse.composite` | `generate_surgical_mask`, `border_ring_lab_match`, `laplacian_pyramid_blend`, `composite_surgical_sequence`, `composite_optical_increments` | 运动自适应手术刀掩码 $M_{\text{surgical}}(t) = \text{Dilate}_{\mathbf{v}(t)}(M_{\text{3D}} \cup M_{\text{SAM2}})$、16px 边界环 CIE LAB 仿射色彩对齐与多层拉普拉斯金字塔无缝融合。 |
| `synapse.training` | `FeatureStoreBuilder`, `iter_feature_shards`, `format_structured_caption`, `losses`, `local_dpo`, `dense_dpo`, `dataset_ingestion`, `jev_defect_factory`, `quad_corpus_ingestor`, `quadforge_tracks`, `trainer` | 离线 VAE/文本潜变量预编码、WebDataset 成对 `.tar` 分片、6 大外部 3D 语料统一接入、参考锚定 DPO / M-DPO / Local-DPO / Dense-DPO、LoRA/GRPO 路由，以及 4 大训练入库管线 `.meta.json` 防蒸馏硬锁（`ExitCode 42`）。 |
| `synapse.physics` | `AnalyticalPhysicsEvaluator`, `MuJoCoPhysicsEvaluator`, `KinematicValidator`, `Humanoid53SkeletonFitter` | Tier-2 Apache-2.0 `Humanoid-53` 骨骼恢复、解析式 Y-Up ZMP / BVH 穿透评估与懒加载 `[physics]` MuJoCo 仿真实测（发散退 `62`）。 |
| `synapse.rl` | `CompositeRewardModel`, `SelfPacedRewardScheduler`, `RewardHackingDetector`, `SDEExplorer`, `FlowGRPOTrainer`, `MultiSeedVariationMiner`, `wgp_geo_reward`, `RLRSIClosedLoopOrchestrator` | Horizon 16 / `SYN-RFC-0070` 4 层词典序复合奖励、自步进课程表、4 信号防破解、在线 3 阶段 `Flow-GRPO`、`SYN-RFC-0078` 商用合规（`NEG-BP03`）`WGP-Geo` 物理奖励与 50 场景单调回滚闭环总控。 |
| `synapse.inspect` | `schemas`, `geometry_gate`, `auto_fix`, `mesh_align_3d`, `model_evaluator`, `eval_report`, `align`, `macro`, `jev_critic`, `flywheel_exporter` | Tier 0 双轨几何硬门禁（`validate_mesh_geometry`）、默认 L1 网格自愈修复（`default_mesh_auto_fix`）、24 轴八面体 + `Sim(3)` 精确点到面 3D 配准（`align_mesh_to_gt`）、3D 模型批量多维评估与 HTML 雷达图报告（`synapse inspect evaluate` / `scripts/evaluate_3d_models.py`）、`InspectionReport` v2.0、Visual Jev 判别与 L0/L1/L2 三级精修路由。 |
| `synapse.rsi` | `curriculum`, `dual_verifier`, `pair_builder`, `promotion_gate` | 递归自我提升（RSI）物理驱动自演进飞轮：自适应难度课程采样器（`CurriculumManager`）、物理+PRM双轨验证引擎（`DualVerifierEngine`）、含 $\ge 20\%$ 黄金锚点的偏好对构建器（`PreferenceDatasetBuilder`）与单调提升晋级门禁（`evaluate_monotonic_promotion`）。 |
| `synapse.pipeline` | `BenchPipelineRunner`, `JobBundleWorker`, `video_to_asset`, `stages` (`blueprint`, `core`, `human_detail`, `inspect`, `recon`, `refine`, `rl`, `rsi`, `training`, `workflow`) | 无状态单步容器执行核、离线评测串联器、RFC 0116 `video-to-asset` 编排引擎与 **40 个已注册 Stage**（含 `blueprint_grow_part`, `blueprint_assemble`, `wgp_geo_compile`, `wgp_geo_decompose`, `skin_detail_bake`, `extremity_skin_bake`, `muscle_detail_recon`, `oral_auricular_micro_groom`, `couture_synth`, `morph_run`, `video_to_asset`, `recon_bench_eval`, `face_texture_recon`, `domain_recon_run`, `domain_recon_bench`, `rl_*` 等）。 |
| `synapse.bench` | `list_scenarios`, `load_scenario`, `recon_bench`, `domain_recon_bench`, `face_tex_bench`, `motion_bench`, `motion_ssae_eval`, `blueprint_bench`, `wgp_roundtrip_bench`, `wgp_roundtrip_catalog`, `wgp_calib_models`, `wgp_calib_verifier`, `wgp_calib_report`, `whitebox_rig`, `recon_runner`, `recon_report`, `export_inspection_bundle` | `Synapse-Bench` 50 标准场景、`MotionBench-v1.1`、`FaceTexBench-v2`、`ReconBench-v1`、`BlueprintBench-v1`、`WGP-RoundTrip-Bench v1`（24 例 `RT01..RT24` 三门禁）与 `WGP-Calib-v1`（10 件套四重独立裁判与零 CDN 体检看板）。 |
| `synapse.metrics` | `psnr_db`, `ssim`, `ciede2000`, `lpips`, `temporal_warp_error`, `flicker_score`, `chamfer_mm`, `f_score_1mm`, `recon_fidelity`, `motion_ssae`, `evaluate_metrics_gate` | 图像画质（`image_quality.py`）、色度风格、时序一致性、Clean-Room `SSAE` 6 类语义对齐与 3D 几何往返全维度量化评测指标（含 `ReconBench-v1` 双轴精确点到面 Chamfer / 人体解剖 ROI / 五维评分）及三级门禁档位。 |
| `tools/data-inspector` | 已于 `PR-M96-01` 正式退役归档 | 由 `asset-forge`/`grand-studio` 原生视口与 `synapse view` 自包含零 CDN HTML 仪表盘替代，详见 `docs/archive/RETIREMENT-DATA-INSPECTOR.md`。 |
| `tools/` & `scripts/verify_*` | `wire_guard.py`, `import_dag_guard.py`, `architecture_hygiene_guard.py`, `verify_cross_repo_contracts.py`, `verify_v8_vertical_slices.py` | 全栈自动门禁：FGPP/Style 契约、5-Tier 导入 DAG、AST 安全/SPDX/LOC/Tier-S/C/G 诚信守卫、6 仓跨仓契约验证与 `VS-1..VS-4` 垂直切片签收器。 |

---

## 三、多机分工与测试执行铁律

| 环境节点 | 角色定位 | 标准执行命令 |
| :--- | :--- | :--- |
| **`ubuntu24` (P0 云端主力机)** | **全量/快速单测 (`pytest`)、`ruff`/`mypy --strict` 静态门禁、`@aether//geo` 双轨构建、黄金数据集打包与 E1–E7 无卡基线验证** | `# 快速回归测试 (Tier-1 <= 10s)`<br>`ssh ubuntu24 "cd /root/work/workspaces/<user>/<task>/synapse && /root/venv-synapse/bin/pytest tests/ -m 'not slow' -n auto -q"`<br><br>`# 全量 CI 与静态门禁`<br>`ssh ubuntu24 "cd /root/work/workspaces/<user>/<task>/synapse && just py-lint && just py-typecheck && /root/venv-synapse/bin/pytest tests/ -q"`<br><br>`# E1-E7 CPU 全真验证 + 原生 C++20 内核打包`<br>`python scripts/run_cpu_verification.py --exp all --require-aether-geo`<br>`python scripts/build_native.py --backend=auto` |
| **Google Colab / win-dev (P1 GPU)** | **重型视频大模型 (Wan 2.1) 推理、E1–E7 实卡去 Mock 闭环 (`colab_runner.py --mode real-gpu`)、离线 vs HTTP Serving 数值 Parity (`run_serving_parity_suite.py`) 与 6 大实卡排行榜基线锚定**<br>遵循 SSOT V2.0 铁律与主动释放资源机制（详见 `.agents/skills/synapse-colab-testing/SKILL.md` 与 `workenv/google-colab/`），使用 `synapse_colab_bundle_v1.tar.gz` 与 Google Drive 断点续跑 | `bash workenv/google-colab/setup_colab.sh && python scripts/colab_runner.py --dataset-dir /content/datasets/synapse --job-dir /content/drive/MyDrive/dervgen/work/$(whoami)/synapse/$(date +%F)/exp-all --mode real-gpu --exp all && python scripts/run_serving_parity_suite.py --mode real-gpu --json && python3 -c "from google.colab import runtime; runtime.unassign()"` |
| **macOS 本地开发机** | **代码主控与 Git Worktree 管理**<br>严禁在本地拉起视频大模型或跑全量重型套件 | `pytest tests/test_bench.py -k "test_scenario_create" -v` |

---

## 四、CLI 确定性退出状态码契约

所有 CLI 子命令支持 `--json` 纯 JSON 输出，报错时必须携带 `"agent_fix_hint"` 字段，并遵循统一退出码：
- `0`：执行成功；
- `10`：参数或 `FGPP` / `StyleProfile` 契约校验失败（`ContractValidationError`）；
- `20`：输入场景、资产或 EXR 文件缺失 / SHA256 校验不匹配（`AssetNotFoundError`）；
- `30`：GPU 显存不足或下游推理后端不可达（`BackendUnavailableError`）；
- `40`：触发 HITL 15 分钟人工精修超时熔断或质量门禁未达标（`CircuitBreakerError` / `QualityGateError`）；
- `42`：防蒸馏红线触发（`AntiDistillationViolationError`，NB3 传入 `training_allowed=True` 或同级 `.meta.json` 含 `training_allowed=False` / `gemini-nano-banana-3`）；
- `43`：运动镜头无 3D 锚定 2D `hard_mask_recomposite_2d` 修图，或运动镜头 `camera_reproject_decal_3d`/`uv_bake_patch_3d` 缺失 `camera_view_proj`（`UnanchoredMovingCameraEditError`）；
- `50`：命令或 Stage 尚未实现（严禁未实现桩代码以 `0` 退出）；
- `60`：`RewardHackingDetector` 检出 Goodhart/NaN/退化或连续违例熔断（`RewardHackingError`）；
- `61`：`Flow-GRPO` Rollout 组全空或全零方差退化组无法更新（`EmptyAdvantageGroupError`）；
- `62`：物理仿真器（Y-Up ZMP / MuJoCo）发散或步长超限（`PhysicsSolverError`）。

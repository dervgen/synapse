---
type: Implementation
title: "M82–M86 FaceTexRecon-v1 人脸 PBR 贴图重建管线与评测基准落地计划 (PR-FT01 ~ PR-FT14)"
description: "承接 SYN-RFC-0072，将面向单图、多视角与视频的写实人脸 PBR 贴图重建管线与 FaceTexBench-v1 评测体系拆解为 5 个里程碑（M82–M86 · Waves W69–W73）共 14 个可独立评审与合入的原子 PR（PR-FT01 ~ PR-FT14），覆盖规范 UV 与跨拓扑重心迁移、三模态摄取与关键帧优选、3D 头部拟合、多视角拉普拉斯 UV 烘焙、分析+神经双轨皮肤去光照与 10+1 通道 PBR/动态皱纹/眼眸分解、MaterialIR v2/EXR/GLB 打包、CLI/Worker/Serving 接线及多光源重打光回归闭环。"
tags: [synapse, plan, facial_texture, face_reconstruction, pbr, skin, openpbr, uv_baking, delighting, benchmark]
status: superseded
created_date: "2026-12-07"
last_revised: "2026-12-08"
stale_after: 2028-12-07T00:00:00Z
---
# M82–M86 `FaceTexRecon-v1` 人脸 PBR 贴图重建管线与评测基准落地计划

> **Namespace Alias**: 关联仓库内架构规约 [`SYN-RFC-0072`](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md)（区别于生态 `all-overview/rfcs/0072` `0072-vfx-showcase-and-dual-track-visual-benchmark.md`）。

- **计划版本**: `v1.0`
- **基线起点**: `sautille-stroke/synapse` @ `40812c9`（`ReconBench-v1` `M77–M81` 封板后主干）
- **前置架构规约**: [`SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md`](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md)
- **参照工程标杆**: [`PLAN-M77-M81-RECON-BENCH-V1.md`](PLAN-M77-M81-RECON-BENCH-V1.md) · [`composable_human.py`](../../../python/synapse/recon/composable_human.py) · [`delight.py`](../../../python/synapse/recon/delight.py) · `aether/asset_ir/include/aether/asset_ir/material_ir.h`
- **创建日期**: `2026-12-07` · **操作模型标识**: `[gemini4-neon]`
- **交付规模**: **5 个里程碑（`M82–M86` · Waves `W69–W73`）· `14` 个原子 PR（`PR-FT01 ~ PR-FT14`，单 PR 净增 `300~600` 行）· 目标封板 `Release v7.3.0`**

> [!IMPORTANT]
> **执行铁律（对齐 [`AGENTS.md`](../../../AGENTS.md) 与全局 `00-global-core`）**：
> 1. **Worktree 隔离与提交契约 (`R-GIT-01`~`03`)**：每张卡在独立 `git worktree` 中开发，禁直推 `main`；Commit 与 PR 标题严格遵循 `<type>(<scope>): <desc> [PLAN-M82-M86 PR-FTxx] [<model-tag>]`，PR 正文首行写 ``> **Operated by**: `<model-tag>` ``；单日同一 PLAN `<= 12 PR`；合入前自跑 `ubuntu24` Tier-1 全套静态门禁与单测（忽略 GitHub Actions CI 状态）。
> 2. **轻量基础依赖与零 Python 逐像素/逐面大循环 (`R-PY-01`)**：[`pyproject.toml`](../../../pyproject.toml) 基础依赖保持 `[numpy, pydantic]`；重型/可选库（`cv2`, `scipy`, `torch`, `mediapipe`, `diffusers`, `OpenEXR`）全部函数内懒加载；UV 采样、重心映射与 SH 运算全程向量化或经 `aether_bridge` 调 `@aether//geo` C++20 核。
> 3. **5-Tier Import DAG 严格合规**：所有核心算法收敛于 Tier-2 `` `synapse.recon.face_tex` ``（零新增顶级包），每次改动必过 [`tools/import_dag_guard.py`](../../../tools/import_dag_guard.py) `--check` 与 [`tools/wire_guard.py`](../../../tools/wire_guard.py) `--check`。
> 4. **商用许可隔离与 Fail-Closed (`R-LIC-01` / `R-GOV-03`)**：`--commercial-only` 强拦截非商用研究模型（`ExitCode=10`）；`gpu_*` 配方缺失推理服务/权重严禁静默降级为占位图（必退 `30`）；可见皮肤区严禁被扩散补全篡改（`NEG-FT03`）。
> 5. **文档链接卫生**：尚未落地的代码/配置文件路径在文档中统一使用反引号标注，确保 [`scripts/check_doc_links.py`](../../../scripts/check_doc_links.py) 始终保持 `0 broken links`。

---

## 1. 全局依赖拓扑图 (`Global Dependency DAG`)

```mermaid
flowchart LR
    classDef m82 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef m83 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef m84 fill:#312e81,stroke:#6366f1,color:#eef2ff
    classDef m85 fill:#7c2d12,stroke:#f97316,color:#fff7ed
    classDef m86 fill:#7f1d1d,stroke:#ef4444,color:#fef2f2

    subgraph W69 ["Wave 69 - M82: 契约Schema、规范UV拓扑与量化指标底座"]
        FT01["PR-FT01: FacialPBRPack Schema与人脸ModelProfiles"]:::m82
        FT02["PR-FT02: 规范头模UV(dervgen_head_v1)与UVTransferLUT"]:::m82
        FT03["PR-FT03: metrics/face_texture.py 5支柱评测指标核"]:::m82
    end

    subgraph W70 ["Wave 70 - M83: 三模态摄取、关键帧优选与3D头部拟合"]
        FT04["PR-FT04: ingest.py 三模态摄取/19类解析/双Bank优选"]:::m83
        FT05["PR-FT05: fitting.py 纯CPU商业Landmark+PCA多帧BA"]:::m83
        FT06["PR-FT06: fitting.py GPU SOTA适配(MediaPipe/SMIRK/VHAP)"]:::m83
    end

    subgraph W71 ["Wave 71 - M84: 光度UV烘焙、皮肤去光照与全套PBR/皱纹分解"]
        FT07["PR-FT07: uv_bake.py 可见性加权投影/金字塔融合/视频超分"]:::m84
        FT08["PR-FT08: delight_pbr.py 皮肤SH2去光照/对称补全/经典PBR"]:::m84
        FT09["PR-FT09: delight_pbr.py 神经去光照补全/动态皱纹/虹膜提取"]:::m84
    end

    subgraph W72 ["Wave 72 - M85: 引擎打包、端到端管线与CLI/Stage/Serving闭环"]
        FT10["PR-FT10: packager.py(16px Gutter/MaterialIR/GLB)与pipeline.py"]:::m85
        FT11["PR-FT11: synapse recon face-texture CLI/JobBundle/Serving"]:::m85
    end

    subgraph W73 ["Wave 73 - M86: FaceTexBench-v1重打光基准、HTML报告与封板"]
        FT12["PR-FT12: face_tex_bench.py与run_face_tex_bench.py"]:::m86
        FT13["PR-FT13: face_tex_report.py 5维雷达/10通道矩阵/Traceboard"]:::m86
        FT14["PR-FT14: Colab GPU调度、全量反作弊套件与v7.3.0封板"]:::m86
    end

    FT01 --> FT02 --> FT05 --> FT07
    FT01 --> FT03
    FT01 --> FT04 --> FT05 --> FT06
    FT04 & FT06 --> FT07 --> FT08 --> FT09
    FT02 & FT03 & FT09 --> FT10 --> FT11
    FT03 & FT11 --> FT12 --> FT13 --> FT14
```

---

## 2. 14 原子 PR 排期矩阵 (`PR-FT01 ~ PR-FT14`)

> **并行度提示**：`PR-FT01` 合入后，`PR-FT02`（规范 UV 与迁移）、`PR-FT03`（评测指标）与 `PR-FT04`（三模态摄取）可三路并行推进；`PR-FT06`（GPU SOTA 拟合）与 `PR-FT07`（UV 烘焙）也可交错开展。并发推进约 **10–13 个工作日**（串行约 **21 人日**）。

| PR 编号 | 里程碑 / Wave | Worktree 分支名 | 前置依赖 | 预估规模 | 工时 | 核心文件范围 | 验收门禁命令 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **[`PR-FT01`](#pr-ft01)** | M82 / W69 | `feat/ft01-face-tex-schemas-and-profiles` | `40812c9` | ~450 行 | 1.5d | `` `python/synapse/recon/face_tex/__init__.py` ``, `` `python/synapse/recon/face_tex/schemas.py` ``, `python/synapse/models/profiles.py`, `` `tests/test_face_tex_schemas.py` `` | `pytest tests/test_face_tex_schemas.py -v` |
| **[`PR-FT02`](#pr-ft02)** | M82 / W69 | `feat/ft02-canonical-head-uv-and-transfer-lut` | `PR-FT01` | ~560 行 | 2.0d | `` `python/synapse/recon/face_tex/topology.py` ``, `` `tests/test_face_tex_topology.py` `` | `pytest tests/test_face_tex_topology.py -v` |
| **[`PR-FT03`](#pr-ft03)** | M82 / W69 | `feat/ft03-face-texture-quality-metrics` | `PR-FT01` | ~480 行 | 1.5d | `` `python/synapse/metrics/face_texture.py` ``, `` `tests/test_face_tex_metrics.py` `` | `pytest tests/test_face_tex_metrics.py -v` |
| **[`PR-FT04`](#pr-ft04)** | M83 / W70 | `feat/ft04-face-ingest-parsing-and-keyframes` | `PR-FT01` | ~580 行 | 2.0d | `` `python/synapse/recon/face_tex/ingest.py` ``, `` `tests/test_face_tex_ingest.py` `` | `pytest tests/test_face_tex_ingest.py -v` |
| **[`PR-FT05`](#pr-ft05)** | M83 / W70 | `feat/ft05-cpu-commercial-3dmm-fitting-ba` | `PR-FT02`, `PR-FT04` | ~540 行 | 1.5d | `` `python/synapse/recon/face_tex/fitting.py` ``, `` `tests/test_face_tex_fitting_cpu.py` `` | `pytest tests/test_face_tex_fitting_cpu.py -v` |
| **[`PR-FT06`](#pr-ft06)** | M83 / W70 | `feat/ft06-gpu-sota-face-fitting-adapters` | `PR-FT05` | ~460 行 | 1.5d | `` `python/synapse/recon/face_tex/fitting.py` ``, `` `tests/test_face_tex_fitting_gpu_adapters.py` `` | `pytest tests/test_face_tex_fitting_gpu_adapters.py -v` |
| **[`PR-FT07`](#pr-ft07)** | M84 / W71 | `feat/ft07-multiview-photometric-uv-bake` | `PR-FT05`, `PR-FT06` | ~580 行 | 2.0d | `` `python/synapse/recon/face_tex/uv_bake.py` ``, `` `tests/test_face_tex_uv_bake.py` `` | `pytest tests/test_face_tex_uv_bake.py -v` |
| **[`PR-FT08`](#pr-ft08)** | M84 / W71 | `feat/ft08-skin-delight-and-classical-pbr` | `PR-FT07` | ~560 行 | 2.0d | `` `python/synapse/recon/face_tex/delight_pbr.py` ``, `` `tests/test_face_tex_delight_classical.py` `` | `pytest tests/test_face_tex_delight_classical.py -v` |
| **[`PR-FT09`](#pr-ft09)** | M84 / W71 | `feat/ft09-neural-pbr-wrinkles-and-eye-pack` | `PR-FT08` | ~540 行 | 2.0d | `` `python/synapse/recon/face_tex/delight_pbr.py` ``, `` `tests/test_face_tex_neural_wrinkle_eye.py` `` | `pytest tests/test_face_tex_neural_wrinkle_eye.py -v` |
| **[`PR-FT10`](#pr-ft10)** | M85 / W72 | `feat/ft10-material-ir-packager-and-pipeline` | `PR-FT02`, `PR-FT03`, `PR-FT09` | ~540 行 | 1.5d | `` `python/synapse/recon/face_tex/packager.py` ``, `` `python/synapse/recon/face_tex/pipeline.py` ``, `` `tests/test_face_tex_pipeline.py` `` | `pytest tests/test_face_tex_pipeline.py -v` |
| **[`PR-FT11`](#pr-ft11)** | M85 / W72 | `feat/ft11-face-tex-cli-stage-and-serving` | `PR-FT10` | ~460 行 | 1.5d | `python/synapse/cli/_recon.py`, `python/synapse/pipeline/stages/recon.py`, `python/dervgen_serving/studio_adapters.py`, `tools/wire_guard.py`, `` `tests/test_face_tex_cli_and_stage.py` `` | `pytest tests/test_face_tex_cli_and_stage.py -v && python tools/import_dag_guard.py --check` |
| **[`PR-FT12`](#pr-ft12)** | M86 / W73 | `feat/ft12-face-tex-bench-and-runner` | `PR-FT03`, `PR-FT11` | ~560 行 | 1.5d | `` `python/synapse/bench/face_tex_bench.py` ``, `` `scripts/run_face_tex_bench.py` ``, `` `benchmarks/face_tex_bench/manifest_v1.json` ``, `justfile`, `` `tests/test_face_tex_bench.py` `` | `just face-tex-bench-fast && pytest tests/test_face_tex_bench.py -v` |
| **[`PR-FT13`](#pr-ft13)** | M86 / W73 | `feat/ft13-face-tex-html-dashboard-and-traceboard` | `PR-FT12` | ~460 行 | 1.0d | `` `python/synapse/bench/face_tex_report.py` ``, `` `tests/test_face_tex_report.py` `` | `pytest tests/test_face_tex_report.py -v` |
| **[`PR-FT14`](#pr-ft14)** | M86 / W73 | `chore/ft14-colab-gpu-anticheat-and-v730-seal` | `PR-FT13` | ~400 行 | 1.0d | `` `scripts/run_face_tex_bench_nightly_gpu.py` ``, `` `benchmarks/face_tex_bench/baseline_v1.json` ``, `` `tests/test_face_tex_anticheat.py` ``, `docs/SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md` | 全套 `G-FT01 ~ G-FT08` + `NEG-FT01 ~ NEG-FT07` + `ubuntu24` & Colab 验证 |

---

<a id="m82"></a>
## 3. M82 (Wave 69)：契约 Schema、规范 UV 拓扑与量化指标底座 (`PR-FT01 ~ PR-FT03`)

<a id="pr-ft01"></a>
### `PR-FT01`: `FacialPBRPack` 强类型契约、配置 Schema 与人脸模型档案注册
- **分支**: `feat/ft01-face-tex-schemas-and-profiles` · 预估 ~450 行 · 1.5d
- **核心交付**:
  1. 新增 Tier-2 子包 `` `python/synapse/recon/face_tex/schemas.py` `` 与 `` `python/synapse/recon/face_tex/__init__.py` ``：
     - 定义 `FaceInputModality = Literal["single_image", "multi_view", "video"]`、`FaceTexRecipe = Literal["cpu_classical", "gpu_commercial", "gpu_sota_research"]`、`CanonicalUVSpace = Literal["dervgen_head_v1", "flame_2023", "mpfb2_head", "metahuman_compat"]`、`NormalConvention = Literal["opengl_plus_y", "directx_minus_y"]`；
     - 定义 `FaceTexConfig`（含 `resolution: Literal[1024, 2048, 4096]`, `commercial_only: bool`, `extract_wrinkles: bool`, `extract_eye: bool`, `export_exr: bool`, `gutter_px: int = 16`, `max_neutral_keyframes: int = 12`, `max_expr_keyframes: int = 8`）；
     - 定义 `FaceKeyframe`、`FaceFitState`（共享 $\beta_{\text{id}}$、逐帧 $\psi_t$ / $[R_t|t_t]$ / $K$ / SH2 系数 $\gamma_t$）、`DynamicWrinkleBank`（`brow_raise`, `brow_frown`, `eye_squint`, `nasolabial_smile` 与 `ARKit52` 权重映射）、`EyeTextureSubPack`（`iris_detail`, `eye_iris_depth`, `eye_limbus_darkening`, `eye_cornea_ior`）、`FacialPBRPack`（完整 10 通道皮肤贴图 + 眼眸子包 + `visibility_mask` + `toksvig_variance` + `wrinkle_source`）与 `FaceTexResult`；
     - 定义 19 类人脸语义标签常量 `FACE_PARSING_LABELS`（对齐 CelebAMask-HQ）与 12 类 UV 解剖分区常量 `FACE_UV_REGIONS`。
  2. 在 [`python/synapse/models/profiles.py`](../../../python/synapse/models/profiles.py) 新增 `FACE_TEX_MODEL_PROFILES`（并合并入统一许可校验辅助函数 `assert_commercial_compliance(model_ids, commercial_only=True)`，落实 `NEG-FT01`）：
     - 商用允许 (`commercial_allowed=True`)：`mediapipe_face_landmarker` (`Apache-2.0`)、`segformer_face_parsing` (`Apache-2.0`)、`iclight_face_delight` (`Apache-2.0`)、`controlnet_uv_inpaint` (`Apache-2.0`)、`skin_pbr_commercial` (`MIT`)；
     - 研究限用 (`commercial_allowed=False`)：`vhap_flame_fit` (`FLAME-NonCommercial`)、`smirk_flame_fit` (`NonCommercial`)、`ffhq_uv_inpaint` (`NonCommercial`)、`hifi3d_pbr_skin` (`NonCommercial`)、`arcface_r100` (`InsightFace-NonCommercial`)。
  3. 新增 `` `tests/test_face_tex_schemas.py` ``：覆盖 Schema 序列化/校验、`NEG-FT01` 商业许可硬拦截（退出码 `10`）、法线/分辨率契约边界检查。
- **验收命令**: `pytest tests/test_face_tex_schemas.py -v && mypy --strict python/synapse/recon/face_tex/schemas.py python/synapse/models/profiles.py`

<a id="pr-ft02"></a>
### `PR-FT02`: 规范头部 UV 模板 (`dervgen_head_v1`) 与稀疏重心 `UVTransferLUT` 跨拓扑迁移核
- **分支**: `feat/ft02-canonical-head-uv-and-transfer-lut` · 预估 ~560 行 · 2.0d
- **核心交付**:
  1. 新增 `` `python/synapse/recon/face_tex/topology.py` ``：
     - 内置 100% 程序化确定性商用头部模板生成器 `build_canonical_head_template(uv_space)`：支持 `dervgen_head_v1`（`Apache-2.0/CC0`，包含面部关键点索引映射 68/478 点、3D 头部标准几何形状、圆柱-等角高占比 UV 布局与 12 类解剖分区语义掩码 `region_masks`、先验 `prior_roughness` / `prior_thickness` / `prior_fuzz`），以及兼容对齐坐标系的 `flame_2023`、`mpfb2_head`、`metahuman_compat` 拓扑变体；
     - 实现 **`UVTransferLUT` 跨拓扑稀疏重心迁移引擎**：
       - `build_uv_transfer_lut(src_mesh, dst_mesh, resolution=...)`：使用 `@aether//geo` `bvh_closest_points`（向量化 NumPy 回退）求解目标 UV 纹素在源网格上的最近面片、重心坐标 $(u_S, v_S)$ 以及**切空间局部旋转矩阵 $(\cos\Delta\theta, \sin\Delta\theta)$**；支持 `.npz` 磁盘缓存；
       - `transfer_scalar_or_color_map(src_map, lut)`（向量化双线性重采样 + 无效洞掩码）；
       - `transfer_tangent_normal_map(src_normal, lut)`（双线性采样 + **严格切空间 $(n_x, n_y)$ 旋正** + 单位长重归一，落实 `NEG-FT06`）。
  2. 新增 `` `tests/test_face_tex_topology.py` ``：验证 `G-FT02`（`dervgen_head_v1` → `flame_2023` → `dervgen_head_v1` 往返迁移 Albedo `PSNR >= 38 dB`、法线旋正误差 `<= 1.5°`）及 `NEG-FT06`（人为构造 $90^\circ$ UV 旋转拓扑，验证未旋正前误差 `~90°`，旋正后误差 `< 1.0°`）。
- **验收命令**: `pytest tests/test_face_tex_topology.py -v && python tools/import_dag_guard.py --check`

<a id="pr-ft03"></a>
### `PR-FT03`: 人脸贴图专属 5 支柱量化评测指标核 (`metrics/face_texture.py`)
- **分支**: `feat/ft03-face-texture-quality-metrics` · 预估 ~480 行 · 1.5d
- **核心交付**:
  1. 新增 Tier-1 `` `python/synapse/metrics/face_texture.py` ``（仅依赖 `errors`, `style.aces_color`, `metrics.{image_quality,perceptual}`）：
     - **P1 光度与身份**：`compute_face_roi_photometric_metrics(pred_rgb, gt_rgb, face_mask)`（ROI 加权 `psnr_db`, `ssim`, `ciede2000`）与 `compute_identity_similarity(emb_a, emb_b)`（含纯 CPU 多尺度色度/HOG 代理回退及显式 `id_backend` 标记）；
     - **P2 去光照纯净度**：`compute_light_flip_invariance(albedo_left_lit, albedo_right_lit, skin_mask)` $\rightarrow$ `light_flip_albedo_delta_e00`（核心防烘死光照指标）与 `compute_specular_leak_ratio(albedo, skin_mask)`；
     - **P3 物理合理性与微观细节**：`compute_skin_physical_plausibility(albedo, normal, roughness, skin_mask, region_masks)`（输出 `albedo_phys_range_pass`, `normal_unit_err`, `tzone_roughness_contrast`, `pore_psd_score` 径向功率谱匹配度, `eye_glint_residual`）；
     - **P4 UV 与动态皱纹**：`compute_uv_seam_discontinuity(texture_map, seam_mask)`、`compute_wrinkle_correlation(pred_wrinkle, gt_wrinkle, roi_mask)`；
     - **综合评分卡**：`FaceTexMetricsReport` + `compute_face_tex_pillar_scores(report)`（5 支柱 `0..100` 与加权 `composite_score`）。
  2. 新增 `` `tests/test_face_tex_metrics.py` ``：覆盖完美 GT 自测 `>= 98`、注入烘死侧光阴影导致 `light_flip_albedo_delta_e00 > 10` 触发降分、注入 UV 接缝断层与非单位法线精准检出。
- **验收命令**: `pytest tests/test_face_tex_metrics.py -v && mypy --strict python/synapse/metrics/face_texture.py`

---

<a id="m83"></a>
## 4. M83 (Wave 70)：三模态输入摄取、关键帧优选与 3D 头部拟合 (`PR-FT04 ~ PR-FT06`)

<a id="pr-ft04"></a>
### `PR-FT04`: 三模态摄取、19 类人脸解析与 `Neutral / Expression` 双 Bank 关键帧优选
- **分支**: `feat/ft04-face-ingest-parsing-and-keyframes` · 预估 ~580 行 · 2.0d
- **核心交付**:
  1. 新增 `` `python/synapse/recon/face_tex/ingest.py` ``：
     - **统一输入加载**：支持单图（`.png`/`.jpg`/`.exr`/`.npy`）、多视角图片目录（自动读取可选 `cameras.json`）及视频（复用 [`synapse/recon/io.py`](../../../python/synapse/recon/io.py) `load_video_frames`）；
     - **人脸检测、关键点与 19 类语义解析**：
       - 可插拔 `FaceDetectorParser` 接口：内建轻量 CPU 确定性解析器（肤色 YCbCr/Lab 聚类 + 轮廓/眼唇几何启发式 + 外部关键点 JSON 透传，供无卡测试与合成基准）及可选懒加载 `MediaPipe Face Landmarker`（478 点 + 52 ARKit 表情分）与 `SegFormer/BiSeNet` 19 类语义分割（经 `dervgen_serving` 或本地权重）；
       - 生成二值与软权重 `clean_skin_mask`（自动剔除眼镜 `eye_g`、头发 `hair`、帽子 `hat`、衣物 `cloth`、口腔内部与背景）；
     - **视频关键帧优选与双 Bank 分流**：
       - 逐帧计算拉普拉斯清晰度分 `sharpness_score`、有效皮肤占比 `visibility_score`、头部欧拉角 `(yaw_deg, pitch_deg, roll_deg)` 与表情强度 `expression_magnitude`；
       - 按 Yaw `[-75°, +75°]`（5 桶）× Pitch `[-30°, +30°]`（3 桶）网格精选最清晰、无闭眼、低表情幅度的至多 `max_neutral_keyframes` 帧入 **`Neutral Bank`**；
       - 精选抬眉/皱眉/大笑/眯眼峰值清晰帧入 **`Expression Bank`**；
     - **身份一致校验与 D65/ACEScg 校准**：剔除低分辨率（`< 64×64`）与离群人物帧（`NEG-FT05`），并经 [`aces_color.py`](../../../python/synapse/style/aces_color.py) 转换至线性 ACEScg 工作空间。
  2. 新增 `` `tests/test_face_tex_ingest.py` ``：覆盖 `G-FT03`（60 帧合成视频注入模糊/遮挡/眼镜/峰值表情帧，验证双 Bank 分流与遮挡剔除率 `>= 95%`）及 `NEG-FT05`（无人脸/过小人脸抛 `ContractValidationError(10)`）。
- **验收命令**: `pytest tests/test_face_tex_ingest.py -v`

<a id="pr-ft05"></a>
### `PR-FT05`: 纯 CPU 商业合规 3DMM 头部拟合与多帧身份锁定 BA (`fitting.py` 经典轨)
- **分支**: `feat/ft05-cpu-commercial-3dmm-fitting-ba` · 预估 ~540 行 · 1.5d
- **核心交付**:
  1. 新增 `` `python/synapse/recon/face_tex/fitting.py` ``：
     - 定义统一 `FaceFittingBackend` 协议与 `FACE_FITTING_REGISTRY`；
     - 实装 **`landmark_pca_ba`（100% 商用纯 CPU 基线）**：
       - 阶段 A：基于弱透视 / DLT + Levenberg-Marquardt PnP 对每帧求解初始相机姿态 `[R_t | t_t]` 与等效焦距；
       - 阶段 B：**多帧联合束平差（Multi-Frame Identity-Locked Bundle Adjustment）**——在 `dervgen_head_v1` 商业 PCA 形状基（$B_{\text{id}}$）与表情基（$B_{\text{exp}}$，对齐 `ARKit52` 主成分）上，强制所有帧共享单一身份向量 $\beta_{\text{id}}$，交替求解全局 $\beta_{\text{id}}$、逐帧姿态 $[R_t|t_t]$、逐帧表情 $\psi_t$（视频模式附加时序二阶平滑正则）与逐帧 2 阶 SH 环境光照 $\gamma_t$；
       - 输出逐帧贴合 3D 顶点 `posed_vertices`、面法线、投影矩阵及每帧重投影像素误差 `reproj_err_px`。
  2. 新增 `` `tests/test_face_tex_fitting_cpu.py` ``：使用已知 GT 姿态/形变/表情的多视角合成关键点检验多帧 BA 收敛精度（重投影误差 `< 1.5 px`、跨帧 $\beta_{\text{id}}$ 一致性误差 `< 1e-4`）。
- **验收命令**: `pytest tests/test_face_tex_fitting_cpu.py -v && mypy --strict python/synapse/recon/face_tex/fitting.py`

<a id="pr-ft06"></a>
### `PR-FT06`: GPU SOTA 头部拟合适配器 (`MediaPipe-BA` / `MICA+SMIRK` / `VHAP-FLAME`)
- **分支**: `feat/ft06-gpu-sota-face-fitting-adapters` · 预估 ~460 行 · 1.5d
- **核心交付**:
  1. 扩展 `` `python/synapse/recon/face_tex/fitting.py` `` 注册 3 个 GPU 适配器（支持 `dervgen_serving` HTTP 端点或进程内函数级懒加载推理，缺失权重严格 Fail-Closed 抛 `BackendUnavailableError(30)`，`NEG-FT02`）：
     - `mediapipe_ba`（`commercial_allowed=True`）：消费 MediaPipe 478 密集 3D 关键点 + 52 ARKit 权重驱动 `dervgen_head_v1` / `mpfb2_head` 高精多帧 BA；
     - `mica_smirk`（`commercial_allowed=False`）：单图度量身份 + 精准表情 `flame_2023` 回归适配；
     - `vhap_flame`（`commercial_allowed=False`）：多视角/视频联合光度 + 关键点 `flame_2023` BA 适配（自动标记内部工作空间 `uv_space="flame_2023"`，由下游自动经 `UVTransferLUT` 迁至目标空间）。
  2. 新增 `` `tests/test_face_tex_fitting_gpu_adapters.py` ``：基于 Mock Transport 验证全部协议字段往返、缺失服务严格退 `30`（`NEG-FT02`）及 `--commercial-only` 硬拦截 `mica_smirk`/`vhap_flame` 退 `10`（`NEG-FT01`）。
- **验收命令**: `pytest tests/test_face_tex_fitting_gpu_adapters.py -v`

---

<a id="m84"></a>
## 5. M84 (Wave 71)：多视角光度 UV 烘焙、皮肤去光照与全套 PBR/动态皱纹分解 (`PR-FT07 ~ PR-FT09`)

<a id="pr-ft07"></a>
### `PR-FT07`: 可见性加权多视角光度 UV 投影、拉普拉斯金字塔融合与视频亚像素超分
- **分支**: `feat/ft07-multiview-photometric-uv-bake` · 预估 ~580 行 · 2.0d
- **核心交付**:
  1. 新增 `` `python/synapse/recon/face_tex/uv_bake.py` ``：
     - **向量化逆向 UV 栅格投影 (`project_frame_to_uv`)**：在目标 UV 分辨率（`1K/2K/4K`）下，利用预烘焙 UV 网格重心坐标获取每个纹素的 3D 位置与世界法线 $\mathbf{n}_t(u,v)$，投影至帧 $t$ 图像平面做双线性采样；
     - **四维可见性置信权重 $W_t(u,v)$**：
       1. Z-Buffer 深度自遮挡剔除（防止鼻梁像素穿透到对侧脸颊）；
       2. 掠射角衰减 $\max(0, \mathbf{n}_t \cdot \mathbf{v}_t)^\alpha$（$\alpha = 2.5$）；
       3. 19 类人脸语义洁净皮肤掩码权重（眼镜/刘海/手部权重置 0）；
       4. 帧清晰度权重 × 过曝高光/死黑惩罚因子；
     - **拉普拉斯金字塔多频段无缝 UV 融合 (`fuse_multiview_uv_laplacian`)**：直接复用 [`synapse/render_core/pyramid.py`](../../../python/synapse/render_core/pyramid.py) 对低频曝光/白平衡做平滑过渡、高频皮肤纹理优先取最清晰近正面视角；
     - **视频多帧亚像素 UV 超分对齐 (`super_resolve_video_uv`)**：对视频 `Neutral Bank` 多帧反投残差执行鲁棒中值/Huber 融合与高频细节锐化，输出 `raw_baked_uv`、`visibility_mask`、`normal_world_uv` 与每纹素主视角索引图。
  2. 新增 `` `tests/test_face_tex_uv_bake.py` ``：覆盖 `G-FT04`（用合成 5 视角头部渲染输入反投烘焙，验证 Z-Buffer 剔除穿帮、接缝梯度相对硬拼接降低 `>= 40%`、单侧眼镜遮挡被另一视角无痕补回）。
- **验收命令**: `pytest tests/test_face_tex_uv_bake.py -v && python tools/import_dag_guard.py --check`

<a id="pr-ft08"></a>
### `PR-FT08`: 皮肤色团约束 SH2 去光照、双侧对称/Poisson UV 补全与经典全 PBR 分解
- **分支**: `feat/ft08-skin-delight-and-classical-pbr` · 预估 ~560 行 · 2.0d
- **核心交付**:
  1. 新增 `` `python/synapse/recon/face_tex/delight_pbr.py` ``（分析/经典轨，100% 商用纯 CPU 可运行）：
     - **皮肤色团约束 SH2 去光照 (`delight_facial_uv_analytical`)**：扩展 [`synapse/recon/delight.py`](../../../python/synapse/recon/delight.py)——在 UV 空间联合所有帧的拟合球谐系数 $\gamma_t$ 与法线 $\mathbf{n}_t(u,v)$，引入皮肤黑色素/血红蛋白色度边界约束抑制高光油点与硬鼻影，恢复物理线性 `albedo`；
     - **高置信可见区保护 + 双侧对称/Poisson UV 补全 (`complete_occluded_uv_classical`)**：在 $1 - M_{\text{vis}}$ 盲区优先做左右脸解剖对称镜像 + 边界环 CIE LAB 色彩匹配（复用 `synapse.composite.border_ring_lab_match`）+ 迭代泊松/拉普拉斯扩散补全耳后、发际线与颈部，**严格保持 $M_{\text{vis}} > 0.85$ 可见区像素不变（`NEG-FT03`）**；
     - **全套皮肤 PBR 分析分解 (`decompose_skin_pbr_classical`)**：
       - 产出 `normal`（宏/中观切空间法线）与 `micro_normal`（高频毛孔残差微法线，并调用 [`_compute_toksvig_and_wrinkle_from_normals`](../../../python/synapse/recon/_human_materials.py) 计算 **Toksvig 方差**）；
       - 产出 `roughness`（解剖 T 区/面颊/眉须先验 + 局部高光方差 + Toksvig 补偿）、`specular`（皮脂双叶权重）、`ao_cavity`（微孔隙/皱褶腔体遮蔽）、`displacement`（Frankot-Chellappa 频域泊松法线积分高度图）、`thickness`（反转法线射线厚度 + 耳/眼睑解剖先验）与 `fuzz_mask`（面颊/下颌毳毛先验掩码）。
  2. 新增 `` `tests/test_face_tex_delight_classical.py` ``：覆盖 `G-FT05`（左强光 vs 右强光合成输入重建 Albedo 验证 `light_flip_albedo_delta_e00 <= 4.5`，远优于直接投影）、`NEG-FT03`（高置信可见区 $\Delta E_{00} \le 1.5$）及全部 9 通道物理数值域与法线单位长断言。
- **验收命令**: `pytest tests/test_face_tex_delight_classical.py -v`

<a id="pr-ft09"></a>
### `PR-FT09`: 神经去光照/UV 补全/微毛孔增强轨、视频动态皱纹提取与眼眸虹膜子包
- **分支**: `feat/ft09-neural-pbr-wrinkles-and-eye-pack` · 预估 ~540 行 · 2.0d
- **核心交付**:
  1. 扩展 `` `python/synapse/recon/face_tex/delight_pbr.py` ``：
     - **神经去光照与掩码约束 UV 补全适配**：对接 `iclight_face_delight` / `DiffusionRenderer` 与 `controlnet_uv_inpaint` / `ffhq_uv_inpaint`（经 `dervgen_serving` 或懒加载权重，缺失严格退 `30`），强制使用拉普拉斯边界融合锁定 $M_{\text{vis}} > 0.85$ 可见区不漂移（`NEG-FT03`）；
     - **神经 2K/4K 皮肤 PBR 与微毛孔法线增强适配**：对接 `skin_pbr_commercial` / `hifi3d_pbr_skin` 推理端点，增强毛孔高频 `micro_normal` / `displacement` / `roughness` 细节；
     - **视频表情差分动态皱纹提取 (`extract_video_dynamic_wrinkles`)**：将 `Expression Bank` 各峰值表情帧反投至规范 UV，扣除中性 `Neutral Bank` 基准后在额头、眉间、眼角鱼尾纹与法令纹解剖 ROI 提取高频皱纹法线与凹凸残差，打包为绑定 `ARKit52` 通道的 `DynamicWrinkleBank`（单图自动回退 `wrinkle_source="prior"`）；
     - **眼眸去角膜高光虹膜提取 (`extract_eye_iris_subpack`)**：裁剪左右眼 ROI → 定位巩膜/虹膜/瞳孔同心圆 → 检测并剔除窗户/环形灯角膜亮斑（De-glint，极坐标对称修补）→ 导出 `EyeTextureSubPack`（`iris_detail`, `eye_iris_depth`, `eye_limbus_darkening`）。
  2. 新增 `` `tests/test_face_tex_neural_wrinkle_eye.py` ``：覆盖 `G-FT06`（合成表情视频动态皱纹相关系数 `>= 0.80`；合成角膜亮斑去高光能量下降 `>= 80%`）及神经适配器的 `NEG-FT01`/`NEG-FT02`/`NEG-FT03` 校验。
- **验收命令**: `pytest tests/test_face_tex_neural_wrinkle_eye.py -v && mypy --strict python/synapse/recon/face_tex/delight_pbr.py`

---

<a id="m85"></a>
## 6. M85 (Wave 72)：引擎打包、端到端管线与 CLI/Stage/Serving 闭环 (`PR-FT10 ~ PR-FT11`)

<a id="pr-ft10"></a>
### `PR-FT10`: 16px Gutter 扩边、`MaterialIR v2`/EXR/GLB 打包器与 `FaceTexturePipeline`
- **分支**: `feat/ft10-material-ir-packager-and-pipeline` · 预估 ~540 行 · 1.5d
- **核心交付**:
  1. 新增 `` `python/synapse/recon/face_tex/packager.py` ``：
     - **16px Pull-Push 边缘扩边 (`dilate_uv_gutter`)**：向量化多尺度跳扩散填充 UV 岛外边缘，消除 Mipmap 黑缝；
     - **打包前物理健康闸 (`validate_facial_pbr_pack`)**：严格校验无 `NaN/Inf`、皮肤 Albedo 范围、法线单位长（违规抛 `QualityGateError(40)`，`NEG-FT04`）；
     - **多格式输出**：写出 8/16-bit PNG + 可选线性 ACEScg 16F OpenEXR + 100% 对齐 `aether/asset_ir/material_ir.h` 的 `material_ir_v2.json`（含 `kSkin` 全部 10 贴图引用、`Toksvig` 补偿、`specular_dual_lobe_mix`、`wrinkle_tension_weight` 与 `kEye` 虹膜参数）+ 含全量 SHA256 的 `face_tex_manifest.json`；
     - **`ComposableHuman` `.glb` 头部无缝挂接 (`attach_facial_pbr_to_human_glb`)**：读取目标数字人 `.glb`，更新 `body_skin` 与 `eye` 材质贴图与 `RFC 0091` 扩展属性，并支持颈部边界环 CIE LAB 色彩过渡对齐。
  2. 新增 `` `python/synapse/recon/face_tex/pipeline.py` ``：
     - `FaceTexturePipeline(config).run(input_source)`：串联 `Stage 1 (ingest) → Stage 2 (fitting) → Stage 3 (uv_bake) → Stage 4 (delight_pbr + wrinkles + eye) → Stage 5 (transfer + package)`，完整记录逐阶段耗时与质量自检报告。
  3. 新增 `` `tests/test_face_tex_pipeline.py` ``：覆盖 `G-FT01` 与 `NEG-FT04`，在单图、多视角、视频三种模态下端到端跑通 `cpu_classical` 配方，校验 `material_ir_v2.json` 全字段与 `.glb` 挂接往返解析。
- **验收命令**: `pytest tests/test_face_tex_pipeline.py -v`

<a id="pr-ft11"></a>
### `PR-FT11`: `synapse recon face-texture` CLI、`JobBundleWorker` Stage、`dervgen_serving` 与守卫接线
- **分支**: `feat/ft11-face-tex-cli-stage-and-serving` · 预估 ~460 行 · 1.5d
- **核心交付**:
  1. 在 [`python/synapse/cli/_recon.py`](../../../python/synapse/cli/_recon.py) 新增 `synapse recon face-texture` 子命令（参数：`--input`, `--mode`, `--recipe`, `--uv-space`, `--resolution`, `--normal-convention`, `--commercial-only`, `--extract-wrinkles`, `--extract-eye`, `--export-exr`, `--attach-glb`, `--output`, `--json`），严格遵循确定性退出码（`0/10/20/30/40`）与纯 JSON stdout（含 `"agent_fix_hint"`）；
  2. 在 [`python/synapse/pipeline/stages/recon.py`](../../../python/synapse/pipeline/stages/recon.py) 注册无状态 `face_texture_recon` JobBundle Stage，供 `render-farm` / `foundary` / `grand-studio` 通过 `RFC 0039` 协议单步调用；
  3. 在 [`python/dervgen_serving/studio_adapters.py`](../../../python/dervgen_serving/studio_adapters.py) 扩展注册受 `VRAMBudgetManager` LRU 托管的 5 个无状态 GPU 推理路由（`face_parsing`, `face_flame_fit`, `face_uv_inpaint`, `face_pbr_decompose`, `face_delight_iclight`），缺失真实 checkpoint 时严格返回 `503` / 触发 `BackendUnavailableError(30)`；
  4. 在 [`tools/wire_guard.py`](../../../tools/wire_guard.py) 增补 `FaceTexRecon-v1` 契约守卫检查（校验 `FACE_TEX_MODEL_PROFILES` 与 `dervgen_serving` 路由及 `MaterialIR v2` 键名一致性）；
  5. 新增 `` `tests/test_face_tex_cli_and_stage.py` ``：覆盖 CLI `--json` 全套退出码、`JobBundleWorker` 单步运行与 `dervgen_serving` 路由契约。
- **验收命令**: `pytest tests/test_face_tex_cli_and_stage.py -v && python tools/import_dag_guard.py --check && python tools/wire_guard.py --check`

---

<a id="m86"></a>
## 7. M86 (Wave 73)：`FaceTexBench-v1` 重打光基准、HTML 仪表盘、Colab GPU 验证与 `v7.3.0` 封板 (`PR-FT12 ~ PR-FT14`)

<a id="pr-ft12"></a>
### `PR-FT12`: `FaceTexBench-v1` 清单、多光照重打光基准与统一执行器
- **分支**: `feat/ft12-face-tex-bench-and-runner` · 预估 ~560 行 · 1.5d
- **核心交付**:
  1. 新增 Tier-3 `` `python/synapse/bench/face_tex_bench.py` ``（对标 [`recon_bench.py`](../../../python/synapse/bench/recon_bench.py)）：
     - 定义 `FaceTexBenchTier = Literal["tier_f1_procedural_gt", "tier_f2_studio_lightstage", "tier_f3_occlusion_stress", "tier_f4_wrinkle_and_transfer"]`、`FaceTexBenchSuiteMode = Literal["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"]`；
     - 内置 100% 离线确定性 `F1` 4 肤色程序化 GT 头模与多光源渲染生成器（左强光、右强光、中性影棚光、3 点重打光真值、60 帧转头+表情视频）；
     - 实装 `FaceTexGatePolicy`（Hard Gate + Baseline Delta Gate，核心锁死 `light_flip_albedo_delta_e00`、`uv_seam_discontinuity_ratio`、`transfer_normal_err_deg` 与 `material_ir_v2_contract_pass`）。
  2. 新增 `` `benchmarks/face_tex_bench/manifest_v1.json` ``、`` `benchmarks/face_tex_bench/README.md` `` 与 `` `scripts/run_face_tex_bench.py` ``；
  3. 在 [`justfile`](../../../justfile) 新增对称目标：`just face-tex-bench-fast`（`< 20s` CPU）、`just face-tex-bench-replay`、`just face-tex-bench-weekly`；
  4. 新增 `` `tests/test_face_tex_bench.py` ``：覆盖 `fast` 模式 `< 20s` 跑通、注入退化基线触发 `ExitCode=40`、缺失资产触发 `20`。
- **验收命令**: `just face-tex-bench-fast && pytest tests/test_face_tex_bench.py -v`

<a id="pr-ft13"></a>
### `PR-FT13`: 自包含 HTML 仪表盘（5 维雷达 + 10 通道图集矩阵 + 重打光对比带）与 Traceboard 导出
- **分支**: `feat/ft13-face-tex-html-dashboard-and-traceboard` · 预估 ~460 行 · 1.0d
- **核心交付**:
  1. 新增 Tier-3 `` `python/synapse/bench/face_tex_report.py` ``：
     - `render_face_tex_bench_html(scorecards, comparison, output_path=...)`：零外部依赖单文件 HTML，包含：
       1. **5 维内联 SVG 雷达图**（`Photometric & ID` / `Delighting & Relight` / `Physical & Micro-Detail` / `UV Seam & Wrinkles` / `Engine Readiness`）；
       2. **10+1 通道 UV 贴图预览矩阵**（Albedo / Normal / Micro-Normal / Roughness / Specular / AO / Displacement / Thickness / Fuzz / Dynamic Wrinkle / Iris）；
       3. **3 光源重打光对比图带**（左强光输入 vs 右强光输入 vs 新 3 点光源重打光 GT/Pred 对比）；
       4. **配方消融对比表**（`cpu_classical` vs `gpu_commercial` vs `gpu_sota_research`）；
     - `export_face_tex_scorecard_to_traceboard(scorecard, log_dir)`：写出 `face_tex_bench/*` 标量事件至 `.tbevt`。
  2. 新增 `` `tests/test_face_tex_report.py` ``：覆盖 HTML 自包含性（零外链 CDN）、10 通道图集渲染与 Traceboard 安全降级。
- **验收命令**: `pytest tests/test_face_tex_report.py -v`

<a id="pr-ft14"></a>
### `PR-FT14`: Colab GPU 调度包装器、全量反作弊负向套件与 `Release v7.3.0` 封板
- **分支**: `chore/ft14-colab-gpu-anticheat-and-v730-seal` · 预估 ~400 行 · 1.0d
- **核心交付**:
  1. 新增 `` `scripts/run_face_tex_bench_nightly_gpu.py` ``（复用 `run_recon_bench_nightly_gpu.py` 的 `--skip-if-unchanged`、`VRAMBudgetManager` 批处理与 `finally` 强清凭据 + `colab stop` 防空转护栏，`NEG-FT07`）；
  2. 在 Colab GPU 实测锚定真实基线并回填 `` `benchmarks/face_tex_bench/baseline_v1.json` ``；
  3. 新增 `` `tests/test_face_tex_anticheat.py` `` 集中固化全部 7 条负向防作弊红线（`NEG-FT01 ~ NEG-FT07`）与 8 条正向门禁（`G-FT01 ~ G-FT08`）；
  4. 回填 [`SYN-RFC-0072`](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) §9.3 状态并更新文档索引，在 `ubuntu24` 跑通全量 Tier-1 门禁封板 **`Release v7.3.0`**。
- **验收命令**:
  ```bash
  # ubuntu24 全量封板回归
  pytest tests/ -m 'not slow' -n auto -q
  just py-lint
  mypy --strict python/synapse tests/ scripts/ tools/
  python tools/import_dag_guard.py --check
  python tools/wire_guard.py --check
  python scripts/check_doc_links.py
  just face-tex-bench-fast
  ```

---

## 8. 风险、技术难点与工程对策表

| 风险项 | 影响级别 | 触发场景 | 工程缓解与兜底对策 |
|---|:---:|---|---|
| **非商用模型许可误入商业交付** | `P0` | 用户未注意将 `FLAME` / `FFHQ-UV` / `InsightFace` 用于商业资产 | `profiles.py` 强标注 `commercial_allowed`；`--commercial-only` 在配置校验期即抛 `ContractValidationError(10)`（`NEG-FT01`）；默认商用轨全程仅依赖 `Apache-2.0 / MIT / CC0` |
| **扩散 UV 补全篡改原图五官身份** | `P0` | 单图输入盲区较大，神经补全溢入眼鼻唇可见区域 | 强制在 $M_{\text{vis}} > 0.85$ 区域硬锁光度去光照像素，仅在过渡环带做拉普拉斯羽化，并由 `NEG-FT03` 单测卡死可见区 $\Delta E_{00} \le 1.5$ |
| **强侧光/油光烘死进 Albedo** | `P0` | 室内单侧强光或闪光灯直射导致鼻影/额头反光残留 | 分析轨采用色团约束 SH2 + 高光分离，GPU 轨接入 `IC-Light`/`DiffusionRenderer`，并以 `FaceTexBench-v1` 双侧换光一致性 `light_flip_albedo_delta_e00 <= 3.5` 守门 |
| **单卡 16GB T4/L4 显存 OOM** | `P1` | 同时加载解析 + 3D 拟合 + 去光照 + UV Inpaint + 4K PBR 合成 | 全程依托 `dervgen_serving` `VRAMBudgetManager` 单卡按阶段 LRU 换入换出；4K 贴图采用 1024 分块/瓦片（Tiled）处理，确保峰值显存 `<= 14 GB` |
| **跨拓扑迁移导致法线朝向错乱** | `P1` | 从 `flame_2023` 迁移到 `dervgen_head_v1` 或 `metahuman_compat` 时 UV 岛朝向旋转 | `UVTransferLUT` 预存逐纹素切空间局部旋转矩阵 $(\cos\Delta\theta, \sin\Delta\theta)$，对法线/微法线/动态皱纹自动旋正并重归一，由 `NEG-FT06` 强制检验 |

---

## 9. 门禁与负向红线核对总表 (`Closure Verification Matrix`)

| 验收项 | 覆盖 PR | 验证方式 | 状态 |
|---|---|---|:---:|
| `G-FT01` `FacialPBRPack` 与 `MaterialIR v2` 10+1 通道对齐 | `PR-FT01`, `PR-FT10` | `test_face_tex_schemas.py` + `test_face_tex_pipeline.py` | ✅ |
| `G-FT02` 跨拓扑 UV 迁移与切空间法线旋正 (`<= 1.5°`) | `PR-FT02` | `test_face_tex_topology.py` | ✅ |
| `G-FT03` 三模态摄取、19 类解析与双 Bank 关键帧分流 | `PR-FT04` | `test_face_tex_ingest.py` | ✅ |
| `G-FT04` 多视角 UV 烘焙、接缝降噪 `>= 40%` 与 16px Gutter | `PR-FT07`, `PR-FT10` | `test_face_tex_uv_bake.py` + `test_face_tex_pipeline.py` | ✅ |
| `G-FT05` 去光照换光不变性 (`light_flip_albedo_delta_e00`) | `PR-FT03`, `PR-FT08` | `test_face_tex_delight_classical.py` + `face-tex-bench-fast` | ✅ |
| `G-FT06` 视频表情差分动态皱纹与眼眸去角膜高光 | `PR-FT09` | `test_face_tex_neural_wrinkle_eye.py` | ✅ |
| `G-FT07` `< 20s` PR Fast Gate、HTML 仪表盘与 Traceboard | `PR-FT12`, `PR-FT13` | `just face-tex-bench-fast` + `test_face_tex_report.py` | ✅ |
| `G-FT08` 全套 Lint / Mypy / DAG / Wire / 链接门禁 | 全 PR / `PR-FT14` | `just py-lint && mypy --strict && import_dag_guard && check_doc_links` | ✅ |
| `NEG-FT01 ~ NEG-FT07` 7 项负向防作弊红线 | `PR-FT01..14` | `test_face_tex_anticheat.py` 集中回归 | ✅ |

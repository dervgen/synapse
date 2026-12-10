---
type: Implementation
title: "PLAN-GNM-HEAD-INTEGRATION (v2.0): Google GNM (gnm-v3) 商用 SOTA 人头接入可落地实施计划 (PR-GNM01 ~ PR-GNM07)"
description: "基于 PR #415 深度源码评审与 Layer-B 详细设计，严格遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则，将 Google GNM Head v3.0 (Apache-2.0) 接入拆解为 3 Waves 共 7 个高内聚原子 PR（PR-GNM01 ~ PR-GNM07），覆盖声明式 Recipe 解耦、纯 NumPy LBS 运行时与 UV 拆角、分组正则 BA 与光栅加速、dervgen_serving 精修、FaceTexBench-v2 无偏消融、UDIM 1002–1007 口腔眼眸 GLB / Viseme 驱动及真权重实测裁决。"
tags: [synapse, plan, gnm, facial_texture, face_reconstruction, 3dmm, lbs, udim, viseme, serving, benchmark]
status: completed
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2028-12-09T00:00:00Z
related_repos: [synapse]
sources:
  - resource: "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
    title: "SYN-RFC-0072 (v1.3): FaceTexRecon-v1 含 §10 GNM-v3 增补"
  - resource: "DESIGN_GNM_HEAD_INTEGRATION.md"
    title: "DESIGN-SYN-0072-GNM: Google GNM-v3 人头接入详细工程设计"
  - resource: "REVIEW-PR415-GNM-HEAD-INTEGRATION.md"
    title: "REVIEW-PR415: PR #415 深度拆解与架构评审报告"
---
# Google GNM (`gnm-v3`) 人头模型接入可落地实施计划 (`v2.0` · `PR-GNM01 ~ PR-GNM07`)

- **计划版本**: `v2.0`（承接 [REVIEW-PR415](../audits/REVIEW-PR415-GNM-HEAD-INTEGRATION.md) 全部 15 项改进，由 `v1.0` 4 张超载 PR 精炼重构为 **3 Waves · 7 张原子 PR**）
- **基线起点**: `dervgen/synapse` @ `f43462d`（`v7.2.0` + `PR #413` + `PR #414` + `PR #415`）
- **三层治理导航**:
  - **Layer A (RFC 契约)**: [SYN-RFC-0072 §10 (`v1.3`)](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md#gnm-v3-addendum)
  - **Layer B (详细设计)**: [DESIGN_GNM_HEAD_INTEGRATION.md](../../DESIGN_GNM_HEAD_INTEGRATION.md)（全部数据结构、数学公式、UV/Chirality/UDIM 契约与 `NEG-FT10` 细则以此为准）
  - **前序评审**: [REVIEW-PR415-GNM-HEAD-INTEGRATION.md](../audits/REVIEW-PR415-GNM-HEAD-INTEGRATION.md)
  - **协同计划**: [PLAN-M88-M91 (`PR-M89-05` / `PR-M90-03` · `ADR-M88-08` Track B 实拍数据协同)](plan-pipeline-eval-and-dataset-closure.md)
- **结项与跨仓晋升指针**: 7/7 原子 PR 已合入（含 `#435` / `#441` 真权重实测封板），并正式晋升为生态 **`RFC 0127`**（跨仓人头 PBR/GNM 规范）。
- **交付规模**: **3 个 Wave · 7 张单仓原子 PR（`PR-GNM01 ~ PR-GNM07`，每张 `320–580` 行，100% 收敛在 `synapse` 仓库）**

> [!IMPORTANT]
> **执行铁律（对齐 `all-overview/rfcs/GOVERNANCE.md §10` & [AGENTS.md](../../../AGENTS.md)）**：
> 1. **Tier Q1 单仓隔离红线**：在 `PR-GNM07` 产出真实权重量化收益报告与商用 SPDX 净室核验前，**严禁**向 `aether` / `fulgur` / `caelum-core` / `foundary` / `asset-forge` 提交跨仓 Schema、枚举或路由修改。
> 2. **零新增核心依赖与零 Pickle (`R-PY-01` / `S301`)**：[pyproject.toml](../../../pyproject.toml) 根依赖保持 `[numpy, pydantic]`；GNM 前向推理与 BA 纯 NumPy 实现；全部 `.npz` 严禁 `allow_pickle=True`（须走 `zipfile` + `np.lib.format.read_array(..., allow_pickle=False)`）。
> 3. **权重不入 Git & 严格 Fail-Closed (`NEG-FT10`)**：`gnm_head.npz`（`53,328,601` B，SHA256 `61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb`）绝不入 Git；本地/CAS 缺失或 SHA256 失配必抛 `AssetNotFoundError (ExitCode 20)`；`dervgen_serving` / `gnm_pytorch` 不可达必抛 `BackendUnavailableError (ExitCode 30)`，严禁静默退回 `dervgen_head_v1` 椭球。
> 4. **净室许可隔离 (`R-LIC-01` / `NEG-FT01`)**：`google/GNM` 与 `google/gnm-v3/v3_0/gnm_head.npz` 为 `Apache-2.0 (commercial_allowed=True)`；严禁将 FFHQ 衍生 `CC BY-NC-SA` 纹理接入 `cpu_gnm` / `gpu_commercial_gnm`。
> 5. **Worktree + Tier-1 全绿门禁 (`R-GIT-01`~`03`)**：每张 PR 须在独立 `git worktree` 开发，合入前于 `ubuntu24` 自跑 `ruff check/format`、`mypy --strict`、`import_dag_guard.py --check`、`wire_guard.py --check`、`check_doc_links.py` 及受影响全量单测（忽略 GitHub Actions CI 状态）。
> 6. **文档链接卫生**：尚未创建的新文件路径在文档中以反引号标注，确保 `scripts/check_doc_links.py` 始终 `0 broken`。

---

## §1 全局依赖拓扑与并行排期 (`Global Dependency DAG`)

```mermaid
flowchart LR
    classDef w1 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef w2 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef w3 fill:#7c2d12,stroke:#f97316,color:#fff7ed
    classDef ext fill:#374151,stroke:#9ca3af,color:#f3f4f6

    subgraph W1["Wave 1: 契约解耦、重心接口与纯 NumPy GNM 运行时"]
        G01["PR-GNM01 (~480L)<br/>Schema/RecipeSpec 解耦<br/>重心关键点 + CLI/Stage/Sanitizer"]:::w1
        G02["PR-GNM02 (~580L)<br/>GnmHeadModel 纯NumPy运行时<br/>4关节LBS + UV拆角 + V轴修复 + BVH LUT"]:::w1
    end

    subgraph W2["Wave 2: 多帧分组正则 BA、光栅加速与 Serving 精修"]
        G03["PR-GNM03 (~520L)<br/>GnmNumpyBaFitter (活跃子空间+规范锁)<br/>+ StaticUVRasterCache 10-30x 加速"]:::w2
        G04["PR-GNM04 (~460L)<br/>dervgen_serving face_gnm_fit<br/>+ ServingFaceFitter 图像/相机传输 + gnm_pytorch"]:::w2
    end

    subgraph W3["Wave 3: 无偏基准消融、口腔眼眸 GLB/Viseme 与真权重裁决"]
        G05["PR-GNM05 (~500L)<br/>FaceTexBench-v2 无偏消融 + Silhouette IoU<br/>+ gnm_v3 GT + fetch_gnm_assets + NEG-FT10"]:::w3
        G06["PR-GNM06 (~540L)<br/>UDIM 1002..1007 口腔眼眸 GLB<br/>+ Viseme15/ARKit52 <-> GNM 383 块标定"]:::w3
        G07["PR-GNM07 (~320L)<br/>ubuntu24 + Colab 真权重实测基线<br/>+ 技能同步 + Tier Q1 跨仓晋升裁决报告"]:::w3
    end

    M89["外部协同 (可选增强)<br/>PLAN-M88-M91 PR-M89-05/M90-03<br/>Track B 实拍数据加载器"]:::ext

    G01 --> G02 --> G03 --> G04 --> G05 --> G07
    G02 --> G06 --> G07
    G03 --> G05
    M89 -. "Track B 真图增强" .-> G07
```

> **并行加速窗口**：`PR-GNM02` 合入后，**`PR-GNM03`（拟合 + 烘焙加速）** 与 **`PR-GNM06`（口腔眼眸 GLB + Viseme 舌颌驱动）** 可完全并行推进；`PR-GNM03` 合入后，**`PR-GNM04`（Serving）** 与 **`PR-GNM05`（FaceTexBench-v2 CPU 引擎部分）** 亦可并行展开。总工期并发约 **6–8 个工作日**（串行约 **11 人日**）。

---

## §2 7 张原子 PR 总览矩阵 (`PR-GNM01 ~ PR-GNM07`)

| PR 编号 | Wave | 建议 Worktree 分支名 | 前置依赖 | 预估规模 | 工时 | 核心交付摘要 | 关键门禁 | 状态 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| **[`PR-GNM01`](#pr-gnm01)** | W1 | `feat/gnm-01-schemas-recipes-barycentric` | `f43462d` | ~480 行 | 1.0d | `gnm_v3` Schema/Profile、声明式 `FaceTexRecipeSpec`（消除 4 处 `if/else`）、`CanonicalHeadTemplate.evaluate_landmarks()`、CLI/Stage/Sanitizer、`package-data` | `test_face_tex_schemas.py` + `test_face_tex_cli_and_stage.py` | ✅ 已合入 (#419) |
| **[`PR-GNM02`](#pr-gnm02)** | W1 | `feat/gnm-02-numpy-runtime-uv-seam-bvh` | `PR-GNM01` | ~580 行 | 2.0d | `gnm_model.py`（安全 NPZ 读取、4 关节 LBS + pose correctives、UDIM 拆角 `12,608` 顶点、0-based 68 点、46 组 Chirality 掩码）、V 轴 SSOT 修复、BVH + `k=12` `UVTransferLUT` | `test_face_tex_gnm_model.py` + `G-FT02` (`>=38 dB` / `<=1.5°`) | ✅ 已合入 (#423) |
| **[`PR-GNM03`](#pr-gnm03)** | W2 | `feat/gnm-03-grouped-ba-and-uv-cache` | `PR-GNM02` | ~520 行 | 1.5d | `GnmNumpyBaFitter`（活跃子空间冻结、规范自由度锁、精确透视雅可比、向量化 `einsum`）、`StaticUVRasterCache` 10–30× 烘焙加速、`FaceFrameFit` 关节扩展 | `test_face_tex_gnm_fitting.py` (`reproj < 1.5 px`) | ✅ 已合入 (#426) |
| **[`PR-GNM04`](#pr-gnm04)** | W2 | `feat/gnm-04-serving-face-gnm-fit` | `PR-GNM03` | ~460 行 | 1.5d | `dervgen_serving` `face_gnm_fit` 路由 + `strict_real_3d` 原生 runner + 可选 `gnm_pytorch` 轮廓/光度精修、`ServingFaceFitter` 图像/掩码/相机传输与硬化测试同步 | `test_face_tex_gnm_serving.py` + `test_atlas_p0_p1_hardening.py` | ✅ 已合入 (#427) |
| **[`PR-GNM05`](#pr-gnm05)** | W3 | `feat/gnm-05-bench-v2-unbiased-ablation` | `PR-GNM03`, `PR-GNM04` | ~500 行 | 1.5d | `FaceTexBench-v2` `cpu_gnm`/`gpu_commercial_gnm`、跨拓扑 LUT 对齐、`fitted_silhouette_iou`、`gnm_v3` GT 轨、`scripts/fetch_gnm_assets.py`、`justfile` 与 `NEG-FT10` 套件 | `test_face_tex_gnm_bench.py` + `test_face_tex_anticheat.py` | ✅ 已合入 (#429) |
| **[`PR-GNM06`](#pr-gnm06)** | W3 | `feat/gnm-06-oral-ocular-glb-and-viseme` | `PR-GNM02` | ~540 行 | 2.0d | UDIM `1002..1007` 7-Primitive 口腔眼眸 GLB（UV 归零 + `MaterialIR v2` 零改 `aether`）+ `gnm_rig_bridge.py` 5 块隔离 `Viseme15/ARKit52 <-> GNM 383` 标定与 `viseme_performance.py` 联动 | `test_gnm_oral_ocular_glb.py` (`NEG-FT10h` 零串扰) | ✅ 已合入 (#433) |
| **[`PR-GNM07`](#pr-gnm07)** | W3 | `chore/gnm-07-real-weights-eval-and-gate` | `PR-GNM05`, `PR-GNM06` | ~320 行 | 1.5d | 24,820 面光栅批处理向量化提速（25–34×）、`ubuntu24` 真权重双 GT + Track B 实测固化基线、Skills 同步与 Tier Q1 跨仓晋升裁决（维持单仓隔离） | 真权重垂直切片全绿 + `NEG-FT08/10` | ✅ 已落地 (`PR-GNM07`) |

---

## §3 Wave 1 详细蓝图：契约解耦、重心接口与纯 NumPy 运行时 (`PR-GNM01 ~ PR-GNM02`)

<a id="pr-gnm01"></a>
### `PR-GNM01`: `gnm_v3` Schema / 声明式 RecipeSpec 解耦 / 重心关键点接口与 CLI-Stage 接线

- **分支**: `feat/gnm-01-schemas-recipes-barycentric` · **预估规模**: ~480 行 · **工时**: 1.0d
- **解决评审缺陷**: `RV-415-02`（重心接口前置）、`RV-415-03`（4 处 `config.recipe` 硬编码消除）、`RV-415-06`（`test_face_tex_schemas.py` 同步）、`RV-415-09`（CLI/Stage/Sanitizer 接线）、`RV-415-15`（`FaceFrameFit` 与 `package-data`）
- **涉及文件**:
  - 修改 [python/synapse/models/profiles.py](../../../python/synapse/models/profiles.py)：`FACE_TEX_MODEL_PROFILES` 注册 `"gnm_v3_head"`（`model_repo="google/gnm-v3"`, `license_id="Apache-2.0"`, `commercial_allowed=True`, `nvme_gb=0.06`, `min_vram_gb=1.5`, `outputs=("gnm_identity_253", "gnm_expr_383", "gnm_joints_4", "udim_1001_1007_mesh")`）。
  - 修改 [python/synapse/recon/face_tex/schemas.py](../../../python/synapse/recon/face_tex/schemas.py)：
    - 扩展 `CanonicalUVSpace` 加入 `"gnm_v3"`，注册 `CANONICAL_UV_SPECS["gnm_v3"]`（`license_id="Apache-2.0"`, `commercial_allowed=True`, `udim_tile=1001`, `face_core_uv_area_ratio=0.62`, `default_resolution=2048`）；
    - 扩展 `FaceTexRecipe` 加入 `"cpu_gnm"` 与 `"gpu_commercial_gnm"`，新增 `FaceTexRecipeSpec` dataclass 与 `FACE_TEX_RECIPE_SPECS` 映射表（见 [DESIGN §4.1](../../DESIGN_GNM_HEAD_INTEGRATION.md#41-声明式-facetexrecipespec根治-rv-415-03-四处-ifelse-陷阱)），更新 `RECIPE_REQUIRED_MODELS` 由 `FACE_TEX_RECIPE_SPECS` 派生；
    - 在 `FaceTexConfig` 新增 `fitting_backend: str | None = None`、`gnm_weights_path: str | None = None`；
    - 在 `FaceFrameFit` 新增向后兼容可选字段 `joint_rotations: np.ndarray | None = None`、`model_translation: np.ndarray | None = None`。
  - 修改 [python/synapse/recon/face_tex/topology.py](../../../python/synapse/recon/face_tex/topology.py)：
    - `CanonicalHeadTemplate` 新增可选字段 `landmark_bary_indices: np.ndarray | None = None`、`landmark_bary_weights: np.ndarray | None = None`；
    - 新增方法 `evaluate_landmarks(verts: np.ndarray) -> np.ndarray` 与 `evaluate_basis_at_landmarks(basis: np.ndarray) -> np.ndarray`（有重心权重按 3 点插值，无则回退 `verts[self.landmark_indices]`）；
    - 为 `build_anatomical_region_masks("gnm_v3", resolution)` 写入离线标定坐标先验（基于 [DESIGN §3.1](../../DESIGN_GNM_HEAD_INTEGRATION.md#31-坐标系左右对称-chirality-与-ibug-68-序契约-rv-415-02--rv-415-08) 12 区实测质心表），不依赖 `.npz` 即可服务 `validate_facial_pbr_pack`。
  - 修改 [python/synapse/recon/face_tex/ingest.py](../../../python/synapse/recon/face_tex/ingest.py) (`L480`)、[python/synapse/recon/face_tex/fitting.py](../../../python/synapse/recon/face_tex/fitting.py) (`L273-402, L604-609`)、[python/synapse/recon/face_tex/delight_pbr.py](../../../python/synapse/recon/face_tex/delight_pbr.py) (`L641-668`)、[python/synapse/bench/face_tex_rig.py](../../../python/synapse/bench/face_tex_rig.py) (`L1011`)、[python/synapse/bench/face_tex_ablation.py](../../../python/synapse/bench/face_tex_ablation.py) (`L477`)：
    - 全部改为查询 `FACE_TEX_RECIPE_SPECS[config.recipe]`，并把 `verts[tpl.landmark_indices]` 全部替换为 `tpl.evaluate_landmarks(verts)`（`LandmarkPcaBaFitter` 同步改用 `tpl.evaluate_basis_at_landmarks`）。
  - 修改 [python/synapse/cli/_recon.py](../../../python/synapse/cli/_recon.py) (`L1468-1485, L1674-1688`) 与 [python/synapse/pipeline/stages/recon.py](../../../python/synapse/pipeline/stages/recon.py) (`L607-620`)：增加 `--uv-space gnm_v3`、`--recipe cpu_gnm|gpu_commercial_gnm`、`--fitter`、`--gnm-weights` 及对应 Stage 参数透传。
  - 修改 [python/synapse/morph/sanitizer.py](../../../python/synapse/morph/sanitizer.py)：将 `"gnm_v3"` 与 `"gnm_v3_head"` 注册入 `COMMERCIAL_SAFE_MODELS` 与 `MORPH_MODEL_CATALOG`（`Apache-2.0`）。
  - 修改 [pyproject.toml](../../../pyproject.toml) (`L88`)：`[tool.setuptools.package-data]` 增补 `"recon/face_tex/data/*.txt"` 与 `"recon/face_tex/data/*.json"`；同步导出 [python/synapse/recon/face_tex/__init__.py](../../../python/synapse/recon/face_tex/__init__.py)。
  - 更新 [tests/test_face_tex_schemas.py](../../../tests/test_face_tex_schemas.py)（适配 5 个 `CANONICAL_UV_SPECS`、11 个 `FACE_TEX_MODEL_PROFILES`、6 商用/5 研究，新增 `cpu_gnm` / `gpu_commercial_gnm` `--commercial-only` 放行与 `FACE_TEX_RECIPE_SPECS` 路由断言）并补充重心关键点测试至 [tests/test_face_tex_topology.py](../../../tests/test_face_tex_topology.py)。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/recon/face_tex python/synapse/models/profiles.py python/synapse/cli/_recon.py python/synapse/pipeline/stages/recon.py python/synapse/morph/sanitizer.py tests/test_face_tex_schemas.py tests/test_face_tex_topology.py
  ruff format --check python/synapse/recon/face_tex python/synapse/models/profiles.py python/synapse/cli/_recon.py python/synapse/pipeline/stages/recon.py python/synapse/morph/sanitizer.py tests/test_face_tex_schemas.py tests/test_face_tex_topology.py
  mypy --strict python/synapse/recon/face_tex python/synapse/models/profiles.py python/synapse/cli/_recon.py python/synapse/pipeline/stages/recon.py python/synapse/morph/sanitizer.py tests/test_face_tex_schemas.py tests/test_face_tex_topology.py
  PYTHONPATH=python python tools/import_dag_guard.py --check && PYTHONPATH=python python tools/wire_guard.py --check
  PYTHONPATH=python pytest tests/test_face_tex_*.py tests/test_omnimorph_phase0_to_2.py -n auto -q
  ```
- **Done Definition**:
  - [ ] `cpu_gnm` / `gpu_commercial_gnm` 通过 `--commercial-only` 且不再误跌入 `gpu_sota_research`；
  - [ ] `CanonicalHeadTemplate.evaluate_landmarks()` 在单点与 3 点重心模式均通过数值断言；
  - [ ] 既有全部 `test_face_tex_*.py` 与 `test_omnimorph_*.py` 100% 绿灯。

---

<a id="pr-gnm02"></a>
### `PR-GNM02`: 纯 NumPy `GnmHeadModel` 运行时、UV 接缝拆角、V 轴 SSOT 修复与 BVH `UVTransferLUT`

- **分支**: `feat/gnm-02-numpy-runtime-uv-seam-bvh` · **前置**: `PR-GNM01` · **预估规模**: ~580 行 · **工时**: 2.0d
- **解决评审缺陷**: `RV-415-01`（V 轴翻转统一）、`RV-415-02`（0-based 68 点域校验与 iBUG-68 序断言）、`RV-415-04`（`GnmHeadModel` 分层与 `float32` BLAS）、`RV-415-07`（`@aether//geo` BVH + `k_cand=12`）、`RV-415-11`（`zipfile` + `allow_pickle=False` 安全加载 + `ExitCode 20` Fail-Closed）
- **Pre-flight 必做检查（编码前 5 分钟）**：对本地/远端实盘 `gnm_head.npz` 执行键名与 `dtype` 清单核验，确认全部必需键名与数组布局（零猜测硬编码）。
- **涉及文件**:
  - 新增 `` `python/synapse/recon/face_tex/data/gnm_head_sparse_68.txt` ``（附 Apache-2.0 来源头与 `google/GNM` commit 溯源注释，68 行 0-based `v0 w0 v1 w1 v2 w2`）及 `` `python/synapse/recon/face_tex/data/__init__.py` ``（便于 `importlib.resources` 访问）。
  - 新增 `` `python/synapse/recon/face_tex/gnm_model.py` ``：
    - `resolve_gnm_weights_path()`（显式参数 → `SYNAPSE_GNM_HEAD_NPZ` → CAS；缺失或 SHA256 失配抛 `AssetNotFoundError (ExitCode 20)`）；
    - `_load_npz_numeric_safe()`（`zipfile` + `np.lib.format.read_array(..., allow_pickle=False)`，彻底防御 `dtype=object` 与 `S301`）；
    - `load_gnm_sparse_68_landmarks()`（校验 68 点 0-based 范围、权重和为 1、全点落于有效皮肤域或全网格可求值、iBUG-68 左右序断言）；
    - `GnmHeadModel`（完整 17,821 顶点、`float32` BLAS `identity (253)` + `expression (383)`、`pose_correctives_regressor (36, 53463)`、4 关节前向运动学 LBS、`apply_cranial_offset=True` 默认扣 `(0.0, 0.275, 0.025) m`）；
    - `extract_udim_submesh(udim_tile=1001)`：按 `(orig_vert, round(u_local, 6), round(v_local, 6))` 拆角并局部 UV 归零 `u_local = u - tile_u`，产出 `12,608` 皮肤渲染顶点 + 双向映射 `render_to_gnm_vertex` / `gnm_to_first_render_vertex`；
    - `rasterize_anatomical_region_masks(resolution)`：由 46 个 GNM 解剖顶点组光栅化 12 区 `FACE_UV_REGIONS` 掩码，显式执行 Chirality 交叉（GNM `left_cheek_region (+X)` → `right_cheek (u > 0.5)`；GNM `right_cheek_region (-X)` → `left_cheek (u < 0.5)`）；
    - `to_canonical_head_template()`：输出轻量 `CanonicalHeadTemplate("gnm_v3")`（含拆角后皮肤网格、重心 68 点重映射表、`gnm_model` 弱/显式引用元数据）。
  - 修改 [python/synapse/recon/face_tex/topology.py](../../../python/synapse/recon/face_tex/topology.py)：
    - `build_canonical_head_template("gnm_v3", gnm_weights_path=None)` 委托 `GnmHeadModel.from_npz(gnm_weights_path).to_canonical_head_template()`（缺失权重严格抛 `AssetNotFoundError (20)`，严禁回退椭球！）；
    - `build_uv_transfer_lut` 真正接线 `get_aether_geo().bvh_closest_points`（存在时优先调用），`cKDTree` 回退升级 `k_cand=12` 提升密网格最近面命中率。
  - 修改 [python/synapse/bench/face_tex_rig.py](../../../python/synapse/bench/face_tex_rig.py) (`L652`)：修复 `_sample_uv_bilinear` V 轴方向（`fy = np.clip(v, 0.0, 1.0) * (h - 1)`）与 `topology.py` / `uv_bake.py` 100% 统一，并验证全量 `test_face_tex_rig_and_roundtrip.py` & `test_face_tex_ablation_v2.py` 回归全绿。
  - 修改 [python/synapse/recon/face_tex/__init__.py](../../../python/synapse/recon/face_tex/__init__.py) 导出 `GnmHeadModel`、`GnmSubmeshExtract`、`GnmBarycentricLandmarks`、`resolve_gnm_weights_path`。
  - 新增 `` `tests/test_face_tex_gnm_model.py` ``：
    - 构造轻量合成 `gnm_head.npz` 测试夹具（CI 离线毫秒级必跑）：验证安全无 pickle 加载、恶意 pickle 拦截、4 关节 LBS + pose correctives 几何解析、UDIM 拆角零撕裂、Chirality 质心断言、V 轴额头/下巴非对称渲染探针、`ExitCode 20` 缺权重 & SHA256 篡改 Fail-Closed；
    - 可选 `@pytest.mark.external_data` 实盘测试（检测到 `SYNAPSE_GNM_HEAD_NPZ` 时自动运行）：验证 `12,608` 渲染顶点 / `24,820` 皮肤面、68 点 0-based 鼻尖位置、与 `gnm_numpy.GNM` 误差 `<= 1e-6`、以及 `dervgen_head_v1 <-> gnm_v3` `UVTransferLUT` 往返 `PSNR >= 38 dB` / 法线误差 `<= 1.5°`！
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/recon/face_tex python/synapse/bench/face_tex_rig.py tests/test_face_tex_gnm_model.py
  mypy --strict python/synapse/recon/face_tex python/synapse/bench/face_tex_rig.py tests/test_face_tex_gnm_model.py
  PYTHONPATH=python python tools/import_dag_guard.py --check
  PYTHONPATH=python pytest tests/test_face_tex_gnm_model.py tests/test_face_tex_topology.py tests/test_face_tex_rig_and_roundtrip.py tests/test_face_tex_ablation_v2.py -v
  ```
- **Done Definition**:
  - [ ] 合成夹具单测离线 100% 通过，`NEG-FT10b/c/f/g` 全部绿灯；
  - [ ] 若环境存在 `SYNAPSE_GNM_HEAD_NPZ`，`external_data` 实盘等价误差 `<= 1e-6`、`UVTransferLUT` `PSNR >= 38 dB` / 法线 `<= 1.5°`；
  - [ ] V 轴修复后既有 `FaceTexBench-v1/v2` 单测零回归。

---

## §4 Wave 2 详细蓝图：多帧分组正则 BA、烘焙加速与 Serving 精修 (`PR-GNM03 ~ PR-GNM04`)

<a id="pr-gnm03"></a>
### `PR-GNM03`: 向量化 `GnmNumpyBaFitter`（活跃子空间 + 规范自由度锁）与 `StaticUVRasterCache` 烘焙加速

- **分支**: `feat/gnm-03-grouped-ba-and-uv-cache` · **前置**: `PR-GNM02` · **预估规模**: ~520 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-415-07`（静态 UV 跨帧缓存 10–30× 加速）、`RV-415-08`（654-DoF 活跃子空间冻结、相机/头骨规范锁、精确透视雅可比 + 先验梯度项 + 向量化 `einsum`）
- **涉及文件**:
  - 修改 [python/synapse/recon/face_tex/fitting.py](../../../python/synapse/recon/face_tex/fitting.py)：
    - 抽取共享辅助 `_project_points_with_jacobian(pts_3d, camera_k, w2c)` 计算精确 2×3 透视投影雅可比（含 $\partial/\partial Z_c$ 项）；
    - 新增 `GnmNumpyBaFitter`（`backend_id="gnm_ba"`, `internal_uv_space="gnm_v3"`, `required_models=("gnm_v3_head",)`）：
      - 缓存 68 点稀疏基底 `id_lmk_basis: (K_id_active, 68, 3)` 与 `exp_lmk_basis: (K_exp_active, 68, 3)`（`float64`）；
      - 默认冻结不可观测组（`teeth`, `tongue`, `pupils`, `left_eye/right_eye` 旋转），支持配置 `active_id_dims=80`、`active_eye_dims=32`、`active_lower_face_dims=64`；
      - 实施规范自由度锁（未标定相机锁 `head` 关节为 0；标定固定外参解锁 `neck` + `head` 6-DoF + 中心差分线搜索）；
      - 全向量化 `np.einsum` 法方程组装 + 精确先验梯度项 $-\Lambda \theta$ + Huber 鲁棒加权（$\delta=4.0\;\text{px}$）+ 视频表情二阶平滑；
      - 最终仅用一次 `GnmHeadModel.evaluate()` 生成各帧完整/皮肤姿态顶点并填充 `FaceFrameFit.joint_rotations` 与 `model_translation`；
    - 注册 `"gnm_ba"` 于 `create_face_fitting_backend()` 并接入 `select_fitting_backend_for_config()`（查表 `FACE_TEX_RECIPE_SPECS`）。
  - 修改 [python/synapse/recon/face_tex/uv_bake.py](../../../python/synapse/recon/face_tex/uv_bake.py)：
    - 新增 `StaticUVRasterCache` dataclass 与 `build_static_uv_raster_cache(faces, uvs, resolution)` + `sample_cached_uv_geometry(cache, vertices, normals)`；
    - `bake_multiview_facial_uv` 与 `project_frame_to_uv` 优先复用单次构建的 `StaticUVRasterCache`（24,820 三角面 5 视角 / 12 帧烘焙实测提速 10–30×，且与原 `rasterize_uv_geometry` 数值等价 `atol=1e-5`）。
  - 修改 [python/synapse/recon/face_tex/__init__.py](../../../python/synapse/recon/face_tex/__init__.py) 导出 `GnmNumpyBaFitter`、`StaticUVRasterCache`、`build_static_uv_raster_cache`。
  - 新增 `` `tests/test_face_tex_gnm_fitting.py` ``：
    - 多视角（5 视角 `-40°..+40°`）合成 GNM 夹具测试：验证共享身份恢复余弦 `> 0.85`、多视角平均重投影误差 `< 1.5 px`、冻结组（`teeth`/`tongue`/`pupils`）恒为 `0.0`、未标定相机规范锁生效、标定固定相机 `neck/head` 关节转动恢复误差 `< 2.0°`；
    - 校验 `StaticUVRasterCache` 数值等价性与相对逐帧重光栅化的明显加速。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/recon/face_tex/fitting.py python/synapse/recon/face_tex/uv_bake.py tests/test_face_tex_gnm_fitting.py
  mypy --strict python/synapse/recon/face_tex/fitting.py python/synapse/recon/face_tex/uv_bake.py tests/test_face_tex_gnm_fitting.py
  PYTHONPATH=python python tools/import_dag_guard.py --check
  PYTHONPATH=python pytest tests/test_face_tex_gnm_fitting.py tests/test_face_tex_fitting_cpu.py tests/test_face_tex_uv_bake.py -v
  ```
- **Done Definition**:
  - [ ] 多视角重投影误差 `< 1.5 px`、冻结参数恒为 `0`、规范锁单测通过；
  - [ ] `StaticUVRasterCache` 零回归且支持 `24,820` 三角面低延迟烘焙。

---

<a id="pr-gnm04"></a>
### `PR-GNM04`: `dervgen_serving` `face_gnm_fit` 端点、`gnm_pytorch` 精修与 `ServingFaceFitter` 传输升级

- **分支**: `feat/gnm-04-serving-face-gnm-fit` · **前置**: `PR-GNM03` · **预估规模**: ~460 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-415-06`（`strict_real_3d` 兼容、`SERVING_SERVICES`、`wire_guard`、`ServingFaceFitter` 图像/掩码/相机传输、3 处既有测试同步）、`RV-415-11`（`ExitCode 30` / HTTP `503` Fail-Closed）
- **涉及文件**:
  - 修改 [python/dervgen_serving/schemas.py](../../../python/dervgen_serving/schemas.py)：`SERVING_SERVICES` 增补 `"face_gnm_fit"`。
  - 修改 [python/dervgen_serving/studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py)：
    - `FACE_TEX_SERVING_SPECS["face_gnm_fit"]` 与 `FACE_TEX_ADAPTER_CLASSES["face_gnm_fit"]` 注册（绑定 `FACE_TEX_MODEL_PROFILES["gnm_v3_head"]`，`required_state_dict_keys` 设为 `gnm_head.npz` 实盘 2D+ 数值键，如 `template_vertex_positions` / `identity_basis`）；
    - 为 `Base3DModelAdapter._load_and_validate_state` 的 `.npz` 分支同步采用无 pickle 按需安全键读取（防御 `dtype=object`）；
    - 新增 `FaceGnmFitServingAdapter` / 内置 `face_gnm_fit` native runner：
      - 必检 CAS `$CAS_DIR/face_gnm_fit/gnm_head.npz` 存在与 SHA256（缺失/篡改必返 HTTP `503` `ERR_MODEL_WEIGHTS_INVALID`）；
      - Stage 1 调 `GnmNumpyBaFitter` 解出初始多帧拟合；
      - Stage 2 当提供 `images_linear` + `clean_skin_masks` 且 `params.get("enable_photometric_refine", True)` 时，若 `torch` 可用则运行可微轮廓 + 皮肤光度精修（支持官方 `gnm_pytorch` 或内置 `torch` 张量化 GNM 前向）；当 `params.get("require_gpu_refine", False)` 但无 `torch`/CUDA 时显式返 `503` (`ERR_REAL_3D_RUNTIME_UNAVAILABLE`)。
  - 修改 [python/synapse/recon/face_tex/fitting.py](../../../python/synapse/recon/face_tex/fitting.py)：
    - 升级 `ServingFaceFitter.fit()`：支持透传下采样 `images_linear`（最大边 256px 严控 HTTP 32MB 限额）、`clean_skin_masks`、`camera_k`、`extrinsics_w2c`，兼容 HTTP JSON ndarray 编解码，解析返回中的 `joint_rotations` 与 `model_translation`；
    - `create_face_fitting_backend("face_gnm_fit", serving_client=...)` 返回 `ServingFaceFitter("face_gnm_fit", internal_uv_space="gnm_v3", required_models=("gnm_v3_head",), serving_service="face_gnm_fit", client=serving_client)`。
  - 更新门禁与既有测试：[tools/wire_guard.py](../../../tools/wire_guard.py)（`L1295-1305` `_check_face_tex_contracts()` `expected_services` 增补 `"face_gnm_fit"` 至 6 项）、[tests/test_face_tex_cli_and_stage.py](../../../tests/test_face_tex_cli_and_stage.py)（更新 `FACE_TEX_SERVING_SPECS` / `FACE_TEX_ADAPTER_CLASSES` 预期为 6 项）与 [tests/test_atlas_p0_p1_hardening.py](../../../tests/test_atlas_p0_p1_hardening.py)（确认 6 项 `/v1/face_*` 全在 `/v1/models` 且无权重时全返 `503`）。
  - 新增 `` `tests/test_face_tex_gnm_serving.py` ``：覆盖 HTTP `/v1/face_gnm_fit` 缺权重 `503`、`ServingFaceFitter` 缺 client 抛 `BackendUnavailableError (30)`、CAS 合成 `gnm_head.npz` 下 `200 OK` 端到端往返、`require_gpu_refine=True` 无 GPU 时 Fail-Closed `503`、以及无图像输入时跳过光度精修不崩溃。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/dervgen_serving python/synapse/recon/face_tex/fitting.py tests/test_face_tex_gnm_serving.py tests/test_face_tex_cli_and_stage.py tests/test_atlas_p0_p1_hardening.py
  mypy --strict python/dervgen_serving python/synapse/recon/face_tex/fitting.py tests/test_face_tex_gnm_serving.py tests/test_face_tex_cli_and_stage.py tests/test_atlas_p0_p1_hardening.py
  PYTHONPATH=python python tools/import_dag_guard.py --check && PYTHONPATH=python python tools/wire_guard.py --check
  PYTHONPATH=python pytest tests/test_face_tex_gnm_serving.py tests/test_face_tex_fitting_gpu_adapters.py tests/test_face_tex_cli_and_stage.py tests/test_atlas_p0_p1_hardening.py -v
  ```
- **Done Definition**:
  - [ ] `/v1/face_gnm_fit` 在 `DERVGEN_STRICT_REAL_3D=1` 下正常注册、无权重返 `503`、有合法 CAS 权重返 `200`；
  - [ ] `synapse` 零反向依赖 `dervgen_serving`（`import_dag_guard.py --check` 0 违规）。

---

## §5 Wave 3 详细蓝图：无偏评测、口腔眼眸 GLB / Viseme 与真权重裁决 (`PR-GNM05 ~ PR-GNM07`)

<a id="pr-gnm05"></a>
### `PR-GNM05`: `FaceTexBench-v2` GNM 无偏消融、Fitted-Mesh 轮廓评测、资产拉取脚手架与 `NEG-FT10` 套件

- **分支**: `feat/gnm-05-bench-v2-unbiased-ablation` · **前置**: `PR-GNM03`, `PR-GNM04` · **预估规模**: ~500 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-415-05`（跨拓扑 UV 对齐 + Fitted-Mesh `silhouette_iou` + `gnm_v3` GT 轨）、`RV-415-15`（`fetch_gnm_assets.py` + `justfile`）、`NEG-FT10` 自动化守卫
- **涉及文件**:
  - 修改 [benchmarks/face_tex_bench/recipes_v2.yaml](../../../benchmarks/face_tex_bench/recipes_v2.yaml)：在 `model_lanes:` 增补 `cpu_gnm`（`commercial_allowed: true`, `hardware: cpu`）与 `gpu_commercial_gnm`（`commercial_allowed: true`, `hardware: gpu`）。
  - 修改 [python/synapse/metrics/face_texture.py](../../../python/synapse/metrics/face_texture.py)：在 `FaceTexMetricsReport` 新增可选字段 `fitted_silhouette_iou: float = 0.0`（纳入 `to_flat_metrics()` 便于对比侧脸轮廓几何增益，不破坏既有 5 支柱权重与旧 `baseline_v2.json` 兼容）。
  - 修改 [python/synapse/bench/face_tex_rig.py](../../../python/synapse/bench/face_tex_rig.py)：`build_gt_facial_head(..., uv_space="dervgen_head_v1", gnm_weights_path=None)` 支持当 `uv_space="gnm_v3"` 时加载真实/夹具 `GnmHeadModel` 采样人类头型 GT（含语义表情映射）；新增轻量辅助 `compute_fitted_mesh_silhouette_iou(fit_state, gt_views, gt_masks)`。
  - 修改 [python/synapse/bench/face_tex_ablation.py](../../../python/synapse/bench/face_tex_ablation.py)：
    - `_run_stage_configured_reconstruction` 按 `FACE_TEX_RECIPE_SPECS[model_lane]` 判断是否需要 `serving_client`（`cpu_gnm` 不再误报 `30`），透传 `gnm_weights_path` 并返回 `fit_state`；
    - `run_stage_recipe_on_bundle` 在 `pack_l.uv_space != gt.template.uv_space` 时自动调用缓存 `UVTransferLUT` 对齐到 GT UV 空间后再计算 UV 通道误差与 GT G-Buffer 重渲染，同时计算 `fitted_silhouette_iou` 真实度量拟合 3D 轮廓！
  - 修改 [scripts/run_face_tex_bench.py](../../../scripts/run_face_tex_bench.py) 与 [justfile](../../../justfile)：新增 `--gt-topology {dervgen_head_v1, gnm_v3}`、`--gnm-weights` 参数及 `just face-tex-bench-v2-gnm` 快捷命令。
  - 新增 `` `scripts/fetch_gnm_assets.py` ``：支持从 Google Drive SSOT (`gdrive:dervgen/models/google/gnm-v3/v3_0/gnm_head.npz`) 或 HuggingFace (`google/gnm-v3`) 下载至 CAS 目录并强制验证 SHA256（`--verify` 模式供 CI/Colab 一键核验）。
  - 更新 [tests/test_face_tex_anticheat.py](../../../tests/test_face_tex_anticheat.py) 新增 `test_neg_ft10_*`（覆盖 `NEG-FT10a..g`），并新增 `` `tests/test_face_tex_gnm_bench.py` ``（用合成 GNM 夹具跑通 `FaceTexBench-v2` `cpu_classical` vs `cpu_gnm` 双轨消融 + 跨拓扑 LUT 对齐 + `fitted_silhouette_iou` + `NEG-FT08/09/10`）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/metrics/face_texture.py python/synapse/bench/face_tex_*.py scripts/run_face_tex_bench.py scripts/fetch_gnm_assets.py tests/test_face_tex_gnm_bench.py tests/test_face_tex_anticheat.py
  mypy --strict python/synapse/metrics/face_texture.py python/synapse/bench/face_tex_*.py scripts/run_face_tex_bench.py scripts/fetch_gnm_assets.py tests/test_face_tex_gnm_bench.py tests/test_face_tex_anticheat.py
  PYTHONPATH=python python tools/import_dag_guard.py --check
  PYTHONPATH=python pytest tests/test_face_tex_gnm_bench.py tests/test_face_tex_ablation_v2.py tests/test_face_tex_anticheat.py tests/test_face_tex_bench_v2_cli.py -v
  ```
- **Done Definition**:
  - [ ] `cpu_classical` vs `cpu_gnm` 在 `dervgen_head_v1` GT 与 `gnm_v3` GT 下均可零报错完成消融对比并产出非零 `fitted_silhouette_iou`；
  - [ ] 全部 `NEG-FT01 ~ NEG-FT10` 反作弊测试全绿。

---

<a id="pr-gnm06"></a>
### `PR-GNM06`: UDIM `1002–1007` 口腔眼眸 GLB 导出与 `Viseme15 / ARKit52 <-> GNM 383` 块隔离标定

- **分支**: `feat/gnm-06-oral-ocular-glb-and-viseme` · **前置**: `PR-GNM02`（可与 Wave 2 并行） · **预估规模**: ~540 行 · **工时**: 2.0d
- **解决评审缺陷**: `RV-415-10`（准确落位 `_human_glb_io.py` / `_human_materials.py` / `packager.py`、UDIM `1002..1007` UV 归零、零改 `aether` `MaterialIR v2` 映射、5 块物理隔离双向标定矩阵与 `TH/DD/RR/nn` 舌位驱动）
- **涉及文件**:
  - 新增 `` `python/synapse/recon/face_tex/gnm_rig_bridge.py` ``：
    - `GnmExpressionBridge`：基于 GNM 46 个解剖顶点组与 5 个解耦表情块（`left_eye`, `right_eye`, `lower_face`, `tongue`, `pupils`），用块隔离正则岭回归确定性求解 `viseme15_to_gnm_expr (15, 383)`、`arkit52_to_gnm_expr (52, 383)` 及块伪逆 `gnm_expr_to_arkit52 (383, 52)`；
    - 强制块稀疏硬约束：舌位 Viseme（`TH`, `DD`, `RR`, `nn`）仅允许在 `tongue[350:382]` 与 `lower_face[200:350]` 非零，眉眼块严格为 `0.0`（守卫 `NEG-FT10h`）；
    - 提供 `viseme_weights_to_gnm_expression(viseme_weights, jaw_open=0.0)` 与 `gnm_expression_to_arkit52(expr_383)`。
  - 修改 [python/synapse/recon/viseme_performance.py](../../../python/synapse/recon/viseme_performance.py)：新增 `project_performance_track_to_gnm_expressions(track, bridge)`（从 `wgp.2.1.performance_track` 生成逐帧 `gnm_expr_383` 与 `jaw_open` / 舌位时序，保持 `Apache-2.0` `commercial_allowed=True` 溯源且不破坏既有 `build_wgp21_performance_track` 契约）。
  - 修改 [python/synapse/recon/_human_materials.py](../../../python/synapse/recon/_human_materials.py)：新增 `build_gnm_udim_material_descriptors(pbr_pack)`（按 [DESIGN §7.1](../../DESIGN_GNM_HEAD_INTEGRATION.md#71-7-primitive-口腔眼眸-glb-与零跨仓-materialir-v2-映射) 输出 `1001..1007` 7 槽 glTF + `MaterialIR v2` 材质字典，零修改 `aether`）。
  - 修改 [python/synapse/recon/_human_glb_io.py](../../../python/synapse/recon/_human_glb_io.py) 与 [python/synapse/recon/face_tex/packager.py](../../../python/synapse/recon/face_tex/packager.py)：
    - 新增 `export_gnm_head_glb(gnm_model, pbr_pack, output_glb, *, fit_frame=None, include_arkit52_morphs=True)`：导出 7-Primitive 完整头模（`skin` + 左/右眼内外 + 齿龈 + 舌头），每个 Primitive 执行 `u_local = u - tile_u` 与 `v_glTF = 1.0 - v_local`，Morph Target 通过 `render_to_gnm_vertex` 精确对齐每个 Primitive 顶点数（守卫 `R093-PL-04b` / `NEG-136-02`）；
    - 同步更新 `export_facial_pbr_pack()` 在导出 PNG 时保持与 glTF V 轴契约严格互逆，并在 [python/synapse/recon/composable_human.py](../../../python/synapse/recon/composable_human.py) 与 [python/synapse/recon/face_tex/__init__.py](../../../python/synapse/recon/face_tex/__init__.py) 薄门面重导出新 API。
  - 新增 `` `tests/test_gnm_oral_ocular_glb.py` ``：
    - 验证 7 个 UDIM Primitive（总 35,324 面完整覆盖，每 Primitive UV 严格在 `[0, 1]^2`）、`inspect_glb_summary` 往返合法、`targets[k].POSITION.count == attributes.POSITION.count`（含拆角后 `+142` 顶点）；
    - 验证 `TH/DD/RR/nn` 激活时舌头顶点位移 `> 2 mm` 而眉眼顶点最大位移 `< 1e-5 m`（`NEG-FT10h`）；
    - 验证 `build_wgp21_performance_track` → `project_performance_track_to_gnm_expressions` 端到端全绿且 `commercial_allowed=True`。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/recon/face_tex python/synapse/recon/_human_glb_io.py python/synapse/recon/_human_materials.py python/synapse/recon/viseme_performance.py tests/test_gnm_oral_ocular_glb.py
  mypy --strict python/synapse/recon/face_tex python/synapse/recon/_human_glb_io.py python/synapse/recon/_human_materials.py python/synapse/recon/viseme_performance.py tests/test_gnm_oral_ocular_glb.py
  PYTHONPATH=python python tools/import_dag_guard.py --check
  PYTHONPATH=python pytest tests/test_gnm_oral_ocular_glb.py tests/test_face_tex_pipeline.py -v
  ```
- **Done Definition**:
  - [ ] 7-Primitive GLB（皮肤/双侧眼内外/齿龈/舌头）合法导出并通过 `inspect_glb_summary` 与 Morph 顶点数一致性校验；
  - [ ] `TH/DD/RR/nn` 舌位 Viseme 驱动生效且 `NEG-FT10h` 眉眼零串扰通过。

---

<a id="pr-gnm07"></a>
### `PR-GNM07`: 真权重端到端垂直切片实测、基线固化与 Tier Q1 跨仓晋升裁决

- **分支**: `chore/gnm-07-real-weights-eval-and-gate` · **前置**: `PR-GNM05`, `PR-GNM06` · **预估规模**: ~320 行 · **工时**: 1.5d
- **核心执行流程**:
  1. **`ubuntu24` 真权重 CPU 垂直切片**：通过 `scripts/fetch_gnm_assets.py --verify` 在 CAS 落盘真实 `53.3 MB` `gnm_head.npz`（SHA256 锁定），运行：
     - `pytest tests/test_face_tex_gnm_model.py -m external_data -v`（实核 `12,608` 渲染顶点、`<= 1e-6` 等价性、`UVTransferLUT` `>= 38 dB` / `<= 1.5°`）；
     - `FaceTexBench-v2` Track A 20 例（分别在 `--gt-topology dervgen_head_v1` 与 `--gt-topology gnm_v3` 下对比 `cpu_classical` vs `cpu_gnm`）+ Track B 8 例（若 `PLAN-M88-M91 PR-M89-05/M90-03` 已合入则直接跑真实拍摄数据）。
  2. **Colab GPU（T4 High-RAM / L4）多轨实卡消融**：按 `.agents/skills/synapse-face-tex-bench/SKILL.md` 与 `distributed-render-calibration` 规范，启动 `dervgen_serving` 对比 `cpu_classical` / `cpu_gnm` / `gpu_commercial` / `gpu_commercial_gnm` / `gpu_sota_research`（研究对照），产出 HTML v2 报告 + 360° 扫光视频，并在 `finally` 中严格清除 `/content/.rclone_drive.conf` 并执行 `colab stop` + `usage` 核验 `Active assignments: 0`（`NEG-FT07`）。
  3. **文档与基线封板**:
     - 将真实权重实测指标记录入 `benchmarks/face_tex_bench/baseline_v2.json`（新增 `cpu_gnm` / `gpu_commercial_gnm` 区块，附运行日期、Git SHA 与 `gnm_head.npz` SHA256）；
     - 同步更新 [DESIGN_GNM_HEAD_INTEGRATION.md](../../DESIGN_GNM_HEAD_INTEGRATION.md) §0 现状看板、[SYN-RFC-0072 §9.3](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md)、[PLAN-GNM-HEAD-INTEGRATION.md](PLAN-GNM-HEAD-INTEGRATION.md) 状态及 [.agents/skills/synapse-face-tex-bench/SKILL.md](../../../.agents/skills/synapse-face-tex-bench/SKILL.md)；
     - 产出 **Tier Q1 跨仓晋升裁决备忘**（Pass → 向 `all-overview` 提议跨仓 RFC；未达标 → 留在 `synapse` 实验轨或优化迭代）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  PYTHONPATH=python python scripts/fetch_gnm_assets.py --verify
  PYTHONPATH=python pytest tests/test_face_tex_*.py tests/test_gnm_oral_ocular_glb.py tests/test_atlas_p0_p1_hardening.py -n auto -q
  PYTHONPATH=python python tools/import_dag_guard.py --check
  PYTHONPATH=python python tools/wire_guard.py --check
  python scripts/check_doc_links.py
  PYTHONPATH=python pytest tests/test_profiles_doc_sync.py -q
  ```

---

## §6 阶段性退出门禁与 Tier Q1 跨仓晋升条件 (`Cross-Repo Promotion Gate`)

仅当 **`PR-GNM01 ~ PR-GNM07`** 全部合入 `synapse/main`，且以下 **5 项硬条件 100% 实证通过** 时，才允许向 `all-overview` 提议将 `gnm_v3` 晋升为生态跨仓（`aether` / `fulgur` / `caelum-core` / `asset-vault` / `asset-forge`）公共标准头部资产：

1. **真权重垂直切片全通**：在 `ubuntu24`（NumPy CPU）与 Colab GPU（`dervgen_serving` `face_gnm_fit`）使用真实 `google/gnm-v3/v3_0/gnm_head.npz` 完整跑通 `Stage 1 -> Stage 5 -> 7-Primitive GLB -> FaceTexBench-v2`，零静默回退；
2. **量化收益硬实证（三项至少满足两项净胜且零退步）**：
   - 在真实形态 GT（`--gt-topology gnm_v3`）或 Track B 实拍集上，`cpu_gnm` / `gpu_commercial_gnm` 的 **`fitted_silhouette_iou`** 相对 `dervgen_head_v1` 净提升 **`>= +0.05`**（侧脸 $\pm 68^\circ$ 轮廓显著改善）；
   - **`light_flip_albedo_delta_e00`** 满足 `<= 3.5`（GPU 商用轨）/ `<= 4.5`（CPU 轨）且优于或持平 `dervgen_head_v1` 基线；
   - **`holdout_cv_ssim`** 相对 `dervgen_head_v1` 净提升 **`>= +0.02`**；
3. **肤色公平性与反作弊全绿**：`NEG-FT09` Fitzpatrick I–VI 跨肤色极差 `<= 2.5`，`NEG-FT01 ~ NEG-FT10` 全套门禁 100% 通过；
4. **性能与显存预算达标**：`StaticUVRasterCache` 启用后 `24,820` 三角面 5 视角 2K UV 烘焙总耗时 `< 2.5s`（CPU），`gpu_commercial_gnm` 峰值显存 `<= 14 GB`（Colab T4 安全运行）；
5. **SPDX 净室与分发源固化**：审计确认全程零混入 `CC BY-NC-SA` 第三方纹理，且 `gnm_head.npz` 的官方 SHA256 与离线 Drive/CAS 分发源已由 `scripts/fetch_gnm_assets.py --verify` 固化。

> **降级/止损策略**：若 `PR-GNM07` 实测未达上述晋升门槛（例如 68 点稀疏拟合在极端大侧脸下稳定性低于预期），则遵循 `GOVERNANCE.md §10` **零污染止损原则**——保留 `gnm_v3` 为 `synapse` 内部可选实验后端（`--uv-space gnm_v3` / `--recipe cpu_gnm`），不改动默认 `dervgen_head_v1` 生产轨，亦不发起任何跨仓变更。

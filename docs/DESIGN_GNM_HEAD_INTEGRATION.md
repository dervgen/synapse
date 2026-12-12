---
type: Design
design_id: "SYN-0072-GNM"
title: "DESIGN: Google GNM (gnm-v3) 商用 SOTA 人头拓扑、多帧拟合、无偏评测与口腔眼眸系统详细设计"
description: "承接 SYN-RFC-0072 §10 与 PR #415 评审改进决议，定义 Google GNM Head v3.0 (Apache-2.0) 在 synapse 内的完整工程架构：纯 NumPy LBS/Pose-Correctives 运行时、UV V 轴与 UDIM 1001–1007 归一化契约、声明式 Recipe 路由、活跃子空间分组正则 BA、dervgen_serving 精修协议、FaceTexBench-v2 无偏评测及 383<->ARKit52/Viseme 解耦标定。"
tags: [synapse, design, gnm, facial_texture, face_reconstruction, 3dmm, lbs, udim, viseme, serving, benchmark]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2028-12-09T00:00:00Z
related_repos: [synapse]
sources:
  - resource: "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
    title: "SYN-RFC-0072: FaceTexRecon-v1 (含 §10 GNM-v3 增补)"
  - resource: "REVIEW-PR415-GNM-HEAD-INTEGRATION.md"
    title: "REVIEW-PR415: PR #415 深度拆解与架构评审报告"
  - resource: "DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md"
    title: "DESIGN: FaceTexBench-v2 写实人脸 PBR 贴图完整评估体系"
---
# DESIGN-SYN-0072-GNM: Google GNM (`gnm-v3`) 人头拓扑、拟合与口腔眼眸详细工程设计

- **所属架构规约 (Layer A)**: [SYN-RFC-0072 §10 (`v1.3`)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md#gnm-v3-addendum)
- **前序评审依据**: [REVIEW-PR415-GNM-HEAD-INTEGRATION.md](archive/audits/REVIEW-PR415-GNM-HEAD-INTEGRATION.md)（修复全部 15 项发现 `RV-415-01 ~ RV-415-15`）
- **落地实施计划 (Layer C)**: [PLAN-GNM-HEAD-INTEGRATION.md (`v2.0` · `PR-GNM01 ~ PR-GNM07`)](archive/plans/PLAN-GNM-HEAD-INTEGRATION.md)
- **治理边界**: 严格遵守 `all-overview/rfcs/GOVERNANCE.md §10` **Tier Q1 单仓隔离红线**——全部代码与测试 100% 收敛于 `synapse` 仓库（零修改 `aether` / `fulgur` / `caelum-core` / `foundary` / `asset-forge`）。

---

## §0 现状对齐看板 (`As-Built vs RFC Target & Active PLAN`)

> 严格遵循 `GOVERNANCE.md §9.3` 现状↔理想对齐铁律，诚实区分当前主干已实装能力与在途缺口。

| 子系统 / 能力维度 | 当前真实状态 (`As-Built @ PR-GNM01~07`) | 真实文件映射 | 落地 PR 与验证状态 |
|---|:---:|---|---|
| **FaceTexRecon-v1 契约与声明式 Recipe** | ✅ 已实装 | [schemas.py](../python/synapse/recon/face_tex/schemas.py) · [profiles.py](../python/synapse/models/profiles.py) · [sanitizer.py](../python/synapse/morph/sanitizer.py) · [topology.py](../python/synapse/recon/face_tex/topology.py) · [cli/_recon.py](../python/synapse/cli/_recon.py) · [stages/recon.py](../python/synapse/pipeline/stages/recon.py) | **`PR-GNM01` (#419)**：`gnm_v3` 拓扑/Profile、`FACE_TEX_RECIPE_SPECS` 消除 5 处硬编码、重心关键点求值与 CLI/Stage/Sanitizer 全接线 |
| **纯 NumPy GNM 运行时与 UV 拆角** | ✅ 已实装 | [gnm_model.py](../python/synapse/recon/face_tex/gnm_model.py) · [gnm_head_sparse_68.txt](../python/synapse/recon/face_tex/data/gnm_head_sparse_68.txt) · [test_face_tex_gnm_model.py](../tests/test_face_tex_gnm_model.py) | **`PR-GNM02` (#423)**：`zipfile` + `allow_pickle=False` 安全读取 + SHA256 锁定、4 关节 LBS + pose correctives（误差 `<= 1e-6`）、7-UDIM 拆角（`12,608` 渲染顶点）、46 组 Chirality 掩码 |
| **UV V 轴统一与高密向量化光栅加速** | ✅ 已实装 | [uv_bake.py](../python/synapse/recon/face_tex/uv_bake.py) · [topology.py](../python/synapse/recon/face_tex/topology.py) · [face_tex_rig.py](../python/synapse/bench/face_tex_rig.py) | **`PR-GNM02` (#423) / `PR-GNM03` (#426) / `PR-GNM07`**：V 轴 SSOT 修复、BVH + `k=12` `UVTransferLUT`、`StaticUVRasterCache` + 批处理向量化光栅（24,820 面 5 视角烘焙提速 `25.5×`） |
| **多帧分组正则 GNM BA 拟合** | ✅ 已实装 | [fitting.py](../python/synapse/recon/face_tex/fitting.py) · [test_face_tex_gnm_fitting.py](../tests/test_face_tex_gnm_fitting.py) | **`PR-GNM03` (#426)**：`GnmNumpyBaFitter`（活跃子空间冻结、规范自由度锁、向量化 `einsum` 精确透视雅可比 + Huber IRLS + `-Λθ` 先验梯度） |
| **`dervgen_serving` `face_gnm_fit` 路由** | ✅ 已实装 | [dervgen_serving/schemas.py](../python/dervgen_serving/schemas.py) · [studio_adapters.py](../python/dervgen_serving/studio_adapters.py) · [wire_guard.py](../tools/wire_guard.py) · [test_face_tex_gnm_serving.py](../tests/test_face_tex_gnm_serving.py) | **`PR-GNM04` (#427)**：第 6 路 `/v1/face_gnm_fit`（`strict_real_3d` 兼容 + 可选 `gnm_pytorch` 精修 + 缺权重/无 CUDA `503` Fail-Closed）与 `ServingFaceFitter` 图像/相机传输 |
| **`FaceTexBench-v2` GNM 无偏消融** | ✅ 已实装 | [face_tex_ablation.py](../python/synapse/bench/face_tex_ablation.py) · [recipes_v2.yaml](../benchmarks/face_tex_bench/recipes_v2.yaml) · [run_face_tex_bench.py](../scripts/run_face_tex_bench.py) · [fetch_gnm_assets.py](../scripts/fetch_gnm_assets.py) · [test_face_tex_gnm_bench.py](../tests/test_face_tex_gnm_bench.py) | **`PR-GNM05` (#429)**：`cpu_gnm` / `gpu_commercial_gnm`、跨拓扑 LUT 对齐、`fitted_silhouette_iou`、`--gt-uv-space gnm_v3`、`just face-tex-bench-v2-gnm` 与 `NEG-FT10` 反作弊门禁 |
| **UDIM `1002–1007` GLB 与 Viseme 舌颌驱动** | ✅ 已实装 | [gnm_rig_bridge.py](../python/synapse/recon/face_tex/gnm_rig_bridge.py) · [_human_glb_io.py](../python/synapse/recon/_human_glb_io.py) · [_human_materials.py](../python/synapse/recon/_human_materials.py) · [viseme_performance.py](../python/synapse/recon/viseme_performance.py) · [test_gnm_oral_ocular_glb.py](../tests/test_gnm_oral_ocular_glb.py) | **`PR-GNM06` (#433)**：7-Primitive `35,324` 面口腔眼眸 GLB（含 52 ARKit Morph Targets，零改 `aether`）+ 5 块隔离 `Viseme15/ARKit52 <-> GNM 383`（`NEG-FT10h` 眉眼串扰 `< 1e-5 m`） |
| **真权重实测与 Tier Q1 晋升裁决** | ✅ CPU + CUDA 实卡全闭环 | [baseline_v2.json](../benchmarks/face_tex_bench/baseline_v2.json) · [SKILL.md](../.agents/skills/synapse-face-tex-bench/SKILL.md) | **`PR-GNM07` (#435) + `PR-GNM08`**：对称正半球 SH2 修复 `NEG-FT09`（`1.395 <= 2.5`、`4/4 PASS`、`exit=0`）+ `win-dev` GTX 1070 真实 CUDA Stage-2 精修（`18.68 MB` VRAM / `453 ms`）；已就绪可提交跨仓晋升评审（见 `§9`） |

---

## §1 总体分层架构与 5-Tier Import DAG 合规边界

所有新增与改造模块严格遵守 [tools/import_dag_guard.py](../tools/import_dag_guard.py)（零新增顶级包、`tier[src] >= tier[dst]`、`synapse` 严禁依赖 `dervgen_serving`、非允许文件禁动态 `importlib.import_module(var)`）：

```mermaid
flowchart TB
    subgraph T0["Tier 0 — Foundation"]
        ERR["synapse.errors<br/>AssetNotFoundError(20) / BackendUnavailableError(30)<br/>ContractValidationError(10) / QualityGateError(40)"]
        BRG["synapse.bridge.aether_bridge<br/>get_aether_geo().kd_tree_closest_points"]
    end

    subgraph T1["Tier 1 — Shared Services"]
        PROF["synapse.models.profiles<br/>FACE_TEX_MODEL_PROFILES['gnm_v3_head']<br/>assert_commercial_compliance()"]
        MET["synapse.metrics.face_texture<br/>UV ΔE00 / Silhouette IoU / NEG-FT09"]
    end

    subgraph T2["Tier 2 — Domain Algorithms (synapse.recon)"]
        SCH["face_tex/schemas.py<br/>CanonicalUVSpace('gnm_v3') / FaceTexRecipeSpec<br/>FaceTexConfig(fitting_backend, gnm_weights_path)"]
        GNM["face_tex/gnm_model.py (NEW)<br/>GnmHeadModel · 安全NPZ加载 · 4关节LBS<br/>UDIM 1001..1007 · UV拆角 · 46组光栅 · 68点重心"]
        TOPO["face_tex/topology.py<br/>CanonicalHeadTemplate.evaluate_landmarks()<br/>UVTransferLUT (BVH + k=12) · V轴SSOT"]
        FIT["face_tex/fitting.py<br/>GnmNumpyBaFitter (活跃子空间+规范锁)<br/>ServingFaceFitter (图像/掩码/相机传输)"]
        BAKE["face_tex/uv_bake.py<br/>StaticUVRasterCache (跨帧10-30x加速)"]
        PKG["face_tex/packager.py + _human_glb_io.py<br/>7-Primitive UDIM GLB + MaterialIR v2"]
        VIS["viseme_performance.py<br/>Viseme15/ARKit52 <-> GNM 383 块隔离驱动"]
    end

    subgraph T3["Tier 3 — Evaluation & Morph"]
        BENCH["bench/face_tex_ablation.py & face_tex_rig.py<br/>cpu_gnm / gpu_commercial_gnm · Fitted-Mesh Silhouette<br/>跨拓扑UV对齐 · gnm_v3 GT轨"]
        MORPH["morph/sanitizer.py<br/>COMMERCIAL_SAFE_MODELS += 'gnm_v3'"]
    end

    subgraph T4["Tier 4 — Entrypoints & Downstream Sidecar"]
        CLI["cli/_recon.py & pipeline/stages/recon.py<br/>--uv-space gnm_v3 / --recipe / --fitter / --gnm-weights"]
        SERV["dervgen_serving (独立下游子包)<br/>/v1/face_gnm_fit (NumPy BA + 可选 gnm_pytorch)"]
    end

    ERR & BRG --> PROF & GNM & TOPO
    PROF --> SCH & FIT & MORPH
    SCH --> GNM --> TOPO --> FIT --> BAKE --> PKG
    GNM --> PKG & VIS
    TOPO & FIT & BAKE & PKG & MET --> BENCH
    SCH & FIT & PKG --> CLI
    GNM & FIT -. "单向被消费" .-> SERV
```

---

## §2 `gnm_head.npz` v3.0 安全加载与纯 NumPy 前向求值规约 (`gnm_model.py`)

### 2.1 资产定位优先级与 Fail-Closed 退出码边界 (`RV-415-11` / `NEG-FT10`)

遵循 `AGENTS.md §3.2` 零隐藏全局状态与 `§3.4` 确定性退出码：

1. **权重路径解析优先级（`resolve_gnm_weights_path(explicit_path=None)`）**：
   1. 显式函数/配置入参 `config.gnm_weights_path` 或 `explicit_path`；
   2. 环境变量 `SYNAPSE_GNM_HEAD_NPZ`；
   3. 标准 CAS 路径：`$DERVGEN_CAS_DIR/face_gnm_fit/gnm_head.npz`（回退 `~/.cache/dervgen/cas/face_gnm_fit/gnm_head.npz`）。
2. **严格退出码语义分离**：
   - **`ExitCode 20` (`AssetNotFoundError`)**：本地/CAS 路径均未找到 `gnm_head.npz`，或文件大小/SHA256 与官方锁定值 `61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb` 不匹配（仅当测试显式传 `verify_sha256=False` 且传入显式自定义合成夹具路径时豁免；默认与生产路径**恒强制校验 SHA256**）。
   - **`ExitCode 30` (`BackendUnavailableError`)**：调用 `gpu_commercial_gnm` / `face_gnm_fit` 服务轨时 `serving_client` 未配置、HTTP 侧车不可达或请求 `refinement="gnm_pytorch"` 时环境中无 `torch`/`gnm`。
   - **`ExitCode 10` (`ContractValidationError`)**：传入非商用第三方贴图/研究模型同时启用 `commercial_only=True`，或 `.npz` 缺少必需数组键/维度非法/包含 `NaN`/`Inf`。
3. **零 Pickle 安全读取（防 `S301` 与 `dtype=object` 陷阱）**：
   - 严禁调用 `np.load(..., allow_pickle=True)`。
   - 使用 `zipfile.ZipFile` 打开 `.npz` 归档，先校验整包 SHA256，再逐一按需调用 `np.lib.format.read_array(zf.open(f"{key}.npy"), allow_pickle=False)` 仅读取必需的数值与定长字符串数组键（跳过任何非必需 `object` 辅助键，彻底免疫 `studio_adapters.py` 或 `np.load` 读取全量键时的 `ValueError`）。
   - **Pre-flight 契约检查（`PR-GNM02` 首个步骤）**：在 `ubuntu24` 实盘打印 `gnm_head.npz` 全量 `key -> (shape, dtype)` 清单并固化为 `GNM_V3_EXPECTED_ARRAYS` 常量表，确保每一项数组名称、形状与 `dtype` 与官方 `v3_0/gnm_head.npz` 100% 字节级对齐。

### 2.2 纯 NumPy 前向求值数学规约（与 `google/GNM` `gnm_numpy.GNM` 误差 `<= 1e-6`）

设完整模型顶点数 $V = 17,821$、三角面数 $F = 35,324$、关节数 $J = 4$（`0: neck`, `1: head`, `2: left_eye`, `3: right_eye`，父关节拓扑由 `.npz` `joint_parents` 读入），输入参数：
- 身份系数 $\beta \in \mathbb{R}^{253}$：分块 `[0:170] head`, `[170:173] eyes`, `[173:253] teeth`；
- 表情系数 $\psi \in \mathbb{R}^{383}$：分块 `[0:100] left_eye`, `[100:200] right_eye`, `[200:350] lower_face`, `[350:382] tongue`, `[382:383] pupils`；
- 关节轴角旋转 $\omega \in \mathbb{R}^{4 \times 3}$（弧度）与全局平移 $t \in \mathbb{R}^{3}$（米）。

前向求值严格按以下 5 步执行（关键热路径使用 `float32` BLAS GEMV / `matmul` 避免 192 MB `float64` 拷贝，几何累加和旋转矩阵用 `float64` 保持 `<= 1e-6` 精度）：

1. **线性形变（Identity + Expression）**：
   $$V_{\text{shaped}} = V_0 + \text{reshape}(B_{\text{id}}^{\top} \beta, (V, 3)) + \text{reshape}(B_{\text{exp}}^{\top} \psi, (V, 3))$$
   （其中 `B_id` 以连续 `(253, 3*V)` 视图存储，单次 `beta @ B_id_flat` 仅耗 ~1.5 ms，零临时张量拷贝）。
2. **关节静止位置计算（Identity-Dependent Joint Locations）**：
   $$J_0(\beta) = \bar{J}_0 + \text{reshape}(B_{J,\text{id}}^{\top} \beta, (J, 3)) \quad (\text{或按 `.npz` 实际回归器矩阵计算})$$
3. **局部旋转矩阵与 Pose Correctives（`(36, 53463)`）**：
   - 对每个关节 $j \in \{0, 1, 2, 3\}$ 用 Rodrigues 公式求 $R_j = \exp([\omega_j]_\times) \in SO(3)$；
   - 构造姿态特征向量 $\phi(\omega) = \text{vec}([R_0 - I_3,\; R_1 - I_3,\; R_2 - I_3,\; R_3 - I_3]) \in \mathbb{R}^{36}$；
   - 叠加姿态修正位移：
     $$V_{\text{corr}} = V_{\text{shaped}} + \text{reshape}(\phi(\omega) W_{\text{pose}}, (V, 3))$$
4. **前向运动学（Forward Kinematics）与 4-关节 LBS**：
   - 沿拓扑父子序计算全局刚体变换 $G_j \in SE(3)$ 与相对静止位姿蒙皮变换 $M_j = G_j \cdot \begin{bmatrix} I_3 & -J_0^{(j)} \\ 0 & 1 \end{bmatrix}$；
   - 按蒙皮权重 $W_{\text{lbs}} \in \mathbb{R}^{V \times 4}$ 向量化混合：
     $$V_{\text{posed}} = \sum_{j=0}^{3} W_{\text{lbs}}[:, j] \cdot \left(M_j^{(R)} V_{\text{corr}} + M_j^{(t)}\right) + t$$
5. **空间居中选项（Align-to-Origin）**：
   - 暴露参数 `apply_cranial_offset: bool = True`：默认扣除实测颅骨居中偏移 $\Delta_{\text{center}} = (0.0, 0.275, 0.025)\;\text{m}$，使静止鼻尖对齐至 `(0.0001, -0.0067, 0.1215) m`、皮肤质心对齐至 `(0.0, -0.0195, 0.0280) m`，与 `dervgen_head_v1` 误差 `< 2 cm`（消除 26 cm 错位，同时保留 `apply_cranial_offset=False` 与官方 `gnm_numpy.GNM` 做 `<= 1e-6` 数值等价单测！）。

### 2.3 核心数据结构与接口签名 (`synapse.recon.face_tex.gnm_model`)

```python
GNM_V3_HEAD_SHA256: str = "61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb"
GNM_V3_HEAD_SIZE_BYTES: int = 53_328_601
GNM_V3_CRANIAL_CENTER_OFFSET_M: tuple[float, float, float] = (0.0, 0.275, 0.025)

# Disentangled parameter group slices (verified on gnm_head.npz v3.0)
GNM_IDENTITY_GROUPS: dict[str, slice] = {
    "head": slice(0, 170),
    "eyes": slice(170, 173),
    "teeth": slice(173, 253),
}
GNM_EXPRESSION_GROUPS: dict[str, slice] = {
    "left_eye": slice(0, 100),
    "right_eye": slice(100, 200),
    "lower_face": slice(200, 350),
    "tongue": slice(350, 382),
    "pupils": slice(382, 383),
}
GNM_UDIM_PARTS: dict[int, str] = {
    1001: "skin",
    1002: "left_eye_inner",
    1003: "left_eye_outer",
    1004: "right_eye_inner",
    1005: "right_eye_outer",
    1006: "teeth_gums",
    1007: "tongue",
}

@dataclass(frozen=True)
class GnmSubmeshExtract:
    """Seam-split renderable submesh for one UDIM tile (1001..1007)."""
    udim_tile: int
    part_name: str
    vertices: np.ndarray                 # (V_render, 3) float32
    faces: np.ndarray                    # (F_part, 3) int32
    uvs: np.ndarray                      # (V_render, 2) float32 normalized to [0, 1]^2
    render_to_gnm_vertex: np.ndarray     # (V_render,) int32 -> index in [0, 17821)
    gnm_to_first_render_vertex: dict[int, int]  # full vertex -> first render vertex

@dataclass(frozen=True)
class GnmBarycentricLandmarks:
    """0-based 3-vertex barycentric facial landmarks (68 points)."""
    vertex_indices: np.ndarray           # (68, 3) int32 in full GNM [0, 17821) space
    weights: np.ndarray                  # (68, 3) float32, row sums == 1.0

class GnmHeadModel:
    """Zero-extra-dep pure-NumPy Google GNM Head v3.0 runtime (Apache-2.0)."""
    @classmethod
    def from_npz(
        cls,
        npz_path: str | Path | None = None,
        *,
        verify_sha256: bool = True,
        expected_sha256: str = GNM_V3_HEAD_SHA256,
    ) -> GnmHeadModel: ...

    def evaluate(
        self,
        identity: np.ndarray | None = None,          # (253,) or prefix
        expression: np.ndarray | None = None,        # (383,) or prefix
        joint_rotations: np.ndarray | None = None,   # (4, 3) axis-angle rad
        translation: np.ndarray | None = None,       # (3,) meters
        *,
        apply_cranial_offset: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]: ...          # (vertices (17821,3) f32, joints (4,3) f32)

    def evaluate_landmarks(
        self,
        full_vertices: np.ndarray,
        landmarks: GnmBarycentricLandmarks | None = None,
    ) -> np.ndarray: ...                             # (68, 3) float32

    def extract_udim_submesh(
        self,
        udim_tile: int = 1001,
        full_vertices: np.ndarray | None = None,
    ) -> GnmSubmeshExtract: ...

    def to_canonical_head_template(
        self,
        *,
        max_id_modes: int = 170,
        max_expr_modes: int = 150,
    ) -> CanonicalHeadTemplate: ...

    def rasterize_anatomical_region_masks(
        self,
        resolution: int,
    ) -> dict[str, np.ndarray]: ...                  # 12 keys matching FACE_UV_REGIONS
```

---

## §3 坐标系、Chirality、UV V 轴与接缝拆角硬契约

### 3.1 坐标系、左右对称 Chirality 与 iBUG-68 序契约 (`RV-415-02` / `RV-415-08`)

经右手定则与 [face_tex_rig.py:280-302](../python/synapse/bench/face_tex_rig.py#L280-L302) 严格核验：
- **世界空间**：右手系 Y-Up，`+Z` 朝向正前方（人脸视线方向），`+Y` 朝头顶，`+X = Y × Z` 为**角色解剖左侧**。
- **正面相机投影（OpenCV / `fitting._project_points`）**：相机位于 `(0, 0, +d)` 看向 `-Z`，正面照片中角色解剖左侧（`+X_world`）落在**图像右侧（`u_img > cx`, UV `u > 0.5`）**；角色解剖右侧（`-X_world`）落在**图像左侧（`u_img < cx`, UV `u < 0.5`）**。
- **`FACE_UV_REGIONS` 12 区与 GNM 46 顶点组显式映射表**：

| `FACE_UV_REGIONS` (观察者视角) | GNM 顶点组 (`gnm_head.npz`, 角色本体视角) | UDIM `1001` 实测质心 `(u, v)` | 备注 |
|---|---|---:|---|
| `forehead_tzone` | `forehead_region` | `(0.500, 0.715)` | 扣除 `eyebrows` |
| `eyebrows` | `right_brow` + `left_brow` *(以实盘组名核准)* | `(0.425/0.575, 0.666)` | 左右合并 |
| `eye_sockets` | `eye_sockets` (`right_eye_socket` + `left_eye_socket`) | `(0.427/0.573, 0.626)` | 左右合并 |
| `nose_tzone` | `nose_region` | `(0.500, 0.565)` | 鼻梁 + 鼻翼 |
| `left_cheek` *(图像左 `-X`)* | **`right_cheek_region`** *(角色右 `-X`)* | `(0.401, 0.464)` | ⚠️ **Chirality 显式交叉** |
| `right_cheek` *(图像右 `+X`)* | **`left_cheek_region`** *(角色左 `+X`)* | `(0.599, 0.464)` | ⚠️ **Chirality 显式交叉** |
| `upper_lip` | `upper_lip` | `(0.500, 0.484)` | — |
| `lower_lip` | `lower_lip` | `(0.500, 0.452)` | — |
| `chin_jaw` | `chin` / `jaw` 区域组 | `(0.500, 0.384)` | — |
| `left_ear` *(图像左 `-X`)* | `ears` $\cap \{x < 0\}$ | `(0.145, 0.603)` | ⚠️ **按 $x < 0$ 切分** |
| `right_ear` *(图像右 `+X`)* | `ears` $\cap \{x \ge 0\}$ | `(0.855, 0.603)` | ⚠️ **按 $x \ge 0$ 切分** |
| `neck_scalp` | 其余皮肤顶点（颈部/后脑/头皮） | 外围边界 | `1 - face_core` |

- **iBUG-68 顺序与 0-based 强制断言**（写入 `test_face_tex_gnm_model.py`）：
  1. 解析 `python/synapse/recon/face_tex/data/gnm_head_sparse_68.txt`（通过 `importlib.resources.files("synapse.recon.face_tex.data")` 读取），校验恰好 68 行、每行 `0 <= v_i < 17821`、权重非负且 $\sum w_i = 1 \pm 10^{-4}$；
  2. 校验静止鼻尖 `#30` 坐标接近 `(0.0001, -0.0067, 0.1215)`（居中后），且 `lmk[0, 0] < 0 < lmk[16, 0]`、`lmk[36, 0] < 0 < lmk[45, 0]`、`lmk[27, 1] > lmk[30, 1] > lmk[8, 1]`（若 `head_sparse_68.txt` 左右序与 iBUG 相反，必须在加载器内以确定性置换表校正并单测钉死！）。

<a id="uv-v-axis-contract"></a>
### 3.2 UV V 轴唯一事实来源契约 (`RV-415-01` 阻断修复)

为彻底终结 `topology.py` / `uv_bake.py` 与 `face_tex_rig.py` / glTF 之间的 V 轴翻转分裂，确立以下 **3 条不可违反的 UV V 轴铁律**：

1. **规范 UV 坐标语义（3D 几何空间）**：全部 `CanonicalHeadTemplate.uvs`（含 `dervgen_head_v1`、`flame_2023`、`mpfb2_head`、`metahuman_compat`、`gnm_v3`）统一采用 **OpenGL / Blender 语义**：$u \in [0, 1]$ 从左到右，$v \in [0, 1]$ 从底到顶（`v=0` 颈底，`v=1` 头顶；额头 `v ≈ 0.72` > 下巴 `v ≈ 0.38`）。
2. **内存纹理数组布局（`FacialPBRPack` 内部 NumPy `(H, W, ...)`）**：
   - 保持与既有 [topology.py:512,620,882](../python/synapse/recon/face_tex/topology.py#L512) 和 [uv_bake.py:127](../python/synapse/recon/face_tex/uv_bake.py#L127) 100% 兼容：**内存数组行号 `row = v * (H - 1)`**（即 `row = 0` 对应 `v = 0`，`row = H - 1` 对应 `v = 1`）。
   - **修复 [face_tex_rig.py:652](../python/synapse/bench/face_tex_rig.py#L652) `_sample_uv_bilinear`**：将错误的 `fy = (1.0 - v) * (h - 1)` 修正为与 `rasterize_uv_geometry` / `_bilinear_sample_2d` 完全一致的 `fy = np.clip(v, 0.0, 1.0) * (h - 1)`（确保 `gt_pack` 额头 `v=0.715` 精确采样到额头而非下巴！同步复核全部 `test_face_tex_*.py` 单测通过）。
3. **外部图像与 glTF 2.0 导出边界（`packager.py` & `_human_glb_io.py`）**：
   - glTF 2.0 规范（§3.7.2.1）规定 `TEXCOORD_0` 原点 `(0, 0)` 为图片左上角（`row = 0`）。
   - 导出 PNG/EXR 供外部渲染器与人类查看时，执行 `img_out = img[::-1]`（竖直翻转为头顶在上、下巴在下，符合行业 DCC/UV 贴图直觉），同时在导出 `.glb` 的 `TEXCOORD_0` 写入 `(u_local, 1.0 - v_local)` —— 二者双重翻转严格抵消，保证 `fulgur` / `caelum-core` / Blender / Three.js 中贴图 100% 正立！

### 3.3 UV 接缝无损拆角与 UDIM Tile 归零算法

针对 `gnm_head.npz` 的 per-corner `triangle_uvs`（`(F, 3, 2)`）：
1. **UDIM Tile 归属判定**：对每个三角面计算 3 角点 UV 质心 $(\bar{u}, \bar{v})$，确定 `tile_u = int(floor(bar_u))`、`tile_v = int(floor(bar_v))`、`udim = 1001 + tile_u + 10 * tile_v`；校验全部 `35,324` 三角面 100% 落入 `{1001..1007}`（`0` 未分配）。
2. **局部 UV 归零**：每个 Tile 内执行 `u_local = u - tile_u`、`v_local = v - tile_v` 并校验落入 `[0, 1]^2`（边界浮点容差 `1e-5` 钳制）。
3. **确定性拆角（Seam Splitting）**：在目标 Tile 三角面集合内，按字典序遍历 `(orig_vert_idx, round(u_local, 6), round(v_local, 6))` 分配连续渲染顶点号 `0 .. V_render - 1`，同步产出 `render_to_gnm_vertex: (V_render,) int32` 与 `gnm_to_first_render_vertex`；对 UDIM `1001` 校验 `V_render == 12,608`（`12,466` 唯一原始顶点 + `142` 接缝拆角顶点）、`F_skin == 24,820`。
4. **向后兼容 `CanonicalHeadTemplate` 重心关键点扩展（`PR-GNM01`）**：
   - 在 `CanonicalHeadTemplate` 新增可选字段 `landmark_bary_indices: np.ndarray | None = None` `(68, 3)` 与 `landmark_bary_weights: np.ndarray | None = None` `(68, 3)`；
   - 新增方法 `evaluate_landmarks(verts: np.ndarray) -> np.ndarray`（`(68, 3)`）：有重心表时计算 $\sum_{k=0}^2 w_{i,k} V[\text{idx}_{i,k}]$，否则回退 `verts[self.landmark_indices]`；
   - 新增方法 `evaluate_basis_at_landmarks(basis: np.ndarray) -> np.ndarray`（`(K, 68, 3)`）：供 `LandmarkPcaBaFitter` 与 `GnmNumpyBaFitter` 无缝复用，彻底消除 `verts[tpl.landmark_indices]` 硬编码！

---

## §4 声明式 Recipe 路由解耦、高密优化与 `GnmNumpyBaFitter` 算法设计

### 4.1 声明式 `FaceTexRecipeSpec`（根治 `RV-415-03` 四处 `if/else` 陷阱）

扩展 `FaceTexRecipe` 与 `CanonicalUVSpace`：
```python
CanonicalUVSpace = Literal[
    "dervgen_head_v1", "flame_2023", "mpfb2_head", "metahuman_compat", "gnm_v3"
]
FaceTexRecipe = Literal[
    "cpu_classical", "cpu_gnm", "gpu_commercial", "gpu_commercial_gnm", "gpu_sota_research"
]
```

在 `schemas.py` 定义唯一事实来源表 `FACE_TEX_RECIPE_SPECS: dict[FaceTexRecipe, FaceTexRecipeSpec]`：

| Recipe ID | `hardware` | `commercial_allowed` | `stage1_parser` | `default_fitter` | `default_uv_space` | `stage4_lane` | `required_models` |
|---|:---:|:---:|---|---|---|---|---|
| `cpu_classical` | `cpu` | `True` | `cpu_heuristic` | `landmark_pca_ba` | `dervgen_head_v1` | `classical` | `()` |
| **`cpu_gnm`** | **`cpu`** | **`True`** | `cpu_heuristic` | **`gnm_ba`** | **`gnm_v3`** | `classical` | `("gnm_v3_head",)` |
| `gpu_commercial` | `gpu` | `True` | `serving` | `mediapipe_ba` | `dervgen_head_v1` | `gpu_commercial` | `(mediapipe, segformer, iclight, controlnet_uv, skin_pbr)` |
| **`gpu_commercial_gnm`** | **`gpu`** | **`True`** | `serving` | **`face_gnm_fit`** | **`gnm_v3`** | `gpu_commercial` | `(gnm_v3_head, mediapipe, segformer, iclight, controlnet_uv, skin_pbr)` |
| `gpu_sota_research` | `gpu` | `False` | `serving` | `mica_smirk`/`vhap_flame` | `flame_2023` | `gpu_sota_research` | `(vhap, smirk, ffhq_uv, hifi3d, arcface)` |

同时在 `FaceTexConfig` 新增两个显式字段（保持默认 `None` 100% 向后兼容）：
- `fitting_backend: str | None = None`（覆盖 `recipe` 默认拟合器，如 `landmark_pca_ba`, `gnm_ba`, `mediapipe_ba`, `face_gnm_fit`, `mica_smirk`, `vhap_flame`）；
- `gnm_weights_path: str | None = None`（显式注入 `gnm_head.npz`，无需依赖全局状态）。

所有 4 个历史分支点（`ingest.py:480`、`fitting.py:604`、`delight_pbr.py:641`、`face_tex_ablation.py:477`）全部改为查表 `FACE_TEX_RECIPE_SPECS[config.recipe]`，杜绝新加 Recipe 误跌入研究轨或误报 `30`！

### 4.2 `GnmNumpyBaFitter` 三阶段活跃子空间分组正则 BA (`RV-415-08`)

针对 68 点稀疏观测（136 标量/帧）与 GNM 654-DoF 的病态欠定问题，采用 **活跃子空间冻结 + 规范自由度锁 + 三阶段粗到精阻尼高斯牛顿**：

1. **活跃参数分区与默认先验权重**：
   - **Identity（253 维）**：仅优化 `head[0:K_id_active]`（默认 `K_id_active = 80`，可通过参数调至 `170`），先验 $\lambda_{\text{id}} = 1.5$（对高频尾模态施加递增加权 $\lambda_k = \lambda_{\text{id}} (1 + 2 k / K)$）；**冻结 `eyes[170:173]` 与 `teeth[173:253]` 为 `0.0`**（皮肤 68 点零梯度）。
   - **Expression（383 维）**：优化 `left_eye[0:K_eye]`（默认 32）、`right_eye[100:100+K_eye]`（默认 32）、`lower_face[200:200+K_low]`（默认 64），先验 $\lambda_{\text{exp}} = 3.0$；**冻结 `tongue[350:382]` 与 `pupils[382:383]` 为 `0.0`**。
   - **Joints（4×3 轴角）**：
     - 冻结 `left_eye` (`j=2`) 与 `right_eye` (`j=3`) 为 `0`；
     - **规范自由度锁（Gauge Lock）**：当帧外参 `extrinsics_w2c` 为自由求解（无标定相机）时，**锁死 `head` (`j=1`) 为 `0`、仅对 `neck` (`j=0`) 施加极强正则 $\lambda_{\text{neck}} = 50.0$**（防止刚体姿态与颈/头关节共线漂移）；当外参由多视角标定固定（`fixed_cam=True`）时，解锁 `neck` + `head`（$\lambda = 2.0$）拟合头部转动！
2. **三阶段交替优化循环（`ba_iters = 4`）**：
   - **Stage A（刚体 6-DoF 相机初始化 + Huber 阻尼 GN）**：在静止 68 点重心坐标上求解每帧 `w2c`（使用精确透视雅可比 + Huber 阈值 $\delta = 4.0\;\text{px}$ 抵抗误差关键点）。
   - **Stage B（多帧锁定共享 $\beta_{\text{id}}$ 更新）**：利用预缓存的稀疏关键点基底 $B_{\text{id}}^{\text{lmk}} \in \mathbb{R}^{K_{\text{id}} \times 68 \times 3}$，向量化 `np.einsum` 组装精确透视投影雅可比：
     $$J_{\text{proj}}(X_c, Y_c, Z_c) = \begin{bmatrix} f_x / Z_c & 0 & -f_x X_c / Z_c^2 \\ 0 & -f_y / Z_c & +f_y Y_c / Z_c^2 \end{bmatrix}$$
     跨全部关键帧累加正则法方程 $(H_{\text{id}} + \Lambda_{\text{id}})\Delta\beta = g_{\text{id}} - \Lambda_{\text{id}}\beta$（包含精确先验梯度项 $-\Lambda_{\text{id}}\beta$，修复原 `LandmarkPcaBaFitter` 缺失先验梯度项导致反复迭代漂移的隐患！）。
   - **Stage C（逐帧表情 $\psi_t$ + 视频二阶时序平滑 + 可选关节/pose correctives 细调）**：仅对固定相机帧或大头姿帧用中心差分计算 `neck`/`head` 6 维雅可比，每步通过线搜索确认目标能量单调下降后接受。
3. **向后兼容 `FaceFrameFit` 扩展**：新增可选字段 `joint_rotations: np.ndarray | None = None` `(4, 3)` 与 `model_translation: np.ndarray | None = None` `(3,)`，使 Stage 5 / `PR-GNM06` 可精确复现含眼球与口腔的完整 17,821 顶点姿态！

### 4.3 高密网格光栅化与 `UVTransferLUT` 性能加速 (`RV-415-07`)

1. **跨帧不变静态 UV 光栅缓存 (`StaticUVRasterCache`)**：
   - 观察：`rasterize_uv_geometry(verts, nrms, faces, uvs, res)` 的 UV 三角面覆盖关系 `(tri_idx (R,R), w0 (R,R), w1 (R,R), valid (R,R))` **仅取决于 `(faces, uvs, resolution)`，对同一 `FaceFitState` 的全部帧完全不变！**
   - 在 `uv_bake.py` 新增 `build_static_uv_raster_cache(faces, uvs, resolution)`，每批次只执行一次 UV 光栅化（`24,820` 面约 60–90 ms），后续每帧（5 视角或 60 帧视频）通过纯向量化索引 `w0*V[i0] + w1*V[i1] + w2*V[i2]` 在 **`< 3 ms/帧`** 内求出 `pos_uv` 与 `nrm_uv`（整体提速 **10–30×**）！
2. **`UVTransferLUT` 真正接线 `@aether//geo` BVH + `k_cand=12` 回退**：
   - 在 `topology.py:build_uv_transfer_lut` 优先调用 `synapse.bridge.aether_bridge.get_aether_geo().kd_tree_closest_points`（若原生扩展可用）；
   - 纯 Python `cKDTree` 回退将 `k_cand` 从 `6` 提升至 `12`，避免 GNM 唇缘/眼睑/耳廓高长宽比三角面漏检，并满足 `dervgen_head_v1 <-> gnm_v3` 往返 `PSNR >= 38 dB`、法线角度误差 `<= 1.5°`。

---

## §5 `dervgen_serving` `face_gnm_fit` 服务契约与 `gnm_pytorch` 精修 (`RV-415-06`)

1. **全链路注册一致性**：
   - `python/dervgen_serving/schemas.py`: `SERVING_SERVICES` 新增 `"face_gnm_fit"`；
   - `python/synapse/models/profiles.py`: `FACE_TEX_MODEL_PROFILES` 新增 `"gnm_v3_head"`（`model_repo="google/gnm-v3"`, `license_id="Apache-2.0"`, `commercial_allowed=True`, `nvme_gb=0.06`, `min_vram_gb=1.5`）；
   - `python/dervgen_serving/studio_adapters.py`: `FACE_TEX_SERVING_SPECS["face_gnm_fit"]` 与 `FACE_TEX_ADAPTER_CLASSES["face_gnm_fit"]` 同步注册，`required_state_dict_keys` 锁定 `gnm_head.npz` 实盘 2D+ 数值数组键（通过 `_validate_single_weight_tensor` `rank >= 2` 校验）；
   - `tools/wire_guard.py`: `_check_face_tex_contracts()`（`L1295-1305`）同步将 `"face_gnm_fit"` 加入 `expected_services`（6 项），保证 `wire_guard.py --check` 持续守护全量路由对齐。
2. **兼容 `DERVGEN_STRICT_REAL_3D=1` 的内置 Native Runner**：
   - 为 `face_gnm_fit` 注册默认内置实时执行器：
     - **必经门禁**：验证 CAS 目录 `$CAS_DIR/face_gnm_fit/gnm_head.npz` 存在且 SHA256 匹配（缺失即 Fail-Closed 返回 HTTP `503` / `ERR_MODEL_WEIGHTS_INVALID`）；
     - **Stage 1（永远可用）**：运行 `GnmNumpyBaFitter` 求得高精度 68 点重心多帧 BA 初值；
     - **Stage 2（可选 GPU 精修）**：当 `params.get("enable_photometric_refine", True)` 且请求携带 `images_linear` + `clean_skin_masks` 时，若 `torch` 可用则启动纯 PyTorch 可微轮廓/光度精修（支持官方 `gnm_pytorch` 或内置 `GnmHeadModel` 张量化可微前向，Adam 30 步联合优化轮廓 Chamfer + 皮肤光度残差）；若调用方显式指定 `require_gpu_refine=True` 但无 `torch`/CUDA，则 Fail-Closed 抛出 `503` / `ExitCode 30`！
3. **`ServingFaceFitter` 传输协议升级**：
   - `fitting.py:ServingFaceFitter` 对 HTTP 传输统一编码 `landmarks_2d`、`images_linear`（可选下采样至 `256px` 控制单包 `< 32 MB` `_MAX_BODY_BYTES` 限额）、`clean_skin_masks`、`camera_k`、`extrinsics_w2c` 并支持接收 `joint_rotations` 与 `model_translation`；兼容现有内存 Mock Client（dict 直接传 ndarray）。

---

## §6 `FaceTexBench-v2` 无偏消融与 Fitted-Mesh 轮廓评测设计 (`RV-415-05`)

为使 `PR-GNM05` / `PR-GNM07` 能**科学、公正、不可作弊**地量化验证 `gnm_v3` 相对程序化 `dervgen_head_v1` 与研究轨 `flame_2023` 的真实提升：

1. **新增两条商用 GNM 模型轨（`benchmarks/face_tex_bench/recipes_v2.yaml`）**：
   - `cpu_gnm`（`commercial_allowed: true`, `hardware: cpu`）
   - `gpu_commercial_gnm`（`commercial_allowed: true`, `hardware: gpu`）
2. **消除“跨 UV 逐像素错位对比”**：
   - 在 `face_tex_ablation.py:run_stage_recipe_on_bundle` 中，当 `pack_l.uv_space != gt.template.uv_space` 时，先通过缓存 `UVTransferLUT(src=pack_l.uv_space, dst=gt.template.uv_space)` 将 `pack_l` / `pack_r` 迁移至 GT UV 空间后再算 UV 逐通道 $\Delta E_{00}$、法线误差与 GT G-Buffer 重渲染指标。
3. **消除“GT G-Buffer 掩盖几何优势”**：
   - 在 `FaceTexMetricsReport` 新增可选几何保真指标 `fitted_silhouette_iou`（由 `fit_state` 拟合出的 3D 网格在 `rig_eval_novel_8v` 侧脸新视角下的前景掩码 IoU vs GT 掩码），直观量化 GNM 真实人类颅面几何在 $\pm 68^\circ$ 侧脸轮廓上相对程序化椭球的净收益！
4. **消除“椭球 GT 自测偏差”与联动 `PLAN-M88-M91`**：
   - Track A 新增 `--gt-topology {dervgen_head_v1, gnm_v3}` 选项（默认 `dervgen_head_v1` 保障旧基线零回归；启用 `--gt-topology gnm_v3` 时使用真实 `gnm_head.npz` 采样多样化人类头型作为 GT，使 `cpu_classical` 与 `cpu_gnm` 站在真实人类形态上公平对决！）。
   - Track B 与 [PLAN-M88-M91 (`PR-M89-05` / `PR-M90-03` · `ADR-M88-08`)](archive/plans/plan-pipeline-eval-and-dataset-closure.md) 对齐，支持 `--data-dir` 加载真实拍摄照片/双侧光配对与 Holdout 视频；同时新增 `scripts/fetch_gnm_assets.py` 一键从 Google Drive SSOT / HuggingFace 拉取并校验 `gnm_head.npz` SHA256。

---

## §7 UDIM `1002–1007` 口腔眼眸 GLB 导出与 `Viseme15 / ARKit52 <-> GNM 383` 标定 (`RV-415-10`)

### 7.1 7-Primitive 口腔眼眸 GLB 与零跨仓 `MaterialIR v2` 映射

不修改 `aether/asset_ir/material_ir.h`（严守 Tier Q1），在 `_human_materials.py`、`_human_glb_io.py` 与 `face_tex/packager.py` 扩展多 Primitive 头部导出 `export_gnm_head_glb(...)` 与 `attach_gnm_oral_ocular_to_human_glb(...)`：

| UDIM Tile | 解剖部件 (`part_name`) | `MaterialIR v2` 类别（零改 `aether`） | glTF 2.0 PBR 默认物理参数 | 纹理与特殊属性 |
|:---:|---|---|---|---|
| **`1001`** | `skin` (`12,608` 渲染顶点) | `1` (`Skin`) | 继承 `FacialPBRPack` 全 10 通道 | `u_local = u`, `v_glTF = 1 - v` |
| **`1002`** | `left_eye_inner` (`744` 面) | `2` (`Eye`) | `roughness=0.15`, `coat=0.0` | 绑定 `EyeTextureSubPack.iris_detail`；`u_local = u - 1` |
| **`1003`** | `left_eye_outer` (`768` 面) | `2` (`Eye`) | `alphaMode="BLEND"`, `baseColorFactor=[1,1,1,0.12]`, `roughness=0.02`, `coat=1.0`, `ior=1.376` | 湿润角膜外罩；`u_local = u - 2` |
| **`1004`** | `right_eye_inner` (`744` 面) | `2` (`Eye`) | 同 `1002` | `u_local = u - 3` |
| **`1005`** | `right_eye_outer` (`768` 面) | `2` (`Eye`) | 同 `1003` | `u_local = u - 4` |
| **`1006`** | `teeth_gums` (`5,656` 面) | `0` (`GenericDielectric`) | `baseColor=[0.88,0.85,0.78,1]`, `roughness=0.18`, `coat=0.6`, `ior=1.50` | `extras.anatomical_part="oral_teeth_gums"`, `u_local = u - 5` |
| **`1007`** | `tongue` (`1,824` 面) | `1` (`Skin`) | `baseColor=[0.68,0.28,0.26,1]`, `roughness=0.25`, `subsurface=0.85`, `coat=0.5` | `extras.anatomical_part="oral_tongue"`, `u_local = u - 6` |

- **Morph Target 顶点数一致性 (`R093-PL-04b` / `NEG-136-02`)**：若为多 Primitive GNM 头模附加 ARKit52 Morph Targets，通过每个 Primitive 各自的 `render_to_gnm_vertex` 直接索引采样对应全局形态增量 `deltas_full[:, render_to_gnm_vertex, :]`（不再依赖脆弱的 3D 坐标量化反查，完美支持 `+142` UV 拆角重复坐标点！）。

### 7.2 解耦子空间 `Viseme15 / ARKit52 <-> GNM 383` 确定性标定

解决 PR #415 方向倒置与无标定算法问题，在 `python/synapse/recon/face_tex/gnm_rig_bridge.py`（由 `viseme_performance.py` 复用）实现**5-块物理隔离正则最小二乘标定**：

1. **块隔离约束（零跨区串扰）**：
   - 眼部 ARKit 通道（`eyeBlink*`, `eyeSquint*`, `eyeWide*`, `brow*`）**严格仅求解** `left_eye[0:100]` / `right_eye[100:200]` 块（其余块置 0）；
   - 颌唇 ARKit 与口型 Viseme 通道（`jawOpen`, `mouthFunnel`, `mouthPucker`, `mouthSmile*`, `PP/FF/kk/CH/SS/aa/E/ih/oh/ou`）**严格仅求解** `lower_face[200:350]` 块；
   - 舌位 Viseme（`TH`, `DD`, `RR`, `nn`）与 `tongueOut` **严格耦合** `tongue[350:382]`（主驱动：舌尖前伸/上抬至齿槽嵴）+ `lower_face[200:350]`（微开颌），**绝对禁止**非零权重泄露至眼部块！
   - 瞳孔缩放单独绑定 `pupils[382:383]`；视线注视（`eyeLook*`）优先驱动 `left_eye` / `right_eye` 关节旋转（`joint_rotations[2:4]`）。
2. **标定求解器**：对每个目标通道 $c$，利用 GNM 自带 46 解剖顶点组与 68 关键点构造物理位移目标 $\Delta V_c \in \mathbb{R}^{|S_c| \times 3}$，在其专属解耦块 $B_{\text{block}}$ 上求解岭回归：
   $$\mathbf{w}_c = \arg\min_{\mathbf{w}} \| B_{\text{block}, S_c}^\top \mathbf{w} - \Delta V_c \|_2^2 + \alpha \|\mathbf{w}\|_2^2$$
   导出确定性双向映射矩阵：
   - `viseme15_to_gnm_expr: (15, 383)`（驱动 `viseme_performance.py` 的 `wgp.2.1.performance_track` → GNM 舌颌唇逐帧驱动，保持 `Apache-2.0` `commercial_allowed=True`）；
   - `arkit52_to_gnm_expr: (52, 383)` 与 Moore-Penrose 块伪逆 `gnm_expr_to_arkit52: (383, 52)`（用于导出 ARKit52 权重驱动 `DynamicWrinkleBank` 动态皱纹！）。

---

## §8 防作弊、Fail-Closed 门禁与四问核对 (`NEG-FT01 ~ NEG-FT10`)

承接 `SYN-RFC-0072 §9.2` 已有 `NEG-FT01 ~ NEG-FT09`，本设计正式固化 **`NEG-FT10`（GNM 净室许可、SHA256 与 Fail-Closed 防回退门禁）**：

| 检查项 | 强制契约 | 触发时确定性行为 | 对应单测 |
|---|---|---|---|
| **`NEG-FT10a` 权重不入 Git** | 仓库内严禁提交 `gnm_head.npz` 或任何 `> 500 KB` 权重文件 | `test_face_tex_gnm_anticheat.py` 扫描仓库拒绝 | `PR-GNM02` / `PR-GNM05` |
| **`NEG-FT10b` 缺权重 Fail-Closed** | 请求 `gnm_v3` / `cpu_gnm` / `gnm_ba` 且本地/CAS 缺失 `gnm_head.npz` | 必抛 `AssetNotFoundError (ExitCode 20)`，严禁静默回退 `dervgen_head_v1` 椭球 | `PR-GNM02` / `PR-GNM05` |
| **`NEG-FT10c` SHA256 篡改拦截** | 生产默认路径 `gnm_head.npz` 哈希不等于 `61d78bbf...3747eb` | 必抛 `AssetNotFoundError (ExitCode 20)` 附 `agent_fix_hint` | `PR-GNM02` |
| **`NEG-FT10d` 服务轨 Fail-Closed** | `gpu_commercial_gnm` / `face_gnm_fit` 缺 `serving_client` 或无 CAS 权重 | 必抛 `BackendUnavailableError (ExitCode 30)` / HTTP `503` | `PR-GNM04` |
| **`NEG-FT10e` 净室许可隔离** | 严禁将 FFHQ 衍生 `CC BY-NC-SA` 纹理或非商拟合器混入 `cpu_gnm` / `gpu_commercial_gnm` | `--commercial-only` 下必抛 `ContractValidationError (ExitCode 10)` | `PR-GNM01` / `PR-GNM05` |
| **`NEG-FT10f` 零 Pickle 防护** | 全部 `.npz` 读取禁用 `allow_pickle=True` | AST 静态扫描 + 恶意 pickle 载荷单测拦截 | `PR-GNM02` |
| **`NEG-FT10g` V 轴与 Chirality 守卫** | 额头高 `v` 不翻转至下巴；GNM `+X` 左颊精确对齐观察者右颊 `u > 0.5` | 非对称图案渲染探针 + 顶点组掩码质心断言 | `PR-GNM02` |
| **`NEG-FT10h` 舌位解耦零串扰** | 激活 `TH/DD/RR/nn` 舌位 viseme 时，眼眶/眉毛顶点位移 `max_disp < 1e-5 m` | `test_gnm_oral_ocular_glb.py` 强制断言 | `PR-GNM06` |

### 防静默失败四问签收标准（`rfc-design-governance §5.2`）

每个 PR 合入与最终 Tier Q1 结项均须通过：
1. **存在问**：新模块/端点/脚本/单测文件真实存在且通过 `ruff`、`mypy --strict`、`import_dag_guard`、`wire_guard`、`check_doc_links`；
2. **内聚问**：`GnmHeadModel` / `GnmNumpyBaFitter` / `gnm_rig_bridge` 功能内聚，零重复造轮子，零向 `pyproject.toml` 核心依赖加包；
3. **接线问**：`cli/_recon.py`、`stages/recon.py`、`FaceTexturePipeline`、`dervgen_serving`、`FaceTexBench-v2` 与 `viseme_performance.py` 主执行流均真实消费，零孤岛死代码；
4. **执行问**：`PR-GNM07` 使用真实 `53.3 MB` `gnm_head.npz` 在 `ubuntu24` 跑出完整非空微基准、双 GT 消融、Track B `Holdout-CV` 与 `NEG-FT10` 全绿证据（详见 `§9`）。

---

## §9 真权重实测报告与 Tier Q1 跨仓晋升裁决备忘 (`PR-GNM07 / PR-GNM08 · 2026-12-09`)

> 所有数据均来自 **`ubuntu24` CPU 实盘运行** 与 **`win-dev` 物理 NVIDIA GeForce GTX 1070 (`CUDA 12.4`, `PyTorch 2.6.0+cu124`) 实卡运行**（真实官方权重 `google/gnm-v3/v3_0/gnm_head.npz`，`53,328,601` B，SHA256 `61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb`，`Apache-2.0`），严守 `R-GOV-03` 零捏造原则。

### 9.1 真权重核心性能、光栅加速与真实 CUDA Stage-2 精修实测

| 实测项 | 优化前 (`PR-GNM03`) | 实测结果 (`PR-GNM07 / PR-GNM08`) | 说明 / 规格 |
|---|---:|---:|---|
| `GnmHeadModel.forward()` 单次求值（17,821 顶点 + 4 关节 LBS + Pose Correctives） | — | **`22.84 ms`** | `ubuntu24` CPU 20 次热身均值；与官方 `gnm_numpy.GNM` 漂移 `<= 1e-6` |
| `GnmExpressionBridge.from_model()` 5 块隔离标定（15 Viseme + 52 ARKit ↔ 383 Expr） | — | **`2,549.2 ms`** | 一次性离线标定；`NEG-FT10h` 眉眼串扰 `< 1e-5 m` |
| `export_gnm_head_glb()` 7-UDIM 35,324 面 + 52 ARKit Morphs 导出 | — | **`3,356.9 ms`** | 产物体积 **`13.05 MB`**，7 Primitive / 1 Skin / 52 Morphs 全数通过 `inspect_glb_summary` |
| `_rasterize_frame_zbuffer()` 单帧 Z-Buffer（24,820 面 @ `96×96`） | `3,520 ms` | **`109.6 ms`** (**`32×`**) | `_iter_rasterized_triangle_chunks` 零逐面 Python 循环 |
| `build_static_uv_raster_cache()`（24,820 面 @ `64²` / `2048²` 冷→热命中） | `2,960 ms` (`64²`) | **`88.2 ms`** (`64²`) / **`4.42 s → 1.70 ms`** (`2048²`) | 进程内 LRU 缓存命中仅 `1.70 ms`；纯 NumPy `2048²` 5 视角拉普拉斯金字塔仍耗 `37.2 s`（需 C++/GPU 加速） |
| `bake_multiview_facial_uv()` 5 视角 Stage-3 烘焙（24,820 面 @ `64²`） | `20.69 s` | **`0.81 s`** (**`25.5×`**) | `gnm_v3` 14 视角 GT 渲染从 ~49s 降至 **`2.66 s`** |
| **HTTP `POST /v1/face_gnm_fit` CUDA Stage-2 可微精修（`win-dev` GTX 1070）** | — | **`453.0 ms`** 稳态 (`2,781 ms` 冷启动) | `gpu_refined=True`, `inference_backend=cuda_gnm_differentiable_refine`, **峰值显存 `18.68 MB`**（`<< 14 GB` 预算），`reproj_px=0.0308` |

### 9.2 双 GT 拓扑无偏消融实测 (`FaceTexBench-v2` · Track A `FT01–FT04` · `R5_cross_topo_glb` · 对称 SH2 修复后)

| GT 拓扑 (`--gt-uv-space`) | 模型轨 | 通过率 | 综合分 (`composite`) | `fitted_silhouette_iou` | `light_flip_ΔE00` | `relight_ssim` | `sss_rim_ssim` | `NEG-FT09` 极差 |
|---|---|:---:|---:|---:|---:|---:|---:|---:|
| **`dervgen_head_v1` GT** *(程序化椭球)* | `cpu_classical` | `4/4 (100%)` | `88.00` | `0.9421` | `2.115` | `0.8723` | `0.9672` | `1.458 <= 2.5` ✅ |
| **`dervgen_head_v1` GT** *(程序化椭球)* | `cpu_gnm` | `0/4` | `78.22` | `0.6245` | `7.432` | `0.7992` | `0.8942` | — |
| **`gnm_v3` GT** *(真实 3D 扫描人头形态)* | `cpu_classical` | `1/4 (25%)` | `80.97` | `0.7963` | `5.633` | `0.8654` | `0.9201` | `1.389 <= 2.5` ✅ |
| **`gnm_v3` GT** *(真实 3D 扫描人头形态)* | **`cpu_gnm`** | **`4/4 (100%)`** | **`89.61` (`+8.64`)** | **`0.9974` (`+0.2011`)** | **`1.927` (`-3.706`)** | **`0.9321` (`+0.0667`)** | **`0.9798` (`+0.0597`)** | **`1.395 <= 2.5` ✅** |

> **关键突破（`PR-GNM08` 对称正半球 SH2 照度归一化修复）**：在 `delight_facial_uv_analytical()` 中将 SH2 全局增益锚定至 7 方向左右对称正半球规范法线均照度（替代原不对称可见区原始中位数 `med_rgb`）并下调深肤色拟合亮度地板后：`FT04 (fitz_vi)` 的 `light_flip_albedo_delta_e00` 从 `9.31` 骤降至 **`2.00`**（4.65× 改善），`gnm_v3` GT 下 `cpu_gnm` 实现 **4/4 全绿（`FT01: 2.42`, `FT02: 1.03`, `FT03: 2.26`, `FT04: 2.00`，CLI `exit=0`）** 且同步提升默认 `dervgen_head_v1` 轨（`86.38 → 88.00`，`ΔE00: 2.47 → 2.12`）。

### 9.3 Track B 跨光与遮挡子集实测 (`RB01 / RB04 / RB07` · `--gt-uv-space gnm_v3`)

| 资产 (`Track B`) | `cpu_classical` (`holdout_ssim` / `ΔE00` / `score`) | **`cpu_gnm`** (`holdout_ssim` / `ΔE00` / `score`) | 净增益 (`cpu_gnm - cpu_classical`) |
|---|---|---|---|
| `RB01` (`tier_b1_cross_light_pair`) | `0.8295` / `5.72` / `78.97` | **`0.8916`** / **`1.38`** / **`86.75`** | **`+0.0621` SSIM · `-4.34` ΔE00 · `+7.78` 分** |
| `RB04` (`tier_b1_cross_light_pair`) | `0.8170` / `6.63` / `77.30` | **`0.8852`** / **`2.17`** / **`85.58`** | **`+0.0682` SSIM · `-4.46` ΔE00 · `+8.28` 分** |
| `RB07` (`tier_b3_real_occlusion`) | `0.7604` / `7.06` / `75.32` | **`0.8238`** / **`3.55`** / **`81.91`** | **`+0.0634` SSIM · `-3.51` ΔE00 · `+6.59` 分** |
| **3 例均值** | `0.8023` / `6.47` / `77.20` | **`0.8668`** / **`2.37`** / **`84.75`** | **`+0.0645` SSIM (`>> +0.02`) · `-4.10` ΔE00 · `+7.55` 分** |

### 9.4 Tier Q1 跨仓晋升裁决备忘 (`GOVERNANCE.md §10`)

| 晋升硬条件 ([PLAN §6](archive/plans/PLAN-GNM-HEAD-INTEGRATION.md#6-阶段性退出门禁与-tier-q1-跨仓晋升条件-cross-repo-promotion-gate)) | 实测结论 | 状态 |
|---|---|:-:|
| 1. 真权重垂直切片全通（`ubuntu24` CPU + 真实 CUDA GPU） | `ubuntu24` CPU 全链（Stage 1–5 / 7-UDIM GLB / `FaceTexBench-v2` `exit=0`）+ `win-dev` GTX 1070 真实 CUDA HTTP `/v1/face_gnm_fit`（`gpu_refined=True`, `453 ms`, `18.68 MB` VRAM）均实机全通（Colab 全栈神经去光照 `IC-Light` 留待 ADC 刷新后可选复核） | ✅ 双端实机全通 |
| 2. 量化收益硬实证（三项至少两项净胜） | **三项全胜**：`fitted_silhouette_iou` **`+0.2011`**（门禁 `>= +0.05`）、`light_flip_ΔE00` **`1.927`**（门禁 `<= 3.5` GPU / `<= 4.5` CPU）、`holdout_cv_ssim` **`+0.0645`**（门禁 `>= +0.02`） | ✅ 全面达标 |
| 3. 肤色公平性 (`NEG-FT09 <= 2.5`) 与 `NEG-FT01..10` | `NEG-FT01..10`（含 `NEG-FT10a..h`）100% 全绿；双 GT `NEG-FT09` 全部通过（`gnm_v3` GT 极差 **`1.395 <= 2.5`**、`dervgen_head_v1` GT 极差 **`1.458 <= 2.5`**） | ✅ 完全达标 |
| 4. 性能与显存预算（GPU `<= 14 GB` / 2K `< 2.5s` CPU） | CUDA 峰值显存 **`18.68 MB` (`<< 14 GB`)**、2K 静态缓存 LRU 命中 **`1.70 ms`**；纯 NumPy CPU 2K 5 视角拉普拉斯金字塔仍需 `37.2 s`（需跨仓下沉 `@aether//geo` C++ / GPU 光栅与金字塔加速方可 `< 2.5 s`） | 🟡 GPU 达标 / 2K 需下沉 C++ |
| 5. SPDX 净室与分发源固化 | `Apache-2.0` 净室审计通过，`scripts/fetch_gnm_assets.py --verify` 锁定 SHA256，零权重入 Git，零混入 FFHQ `CC BY-NC-SA` | ✅ 完全达标 |

> **最终裁决：`READY FOR CROSS-REPO RFC REVIEW（Tier Q1 单仓验证核心质量/公平性/CUDA/净室 4 项全面达标，可向 all-overview 提议跨仓晋升 RFC，并将 2K 烘焙/金字塔下沉至 @aether//geo C++ 与 fulgur 7-UDIM 渲染管线）`**。
> 在跨仓 RFC 获批前，本仓仍严守 Tier Q1 单仓边界（零修改 `aether` / `fulgur` / `caelum-core` / `foundary` / `asset-forge`，不改动默认 `dervgen_head_v1` 生产轨）。

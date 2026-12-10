---
type: Review
title: "REVIEW-PR415: PR #415 (Google GNM-v3 人头接入 RFC & Plan) 深度拆解、源码核验与架构改进评审"
description: "对 dervgen/synapse PR #415 (f43462d) 进行逐文件拆解与面向真实代码库的穿透评审，识别 6 项 P0 阻断级缺陷、6 项 P1 架构/算法/性能缺口与 3 项 P2 演进风险，并给出三层文档补齐（RFC v1.3 / Layer-B Design / 7-PR 可落地 Plan v2.0）的完整改进方案。"
tags: [synapse, review, pr415, gnm, facial_texture, face_reconstruction, face_tex_bench, serving, architecture]
status: superseded
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2027-06-09T00:00:00Z
related_repos: [synapse]
sources:
  - resource: "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
    title: "SYN-RFC-0072: FaceTexRecon-v1 (含 §10 GNM-v3 增补)"
  - resource: "PLAN-GNM-HEAD-INTEGRATION.md"
    title: "PLAN-GNM-HEAD-INTEGRATION"
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91: Synapse 全链路闭环与评估数据集计划 (PR #414)"
---
# PR #415 (`Google GNM-v3` 人头接入方案) 深度拆解与架构评审报告

- **评审对象**: `dervgen/synapse` **PR #415** (`f43462d` · `docs(face_tex): add GNM head integration plan and SYN-RFC-0072 v1.2 addendum [gemini4-hydrogen]`)
- **评审基准代码**: `dervgen/synapse` @ `f43462d`（`v7.2.0` + `PR #413` + `PR #414` + `PR #415`）
- **评审日期**: `2026-12-09` · **评审方**: `[gemini4-neon]`
- **总体结论**: **方向高度正确（Apache-2.0 商用 SOTA 人头拓扑精准填补 `dervgen_head_v1` 程序化椭球短板，且严守 `GOVERNANCE.md §10` Tier Q1 单仓隔离）；但原方案过于粗略（缺 Layer-B 详细设计，4 张 PR 严重超载）且与当前 `synapse` 真实源码存在 6 处 P0 级接口/行为冲突，按原表直接开工必然在 `PR-GNM01 ~ PR-GNM03` 触发大面积返工。**
- **改进后承接文档**:
  - **Layer A (RFC 契约)**: [SYN-RFC-0072 (`v1.3`)](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md#gnm-v3-addendum)
  - **Layer B (详细工程设计)**: [DESIGN_GNM_HEAD_INTEGRATION.md](../../DESIGN_GNM_HEAD_INTEGRATION.md)
  - **Layer C (可落地 7-PR 实施计划)**: [PLAN-GNM-HEAD-INTEGRATION.md (`v2.0`)](../plans/PLAN-GNM-HEAD-INTEGRATION.md)

---

## §1 PR #415 变更全量拆解 (`Dissection of f43462d`)

PR #415 为纯文档提交（5 个文件，`+110 / -6` 行），将 Google 开源 `google/GNM`（`google/gnm-v3/v3_0/gnm_head.npz`，`Apache-2.0`）立项接入 `synapse`：

| # | 变更文件 | 行数变化 | PR #415 实际交付内容 | 拆解定位与完整度评估 |
|:---:|---|:---:|---|---|
| 1 | [docs/SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) | `+27 / -3` | 增补 `§10` (`v1.2 Addendum`)：声明 `gnm_v3` UV 空间、UDIM `1001–1007` 分区、UV 拆角（`12,608` 渲染顶点）、颅骨偏移 `(0.0, 0.275, 0.025) m`、纯 NumPy 路线与 `NEG-FT10`；在 `§9.3` 增加 `GNM-01..04` 行 | 🟡 **骨架有效但缺规范收口**：状态行非标准混合写法、`NEG-FT10` 未入 `§9.2` 红线总表、缺 UV V 轴与 UDIM 归一化契约、无 Layer-B 设计链接 |
| 2 | [docs/PLAN-GNM-HEAD-INTEGRATION.md](../plans/PLAN-GNM-HEAD-INTEGRATION.md) | `+78 / -0` | 新建 78 行计划：汇总 `gnm_head.npz` 实核基线、3 条防踩坑（0-based 68 点、Chirality、UDIM 1001 质心表）、4 行摘要表（`PR-GNM01 ~ PR-GNM04`）与 3 条跨仓准出条件 | 🔴 **不足以指导编码落地**：无逐 PR 详细 API/数据结构/数学公式/测试命令；预估行数低估 2×；漏列至少 9 个必改文件与 3 处必崩单测 |
| 3 | [docs/IMPLEMENTATION_PLAN.md](../../IMPLEMENTATION_PLAN.md) | `+2 / -1` | 在总台账新增第 27 项指向 `PLAN-GNM-HEAD-INTEGRATION.md` | ✅ 索引已同步（需随 `v2.0` 7-PR 与 Design 文档更新） |
| 4 | [docs/plans-and-audits-index.md](../../plans-and-audits-index.md) | `+1 / -1` | 在 `SYN-RFC-0072` 条目补充 `PLAN-GNM-HEAD-INTEGRATION.md` 链接 | ✅ 索引已同步（需补充 Design 与 Review 链接） |
| 5 | [docs/index.md](../../index.md) | `+2 / -1` | 新增 `PLAN-GNM-HEAD-INTEGRATION.md` 行并更新活文档计数 `79 -> 80` | ✅ 索引已同步（需纳入新增 2 篇文档更新至 `82`） |

### 1.1 PR #415 值得保留并强化的高价值实核资产

评审首先确认 PR #415 中 **5 项经过实盘验证的宝贵结论** 必须完整保留为硬契约：
1. **Tier Q1 单仓隔离合规性**：严格遵循 `all-overview/rfcs/GOVERNANCE.md §10`，在真权重垂直切片与量化收益实证前零修改 `aether` / `fulgur` / `caelum-core` / `foundary` / `asset-forge`。
2. **`gnm_head.npz` v3.0 实盘基线**：`53,328,601` 字节、SHA256 `61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb`、`17,821` 顶点 / `35,324` 三角面、`253` 身份 / `383` 表情 / `4` 关节 / `(36, 53463)` pose correctives、`7` 个 UDIM Tile 全覆盖（`0` 未分配）。
3. **UV 接缝拆角铁律**：按 `(orig_vert, round(u, 6), round(v, 6))` 拆角得到 `12,608` 皮肤渲染顶点（`+142` 拆分顶点 / `24,820` 三角面），避免后脑/颈部 UV 撕裂。
4. **`head_sparse_68.txt` 0-based 索引防坑**：显式禁止按 OBJ 1-based 减 1（避免 1.4–7.3 cm 关键点漂移）。
5. **右手系 Chirality 实核**：经右手定则与 [face_tex_rig.py](../../../python/synapse/bench/face_tex_rig.py#L280-L302) 复核，GNM 角色本体 `+X`（角色左侧）在正面相机投影下落在图像右侧 `u > 0.5`，与 [topology.py](../../../python/synapse/recon/face_tex/topology.py#L541-L542) 观察者视角 `left_cheek (u=0.35)` / `right_cheek (u=0.65)` 严格互补，PR #415 的 chirality 警告 100% 正确。

---

## §2 深度源码核验与 15 项评审发现 (`RV-415-01 ~ RV-415-15`)

通过逐行审计 `python/synapse/recon/face_tex/*.py`、`python/dervgen_serving/*.py`、`python/synapse/bench/face_tex_*.py`、`python/synapse/recon/_human_*.py`、`python/synapse/recon/viseme_performance.py`、`python/synapse/cli/_recon.py`、`python/synapse/pipeline/stages/recon.py`、`python/synapse/morph/sanitizer.py` 及全部 18 个 `tests/test_face_*.py` + `tests/test_atlas_p0_p1_hardening.py`，共检出 **15 项结构性缺陷与盲点**：

### 2.1 阻断级缺陷（`P0` · 共 6 项 — 不修复则必然崩溃或产出错误结果）

| ID | 缺陷标题 | 真实源码证据 (`file:line`) | 按原案开工的必然故障 | 改进方案与归口 PR |
| :---: | :--- | :--- | :--- | :--- |
| **`RV-415-01`** | **UV V 轴方向在 `face_tex` / `face_tex_rig` / `glTF` 间存在隐性反转冲突** | [topology.py:512-514,620,882](../../../python/synapse/recon/face_tex/topology.py#L512-L514)、[uv_bake.py:127](../../../python/synapse/recon/face_tex/uv_bake.py#L127) 均以 `row = v*(R-1)`（`v=0` 在第 0 行，额头 `v=0.715` 在数组底部）；但 [face_tex_rig.py:652](../../../python/synapse/bench/face_tex_rig.py#L652) `_sample_uv_bilinear` 使用 `fy = (1.0 - v)*(H-1)` 做了 V 翻转；且 glTF 2.0 `TEXCOORD_0` `(0,0)` 为图像左上角 | 1. 在 `FaceTexBench-v2` 中用 `gnm_v3`（非上下对称真实人脸 UV，额头 `v=0.715` / 下巴 `v=0.384`）光栅渲染时，`_sample_uv_bilinear` 会把下巴纹理贴到额头上！<br/>2. 导出 PNG/GLB 时如未统一 `v_tex = 1.0 - v_uv`（或导出翻行），外部 3D 查看器中人脸贴图上下颠倒 | 在 [DESIGN §3.2](../../DESIGN_GNM_HEAD_INTEGRATION.md#uv-v-axis-contract) 钉死唯一 UV V 轴 SSOT（内部统一 `row = v * (R-1)` 并在 `face_tex_rig._sample_uv_bilinear` 与 `packager` PNG/GLB 导出层显式对齐 + 编写非对称额头/下巴像素探针单测）；归口 **`PR-GNM02`** & **`PR-GNM06`** |
| **`RV-415-02`** | **多处硬编码 `verts[tpl.landmark_indices]` 与全网格/皮肤子网顶点域错位** | [fitting.py:273,283,311,312,402](../../../python/synapse/recon/face_tex/fitting.py#L273-L312)、[face_tex_rig.py:1011](../../../python/synapse/bench/face_tex_rig.py#L1011)（PR #415 漏列！）直接索引 `verts[tpl.landmark_indices]`；且 `head_sparse_68.txt` 索引域是全头 `17,821` 顶点，而 `CanonicalHeadTemplate("gnm_v3")` 仅含拆角后 `12,608` 皮肤顶点 | 1. 索引直接越界 (`IndexError`) 或错位指向错误顶点；<br/>2. 原案把 `CanonicalHeadTemplate` 重心化推迟到 `PR-GNM02`，导致 `PR-GNM01` 产出的 `gnm_v3` 模板无法与现有 `fitting.py` / `face_tex_rig.py` 协同 | 在 **`PR-GNM01`** 即刻于 `CanonicalHeadTemplate` 新增 `landmark_bary_indices: (68,3) | None`、`landmark_bary_weights: (68,3) | None` 及统一方法 `evaluate_landmarks(verts)` / `evaluate_basis_at_landmarks(basis)`，保留 `landmark_indices`（取最大权重顶点的皮肤重映射索引）向后兼容；同时升级 `face_tex_rig.py:1011`；对 `head_sparse_68.txt` 做全 68 点皮肤域归属与 iBUG-68 左右序断言 |
| **`RV-415-03`** | **4 处 `config.recipe` 硬编码分支会直接击毁 `cpu_gnm` 与 `gpu_commercial_gnm` 商用轨** | [ingest.py:480](../../../python/synapse/recon/face_tex/ingest.py#L480)、[fitting.py:604-609](../../../python/synapse/recon/face_tex/fitting.py#L604-L609)、[delight_pbr.py:641,662-668](../../../python/synapse/recon/face_tex/delight_pbr.py#L641-L668)、[face_tex_ablation.py:477](../../../python/synapse/bench/face_tex_ablation.py#L477) 全以 `if recipe == "cpu_classical"` / `elif recipe == "gpu_commercial"` / `else: gpu_sota_research` 二/三分叉 | 新增 `cpu_gnm` / `gpu_commercial_gnm` 后：<br/>1. `cpu_gnm` 落入 `else` 分支，在 Stage 1/4 与 `face_tex_ablation.py:477` 误抛 `BackendUnavailableError(30)` 并尝试加载非商用 `ffhq_uv_inpaint`/`hifi3d_pbr_skin` 触发 `NEG-FT01`！<br/>2. `gpu_commercial_gnm` 在 `fitting.py:609` 与 `delight_pbr.py:662` 同样误落入非商用研究轨！ | 引入声明式 `FaceTexRecipeSpec` 元数据表（定义每条 Recipe 的 `hardware: cpu|gpu`、`stage1_mode`、`default_fitter`、`stage4_mode`、`default_uv_space`、`required_models`）并在 `FaceTexConfig` 新增显式 `fitting_backend: str | None` 与 `gnm_weights_path: str | None`，彻底消除 4 处裸字符串 `if/else`；归口 **`PR-GNM01`** |
| **`RV-415-04`** | **`CanonicalHeadTemplate` 线性模型与 GNM 4-关节 LBS + 96MB 基底内存爆炸冲突** | [topology.py:57-78](../../../python/synapse/recon/face_tex/topology.py#L57-L78) `deform()` 仅做纯线性 `float64 tensordot`；[face_tex_rig.py:733,1006](../../../python/synapse/bench/face_tex_rig.py#L733-L735) 按 `template.expr_names`（8 维命名表情）查字典构造 `expr_vec` | 1. `(253, 12608, 3)` + `(383, 12608, 3)` 基底转 `float64` 单次 `deform()` 瞬时分配 `~192 MB`，多帧 BA/Bench 会严重 OOM/超时；<br/>2. 丢弃 4 关节 LBS 与 pose correctives；<br/>3. `rig_orbit_60f_expr` 的 `brow_raise`/`nasolabial_smile` 语义权重在 383 维无名 PCA 空间全部失效归零 | 物理分层：`GnmHeadModel`（完整 17,821 顶点、4 关节 LBS + pose correctives + `float32` BLAS 矩阵乘 + 缓存 `(68, K)` 稀疏关键点基底）与轻量 `CanonicalHeadTemplate`（皮肤子网投影 + 可选 `gnm_model` 句柄与语义表情适配）；归口 **`PR-GNM02`** & **`PR-GNM03`** |
| **`RV-415-05`** | **`FaceTexBench-v2` 跨拓扑对比错位 + “椭球 GT 自测”导致 GNM 量化增益失真** | [face_tex_ablation.py:728-757](../../../python/synapse/bench/face_tex_ablation.py#L728-L757) 直接拿 `pack_l`（`gnm_v3` UV）与 `gt_pack`（`dervgen_head_v1` UV）逐像素求 $\Delta E_{00}$，并用 **GT 几何 G-Buffer** 重渲染（[face_tex_ablation.py:751](../../../python/synapse/bench/face_tex_ablation.py#L751)）；且 [run_face_tex_bench.py:274](../../../scripts/run_face_tex_bench.py#L274) 与 [face_tex_ablation.py:939](../../../python/synapse/bench/face_tex_ablation.py#L939) Track A/B 默认用 `dervgen_head_v1` 椭球合成 GT | 1. 不同 UV 空间逐像素对比产出垃圾分数；<br/>2. 用 GT G-Buffer 重渲染永远无法体现 GNM 几何/侧脸轮廓优势；<br/>3. 在椭球 GT 上测 GNM，椭球拟合器对自身零几何误差，GNM 反而因域差得分偏低，导致 `§3` 准出条件逻辑死锁！ | 1. UV 域对比前若 `pack.uv_space != gt.template.uv_space`，先经缓存 `UVTransferLUT` 对齐；<br/>2. 新增 **Fitted-Mesh 渲染评价**（渲染 `fit_state` 拟合出的 3D 网格计算 `silhouette_iou` 与 novel-view Holdout PSNR/SSIM）；<br/>3. Track A 增设 `gnm_v3` 真扫描形态 GT 评测轨，Track B 对齐 `PLAN-M88-M91`（PR #417 细化后的 `PR-M89-05` / `PR-M90-03`） 真实照片加载器；归口 **`PR-GNM05`** |
| **`RV-415-06`** | **`dervgen_serving` `face_gnm_fit` 与 `strict_real_3d`、`SERVING_SERVICES`、`wire_guard`、传输协议及既有测试存在 5 重断点** | [studio_adapters.py:803-815](../../../python/dervgen_serving/studio_adapters.py#L803-L815) 在 `strict_real_3d=True`（默认）先查 `ReconModelRunnerRegistry`；[fitting.py:481-492](../../../python/synapse/recon/face_tex/fitting.py#L481-L492) 仅传 `landmarks_2d`（不传图像/掩码/相机且未 `encode_ndarray`）；[wire_guard.py:1295-1305](../../../tools/wire_guard.py#L1295-L1305)、[test_face_tex_cli_and_stage.py:124-132](../../../tests/test_face_tex_cli_and_stage.py#L124-L132)、[test_atlas_p0_p1_hardening.py:252-283](../../../tests/test_atlas_p0_p1_hardening.py#L252-L283) & [test_face_tex_schemas.py:33,80](../../../tests/test_face_tex_schemas.py#L33) 硬编码服务数/Profile 数 | 1. 未注册内置 `face_gnm_fit` runner 会在 `strict_real_3d=1` 直接 `503`，绕过纯 NumPy CAS `.npz` 路径；<br/>2. 缺图像/掩码/相机输入导致 `gnm_pytorch` 轮廓/光度精修无数据可算；<br/>3. 静态门禁 `tools/wire_guard.py --check` 及既有单测 `test_face_tex_schemas.py` / `test_face_tex_cli_and_stage.py` / `test_atlas_p0_p1_hardening.py` 必红 | 同步更新 `SERVING_SERVICES`、`FACE_TEX_SERVING_SPECS`、`FACE_TEX_ADAPTER_CLASSES`、[tools/wire_guard.py](../../../tools/wire_guard.py) 并注册原生 `face_gnm_fit` runner（NumPy BA + 可选 `gnm_pytorch` 轮廓/光度精修）；升级 `ServingFaceFitter` 透传 `images_linear`/`clean_skin_masks`/`camera_k`/`extrinsics_w2c` 及 ndarray 编解码；同步更新 3 处既有门禁单测；归口 **`PR-GNM01`** & **`PR-GNM04`** |

---

### 2.2 架构、算法与性能缺口（`P1` · 共 6 项）

| ID | 缺口标题 | 问题分析与源码定位 | 改进设计 | 归口 PR |
| :---: | :--- | :--- | :--- | :---: |
| **`RV-415-07`** | **高密网格光栅化性能悬崖与 `UVTransferLUT` 缺失 `@aether//geo` 接线** | GNM 皮肤子网 `24,820` 三角面是 `dervgen_head_v1`（`1,218–5,074`）的 **5–20×**。[uv_bake.py:82,145](../../../python/synapse/recon/face_tex/uv_bake.py#L82) 每帧重复 Python 循环光栅化全部三角面；[topology.py:730,781](../../../python/synapse/recon/face_tex/topology.py#L730-L788) 注释称用 `aether_geo.bvh_closest_points` 但代码未接且 `k_cand=6` 在耳/唇细长三角处易漏最近面 | 1. 将 UV 网格三角→纹素重心表 `(tri_idx, w0, w1, w2)` 抽离为跨帧不变缓存（静态 UV 仅光栅一次，多帧/视频烘焙提速 **10–30×**）；<br/>2. 在 `build_uv_transfer_lut` 真正接线 `aether_bridge.get_aether_geo().bvh_closest_points`，`cKDTree` 回退升级 `k_cand=12` + 距离阈值防跨耳/颈误匹配 | **`PR-GNM02`** & **`PR-GNM03`** |
| **`RV-415-08`** | **`GnmNumpyBaFitter` 654-DoF 欠定病态、相机/头骨规范自由度冲突与雅可比缺项** | 68 关键点每帧仅 136 维观测，直接求解 `253 id + 383 expr + 12 joints + 6 cam` 严重欠定；且无标定相机 `w2c` 旋转与 `head` 关节旋转完全共线（Gauge Freedom）；此外 [fitting.py:338-339](../../../python/synapse/recon/face_tex/fitting.py#L338-L339) 省略了透视除法 $\partial/\partial Z_c$ 项，且用 Python `for m in range(K)` 循环拼雅可比 | 1. **活跃子空间冻结**：68 皮肤点 BA 默认冻结不可观测的 `80 teeth` / `32 tongue` / `1 pupil` / `left_eye` / `right_eye` 关节；<br/>2. **规范自由度锁**：无标定相机时锁 `head` 旋转为 0（仅解 `w2c`），多机标定外参固定时解锁 `neck`+`head`；<br/>3. **三阶段粗到精 + 精确透视雅可比 + 全向量化 `einsum`**：含 Huber 鲁棒加权与分组 Tikhonov 先验 | **`PR-GNM03`** |
| **`RV-415-09`** | **CLI、JobBundle Stage 与 `OmniMorph` 准入漏接** | PR #415 漏改 [cli/_recon.py:1475](../../../python/synapse/cli/_recon.py#L1475)（`--uv-space` 枚举仅 4 项）、[stages/recon.py:610](../../../python/synapse/pipeline/stages/recon.py#L610)（`face_texture_recon` 缺 `gnm_weights_path`/`fitting_backend`）与 [morph/sanitizer.py:65-78](../../../python/synapse/morph/sanitizer.py#L65-L78)（商用白名单未含 `gnm_v3`） | 在 `PR-GNM01` 补全 `--uv-space gnm_v3`、`--recipe cpu_gnm|gpu_commercial_gnm`、`--fitter`、`--gnm-weights` CLI 与 Stage 透传；显式将 `gnm_v3` 登记入 `morph/sanitizer.py` 商用白名单（`Apache-2.0`）并补单测 | **`PR-GNM01`** |
| **`RV-415-10`** | **`PR-GNM04` 瞄错门面文件、漏规范 UDIM `1002..1007` UV 归零与 `MaterialIR v2` 映射、且 `383 -> ARKit52/Viseme` 方向倒置且缺标定算法** | [composable_human.py](../../../python/synapse/recon/composable_human.py) 仅为薄门面，真逻辑在 `_human_glb_io.py` / `_human_materials.py` / `_human_rig.py`；`MaterialIR v2` 无独立 `Teeth`/`Tongue` 枚举且 Tier Q1 禁改 `aether`；UDIM `1002..1007` 的 $u \in [1, 7)$ 直接写入 glTF `TEXCOORD_0` 会导致纹理钳制拉伸；驱动 GNM 需要的是 `Viseme15/ARKit52 -> 383` 而非仅 `383 -> ARKit52` | 1. 改由 `_human_glb_io.py` + `_human_materials.py` + `packager.py` 导出 7 Primitive 多材质 GLB，逐 Tile 执行 `u_local = u - (tile - 1001)` 并保留 `extras.udim_tile`，零修改 `aether` 映射 `Skin(1)/Eye(2)/GenericDielectric(0)`；<br/>2. 基于 GNM 46 个解剖顶点组 + 5 个解耦表情块（`L-eye/R-eye/lower-face/tongue/pupil`）用块隔离正则最小二乘确定性标定双向矩阵 `M_viseme_to_gnm (383×15)`、`M_arkit_to_gnm (383×52)` 与 `M_gnm_to_arkit (52×383)`，保证舌位 `TH/DD/RR/nn` 严禁串扰眉眼 | **`PR-GNM06`** |
| **`RV-415-11`** | **`gnm_head.npz` 的 `allow_pickle=False` (`S301`) 兼容风险与 `ExitCode 20` vs `30` 边界模糊** | [studio_adapters.py:768](../../../python/dervgen_serving/studio_adapters.py#L768) 用 `np.load(path, allow_pickle=False)` 读取全量键；若官方 `gnm_head.npz` 含任意 `dtype=object` 元数据键将直接崩溃；此外 PR #415 笼统写 `ExitCode 20/30` 未区分本地文件缺失/哈希失配与远程服务不可达 | 1. `PR-GNM02` 实盘首步核验 `gnm_head.npz` 全部键 dtype，实现基于 `zipfile` + `np.lib.format.read_array(..., allow_pickle=False)` 的按需安全读取器（绝不开 `allow_pickle=True`）；<br/>2. 严格界定：本地/CAS `gnm_head.npz` 缺失或 SHA256 失配 → `AssetNotFoundError (ExitCode 20)`；`dervgen_serving` `face_gnm_fit` 不可达或 `gnm_pytorch` 缺失 → `BackendUnavailableError (ExitCode 30)` | **`PR-GNM02`** & **`PR-GNM04`** |
| **`RV-415-12`** | **4 张 PR 严重超载（单 PR 实估 `1,100–1,400` 行）且与 `PLAN-M88-M91` (PR #414) 脱节** | `PR-GNM01` 混塞 Schema + 完整 LBS 运行时 + UV 拆角 + 46 组光栅化 + LUT + 打包数据；`PR-GNM02` 混塞模板改造 + CPU BA + Serving + `gnm_pytorch`；`PR-GNM03` 混塞评测改造 + 实卡跑分；未与 PR #414/417 `PR-M89-05/M90-03`（Track B 实拍数据）衔接 | 拆解为 **3 Waves × 7 张高内聚原子 PR（`PR-GNM01 ~ PR-GNM07`）**，每张严格 `320–580` 行、单一职责、独立验收，并显式声明与 `PLAN-M88-M91` Track B 数据拉取的协同契约 | 全计划 **`v2.0`** |

---

### 2.3 文档治理与可演进性改进（`P2` · 共 3 项）

| ID | 问题点 | 具体表现 | 改进措施 |
| :---: | :--- | :--- | :--- |
| **`RV-415-13`** | **缺少 Layer-B 详细设计文档与现状对齐看板** | 违背 `rfc-design-governance` 三层分流（RFC ↔ Design ↔ Plan）；PR #415 将设计片段塞入 78 行 Plan | 新建 [DESIGN_GNM_HEAD_INTEGRATION.md](../../DESIGN_GNM_HEAD_INTEGRATION.md) 含 `As-Built vs RFC Target` 看板、完整类型签名、数学公式、数据流时序图与边缘防护 |
| **`RV-415-14`** | **`SYN-RFC-0072` 元数据与红线编号不一致** | YAML 缺 `rfc_status`、正文状态行混写 `Implemented / Proposed`、`NEG-FT08/09/10` 未汇入 `§9.2` 红线总表、`§9.3` 目标完成日期误填当日 `2026-12-09`、头部未互链 `PLAN-GNM-HEAD-INTEGRATION.md` 与 Design；`PLAN` 原稿硬编码单一执行模型与过期分支名 `feat/gnm-01-plan-and-core` | 修订 `SYN-RFC-0072` 至 **`v1.3`**，统一 `rfc_status: Implementing`，补齐 `§9.2` `NEG-FT08..10` 与双向导航；同步更新 `DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md`、`IMPLEMENTATION_PLAN.md`、`plans-and-audits-index.md`、`index.md` |
| **`RV-415-15`** | **`FaceFrameFit` / `FacialPBRPack` 扩展字段与 wheel 打包规范缺失** | `FaceFrameFit` 缺 `joint_rotations` / `model_translation` 承接 `PR-GNM06` 口腔眼眸 GLB；[pyproject.toml:87-88](../../../pyproject.toml#L87-L88) `package-data` 仅含 `py.typed` 与 `bench/scenarios/*.json`，未含 `recon/face_tex/data/*`；缺 `scripts/fetch_gnm_assets.py` 确定性分发脚手架 | 在 `PR-GNM01` 扩展可选向后兼容字段并配置 `package-data` + `importlib.resources` 读取；在 `PR-GNM05` 新增 `scripts/fetch_gnm_assets.py`（支持 HuggingFace / Drive SSOT / CAS SHA256 校验）与 `justfile` 快捷命令 |

---

## §3 关键架构改进前后对比 (`Before vs After`)

| 维度 | PR #415 原案 (`v1.0`) | 改进后方案 (`v2.0` · 本评审落地) |
|---|---|---|
| **文档三层结构** | RFC §10（27 行）+ 粗略 Plan（78 行），无 Design、无 Review | Layer A [SYN-RFC-0072 v1.3](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md#gnm-v3-addendum) + Layer B [DESIGN_GNM_HEAD_INTEGRATION.md](../../DESIGN_GNM_HEAD_INTEGRATION.md) + Layer C [PLAN-GNM-HEAD-INTEGRATION.md v2.0](../plans/PLAN-GNM-HEAD-INTEGRATION.md) + 本 Review |
| **PR 拆分粒度** | 4 张重载 PR（隐性耦合 + 实估 >1,200 行/PR） | **3 Waves · 7 张原子 PR（`PR-GNM01 ~ PR-GNM07`）**，单 PR `320–580` 行，零循环依赖 |
| **Recipe / 拟合解耦** | 沿用 3 个硬编码 `if/else` 分支（`cpu_gnm` 必崩） | 声明式 `FaceTexRecipeSpec` + `FaceTexConfig.fitting_backend` / `gnm_weights_path`，`ingest`/`fitting`/`delight_pbr`/`ablation` 全链路统一查表 |
| **几何与内存性能** | 253+383 全基底塞进 `CanonicalHeadTemplate` + 每帧 Python 循环光栅化 | `GnmHeadModel` 独立封装 + `float32` BLAS + 缓存 `(68, K)` 稀疏关键点基底 + 跨帧静态 UV 重心缓存 + `@aether//geo` BVH 接线 |
| **UV V 轴与 UDIM** | 未定义 V 轴方向与 UDIM `1002..1007` 归一化 | 显式锁定 `v_uv` 与图像行序契约（修复 `face_tex_rig` 翻转冲突）+ 导出 GLB 逐 Tile 归零 `u_local = u - (tile - 1001)` |
| **FaceTexBench 公平性** | 仅在 `dervgen_head_v1` 椭球 GT 上用 GT G-Buffer 评测（无法测出 GNM 轮廓优势） | 跨拓扑 LUT 对齐 + **Fitted-Mesh 渲染 `silhouette_iou`** + `gnm_v3` 真形态 GT 轨 + 衔接 `PLAN-M88-M91` Track B 实拍数据 |
| **口腔眼眸与 Viseme** | 错标 `composable_human.py`；`383 -> ARKit52` 方向倒置且无标定方法 | 精准落位 `_human_glb_io.py` / `_human_materials.py` / `packager.py`；5 块隔离正则最小二乘双向标定 `Viseme15/ARKit52 <-> GNM 383` |
| **Fail-Closed 门禁** | 笼统 `ExitCode 20/30`；未防 `allow_pickle=False` 踩坑 | 明确 `20`（本地/CAS 缺失或 SHA256 失配）vs `30`（Serving/`gnm_pytorch` 不可用）；`zipfile` + `allow_pickle=False` 安全读取器 + `NEG-FT10` 独立反作弊单测 |

---

## §4 评审签收状态

- [x] PR #415 5 份变更文件全部逐行核验完毕
- [x] `synapse` 相关 15+ 核心源码与 19 份单测完成交叉对照
- [x] 15 项发现（`RV-415-01 ~ RV-415-15`）全部映射至 [DESIGN_GNM_HEAD_INTEGRATION.md](../../DESIGN_GNM_HEAD_INTEGRATION.md) 与 [PLAN-GNM-HEAD-INTEGRATION.md](../plans/PLAN-GNM-HEAD-INTEGRATION.md)（`v2.0`）
- [x] `SYN-RFC-0072` 同步升级至 `v1.3` 并补全索引互链

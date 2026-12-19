---
type: RFC
rfc_id: "SYN-RFC-0072"
rfc_status: Implementing
title: "SYN-RFC-0072: 面向单图、多视角与视频的写实人脸 PBR 贴图重建管线与评测规范 (FaceTexRecon-v1)"
description: "基于工业界成熟人脸 3DMM/FLAME 参数化拟合、19 类人脸语义分割、多视角/视频可见性加权光度 UV 融合、分析+神经双轨皮肤去光照与全套 OpenPBR/MaterialIR v2 皮肤/眼眸/动态皱纹贴图分解技术，在 synapse 中建立商业许可安全、可跨拓扑 UV 迁移、可量化评测的端到端人脸贴图重建流水线与 FaceTexBench-v1 基准。"
tags: [synapse, rfc, facial_texture, face_reconstruction, pbr, skin, openpbr, material_ir, uv_baking, delighting, flame, mediapipe, arkit52, benchmark]
status: active
created_date: "2026-12-07"
last_revised: "2026-12-09"
stale_after: 2028-12-07T00:00:00Z
related_repos: [synapse, aether, fulgur, caelum-core, foundary, asset-forge, grand-studio, all-overview]
---
# SYN-RFC-0072: 面向单图、多视角与视频的写实人脸 PBR 贴图重建管线与评测规范 (`FaceTexRecon-v1`)

> **Namespace Alias**: `SYN-RFC-0072` (repo-local design RFC). Not to be confused with ecosystem-canonical `all-overview/rfcs/0072` (`0072-vfx-showcase-and-dual-track-visual-benchmark.md`).

- **RFC 编号**: `SYN-RFC-0072`
- **标题**: 面向单图、多视角与视频的写实人脸 PBR 贴图重建管线与评测规范 (`FaceTexRecon-v1`)
- **状态**: `Implementing`（`v1.1` 基线已落地 `PR #384–#398`；`v1.3` Google GNM v3.0 单仓扩展已定稿设计并拆解 7 张原子 PR 推进中）
- **创建日期**: `2026-12-07`
- **最后修订**: `2026-12-09 (v1.3 — 吸纳 PR #415 深度评审改进，补齐 Layer-B 详细设计、UV V 轴 SSOT、UDIM 1002–1007 归一化、NEG-FT08..10 正式红线与 7-PR 追踪矩阵)`
- **发起方**: DervGen 数字人与神经逆渲染架构组 (`[gemini4-neon]`)
- **关联 PR / Issue**: `PR #383`（RFC/Plan）、`PR #384`（M82）、`PR #386`（M83）、`PR #388`（M84）、`PR #389`（M85）、`PR #390`（M86）、`PR #394–#398`（`FaceTexBench-v2`）及 `PR #415`（GNM-v3 立项）
- **关联详细设计与评审 (Layer B)**: [DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md](DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md)（`FaceTexBench-v2`） · [DESIGN_GNM_HEAD_INTEGRATION.md](DESIGN_GNM_HEAD_INTEGRATION.md)（`SYN-0072-GNM` 详细设计） · [REVIEW-PR415-GNM-HEAD-INTEGRATION.md](archive/audits/REVIEW-PR415-GNM-HEAD-INTEGRATION.md)（PR #415 源码评审）
- **关联落地计划 (Layer C)**: [PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md](archive/plans/PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md)（已封板） + [PLAN-FACE-TEX-BENCH-V2.md](archive/plans/PLAN-FACE-TEX-BENCH-V2.md)（已封板） + [PLAN-GNM-HEAD-INTEGRATION.md](archive/plans/PLAN-GNM-HEAD-INTEGRATION.md)（`v2.0` · `PR-GNM01 ~ PR-GNM07` 进行中）
- **仓库内既有底座**: [face.py](../python/synapse/refine/face.py) · [delight.py](../python/synapse/recon/delight.py) · [_delight_multiview.py](../python/synapse/recon/_delight_multiview.py) · [texture_extractor.py](../python/synapse/recon/loop/texture_extractor.py) · [composable_human.py](../python/synapse/recon/composable_human.py) · [_human_materials.py](../python/synapse/recon/_human_materials.py) · [profiles.py](../python/synapse/models/profiles.py) · [pyramid.py](../python/synapse/render_core/pyramid.py) · [aces_color.py](../python/synapse/style/aces_color.py)
- **关联仓库与生态规约**: `synapse`, `aether`, `fulgur`, `caelum-core`, `foundary`, `asset-forge`, `grand-studio`, `all-overview` · [SYN-RFC-0060](SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) · [SYN-RFC-0061](SYN-RFC-0061-LOCAL-REFINEMENT-AND-MULTI-MODEL-FUSION.md) · [SYN-RFC-0062](SYN-RFC-0062-INVERSE-RENDERING-AND-3D-NEURAL-CLOSED-LOOP.md) · [SYN-RFC-0071](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · 生态 `RFC 0023` / `RFC 0039` / `RFC 0044` / `RFC 0091` / `RFC 0093` / `RFC 0094` / `RFC 0099` / `RFC 0102` / **`RFC 0127`**（§10 GNM-v3 正式晋升规约）

---

## §0 仓库与模块就绪状态矩阵 (`Repository Readiness Matrix · 2026-12-07 实核`)

> [!IMPORTANT]
> 本 RFC 涉及上下游渲染与 DCC 资产契约对齐，但**全部新增算法、推理适配、打包与评测代码 100% 收敛于 `synapse` 仓库落地**，其余生态仓库均以既有稳定契约零改造消费，不引入跨仓破坏性变更。

| 仓库 (层级) | 存在 | 代码成熟度 | 无头模式 | 已有可直接复用的底座与符号 | 本 RFC (`FaceTexRecon-v1`) 增量范围 |
|---|:---:|:---:|:---:|---|---|
| **`synapse`** (`L2.5`) | ✅ | 🟢 生产级 | ✅ | `refine/face.py`（`CanonicalAnchorGallery` 512-D 身份锚库与视线校验）；`recon/delight.py` & `_delight_multiview.py`（L2 SH 去光照与多视角 UV 累积）；`recon/loop/texture_extractor.py`（`PBRTextureSet` 与切空间法线烘焙）；`recon/composable_human.py` & `_human_materials.py`（`ARKit52`、`MaterialCategory::Skin/Eye`、Toksvig 与 `wrinkleTensionWeight`）；`render_core/pyramid.py`（拉普拉斯金字塔）；`style/aces_color.py`（ACEScg 色彩管线）；`models/profiles.py` & `dervgen_serving`（多模型 LRU 推理服务）；`ReconBench-v1` 基准框架 | **唯一主施工仓（14 卡）**：新增 `synapse.recon.face_tex` 子包（摄取/语义解析/3DMM 拟合/多视角 UV 烘焙/皮肤去光照与 10 通道 PBR+眼眸+动态皱纹分解/跨拓扑 UV 迁移/引擎打包）、`metrics/face_texture.py`、`bench/face_tex_bench.py`、`cli/_recon.py` (`face-texture`)、`pipeline/stages/recon.py` (`face_texture_recon`) 与 `dervgen_serving` 人脸模型路由 |
| **`aether`** (`L0`) | ✅ | 🟢 生产级 | ✅ | `asset_ir/material_ir.h` (`MaterialIR v2`, `RFC 0091`/`0102`) 已完整定义 `kSkin`/`kEye`、`base_color_map`、`normal_map`、`coat_normal_map`、`metallic_roughness_map`、`ao_map`、`displacement_map`、`thickness_map`、`fuzz_mask_map`、`wrinkle_map`、`iris_detail_map` 及 `udim_tile_set_index`；`@aether//geo` 提供几何/UV/SH 原生算子 | **零改造消费**：`FacialPBRPack` 导出严格 1:1 对齐 `MaterialIR v2` 全部皮肤与眼眸字段，并通过 `aether_bridge` 复用底层 SH/色彩/几何算子 |
| **`fulgur`** (`L1`) | ✅ | 🟢 生产级 | ✅ | `RFC 0091` `domain_digital_human` 双叶皮肤 BSDF（`Dual-Normal`、`specular_dual_lobe_mix`、`thickness_map` SSS、`fuzz_mask_map` 毳毛、`wrinkle_tension_weight`）与眼眸光学（`eye_iris_depth`、`eye_limbus_darkening`、`iris_detail_map`）；无头 `asset-viewer` | **零改造消费**：直接消费 `.glb` / `MaterialIR v2` 人脸贴图包；同时作为 `FaceTexBench-v1` 默认多光源重打光（Relighting）渲染器 |
| **`caelum-core`** (`L2`) | ✅ | 🟢 生产级 | ✅ | 离线路径追踪 `GPUOpenPBRParams`（256B，支持 Random-Walk SSS、微置换、双层法线与 16F/32F OpenEXR 贴图） | **零改造消费**：直接消费本管线产出的 16-bit OpenEXR 皮肤 PBR 贴图包，并作为离线光追重打光对标轨 |
| **`foundary`** (`L1`) | ✅ | 🟢 生产级 | ✅ | Go 1.27.4 算力调度与 `dervgen_serving` 单卡容器生命周期管理 | **零改造消费**：通过无状态 `face_texture_recon` JobBundle Stage 与 `dervgen_serving` HTTP 端点调度 |
| **`asset-forge` / `grand-studio`** (`L3`) | ✅ | 🟡/🟢 | ⬜ | 消费 `ComposableHuman` `.glb` + `MaterialIR v2` + `ARKit52` 表情与材质编辑面板 | **零改造消费**：直接加载本管线挂接至头部槽位的高精皮肤与眼眸 PBR 贴图包 |

---

## §1 摘要、动机、目标与非目标 (`Summary, Goals & Non-Goals`)

### 1.1 背景与实证缺口

在 DervGen 数字人全链路中，下游渲染引擎（`fulgur` 与 `caelum-core`，`RFC 0091`）和资产系统（`@aether//asset_ir` `MaterialIR v2`、`ComposableHuman` `RFC 0093`）已经具备电影级双叶皮肤（Dual-Lobe Specular + Dual-Normal 微观毛孔 + SSS 光学厚度 + Peach Fuzz 毳毛 + 动态皱纹法线）与眼眸（角膜折射 + 虹膜视差 + 角膜缘暗环）着色能力。

然而，通过全仓源码审计，**上游“从真实视频 / 单图 / 多视角图片重建生产级人脸 PBR 贴图”的能力仍存在 5 项结构性空白**：

1. **现有 `refine/face.py` 仅做 2D 帧内重绘，不产 3D UV 贴图**：[`synapse/refine/face.py`](../python/synapse/refine/face.py)（`SYN-RFC-0061`）仅维护多角度身份嵌入锚库（`CanonicalAnchorGallery`）和视线偏差检查，服务于 2D 视频扩散局部修脸，无法产出可重打光、可绑骨驱动的 3D UV 贴图资产。
2. **通用去光照与纹理提取缺乏人脸拓扑与皮肤生理先验**：[`synapse/recon/delight.py`](../python/synapse/recon/delight.py) 与 [`synapse/recon/loop/texture_extractor.py`](../python/synapse/recon/loop/texture_extractor.py) 面向任意刚体/通用网格，仅输出 `256px` 级 4 通道基础 PBR；直接用于人脸会导致：① 强鼻影/额头油光残留（烘死光照）；② 耳后、下颌、鼻翼、眼睑、被刘海/眼镜遮挡区域出现撕裂与黑洞；③ 缺失皮肤特有的毛孔微法线（`coat_normal_map`）、SSS 厚度图（`thickness_map`）、毛孔/褶皱凹凸（`ao_cavity`/`displacement`）、毳毛掩码（`fuzz_mask_map`）及眼眸去高光虹膜贴图（`iris_detail_map`）。
3. **无规范人脸 UV 空间与跨拓扑迁移能力**：通用 3D 重建模型（如 `TRELLIS.2` / `Hunyuan3D`）输出的头模 UV 布局随机且无解剖语义，无法与 `ComposableHuman`（`ARKit52` 表情基）、`MPFB2`/`MakeHuman`、`FLAME` 或 `MetaHuman` 头部拓扑互通，也无法跨角色复用动态皱纹图与解剖粗糙度先验。
4. **未利用视频天然包含的“多角度 + 多表情 + 亚像素”红利**：一段 5–15 秒的人物抬头/转头/表情视频天然蕴含了左右侧脸可见像素、亚像素级超分信息以及中性与峰值表情（皱眉、大笑、眯眼、抬眉）之间的高频皱纹残差，但目前缺乏面向视频人脸的**姿态分桶关键帧优选、多帧锁定身份联合 BA 拟合、多帧亚像素 UV 融合与表情差分动态皱纹提取**管线。
5. **缺乏商业许可隔离与客观重打光评测门禁**：学术界主流 `FLAME` / `FFHQ-UV` / `InsightFace` 存在非商用限制（`R-LIC-01`），而生产链路需要**默认 100% 商用合规轨**与**研究 SOTA 对照轨**清晰分轨；同时缺少可量化评估“去光照纯净度（换光不变性）、身份保持、UV 接缝连续性与毛孔高频保真”的自动化回归基准。

### 1.2 核心目标 (`Goals`)

充分利用工业界与学术界**经过大规模生产验证的成熟技术**，构建 `FaceTexRecon-v1` 端到端人脸 PBR 贴图重建体系：

1. **三模态统一入口 (`Single Image` / `Multi-View` / `Video`)**：
   - **单张图片 (`single_image`)**：单帧高精 3D 头部拟合 + 可见区光度投影 + 对称先验/神经 UV 补全（补全侧脸、耳廓、下颌、颈部）+ 皮肤去光照与 2K/4K 完整 PBR 分解；
   - **多视角图片 (`multi_view`)**：多视角联合身份锁定拟合 + Z-Buffer 自遮挡/掠射角/语义解析加权投影 + 拉普拉斯金字塔多频段无缝融合 + 跨视角光照分离；
   - **单目视频 (`video`)**：自动检测与 19 类语义解析 → 姿态分桶（Yaw/Pitch 网格）与清晰度/遮挡筛选 → 分离 **中性关键帧库 (`Neutral Bank`)** 与 **峰值表情库 (`Expression Bank`)** → 多帧联合 BA 拟合（单身份 $\beta_{\text{id}}$ + 逐帧姿态/表情/SH 光照）→ 亚像素 UV 超分融合 → 同步产出静态皮肤 PBR 贴图与 **`ARKit52` 区域动态皱纹法线图**。
2. **规范 UV 空间解耦与跨拓扑重心迁移 (`CanonicalUVSpec` + `UVTransferLUT`)**：
   - 内置商用安全默认拓扑 **`dervgen_head_v1`**（`Apache-2.0` / `CC0`，对齐 `MPFB2` 与 `ComposableHuman` 头部区域），同时兼容 **`flame_2023`**（研究 SOTA 轨）、**`mpfb2_head`** 与 **`metahuman_compat`** 映射目标；
   - 通过预计算/按需生成的**稀疏重心坐标查找表 (`UVTransferLUT`)** 实现不同头部 UV 布局间的无损双线性/高次采样迁移，彻底解耦“重建算法使用的内部拓扑”与“引擎/DCC 消费的目标头部拓扑”。
3. **1:1 对齐 `RFC 0091 MaterialIR v2` 的 10 通道皮肤 + 眼眸 PBR 贴图包 (`FacialPBRPack`)**：
   - 标准产出 `1K / 2K / 4K` 全套贴图：`albedo`（线性 ACEScg/sRGB 去光照反照率）、`normal`（MikkTSpace 宏/中观法线）、`micro_normal`（微观毛孔法线，映射 `coat_normal_map`）、`roughness`（解剖分区+油光先验，含 Toksvig 粗糙度方差补偿）、`specular`（双叶皮脂高光强度）、`ao_cavity`（微孔隙/皱褶遮蔽）、`displacement`（微观高度置换）、`thickness`（耳廓/眼睑/鼻翼 SSS 光学厚度）、`fuzz_mask`（毳毛密度掩码）、`wrinkle_maps`（动态表情皱纹法线包）与可选 `iris_detail`（去角膜高光虹膜细节图）；
   - 一键输出为 `MaterialIR v2` JSON 侧车、16-bit OpenEXR（离线 `caelum-core` Lookdev）及挂载至 `ComposableHuman` 头部槽位的 `.glb`（实时 `fulgur` / `asset-forge` / `grand-studio`）。
4. **商用合规双轨与零 GPU CPU 确定性基线**：
   - 严格沿用 `SYN-RFC-0071` / `STUDIO_MODEL_PROFILES` 许可标签机制：支持 `--commercial-only` 强制过滤非商用模型（`FLAME` / `FFHQ-UV` / `InsightFace` 等）；
   - 提供 **100% 纯 CPU、零外部权重可运行的经典基线配方 (`cpu_classical`)**，保障 `ubuntu24` PR CI `< 20s` 秒级闭环验证全流程真实计算（绝非假桩）。
5. **可量化重打光评测基准 (`FaceTexBench-v1`)**：
   - 建立含多肤色/多光照/多姿态/多遮挡的合成与真实对比评测集，通过**反方向重打光不变性校验（Delighting Purity）**、光度还原、身份余弦相似度、UV 接缝梯度与高频毛孔 PSD 5 大支柱指标守护重建质量，支持 `fast / cpu-replay / gpu-nightly / gpu-weekly-all` 四档回归门禁。

### 1.3 明确非目标 (`Non-Goals`)

- **不新建常驻 Python 业务微服务 (`R-GO-01` / `R-OPS-04`)**：所有核心算法收敛在 `synapse.recon.face_tex` 纯 SDK 与单次退出的 CLI / `JobBundleWorker` Stage 中；重型 GPU 模型仅复用已获批的 `python/dervgen_serving` 无状态单卡推理侧车（`127.0.0.1:8080`）。
- **不做 2D 换脸/Deepfake 或人脸生物特征库存储**：`ArcFace` 嵌入仅在单次任务内存中用于离群帧剔除与评测打分，严禁持久化入库或用于非授权换脸；所有产出必须支持溯源元数据标记。
- **不替代整身 3D 网格重建或毛发 Groom 生成**：整身几何重建与部件拆解归口 `RFC 0093` (`ComposableHuman`) 与 `SYN-RFC-0071` (`ReconBench-v1`)；发丝曲线生成归口 `CurveGroomIR` (`RFC 0091`/`0093`)。本 RFC 聚焦**头部/面部/颈部衔接区与眼眸的超高精 PBR 贴图与微观几何细节（Normal / Micro-Normal / Displacement / Dynamic Wrinkles）重建**。
- **严禁在 Git 仓库提交大模型权重、高清扫描贴图或人物视频**：大体积测试数据与基准 GT 统一托管于 Google Drive SSOT（`gdrive:dervgen/data/benchmarks/face_tex_bench_v1/`），Git 仅保留轻量化 JSON 清单、基线指标与程序化 `fast` 用例。
- **严禁引入 GPL 依赖或纯 Python 逐像素/逐面低效循环 (`R-LIC-01` / `R-PY-01`)**：图像与 UV 栅格运算全部采用向量化 NumPy/OpenCV/SciPy 或 `@aether//geo` C++20 扩展；重型依赖（`torch`, `cv2`, `mediapipe`, `diffusers`, `OpenEXR`）全部函数内懒加载，基础依赖维持 `[numpy, pydantic]`。

---

## §2 成熟技术选型矩阵与商用许可双轨策略

> **详细规约已下沉**: §2（成熟技术选型矩阵与商用许可双轨策略）完整表格已无损迁至 [SYN-RFC-0072-ARCHITECTURE-AND-GNM-SPEC.md](SYN-RFC-0072-ARCHITECTURE-AND-GNM-SPEC.md)，以保持本 RFC 主文档 `<= 30 KB`。

## §3 总体架构、端到端数据流与三模态路由

> **详细规约已下沉**: §3（总体架构、端到端数据流与三模态路由）完整流程与参数已无损迁至 [SYN-RFC-0072-ARCHITECTURE-AND-GNM-SPEC.md](SYN-RFC-0072-ARCHITECTURE-AND-GNM-SPEC.md)，以保持本 RFC 主文档 `<= 30 KB`。

## §4 规范人脸 UV 空间与跨拓扑重心迁移契约 (`CanonicalUVSpec` & `UVTransferLUT`)

> **详细规约已下沉**: §4–§7（UV 空间、MaterialIR v2、5-Tier DAG 与 FaceTexBench 指标） 完整参数矩阵与细表已无损迁至 [SYN-RFC-0072-ARCHITECTURE-AND-GNM-SPEC.md](SYN-RFC-0072-ARCHITECTURE-AND-GNM-SPEC.md)，以保持本 RFC 主文档 `<= 30 KB`。

## §8 核心架构决策与替代方案权衡 (`ADRs & Open Questions`)

### 8.1 关键架构决策 (`ADR-FT-01 ~ ADR-FT-06`)

| 编号 | 决策主题 | 选定方案 | 否决方案与权衡依据 |
|---|---|---|---|
| **`ADR-FT-01`** | **重建范式选择** | **参数化规范 UV 光度投影 + 掩码约束神经 UV 补全 + 混合 PBR 分解** | 否决“纯扩散图生贴图（直接从肖像生成整张 UV）”：端到端扩散模型在可见区极易产生身份漂移、丢掉真实痣/疤痕/雀斑，且无法利用多视角/视频几何一致性。 |
| **`ADR-FT-02`** | **商用许可与拓扑策略** | **以 `dervgen_head_v1` (`Apache-2.0/CC0`) 为默认商用规范空间 + `UVTransferLUT` 支持 `flame_2023` / `mpfb2_head` / `metahuman_compat` 无损互转** | 否决“全链路硬编码绑定 `FLAME 2023`”：`FLAME` 权重受非商用协议限制，硬绑定会导致商业产品无法合法发版；通过 `UVTransferLUT` 即可两全其美。 |
| **`ADR-FT-03`** | **去光照验收金标准** | **强制引入双侧反方向光照输入的一致性检验（`light_flip_albedo_delta_e00`）** | 否决“仅看原视角重渲染 PSNR”：直接把带阴影的原图贴回 Albedo 也能得到极高的原视角 PSNR，但一换光源立刻穿帮；反方向光照输入的一致性是最硬核的防作弊门禁。 |
| **`ADR-FT-04`** | **皮肤材质契约** | **100% 1:1 映射 `aether/asset_ir/material_ir.h` (`MaterialIR v2` `RFC 0091`) 全部 10+1 通道** | 否决自定义私有贴图协议：复用 `RFC 0091` 的 `Dual-Normal`、`Toksvig`、`thickness_map`、`fuzz_mask_map`、`wrinkle_map` 与 `iris_detail_map`，使产物零适配直通 `fulgur` 与 `caelum-core`。 |
| **`ADR-FT-05`** | **视频动态皱纹方案** | **利用视频天然表情帧（`Expression Bank` vs `Neutral Bank`）提取 UV 高频法线差分并绑定 `ARKit52`** | 否决“视频只挑 1 张最清晰正面帧”：浪费了视频最宝贵的侧脸覆盖、亚像素超分和动态肌肉挤压皱纹信息。 |
| **`ADR-FT-06`** | **重型 GPU 推理部署** | **复用 `dervgen_serving` 无状态单卡 LRU 侧车 + 纯 CPU 经典轨零依赖回退** | 否决在 `synapse` 主包硬绑 PyTorch/Diffusers 或新建独立微服务：严守 `R-GO-01` / `R-OPS-04` 与 `pyproject.toml` 轻量基础依赖铁律。 |

### 8.2 开放讨论事项 (`Open Questions`)

1. **`OQ-FT-01`（多 Tile UDIM 与颈部-躯干无缝拼接）**：`v1.0` 默认单 Tile（1001）头部+上颈 UV，并提供颈部边界环 CIE LAB 色彩匹配接口（复用 `synapse.composite.border_ring_lab_match`）与 `ComposableHuman` 躯干 `body_skin` 衔接；`v1.1` 可扩展双 Tile UDIM（1001 面部 4K + 1002 耳/颈/后脑 2K）直接映射 `MaterialIR v2` `udim_tile_set_index`。
2. **`OQ-FT-02`（妆容与胡须分层解耦）**：浓妆（高光眼影/亮片唇彩）与浓密胡须在 `v1.0` 通过 19 类语义解析与粗糙度/高光分区保护处理；`v1.1` 可增量支持“卸妆基肤 + 可编辑妆容图层”分离，直通 `asset-forge` 材质节点编辑。

---

## §9 量化验收门禁、负向防作弊红线与实施追踪矩阵

### 9.1 正向验收门禁 (`G-FT01 ~ G-FT08`)

| Gate ID | 验证内容 | 量化通过标准 |
|---|---|---|
| **`G-FT01`** | 契约与 `MaterialIR v2` 对齐 | `FacialPBRPack` 全 10+1 通道字段、分辨率、线性色彩空间与 `aether/asset_ir/material_ir.h` 100% 校验通过，导出 JSON/EXR/GLB 往返零丢失 |
| **`G-FT02`** | 跨拓扑 UV 迁移精度 | `dervgen_head_v1` → `flame_2023` → `dervgen_head_v1` 往返迁移 Albedo `PSNR >= 38 dB`、切空间法线旋正误差 `transfer_normal_err_deg <= 1.5°` |
| **`G-FT03`** | 三模态摄取与关键帧优选 | 单图、多视角与 60 帧合成视频（含模糊帧、闭眼帧、眼镜遮挡帧、峰值表情帧）100% 正确分流 `Neutral Bank` 与 `Expression Bank`，遮挡像素剔除率 `>= 95%` |
| **`G-FT04`** | 多视角 UV 烘焙与接缝平滑 | 多视角融合后人脸有效区域覆盖 `>= 99.5%`（补全后），拉普拉斯多频段融合相对硬拼接降低接缝梯度跳变 `>= 40%`，16px Gutter 零黑边 |
| **`G-FT05`** | 去光照换光不变性 | `F1` 合成基准中，左侧硬光 vs 右侧硬光输入重建 Albedo 满足 `light_flip_albedo_delta_e00 <= 4.5`（CPU 基线）/ `<= 3.5`（GPU 商用轨），且显著优于未去光照直接投影 |
| **`G-FT06`** | 动态皱纹与眼眸去高光 | 合成表情视频能精准检出抬眉/皱眉区域动态法线残差（相关系数 `>= 0.80`）；眼部合成角膜亮斑经 `EyeTextureSubPack` 去高光后残余能量下降 `>= 80%` |
| **`G-FT07`** | `FaceTexBench-v2` 快检与仪表盘 | `just face-tex-bench-v2-fast` 在 `ubuntu24` `< 20s` 内全绿退出 `0`；自包含 HTML 报告（5 维 SVG 雷达 + 10 通道预览 + 多光源重打光图带）与 Traceboard `.tbevt` 正常产出 |
| **`G-FT08`** | 全套静态与架构门禁 | `just py-lint`、`mypy --strict`、`tools/import_dag_guard.py --check`、`tools/wire_guard.py --check`、`scripts/check_doc_links.py` 全部 0 错误 |

### 9.2 负向防作弊红线 (`NEG-FT01 ~ NEG-FT10`)

- **`NEG-FT01`（商业许可隔离闸）**：启用 `--commercial-only` 时，选用任意 `commercial_allowed=False` 模型（如 `vhap_flame_fit`、`smirk_flame_fit`、`ffhq_uv_inpaint`、`arcface_r100`）必须立即抛出 `ContractValidationError(10)`，严禁静默绕过。
- **`NEG-FT02`（GPU 轨严禁静默降级假图）**：`gpu_commercial` / `gpu_commercial_gnm` / `gpu_sota_research` 配方在目标推理后端或权重不可用时，必须 Fail-Closed 抛出 `BackendUnavailableError(30)`，严禁静默降级为纯色肤色图或 CPU 占位图并返回 `0`。
- **`NEG-FT03`（可见像素防扩散篡改闸）**：UV 补全阶段必须在高置信度可见掩码 $M_{\text{vis}} > 0.85$ 区域保留光度去光照像素（允许仅做边界羽化），单测强制验证补全前后高置信度可见区 $\Delta E_{00} \le 1.5$，防止扩散模型篡改主体五官身份。
- **`NEG-FT04`（物理反照率与法线健康红线）**：皮肤 Albedo 存在 `NaN/Inf`、大面积超范围（`< 0.02` 死黑或 `> 0.95` 过曝）或非单位法线（$\|\mathbf{n}\|$ 偏离 `1.0` 超 `0.05`）时，打包门禁必须拦截并抛 `QualityGateError(40)`。
- **`NEG-FT05`（身份混入与人脸缺失拦截）**：输入图像无人脸、有效人脸分辨率 `< 64×64` 或多视角组图中混入不同人物（身份相似度低于阈值）时，必须明确返回 `ContractValidationError(10)` 或剔除离群帧并在审计报告中显式告警，禁硬贴背景纹理。
- **`NEG-FT06`（法线切空间迁移旋正红线）**：跨拓扑迁移法线贴图时若未应用切空间局部旋转矩阵，旋转测试资产将触发法线方向误差 `> 30°` 并被单测拦截。
- **`NEG-FT07`（Colab GPU 算力防空转）**：`run_face_tex_bench_nightly_gpu.py` 无论成功/失败/超时，必须在 `finally` 清除临时 `rclone` 凭据并调用 `colab stop`。
- **`NEG-FT08`（评测视角与光场物理隔离闸）**：`FaceTexBench-v2` 评测相机阵（`rig_eval_novel_8v`）与任意输入相机最小球面夹角必须 `>= 15°`，输入与评测光场名及磁盘目录（`views_input/` vs `views_eval/`）必须严格隔离。
- **`NEG-FT09`（Fitzpatrick 肤色公平性与 VLM 不可覆盖闸）**：`FaceJevCritic` 满分不可覆盖物理/换光硬门禁；Fitzpatrick `I–VI` 跨肤色组 `light_flip_albedo_delta_e00` 极差必须 `<= 2.5`。
- **`NEG-FT10`（GNM 净室许可、SHA256、零 Pickle 与 Fail-Closed 防回退红线）**：`gnm_head.npz`（`v3_0`，SHA256 `61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb`）严禁入 Git 且读取严禁 `allow_pickle=True`；本地/CAS 缺失或 SHA256 失配必抛 `AssetNotFoundError(20)`，`dervgen_serving` `face_gnm_fit` / `gnm_pytorch` 不可达必抛 `BackendUnavailableError(30)`，严禁静默退回 `dervgen_head_v1` 程序化椭球；严禁将 FFHQ 衍生 `CC BY-NC-SA` 贴图混入商用轨；舌位 Viseme 驱动严禁向眉眼子空间串扰（`< 1e-5 m`）。

### 9.3 实施追踪矩阵 (`Tracking Matrix · PLAN-M82-M86 & PLAN-GNM-HEAD-INTEGRATION`)

| 里程碑 | Wave | PR 范围 | 状态 | 核心交付物 | 详细计划锚点 | 目标完成 | 备注 |
|---|---|:---:|:---:|---|---|:---:|---|
| **`M82`** | `W69` | `PR-FT01 ~ FT03` | ✅ 已完成 | `FacialPBRPack` Schema、规范 UV 与 `UVTransferLUT`、5 支柱评测指标核 | [PLAN-M82-M86 §3](archive/plans/PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md#m82) | `2026-12-07` | PR #384 (`a7f64b3`) |
| **`M83`** | `W70` | `PR-FT04 ~ FT06` | ✅ 已完成 | 三模态摄取/19 类解析/关键帧分桶、CPU 商用 BA 拟合与 GPU SOTA 拟合适配 | [PLAN-M82-M86 §4](archive/plans/PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md#m83) | `2026-12-07` | PR #386 (`f71b371`) |
| **`M84`** | `W71` | `PR-FT07 ~ FT09` | ✅ 已完成 | 多视角光度 UV 烘焙融合、分析+神经双轨皮肤去光照/10 通道 PBR、动态皱纹与眼眸提取 | [PLAN-M82-M86 §5](archive/plans/PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md#m84) | `2026-12-07` | PR #388 (`830d0e9`) |
| **`M85`** | `W72` | `PR-FT10 ~ FT11` | ✅ 已完成 | 16px Gutter 与 `MaterialIR v2`/EXR/GLB 打包、`ComposableHuman` 挂接、CLI/Stage/Serving | [PLAN-M82-M86 §6](archive/plans/PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md#m85) | `2026-12-07` | PR #389 (`bd4dcfe`) |
| **`M86`** | `W73` | `PR-FT12 ~ FT14` | ✅ 已完成 | `FaceTexBench-v1` 重打光基准、HTML/Traceboard 报告、Colab GPU 包装与反作弊套件（`PR #390`；随后 `PR #394–#398` 扩展至 `FaceTexBench-v2`） | [PLAN-M82-M86 §7](archive/plans/PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md#m86) | `2026-12-07` | PR #390 (`adf0f32`) |
| **`GNM-W1..W3`** | `GNM` | `PR-GNM01 ~ 07` | ✅ 已落地 (Tier Q1 隔离) | Google GNM (`gnm_v3`, Apache-2.0) 声明式 Recipe 解耦、纯 NumPy 运行时、分组正则 BA、`face_gnm_fit` 服务、无偏 `FaceTexBench-v2` 消融、口腔眼眸 GLB / Viseme 与 `ubuntu24` 真权重实测基线 | [DESIGN](DESIGN_GNM_HEAD_INTEGRATION.md) · [PLAN v2.0](archive/plans/PLAN-GNM-HEAD-INTEGRATION.md) | `2026-12-09` | PR #419 / #423 / #426 / #427 / #429 / #433 + `PR-GNM07`；真权重 `gnm_v3` GT 下 `cpu_gnm` 轮廓 IoU `+0.201` / 综合分 `+7.27`，按 Tier Q1 维持单仓隔离待 Colab GPU 与 `fitz_vi` 深肤色去光照闭环 |

---

<a id="gnm-v3-addendum"></a>
## §10 Google GNM (`gnm-v3`) 商用 SOTA 人头拓扑与口腔眼眸增量扩展 (`v1.3 Addendum`)

> **详细规约已下沉**: §10（Google GNM-v3 商用 SOTA 人头拓扑增量扩展） 完整参数矩阵与细表已无损迁至 [SYN-RFC-0072-ARCHITECTURE-AND-GNM-SPEC.md](SYN-RFC-0072-ARCHITECTURE-AND-GNM-SPEC.md)，以保持本 RFC 主文档 `<= 30 KB`。


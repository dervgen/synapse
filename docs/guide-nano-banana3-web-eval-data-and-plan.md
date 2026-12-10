---
type: Guide
title: "Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划"
description: "规范如何通过网页版 Nano Banana 3 (Google AI Studio / Gemini Web) 制造高质量 2K/4K 多视角、透明底、人脸微观细节、平铺 PBR 材质及缺陷对比评估数据，并定义标准化落盘契约、自动化入库校验、防作弊红线与 Synapse 指标/评测器增强实施计划。"
tags: [synapse, guide, plan, nano_banana_3, web_workflow, dataset, evaluation, benchmark, pbr, face_tex, couture]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: "2027-12-09T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core]
sources:
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
  - resource: "DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md"
    title: "FaceTexBench-v2 写实人脸 PBR 贴图完整评估体系设计"
  - resource: "SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md"
    title: "SYN-RFC-0073: CoutureHeroSynth-v1"
  - resource: "SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md"
    title: "SYN-RFC-0076 (v1.1): EvalExpand-v1 (全链路评估能力扩展与协同规范)"
  - resource: "DESIGN_EVAL_CAPABILITY_EXPANSION.md"
    title: "DESIGN-SYN-0076-EVALEXPAND: 全链路评估能力扩展详细工程设计"
  - resource: "REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md"
    title: "REVIEW-PR469: SYN-RFC-0076 源码核验与架构评审报告"
  - resource: "PLAN-EVAL-CAPABILITY-EXPANSION.md"
    title: "PLAN-EVAL-CAPABILITY-EXPANSION (v2.0 · 13 Atomic PRs)"
---
# Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划

> **归属架构规约**：本手册中涉及的仓内数据入库校验、指标补齐与盲区评测器升级已统一收口至 **[SYN-RFC-0076 (`v1.1 · EvalExpand-v1`)](SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md)**、[Layer-B 详细设计](DESIGN_EVAL_CAPABILITY_EXPANSION.md)、[PR #469 源码评审](archive/audits/REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md) 与 **[PLAN-EVAL-CAPABILITY-EXPANSION (`v2.0` · 13 原子 PR)](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md)**（详见 [§6.1 `PR-NB01..04` ↔ `PR-EV01..10` 映射](SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md#61-与-guide-nano-banana3-web-eval-data-and-planmd-pr-nb0104-映射关系)）。
>
> **核心工作流定位**：在网页端（**Google AI Studio / Gemini Web — Nano Banana 3**）发挥其 **原生 2K/4K 无损 PNG、多图参考一致性（Multi-Reference）、真 Alpha 透明通道、图层拆解（Layer Decomposition）与硬掩码局部编辑（Hard-Mask Editing）** 的视觉上限低成本制造高质量样本；再由 `synapse` 仓内脚本完成 **格式/分辨率/Alpha 自动体检、`SHA256` + `SimHash64` 去重锁定、与 3D 模型/Holdout 视角绑定及防作弊物理门禁评估**（整体流水线背景参见 [3D 建模全景流水线设计](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md)）。

---

## 1. 协同总架构：Web 端造数 × 仓内自动化质检入库

```mermaid
flowchart TB
    subgraph WEB["1. 网页端制造工厂 (Nano Banana 3 Web / Google AI Studio)"]
        CFG["工作台标准设置\n格式: image/png 无损 | 分辨率: 2K原生 / 4K放大\n比例: 1:1 / 4:5 / 16:9 | Thinking Level: High"]
        REF["输入参考准备\n3D白模多视角图 / 基础人头渲染图 / UV线框与二值Mask"]
        GEN1["品类 1: 人脸多光/遮挡/4K微毛孔与UV盲区配对"]
        GEN2["品类 2: 高定服饰/鞋履/珠宝 4视角透明底(Alpha PNG)"]
        GEN3["品类 3: 4K无缝平铺(Seamless) PBR基础底纹库"]
        GEN4["品类 4: 同主体去光照/强侧光/妆容/战损外观变体对"]
        GEN5["品类 5: VLM困难负样本 (接缝撕裂/蜡像感/穿模伪影)"]
        CFG --> REF
        REF --> GEN1 & GEN2 & GEN3 & GEN4 & GEN5
    end

    subgraph STAGE["2. 本地整理与标准化打包 (Data Staging)"]
        DIR["标准目录落盘\ndata/benchmarks_staging/web_nb3/<batch_id>/\n原始图 + 参考锚点 + sample_meta.json"]
        GEN1 & GEN2 & GEN3 & GEN4 & GEN5 --> DIR
    end

    subgraph INGEST["3. Synapse 自动体检、去污染与入库 (PR-NB01)"]
        CHK["自动校验器 (scripts/ingest_web_eval_assets.py)\n1. 校验PNG位深/分辨率/真Alpha有效通道\n2. 计算SHA256与图像/几何SimHash64 (NEG-WEB04)\n3. 强制标注 source=nano_banana_3_web 与授权标签\n4. 与3D基准视图对齐或划分 >=15度 Holdout-CV"]
        DRIVE["Tier-Drive / Tier-Mirror 归档\n更新 manifest 与 decontam_simhash.lock.json"]
        DIR --> CHK --> DRIVE
    end

    subgraph EVAL["4. 下游四大评测套件消费与新增指标门禁 (PR-NB02 ~ NB04)"]
        E_TEX["GenTex-Bench / FaceTexBench-v2\n身份分区保真 / 高频残差SNR / light_flip ΔE00"]
        E_COU["Couture-Bench / DomainReconBench\nS1->S6端到端 / 折射色散能量 / G-CHS-01..06"]
        E_4T["Synapse-Bench 4-Track (14/14 100%覆盖)\n+ Dynamic4D-Bench 联合评估"]
        E_JEV["Jev-Eval-Bench 盲测扩容\n困难负样本检出率与校准ECE"]
        DRIVE --> E_TEX & E_COU & E_4T & E_JEV
    end
```

---

## 2. Nano Banana 3 网页版标准工作台配置规范

在 Google AI Studio 或 Gemini Web 界面打开 **Nano Banana 3** 时，为确保生成的图像可直接进入 `synapse` 评估链路（不被 JPEG 压缩、棋盘格假透明、低分辨率或构图偏移污染），统一遵循以下基线设置：

| 配置项 | 推荐设定 | 工程原因与避坑说明 |
|---|---|---|
| **输出格式（Mime Type）** | 强制 **`image/png`**（无损 PNG） | 严禁保存或截图为 `.jpg`/`.webp`；JPEG 块效应会污染高频毛孔 PSD 指标和 Alpha 边缘 |
| **分辨率档位** | 原画/多视角底图用 **2K 原生**；毛孔微细节与平铺材质用 **4K** | 2K 适合 4 视角组图保持结构一致；4K 适合 UV Patch、虹膜与 PBR 平铺素材的高频提取 |
| **长宽比（Aspect Ratio）** | 3D 单品/人脸/UV/平铺材质统一用 **`1:1`**；全身/走秀参考可用 **`3:4` 或 `4:5`** | 保证与 `ReconBench` / `FaceTexBench` 正方形投影及相机内参比例一致 |
| **Thinking Level** | 复杂多图参考、4 视角对齐、Layer Decomposition 时设为 **`high`** | 提升空间透视对齐与多参考部件绑定准确度 |
| **透明背景（Alpha）** | 需要单品抠像时，显式要求 **true transparent alpha channel (no checkerboard)** | Nano Banana 3 原生支持真 Alpha 通道，可直接跳过抠像边缘毛刺误差，也可用作抠像真值对照 |
| **局部硬掩码（Hard-Mask）** | 仅补全 UV 盲区或局部改光照/遮挡时，使用 **遮罩/Mask 涂抹或上传二值 Mask** | 确保 Mask 外部的已知真实皮肤/五官像素 100% 保持原样不发生身份漂移 |

---

## 3. 五大评估数据品类制造 SOP 与 Prompt 模板库

> [!TIP]
> 以下所有模板均按 **“保留 3D/物理可控变量 + 只让模型生成目标变量”** 的原则设计，可直接复制粘贴到 Nano Banana 3 Web 端使用（按需替换 `[...]` 占位符）。

---

### 品类 1：写实人脸多光照、遮挡与 4K 微观细节评估集（服务 [FaceTexBench-v2](DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md) & `GenTex-Bench`）

#### 场景 1A：同主体“左右镜像硬光配对”与“均匀去光照基准”
* **用途**：补充 `FaceTexBench-v2` 的 `light_flip_albedo_delta_e00`（左右光一致性）与极端光照去光照压力样本。
* **操作方式**：上传 1 张中性表情正面人头参考图（`Ref 1`），使用同一角色连续生成 3 张图（复用 Multi-Reference 锁定 `Ref 1`）：
  1. **均匀漫射真值参考 (`even_diffuse`)**：
     ```text
     Using [Ref 1] as the exact facial identity, bone structure, skin tone, and expression anchor:
     Re-render this person in a pure shadowless overcast studio environment (5500K neutral white balance), flat even ambient diffuse illumination from all directions, zero directional cast shadows under the nose or chin, zero specular oil highlights on forehead or nose bridge, neutral matte skin albedo appearance, 1:1 framing, straight frontal 0-degree camera, crisp 2K lossless PNG, pure neutral #808080 background. Keep every mole, freckle, eyebrow shape, and facial proportion identical to [Ref 1].
     ```
  2. **左侧硬主光 (`light_left_key`)**：
     ```text
     Using [Ref 1] as the exact facial identity and pose anchor (do NOT move the camera or change facial expression):
     Illuminate the face strictly with a single harsh directional key light from 50 degrees front-left (6:1 contrast ratio), creating a clean realistic cast shadow on the right side of the nose and right cheek, subtle specular sheen on the left cheekbone, zero background clutter (#181818 dark studio backdrop), 1:1 framing, 2K PNG.
     ```
  3. **右侧镜像硬主光 (`light_right_key`)**：把上一条中的 `front-left` / `right side` / `left cheekbone` 对称替换为 `front-right` / `left side` / `right cheekbone`。

#### 场景 1B：基于真实遮挡的语义分割与修复测试图（眼镜 / 刘海 / 强霓虹光）
* **操作方式**：上传 `Ref 1`（或 1A 生成的 `even_diffuse` 图作为干净底图 GT），利用 **Hard-Mask** 或全图参考生成带真实遮挡的输入图——使**原干净图自动成为去遮挡/去反光后的像素级 GT**：
  ```text
  Keep the exact facial identity, lighting, and camera alignment of [Ref 1].
  Add realistic thick black-frame prescription glasses with subtle studio window reflections on the lenses and soft dark hair bangs partially falling over the left forehead and eyebrow. Do not alter the nose, mouth, jawline, or overall skin tone outside the occluded regions. 1:1 framing, 2K PNG.
  ```

#### 场景 1C：4K 局部毛孔 / 虹膜高频微细节参考图（服务 `GenTex-Bench` 消融）
* **操作方式**：上传低清（如 512px）的皮肤区域 Crop（鼻翼/面颊）或去高光后的眼部虹膜图，开启 **4K** 输出：
  ```text
  Upscale and enhance [Ref 1] to ultra-sharp 4K macro dermatological photography detail under flat shadowless diffused studio lighting. Preserve the exact skin hue, freckle positions, and macro structure of [Ref 1], while synthesizing realistic fine skin pores, micro skin-grain creases, fine vellus peach fuzz, and natural pore variation. No artificial smoothing, no beauty filter, no plastic skin, lossless PNG.
  ```

#### 场景 1D：UV 盲区 Hard-Mask 补全样本
* **操作方式**：上传阶段 3 烘焙并去光照后的 `canonical_uv_raw.png`（`1:1`）和对应的二值盲区掩码 `uv_hole_mask.png`（耳后、颈部边缘、发际线遮挡处为待编辑区）：
  ```text
  Using the provided UV map and edit mask: ONLY inpaint and complete the masked missing/black border regions (behind ears, neck transition, hairline edges) so skin tone, freckle density, and pore texture transition seamlessly across the mask boundary. Strictly leave all unmasked facial areas (eyes, nose, lips, cheeks) 100% pixel-identical. Flat unlit albedo style, 2K PNG.
  ```

---

### 品类 2：高定英雄单品与多品类 4 视角透明底图集（服务 [Couture-Bench](../benchmarks/couture_bench/manifest_v1.json) & `DomainReconBench`）

* **核心优势**：直接利用 Nano Banana 3 的 **Native Alpha PNG** 与 **Multi-Reference**，生成天然无背景干扰的 4 视角正交图，直接输入 `TRELLIS.2-4B` / `Hunyuan3D-2mv` / [SYN-RFC-0073](SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md) 流水线。
* **连续四视角生成模板（先生成 `front`，再把 `front` 作为 `Ref 1` 生成 `left` / `back` / `right` 与 `macro`）**：
  1. **主视角（0° Front + 透明 Alpha 底）**：
     ```text
     Studio product photography of a [haute couture faceted lead-crystal stiletto pump with 11cm spike heel, platinum diamond sunburst toe brooch, and champagne leather insole], straight orthographic-like front 3/4 view, centered with 15% margin on all sides.
     Lighting: flat neutral 5500K softbox studio lighting to minimize baked harsh reflections while clearly showing crystal facets and material boundaries.
     Output requirement: pure transparent background with clean alpha channel (alpha PNG), no drop shadow on floor, no props, 1:1 aspect ratio, 2K PNG.
     ```
  2. **一致性侧/背/左视角（上传刚生成的 `front` 为 `Ref 1`）**：
     ```text
     Using [Ref 1] as the exact 3D object design, material, color, and geometry reference:
     Show the exact same [crystal stiletto pump] rotated cleanly to a strict [90-degree left side profile / 180-degree back heel view / 90-degree right side profile], matching exact proportions, heel curvature, brooch placement, and lighting consistency.
     Pure transparent background with clean alpha channel (alpha PNG), centered with 15% margin, no floor shadow, 1:1 aspect ratio, 2K PNG.
     ```
  3. **部件拆解测试（利用 Layer Decomposition）**：
     对复杂穿搭（如连衣裙+金属腰带+吊灯耳环），使用 Layer Decomposition 指令拆出独立主体层，用于验证 `ApparelPack` / `JewelryPack` 部件分割真值。

---

### 品类 3：4K 无缝平铺（Seamless Tileable）PBR 基础材质库

* **用途**：作为高定皮革/真丝/蕾丝微表面，以及通用 3D 资产 Albedo-to-PBR 分解的 4K 高频真值基准（验证 [couture/bench.py](../python/synapse/couture/bench.py) `G-CHS-02` 粗糙度熵与 `G-CHS-04` 切空间 HF 能量）。
* **Prompt 模板（4K, 1:1）**：
  ```text
  Top-down orthographic macro texture capture of [fine grain black calfskin leather / woven champagne silk satin / brushed 18k white gold / weathered red brick wall].
  Requirements: 100% seamless tileable on all four edges (top-to-bottom and left-to-right), strictly flat shadowless uniform diffused studio lighting (pure albedo reference, no vignette, no directional light gradient, no hot specular glare), extreme 4K micro-surface fiber and grain sharpness, 1:1 square aspect ratio, lossless PNG.
  ```

---

### 品类 4：同主体光照与外观变体成对测试集（服务去光照与 `StyleProfile` 验证）

* **用途**：检验 [delight.py](../python/synapse/recon/delight.py)、`DiffusionRenderer`、`IC-Light` 和 `style` 提取器在极端色彩/光比下的还原误差。
* **做法**：固定一张已有的 3D 模型正面渲染图（或白模渲染图 `Ref 1`，已知精确几何与材质），让 Nano Banana 3 生成以下 3 组受控光影变体（保留构图不变，直接与原无光 Albedo 对比 `albedo_delta_e00`）：
  * `warm_3200k`（3200K 暖色室内顶侧光）
  * `neon_split`（左品红/右青蓝霓虹双色光——极限检验白平衡与色度剥离）
  * `harsh_specular`（强正前方闪光灯激发高油光高光——检验高光分离残余）

---

### 品类 5：VLM 质检（`Visual-JEV` / `FaceJevCritic`）困难负样本制造

* **用途**：弥补 [Jev-Eval-Bench](../benchmarks/jev_eval_bench/blind_eval_bundle_v1.json) 与 [FaceJevCritic](../python/synapse/inspect/face_jev_critic.py) 缺少“微妙但致命的高级 AI 伪影”测试样本（如蜡像感塑料皮肤、五官轻度重影、接缝断裂、不自然高光烘焙）。
* **操作方式**：上传一张正常高质量渲染图 `Ref 1`，用 **Hard-Mask** 指定局部区域制造**已知缺陷类别标签**的困难负样本（`label = 1`, `defect_category = <probe_id>`）：
  ```text
  Edit ONLY the masked region of [Ref 1] to introduce a realistic 3D texturing/rendering artifact for quality-inspection testing:
  [Case A - plastic_wax_skin]: Over-smooth the masked cheek skin removing all micro pores and adding an unnatural uniform waxy sheen while keeping underlying facial landmarks unchanged.
  [Case B - uv_seam_or_stretch]: Create a sharp vertical color brightness mismatch and texture stretching seam line along the masked jawline border.
  [Case C - double_feature_ghosting]: Introduce a subtle faint ghosted double-edge artifact next to the masked eyelid/lip contour as seen in misaligned multi-view projection.
  Leave everything outside the mask pixel-identical. 2K PNG.
  ```

---

## 4. 落盘目录规范与自动化入库契约

为把网页端手工下载的 PNG 高效接入 `synapse` 自动化评估，制定统一暂存目录与元数据 Sidecar 规范（大体积样本不直接进 Git，校验后入 `Tier-Drive` 或 `Tier-Mirror`）。

### 4.1 目录命名约定

```text
data/benchmarks_staging/web_nb3/<batch_id>/
├── batch_manifest.json              # 本批次总清单与授权声明
├── face_tex/
│   └── WEB_FT01_fitz_iv/
│       ├── sample_meta.json         # 参考锚点、视角、光照标签、Prompt哈希
│       ├── ref_anchor.png           # 输入参考底图 (若有)
│       ├── even_diffuse.png         # 1A 均匀漫射参考
│       ├── light_left_key.png       # 1A 左侧光
│       ├── light_right_key.png      # 1A 右侧光
│       ├── occluded_glasses.png     # 1B 遮挡输入图
│       └── skin_4k_macro.png        # 1C 4K 高频毛孔参考
├── couture_4v/
│   └── WEB_CT01_crystal_stiletto/
│       ├── sample_meta.json
│       ├── view_00_front.png        # 带真 Alpha 通道 (RGBA)
│       ├── view_01_left.png
│       ├── view_02_back.png
│       ├── view_03_right.png
│       └── detail_macro.png
├── tileable_pbr_4k/
│   └── WEB_MAT01_calfskin_4k/
│       ├── sample_meta.json
│       └── albedo_4k.png
└── jev_hard_negatives/
    └── WEB_JEV01_plastic_cheek/
        ├── sample_meta.json         # 含 probe_id, mask_relpath, severity
        ├── clean_ref.png
        ├── mask.png
        └── defect_sample.png
```

### 4.2 强制元数据契约（`sample_meta.json`）

```json
{
  "schema_version": "web_synth_sample.v1",
  "sample_id": "WEB_FT01_fitz_iv",
  "target_benchmark": "gen_tex_bench",
  "category": "face_cross_light",
  "source_provenance": "ai_generated_web",
  "generator_model": "nano_banana_3_web",
  "generator_ui": "google_ai_studio_web",
  "is_synthetic_web": true,
  "eval_allowed": true,
  "training_allowed": false,
  "commercial_eval_allowed": true,
  "resolution_tier": "2k",
  "resolution_px": [2048, 2048],
  "has_alpha": false,
  "simhash64_seed_asset": "",
  "holdout_protocol": "cross_light_pair_and_holdout_cv_15deg",
  "paired_files": {
    "even_diffuse": "even_diffuse.png",
    "light_left": "light_left_key.png",
    "light_right": "light_right_key.png"
  }
}
```

> [!IMPORTANT]
> 遵循平台服务条款与 `NEG-EV03` 反蒸馏红线，`web_synth_sample.v1` 强制 `training_allowed: false`（仅用于评估探针，严禁进入 LoRA / DPO / GRPO / Jev 训练集，由 [`_license_guard.py`](../python/synapse/training/_license_guard.py) 无条件拦截退码 `10`）。

---

## 5. 防作弊与合规隔离红线 (`NEG-WEB01 ~ NEG-WEB05`)

1. **`NEG-WEB01`（严禁混入真实实拍 Track B 或训练集）**：网页版 Nano Banana 3 产出属于 `ai_generated_web` 合成/增强评估轨，**绝不可冒充真实相机拍摄写入 [FaceTexBench-v2](../benchmarks/face_tex_bench/manifest_v2.json) Track B**，亦严禁 `training_allowed=true` 流入任何训练/蒸馏分片；必须单独归入 `GenTex-Bench` / 侧清单并显式标明 `is_synthetic_web: true`。
2. **`NEG-WEB02`（严禁同源模型自评作弊）**：由 Nano Banana 3 生成的样本，禁止使用同族多模态大模型（见 [DESIGN `MODEL_FAMILY_MAP`](DESIGN_EVAL_CAPABILITY_EXPANSION.md#61-neg-ev01-跨族评委防火墙-model_family_map)，如 `gemini-*`）直接输出最终“画质通过分”（退码 `40`）；必须经过 **3D 几何 / Holdout-CV（视角差 `>= 15°`）**、**跨光源 `light_flip_albedo_delta_e00`**、**`@aether//geo` 拓扑门禁** 或 **`fulgur` vs `caelum-core` 双渲染器物理重渲染** 评判。
3. **`NEG-WEB03`（纯 stdlib 真无损 PNG 与零误报真 Alpha 强校验）**：入库脚本以纯 stdlib 解码校验 PNG 魔数、位深与像素分布——若检出 JPEG 改后缀、伪棋盘格背景（在 `has_alpha=true` 下 Alpha 全 `255` 或边缘含周期双灰棋盘格，同时对纯色 `#808080`/`#181818` 棚底零误报）或分辨率不足（2K `< 1536`、4K `< 3072`），直接报错退码 `10` 拒收。
4. **`NEG-WEB04`（双空间 `SimHash64` 防污染全局锁）**：所有入库样本计算纯 NumPy 2D 感知 `SimHash64`（`hash_space="image_perceptual_2d"`），与 [decontam_simhash.lock.json](../data/manifests/decontam_simhash.lock.json) 同空间条目执行汉明距离检索（统一 **`dist < 6`** 拦截退码 `60`，即要求 `>= 6` 位分离，与 `NEG-105-06`/`NEG-106-03` 一致）。
5. **`NEG-WEB05`（Web 生成资产溯源显式化）**：强制写入 `source_provenance="ai_generated_web"`、`generator_model="nano_banana_3_web"`、`is_synthetic_web=true`、`training_allowed=false`、`created_date` 与 `sha256`，接受商业与平台服务条款审计；`data/benchmarks_staging/` 纳入 `.gitignore` 严防大 PNG 入库。

---

## 6. 配套 `synapse` 评估增强实施计划 (`PR-NB01 ~ PR-NB04` → 统一归口 `PLAN v2.0`)

针对仓库现行评估覆盖盲区（[leaderboard.json](../data/baselines/synapse_bench_4track/leaderboard.json) `coverage_ratio=0.642857`、缺失 4K 贴图/高定色散/4D 交互指标、缺 `Couture` S1→S6 E2E 与 `Jev` 真基线）与上述 Web 造数流，原 4 项 `PR-NB01 ~ PR-NB04` 已统一细化并入 **[PLAN-EVAL-CAPABILITY-EXPANSION (`v2.0` · 13 张原子 PR)](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md)**：

```mermaid
flowchart LR
    NB01["PR-NB01 (=PR-EV06A, ~440L)\n.gitignore + Web造数纯stdlib体检\nweb_data_ingest.py + ingest_web_eval_assets.py\nPNG/零误报真Alpha/2D SimHash64 + ToS拦截"] --> NB03
    NB02["PR-NB02 (=PR-EV01 + PR-EV02)\n1. run_4track_baseline + _four_track_probes (14/14)\n2. 3个Tier-1模块10项精细指标 + 专域阈值表"] --> NB03
    NB03["PR-NB03 (=PR-EV07 + PR-EV08A/08B)\nTier-3 GenTex-Bench (gen_tex_bench.py) +\nCouture S1->S6 (couture_e2e_bench.py) + Jev人脸桥 + Dynamic4D"] --> NB04
    NB04["PR-NB04 (=PR-EV09 + PR-EV10) [ubuntu24 + Colab/win-dev]\njustfile统一命令 + NEG-EV01..05全集\n+ 固化Couture/JEV/GenTex/Dynamic4D真基线JSON"]
```

| 原编号 | 归口 `PLAN v2.0` PR | 核心改动模块（严格遵循全作用域 5-Tier DAG） | 解决的核心问题 | 验收门禁（`ubuntu24` / GPU） |
|---|---|---|---|---|
| **`PR-NB01`** | **`PR-EV06A`** | 更新 [`.gitignore`](../.gitignore) 与 [`_license_guard.py`](../python/synapse/training/_license_guard.py)；新增 `python/synapse/bench/web_data_ingest.py`、`scripts/ingest_web_eval_assets.py`、`tests/test_web_data_ingest.py` | 浏览器下载的 Nano Banana 3 图片纯 stdlib 一键体检、零误报假 Alpha 棋盘格识别、2D `SimHash64` (`dist < 6`) 查重与 ToS `training_allowed=False` 拦截 | 伪棋盘格/低分辨率/冒充 Track B 退码 `10`；2D 撞库退码 `60`；纯色棚底 0 误报；合规批次返回 `0` |
| **`PR-NB02`** | **`PR-EV01` + `PR-EV02`** | 新增 `bench/_four_track_probes.py`、`metrics/face_detail_4k.py`、`metrics/couture_optics.py`、`metrics/dynamic_4d.py`；更新 [`run_4track_baseline.py`](../scripts/run_4track_baseline.py)、[`metrics/profiles.py`](../python/synapse/metrics/profiles.py)（不污染基础 4 档） | ① 补齐 4 轨道 `14/14` 真根因探针与默认 `strict_coverage=True`；② 新增 10 项纯 NumPy 精细指标及独立专域阈值表 | `run_4track_baseline.py` `coverage_ratio == 1.0`；[`test_profiles_doc_sync.py`](../tests/test_profiles_doc_sync.py) 与 `test_td04_module_splits.py` 全绿 |
| **`PR-NB03`** | **`PR-EV07` + `PR-EV08A` + `PR-EV08B`** | 新增 Tier-3 `bench/couture_e2e_bench.py`、`bench/gen_tex_bench.py`、`bench/dynamic_4d_bench.py`、`benchmarks/face_tex_bench/gentex_recipes_v1.yaml` 与对应 CLI 脚本；扩展 [`jev_eval_bench.py`](../python/synapse/bench/jev_eval_bench.py) 成对人脸桥接 | 打通“NB3 Web 数据 → `GenTex-Bench` (`R6a/b/c`) / `Couture S1→S6 E2E` / `Jev` 人脸配对桥接 / `Dynamic4D-Bench`”闭环并强制 `NEG-EV01..05` | 纯 CPU `fast` 模式全链 `< 30s` 通过；`import_dag_guard.py --check` 0 越层/0 环；防作弊负向单测全绿 |
| **`PR-NB04`** | **`PR-EV09` + `PR-EV10`** | 更新 [`justfile`](../justfile)、固化 `benchmarks/couture_bench/baseline_v1.json` / `benchmarks/jev_eval_bench/baseline_v1.json` / `baseline_face_v1.json` / `GenTex` / `Dynamic4D` / `4-Track` 真实基线与文档索引 | 固化首批 Nano Banana 3 Web 样本与垂类真实非 Mock 基线数值，接入日常 CI 回归门禁 | `just py-lint`、`mypy --strict`、`import_dag_guard`、`wire_guard`、`check_doc_links` 与全套件通过 |

---

## 7. 推荐先导试产批次（`batch_nb3_pilot_v1` · 12–16 张图）

在实施 `PR-NB01 ~ PR-NB04` 前，可先按 §3 在 **Nano Banana 3 Web 版** 产出一批轻量验证样本：
1. **人脸 4 张（同一主体）**：`even_diffuse.png`（2K PNG）+ `light_left_key.png` + `light_right_key.png` + 局部脸颊 `skin_4k_macro.png`（4K PNG）。
2. **高定单品 4 张**：任选 1 件复杂单品（水晶高跟鞋或吊灯耳环）的 `front / left / back / right` 4 视角 **真 Alpha 透明底 2K PNG（1:1）**。
3. **4K 平铺材质 2 张**：黑小牛皮与香槟真丝 4K 无缝平铺纯漫反射 PNG（1:1）。
4. **VLM 困难负样本 2–4 张**：基于 `even_diffuse.png`，用 Hard-Mask 分别制造 1 张 `plastic_wax_skin` 与 1 张 `uv_seam_or_stretch`。

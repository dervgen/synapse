---
type: Guide
title: "Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划"
description: "规范如何通过网页版 Nano Banana 3 (Google AI Studio / Gemini Web) 制造高质量 2K/4K 多视角、透明底、人脸微观细节、平铺 PBR 材质及缺陷对比评估数据，并定义标准化落盘契约、自动化入库校验、防作弊红线与 Synapse 指标/评测器增强实施计划。"
tags: [synapse, guide, plan, nano_banana_3, web_workflow, dataset, evaluation, benchmark, pbr, face_tex, couture]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-11"
stale_after: "2027-12-11T00:00:00Z"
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
  - resource: "review-nano-banana3-practices-and-adoption.md"
    title: "Nano Banana 3 网络实践调研、现有设计穿透审查与吸纳采纳方案"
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
        CFG["工作台标准设置\n格式: image/png 无损 | 分辨率: 2K原生 / 4K放大\n比例: 1:1 / 4:5 / 16:9 | Thinking: 分场景 high/medium (禁low)\n跨视图/跨光照严格 Reset Context 单轮锚定"]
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
| **输出格式（Mime Type）** | 强制 **`image/png`**（无损 PNG，API `v1beta` 下 `response_format.mime_type="image/png"`） | 严禁保存或截图为 `.jpg`/`.webp`；JPEG 块效应会污染高频毛孔 PSD 指标和 Alpha 边缘 |
| **分辨率档位** | 原画/多视角底图用 **`2K`**；毛孔微细节与平铺材质用 **`4K`**（不支持 `512`；`8K` 需 `v1beta` 且 `upscale` 要求输入 `>= 2K`） | 2K 适合 4 视角组图保持结构一致；4K 适合 UV Patch、虹膜与 PBR 平铺素材的高频提取 |
| **长宽比（Aspect Ratio）** | 3D 单品/人脸/UV/平铺材质统一用 **`1:1`**；全身/走秀参考可用 **`3:4` 或 `4:5`** | 保证与 `ReconBench` / `FaceTexBench` 正方形投影及相机内参比例一致 |
| **Thinking Level** | 复杂多图参考、4 视角对齐、Layer Decomposition、Dense Visual Perception 设为 **`"high"`**；**4K 皮肤微毛孔/织物微距质感板对比验证 `"medium"` vs `"high"`**（**严禁传 `"low"`**，返回 `HTTP 400`） | 空间/结构推理依赖 `"high"`；皮肤微距全开 `"high"` 易诱发塑料/蜡像平滑感（`NB3-FIX-04`） |
| **上下文隔离（Reset Context）** | **生成不同视角/不同光照变体时，每次重置无历史会话（Reset Context）**并重新挂载 `Ref 1`（+ `#808080` 灰卡参考），或采用单张 4K `2×2` 网格同屏生成再切格 | 严禁在长对话中连续追问 `left/back/right` 或左右光照，根治多轮色调与比例漂移（`NB3-OPT-01`） |
| **透明背景（Alpha）与图层拆解互斥** | **普通硬边单品抠像**：设置 `response_format.background="transparent"` + `mime_type="image/png"`（`transparent + image/jpeg` 报 `HTTP 400`），下游按官方标准以 **`alpha < 16`** 裁定空像素；<br/>**图层拆解（Layer Decomposition，3–6 层）与细发丝/薄纱/水晶**：**必须令 `background` 留空或 `"auto"`**（**禁传 `"transparent"`**，否则 `Layer 0` 背景底板一并透明化），匹配源 `aspect_ratio`、`thinking_level="high"` 且 Prompt 声明 **`do not re-center or crop`** | 解决 `NB3-FIX-02` 图层拆解底板透明化与 `NB3-FIX-03` 细发丝/欧根纱/水晶 Alpha Halo 灰白渗色问题 |
| **局部硬掩码（Hard-Mask）** | `v1beta` 下用 `ImageContent.annotations` 标注 `reference_type="base_image"` + `"mask"`（无损 PNG 掩码须与 **EXIF 朝向一致的 `base_image` 尺寸严格匹配**，白 `> 127` 编辑、黑保护）；**4K UV 局改采用防御性两段式**：`<= 2K` Hard-Mask 编辑 → **下游代码级可见区硬覆盖**（`np.where`）→ 按需 `task="upscale"` 升 4K | **严禁假设掩码外 100% 比特级像素恒等**；局改常伴随轻微全局色彩和谐化，须由程序重锚并审计 `unmasked_drift_delta_e00`（`NB3-FIX-01`） |
| **API 禁参与超时红线（`v1beta`）** | `google-genai >= 3.8.0` Paid Tier；5 项高级字段须开启 `v1beta`；**禁传 `temperature`/`top_p`/`top_k`/`seed`/`max_output_tokens`**（`HTTP 400`）；`task="upscale"` 禁带文本 `prompt`/`aspect_ratio`/`tools`；`task="svg_layering"` 仅限单轮无工具；`4K/8K`/图层拆解客户端超时 **`>= 300s`** | 供自动化脚本与未来 `ProviderRouter` NB3 Adapter 统一强校验（详见 [NB3 实践审查报告](review-nano-banana3-practices-and-adoption.md#24-nb3-fix-04-v1beta-接口边界参数禁用红线与-thinking_level--皮肤微结构权衡)） |

---

## 3. 五大评估数据品类制造 SOP 与 Prompt 模板库

> [!TIP]
> 以下所有模板均按 **“保留 3D/物理可控变量 + 只让模型生成目标变量”** 的原则设计，可直接复制粘贴到 Nano Banana 3 Web 端使用（按需替换 `[...]` 占位符）。

---

### 品类 1：写实人脸多光照、遮挡与 4K 微观细节评估集（服务 [FaceTexBench-v2](DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md) & `GenTex-Bench`）

#### 场景 1A：同主体“左右镜像硬光配对”与“均匀去光照基准”
* **用途**：补充 `FaceTexBench-v2` 的 `light_flip_albedo_delta_e00`（左右光一致性）与极端光照去光照压力样本。
* **操作方式（严格 `Reset Context` 单轮锚定，防多轮色偏）**：上传 1 张中性表情正面人头参考图（`Ref 1`，可附带 `#808080` 标准灰卡参考 `Ref 2`），**每生成 1 个光照条件必须开启全新无历史会话（Reset Context）** 并重复挂载同一 `Ref 1`（严禁在同一对话内连续追问导致肤色漂移）；也可将 4 个条件排入单张 4K `2×2` 网格同屏出图后切格。每条 Prompt 末尾保留显式 `Keep Clause`：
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
* **操作方式**：上传低清（如 512px）的皮肤区域 Crop（鼻翼/面颊）或去高光后的眼部虹膜图，开启 **4K** 输出；建议对比 **`thinking_level="medium"` vs `"high"`**（避免过度推理触发蜡像磨皮平滑，严禁传 `"low"`）：
  ```text
  Upscale and enhance [Ref 1] to ultra-sharp 4K raw unretouched macro dermatological photography detail (100mm macro lens) under flat shadowless cross-polarized diffused studio lighting (5500K). Preserve the exact skin hue, freckle positions, and macro structure of [Ref 1], while synthesizing crisp 50-200um dermal ridges, open skin pores, micro skin-grain creases, fine vellus peach fuzz, and natural pore variation. Zero artificial smoothing, zero beauty filter, zero plastic or waxy specular sheen, lossless PNG. Keep overall skin pigment, white balance, and macro proportions strictly identical to [Ref 1].
  ```

#### 场景 1D：UV 盲区 Hard-Mask 补全样本（防御性 `<= 2K` 两段式 + 代码硬锁）
* **操作方式**：将阶段 3 烘焙并去光照后的 `canonical_uv_raw.png`（`1:1`，先下采或原生置于 **`<= 2K` 防御性分辨率**）与**EXIF 朝向及像素尺寸严格匹配的无损 PNG 二值盲区掩码** `uv_hole_mask.png`（白像素 `> 127` 为耳后/颈部边缘/发际线待补全区，黑像素为保护区）送入 Hard-Mask 编辑；取回结果后，**必须由下游 [`delight_pbr.py`](../python/synapse/recon/face_tex/delight_pbr.py#L718-L720) 对高置信可见区执行代码级像素硬覆盖 (`np.where`) + 边界 LAB 匹配**，再按需用 `generation_config.image_config={"task": "upscale"}`（纯图像输入、无 `prompt`、无 `aspect_ratio`）升 4K 或注入 `R6c` 高频残差：
  ```text
  Using the provided UV map and binary edit mask: ONLY inpaint and complete the masked white missing/border regions (behind ears, neck transition, hairline edges) so skin tone, freckle density, and pore texture transition seamlessly across the mask boundary. Minimize any tonal or color shift outside the masked region (visible facial regions will be programmatically locked downstream). Flat unlit albedo style, 2K lossless PNG.
  ```

---

### 品类 2：高定英雄单品与多品类 4 视角透明底图集（服务 [Couture-Bench](../benchmarks/couture_bench/manifest_v1.json) & `DomainReconBench`）

* **核心优势与防 Alpha Halo 选型策略 (`NB3-FIX-02` / `NB3-FIX-03`)**：
  - **硬边不透明单品**（如金属/皮革鞋履、雕塑首饰）：可直接用 `background="transparent"` + `image/png` 生成 4 视角真 Alpha 透明底图，Prompt 明确追加 `"zero white outline, zero outer glow, zero drop shadow"`，下游以 `alpha < 16` 裁定空像素。
  - **强折射水晶 / 半透明欧根纱 / 细碎羽毛与蕾丝**：**严禁盲目直出 `background="transparent"`**（极易出现灰白 Alpha Halo 边缘溢色或折射体失去环境参考烤成灰块）；优先在 `v1beta` 下使用 **Layer Decomposition（`response_format.background="auto"` / 留空，`mime_type="image/png"`，匹配 `aspect_ratio`，`thinking_level="high"`，Prompt 声明 `"do not re-center or crop, clean edge-inpainting underneath occluded regions, zero background color bleed"`）** 分离不透明棚底 `Layer 0` 与透明主体 `Layer 1–N`，或采用中性棚底 + 下游去色溢对照验证。
  - **蕾丝/刺绣平面矢量贴花（可选）**：可用 `generation_config.image_config={"task": "svg_layering"}`（单轮调用、无 `previous_interaction_id`、无 `tools`、`thinking_level` 取 `"medium"`/`"high"`）直接产出可编辑 `image/svg+xml` + PNG 预览赋能 `ApparelPack`。
* **四视角一致性生成模板（推荐 `Reset Context` 单轮锚定或单张 4K `2×2` 网格同屏生成再切格；严禁长对话多轮串联漂移）**：
  1. **主视角（0° Front + 透明 Alpha 底或中性棚底+Layer Decomp）**：
     ```text
     Studio product photography of a [haute couture faceted lead-crystal stiletto pump with 11cm spike heel, platinum diamond sunburst toe brooch, and champagne leather insole], straight orthographic-like front 3/4 view, centered with 15% margin on all sides.
     Lighting: flat neutral 5500K softbox studio lighting to minimize baked harsh reflections while clearly showing crystal facets and material boundaries.
     Output requirement: pure transparent background with clean alpha channel (alpha PNG, zero white outline, zero outer glow, zero drop shadow, zero background color bleed), no props, 1:1 aspect ratio, 2K lossless PNG.
     ```
  2. **一致性侧/背/左视角（**每次 Reset Context 新开无历史会话**，上传刚生成的 `front` 为 `Ref 1`）**：
     ```text
     Using [Ref 1] as the exact 3D object design, material, color, and geometry reference:
     Show the exact same [crystal stiletto pump] rotated cleanly to a strict [90-degree left side profile / 180-degree back heel view / 90-degree right side profile], matching exact proportions, heel curvature, brooch placement, and lighting consistency.
     Pure transparent background with clean alpha channel (alpha PNG, zero white outline, zero outer glow, zero drop shadow, zero background color bleed), centered with 15% margin, 1:1 aspect ratio, 2K lossless PNG.
     Keep overall silhouette scale, color palette, and lighting temperature strictly identical to [Ref 1].
     ```
  3. **部件拆解测试（利用 Layer Decomposition，`background="auto"`）**：
     对复杂穿搭（如连衣裙+金属腰带+吊灯耳环），保持 **`response_format.background` 留空或 `"auto"`**（严禁设为 `"transparent"`）、设置 `mime_type="image/png"` 与 `thinking_level="high"`，在指令中明确要求 **拆为 3–6 层完整画布无损 PNG、`do not re-center or crop`、`clean edge-inpainting underneath occluded regions`**，用于验证 `ApparelPack` / `JewelryPack` 部件分割真值。

---

### 品类 3：4K 无缝平铺（Seamless Tileable）PBR 基础材质库

* **用途**：作为高定皮革/真丝/蕾丝微表面，以及通用 3D 资产 Albedo-to-PBR 分解的 4K 高频真值基准（验证 [couture/bench.py](../python/synapse/couture/bench.py) `G-CHS-02` 粗糙度熵与 `G-CHS-04` 切空间 HF 能量）。
* **Prompt 模板（先生成 2K 原生底纹 → 50% 环形偏移修缝 → `task="upscale"` 升 4K，`NB3-OPT-04`）**：
  ```text
  Top-down orthographic macro texture capture of [fine grain black calfskin leather / woven champagne silk satin / brushed 18k white gold / weathered red brick wall].
  Requirements: 100% seamless tileable on all four edges (top-to-bottom and left-to-right), strictly flat shadowless uniform diffused studio lighting (pure albedo reference, no vignette, no directional light gradient, no hot specular glare, zero plastic smoothing), extreme micro-surface fiber and grain sharpness, 1:1 square aspect ratio, lossless PNG.
  ```
* **50% 环形偏移修缝闭环（防假无缝）**：仅靠文本 `"100% seamless tileable"` 仍常残留四边亮度阶跃。推荐对 2K 初稿执行 Python `np.roll(img, (H//2, W//2), axis=(0, 1))` 把外边缘接缝移至画布中央十字 → 生成窄十字无损 PNG 掩码送 NB3 2K Hard-Mask 缝合 → 反向 `np.roll` 复位 → 用纯 NumPy 四边 LAB $\Delta E_{00}$ 连续性检验通过后，再经 `generation_config.image_config={"task": "upscale"}` 升至 4K（无 `prompt` / 无 `aspect_ratio`）。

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
* **操作方式**：上传一张正常高质量渲染图 `Ref 1`，用 **`<= 2K` Hard-Mask**（EXIF 尺寸对齐的无损 PNG 掩码）指定局部区域制造**已知缺陷类别标签**的困难负样本（`label = 1`, `defect_category = <probe_id>`）；落盘 `sample_meta.json` 时保存 `mask.png` 路径，且对刻意制造的 Alpha Halo/接缝等退化对照样本标注 `expected_clean: false`（供入库体检器放行并记录诊断指标而非误杀，`RQ-03`）。下游 `jev_eval_bench.py` 消费时应审计 `unmasked_drift_delta_e00` 并按需在掩码外程序重锚回 `clean_ref`（`NB3-FIX-01`）：
  ```text
  Edit ONLY the masked white region of [Ref 1] to introduce a realistic 3D texturing/rendering artifact for quality-inspection testing:
  [Case A - plastic_wax_skin]: Over-smooth the masked cheek skin removing all micro pores and adding an unnatural uniform waxy sheen while keeping underlying facial landmarks unchanged.
  [Case B - uv_seam_or_stretch]: Create a sharp vertical color brightness mismatch and texture stretching seam line along the masked jawline border.
  [Case C - double_feature_ghosting]: Introduce a subtle faint ghosted double-edge artifact next to the masked eyelid/lip contour as seen in misaligned multi-view projection.
  Keep unmasked facial regions, global white balance, and skin tone as consistent as possible with [Ref 1] (unmasked pixels will be audited/re-anchored downstream). 2K lossless PNG.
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
> 遵循平台服务条款与 `NEG-EV03` 反蒸馏红线，`web_synth_sample.v1` 强制 `training_allowed: false`（仅用于评估探针，严禁进入 LoRA / DPO / GRPO / Jev 训练集，由 [`_license_guard.py`](../python/synapse/models/spdx.py) 无条件拦截退码 `10`）。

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
| **`PR-NB01`** | **`PR-EV06A`** | 更新 [`.gitignore`](../.gitignore) 与 [`_license_guard.py`](../python/synapse/models/spdx.py)；新增 `python/synapse/bench/web_data_ingest.py`、`scripts/ingest_web_eval_assets.py`、`tests/test_web_data_ingest.py` | 浏览器下载的 Nano Banana 3 图片纯 stdlib 一键体检、零误报假 Alpha 棋盘格识别、2D `SimHash64` (`dist < 6`) 查重与 ToS `training_allowed=False` 拦截 | 伪棋盘格/低分辨率/冒充 Track B 退码 `10`；2D 撞库退码 `60`；纯色棚底 0 误报；合规批次返回 `0` |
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

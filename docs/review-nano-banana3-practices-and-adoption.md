---
type: Review
title: "Nano Banana 3 网络实践调研、现有设计穿透审查与吸纳采纳方案"
description: "基于 origin/main (PR #612) 全量 Nano Banana 3 设计（SYN-RFC-0076 EvalExpand、SYN-RFC-0077 BlueprintAssembly、SYN-RFC-0078 WGP-Geo、SYN-RFC-0079/0080 双姿态皮肤微褶皱与末端肢体、及全景 4K Adapter 规划）的跨机器审查报告：对照官方 API 边界与社区实战陷阱提出 4 项 Must-Fix 纠偏、7 项可吸纳实践想法、P0-P2 实施蓝图及 6 项待裁决评审清单。"
tags: [synapse, review, research, nano_banana_3, blueprint, slice_sdf, skin_wrinkle, web_workflow, evaluation, pbr, adapter]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
related_repos: [synapse, aether, fulgur, forgekit, asset-forge, caelum-core]
sources:
  - resource: "guide-nano-banana3-web-eval-data-and-plan.md"
    title: "Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划"
  - resource: "guide-nano-banana3-blueprint-assembly-sop.md"
    title: "Nano Banana 3 多视角线框、4K Contact Sheet 切片与分件组装出图手册"
  - resource: "SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md"
    title: "SYN-RFC-0076 (v1.1): EvalExpand-v1 全链路评估扩展与协同规范"
  - resource: "SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
    title: "SYN-RFC-0077: BlueprintAssembly-v1 架构规范"
  - resource: "SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md"
    title: "SYN-RFC-0077 交付与使用说明"
  - resource: "SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md"
    title: "SYN-RFC-0078: WGP-Geo 确定性建模与往返评测规范"
  - resource: "SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md"
    title: "SYN-RFC-0079: SkinWrinkleSystem-v1 皮肤微褶皱与关节折痕系统"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
---
# Nano Banana 3 网络实践调研、现有设计穿透审查与吸纳采纳方案

> **文档定位**：本评审文档供跨机器 / 独立 Reviewer（Agent 或工程师）审查拍板。  
> **审查基线**：`dervgen/synapse` `origin/main` @ `8c8cd0d`（`PR #612`）· **调研时间戳**：`2026-12-11`  
> **审查范围**：全量覆盖仓库内 **五条 Nano Banana 3（以下简称 NB3 / `gemini-nano-banana-3`）设计线**：`SYN-RFC-0076`（评估造数与贴图消融）、`SYN-RFC-0077`（多视角消隐线框 + 4K Contact Sheet 512 层切片生长 + 4 色语义布线 + 分件组装）、`SYN-RFC-0078`（`WGP-Geo` 混合 `field_leaf` 三轴切片）、`SYN-RFC-0079/0080`（双姿态手部/皮肤微褶皱特写板与 `BP02` 试点），以及 `DESIGN_3D_MODELING_PIPELINE_PANORAMA.md` 规划的未来 4K API Adapter。

---

## §0 执行摘要（Executive Summary）

经将主干 `8c8cd0d` 中已合入的 NB3 设计与 **Nano Banana 3（`gemini-nano-banana-3`）官方 API 规约及社区实战经验** 逐项交叉核验：

1. **已高度对齐的先进设计（Validated Strengths）**：
   - `SYN-RFC-0077` 用 **单张 `4K 4×4 / 8×8` Contact Sheet 切片网格 + `#CCCCCC` 校准外框裁剪 + `#E8E8E8` 中心十字准星 + 正交外包络对齐** 替代逐张生成 512 切片，并实测将 `BP01` `mean_slice_section_iou` 从 `0.9614` 提升至 `0.9966`，完全符合网络验证有效的 **Single-Pass Grid Attention** 最佳实践。
   - `SYN-RFC-0076` / `0077` / `0079` 均统一落地了纯 stdlib PNG 校验（[io/png.py](../python/synapse/io/png.py)）、`image_perceptual_2d` `SimHash64` 去污染锁（[models/decontam.py](../python/synapse/models/decontam.py)）以及 `training_allowed=False` ToS 反蒸馏隔离（[models/spdx.py](../python/synapse/models/spdx.py)）。
2. **4 项现有设计隐含假设需优先纠偏（Must-Fix：`NB3-FIX-01 ~ 04`）**：
   - **`NB3-FIX-01`（Hard-Mask 防御性 `<= 2K` 两段式 & 参考图“100% 像素锁定”假设失真）**：NB3 二值硬掩码要求 `v1beta` 下 `ImageContent.annotations` 标注 `reference_type: "base_image" | "mask"` 且无损 PNG 掩码必须与 **EXIF 朝向一致的 `base_image` 尺寸精确匹配**（白像素 `> 127` 编辑、黑像素保护）；在工程上应将其按 **防御性 `<= 2K` 局改 + 代码级可见区硬覆盖 + `task: "upscale"` 升 4K** 两段式落盘，且绝不可信任纯文本或单次编辑能保证掩码外 100% 比特级恒等（局改常伴随隐式全局色彩和谐化）；现行两份 SOP 均存在 `"100% pixel-identical"` 假设，且 [blueprint/ingest.py](../python/synapse/recon/blueprint/ingest.py#L158-L167) 校验 4 色 `guides` 时未对照 `ortho_views` 做轮廓/居中漂移对齐，[jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py#L565-L584) 也未隔离掩码外全局色偏。
   - **`NB3-FIX-02`（Layer Decomposition 与 `response_format.background="transparent"` 互斥）**：NB3 拆解 3–6 个完整画布图层时（`v1beta`），必须令 `response_format.background` 留空或 `"auto"`（保持 `Layer 0` 底板不透明、前景 `Layer 1–N` 为透明 RGBA PNG）、设置 `mime_type="image/png"`、匹配源图 `aspect_ratio`、`thinking_level="high"` 且**显式提示模型不要重新居中或裁剪（do not re-center or crop）**；强传 `"transparent"` 会把 `Layer 0` 背景底板一并透明化，且 `"transparent"` 与 `"image/jpeg"` 混用返回 `HTTP 400`。
   - **`NB3-FIX-03`（复杂材质与独立发丝的 Alpha Halo 溢色 / 折射折损）**：[guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md#L107-L113) 模板 4（轨道 H1 独立发丝）和 [guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md#L133-L148)（高定欧根纱/水晶）均直接向 NB3 索取“透明背景 Alpha PNG”（官方建议透明抠图在下游以 `alpha < 16` 截断稀疏空像素，[web_data_ingest.py](../python/synapse/bench/web_data_ingest.py#L178) 已对齐该阈值），而社区实测细碎发丝与半透明材质仍是 **Alpha Halo 边缘色晕与灰底渗色** 高发区；[web_data_ingest.py](../python/synapse/bench/web_data_ingest.py#L134-L194) 当前亦缺半透明过渡环（`16 <= alpha <= 240`）溢色检测。
   - **`NB3-FIX-04`（Interactions API `v1beta` 边界、参数禁用红线与 `thinking_level` 质感权衡）**：`gemini-nano-banana-3` 为 **Paid Tier 专属**（`1K`/`2K`/`4K`/`8K`，无 `512`），核心 `1K/2K/4K` 生成/编辑走默认 `v1`，而 **5 项高级字段**（`response_format.background`、`mime_type="image/png"`、`image_size="8K"`、`generation_config.image_config.task`、硬掩码 `image_metadata` 注解）强制要求 **`v1beta` + `google-genai >= 3.8.0`** 与 **`timeout >= 300_000 ms (300s)`**；传入 `temperature` / `top_p` / `top_k` / `seed` 或 **`thinking_level="low"`** 均会触发 `HTTP 400 INVALID_ARGUMENT`（仅支持 `"minimal"` / `"medium"` 默认 / `"high"`），**`max_output_tokens` 亦不支持**；`task="upscale"` 禁带文本 `prompt`、`aspect_ratio` 与工具（且 `8K` 要求 `>= 2K` 输入）；同时社区反映 NB3 易出现“塑料蜡像光滑感（plastic sheen）”回归，两份手册全场景锁死 `thinking_level="high"` 会对 `SYN-RFC-0079`（`50–200 µm` 皮纹）和 `GenTex-Bench` 带来过平滑风险。
3. **7 项外部高价值实践建议吸纳（Adopt：`NB3-OPT-01 ~ 07`）**：
   - **`NB3-OPT-01`**：用 **Reset Context 单轮锚定（≤14 张参考图）** 或 **4K `2×2` Grid 单次出图** 替代“先 `front` 再连续追问 `side/back/top`”及 `SYN-RFC-0079` 双姿态分开生图，根治跨视图高度漂移与双姿态光度/肤色漂移（`NEG-SW03 <= 8%`）。
   - **`NB3-OPT-02`**：利用 NB3 `14` 张参考槽位，直接喂入 **程序生成的标准空白 `4×4`/`8×8` `#CCCCCC` + `#E8E8E8` 十字准星模板 PNG** 作为结构底板（而非纯文本描述网格像素），从源头压低 Contact Sheet 错位率。
   - **`NB3-OPT-03`**：在 `SYN-RFC-0077` Step 3b（`NEEDS_REGEN`）引入 **Visual Markup（红框圈定错位格）+ `2K` 局部 Hard-Mask 单格重绘回贴**，避免单个格子漂移就推翻重画整张 4K 切片。
   - **`NB3-OPT-04`**：为 `tileable_pbr_4k` 补齐 **50% 环形偏移（`np.roll`）+ 中心十字 Hard-Mask 缝合** SOP 及纯 NumPy 四边无缝连续性门禁。
   - **`NB3-OPT-05`**：吸纳 NB3 原生 **2K Dense Visual Perception（Metric Depth / OpenGL 相机空间法线 / 无抗锯齿实例分割）**，同时赋能 `SYN-RFC-0077/0078`（解耦纯轮廓无法表达的凹面/马鞍面朝向）与 `fulgur`/`caelum-core` FGPP 交叉对标。
   - **`NB3-OPT-06`**：引入 **JSON 结构化 Prompt + 末尾 `Keep Clause`** 模板及 **`generation_config.image_config={"task": "svg_layering"}`**（`v1beta` 单轮无工具、`thinking_level` 取 `"medium"`/`"high"`，在 `interaction.steps` 同时返回 `image/svg+xml` 与平铺 PNG 预览，赋能 `ApparelPack` 蕾丝/刺绣贴花与 `SYN-RFC-0077` 矢量布线研究）。
   - **`NB3-OPT-07`**：在 [io/png.py](../python/synapse/io/png.py) 顺带解析 PNG `tEXt`/`iTXt`/`eXIf`/C2PA 块辅助 `NEG-WEB05` 溯源，并在未来 [provider_router.py](../python/synapse/orchestration/provider_router.py) 商业 API Adapter 中严格分流 `nano_banana_3_web` 与 `gemini-nano-banana-3`。

> **可信边界与复核状态**：本报告中仓库源码、配置与基线事实均已在 `origin/main` (`8c8cd0d` / `0f3ee25`) 逐行核验；**已由独立审查端（`gemini4-neon`）依据官方 Interactions API (`google-genai >= 3.8.0`, `v1beta`) 规约完成 `RQ-01 ~ RQ-06` 全量核验与字段纠偏（详见 §6），并同步落地 Wave P0 设计文档更新**。

---

## §1 仓库现有 Nano Banana 3 全景设计盘点 (`origin/main` @ `8c8cd0d`)

| 设计轨道 | 归属规范 / 指南 | 核心机制与仓内关键实现 | 当前落地状态与关键实测点 |
|---|---|---|---|
| **Track 1 · 评估造数、体检与贴图/质检评测** | [SYN-RFC-0076](SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md)<br/>[guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md) | 5 类 Web 造数 SOP；纯 stdlib PNG ([io/png.py](../python/synapse/io/png.py))；假棋盘格检测 ([web_data_ingest.py](../python/synapse/bench/web_data_ingest.py))；2D `SimHash64` ([decontam.py](../python/synapse/models/decontam.py))；ToS 反蒸馏 ([spdx.py](../python/synapse/models/spdx.py))；`GenTex-Bench` ([gen_tex_bench.py](../python/synapse/bench/gen_tex_bench.py))；`Couture S1→S6` ([couture_e2e_bench.py](../python/synapse/bench/couture_e2e_bench.py))；`Jev` 成对桥接 ([jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py#L515-L643)) | `Pilot Sealed`；`PR-M95-06` 已写入 4 条 `web-nb3-v1` 2D 锁记录 ([decontam_simhash.lock.json](../data/manifests/decontam_simhash.lock.json#L547-L572))；[baseline_face_v1.json](../benchmarks/jev_eval_bench/baseline_face_v1.json) 仍标 `is_synthetic_fixture: true` |
| **Track 2 · 蓝图 512 层切片生长与模块化组装** | [SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md)<br/>[交付与使用说明](SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md)<br/>[guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md) | 2K 消隐线框 + 4K `4×4`/`8×8` Contact Sheet + 4 色语义布线 + 独立头发双轨；`#CCCCCC` 校准框裁剪 + 包络对齐 ([_vision.py](../python/synapse/recon/blueprint/_vision.py))；512 层 EDT/PCHIP & `QuadLoft`；4 大连接器；[blueprint_curator.py](../python/synapse/bench/blueprint_curator.py) + [blueprint_bench.py](../python/synapse/bench/blueprint_bench.py) (`NEG-BP01..09`) | 四仓（`aether` / `synapse` / `forgekit` / `asset-forge`）`Implemented & Hardened`；真实 NB3 `BP01` 试跑揭示出 `#CCCCCC` 校准框错位与非对称把手偏移，修复后 `IoU` 达 `0.9966`；`BP01..10` 题库 ([nano_banana3_prompts_v1.yaml](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml)) 尚处于 `pending_generation` ([manifest_v1.json](../benchmarks/blueprint_bench/manifest_v1.json)) |
| **Track 3 · `WGP-Geo` 混合参数化建模** | [SYN-RFC-0078](SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md) | 8 类确定性几何算子 + `field_leaf` 局部锁框调用 NB3 三轴切片/头发；[wgp_geo/schema.py](../python/synapse/recon/wgp_geo/schema.py#L392) 校验 `source in {"nano_banana_3", "gemini_vlm", "web_reference"}` 与 `NEG-BP03` | `Implemented`；目前仅消费 2D 线框与切片，未引入 NB3 2K 法线/深度辅助凹凸判定 |
| **Track 4 · 双姿态皮肤微褶皱与末端肢体** | [SYN-RFC-0079](SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md)<br/>[SYN-RFC-0080](SYN-RFC-0080-EXTREMITY-FOOT-ANKLE-NAIL-AND-MULTI-FINGER-SKIN-RECON.md)<br/>[出图 SOP §7](guide-nano-banana3-blueprint-assembly-sop.md#L285-L300) | 3-Loop 关节拓扑 + NB3 双姿态微距特写板（`neutral` 伸直 + `flexed` 握拳/弯曲）+ [dual_pose_align.py](../python/synapse/recon/skin_detail/dual_pose_align.py) TPS 配准 & RNM 双态烘焙；[extremity_contracts.py](../python/synapse/recon/skin_detail/extremity_contracts.py#L156) 同守 `NEG-SW06`/`NEG-BP03` | `Implemented`（含 [bp02_hand_detail_reference_pilot.json](../benchmarks/blueprint_bench/bp02_hand_detail_reference_pilot.json)）；要求去照左右亮度偏差 `<= 8%`（`NEG-SW03`）且双态角差 `>= 3.5°`（`NEG-SW04`） |
| **Track 5 · 受控 4K 推理 Adapter 规划** | [全景流水线设计 §4.2 & §7.2](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md#L178-L182) | 规划将 NB3 封装为受控推理 Adapter，用于 `FaceTexRecon-v1`（S1 扩视、S4 盲区 UV Inpaint 硬锁见 [delight_pbr.py](../python/synapse/recon/face_tex/delight_pbr.py#L710-L719)、4K `micro_normal` 高频残差注入、虹膜去高光）与 `CoutureHeroSynth-v1` | **尚未工程化接入**：[provider_router.py](../python/synapse/orchestration/provider_router.py#L56-L105) `CLOUD_CLOSED_PROVIDERS` 尚未注册 `gemini-nano-banana-3` |

---

## §2 官方 API 边界与社区实战陷阱对照审查（Must-Fix 纠偏清单）

```mermaid
flowchart LR
    subgraph PITFALLS["外部实测 / 官方规约揭示的 4 项硬约束"]
        F1["NB3-FIX-01: Hard-Mask EXIF尺寸匹配+防御性<=2K\n+ 掩码外非100%像素恒等与调色漂移"]
        F2["NB3-FIX-02: Layer Decomp 必须配\nresponse_format.background=auto + 禁裁剪"]
        F3["NB3-FIX-03: 细发丝/薄纱/水晶\nAlpha Halo 溢色与透射折射折损"]
        F4["NB3-FIX-04: v1beta Opt-in + 禁用seed/temp/low/max_tokens\n+ task=upscale禁prompt + High塑料平滑回归"]
    end

    subgraph TARGETS["synapse 受影响设计与代码落点"]
        T1["Eval 手册 & 蓝图 SOP 模板 3\nblueprint/ingest.py guides + jev_eval_bench.py"]
        T2["Eval 手册品类 2 + 蓝图头发 H1\n+ 未来 Couture Adapter 参数封装"]
        T3["web_data_ingest.py Alpha 边缘溢色\n+ blueprint 模板 4 头发 H1 + couture_e2e S2"]
        T4["两份手册 Thinking Level 表格\n+ SYN-RFC-0079 皮纹板 + provider_router.py"]
    end

    F1 --> T1
    F2 --> T2
    F3 --> T3
    F4 --> T4
```

### 2.1 `NB3-FIX-01`: Hard-Mask 契约边界与“100% 像素锁定”假设在三处设计同时失真

* **外部实测与官方边界（Interactions API `v1beta`）**：
  1. NB3 的二值硬掩码编辑需在 `v1beta` 下通过 `ImageContent.annotations=[{"type": "image_metadata", "reference_type": "base_image" | "mask"}]` 传递：**掩码必须为与 EXIF 朝向一致的 `base_image` 尺寸精确匹配的无损 `image/png`**（白像素 `> 127` 编辑、黑像素保护）；在防御性工程路径中建议在 **`<= 2K` 档位执行硬掩码编辑**（避免跨界面 4K 掩码限制与高延迟），再升 4K。
  2. 不可假设图生图或硬掩码编辑在掩码外所有像素上天然保持 100% 比特级恒等；社区实测指出多参考/局改时模型仍可能产生隐式全局色彩和谐化或微尺度重采样（皮肤轻度偏红/提饱和或 `1–3%` 居中偏移）。
* **对仓库现行设计的三处直接冲击**：
  1. **Eval 贴图与 Jev 负例**（[guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md#L84)、[jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py#L565-L584)）：原手册假设 Hard-Mask 外部 `"100% pixel-identical"`；而 `build_face_jev_eval_bundle_from_web_samples()` 直接对整张 `defect_sample` 与 `clean_ref` 计算全图 L1/高频差，若外圈出现全局调色漂移，会污染 `FaceJevCritic` 负样本探针分。
  2. **4K UV 盲区补全规划**（[DESIGN_3D_MODELING_PIPELINE_PANORAMA.md](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md#L180-L181)、[gentex_recipes_v1.yaml](../benchmarks/face_tex_bench/gentex_recipes_v1.yaml)）：4K `R6b_hard_mask_inpaint` 若直接把 4K UV 与 Mask 裸送 NB3 且不做下游代码级可见区覆盖，既存在分辨率/超时风险又可能违反 `NEG-FT03`。
  3. **`SYN-RFC-0077` 4 色语义布线图**（[guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md#L94-L96)、[blueprint/ingest.py](../python/synapse/recon/blueprint/ingest.py#L158-L167)）：模板 3 依赖提示词 `"exact pixel-locked silhouette ... do NOT shift, scale"`，但 `validate_blueprint_part()` 对 `slice_sheets` 调用了 `split_contact_sheet_and_align()` 按 `ortho_envelopes` 对齐，**唯独对 `guides` 只做了 `detect_and_crop_calibration_frame()`，完全未校验或仿射对齐 `guides` 轮廓与 `ortho_views` 的位置尺度偏差**，一旦 NB3 发生 `1–3%` 居中偏移，`guide_project.py` 的 3D Raycast 投影曲线就会整体错位。
* **纠偏方案**：
  1. **4K 局改改走防御性两段式**：`<= 2K` Hard-Mask 补盲（EXIF 对齐无损 PNG 掩码）→ 代码级可见区硬覆盖（[delight_pbr.py](../python/synapse/recon/face_tex/delight_pbr.py#L718-L720) `np.where`）+ 边界 LAB 匹配 → `generation_config.image_config={"task": "upscale"}` 升 4K 或叠加 `R6c` 高频残差。
  2. **`blueprint/ingest.py` 补齐 `guides` 外包络对齐与漂移门禁（`RQ-02` 裁决 `<= 0.05`）**：在 [blueprint/_vision.py](../python/synapse/recon/blueprint/_vision.py) 提取 `guides` 非白像素外接框并对齐到对应 `ortho_envelopes[view_id]`，漂移 `<= 0.05` 时仿射纠偏回正、`> 0.05` 直接退码 `10` 拒收。
  3. **`jev_hard_negatives` 外圈漂移审计/重锚**：在 `WebSynthSampleV1` 支持可选 `mask` 字段，计算并记录 `unmasked_drift_delta_e00`，按需在掩码外以代码锚回 `clean_ref`。

### 2.2 `NB3-FIX-02`: Layer Decomposition 与 `response_format.background="transparent"` 互斥

* **官方边界（Interactions API `v1beta`）**：请求图层拆解（单次输出 3–6 层完整画布无损 PNG，其中 `Layer 0` 为不透明背景底板、`Layer 1–N` 为透明前景 RGBA）时，**必须使 `response_format.background` 留空或为 `"auto"`**，同时设置 `mime_type="image/png"`、匹配源图 `aspect_ratio`、`thinking_level="high"`，并**在 Prompt 中明确指示不要重新居中或裁剪（do not re-center or crop）**。若强制设置 `background="transparent"`，模型会把 `Layer 0` 背景层一并透明化。此外 `background="transparent"` 与 `mime_type="image/jpeg"` 组合会触发 `HTTP 400 INVALID_ARGUMENT`；单/多目标透明抠图在下游应以官方建议的 **`alpha < 16`** 阈值截断稀疏空像素。
* **纠偏方案**：在 [guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md) 与 [guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md) 及未来 Adapter 参数校验中明确锁定上述互斥与防裁剪规则。

### 2.3 `NB3-FIX-03`: 独立发丝（轨道 H1）与透明高定单品的 Alpha Halo 溢色陷阱

* **社区实测边界**：NB3 原生 Alpha 通道在 **细碎发丝、半透明薄纱（欧根纱）、低对比度背光边、强折射透明体（水晶）** 上极易残留背景溢色/灰白 Halo 边缘，或失去环境反射参考导致折射体烤成灰块（正对应 [couture_optics.py](../python/synapse/metrics/couture_optics.py#L110-L115) 惩罚项）。
* **对现有设计的直接冲击**：
  * [guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md#L107-L113) 原模板 4（轨道 H1）一边要求头模保留为 `"flat neutral #808080 mannequin guide"`，一边要求 `"keeping the hair silhouette crisp on a pure transparent alpha background"`——半透明发丝边缘极易把 `#808080` 灰底色吸进发丝 RGB 通道，污染后续 `HairGroomPack` Gabor 方向场与发片 Alpha 贴图。
  * [web_data_ingest.py](../python/synapse/bench/web_data_ingest.py#L134-L194) 的 `detect_fake_alpha_checkerboard()` 已对齐官方 `alpha < 16` 透明占比门禁，但仅拦截假棋盘格与全 255 假透明，未检查半透明过渡环（`16 <= alpha <= 240`）RGB 溢色与全透明区（`alpha == 0`）垃圾色值。
* **纠偏方案**：
  1. 轨道 H1 与高定透明件优先采用 **Layer Decomposition (`response_format.background="auto"`, `mime_type="image/png"`, `"do not re-center or crop"`)**（分离 `Layer 0: #808080 guide/背景` 与 `Layer 1: 独立发丝/透明主体 RGBA`）或 **中性纯黑/纯灰棚底 + 下游去色溢** 对照验证，Prompt 明确加入 `"clean edge-inpainting underneath occluded regions, zero background color bleed, zero white outline, zero outer glow, zero drop shadow"`。
  2. 在 `web_data_ingest.py` 增加纯 NumPy **Alpha Halo 边缘溢色指标**，并按 `RQ-03` 决议通过 `sample_meta.json` 的 `expected_clean` 区分“干净基准真值（违例退码 `10`）”与“用于 `S2_cutout_alpha_halo` 评测的退化对照样本（放行并写入诊断指标）”。

### 2.4 `NB3-FIX-04`: `v1beta` 接口边界、参数禁用红线与 `thinking_level` × 皮肤微结构权衡

* **官方 API 边界（Interactions API `google-genai >= 3.8.0`）& 社区反馈**：
  1. **`v1` vs `v1beta` 与 Paid Tier**：`gemini-nano-banana-3` 仅限 **Paid Tier**（`1K` 默认/`2K`/`4K`/`8K`，无 `512`；`gemini-nano-banana-2.1` 继续可用无停服日）。核心 `1K`/`2K`/`4K` 生成与编辑支持默认 `v1`，而 `response_format.background`、`mime_type="image/png"`、`image_size="8K"`、`generation_config.image_config.task`（`"upscale"` / `"svg_layering"`）及硬掩码 `image_metadata` 注解 **必须开启 `v1beta`**（`http_options={"api_version": "v1beta"}`）并设置 **`timeout >= 300_000 ms (300s)`**。
  2. **硬性禁参红线（`HTTP 400 INVALID_ARGUMENT`）**：
     - 禁用 `temperature`、`top_p`、`top_k`、`seed` 与 **`max_output_tokens`**（Nano Banana 模型不支持）；
     - `thinking_level` 仅接受 `"minimal"`、`"medium"`（默认）、`"high"`，传入 **`"low"` 直接报 `HTTP 400`**（`task="svg_layering"` 仅支持 `"medium"` / `"high"`）；
     - `generation_config.image_config={"task": "upscale"}` 接受 1–14 张纯图像输入，**禁带文本 `prompt`、禁设 `aspect_ratio`、禁启用任何 `tools`**，且 `"8K"` 目标强制要求输入图 `>= 2K`（禁止 `1K→8K` 跨级）；
     - `generation_config.image_config={"task": "svg_layering"}` **仅限单轮调用**（禁 `previous_interaction_id`、禁 `tools`），在 `interaction.steps` 同时返回 `image/svg+xml` 与平铺 PNG 预览。
  3. **社区质感反馈**：NB3 容易出现 **“塑料/蜡像光滑感（plastic sheen）”** 质感回归；过度拉高 `thinking_level="high"` 有时反而加深风格化平滑。
* **对现有设计的冲击**：两份原手册均将 `Thinking Level` 统一锁死为 `High`；对于 **`SYN-RFC-0079` 双姿态皮肤微褶皱板**（[出图 SOP §7](guide-nano-banana3-blueprint-assembly-sop.md#L285-L300)，依赖 `50–200 µm` 毛孔与皮纹而非几何网格）以及 **`GenTex-Bench` 4K 微细节**，盲目全开 `high` 且缺少显式反磨皮摄影介质约束，容易直接触发 `plastic_wax_skin` 与 `NEG-SW04` 角差不足。
* **纠偏方案**：
  1. 分场景设置 `thinking_level`：**正交消隐线框 / Contact Sheet 切片 / 4 色布线 / 图层拆解 / 稠密视觉感知使用 `"high"`**（强依赖空间与结构推理）；**皮肤微毛孔与织物微距质感板对比验证 `"medium"` vs `"high"`**（严禁传入 `"low"`），并在 SOP §7 显式追加 `"raw unretouched macro dermatological photography, crisp 50-200um dermal ridges and open pores, cross-polarized matte skin, zero beauty smoothing, zero waxy specular sheen"`。
  2. 在未来 `provider_router.py` NB3 Adapter 中强制启用 `v1beta`、`timeout >= 300s`、硬性剥离禁用采样参数及 `max_output_tokens`、拦截 `thinking_level="low"`，并为 `4K`/`8K` 请求配备 `Retry-After` 指数退避与 `client_business_id` 幂等键。

---

## §3 外部高价值实践调研与吸纳评估矩阵（Adoptable Practices）

| 编号 | 外部实践想法 | 对照仓库痛点（覆盖 RFC 0076–0080） | 建议落点 | 优先级 |
|---|---|---|---| :---: |
| **`NB3-OPT-01`** | **Reset Context 单轮锚定（≤14 图）+ 4K `2×2` Grid 单次成图再切分** | 消除“连续生成多视图/多光影”与“双姿态分开生成 (`neutral`→`flexed`)”带来的多轮色偏与比例漂移（`NEG-BP01 <= 8%`、`NEG-SW03 <= 8%`） | 更新两份手册 SOP；可选新增纯 NumPy `2×2` 网格裁剪器 | **P0** |
| **`NB3-OPT-02`** | **利用 `14` 参考槽传入程序化空白 `#CCCCCC` + `#E8E8E8` 准星底板模板** | 实测 `BP01` 靠文本让 NB3 自己画 `4×4` 网格线极易导致 4 行系统错位；直接把脚本生成的精确像素网格作为 `Ref 3` 结构底板更可靠 | [blueprint](guide-nano-banana3-blueprint-assembly-sop.md) §1/§3 & `nano_banana3_prompts_v1.yaml` | **P0** |
| **`NB3-OPT-03`** | **Visual Markup（红框圈格）+ `2×2` 邻域 2K (`2048×2048`) Hard-Mask 单格重绘回贴** | 当前 `SYN-RFC-0077` Step 3b `NEEDS_REGEN` 一旦第 `(r, c)` 格超漂移阈值需重绘整张 4K 网格；截取含错位格的 `2×2` 邻域（`2048×2048`，其余 3 格涂黑锚定尺度）做 Hard-Mask 单格重绘回贴可大幅降低返工成本 | [guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md) & [Eval 手册品类 5](guide-nano-banana3-web-eval-data-and-plan.md) | **P1** |
| **`NB3-OPT-04`** | **50% 环形偏移（`np.roll`）中心十字修补 + 四边无缝连续性纯 NumPy 门禁** | 文本 `"100% seamless tileable"` 仍常留接缝亮度阶跃；[web_data_ingest.py](../python/synapse/bench/web_data_ingest.py) 对 `tileable_pbr_4k` 零接缝检验；建议 2K 偏移缝合后 `task="upscale"` 升 4K | [web_data_ingest.py](../python/synapse/bench/web_data_ingest.py) + [aces_color.py](../python/synapse/style/aces_color.py) | **P1** |
| **`NB3-OPT-05`** | **无损 PNG Dense Visual Perception（Metric Depth / 相机空间 3D 法线 / 实例分割）交叉对标** | `SYN-RFC-0077/0078` 仅凭 2D 线框与切片对非垂直凹面/斜坡几何有歧义；`GenTex`/`Couture` 缺辅助法线/深度对标（`v1beta` 强制 `mime_type="image/png"` + `thinking_level="high"`，仅作辅助先验/探针，不可替代 FGPP EXR 真值） | `GenTex-Bench` / `WGP-Geo` / `Blueprint` 扩展探针 | **P2** |
| **`NB3-OPT-06`** | **JSON 结构化 Prompt + 末尾 `Keep Clause` & `task: "svg_layering"`** | 便于按 `Fitzpatrick I–VI`（`SYN-RFC-0072/0079`）与 `BP01..10` 参数化批量生成稳定 Prompt；`svg_layering`（`v1beta` 单轮无工具、`medium`/`high`）可赋能 `ApparelPack` 蕾丝/刺绣矢量贴花 | Prompt 生成模板 & `CoutureHeroSynth` S1/S3 | **P1 / P2** |
| **`NB3-OPT-07`** | **PNG `tEXt`/`iTXt`/C2PA 块零依赖溯源审计 + Web vs 商业 API 双轨隔离** | [io/png.py](../python/synapse/io/png.py) 跳过非 `IHDR/IDAT` 块丢弃了 SynthID/C2PA 线索；[provider_router.py](../python/synapse/orchestration/provider_router.py) 尚缺 `gemini-nano-banana-3` 商业推理侧车契约 | [io/png.py](../python/synapse/io/png.py) + [provider_router.py](../python/synapse/orchestration/provider_router.py) | **P1 / P2** |

### 关键实践展开说明

#### 1. `NB3-OPT-01` & `NB3-OPT-02`：从“文本约束对齐”升级到“硬模板锚定 + Reset Context”
* **Blueprint Contact Sheet 模板锚定**：不再仅靠 Prompt 文字描述 `"4px #CCCCCC gray grid dividers and 1px #E8E8E8 crosshair"`，而是用 Python（基于 [io/png.py](../python/synapse/io/png.py) `encode_png_stdlib`）生成一张 **像素绝对精确的 4K 空白 `4×4` / `8×8` `#CCCCCC` 校准框 + `#E8E8E8` 准星底板图**，作为 `Ref 3` 连同 `ortho_front` (`Ref 1`)、`ortho_side` (`Ref 2`) 一起送入 NB3（NB3 支持 **最多 14 张参考图**），显著压低 [SYN-RFC-0077 交付文档](SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md#L152) 中实测遇到的 4 行错位风险。
* **Reset Context 与 `2×2` 双姿态同屏**：
  - 所有正交副视图（`side` / `back` / `top`）与多光照变体（`light_left` / `light_right`），**必须每次新开无历史会话（Reset Context）** 并同时锚定 `Ref 1`（外加 `#808080` 灰卡/色板 Swatch），禁止多轮会话累加漂移。
  - 对于 `SYN-RFC-0079` 双姿态微褶皱板（`neutral` vs `flexed`），优先采用 **4K `2×2` 网格单次同屏生成**（例如左上 `dorsal_neutral`、右上 `dorsal_fist`、左下 `palmar_neutral`、右下 `palmar_cupped`），让伸直与弯曲两态共享同一次光照与肤色潜空间，从源头满足 `NEG-SW03`（亮度偏差 `<= 8%`）与 `NEG-SW05`（Fitzpatrick I–VI 一致性），切格后每格天然为 **`2048×2048` (2K)** 再按需 `generation_config.image_config={"task": "upscale"}` 升 4K（当微距需原生 4K 毛孔时，可切换 `Reset Context + #808080 灰卡参考` 分图出原生 4K）。

#### 2. `NB3-OPT-04`：50% 环形偏移闭环 + 无缝度纯 NumPy 校验
```mermaid
flowchart LR
    RAW["NB3 生成 2K 平面材质"] --> ROLL["Python np.roll 平移 (H/2, W/2)\n四边外接缝移至画布中央十字"]
    ROLL --> MASK["生成窄十字二值 PNG MASK\n(v1beta 2K Hard-Mask 缝合)"]
    MASK --> UNROLL["反向平移恢复 + check_tileable_seam_continuity\n校验四边 LAB ΔE00 与四角暗角 -> 按需 task=upscale 升 4K"]
```
仅需纯 NumPy + 已有 [aces_color.py](../python/synapse/style/aces_color.py) 即可在 [web_data_ingest.py](../python/synapse/bench/web_data_ingest.py) 零外部依赖落地该接缝检测，完全遵守 `R-PY-01`。

#### 3. `NB3-OPT-06`：JSON 结构化 Prompt + 末尾 `Keep Clause` 示例
面向多光与 Fitzpatrick I–VI 参数化批量出图，推荐使用带末尾 `keep_clause` 的结构化 Prompt：
```json
{
  "purpose": "Dual-pose macro dermatological reference for hand joint crease baking (SYN-RFC-0079)",
  "subject_anchor": "Left human hand dorsal view matching [Ref 1] exact finger proportions and Fitzpatrick tone (#8D5524)",
  "lighting": "360-degree cross-polarized flat shadowless studio diffuse illumination (5500K), neutral #808080 backdrop, zero specular oil glare",
  "material_realism": "Raw unretouched macro lens capture (100mm), crisp 50-200um dermal pores, MCP/PIP/DIP knuckle ridges, zero beauty filter, zero plastic sheen",
  "keep_clause": "Keep background grey luminance, white balance, hand scale, and skin pigment strictly identical to [Ref 1]."
}
```

#### 4. `NB3-OPT-07`：Web 手工源与未来商业 API 侧车的双轨授权治理
* **`nano_banana_3_web`（网页手工造数轨）**：继续由 [models/decontam.py](../python/synapse/models/decontam.py) 与 [models/spdx.py](../python/synapse/models/spdx.py) 死锁 **`eval_allowed=True, training_allowed=False`**（覆盖 `SYN-RFC-0076 / 0077 / 0078 / 0079 / 0080` 的 `NEG-EV03` / `NEG-BP03` / `NEG-WG06` / `NEG-SW06`），`ExitCode 10` 无条件禁止进入训练集。
* **`gemini-nano-banana-3`（未来 `ProviderRouter` `cloud_http` 商业推理适配器）**：登记于 [provider_router.py](../python/synapse/orchestration/provider_router.py#L56-L105) `CLOUD_CLOSED_PROVIDERS`（`gpu_slots_allocated = 0`，Paid Tier 商用推理 `commercial_allowed=True`，同时无条件保持 `training_allowed=False` 禁入训练/RSI 飞轮），**仅用于受控推理增强**（[DESIGN_3D_MODELING_PIPELINE_PANORAMA.md](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md#L178-L182) S1 扩视、S4 防御性 `<= 2K` 盲区 Inpaint + 代码级可见区硬锁 + 4K 高频 `micro_normal` 残差），严禁用于跨模型蒸馏，并由适配器层统一强制执行：`v1beta` (`google-genai >= 3.8.0`)、`timeout >= 300s`、剥离 `seed`/`temperature`/`top_p`/`top_k`/`max_output_tokens`、拦截 `thinking_level="low"`、EXIF 对齐无损 PNG 掩码校验、`Layer Decomp` 自动锁 `response_format.background="auto"`、`task="upscale"` 禁带 `prompt`/`aspect_ratio`/`tools`、`Retry-After` 退避。

---

## §4 分波次采纳实施蓝图（P0 → P2）

| 波次 | 状态 | 涉及文件 | 验收标准（`ubuntu24` 闭环） |
|---|---|---|---|
| **Wave P0**（文档与 Prompt SOP 纠偏） | **✅ 已落地（本轮审查同步更新）** | • [guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md)<br/>• [guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md)<br/>• [nano_banana3_prompts_v1.yaml](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml)<br/>• [DESIGN_3D_MODELING_PIPELINE_PANORAMA.md](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md)<br/>• [SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md)（同步 `Implemented` 状态与 `guides` 对齐契约） | 纠正 Interactions API `v1beta` 字段/禁参、Hard-Mask 防御性两段式与外圈重锚、Layer Decomp `background="auto"` + 防裁剪互斥、分场景 `thinking_level` (`medium` vs `high` 禁 `low`)、`Reset Context` / `2×2 Grid` / `Ref 3` 空白准星底板与反塑料质感词；`check_doc_links.py` 0 断链 |
| **Wave P1**（入库与蓝图校验加固） | **✅ 已落地（本轮 PR 实现并全绿通过）** | • [web_data_ingest.py](../python/synapse/bench/web_data_ingest.py) · [_web_ingest_guards.py](../python/synapse/bench/_web_ingest_guards.py) · [io/png.py](../python/synapse/io/png.py)<br/>• [blueprint/nb3_helpers.py](../python/synapse/recon/blueprint/nb3_helpers.py) · [blueprint/ingest.py](../python/synapse/recon/blueprint/ingest.py) · [blueprint/guide_project.py](../python/synapse/recon/blueprint/guide_project.py)<br/>• [jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py)<br/>• [test_web_data_ingest.py](../tests/test_web_data_ingest.py) · [test_blueprint_ingest.py](../tests/test_blueprint_ingest.py) · [test_gentex_and_jev_face_bridge.py](../tests/test_gentex_and_jev_face_bridge.py) | 1. 补齐 `guides` 与 `ortho_envelopes` 对齐校验（`<= 0.05`）、Alpha Halo 溢色指标（按 `expected_clean` 分流）、`tileable_pbr_4k` 接缝检验、PNG 辅助块软审计、`jev` 外圈 `unmasked_drift_delta_e00` 审计与重锚，以及 `Ref 3` 空白准星底板 / `2×2` 切格 / `2×2` 邻域单格重绘掩码 / `50% Roll` 十字缝合掩码；<br/>2. `ruff`、`mypy --strict`、`import_dag_guard.py --check`、`architecture_hygiene_guard.py --check` 与全回归绿灯 |
| **Wave P2A**（路由、防火墙与商业 `v1beta` Adapter） | **✅ 已落地（本轮 PR 实现并全绿通过）** | • [provider_router.py](../python/synapse/orchestration/provider_router.py) 新增 `gemini-nano-banana-3`（`cloud_http`, `gpu_slots_allocated=0`）<br/>• [spdx.py](../python/synapse/models/spdx.py) & [decontam.py](../python/synapse/models/decontam.py) 补齐 `gemini-nano-banana-3` `NEG-EV01/03` 反蒸馏与跨族评委锁<br/>• [adapters/nano_banana3.py](../python/synapse/adapters/nano_banana3.py) · [test_nano_banana3_adapter_and_router.py](../tests/test_nano_banana3_adapter_and_router.py) | 1. 商业 API Adapter 通过 `v1beta` 自动升级、禁参剥离、`thinking_level="low"`/`"512"` 拦截、`Layer Decomp` / `upscale` / `svg_layering` / `hard_mask`（含代码级可见区锁）与 `Retry-After` 退避单测；<br/>2. `NEG-EV01/03`、`mypy --strict`、`ruff`、`import_dag_guard`、`architecture_hygiene_guard` 全绿 |
| **Wave P2B**（实样注入与真实基线签核） | `Pending`（待真实 NB3 试产图与人工 Rubric 签收） | • `BP01..10` 蓝图试产入库（[blueprint_bench/manifest_v1.json](../benchmarks/blueprint_bench/manifest_v1.json)）<br/>• `batch_nb3_pilot_v1` 实样补齐（[baseline_face_v1.json](../benchmarks/jev_eval_bench/baseline_face_v1.json)） | 真实非 Mock 跨族校准基线落盘并满足 `NEG-BP09` 人工 6 项 Rubric 签核 |

---

## §5 待外部机器 / Reviewer 审查拍板的开放议题与核验清单 (`RQ-01 ~ RQ-06`)

请协助审查的机器或工程师逐项核验并给出 `Accept / Revise / Reject` 意见（**已由 `gemini4-neon` 完成核验与拍板，结论见 §6**）：

1. **`RQ-01`（官方 API 边界与 Web UI 实测核验）**：
   请结合审查机器侧最新文档或 `batch_nb3_pilot_v1` / `BP01..10` 实测出图确认：
   - Hard-Mask（`MASK` + `BASE_IMAGE`）是否确为 2K 上限且掩码外存在轻微像素重编码？
   - Google AI Studio / Gemini Web 下载 PNG 时，Native Alpha（含头发模板 4 轨道 H1 与高定透明件）是否频繁出现边缘灰/白 Halo，需要以 Layer Decomposition (`AUTO`) 替代直出 `TRANSPARENT`？
   - `temperature` / `seed` 拒收与 `UPSCALE` 禁带 `prompt` 在当前 SDK 版本中是否依然生效？
2. **`RQ-02`（`blueprint/ingest.py` `guides` 轮廓对齐阈值）**：
   建议为 `guides` 相对 `ortho_views` 的外包络漂移设定多少阈值（默认沿用 `NEG-BP01` `max_view_drift = 0.08`，还是更严 `<= 0.05` 以确保 `#FF0000`/`#0066FF` Raycast 精确落到关节环线）？
3. **`RQ-03`（`Alpha Halo` 与 `Tileable` 无缝校验的退出策略：硬拦截 `10` vs 软告警 `warning`）**：
   当使用 NB3 刻意制造用于评测 `Couture S2_cutout_alpha_halo` 检出能力的瑕疵样本时，入库直接抛 `ExitCode 10` 会误杀测试集；建议按 `sample_meta.json` 的 `role / expected_clean` 区分“干净基准真值（严格拦截）”与“退化对照样本（放行并写入诊断指标）”，请确认该策略是否合理。
4. **`RQ-04`（`SYN-RFC-0079` 双姿态特写板：单张 `2×2` 同屏生成 vs 分开独立生成）**：
   采用单张 4K `2×2` 网格同时生成手背伸直+握拳双态，每格 `2048×2048`（2K）对 `50–200 µm` 皮纹细节是否足够（必要时对单格再走 `task: "UPSCALE"` 至 4K），还是更推荐 `Reset Context + 空白参考色卡` 分开出 4K 原生图？
5. **`RQ-05`（商业 API `gemini-nano-banana-3` 接入 `ProviderRouter` 的授权与闭环定位）**：
   未来在 [provider_router.py](../python/synapse/orchestration/provider_router.py) 登记 `gemini-nano-banana-3` 时，在 `commercial_only=True` 的 P2 影棚交付档位下是否允许默认启用推理（同时对其输出延续 `training_allowed=False` 禁入训练/RSI 飞轮），以及是否只在 `GenTex-Bench` 中将其定位为闭源 Ceiling 对照基线而将可自托管开源模型作为默认生产基线？
6. **`RQ-06`（审查机器静态复核命令）**：
   ```bash
   python3 scripts/check_doc_links.py
   PYTHONPATH=python python3 tools/import_dag_guard.py --check
   just py-lint
   ```

---

## §6 跨机器审查决议与签核记录 (`RQ-01 ~ RQ-06` · `gemini4-neon` @ `2026-12-11`)

经对照 Google Gemini 官方 **Interactions API (`google-genai >= 3.8.0`, `v1beta`)** 规约及仓内源码（[blueprint/ingest.py](../python/synapse/recon/blueprint/ingest.py)、[web_data_ingest.py](../python/synapse/bench/web_data_ingest.py)、[jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py)、[io/png.py](../python/synapse/io/png.py)、[delight_pbr.py](../python/synapse/recon/face_tex/delight_pbr.py)、[provider_router.py](../python/synapse/orchestration/provider_router.py)）逐项核验，裁决如下：

| 议题 | 裁决 | 核验结论与纠偏要点 |
| :---: | :---: | :--- |
| **`RQ-01`** | **Revise & Verified** | 1. **原 PR `#613` 核心方向正确，但 API 字段写法混入了旧版大写枚举**：已统一修正为 Interactions API `v1beta` 标准小写契约（`response_format.background="auto"\|"transparent"\|"opaque"`、`generation_config.image_config={"task": "upscale"\|"svg_layering"}`、`ImageContent.annotations=[{"type": "image_metadata", "reference_type": "base_image"\|"mask"}]`）。<br/>2. **补齐 6 项原稿遗漏的官方硬约束**：(a) 5 项 NB3 高级特性强制 **`v1beta` + `google-genai >= 3.8.0`**；(b) **`thinking_level="low"` 返回 `HTTP 400`**（仅支持 `"minimal"` / `"medium"` 默认 / `"high"`）；(c) **`max_output_tokens` 不支持**须省略；(d) `4K`/`8K`/`svg_layering`/图层拆解客户端超时须 **`>= 300_000 ms (300s)`**；(e) 硬掩码 PNG 必须匹配 **EXIF 朝向一致的 `base_image` 尺寸**（白 `> 127` 编辑、黑保护），而 `2K` 应定性为**防御性两段式工程约定**（核心不可省的是代码级可见区 `np.where` 硬覆盖）；(f) 透明抠图官方推荐 **`alpha < 16`** 阈值（[web_data_ingest.py](../python/synapse/bench/web_data_ingest.py#L178) 已吻合），图层拆解须匹配 `aspect_ratio` + 显式声明 `"do not re-center or crop"`。<br/>3. **仓内源码痛点 100% 实证**：`blueprint/ingest.py:158-167` 确实缺失 `guides` 对 `ortho_envelopes` 的对齐校验；`jev_eval_bench.py:565-584` 确实对全图算 L1/Laplacian 未隔离外圈色偏；`io/png.py:199-210` 确实丢弃辅助元数据块；`provider_router.py:56-105` 尚未注册 `gemini-nano-banana-3`。 |
| **`RQ-02`** | **Accept (Tightened `<= 0.05`)** | 采纳更严格的 **`max_guide_drift = 0.05`**（严于 `NEG-BP01` 跨视角 `0.08`）：`guides` 与同视角 `ortho_views[view_id]` 应近似像素同框，漂移 `<= 0.05` 时仿射对齐回 `ortho_envelopes[view_id]`，超过 `0.05` 直接退码 `10` 报错，避免 `#FF0000`/`#0066FF` 3D Raycast 偏离关节环线。 |
| **`RQ-03`** | **Accept** | 采纳 `sample_meta.json` `expected_clean: bool = True` 分流策略：干净基准真值（`expected_clean=True`）检出 Alpha Halo 边缘溢色或 Tileable 四边阶跃超阈值直接退码 `10` 拒收；用于 `Couture S2_cutout_alpha_halo` / `Jev` 负样本探针的刻意退化图（`expected_clean=False`）放行入库并把量化诊断值写入 manifest，防止误杀评测集。 |
| **`RQ-04`** | **Accept (Dual-Mode)** | `SYN-RFC-0079` 双姿态微褶皱板默认采用 **4K `2×2` 单次同屏生成**（每格 `2048×2048`，从源头锁死 `NEG-SW03 <= 8%` 与 `NEG-SW05` Fitzpatrick 一致性，必要时单格走 `task="upscale"` 升 4K）；当特定超微距毛孔测试需原生 4K 时，允许切换 **Reset Context + `#808080` 灰卡参考** 分图生成原生 4K。 |
| **`RQ-05`** | **Accept** | 未来 `provider_router.py` 登记 `gemini-nano-banana-3` 于 `CLOUD_CLOSED_PROVIDERS`（`gpu_slots_allocated=0`，Paid Tier `commercial_allowed=True`）：允许在 `commercial_only=True` 的 P2 影棚推理档位按需调用，但对其输出无条件死锁 `training_allowed=False` 禁入任何 LoRA/DPO/GRPO/RSI 训练集；在 `GenTex-Bench` 中定位为**闭源天花板对照基线（Ceiling Reference）**，默认生产基线仍以可自托管商用开源模型为主。 |
| **`RQ-06`** | **Verified PASS** | 静态与文档门禁全绿（`check_doc_links.py` 0 断链、`import_dag_guard.py --check` 零越层/零环、`ruff` 与 `test_wire_contracts_doc_sync.py` / `test_profiles_doc_sync.py` 全通过），并同步完成 **Wave P0** 全部设计文档与 Prompt 题库修订。 |

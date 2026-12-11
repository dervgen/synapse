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
   - **`NB3-FIX-01`（Hard-Mask `2K` 上限 & 参考图“100% 像素锁定”假设失真）**：NB3 二值硬掩码上限约为 **2K（~4.2 MP）** 且不保证掩码外像素 100% 比特级恒等，局改常伴随全局色调偏移；现行两份 SOP 均存在 `"100% pixel-identical"` 假设，且 [blueprint/ingest.py](../python/synapse/recon/blueprint/ingest.py#L158-L167) 校验 4 色 `guides` 时未对照 `ortho_views` 做轮廓/居中漂移对齐，[jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py#L565-L584) 也未隔离掩码外全局色偏。
   - **`NB3-FIX-02`（Layer Decomposition 与 `background="TRANSPARENT"` 互斥）**：NB3 拆解 3–6 个完整画布图层时必须令 `background` 留空或 `"AUTO"`；强传 `"TRANSPARENT"` 会把 `Layer 0` 背景底板一并透明化。
   - **`NB3-FIX-03`（复杂材质与独立发丝的 Alpha Halo 溢色 / 折射折损）**：[guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md#L107-L113) 模板 4（轨道 H1 独立发丝）和 [guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md#L133-L148)（高定欧根纱/水晶）均直接向 NB3 索取“透明背景 Alpha PNG”，而社区实测这恰恰是 **Alpha Halo 边缘色晕与灰底渗色** 最高发场景；[web_data_ingest.py](../python/synapse/bench/web_data_ingest.py#L134-L194) 当前亦缺半透明边界溢色检测。
   - **`NB3-FIX-04`（采样参数禁用 & `thinking_level` 质感权衡）**：`gemini-nano-banana-3` API 传入 `temperature` / `top_p` / `top_k` / `seed` 会直接报 `HTTP 400 INVALID_ARGUMENT`；`task: "UPSCALE"` 禁带 `prompt` / `aspect_ratio` 且禁 `1K→8K` 跨级；同时社区反映 NB3 易出现“塑料蜡像光滑感（plastic sheen）”回归，两份手册全场景锁死 `thinking_level="high"` 会对 `SYN-RFC-0079`（`50–200 µm` 皮纹）和 `GenTex-Bench` 带来过平滑风险。
3. **7 项外部高价值实践建议吸纳（Adopt：`NB3-OPT-01 ~ 07`）**：
   - **`NB3-OPT-01`**：用 **Reset Context 单轮锚定（≤14 张参考图）** 或 **4K `2×2` Grid 单次出图** 替代“先 `front` 再连续追问 `side/back/top`”及 `SYN-RFC-0079` 双姿态分开生图，根治跨视图高度漂移与双姿态光度/肤色漂移（`NEG-SW03 <= 8%`）。
   - **`NB3-OPT-02`**：利用 NB3 `14` 张参考槽位，直接喂入 **程序生成的标准空白 `4×4`/`8×8` `#CCCCCC` + `#E8E8E8` 十字准星模板 PNG** 作为结构底板（而非纯文本描述网格像素），从源头压低 Contact Sheet 错位率。
   - **`NB3-OPT-03`**：在 `SYN-RFC-0077` Step 3b（`NEEDS_REGEN`）引入 **Visual Markup（红框圈定错位格）+ `2K` 局部 Hard-Mask 单格重绘回贴**，避免单个格子漂移就推翻重画整张 4K 切片。
   - **`NB3-OPT-04`**：为 `tileable_pbr_4k` 补齐 **50% 环形偏移（`np.roll`）+ 中心十字 Hard-Mask 缝合** SOP 及纯 NumPy 四边无缝连续性门禁。
   - **`NB3-OPT-05`**：吸纳 NB3 原生 **2K Dense Visual Perception（Metric Depth / OpenGL 相机空间法线 / 无抗锯齿实例分割）**，同时赋能 `SYN-RFC-0077/0078`（解耦纯轮廓无法表达的凹面/马鞍面朝向）与 `fulgur`/`caelum-core` FGPP 交叉对标。
   - **`NB3-OPT-06`**：引入 **JSON 结构化 Prompt + 末尾 `Keep Clause`** 模板及 **`task: "SVG_LAYERING"`**（赋能 `ApparelPack` 蕾丝/刺绣贴花与 `SYN-RFC-0077` 矢量布线研究）。
   - **`NB3-OPT-07`**：在 [io/png.py](../python/synapse/io/png.py) 顺带解析 PNG `tEXt`/`iTXt`/`eXIf`/C2PA 块辅助 `NEG-WEB05` 溯源，并在未来 [provider_router.py](../python/synapse/orchestration/provider_router.py) 商业 API Adapter 中严格分流 `nano_banana_3_web` 与 `gemini-nano-banana-3`。

> **可信边界声明**：本报告中仓库源码、配置与基线事实均已在 `origin/main` (`8c8cd0d`) 逐行核验；Google Gemini API 参数限制与社区实测结论整理自截至 `2026-12-11` 的公开文档与实践资料，**建议由外部审查机器结合真实 API 与真图样本复核（见 §5）**。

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
        F1["NB3-FIX-01: Hard-Mask 2K 上限\n+ 参考图/掩码外非 100% 像素恒等与调色漂移"]
        F2["NB3-FIX-02: Layer Decomp 必须配\nbackground=AUTO (禁 TRANSPARENT)"]
        F3["NB3-FIX-03: 细发丝/薄纱/水晶\nAlpha Halo 溢色与透射折射折损"]
        F4["NB3-FIX-04: 禁用 seed/temp (HTTP 400)\n+ UPSCALE 禁带 prompt + High 塑料平滑回归"]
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

### 2.1 `NB3-FIX-01`: Hard-Mask `2K` 上限与“100% 像素锁定”假设在三处设计同时失真

* **外部实测与官方边界**：
  1. NB3 的二值硬掩码编辑（`reference_type: "BASE_IMAGE"` + `"MASK"`）存在 **2K（~4.2 MP）分辨率上限**，无法直接对 4K 图做二值 Mask 局部编辑。
  2. 官方文档明确说明硬掩码与多参考编辑 **不保证掩码外所有像素 100% 比特级恒等**；社区实测同时指出，图生图/局改时模型倾向执行**隐式全局色彩和谐化**（皮肤轻度偏红/提饱和或微尺度重采样）。
* **对仓库现行设计的三处直接冲击**：
  1. **Eval 贴图与 Jev 负例**（[guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md#L84)、[jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py#L565-L584)）：手册假设 Hard-Mask 外部 `"100% pixel-identical"`；而 `build_face_jev_eval_bundle_from_web_samples()` 直接对整张 `defect_sample` 与 `clean_ref` 计算全图 L1/高频差，若外圈出现全局调色漂移，会污染 `FaceJevCritic` 负样本探针分。
  2. **4K UV 盲区补全规划**（[DESIGN_3D_MODELING_PIPELINE_PANORAMA.md](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md#L180-L181)、[gentex_recipes_v1.yaml](../benchmarks/face_tex_bench/gentex_recipes_v1.yaml)）：4K `R6b_hard_mask_inpaint` 若直接把 4K UV 与 Mask 送入 NB3 API 会撞上 2K 上限。
  3. **`SYN-RFC-0077` 4 色语义布线图**（[guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md#L94-L96)、[blueprint/ingest.py](../python/synapse/recon/blueprint/ingest.py#L158-L167)）：模板 3 依赖提示词 `"exact pixel-locked silhouette ... do NOT shift, scale"`，但 `validate_blueprint_part()` 对 `slice_sheets` 调用了 `split_contact_sheet_and_align()` 按 `ortho_envelopes` 对齐，**唯独对 `guides` 只做了 `detect_and_crop_calibration_frame()`，完全未校验或仿射对齐 `guides` 轮廓与 `ortho_views` 的位置尺度偏差**，一旦 NB3 发生 `1–3%` 居中偏移，`guide_project.py` 的 3D Raycast 投影曲线就会整体错位。
* **纠偏方案**：
  1. **4K 局改改走两段式**：`<= 2K` Hard-Mask 补盲 → 程序化可见区硬覆盖（[delight_pbr.py](../python/synapse/recon/face_tex/delight_pbr.py#L718-L719)）+ 边界 LAB 匹配 → `task: "UPSCALE"` 升 4K 或叠加 `R6c` 高频残差。
  2. **`blueprint/ingest.py` 补齐 `guides` 外包络对齐与漂移门禁**：在 [blueprint/_vision.py](../python/synapse/recon/blueprint/_vision.py) 提取 `guides` 非白像素外接框并对齐到对应 `ortho_envelopes[view_id]`（超 `NEG-BP01` 阈值直接报错）。
  3. **`jev_hard_negatives` 外圈漂移审计/重锚**：在 `WebSynthSampleV1` 支持可选 `mask` 字段，计算并记录 `unmasked_drift_delta_e00`，按需在掩码外锚回 `clean_ref`。

### 2.2 `NB3-FIX-02`: Layer Decomposition 与 `background: "TRANSPARENT"` 互斥

* **官方边界**：请求图层拆解（输出 3–6 层完整画布，其中 `Layer 0` 为背景底板）时，**必须使 `imageConfig.background` 留空或为 `"AUTO"`**；若强制设置 `"TRANSPARENT"`，模型连 `Layer 0` 背景层也会透明化。此外 `TRANSPARENT + image/jpeg` 会触发 `HTTP 400`。
* **纠偏方案**：在 [guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md#L83) 与 [guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md#L107-L113) 及未来 Adapter 参数校验中明确锁定该互斥规则。

### 2.3 `NB3-FIX-03`: 独立发丝（轨道 H1）与透明高定单品的 Alpha Halo 溢色陷阱

* **社区实测边界**：NB3 原生 Alpha 通道在 **细碎发丝、半透明薄纱（欧根纱）、低对比度背光边、强折射透明体（水晶）** 上极易残留背景溢色/灰白 Halo 边缘，或失去环境反射参考导致折射体烤成灰块（正对应 [couture_optics.py](../python/synapse/metrics/couture_optics.py#L110-L115) 惩罚项）。
* **对现有设计的直接冲击**：
  * [guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md#L107-L113) 模板 4（轨道 H1）一边要求头模保留为 `"flat neutral #808080 mannequin guide"`，一边要求 `"keeping the hair silhouette crisp on a pure transparent alpha background"`——半透明发丝边缘极易把 `#808080` 灰底色吸进发丝 RGB 通道，污染后续 `HairGroomPack` Gabor 方向场与发片 Alpha 贴图。
  * [web_data_ingest.py](../python/synapse/bench/web_data_ingest.py#L134-L194) 的 `detect_fake_alpha_checkerboard()` 仅拦截假棋盘格与全 255 假透明，未检查半透明过渡环（`1 <= alpha <= 240`）RGB 溢色与全透明区（`alpha == 0`）垃圾色值。
* **纠偏方案**：
  1. 轨道 H1 与高定透明件优先采用 **Layer Decomposition (`background="AUTO"`)**（分离 `Layer 0: #808080 guide/背景` 与 `Layer 1: 独立发丝/透明主体`）或 **中性纯黑/纯灰棚底 + 下游去色溢** 对照验证，Prompt 明确加入 `"clean edge-inpainting underneath occluded regions, zero background color bleed"`。
  2. 在 `web_data_ingest.py` 增加纯 NumPy **Alpha Halo 边缘溢色指标**（区分“干净基准拦截”与“用于 `S2_cutout_alpha_halo` 评测的带瑕疵对照样本”）。

### 2.4 `NB3-FIX-04`: 参数禁用红线与 `thinking_level` × 皮肤微结构权衡

* **官方 API 边界 & 社区反馈**：
  1. `gemini-nano-banana-3` **禁用 `temperature`、`top_p`、`top_k`、`seed`**（直接 `HTTP 400 INVALID_ARGUMENT`）；`task: "UPSCALE"` **禁带 `prompt` / `aspect_ratio`** 且不支持 `1K→8K` 一步跳级。
  2. 社区普遍反馈 NB3 容易出现 **“塑料/蜡像光滑感（plastic sheen）”** 质感回归；过度拉高 `thinking_level="high"` 有时反而加深风格化平滑。
* **对现有设计的冲击**：两份手册目前均将 `Thinking Level` 统一锁死为 `High`；对于 **`SYN-RFC-0079` 双姿态皮肤微褶皱板**（[出图 SOP §7](guide-nano-banana3-blueprint-assembly-sop.md#L285-L300)，依赖 `50–200 µm` 毛孔与皮纹而非几何网格）以及 **`GenTex-Bench` 4K 微细节**，盲目全开 `high` 且缺少显式反磨皮摄影介质约束，容易直接触发 `plastic_wax_skin` 与 `NEG-SW04` 角差不足。
* **纠偏方案**：
  1. 分场景设置 `thinking_level`：**正交消隐线框 / Contact Sheet 切片 / 4 色布线 / 图层拆解使用 `high`**（强依赖空间与结构推理）；**皮肤微毛孔与织物微距质感板对比验证 `medium` vs `high`**，并在 SOP §7 显式追加 `"raw unretouched macro dermatological photography, crisp 50-200um dermal ridges and open pores, cross-polarized matte skin, zero beauty smoothing, zero waxy specular sheen"`。
  2. 在未来 `provider_router.py` NB3 Adapter 中硬性剥离采样参数，并为 4K/8K 请求配备 `Retry-After` 指数退避与 `client_business_id` 幂等键。

---

## §3 外部高价值实践调研与吸纳评估矩阵（Adoptable Practices）

| 编号 | 外部实践想法 | 对照仓库痛点（覆盖 RFC 0076–0080） | 建议落点 | 优先级 |
|---|---|---|---| :---: |
| **`NB3-OPT-01`** | **Reset Context 单轮锚定（≤14 图）+ 4K `2×2` Grid 单次成图再切分** | 消除“连续生成多视图/多光影”与“双姿态分开生成 (`neutral`→`flexed`)”带来的多轮色偏与比例漂移（`NEG-BP01 <= 8%`、`NEG-SW03 <= 8%`） | 更新两份手册 SOP；可选新增纯 NumPy `2×2` 网格裁剪器 | **P0** |
| **`NB3-OPT-02`** | **利用 `14` 参考槽传入程序化空白 `#CCCCCC` + `#E8E8E8` 准星底板模板** | 实测 `BP01` 靠文本让 NB3 自己画 `4×4` 网格线极易导致 4 行系统错位；直接把脚本生成的精确像素网格作为 `Ref 3` 结构底板更可靠 | [blueprint](guide-nano-banana3-blueprint-assembly-sop.md) §1/§3 & `nano_banana3_prompts_v1.yaml` | **P0** |
| **`NB3-OPT-03`** | **Visual Markup（红框圈格）+ 2K 局部 Hard-Mask 单格重绘回贴** | 当前 `SYN-RFC-0077` Step 3b `NEEDS_REGEN` 一旦第 `(r, c)` 格超漂移阈值需重绘整张 4K 网格；单格局改回贴可显著降低试错成本 | [guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md#L281) & [Eval 手册品类 5](guide-nano-banana3-web-eval-data-and-plan.md#L175-L185) | **P1** |
| **`NB3-OPT-04`** | **50% 环形偏移（`np.roll`）中心十字修补 + 四边无缝连续性纯 NumPy 门禁** | 文本 `"100% seamless tileable"` 仍常留接缝亮度阶跃；[web_data_ingest.py](../python/synapse/bench/web_data_ingest.py) 对 `tileable_pbr_4k` 零接缝检验 | [web_data_ingest.py](../python/synapse/bench/web_data_ingest.py) + [aces_color.py](../python/synapse/style/aces_color.py) | **P1** |
| **`NB3-OPT-05`** | **2K Dense Visual Perception（Metric Depth / OpenGL 法线 / 分割）交叉对标** | `SYN-RFC-0077/0078` 仅凭 2D 线框与切片对非垂直凹面/斜坡几何有歧义；`GenTex`/`Couture` 缺与 FGPP 法线/深度真值交叉对照（严格锁 `<= 2K` 防抗锯齿破坏色键） | `GenTex-Bench` / `WGP-Geo` / `Blueprint` 扩展探针 | **P2** |
| **`NB3-OPT-06`** | **JSON 结构化 Prompt + 末尾 `Keep Clause` & `task: "SVG_LAYERING"`** | 便于按 `Fitzpatrick I–VI`（`SYN-RFC-0072/0079`）与 `BP01..10` 参数化批量生成稳定 Prompt；`SVG_LAYERING` 可赋能 `ApparelPack` 蕾丝/刺绣矢量贴花 | Prompt 生成模板 & `CoutureHeroSynth` S1/S3 | **P1 / P2** |
| **`NB3-OPT-07`** | **PNG `tEXt`/`iTXt`/C2PA 块零依赖溯源审计 + Web vs 商业 API 双轨隔离** | [io/png.py](../python/synapse/io/png.py) 跳过非 `IHDR/IDAT` 块丢弃了 SynthID/C2PA 线索；[provider_router.py](../python/synapse/orchestration/provider_router.py) 尚缺 `gemini-nano-banana-3` 商业推理侧车契约 | [io/png.py](../python/synapse/io/png.py) + [provider_router.py](../python/synapse/orchestration/provider_router.py) | **P1 / P2** |

### 关键实践展开说明

#### 1. `NB3-OPT-01` & `NB3-OPT-02`：从“文本约束对齐”升级到“硬模板锚定 + Reset Context”
* **Blueprint Contact Sheet 模板锚定**：不再仅靠 Prompt 文字描述 `"4px #CCCCCC gray grid dividers and 1px #E8E8E8 crosshair"`，而是用 Python（基于 [io/png.py](../python/synapse/io/png.py) `encode_png_stdlib`）生成一张 **像素绝对精确的 4K 空白 `4×4` / `8×8` `#CCCCCC` 校准框 + `#E8E8E8` 准星底板图**，作为 `Ref 3` 连同 `ortho_front` (`Ref 1`)、`ortho_side` (`Ref 2`) 一起送入 NB3（NB3 支持 **最多 14 张参考图**），显著压低 [SYN-RFC-0077 交付文档](SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md#L152) 中实测遇到的 4 行错位风险。
* **Reset Context 与 `2×2` 双姿态同屏**：
  - 所有正交副视图（`side` / `back` / `top`）与多光照变体（`light_left` / `light_right`），**必须每次新开无历史会话（Reset Context）** 并同时锚定 `Ref 1`（外加 `#808080` 灰卡/色板 Swatch），禁止多轮会话累加漂移。
  - 对于 `SYN-RFC-0079` 双姿态微褶皱板（`neutral` vs `flexed`），优先采用 **4K `2×2` 网格单次同屏生成**（例如左上 `dorsal_neutral`、右上 `dorsal_fist`、左下 `palmar_neutral`、右下 `palmar_cupped`），让伸直与弯曲两态共享同一次光照与肤色潜空间，从源头满足 `NEG-SW03`（亮度偏差 `<= 8%`）与 `NEG-SW05`（Fitzpatrick I–VI 一致性），切格后每格天然为 **`2048×2048` (2K)** 再按需 `task: "UPSCALE"` 升 4K。

#### 2. `NB3-OPT-04`：50% 环形偏移闭环 + 无缝度纯 NumPy 校验
```mermaid
flowchart LR
    RAW["NB3 生成 2K/4K 平面材质"] --> ROLL["Python np.roll 平移 (H/2, W/2)\n四边外接缝移至画布中央十字"]
    ROLL --> MASK["生成窄十字二值 MASK\n(<=2K 送 Hard-Mask 缝合)"]
    MASK --> UNROLL["反向平移恢复 + check_tileable_seam_continuity\n校验上下/左右边缘 LAB ΔE00 与四角暗角"]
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
* **`gemini-nano-banana-3`（未来 `ProviderRouter` `cloud_http` 商业推理适配器）**：登记于 [provider_router.py](../python/synapse/orchestration/provider_router.py#L56-L105) `CLOUD_CLOSED_PROVIDERS`（`gpu_slots_allocated = 0`），**仅用于受控推理增强**（[DESIGN_3D_MODELING_PIPELINE_PANORAMA.md](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md#L178-L182) S1 扩视、S4 2K 盲区 Inpaint + 4K 高频 `micro_normal` 残差），严禁用于跨模型蒸馏，并由适配器层统一强制执行：剥离 `seed`/`temperature`、Hard-Mask 上限 2K 校验、`Layer Decomp` 自动锁 `background=AUTO`、`Retry-After` 退避。

---

## §4 分波次采纳实施蓝图（P0 → P2）

| 波次 | 预计规模 | 涉及文件 | 验收标准（`ubuntu24` 闭环） |
|---|---|---|---|
| **Wave P0**（文档与 Prompt SOP 纠偏） | ~180 行文档与题库修订 | • [guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md)<br/>• [guide-nano-banana3-blueprint-assembly-sop.md](guide-nano-banana3-blueprint-assembly-sop.md)<br/>• [nano_banana3_prompts_v1.yaml](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml)<br/>• [DESIGN_3D_MODELING_PIPELINE_PANORAMA.md](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md) | 纠正 Hard-Mask 2K 上限与外圈恒等假设、补充 Layer Decomp 互斥约束、区分 `thinking_level` (`high` vs `medium`)、补齐 `Reset Context` / `2×2 Grid` / 结构底板与反塑料质感词；`check_doc_links.py` 0 断链 |
| **Wave P1**（入库与蓝图校验加固） | ~320 行代码 & 单测 | • [web_data_ingest.py](../python/synapse/bench/web_data_ingest.py) · [io/png.py](../python/synapse/io/png.py)<br/>• [blueprint/_vision.py](../python/synapse/recon/blueprint/_vision.py) · [blueprint/ingest.py](../python/synapse/recon/blueprint/ingest.py)<br/>• [jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py)<br/>• [test_web_data_ingest.py](../tests/test_web_data_ingest.py) · [test_gentex_and_jev_face_bridge.py](../tests/test_gentex_and_jev_face_bridge.py)<br/>• 辅助生成器：生成空白 `#CCCCCC` + `#E8E8E8` 准星底板、`2×2` 网格裁剪 & `50% Roll` 十字缝合掩码 | 1. 补齐 `guides` 与 `ortho_envelopes` 对齐校验、Alpha Halo 溢色指标、`tileable_pbr_4k` 接缝检验、PNG 辅助块软审计及 `jev` 外圈重锚；<br/>2. `just py-lint`、`mypy --strict`、`import_dag_guard.py --check` 与全回归绿灯 |
| **Wave P2**（实样注入与 Adapter 接入） | 随试产实样补齐 & 独立 Adapter PR | • `BP01..10` 蓝图试产入库（[blueprint_bench/manifest_v1.json](../benchmarks/blueprint_bench/manifest_v1.json)）与 `batch_nb3_pilot_v1` 补齐（[baseline_face_v1.json](../benchmarks/jev_eval_bench/baseline_face_v1.json)）<br/>• [provider_router.py](../python/synapse/orchestration/provider_router.py) 新增 `gemini-nano-banana-3` | 1. 真实非 Mock 跨族校准基线落盘；<br/>2. 商业 API Adapter 通过参数消毒、`Retry-After` 退避与 `NEG-EV01/03`/`NEG-BP03` 防火墙单测 |

---

## §5 待外部机器 / Reviewer 审查拍板的开放议题与核验清单 (`RQ-01 ~ RQ-06`)

请协助审查的机器或工程师逐项核验并给出 `Accept / Revise / Reject` 意见：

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

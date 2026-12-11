---
type: Guide
title: "Nano Banana 3 多视角线框、4K Contact Sheet 切片与分件组装出图手册"
description: "指导如何在 Google AI Studio / Gemini Web (Nano Banana 3) 制作可直接导入 synapse 与 asset-forge 的标准 3D 线框蓝图包：涵盖工作台基线配置、正交消隐线框、4K 4x4/8x8 Contact Sheet 切片网格、手部三轴高精切片、4 色语义布线提示、独立头发双轨出图与 assembly_blueprint.v1.json 落盘模板。"
tags: [synapse, guide, nano_banana_3, blueprint, wireframe, slice_sdf, contact_sheet, assembly, hair_groom, asset_forge]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-11"
stale_after: "2027-12-11T00:00:00Z"
related_repos: [synapse, forgekit, asset-forge, aether]
sources:
  - resource: "SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
    title: "SYN-RFC-0077: BlueprintAssembly-v1 架构规范"
  - resource: "PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
    title: "PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY: 5-Phase 14-PR 实施计划"
  - resource: "guide-nano-banana3-web-eval-data-and-plan.md"
    title: "Nano Banana 3 网页版评估数据制造手册"
  - resource: "review-nano-banana3-practices-and-adoption.md"
    title: "Nano Banana 3 网络实践调研、现有设计穿透审查与吸纳采纳方案"
---
# Nano Banana 3 多视角线框、4K Contact Sheet 切片与分件组装出图手册

> **配套规范**：本手册为 [SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) 与 [PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md](PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) 的一线出图操作指南。按本文规范产出的图包可直接进入 `synapse` 自动切格、外包络去抖、**512 层 SDF 切片生长**以及 `asset-forge` 多部件组装工作台。

---

## §1 工作台强制基线设置（防脏数据退码 `10`）

| 参数 | 强制推荐设定 | 工程原因 |
| :--- | :--- | :--- |
| **输出格式** | 强制 **`image/png`（无损 PNG）** | 杜绝 JPEG 块效应污染线框细边与色槽像素 |
| **分辨率档位** | 正交视图 **`2K`**；Contact Sheet 切片网格与高密布线图强制 **`4K (4096×4096)`** | 4K `4×4` 每格达 `1024px`，`8×8` 每格达 `512px`，满足 512 层插值精度 |
| **画幅比例** | 统一 **`1:1`** | 与正交外包络标定及 Contact Sheet 均分方格对齐 |
| **Thinking Level** | 正交消隐线框、Contact Sheet、4 色布线与图层拆解设为 **`"high"`**；**§7 双姿态皮肤微褶皱板对比验证 `"medium"` vs `"high"`**（**严禁传 `"low"`**，返回 `HTTP 400`） | 空间/结构推理依赖 `"high"`；微距皮肤毛孔盲目开 `"high"` 易诱发塑料/蜡像平滑（`NB3-FIX-04`） |
| **上下文隔离（Reset Context）** | **每生成一张副视图（`side`/`back`/`top`）必须新开无历史会话（Reset Context）**并重新挂载 `Ref 1` | 杜绝多轮连续对话累积高度/比例漂移（`NEG-BP01 <= 8%`，`NB3-OPT-01`） |
| **结构底板模板（`Ref 3`）** | 充分利用 NB3 **14 张参考槽位**，生成 4K Contact Sheet 时直接上传**程序生成的空白 4K `4×4`/`8×8` `#CCCCCC` 校准框 + `#E8E8E8` 准星底板 PNG** 作为 `Ref 3` | 比纯文本描述网格线更可靠，从源头压低 Contact Sheet 整行错位风险（`NB3-OPT-02`） |
| **出图顺序** | **先出宏观全身参考 → 再拆件出单部件基准正交图（每视图 Reset Context）→ 锁 `Ref 1`+`Ref 2`+空白网格底板 `Ref 3` 出 4K Contact Sheet 与 4 色布线图** | 用硬参考与空白结构底板双锁外轮廓与比例，降低返工率 |

> [!CAUTION]
> **切勿逐张单出 512 张切片**：2D 生图模型在 512 次独立生成中会产生严重 Z 轴抖动。请按 §3 用 **1–3 张 4K Contact Sheet（16–64 个关键层）** 一次生成，由 `synapse` 结合正交外包络去抖并平滑插值生成 **512 层连续生长体素**。

---

## §2 人体/角色推荐分件策略（避免手指粘连与实心头盔）

对于角色资产，强烈建议拆为 **5 个独立生图部件 + 2 个自动镜像部件**（右臂与右手无需生图，由 `MirrorSocketClone` 确定性镜像生成）：

1. **`torso_base`（躯干+下肢，或躯干与单腿再拆）**：沿 `Y` 轴 1 张 `4×4` 4K Contact Sheet；在颈口、左肩口、右肩口留清晰平齐接口断口线。
2. **`head_main`（独立头部含颈根）**：独立 `1:1` 放大画幅（约 `0.26 m`），沿 `Y` 轴 `4×4`（或三轴）4K Contact Sheet，512 层精度达 `0.51 mm`。
3. **`arm_l`（独立左臂：肩→腕）**：**A-Pose 水平伸直或垂直摆正，沿臂骨主轴切片**（1 张 `4×4` 4K Contact Sheet），截断面天然近似椭圆，极适合 `QuadLoft` 原生四边面扫掠。
4. **`hand_l`（独立左手：腕→五指尖）**：独立 `0.20 m` 微距画幅，强烈推荐出 **X / Y / Z 三轴各 1 张 `4×4` 4K Contact Sheet**（512 层精度 `0.39 mm`），五指自然张开留清晰白隙。
5. **`hair_main`（独立头发，严禁与头模实心融合）**：固定灰白无发头模（Head Proxy）作为 `Ref 1`，按需求选择 **写实发丝/发片轨** 或 **风格化分块发簇轨** 单独出图。

---

## §3 标准 Prompt 模板库（可直接复制到 Nano Banana 3 Web）

### 模板 1：单部件正交消隐线框基准图（先生成 `front`，再**每次 Reset Context** 锁 `Ref 1` 生成 `side` / `back` / `top`）

* **正视图（`ortho_front.png`，2K, 1:1）**：
  ```text
  Strict orthographic technical CAD wireframe elevation (front view) of [a stylized athletic human torso from hip to neck base / a left human hand with five slightly spread fingers / a stylized human head with neutral expression].
  CRITICAL visual rules:
  - Hidden-line removal ENABLED: solid opaque matte white surface occlusion so NO back-facing see-through wireframe lines are visible.
  - Clean quad-dominant topology wireframe drawn in crisp #000000 black lines on a pure #FFFFFF white background, zero shading, zero drop shadows, zero perspective distortion.
  - Surrounded by a thin 2px #CCCCCC light-gray square alignment frame with exactly 10% empty margin on all four sides.
  - Mark open assembly connection boundary rings (such as neck base / shoulder socket / wrist cross-section) cleanly in flat solid cut planes.
  2K lossless PNG, 1:1 square aspect ratio.
  ```
* **侧/背/顶视图（**新开无历史会话 Reset Context**，上传 `ortho_front.png` 作为 `Ref 1`）**：
  ```text
  Using [Ref 1] as the exact 3D proportion, silhouette height, and wireframe density anchor:
  Render the exact same [object/part] in strict orthographic [90-degree left side / 180-degree back / 90-degree top-down] wireframe elevation.
  Keep the exact same top-to-bottom bounding height and horizontal feature alignments matching [Ref 1], inside the identical 2px #CCCCCC square alignment frame with 10% margin.
  Hidden-line removal enabled (NO see-through back lines), crisp #000000 lines on pure #FFFFFF background, zero perspective, zero shading, 2K lossless PNG, 1:1.
  Keep alignment frame dimensions, vertical silhouette height, and line weight strictly identical to [Ref 1].
  ```

### 模板 2：4K `4×4` Contact Sheet 连续关键切片图（1 张图出 16 层高连贯切片）

* **适用**：躯干（`Y` 轴）、手臂（沿臂骨轴）、头部（`Y` 轴）及手部三轴（分别将 `[slice axis]` 设为 `bottom-to-top Y axis` / `wrist-to-fingertip length axis` / `palm-to-back thickness Z axis` / `thumb-to-pinky width X axis`）。
* **上传 `ortho_front.png`（`Ref 1`）、`ortho_side.png`（`Ref 2`）以及程序生成的空白 4K `4×4` `#CCCCCC`+`#E8E8E8` 准星底板 PNG（`Ref 3`，推荐 `NB3-OPT-02`）**，输出设为 **4K, 1:1**：
  ```text
  Based strictly on the 3D geometry defined by [Ref 1] (front orthographic view) and [Ref 2] (side orthographic view), and filling strictly inside the exact cell borders and #E8E8E8 center crosshairs of the blank template grid [Ref 3]:
  Generate a strict 4x4 uniform contact sheet grid (16 equal square cells separated by crisp 4px #CCCCCC gray grid dividers, NO text labels or numbers overlapping the shapes) showing 16 evenly spaced 2D orthographic cross-section slices along the [bottom-to-top Y axis / wrist-to-fingertip axis / palm-to-back Z axis], ordered sequentially from cell #1 (top-left, start t=0.03) across each row to cell #16 (bottom-right, end t=0.97).
  Inside EVERY cell:
  - Identical scale and centered coordinate origin matching [Ref 1] and [Ref 2] bounding envelope, anchored on the faint 1px #E8E8E8 crosshair center of [Ref 3].
  - Pure #404040 flat neutral gray solid fill for interior solid material.
  - Crisp #000000 black outer and inner boundary contour lines.
  - Pure #FFFFFF white for exterior empty space, hollow cavities, and gaps between fingers (keep all five finger cross-sections clearly separated with crisp white gaps).
  - Smooth, physically continuous shape progression between adjacent cells. Zero perspective, zero shading gradients, lossless 4K PNG, 1:1.
  ```

> [!TIP]
> 1. **高密切片**：若需要更密集的局部变化（如复杂机械件或面部五官区），可将上述 `4x4 (16 equal square cells)` 改为 **`8x8 (64 equal square cells)`**（4K 下每格仍为 `512×512`，配对应 `8×8` 空白模板 `Ref 3`）。
> 2. **单格返修（`NB3-OPT-03`）**：若 Step 3b 审校仅发现单个格子 `(r, c)` 错位或粘连，**无需推翻重画整张 4K 图**——可从 4K Contact Sheet 截取包含错位格的 **`2×2` 邻域（`2048×2048`，2K）**，用二值 PNG Mask 仅将错位格标白（其余 3 个相邻合格格涂黑作为尺度/连续性硬锚点）送 NB3 `v1beta` Hard-Mask 局部重绘，或在 Web 端用红框 Visual Markup 标出该格返修后再精确回贴。

### 模板 3：4 色语义布线提示图（基于正交轮廓校准对齐，严禁盲信“100% 比特像素锁定”）

* **上传 `ortho_front.png`（`Ref 1`）**，输出设为 **2K/4K, 1:1**（`thinking_level="high"`）：
  ```text
  Using [Ref 1] as the strict silhouette and orthographic camera anchor (preserve the exact #CCCCCC frame, silhouette scale, and center position without shifting or zooming):
  Draw clean quad-dominant retopology edge flow guide lines ONLY using this strict 4-color legend on a pure #FFFFFF white background (hidden-line removal enabled, NO shading, NO glow, NO anti-aliased color gradients):
  - Pure #FF0000 RED: hard creases, sharp bevel edges, part boundaries, and open assembly interface rings (wrist/shoulder/neck cut rims).
  - Pure #0066FF BLUE: primary anatomical deformation edge loops (knuckle rings, elbow/shoulder loops, eye/mouth loops, collar/waist rings).
  - Pure #00B84C GREEN: symmetry centerlines and recommended UV seam cut paths.
  - Thin #000000 BLACK: outer silhouette and secondary regular quad grid lines.
  Keep the #CCCCCC alignment frame and outer silhouette bounding box strictly identical to [Ref 1]. Lossless PNG, 1:1.
  ```

> [!NOTE]
> **防居中漂移契约（`NB3-FIX-01` / `RQ-02`）**：图生图不保证 100% 比特级像素对齐，NB3 输出布线图偶发 `1–3%` 轻微居中偏移。下游 `blueprint/ingest.py` 按 `ortho_envelopes[view_id]` 校验 `guides` 外接框漂移（硬门禁 **`<= 0.05`**，超限退码 `10`），在阈值内执行确定性仿射对齐后再送入 `guide_project.py` 做 3D Raycast 投影。

### 模板 4：独立头发生成（双轨任选其一，严禁与头模实心合并）

* **轨道 H1 — 写实发丝/发片（服务 `HairGroomPack` `strand_curves` / `hair_cards`）**：
  上传无发头模正面/侧面代理渲染图（`Ref 1`）。**优先采用 `v1beta` Layer Decomposition（`response_format.background` 留空或 `"auto"`，严禁设为 `"transparent"`，匹配源 `aspect_ratio`，`thinking_level="high"`）**，拆出不透明底板 `Layer 0`（`#808080` 灰头模/背景）与独立透明发丝 `Layer 1`（RGBA PNG），从源头根除 `#808080` 灰底色渗入半透明发丝的 Alpha Halo 污染（`NB3-FIX-02` / `NB3-FIX-03`）：
  ```text
  Using [Ref 1] strictly as the head/scalp shape and orthographic camera anchor (do not re-center, zoom, or crop):
  Decompose into 2 registered full-canvas lossless PNG layers:
  - Layer 0 (opaque background/guide): neutral flat #808080 mannequin head proxy and uniform neutral studio backdrop matching [Ref 1].
  - Layer 1 (transparent RGBA foreground): ONLY the standalone hairstyle ([layered shoulder-length wavy dark hair with natural side part]) fitted naturally onto the scalp contour of [Ref 1], rendered with crisp strand flow directionality and fine wispy hair-card layering under flat shadowless 5500K diffuse lighting, with clean edge-inpainting underneath occluded regions, zero #808080 background color bleed, zero white outline, zero outer glow, and zero drop shadow.
  2K lossless PNG, 1:1.
  ```
  > [!TIP]
  > 若 Web UI 暂不支持多图层导出，请改用**纯黑或中性灰统一棚底（无透明要求）+ 下游去色溢抠像**，或使用透明模式并在入库时检查半透明过渡环（`16 <= alpha <= 240`）溢色指标（严禁在同一 Prompt 里既保留 `#808080` 头模又强索直出透明 Alpha）。
* **轨道 H2 — 风格化分块发簇（手办/二次元块状头发，可切片生长或拆块组装）**：
  将发型拆为“基础发帽 + 前刘海 + 左/右侧发束 + 后发簇”分别按模板 1 + 模板 2 出正交线框与 `4×4` 切片图，装配时经 `ScalpSurfaceAttach` 挂接至 `WearableSlot.HairScalp`。

---

## §4 落盘目录与 `assembly_blueprint.v1.json` 示例模板

将导出的无损 PNG 放入本地暂存目录 `data/blueprints_staging/<asset_id>/`（不入 Git，由 `asset-forge` 导入或 `synapse recon blueprint validate` 体检）：

```text
data/blueprints_staging/pilot_human_v1/
├── assembly_blueprint.v1.json
├── macro_ref/
│   ├── full_front.png
│   └── full_side.png
└── parts/
    ├── torso_base/
    │   ├── part_manifest.v1.json
    │   ├── ortho_front.png
    │   ├── ortho_side.png
    │   ├── ortho_back.png
    │   ├── slices_y_4x4_4k.png
    │   └── guides_front.png
    ├── head_main/ ...
    ├── arm_l/ ...
    ├── hand_l/
    │   ├── part_manifest.v1.json
    │   ├── ortho_dorsal.png
    │   ├── ortho_palmar.png
    │   ├── ortho_side.png
    │   ├── slices_x_4x4_4k.png
    │   ├── slices_y_4x4_4k.png
    │   ├── slices_z_4x4_4k.png
    │   └── guides_dorsal.png
    └── hair_main/ ...
```

### `assembly_blueprint.v1.json` 最小示例

```json
{
  "schema_version": "assembly_blueprint.v1",
  "assembly_id": "pilot_human_v1",
  "provenance": {
    "source": "nano_banana_3_web",
    "training_allowed": false,
    "commercial_eval_allowed": true
  },
  "parts": [
    {
      "part_id": "torso_base",
      "manifest_relpath": "parts/torso_base/part_manifest.v1.json",
      "domain_category": "body_skin",
      "growth_engine": "slice_sdf_512",
      "wearable_slot": "BodySkin",
      "metric_bbox_m": [0.46, 0.80, 0.28]
    },
    {
      "part_id": "head_main",
      "manifest_relpath": "parts/head_main/part_manifest.v1.json",
      "domain_category": "head_detail",
      "growth_engine": "slice_triplanar_512",
      "wearable_slot": "BodySkin",
      "metric_bbox_m": [0.18, 0.26, 0.22]
    },
    {
      "part_id": "arm_l",
      "manifest_relpath": "parts/arm_l/part_manifest.v1.json",
      "domain_category": "limb_organic",
      "growth_engine": "quad_loft",
      "wearable_slot": "BodySkin",
      "metric_bbox_m": [0.65, 0.12, 0.12]
    },
    {
      "part_id": "hand_l",
      "manifest_relpath": "parts/hand_l/part_manifest.v1.json",
      "domain_category": "hand_detail",
      "growth_engine": "slice_triplanar_512",
      "wearable_slot": "BodySkin",
      "metric_bbox_m": [0.10, 0.20, 0.04]
    },
    {
      "part_id": "arm_r",
      "growth_engine": "mirror_clone",
      "mirror_source_part_id": "arm_l",
      "mirror_axis": "X",
      "wearable_slot": "BodySkin"
    },
    {
      "part_id": "hand_r",
      "growth_engine": "mirror_clone",
      "mirror_source_part_id": "hand_l",
      "mirror_axis": "X",
      "wearable_slot": "BodySkin"
    },
    {
      "part_id": "hair_main",
      "manifest_relpath": "parts/hair_main/part_manifest.v1.json",
      "domain_category": "hair_groom",
      "growth_engine": "hair_groom_pack",
      "wearable_slot": "HairScalp",
      "metric_bbox_m": [0.24, 0.34, 0.26]
    }
  ],
  "connections": [
    {
      "connector_id": "conn_neck",
      "parent_part_id": "torso_base",
      "parent_socket": "socket_neck_top",
      "child_part_id": "head_main",
      "child_socket": "socket_head_base",
      "mode": "seam_loop_bridge",
      "ring_vertex_count": 24,
      "blend_radius_mm": 10.0
    },
    {
      "connector_id": "conn_shoulder_l",
      "parent_part_id": "torso_base",
      "parent_socket": "socket_shoulder_l",
      "child_part_id": "arm_l",
      "child_socket": "socket_arm_l_root",
      "mode": "seam_loop_bridge",
      "ring_vertex_count": 24,
      "blend_radius_mm": 15.0
    },
    {
      "connector_id": "conn_wrist_l",
      "parent_part_id": "arm_l",
      "parent_socket": "socket_wrist_l",
      "child_part_id": "hand_l",
      "child_socket": "socket_hand_l_root",
      "mode": "sdf_smooth_union",
      "ring_vertex_count": 16,
      "blend_radius_mm": 6.0
    },
    {
      "connector_id": "conn_hair_scalp",
      "parent_part_id": "head_main",
      "parent_socket": "socket_scalp_crown",
      "child_part_id": "hair_main",
      "child_socket": "socket_hair_root",
      "mode": "scalp_surface_attach",
      "blend_radius_mm": 0.0
    }
  ]
}
```

---

## §5 快速自查清单（导入 `asset-forge` / `synapse` 前必核）

- [ ] 全部图片为真无损 `.png`（非 `.jpg` 改后缀），正交图 `>= 2K`，Contact Sheet 强制 `4K`；
- [ ] 正交视图已开启消隐（无背面透视线）且带一致的 `#CCCCCC` 细灰外框；
- [ ] 4K Contact Sheet 网格线清晰完整、格内无遮挡主体的文字标号、手部五指间保留清晰 `#FFFFFF` 白隙；
- [ ] 语义布线图严格仅用 `#FF0000` / `#0066FF` / `#00B84C` / `#000000` 四色且与正交轮廓像素对齐；
- [ ] 头发作为独立 `WearableSlot.HairScalp` 部件存放，未与头模实心合并；
- [ ] 清单中显式标注 `"training_allowed": false`（严守 `NEG-BP03` 反蒸馏合规红线）。

---

## §6 测试集合三步构建与人工核查入库流程 (`BlueprintBench-v1`)

如需将生成的蓝图与 3D 产出正式沉淀为回归测试集合（详见 [BlueprintBench-v1 README](../benchmarks/blueprint_bench/README.md)），严格按以下三步执行：

1. **Step 1（按标准题库出图）**：直接从 [nano_banana3_prompts_v1.yaml](../benchmarks/blueprint_bench/nano_banana3_prompts_v1.yaml) 选取 `BP01..BP10` 槽位（推荐先出 `BP01` 内腔杯、`BP05` 五指左手、`BP09` 完整人体分件组装 3 个代表案例），在 Nano Banana 3 生成全套 2K/4K 无损 PNG，按槽位名落盘到 `data/blueprints_staging/<slot_id>/`。
2. **Step 2（自动生模与生成核查看板）**：待 `PR-BP01..06` 与 `PR-BP13A` 落地后，执行 `synapse recon blueprint curate build-review data/blueprints_staging/<slot_id>`（或在 `asset-forge` 蓝图工作台一键运行），自动完成 512 层生长/组装并输出 `.glb` 与零 CDN 交互式人工核查 HTML 看板。
3. **Step 3（人工 6 项 Rubric 核查与签收锁死）**：在审核看板或 `asset-forge` 视口逐项核验 `R1..R6`（源图规范、剪影比例、内腔/五指分离、表面无 Z 轴阶梯、布线与接口焊缝、头发零穿模）；全部通过后执行 `synapse recon blueprint curate approve` 锁定 `SHA256` 与 `SimHash64` 写入 [manifest_v1.json](../benchmarks/blueprint_bench/manifest_v1.json) 并将大图/模型归档至 `Tier-Drive`（未达标样本标记 `needs_regen` 调整 Prompt 后重跑，严守 `NEG-BP09`）。

---

## §7 双姿态皮肤微褶皱与手部关节折痕特写板出图规范 (`SYN-RFC-0079`)

对于手部（`MCP / PIP / DIP` 指节与掌纹）及全身皮肤关节资产，**严禁**提高切片数硬雕 50–200 µm 毛孔，而是按 [SYN-RFC-0079](SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md) 额外产出一组 **2K/4K 双姿态微距特写板（Dual-Pose Macro Plates）**：

1. **成图模式优选（`NB3-OPT-01` / `RQ-04` 双模式）**：
   - **默认推荐（4K `2×2` 同屏单次生成）**：将 `dorsal_neutral`（左上）、`dorsal_fist`（右上）、`palmar_neutral`（左下）、`palmar_cupped`（右下）排入 **单张 `4K (4096×4096)` `2×2` 网格** 一次生成，让伸直与弯曲两态共享同一次光照与肤色潜空间，天然锁死 `NEG-SW03`（左右亮度偏差 `<= 8%`）与 `NEG-SW05`（Fitzpatrick `I–VI` 肤色一致）；切格后每格为 **`2048×2048` (2K)**，必要时对单格调用 `generation_config.image_config={"task": "upscale"}`（纯图像、无 `prompt`、无 `aspect_ratio`）升 4K。
   - **原生 4K 超微距备选**：当 50–100 µm 极微距测试需要原生 4K 时，可分图出 4K，但**每张姿态必须 Reset Context 新开无历史会话**并同时挂载 `Ref 1`（主体手部锚点）+ `#808080` 标准灰卡色板。
2. **打光与反塑料平滑铁律（防 `NEG-SW03` / `NEG-SW04` / `NB3-FIX-04`）**：
   - `thinking_level` **务必对比 `"medium"` vs `"high"`**（严禁传 `"low"`），防止过度推理导致皮肤出现蜡像/磨皮平滑（`plastic_wax_skin`）与双态法线角差低于 `3.5°`；
   - 必须使用 **360° 交叉偏振柔光 + 反磨皮微距皮肤学介质词**（推荐 JSON 结构化 Prompt + 末尾 `keep_clause`，`NB3-OPT-06`）：
     ```json
     {
       "purpose": "Dual-pose macro dermatological reference for hand joint crease baking (SYN-RFC-0079)",
       "layout": "Strict 2x2 uniform 4K grid (4px #CCCCCC dividers, no text labels): top-left dorsal_neutral, top-right dorsal_fist, bottom-left palmar_neutral, bottom-right palmar_cupped",
       "subject_anchor": "Left human hand matching [Ref 1] exact finger proportions and Fitzpatrick tone ([I-VI / hex])",
       "lighting": "360-degree cross-polarized flat shadowless studio diffuse illumination (5500K), neutral #808080 backdrop, zero specular oil glare",
       "material_realism": "Raw unretouched macro dermatological photography (100mm macro lens), crisp 50-200um dermal ridges and open pores, deep MCP/PIP/DIP knuckle folds when flexed, cross-polarized matte skin, zero beauty smoothing, zero waxy plastic sheen",
       "keep_clause": "Keep background #808080 luminance, white balance, hand scale, and skin pigment strictly identical across all four cells."
     }
     ```
3. **成对双姿态要求（防 `NEG-SW04` 静态退化）**：
   - **Neutral（中立伸直态）**：`hand_dorsal_neutral_4k.png`（手背平展五指微张，清晰可见指节初始环纹与毛孔）与 `hand_palmar_neutral_4k.png`（掌心平展，生命线/智慧线/指腹细纹清晰）；
   - **Flexed（弯曲压缩/拉伸态）**：`hand_dorsal_fist_4k.png`（握拳状态：指背 MCP/PIP 皮肤绷紧展平、皮纹拉长）与 `hand_palmar_cupped_4k.png`（手掌半握弯曲：掌纹与指节内侧折痕深度压缩）。
4. **合规溯源锁（`NEG-SW06` / `NEG-BP03`）**：在 `part_manifest.v1.json` 的 `detail_reference` 中强制声明 `"source_kind": "nano_banana_3_detail_sheet"` 与 `"training_allowed": false`，并注明 `skin_fitzpatrick_type`（`I..VI`）。
5. **一键烘焙与校验**：
   ```bash
   synapse recon skin-detail bake --neutral-plate plates/hand_dorsal_neutral_4k.png \
     --flexed-plate plates/hand_dorsal_fist_4k.png --domain hand --side l \
     --displacement-max-mm 1.6 --output out/hand_skin_bank --json
   synapse recon skin-detail verify --bank out/hand_skin_bank/skin_wrinkle_bank.json --json
   ```


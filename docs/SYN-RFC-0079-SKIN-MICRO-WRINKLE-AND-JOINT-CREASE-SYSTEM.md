---
type: RFC
rfc_id: "SYN-RFC-0079"
rfc_status: Implemented
title: "SYN-RFC-0079: 皮肤微褶皱与手部/全身关节动态折痕系统规范 (SkinWrinkleSystem-v1)"
description: "定义面向写实数字人手部（MCP/PIP/DIP 指节与掌纹）及全身皮肤微褶皱的三层架构：L1 关节三环拓扑、L2 静态微距法线/置换/孔隙烘焙与 Nano Banana 3 双姿态细节入库、L3 骨骼转角与边缘应变驱动的双态（Stretch/Compress）实时褶皱混合与评测基准 SkinWrinkleBench-v1。"
tags: [synapse, rfc, skin_wrinkle, joint_crease, hand_anatomy, micro_displacement, normal_map, openpbr, material_ir, nano_banana_3, fulgur, aether, forgekit, asset_forge]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
related_repos: [aether, synapse, fulgur, forgekit, asset-forge]
sources:
  - "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
  - "SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md"
  - "SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md"
---

# SYN-RFC-0079: 皮肤微褶皱与手部/全身关节动态折痕系统规范 (SkinWrinkleSystem-v1)

- **RFC 编号**: `SYN-RFC-0079`
- **状态**: `Implemented`
- **作者**: Antigravity (`gemini4-neon`) / DervGen 3D Character & Rendering Team
- **创建日期**: 2026-12-11
- **适用范围**: `aether` (Layer 0 SSOT) · `synapse` (Layer 2.5 离线烘焙/双姿态入库/评测) · `fulgur` (Layer 1 实时着色/应变驱动) · `forgekit` & `asset-forge` (Layer 2.5/3 编辑器检视与 MCP)
- **前置依赖**: [SYN-RFC-0072 (人脸 PBR 贴图与 DynamicWrinkleBank)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [SYN-RFC-0077 (蓝图切片生长与关节布线引导)](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [SYN-RFC-0078 (WGP-Geo 确定性建模)](SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md)
- **关联实施计划**: [PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE.md](archive/plans/PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE.md)

---

## 1. 摘要 (Executive Summary)

[SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) 与 [SYN-RFC-0078](SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md) 已解决基于 2D 线框蓝图与 512 层切片的宏观轮廓重建、四色语义布线引导与多部件装配，但**厘米级宏观轮廓网格无法也不应承载亚毫米级皮肤毛孔、掌纹与手部指节（MCP / PIP / DIP）动态屈伸褶皱**。若仅依赖静态单一法线贴图，手部握拳时指背关节褶皱会“假死不变”、掌心折叠处缺乏挤压深纹；若盲目提高体素/切片分辨率硬雕微皱纹，则会导致网格面数爆炸且骨骼蒙皮畸变。

本 RFC 提出 **SkinWrinkleSystem-v1**，将人脸已有的 `DynamicWrinkleBank` 能力推广至**手部与全身皮肤**，确立跨 5 仓的**三层正交架构**：
1. **L1 宏观拓扑层（Mesh Topology）**：在关节弯曲区（手指 MCP/PIP/DIP、腕、肘、膝、颈）强制落地 **3-Loop 同心关节环线（`#0066FF` `deformation_loop`）** 与体积保持权重，保证屈伸时剪影光滑不塌陷；
2. **L2 静态微结构烘焙层（Static Micro-Skin）**：由 `synapse` 将高模/多视角或 **Nano Banana 3 双姿态特写参考板（伸直 + 握拳/弯曲）** 去光照并解算为 `base_normal`、`micro_pore_normal`（50–200 µm 皮纹）、线性 `displacement.exr`（16/32-bit 关节轮廓微置换）与 `cavity` 贴图；
3. **L3 动态双态应变驱动层（Dynamic Stretch/Compress Blending）**：在 `aether` 锁定 `SkinWrinkleBankIR` 与 `JointWrinkleBinding` SSOT，在 `fulgur` 运行时通过 **骨骼转角 + 逐顶点边长压缩应变（$\epsilon_i$） + `skin_slide_crease_pass.slang` 筋膜滑动** 实时驱动 **拉伸（Stretch，指背绷紧展平）** 与 **压缩（Compress，掌侧/弯折内侧深折痕）** 双态法线/孔隙/微置换混合，并在 `forgekit` / `asset-forge` 提供 `0–100%` 关节弯曲实时检视滑块与 Agent MCP 工具。

---

## 2. 现状审计与核心缺口 (As-Built Reality & Gap Analysis)

基于 `origin/main` 实仓代码盘点，DervGen 已具备相当比例的底层积木，但尚未在手部/全身皮肤褶皱链路上闭环：

| 仓库 | 现有真实资产 (`As-Built`) | 已具备能力 | 当前缺口 (`Gap`) |
|---|---|---|---|
| `aether` (L0) | `asset_ir/include/aether/asset_ir/material_ir.h` (`L289–403`)<br>`material_layers.h` (`L48–221`)<br>`muscle_tissue_ir.h` (`L324`) · `texture_ir.h` (`L273`) | `displacement_map`/`scale`/`bias`、`max_subdiv_level (0..6)`、单通道 `wrinkle_map` + `wrinkle_tension_weight`、多层混合与 `kHeight` 语义 | 缺少结构化 **`SkinWrinkleBankIR`**（双态 `stretch`/`compress` 贴图槽、分区掩码）与 **`JointWrinkleBinding`**（骨骼转角/边应变驱动契约） |
| `synapse` (L2.5) | `python/synapse/recon/face_tex/packager.py` (`DynamicWrinkleBank`)<br>`python/synapse/recon/face_tex/ingest.py` (`L683`)<br>`python/synapse/recon/blueprint/guide_project.py` | 人脸 `DynamicWrinkleBank`（`normal_deltas`/`cavity_deltas`/`arkit_bindings`）、微毛孔法线与 `displacement.exr`；蓝图 `#0066FF` `deformation_loop` 提取 | 仅覆盖人脸 ARKit52；无通用手部/全身 `synapse.recon.skin_detail` 烘焙管线；`part_manifest.v1` 无双姿态特写 `detail_reference` 字段；无手部/皮肤褶皱评测基准 |
| `fulgur` (L1) | `engine/shader/shaders/skin_slide_crease_pass.slang`<br>`morph_skinning_pass.slang` · `skinning.slang`<br>`tools/effect-showcase/effects_animation.cc` (`L905–966`) | `skin_slide_crease_pass.slang` 已计算 `[2, 8] mm` 筋膜切向滑移与 `creaseStrain`（`dstPhysioState.w`）；`computeWrinkleActivation` 支持人脸 `kBrow/kCrowsFeet/kMouth` | `skin_slide_crease_pass.slang` 的 `creaseStrain` 仅由切向接触滑移 `dragLen` 驱动，尚未接入**骨骼转角**与**逐顶点边长压缩应变 $\epsilon_i$**；着色器缺少手部/全身双态 `stretch`/`compress` RNM 法线与粗糙度抗锯齿混合 |
| `forgekit` / `asset-forge` | `packages/asset-ir/src/` · `asset-forge` Blueprint Studio & MCP | 支持 `BlueprintAssembly` / `WGP-Geo` 预览与 `@param` 调节 | 无 `SkinWrinkleBankIR` TS 镜像与校验；Studio 缺少手部/关节 `0–100%` 弯曲实时褶皱检视滑块；无皮肤褶皱烘焙/张力检视 MCP 工具 |

---

## 3. 三层工业架构与管线拓扑 (Three-Layer Architecture)

皮肤褶皱涉及跨越 **3 个数量级** 的空间尺度（厘米级关节屈伸 → 毫米级主折痕/掌纹 → 50–200 µm 微观皮纹与毛孔），必须严格解耦为三层处理，禁止越层硬编码：

```mermaid
flowchart LR
    subgraph L1["L1 宏观拓扑层 (cm · Blueprint / WGP)"]
        A1["Blueprint 蓝图 + #0066FF 关节环线"] --> A2["aether_geo 四边面重拓扑\n强制 MCP/PIP/DIP 3-Loop"]
    end

    subgraph L2["L2 静态与双姿态微结构烘焙层 (mm~50µm · Synapse)"]
        B1["Nano Banana 3 双姿态特写板\n(伸直 Neutral + 握拳/弯曲 Flexed)"] --> B2["FaceTex Delight 去光照\n+ 局部特征配准 (UV 投影)"]
        B2 --> B3["双态分解烘焙器\nbase_normal / micro_pore_normal\nwrinkle_compress / wrinkle_stretch\ndisplacement.exr / cavity / region_mask"]
    end

    subgraph L3["L3 动态双态实时驱动层 (Runtime · Fulgur)"]
        C1["骨骼转角 JointWrinkleBinding\n+ 逐顶点边应变 ε_i\n+ skin_slide_crease_pass"] --> C2["Dual-State RNM 法线混合\n+ Toksvig 粗糙度抗锯齿\n+ 自适应微置换 (<= subdiv 6)"]
    end

    A2 --> B2
    B3 -->|"aether SkinWrinkleBankIR"| C2
    A2 -->|"LBS / DQ Skinning"| C1
    C2 --> D1["Fulgur 视口 / Asset-Forge Studio\n0–100% 关节弯曲滑块 & SkinWrinkleBench-v1"]
```

### 3.1 尺度职责与面数预算红线

| 层级 | 空间尺度 | 载体 | 手部单件资产预算 | 禁止事项 |
|---|---|---|---|---|
| **L1 关节拓扑** | `3 mm – 20 cm` | Base Mesh 四边面（Quads）+ LBS/DQ 蒙皮权重 | 单手 `4,500 – 12,000` quads；每指 `MCP/PIP/DIP` 至少 **3 圈同心环线**，掌心/鱼际含菱形折痕引导边 | 禁止靠提高切片数（如 4096 层体素）直接雕塑微皱纹 |
| **L2 微结构贴图** | `50 µm – 3 mm` | 16-bit Tangent Normal + 32-bit/16-bit Linear `displacement.exr` + 8-bit `cavity` + Tileable `micro_pore_normal` | Hero 手部独立 UDIM `2K / 4K`（纹素密度 $\ge 16\text{ px/cm}$）；细节平铺贴图 `1K` | 禁止将单侧高光/阴影直接烤进 `base_normal` 或 `albedo` |
| **L3 动态褶皱** | `0.3 mm – 5 mm`（随姿态变化） | `wrinkle_compress_normal` + `wrinkle_stretch_normal` + 4-ch `region_mask_rgba` + `JointWrinkleBinding` | 单角色最多 16 个活跃 `SkinWrinkleBank` 分区（4 张 RGBA mask），Fulgur 实时开销 `< 0.35 ms @ 1080p` | 禁止仅用静态单一法线假冒动态褶皱，或未做正态方差修正导致远景闪点 |

---

## 4. 跨仓唯一事实来源 (SSOT) 契约

### 4.1 Layer 0 `aether` 数据契约：`SkinWrinkleBankIR` 与 `JointWrinkleBinding`

严格遵循 `R-ARCH-01`（跨仓契约收归 Layer 0 `aether`），在 `aether/asset_ir/include/aether/asset_ir/material_ir.h` 增量新增结构（**100% 向后兼容**既有 `wrinkle_map` 与 `wrinkle_tension_weight` 字段）：

```cpp
// 目标路径（PR-SW01 落地）：aether/asset_ir/include/aether/asset_ir/skin_wrinkle_ir.h
enum class SkinWrinkleRegion : uint16_t {
  // 人脸兼容区（映射 SYN-RFC-0072 ARKit52）
  kFaceBrow = 0, kFaceCrowsFeet = 1, kFaceNasolabial = 2, kFaceForehead = 3,
  // 手部核心区（SYN-RFC-0079 核心扩展）
  kHandDorsalMCP = 10, kHandDorsalPIP = 11, kHandDorsalDIP = 12,
  kHandPalmarFlexion = 13, kHandThenar = 14, kHandHypothenar = 15,
  // 四肢与躯干关节区
  kWristFlexion = 20, kElbowInnerCrease = 21, kElbowOuterFold = 22,
  kKneePosterior = 23, kKneePatellar = 24, kNeckPlatysma = 25,
};

enum class WrinkleDriverMode : uint8_t {
  kJointAngle = 0,   // 纯骨骼局部旋转角驱动（零邻接扫描，最低开销）
  kEdgeStrain = 1,   // 纯逐顶点网格边长应变驱动（兼容任意非线性形变/软体）
  kHybridMax  = 2,   // 推荐默认：max(joint_activation, edge_strain, fascia_slide)
};

struct JointWrinkleBinding {
  SkinWrinkleRegion region = SkinWrinkleRegion::kHandDorsalPIP;
  std::string bone_name;             // 如 "index_02_l" / "hand_l" / "lowerarm_l"
  uint8_t rotation_axis = 0;         // 0=X, 1=Y, 2=Z (右手系局部主弯折轴)
  float rest_angle_deg = 0.0f;       // 基准中立角（0° 伸直）
  float full_compress_deg = 85.0f;   // 达到最大压缩褶皱的弯曲角
  float full_stretch_deg = -15.0f;   // 达到最大拉伸展平的过伸角
  uint8_t mask_channel = 0;          // 对应 region_mask_rgba 的通道 0..3 (R/G/B/A)
  uint8_t mask_atlas_index = 0;      // 支持最多 4 张 RGBA 掩码图（16 分区）
  float compress_gain = 1.0f;        // [0.0, 2.0] 压缩折痕强度系数
  float stretch_gain = 1.0f;         // [0.0, 2.0] 拉伸平滑/削弱系数
  WrinkleDriverMode driver_mode = WrinkleDriverMode::kHybridMax;
};

struct SkinWrinkleBankIR {
  uint32_t schema_version = 1;
  std::string compress_normal_map;   // 弯曲压缩态切线空间法线增量（16-bit PNG/EXR）
  std::string stretch_normal_map;    // 绷紧拉伸态切线空间法线增量（平滑指节微纹）
  std::string compress_cavity_map;   // 压缩态折痕微遮蔽（加深沟壑并微调粗糙度）
  std::string micro_pore_normal_map; // 可平铺 50-200µm 皮肤纹理细节法线
  float micro_pore_tiling = 24.0f;   // UV 平铺倍率
  float micro_pore_strength = 0.35f; // [0.0, 1.0]
  float displacement_max_mm = 1.8f;  // 物理微置换上限（手部 <= 2.0mm，防止自穿插）
  std::vector<std::string> region_mask_maps; // RGBA 分区掩码路径列表（<= 4）
  std::vector<JointWrinkleBinding> bindings; // 骨骼-分区驱动绑定表
};
```

`MaterialIR` 新增可选字段 `std::optional<SkinWrinkleBankIR> skin_wrinkle_bank;`。`forgekit` 的 `@dervgen/forgekit-asset-ir` 提供 1:1 TypeScript 镜像与 Zod/Schema 校验，确保跨语言零漂移。

### 4.2 双姿态细节入库契约 (`part_manifest.v1` + Nano Banana 3 SOP)

在 [SYN-RFC-0077](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) 的 `part_manifest.v1.json` 中，为有机皮肤部件（`part_category ∈ {"hand", "arm", "head", "body_skin"}`）新增可选字段 `detail_reference`：

```json
{
  "detail_reference": {
    "mode": "dual_pose_macro_plates",
    "source_kind": "nano_banana_3_detail_sheet",
    "training_allowed": false,
    "neutral_plates": {
      "dorsal": "plates/hand_dorsal_neutral_4k.png",
      "palmar": "plates/hand_palmar_neutral_4k.png"
    },
    "flexed_plates": {
      "dorsal_fist": "plates/hand_dorsal_fist_4k.png",
      "palmar_cupped": "plates/hand_palmar_cupped_4k.png"
    },
    "skin_fitzpatrick_type": "III",
    "anatomical_landmarks_json": "plates/hand_21pt_landmarks.json"
  }
}
```

> **Nano Banana 3 出图最佳实践对齐（`RQ-04` / `NB3-FIX-04`）**：双姿态微距特写板默认采用单张 **4K `2×2` 同屏网格**（每格 `2048×2048`，必要时单格走 `v1beta` `task="upscale"` 升 4K）共享同一光照与肤色潜空间，从源头满足 `NEG-SW03 <= 8%` 与 `NEG-SW05` Fitzpatrick 一致性；`thinking_level` 对比 `"medium"` vs `"high"`（严禁 `"low"`）并显式加入反塑料平滑微距皮肤学提示词（详见 [出图 SOP §7](guide-nano-banana3-blueprint-assembly-sop.md#7-双姿态皮肤微褶皱与手部关节折痕特写板出图规范-syn-rfc-0079) 与 [NB3 实践审查报告](review-nano-banana3-practices-and-adoption.md)）。

**Synapse 离线烘焙流水线（`synapse.recon.skin_detail`）执行 5 步确定性处理**：
1. **平光去照（Delighting）**：复用 `synapse.recon.face_tex.delight`，剥离参考板中的环境方向光与高光反射，分离纯 `albedo` 与高频明暗微结构；
2. **双姿态地标对齐（21-Point Hand / Limb Landmark TPS Warp）**：基于中立态与弯曲态解剖地标（如手部 21 关键点 MCP/PIP/DIP/指尖/掌根）执行薄板样条（TPS）配准，将弯曲态特写像素精确映射回中立态 UV 空间；
3. **三频带分解与双态差值提取**：
   - 低频轮廓（`> 3 mm`）留在 L1 网格；
   - 中频折痕（`0.3 – 3 mm`）通过形状从明暗/梯度积分（Poisson Normal Integration）生成线性 `displacement.exr`（截断于 `displacement_max_mm`）与 `base_normal`；
   - 弯曲态与中立态的高频梯度差（$\Delta \mathbf{n} = \text{RNM}^{-1}(\mathbf{n}_{\text{flex}}, \mathbf{n}_{\text{neutral}})$）按压缩侧（掌面/内弯）与拉伸侧（指背凸面）分别写入 `compress_normal_map`、`stretch_normal_map` 与 `compress_cavity_map`；
   - 超高频（`50 – 200 µm`）分离为无接缝平铺 `micro_pore_normal_map`；
4. **分区掩码生成**：依据关节距离场与手背/掌心法线朝向自动生成 `region_mask_rgba`（支持艺术家在 `asset-forge` 微调笔刷覆盖）；
5. **契约落盘**：输出 `skin_wrinkle_bank.json`（严格符合 `SkinWrinkleBankIR`）与全套线性/切线空间贴图。

### 4.3 `fulgur` 实时应变驱动与双态混合数学契约

在 `fulgur` 运行时，每个皮肤顶点的有效双态褶皱激活权重 $w_{\text{comp}}(v), w_{\text{str}}(v) \in [0, 1]$ 由三路信号融合计算：

1. **骨骼转角驱动（$a_{\text{joint}}$）**：对每个 `JointWrinkleBinding`，取绑定骨骼局部绕 `rotation_axis` 的相对弯折角 $\theta$：
   $$a_{\text{comp}}^{\text{joint}} = \operatorname{smoothstep}(0, 1, \frac{\theta - \theta_{\text{rest}}}{\theta_{\text{comp}} - \theta_{\text{rest}}}), \quad a_{\text{str}}^{\text{joint}} = \operatorname{smoothstep}(0, 1, \frac{\theta_{\text{rest}} - \theta}{\theta_{\text{rest}} - \theta_{\text{str}}})$$
2. **逐顶点几何边长压缩应变（$\epsilon_i$）**：在蒙皮 Compute Pass 后，基于 1-ring 邻接静止边长 $L_{ij}^0$ 与当前形变边长 $L_{ij}$ 计算局部各向同性应变：
   $$\epsilon_i = \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} \frac{L_{ij} - L_{ij}^0}{\max(L_{ij}^0, 10^{-5})}$$
   压缩（$\epsilon_i < 0$）触发 $a_{\text{comp}}^{\text{edge}} = \operatorname{clamp}(-\epsilon_i / 0.18, 0, 1)$；拉伸（$\epsilon_i > 0$）触发 $a_{\text{str}}^{\text{edge}} = \operatorname{clamp}(\epsilon_i / 0.15, 0, 1)$。
3. **筋膜滑移耦合**：叠加既有 `skin_slide_crease_pass.slang` 输出的 `dstPhysioState[i].w`（`creaseStrain`，由外部接触挤压产生），当 `driver_mode == kHybridMax` 时：
   $$w_{\text{comp}} = \operatorname{saturate}(\text{mask}_c \cdot \max(a_{\text{comp}}^{\text{joint}}, a_{\text{comp}}^{\text{edge}}, \max(0, \text{creaseStrain})) \cdot g_{\text{comp}})$$
   $$w_{\text{str}} = \operatorname{saturate}(\text{mask}_c \cdot \max(a_{\text{str}}^{\text{joint}}, a_{\text{str}}^{\text{edge}}, \max(0, -\text{creaseStrain})) \cdot g_{\text{str}})$$

**片元着色器混合契约（OpenPBR Skin）**：
- **法线合成**：采用 **RNM (Reoriented Normal Mapping)** 依次叠加 `base_normal` → 动态 `compress`/`stretch` 增量（由 $w_{\text{comp}}, w_{\text{str}}$ 调制） → 高频 `micro_pore_normal`（在拉伸区随 $(1 - 0.5 w_{\text{str}})$ 自然淡化，模拟指节皮肤绷紧变亮光滑的物理现象）；
- **抗锯齿与能量守恒**：结合法线 Mip 方差（Toksvig 近似）同步抬高 GGX `roughness`，同时在 `compress_cavity` 沟壑内调制微遮蔽与次表面散射权重，严禁远景出现高频高光噪点；
- **自适应微置换**：仅在近景特写（屏幕空间每边像素 `> 8 px`）按 `MaterialIR::max_subdiv_level (<= 6)` 启用硬件/计算微置换，远景平滑淡出至纯法线，保证 `< 0.35 ms` 帧预算。

### 4.4 CLI、JobBundle Stage 与 Studio/MCP 接口

- **Synapse CLI**：`synapse recon skin-detail bake --mesh <glb> --manifest <part_manifest.json> --out <dir> --json` 与 `synapse recon skin-detail verify --bank <skin_wrinkle_bank.json> --json`（严格遵守 `AGENTS.md` 确定性退出码 `0/10/20/30/40`）；
- **JobBundle Stage**：新增第 37 个 Stage `skin_detail_bake`（可挂接在 `blueprint_assemble` 之后、`render_verify` 之前）；
- **`forgekit-gateway` (`:8086`) & `asset-forge` BFF (`:8087`)**：暴露 `/api/v1/blueprint/skin-detail-bake` 路由，Studio 侧边栏新增 **Joint-Flex Wrinkle Inspector**（手部握拳/张开 `0–100%` 实时滑块 + 法线/应变热力图切换）；
- **Agent MCP 工具**：`asset_skin_bake_wrinkles`（触发双姿态微结构烘焙与校验）、`asset_skin_preview_tension`（设定指定关节角度并返回拉伸/压缩热力图与渲染预览）。

---

## 5. 负面不变量与防作弊红线 (`NEG-SW01 ~ NEG-SW08`)

所有实现与评测必须 Fail-Closed 强校验以下 8 条负面不变量（任一违规返回非零退出码并阻断合入）：

| 编号 | 名称 | 强制不变量 | 违例处置 |
|---|---|---|---|
| `NEG-SW01` | **禁体素硬雕毛孔** | L1 基础手部网格面数不得因皮肤微皱纹超过 `15,000` quads，且切片分辨率保持 $\le 512$ | 退出码 `10` |
| `NEG-SW02` | **强制关节三环拓扑** | 声明含 `kHandDorsalMCP/PIP/DIP` 绑定的手部网格在对应关节 $\pm 4\text{ mm}$ 内必须存在 $\ge 3$ 条闭合 `deformation_loop` 环线 | 退出码 `10` |
| `NEG-SW03` | **禁止静态光照污染** | `compress_normal_map` / `stretch_normal_map` 的切线空间 Z 分量均值须 $\ge 0.92$，且 `albedo` 经去照后左右半场亮度比偏差 $\le 8\%$ | 退出码 `40` |
| `NEG-SW04` | **禁止双态退化作弊** | `compress_normal_map` 与 `stretch_normal_map` 在活跃分区内的平均角差异须 $\ge 3.5^\circ$（禁止复制同一张静态法线伪装双态） | 退出码 `40` |
| `NEG-SW05` | **Fitzpatrick I–VI 肤色公平性** | 继承 `SYN-RFC-0072` `NEG-FT09`，在 Fitzpatrick I–II、III–IV、V–VI 三组肤色上的折痕清晰度（Acutance）与去照 $\Delta E_{2000}$ 极差不得超过 `1.5` | 评测失败 |
| `NEG-SW06` | **合规溯源锁 (`NEG-BP03`)** | 来自 Nano Banana 3 网页版/API 的双姿态特写参考板须强制标注 `training_allowed: false`，严禁进入任何 LoRA/模型权重训练集 | 退出码 `10` |
| `NEG-SW07` | **零微置换自穿插与闪点** | `displacement_max_mm <= 2.0`（手部）/ `<= 3.5`（肘膝），远景（`1.5 m`）渲染的高光闪烁方差相对平滑基线增幅 $\le 5\%$ | 退出码 `40` |
| `NEG-SW08` | **Fail-Closed 原生核门禁** | `strict_native=true` 模式下，几何边长应变基准与 `aether_geo` 重拓扑核不可用时必须立即报错（退出码 `30`），禁止静默回退空桩 | 退出码 `30` |

---

## 6. 分阶段跨仓实施路线图 (Phased Roadmap)

本 RFC 采用 **4 阶段 · 10 原子 PR（严格 `1 PR = 1 Repo`）** 推进，详细契约、文件路径与验收命令见 [PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE.md](archive/plans/PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE.md)：

- **Phase 1 — Layer 0 / TS SSOT 契约落地 (`PR-SW01 [aether]`, `PR-SW02 [forgekit]`)**：落地 `SkinWrinkleBankIR`、`JointWrinkleBinding` 头文件与 `MaterialIR` / `MaterialLayers` 集成，以及 `@dervgen/forgekit-asset-ir` TypeScript 镜像与校验器。
- **Phase 2 — Synapse 双姿态烘焙、CLI 与评测基准 (`PR-SW03 ~ PR-SW06 [synapse]`)**：扩展 `part_manifest.v1` 双姿态特写与手部 3-loop 拓扑门禁；实现 `synapse.recon.skin_detail` 双态法线/置换/微毛孔烘焙器；接入 CLI、JobBundle Stage `skin_detail_bake` 与 `BP02` 手部试点；建立 `SkinWrinkleBench-v1` 与 Antigravity Markdown 对比看板。
- **Phase 3 — Fulgur 实时应变驱动与双态着色 (`PR-SW07 ~ PR-SW08 [fulgur]`)**：扩展 `skin_slide_crease_pass.slang` 与骨骼转角 + 逐顶点边应变计算，接入 OpenPBR Skin 双态 RNM 混合、Toksvig 抗锯齿与自适应微置换，并完成 `0° 张开 ↔ 90° 握拳` 视觉回归门禁。
- **Phase 4 — ForgeKit Gateway & Asset-Forge Studio/MCP 闭环 (`PR-SW09 [forgekit]`, `PR-SW10 [asset-forge]`)**：打通 `:8086` / `:8087` 烘焙接口、Studio 实时关节弯曲褶皱滑块与 `asset_skin_bake_wrinkles` / `asset_skin_preview_tension` MCP 工具。

---

## 7. 替代方案与架构权衡 (Alternatives Considered)

1. **方案 A（否决）：将 `SYN-RFC-0077` 切片分辨率从 512 提升至 4096 直接体素雕塑褶皱**
   - *否决原因*：4096³ 标量场显存与重建耗时会膨胀 $512\times$，生成的百万级稠密三角形网格无法直接蒙皮绑定，且无法在运行时随手指屈伸动态变化褶皱。
2. **方案 B（否决）：仅在 `fulgur` 使用程序化噪声/纯几何曲率生成褶皱，无需 `synapse` 烘焙**
   - *否决原因*：纯程序化噪声无法还原真实人类解剖特征（如掌心生命线/感情线、PIP 指节背侧椭圆环纹、指甲沟与鱼际纹理），近景写实度远低于影视级标准。
3. **方案 C（否决）：直接修改合并进 `SYN-RFC-0072`（人脸贴图）或 `SYN-RFC-0077`（蓝图切片）**
   - *否决原因*：`SYN-RFC-0072` 聚焦静态人脸 3DMM/ARKit52 表情，`SYN-RFC-0077` 聚焦通用 512 层蓝图生长与分件组装，二者均已接近 500 行篇幅上限且处于已实现状态。独立设立 `SYN-RFC-0079` 既遵守 `rfc-design-governance` 篇幅与解耦纪律，又能清晰承接 `aether` + `synapse` + `fulgur` + `forgekit` + `asset-forge` 五仓跨层协作。

---

## 8. 验证标准与 `SkinWrinkleBench-v1`

除常规单元测试外，本系统以 **`SkinWrinkleBench-v1`** 作为最终验收标尺（首批 6 组资产：左/右手 × 3 组 Fitzpatrick 肤色 + 肘/膝/颈对照样本）：

| 维度 | 核心指标 | 验收阈值 | 验证节点 |
|---|---|---|---|
| **拓扑合规** | 手指 MCP/PIP/DIP 3-Loop 覆盖率 & 非流形边数 | `100%` 覆盖、`0` 非流形边 | `ubuntu24` |
| **双姿态差异度** | 弯曲态 vs 伸直态局部法线角差 / 折痕清晰度增益 (Acutance Gain) | 角差 $\ge 3.5^\circ$，握拳掌纹 Acutance 提升 $\ge 25\%$ | `ubuntu24` |
| **去照与肤色公平** | Fitzpatrick I–VI 三组去照 $\Delta E_{2000}$ 与极差 | $\Delta E_{2000} \le 4.0$，跨组极差 $\le 1.5$ | `ubuntu24` |
| **实时渲染性能与画质** | `fulgur` Hero 手部（`8k` quads + `2K` Dual-State + 微置换）GPU 耗时 & 远景闪点方差 | `< 0.35 ms @ 1080p`，闪点方差增幅 $\le 5\%$ | `win-dev` / `ubuntu-dev2` |
| **端到端代理闭环** | `asset_skin_bake_wrinkles` → `asset_skin_preview_tension(flex=0.0/0.5/1.0)` | 3 姿态预览均非黑帧且掌背拉伸/压缩热力图单调递增 | `ubuntu24` / Studio |

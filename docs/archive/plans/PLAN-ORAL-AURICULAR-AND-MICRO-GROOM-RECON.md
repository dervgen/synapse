---
type: Implementation
title: "PLAN-ORAL-AURICULAR-AND-MICRO-GROOM-RECON: SYN-RFC-0082 精细面部皱纹/唇纹、耳廓与口腔及 3D 面部/体表微毛发逆向重建实施计划"
description: "SYN-RFC-0082 (OralAuricularMicroGroomRecon-v1) 的 4 阶段 6 原子 PR 实施计划（synapse Tier Q1 单仓闭环 PR-OG01..06 + RFC 0132 跨仓晋升交接门禁），涵盖 12 区 FACS 皱纹与唇纹干湿渐变、耳廓 20 点软骨精修与真实射线厚度烘焙、开口帧条件解冻 GNM 齿龈/舌头重建与双子材质导出、3D 眉/睫/胡须与全身汗毛/合法体毛重建（含 ModestyBaseLayerGuard 合规防火墙）、CLI/Stage #39 及 OralMicroGroomBench-v1 12 例评测看板。"
tags: [synapse, plan, rfc0082, face_tex, wrinkles, lips, ear, teeth, gums, tongue, eyebrow, eyelash, beard, vellus, body_hair, groom, compliance, benchmark]
status: completed
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, forgekit, asset-forge, asset-vault]
sources:
  - "SYN-RFC-0082-ORAL-AURICULAR-AND-3D-FACIAL-BODY-HAIR-RECON.md"
  - "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
  - "SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md"
  - "DESIGN_GNM_HEAD_INTEGRATION.md"
---

# PLAN-ORAL-AURICULAR-AND-MICRO-GROOM-RECON: 精细皱纹/唇纹、耳廓、口腔与 3D 微毛发重建实施计划 (`PR-OG01 ~ PR-OG06`)

- **关联规范**: [SYN-RFC-0082 (OralAuricularMicroGroomRecon-v1)](../../SYN-RFC-0082-ORAL-AURICULAR-AND-3D-FACIAL-BODY-HAIR-RECON.md)
- **前置已封板基线**: [SYN-RFC-0072 (人脸 PBR 贴图与 GNM-v3)](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [DESIGN_GNM_HEAD_INTEGRATION.md](../../DESIGN_GNM_HEAD_INTEGRATION.md) · [SYN-RFC-0074 (毛发 3D 重建 HairGroomPack-v1)](../../SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md)
- **下游晋升规范**: 生态跨仓标准 `all-overview/rfcs/0132-oral-auricular-and-full-body-groom-dual-track-standard.md` 与 `0131-full-body-skin-microdetail-and-muscle-rendering-closure.md`（本计划严守 Tier Q1 单仓 PoC 隔离，**零修改** `aether`/`fulgur`/`caelum-core`/`asset-vault` 生产代码，通过 1:1 IR 镜像与黄金 fixture 衔接跨仓消费）
- **治理红线**: `1 PR = 1 Repo` · 总计 **6 原子 PR**（$\le 12$ PRs）· `synapse` 仓内严格串行 · 新建单文件严格 $\le 800$ LOC · **强制维护 `NEG-FT10h` 口腔零眉眼串扰与 `NEG-OG06` `ModestyBaseLayerGuard` 合规硬防火墙** · `NEG-OG01 ~ NEG-OG08` 全量自动化门禁

> **写作说明**：本计划中所有尚未新建的未来代码/测试/文档路径均采用反引号标示，仅对仓内已存在文件使用相对 Markdown 链接，确保 `scripts/check_doc_links.py` 始终保持 `0 broken`。

---

## 1. `origin/main` 实仓与上游契约基线盘点（复用锚点）

实施前已在 `synapse`（`8d04215`）与 `aether`（`6707b16d`）核实以下真实模块，本计划 100% 增量构建在现有底座之上，零破坏既有 `FaceTexBench-v2`、`GNM-v3` 与 `HairGroomPack` 测试：

| 来源仓库/模块 | 已核实真实文件 | 本计划复用与增量扩展策略 |
|---|---|---|
| `aether` Layer 0 SSOT（只读对照） | `aether/asset_ir/include/aether/asset_ir/facial_tension_ir.h`（12 区 `FacialTensionZone` `0..11`）<br>`aether/asset_ir/include/aether/asset_ir/curve_groom_ir.h`（`CurveGroomIR` + `RFC 0132` 6 类 `GroomAnatomicalType`）<br>`aether/asset_ir/include/aether/asset_ir/wearable_ir.h`（`ModestyBaseLayerGuard` `INV-094-11`） | 12 区 FACS 皱纹通道 1:1 映射 `facial_tension_zone_name()`（`forehead_left/right`, `glabella`, `crows_feet_left/right`, `nasolabial_left/right`, `upper_lip`, `lower_lip_chin`, `cheek_left/right`, `neck_platysma`）；3D 微毛发导出完整镜像 `CurveGroomIR` v2 草案字段及 `compliance_scope = "commercial_general"` |
| `synapse.recon.face_tex` 核心 | [`delight_pbr.py`](../../../python/synapse/recon/face_tex/delight_pbr.py) · [`gnm_model.py`](../../../python/synapse/recon/face_tex/gnm_model.py) · [`fitting.py`](../../../python/synapse/recon/face_tex/fitting.py) · [`facial_hair_eyewear.py`](../../../python/synapse/recon/face_tex/facial_hair_eyewear.py) · [`schemas.py`](../../../python/synapse/recon/face_tex/schemas.py) · [`packager.py`](../../../python/synapse/recon/face_tex/packager.py) | 保留 4 通道 `WRINKLE_CHANNEL_ARKIT_MAP` 向后兼容并平滑升级至 12 区；复用 `gnm_model.py` UDIM `1006`（`teeth_and_gums`）、`1007`（`tongue`）与 `ears` 顶点组；在 `GnmNumpyBaFitter` 增加受控条件解冻开关（默认保持冻结兼容旧单测）；直接消费 `decouple_eyebrow_skin_mask()` 与 `estimate_beard_density_gabor()` 输出 |
| 口腔材质导出与头模毛发算子 | [`_human_materials.py`](../../../python/synapse/recon/_human_materials.py)（`L243–274`）· [`hair_groom.py`](../../../python/synapse/recon/domains/hair_groom.py)（`G-HR-01` / `G-HR-02`） | 在 `_human_materials.py` 新增可选齿龈双材质拆分导出（`oral_tooth_enamel` + `oral_gum_mucosa`）与舌乳头贴图挂载；复用 `HairGroomPack` 发根贴肤（`G-HR-01`）与头模 SDF 推离（`G-HR-02`）算子 |
| CLI / Stage / 守护 | [`_recon_parsers.py`](../../../python/synapse/cli/_recon_parsers.py) · [`_recon_dispatch.py`](../../../python/synapse/cli/_recon_dispatch.py) · [`recon.py`](../../../python/synapse/pipeline/stages/recon.py) · [`job_bundle.v1.0.schema.json`](../../../schemas/job_bundle.v1.0.schema.json) · [`_wire_guard_horizons.py`](../../../tools/_wire_guard_horizons.py) | 新增独立 CLI 模块 `python/synapse/cli/_recon_oral_groom.py`；在 `stages/recon.py` 注册第 **39** 个 Stage `oral_auricular_micro_groom`；基准报告统一由 `synapse.io.report_kit` 生成零 CDN HTML |

---

## 2. 依赖拓扑与推进波次 (DAG)

```mermaid
flowchart TD
    P0["Phase 0 (本 PR · synapse)\nSYN-RFC-0082 + 本实施计划 + 文档索引注册"]

    subgraph PH1["Phase 1: 12 区 FACS 皱纹、唇纹与耳廓真厚度精修"]
        OG01["PR-OG01 [synapse]\nface_tex/facs12_wrinkles.py\n12区 FACS 动态/静态皱纹 + 唇纹微置换/干湿渐变\n+ FacialPBRPack v2 兼容扩展 (NEG-OG07)"]
        OG02["PR-OG02 [synapse]\nface_tex/auricular_fit.py\n侧脸 |yaw|>=45° 耳廓 20 点拉普拉斯精修\n+ 真实反转法线射线 thickness_map 与耳道 AO (NEG-OG03)"]
    end

    subgraph PH2["Phase 2: 开口口腔重建与 3D 立体微毛发/合规防火墙"]
        OG03["PR-OG03 [synapse]\nface_tex/oral_recon.py + fitting.py 条件解冻\n+ _human_materials.py UDIM 1006 齿龈双材质 & 1007 舌乳头\n(NEG-OG01 / NEG-OG02)"]
        OG04["PR-OG04 [synapse]\ndomains/micro_groom.py + micro_groom_compliance.py\n3D 眉/睫/胡须 + 全身汗毛/合法体毛 + SurfacePin\n+ ModestyBaseLayerGuard 硬锁 (NEG-OG04..06, 08)"]
    end

    subgraph PH3["Phase 3: CLI / Stage #39 / OralMicroGroomBench-v1 与晋升准备"]
        OG05["PR-OG05 [synapse]\nCLI _recon_oral_groom.py + Stage #39 oral_auricular_micro_groom\n+ wire_guard 契约锁"]
        OG06["PR-OG06 [synapse]\nOralMicroGroomBench-v1 (12 例 × 4 域 × I-VI 肤色)\n+ report_kit 零 CDN 看板 + RFC 0132 晋升校验"]
    end

    P0 --> OG01 --> OG02 --> OG03 --> OG04 --> OG05 --> OG06
```

> **跨计划调度提示**：`PR-OG01 ~ PR-OG04` 集中在 `python/synapse/recon/face_tex/` 与 `python/synapse/recon/domains/`，与 `SYN-RFC-0080`（`recon/skin_detail/`）和 `SYN-RFC-0081`（`recon/muscle_detail/`）零代码交叉，可跨工作树并行研发；`PR-OG05` 触及共享 CLI/Stage/Schema 文件，须与 `PR-EX04`、`PR-MR04` 串行合入。

---

## 3. 分阶段原子 PR 清单（`PR-OG01 ~ PR-OG06`）

### Phase 1：12 区 FACS 精细皱纹、唇纹干湿渐变与耳廓软骨精修/真厚度

#### `PR-OG01` [`synapse`]：`face_tex/facs12_wrinkles.py` 与 `FacialPBRPack` v2 字段兼容扩展
- **目标与设计要点**：
  - 实现 `python/synapse/recon/face_tex/facs12_wrinkles.py`：
    - 建立 `FACS12_WRINKLE_CHANNEL_ARKIT_MAP`，1:1 映射 `aether/asset_ir/facial_tension_ir.h` 全部 12 个 `FacialTensionZone`（`forehead_left`、`forehead_right`、`glabella`、`crows_feet_left`、`crows_feet_right`、`nasolabial_left`、`nasolabial_right`、`upper_lip`、`lower_lip_chin`、`cheek_left`、`cheek_right`、`neck_platysma`），同时附带 `bunny_lines` / `marionette` / `tear_trough` 子通道映射权重，无缝兼容既有 4 通道 API；
    - 实现**动态表情纹 vs 静态老化松弛纹分离**：视频模式按峰值表情帧高通差分提取动态纹，单图模式结合年龄/肤质频谱先验调制；
    - 实现**嘴唇微结构与干湿渐变**：在上下唇 UV 掩码内提取纵向唇纹高频 `lip_micro_normal` 与物理钳制 `lip_displacement`（`<= 0.6 mm`），结合唇中线距离场与高光残差输出 `lip_wetness_mask`（外缘干润 `0.15` → 内缘湿润黏膜 `0.75`）；
  - 在 [`schemas.py`](../../../python/synapse/recon/face_tex/schemas.py) 与 [`packager.py`](../../../python/synapse/recon/face_tex/packager.py) 为 `FacialPBRPack` 增量增加可选 `lip_micro_normal`、`lip_displacement`、`lip_wetness_mask`、`facs12_tension_weights` 等字段（默认 `None`，零破坏现有 `FaceTexBench-v2`）。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/face_tex/facs12_wrinkles.py`（`<= 480 LOC`）；
  - 修改 `python/synapse/recon/face_tex/schemas.py`、`packager.py`、`__init__.py`；
  - 新增 `tests/test_face_tex_facs12_and_lips.py`（验证 12 区枚举与 `facial_tension_ir.h` 100% 一致、唇置换 $\le 0.6\text{ mm}$ 钳制、内外唇湿润度单调递增与 Fitzpatrick I–VI 公平性）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_face_tex_facs12_and_lips.py tests/test_face_tex_delight_classical.py tests/test_face_tex_schemas.py -q`。
- **覆盖红线**：`NEG-OG07`。

#### `PR-OG02` [`synapse`]：`face_tex/auricular_fit.py`（耳廓 20 点软骨精修与真实射线厚度烘焙）
- **目标与设计要点**：
  - 实现 `python/synapse/recon/face_tex/auricular_fit.py`：
    - 当多视角或转头视频存在 `|yaw| >= 45 deg` 侧脸观测帧时，激活耳廓局部 ROI 轮廓与 20 点软骨地标（耳轮顶/外缘、对耳轮、耳屏、对耳屏、耳垂底、耳甲腔），对 GNM `ears` 顶点组执行**拉普拉斯平滑约束形变精修**（严格锁定非 `ears` 顶点位移 `== 0`）；
    - **真实反转法线射线厚度烘焙**：优先调用 `@aether//geo` 射线投射（纯 NumPy 向量化 BVH/网格相交回退），在拟合后的真实 3D 头部网格上沿反转法线方向执行多射线圆锥采样（$\ge 8$ 射线/纹素），烘焙真实几何 `thickness_map`（耳轮/耳垂高透光 `0.70–0.95`，颅侧乳突骨区 `< 0.25`，强制通过 `NEG-OG03` 差值 $\ge 0.25$ 且严禁常数平坦图）以及耳甲腔/外耳道短距 `ao_cavity`。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/face_tex/auricular_fit.py`（`<= 450 LOC`）；
  - 修改 `python/synapse/recon/face_tex/__init__.py`；
  - 新增 `tests/test_face_tex_auricular_fit.py`（合成带耳廓薄片的 3D 头模验证侧脸 `|yaw|>=45°` 触发精修、非耳区零位移、耳轮 vs 颅侧厚度均值差 $\ge 0.25$ 与常数图必触发 `NEG-OG03` 失败）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_face_tex_auricular_fit.py -q`。
- **覆盖红线**：`NEG-OG03`。

---

### Phase 2：开口帧口腔重建（齿/龈/舌）与 3D 立体微毛发 + 合规防火墙

#### `PR-OG03` [`synapse`]：`face_tex/oral_recon.py`、GNM 条件解冻与 UDIM `1006`/`1007` 双子材质烘焙
- **目标与设计要点**：
  - **条件解冻 GNM 口腔身份模态（[`fitting.py`](../../../python/synapse/recon/face_tex/fitting.py) + `oral_recon.py`）**：
    - 实现开口/微笑帧检测器：仅当唇内高度 `>= 12 px` 且齿面可见置信度 `>= 0.65` 时激活条件解冻；
    - 仅解冻 `teeth[173:253]` 前 16 个主牙弓形态模态并施加高 L2 正则（`lambda_teeth = 12.0`），其余头部、眉眼与皮肤模态严格冻结；拟合后强校验 `NEG-OG01`（`NEG-FT10h`：眉眼与非口腔皮肤顶点位移 `max_disp < 1e-5 m`，违例退出码 `40`）；无开口帧时自动保持默认冻结牙弓；
  - **UDIM `1006` 牙釉质 vs 牙龈黏膜分离烘焙**：
    - 基于高亮低饱和（牙釉质）vs 高红度（牙龈黏膜）的色度-亮度联合分割掩码，反投观测至 UDIM `1006` 拆分为独立 `oral_tooth_enamel`（`ior = 1.62`, `coat = 0.85`, 齿色/牙缝 AO/切缘透光）与 `oral_gum_mucosa`（`kSkin`, `subsurface = 0.78`, 血色与橘皮微法线），满足 `NEG-OG02`（独立掩码/材质且牙釉质亮度严格高于牙龈）；
  - **UDIM `1007` 舌头观测与舌乳头微结构**：
    - 对可见舌面采样真实血色并叠加解剖分区舌乳头微法线与粗糙度贴图（舌背丝状/菌状乳头 `roughness 0.38–0.52` + 唾液湿膜 `coat = 0.55`，舌缘光滑 `0.22`），彻底消除纯色塑料球退化；
  - **导出契约扩展（[`_human_materials.py`](../../../python/synapse/recon/_human_materials.py)）**：新增 `build_gnm_oral_split_materials()` 支持 UDIM `1006` 拆分为 `gnm_udim_1006_teeth_enamel` + `gnm_udim_1006_gum_mucosa` 双子材质并绑定 UDIM `1007` 舌乳头微贴图（保持旧默认 7 材质接口向后兼容）。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/face_tex/oral_recon.py`（`<= 550 LOC`）；
  - 修改 `python/synapse/recon/face_tex/fitting.py`（增量支持 `allow_oral_unfreeze: bool = False` 与 `lambda_teeth: float = 12.0`）；
  - 修改 `python/synapse/recon/_human_materials.py`、`python/synapse/recon/face_tex/__init__.py`；
  - 新增 `tests/test_face_tex_oral_recon.py`（覆盖闭口帧自动跳过、开口帧条件解冻 + `NEG-OG01` 眉眼位移 `< 1e-5 m` 校验、`NEG-OG02` 齿龈亮度可分与退化纯色舌头拦截负例）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_face_tex_oral_recon.py tests/test_face_tex_gnm_fitting.py tests/test_gnm_oral_ocular_glb.py -q`。
- **覆盖红线**：`NEG-OG01`、`NEG-OG02`、`NEG-OG07`。

#### `PR-OG04` [`synapse`]：`domains/micro_groom.py` 与 `domains/micro_groom_compliance.py`（3D 眉/睫/须/汗毛/合法体毛 + 合规防火墙）
- **目标与设计要点**：
  - **合规防火墙（`domains/micro_groom_compliance.py` · Stage 0 硬拦截）**：
    - 实现 `ModestyBaseLayerGuard`（镜像 `aether/asset_ir/wearable_ir.h` `INV-094-11` 与 `RFC 0132 §3.3`）：在 `compliance_scope == "commercial_general"`（默认值）下加载规范全身 UV 私密保护区屏蔽掩码，**在 Stage 0 机械检查生长域掩码与保护区交集必须 `== 0`**，任何非零交集或非授权解剖区域请求立即抛 `ContractValidationError`（`NEG-OG06`，退出码 `10`）；同时校验 `--commercial-only` 模型权重许可与缺 GPU 后端 Fail-Closed 退出 `30`（`NEG-OG08`）；
  - **3D 多类型微毛发重建核（`domains/micro_groom.py`）**：
    - 定义 `CurveGroomV2Spec` 与 `SurfacePinBindingSpec`（镜像 `RFC 0132 §3.2` 6 类 `GroomAnatomicalType`：`kScalpHair`、`kEyebrow`、`kEyelash`、`kFacialBeard`、`kVellusPeachFuzz`、`kBodyTerminalHair`，含 `curl_frequency`、`curl_amplitude_m`、`cross_section_eccentricity`、`growth_mask_uri`、`flow_direction_map_uri`、`compliance_scope`）；
    - **眉毛（`kEyebrow`）与睫毛（`kEyelash`）**：消费 `facial_hair_eyewear.py` 眉毛掩码与方向场，按眉头/眉腰/眉尾三段毛流在头模皮肤生成 800–2,000 根 3D 曲线并绑定 `SurfacePin` UV 重心坐标；按上下睑顶点环生成 240–450 根/眼弧弯渐细睫毛，执行眼球 SDF 强制外偏净空（`NEG-OG04`：发根距皮肤 `<= 0.4 mm` 占比 `>= 99%`，睫毛穿眼率 `== 0%`）；
    - **3D 立体胡须（`kFacialBeard`）**：消费 `estimate_beard_density_gabor()` 输出的 `beard_density_mask` 与 `category`（`clean_shaven` / `light_stubble` / `medium_beard` / `full_beard`），确保根数与平均长度严格单调递增（`NEG-OG05`），`>= 2 mm` 输出椭圆截面微卷曲 3D 曲线并通过头面部 SDF 推离（复用 `HairGroomPack` `G-HR-01/02` 逻辑）；
    - **全身汗毛（`kVellusPeachFuzz`）与合法躯干/四肢终毛（`kBodyTerminalHair`）**：扩展全躯干规范 UV `fuzz_mask`（面颈/前臂外侧/小腿/肩背高权重，掌心/足底/嘴唇/眼睑/指甲严格 `== 0`，长度 `1.5–4.0 mm`，`melanin <= 0.12`）；对前臂/小腿/胸腹/腋下等合法可见区域基于 Gabor 密度与切向方向场反演稀疏卷曲终毛曲线束。
- **新增 / 修改文件**：
  - 新增 `python/synapse/recon/domains/micro_groom_compliance.py`（`<= 260 LOC`）；
  - 新增 `python/synapse/recon/domains/micro_groom.py`（`<= 650 LOC`）；
  - 修改 `python/synapse/recon/domains/__init__.py`；
  - 新增 `tests/test_micro_groom_recon_and_compliance.py`（覆盖 `NEG-OG04` 发根贴肤与零穿眼、`NEG-OG05` 4 档胡须单调递增、`NEG-OG06` 私密区掩码交集必退 `10`、`NEG-OG08` 非商用权重与断连 Fail-Closed 负例）。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_micro_groom_recon_and_compliance.py tests/test_face_tex_hair_eyewear_bench.py -q`。
- **覆盖红线**：`NEG-OG04`、`NEG-OG05`、`NEG-OG06`、`NEG-OG08`。

---

### Phase 3：CLI / Stage #39 接线、`OralMicroGroomBench-v1` 12 例看板与晋升交接

#### `PR-OG05` [`synapse`]：CLI `_recon_oral_groom.py`、Stage #39 `oral_auricular_micro_groom` 与 `wire_guard` 锁
- **目标与设计要点**：
  - 新增 `python/synapse/cli/_recon_oral_groom.py` 并在 `_recon_parsers.py` / `_recon_dispatch.py` 注册：
    - `synapse recon oral-groom run --input <dir|manifest> --mesh <glb|json> [--modes facs12,auricular,oral,micro_groom] [--commercial-only] --out <dir> --json`
    - `synapse recon oral-groom verify --bundle <dir> --json`
  - 统一输出 `FacialPBRPack v2` + `OralSubPack` + `CurveGroomIR v2`（JSON/曲线文件），严格映射退出码 `0 / 10 / 20 / 30 / 40` 与 `--json` 纯 stdout 契约；
  - 在 [`python/synapse/pipeline/stages/recon.py`](../../../python/synapse/pipeline/stages/recon.py) 注册第 39 个 Stage `oral_auricular_micro_groom`，同步更新 [`python/synapse/pipeline/stages/__init__.py`](../../../python/synapse/pipeline/stages/__init__.py)、[`schemas/job_bundle.v1.0.schema.json`](../../../schemas/job_bundle.v1.0.schema.json) 与 [`tools/_wire_guard_horizons.py`](../../../tools/_wire_guard_horizons.py)（校验 12 区 FACS 名称、6 类 `GroomAnatomicalType` 与 `ModestyBaseLayerGuard` 默认开启）。
- **新增 / 修改文件**：
  - 新增 `python/synapse/cli/_recon_oral_groom.py`（`<= 280 LOC`）；
  - 修改 `python/synapse/cli/_recon_parsers.py`、`python/synapse/cli/_recon_dispatch.py`；
  - 修改 `python/synapse/pipeline/stages/recon.py`、`python/synapse/pipeline/stages/__init__.py`、`schemas/job_bundle.v1.0.schema.json`、`tools/_wire_guard_horizons.py`；
  - 新增 `tests/test_oral_micro_groom_cli_and_stage.py`。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just py-test tests/test_oral_micro_groom_cli_and_stage.py tests/test_wire_schemas.py -q`。

#### `PR-OG06` [`synapse`]：`OralMicroGroomBench-v1` 12 例基准、零 CDN HTML 看板与 `RFC 0132` 晋升校验
- **目标与设计要点**：
  - 在 `python/synapse/bench/oral_micro_groom_bench.py` 与 `benchmarks/oral_micro_groom_bench/` 构建 **12 组标准评测用例**：
    - 12 区 FACS 表情与唇纹干湿 × 3 肤色组（3 例）；
    - 侧脸耳廓软骨精修与真厚度烘焙 × 3 肤色组（3 例）；
    - 微笑/张口帧牙齿/牙龈/舌头重建 × 3 肤色组（3 例）；
    - 4 档胡须单调性 + 眉/睫贴肤 + 全身汗毛/前臂合法终毛 + `ModestyBaseLayerGuard` 负向合规探针（3 例）；
  - 支持 `--mode fast`（`ubuntu24` 纯 CPU 快检 `< 30 s`）与 `--mode replay`，全量断言 `NEG-OG01 ~ NEG-OG08` 与 Fitzpatrick I–VI 公平性（$\Delta E_{2000}$ 极差 $\le 1.5$ / F1 极差 $\le 0.08$）；
  - 通过 `synapse.io.report_kit` 生成零 CDN HTML 对比看板（含 12 区皱纹法线拼板、耳廓射线厚度热力图、UDIM 1006/1007 齿龈舌对比、眉睫/胡须毛囊贴肤统计与合规门禁表）；
  - 在 `justfile` 注册 `just oral-micro-groom-bench-fast` 与 `just oral-micro-groom-bench-replay`，并在 `_wire_guard_horizons.py` 增补 12 例清单覆盖校验；
  - 导出 `OralSubPack` 与 `CurveGroomIR v2` 黄金 JSON fixture，供 `RFC 0132` 下游 `aether`/`fulgur`/`caelum-core`/`asset-vault` 跨仓消费对接。
- **新增 / 修改文件**：
  - 新增 `python/synapse/bench/oral_micro_groom_bench.py`（`<= 650 LOC`）；
  - 新增 `benchmarks/oral_micro_groom_bench/README.md`、`benchmarks/oral_micro_groom_bench/manifest.json`、`benchmarks/oral_micro_groom_bench/evaluate.py`；
  - 修改 `justfile`、`tools/_wire_guard_horizons.py`；
  - 新增 `tests/test_oral_micro_groom_bench.py`。
- **验证门禁（`ubuntu24`）**：
  - `just py-lint && just py-typecheck && just oral-micro-groom-bench-fast && just py-test tests/test_face_tex_facs12_and_lips.py tests/test_face_tex_auricular_fit.py tests/test_face_tex_oral_recon.py tests/test_micro_groom_recon_and_compliance.py tests/test_oral_micro_groom_*.py -q`（总耗时 `< 30 s`）。

---

## 4. Phase 4 跨仓晋升交接门禁（对接 `RFC 0132`）

当 `PR-OG01 ~ PR-OG06` 全部合入且满足以下退出条件后，方可推进 `RFC 0132` 跨仓 `aether` `CurveGroomIR` v2、`fulgur`/`caelum-core` 口腔双材质与 6 类毛发分流、`asset-vault` `NEG-132-05` 入库校验：

1. `just oral-micro-groom-bench-fast` 12/12 用例全绿且 `< 30 s`，全部通过 `NEG-OG01..08`；
2. 黄金 `CurveGroomIR v2` / `OralSubPack` / `FacialPBRPack v2` JSON fixture 与 `RFC 0132 §3.1–3.2` 字段逐一对齐，零破坏现有 `FaceTexBench-v2` 与 `GNM-v3` 回归；
3. `ModestyBaseLayerGuard` 合规探针 100% 拦截私密区域生长域请求（退出码 `10`），零逃逸路径；
4. 四问反静默核对留痕签收并回写 [SYN-RFC-0082](../../SYN-RFC-0082-ORAL-AURICULAR-AND-3D-FACIAL-BODY-HAIR-RECON.md)。

---

## 5. `NEG-OG01 ~ NEG-OG08` 负面门禁追踪矩阵

| 红线编号 | 检查内容 | 落地 PR | 违例退出码 | 自动验证方式 |
|---|---|---|:---:|---|
| `NEG-OG01` | 开口帧拟合 `teeth_*` / 驱动 `tongue_*` 时眉眼与非口腔皮肤顶点位移 `< 1e-5 m`（`NEG-FT10h`） | `PR-OG03`, `PR-OG06` | `40` | `oral_recon` 逐顶点位移断言单测 |
| `NEG-OG02` | UDIM `1006` 产出独立牙釉质与牙龈黏膜掩码/材质，且牙釉质亮度严格高于牙龈 | `PR-OG03`, `PR-OG06` | `40` | 双子材质拆分与反转亮度负例单测 |
| `NEG-OG03` | 耳轮/耳垂真实射线透光厚度均值高于颅侧厚区 $\ge 0.25$，严禁常数平坦图 | `PR-OG02`, `PR-OG06` | `40` | `auricular_fit` 常数厚度负例必退 `40` |
| `NEG-OG04` | 3D 眉/睫/胡须发根距皮肤 $\le 0.4\text{ mm}$ 占比 $\ge 99\%$，睫毛穿入眼球比率 `== 0%` | `PR-OG04`, `PR-OG06` | `40` | 眼球穿模故障注入负例必拒收 |
| `NEG-OG05` | `clean_shaven -> light_stubble -> medium_beard -> full_beard` 根数与长度严格单调递增 | `PR-OG04`, `PR-OG06` | `40` | 4 档梯度单调性断言单测 |
| `NEG-OG06` | 商业模式下生长域掩码与 `ModestyBaseLayerGuard` 保护区交集 `== 0`，Stage 0 硬拦截 | `PR-OG04`, `PR-OG05`, `PR-OG06` | `10` | 私密区掩码注入必退 `10` 单测 |
| `NEG-OG07` | Fitzpatrick I–VI 6 阶肤色下 12 区皱纹/唇色/牙龈/低黑色素汗毛误差极差 $\le 1.5\ \Delta E_{2000}$ / F1 极差 $\le 0.08$ | `PR-OG01`, `PR-OG03`, `PR-OG06` | `40` | `just oral-micro-groom-bench-fast` 公平性门禁 |
| `NEG-OG08` | `--commercial-only` 禁非商用人脸/毛发权重；缺真实 GPU 后端禁 `is_mock=True` 假绿，必退 `30` | `PR-OG04`, `PR-OG05`, `PR-OG06` | `10 / 30` | 商业许可防火墙 + 断连故障注入单测 |

---

## 6. 落地进度追踪台账 (Landing Ledger)

| 序号 | 阶段 | 仓库 | 主题 | 状态 | PR / Commit |
|---|---|---|---|---|---|
| `Phase 0` | 规划立项 | `synapse` | `SYN-RFC-0082` 规范 + 本实施计划 + 文档索引注册 | ✅ Merged | `dervgen/synapse#594`, `#595` (`35ce91f`) |
| `PR-OG01` | Phase 1 | `synapse` | 12 区 FACS 皱纹 + 唇纹微置换/干湿渐变 + `FacialPBRPack v2` 扩展 | ✅ Merged | `dervgen/synapse#599` (`5235a8a`) |
| `PR-OG02` | Phase 1 | `synapse` | 侧脸 `|yaw|>=45°` 耳廓 20 点精修 + 真实反转法线射线厚度与耳道 AO | ✅ Merged | `dervgen/synapse#599` (`5235a8a`) |
| `PR-OG03` | Phase 2 | `synapse` | 开口帧 GNM 条件解冻齿龈拟合 + UDIM `1006` 双材质 + `1007` 舌乳头微结构 | ✅ Merged | `dervgen/synapse#599` (`5235a8a`) |
| `PR-OG04` | Phase 2 | `synapse` | 3D 眉/睫/胡须 + 全身汗毛/合法体毛 + `SurfacePin` + `ModestyBaseLayerGuard` 防火墙 | ✅ Merged | `dervgen/synapse#599` (`5235a8a`) |
| `PR-OG05` | Phase 3 | `synapse` | CLI `oral-groom {run,verify}` + Stage #39 `oral_auricular_micro_groom` + `wire_guard` 锁 | ✅ Merged | `dervgen/synapse#602` (`aeece36`) |
| `PR-OG06` | Phase 3 | `synapse` | `OralMicroGroomBench-v1` 12 例看板 + `just` 配方 + `RFC 0132` 晋升校验 | ✅ Merged | `dervgen/synapse#602` (`aeece36`) |

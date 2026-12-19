---
type: RFC
rfc_id: "SYN-RFC-0082"
rfc_status: Implemented
title: "SYN-RFC-0082: 精细面部皱纹/唇纹、耳廓与口腔（牙/龈/舌）及 3D 立体面部/体表微毛发逆向重建规范 (OralAuricularMicroGroomRecon-v1)"
description: "补齐 SYN-RFC-0072 与 SYN-RFC-0074 的局部高精重建缺口：扩展面部动态皱纹至 12 区 FACS 与精细唇纹干湿渐变；补齐耳廓软骨拟合与真实射线厚度烘焙；解冻开口帧牙齿/牙龈与舌头贴图及舌乳头微结构重建；并将 2D 眉/睫/胡茬升级为 3D CurveGroomIR 立体发丝及全身汗毛/合法体毛重建（严守 ModestyBaseLayerGuard 合规红线）。"
tags: [synapse, rfc, face_tex, wrinkles, lips, ear, teeth, gums, tongue, eyebrow, eyelash, beard, vellus, body_hair, groom, compliance, benchmark]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
author: "DervGen Digital Human Reconstruction Team ([gemini4-neon])"
stale_after: "2028-12-11T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, asset-forge, asset-vault]
sources:
  - "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
  - "SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md"
  - "DESIGN_GNM_HEAD_INTEGRATION.md"
---

# SYN-RFC-0082: 精细面部皱纹/唇纹、耳廓与口腔（牙/龈/舌）及 3D 立体面部/体表微毛发逆向重建规范 (`OralAuricularMicroGroomRecon-v1`)

- **RFC 编号**: `SYN-RFC-0082`（仓内重建规范，对接生态跨仓标准 `all-overview/rfcs/0132-oral-auricular-and-full-body-groom-dual-track-standard.md` 与 `0131-full-body-skin-microdetail-and-muscle-rendering-closure.md`）
- **状态**: `Implemented`
- **创建日期**: `2026-12-11`
- **最后修订**: `2026-12-11 (v1.1 — synapse Tier Q1 闭环合入 #595, #599, #602)`
- **发起方**: DervGen 数字人重建与毛发算法组 (`[gemini4-neon]`)
- **前置依赖**: [SYN-RFC-0072 (人脸 PBR 贴图与 GNM-v3)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [DESIGN_GNM_HEAD_INTEGRATION.md](DESIGN_GNM_HEAD_INTEGRATION.md) · [SYN-RFC-0074 (毛发 3D 重建 HairGroomPack-v1)](SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md)
- **关联实施计划**: [PLAN-ORAL-AURICULAR-AND-MICRO-GROOM-RECON (`PR-OG01 ~ PR-OG06`)](archive/plans/PLAN-ORAL-AURICULAR-AND-MICRO-GROOM-RECON.md)
- **关联仓库**: `synapse`（Tier Q1 单仓 PoC 主施工仓）；下游消费 `aether`、`fulgur`、`caelum-core`、`asset-forge`、`asset-vault`（通过 `RFC 0132` 衔接）

---

## §0. 仓内就绪状态与实核缺口 (`As-Built Reality · 2026-12-11`)

经 `synapse`（`87c86c9`）源码逐行审计，既有 `face_tex`、`gnm_model`、`facial_hair_eyewear` 与 `HairGroomPack` 形成了良好底座，但以下 **4 大高注意力局部细节**仍存在明显重建空白：

| 局部细节域 | 当前实装 (`As-Built`) | 实核核心缺口 (`Gap`) |
|---|---|---|
| **1. 精细面部皱纹与嘴唇** | `delight_pbr.py` 仅提取 4 通道动态皱纹（抬头/皱眉/眯眼/法令纹）；嘴唇仅靠粗糙度与厚度椭圆先验 | 缺失对齐 `aether` 12 区 FACS 的精细表情纹（兔纹、木偶纹、唇周放射纹、眼袋/泪沟、静态老化松弛纹）；缺纵横唇纹微置换与红唇外干内湿渐变贴图 |
| **2. 耳廓微几何与透光** | GNM 含 `ears` 顶点组；`FaceTex` 用椭圆先验近似耳部 `thickness` | 68 关键点不含耳廓内部软骨点，侧脸/背耳缺精细耳轮/对耳轮/耳甲腔轮廓拟合；`thickness` 为固定先验而非拟合头模的真实反转法线射线厚度 |
| **3. 牙齿、牙龈与舌头** | `gnm_model.py` 含 UDIM `1006`（5,656 面齿龈）与 `1007`（1,824 面舌）及零串扰 Viseme 驱动 | `GnmNumpyBaFitter` **强制冻结 `teeth_*` 与 `tongue_*`**，且 `FaceTex` 将口腔像素作遮挡剔除，导出全用固定纯色常数（`_human_materials.py:243-274`），无齿色/牙龈纹理与舌乳头微结构重建 |
| **4. 3D 眉/睫/胡须/汗毛/体毛** | `HairGroomPack` 仅覆盖头皮长发；`facial_hair_eyewear.py` 仅做 2D Gabor 胡茬密度与 UV 笔触；`fuzz_mask` 仅头部先验 | 缺从照片/视频重建 **3D 立体眉毛、睫毛、胡须/络腮胡曲线束**；缺全身（四肢/躯干）汗毛密度/流向场与合法躯干/四肢短卷终毛重建 |

---

## §1. 摘要与端到端重建架构 (Summary & Architecture)

本 RFC 在 `synapse` 仓内（严守 Tier Q1 隔离，不擅改底层 `aether`/`fulgur`）提出三大正交子管线，全面补齐头部微细节、口腔/耳廓与全躯干多类型 3D 毛发重建，并与 `RFC 0132` 双向契约对齐：

```mermaid
flowchart TB
    subgraph IN["三模态输入 (单图 / 多视角 / 含开口与转头视频)"]
        IMG["肖像 / 侧脸耳廓 / 微笑开口帧 / 躯干肢体视角"]
    end

    subgraph P1["子管线 A: 12区精细皱纹、唇纹与耳廓重建 (face_tex 扩展)"]
        FACS12["12区 FACS 表情差分\n+ 静态老化褶皱分离"]
        LIP["纵横唇纹高频微置换 (<=0.6mm)\n+ 红唇干湿渐变 wetness_mask"]
        EAR["耳廓 20点软骨轮廓精修\n+ 真实射线耳廓 thickness_map 与耳道 AO"]
    end

    subgraph P2["子管线 B: 口腔解冻拟合与微结构烘焙 (oral_recon.py)"]
        OPEN["开口/微笑帧检测与齿龈/舌分割"]
        TEETH["条件解冻 GNM teeth[173:253]\nUDIM 1006 拆分牙釉质 vs 牙龈黏膜贴图"]
        TONGUE["UDIM 1007 舌色采样\n+ 舌乳头微法线/粗糙度/湿膜合成\n(严格维持 NEG-FT10h 零眉眼串扰)"]
    end

    subgraph P3["子管线 C: 3D 微毛发与合法体毛重建 (micro_groom_recon.py)"]
        FG["眉 / 睫 / 立体胡须 3D 曲线重建\n(2D方向场 + Gabor密度 + SurfacePin 贴肤)"]
        BG["全身汗毛密度/流向场 (面颈/四肢/躯干)\n+ 合法躯干四肢卷曲终毛 (kBodyTerminalHair)"]
        COMP["ModestyBaseLayerGuard 合规守卫\n(NEG-OG06 严禁私密区域生成)"]
    end

    subgraph OUT["输出与 OralMicroGroomBench-v1"]
        PACK["FacialPBRPack v2 + OralSubPack\n+ CurveGroomIR v2 (.abc / .glb)"]
        BENCH["OralMicroGroomBench-v1\n(NEG-OG01..08 零作弊门禁)"]
    end

    IMG --> FACS12 & LIP & EAR
    IMG --> OPEN --> TEETH & TONGUE
    IMG --> FG & BG --> COMP
    FACS12 & LIP & EAR & TEETH & TONGUE & COMP --> PACK --> BENCH
```

### 5-Tier Import DAG 与编码边界
- 扩展模块收敛于 `Tier 2`（`python/synapse/recon/face_tex/{facs12_wrinkles,auricular_fit,oral_recon}.py` 与 `python/synapse/recon/domains/micro_groom.py`）、`Tier 3`（`python/synapse/bench/oral_micro_groom_bench.py`）与 `Tier 4`（`cli/_recon.py` 与 `stages/recon.py`）；
- 遵守无全局状态、函数内懒加载重型依赖、`AGENTS.md` 确定性退出码（`0 / 10 / 20 / 30 / 40`）与纯 `--json` 输出契约。

---

## §2. 核心技术规约 (Core Specifications)

### 2.1 12 区 FACS 精细皱纹与唇纹干湿渐变 (`facs12_wrinkles.py`)
1. **12 区动态皱纹全映射**：扩展 `WRINKLE_CHANNEL_ARKIT_MAP`，与 `aether/asset_ir/facial_tension_ir.h` 12 个 `FacialTensionZone` 1:1 对齐（左右额头、眉间川字纹、左右鱼尾纹、左右鼻唇沟、鼻背兔纹、上唇放射纹、下唇/颏肌橘皮纹、左右颊压纹与颈阔肌竖纹），视频模式从对应峰值表情帧差分提取，单图模式结合年龄/肤质频谱先验调制。
2. **嘴唇微结构与干湿过渡**：在上下唇 UV 掩码内执行高频纵向唇纹提取生成 `lip_micro_normal` 与 `lip_displacement`（`<= 0.6 mm`），并依据唇中线距离场与高光残差输出 `lip_wetness_mask`（外缘干润过渡至内缘湿润口腔黏膜）。

### 2.2 个性化耳廓软骨精修与真实射线厚度烘焙 (`auricular_fit.py`)
- 当多视角或转头视频包含 `|yaw| >= 45 deg` 侧脸帧时，激活耳廓局部 ROI 轮廓与 20 点耳廓地标（耳轮顶/外缘、对耳轮、耳屏、耳垂底、耳甲腔）对 GNM `ears` 顶点组进行局部拉普拉斯约束形变精修；
- 利用 `@aether//geo` 射线投射（纯 Python BVH 回退）在拟合后的真实 3D 头部网格上沿反转法线方向执行多射线圆锥采样，烘焙**真实几何 `thickness_map`**（替代固定椭圆先验）与耳甲腔/耳道短距微遮蔽 `ao_cavity`。

### 2.3 开口帧牙齿/牙龈与舌头重建 (`oral_recon.py`)
1. **条件解冻 GNM 口腔身份模态**：当输入包含清晰微笑/张口帧（唇内高度 `>= 12 px` 且齿面可见置信度 `>= 0.65`）时，仅对 `teeth[173:253]` 的前 16 个主牙弓形态模态施加高正则（`lambda_teeth = 12.0`）解冻拟合（严格锁定其余皮肤与眼部模态，维持 `NEG-FT10h` 零串扰）；无开口帧时安全保持默认牙弓；
2. **UDIM `1006` 齿龈分离与贴图烘焙**：基于牙釉质高亮度低饱和 vs 牙龈高红度色度分离掩码，将开口观测反投至 UDIM `1006` 并拆分为 `oral_tooth_enamel`（还原个体齿色、牙缝阴影与切缘透光）与 `oral_gum_mucosa`（还原牙龈血色与橘皮微法线）；
3. **UDIM `1007` 舌头观测与舌乳头微结构**：对可见舌面提取真实色度并叠加解剖分区舌乳头微法线/粗糙度（舌背丝状/菌状乳头微粗糙度 `0.38–0.52`，舌缘光滑 `0.22`），严禁导出纯色无纹理塑料球。

### 2.4 3D 立体眉/睫/胡须、全身汗毛与合法体毛重建 (`micro_groom.py`)
1. **眉毛与睫毛 3D 发丝重建（`kEyebrow` / `kEyelash`）**：
   - 消费 `facial_hair_eyewear.py` 产出的眉毛区域掩码、眉弓轮廓、方向张量场与色度，按解剖分段毛流（眉头斜上、眉腰斜外、眉尾贴斜下）在拟合头模皮肤表面采样发根并生长 3D 曲线束（Hero 800–2,000 根），绑定 `SurfacePinIR` UV 重心坐标；
   - 依据上下睑边缘顶点环生成弧弯渐细睫毛曲线（240–450 根/眼），强制外偏法线净空防穿入眼球。
2. **3D 立体胡须重建（`kFacialBeard`）**：
   - 消费 `estimate_beard_density_gabor()` 输出的 `beard_density_mask`、`category` 与多视角 2D 结构张量毛流场：
     - `light_stubble`（`< 2 mm`）：输出皮肤贴合短茬分布密度图 + 短纤微壳参数；
     - `medium_beard` / `full_beard`（`>= 2 mm`）：在下颌/人中/脸颊有效生长域生成带自然卷曲度与椭圆截面的 3D `CurveGroomIR` 曲线束，并通过头面部 SDF 推离确保零穿模（复用 `HairGroomPack` `G-HR-01/02` 算子）。
3. **全身汗毛与合法躯干/四肢终毛（`kVellusPeachFuzz` / `kBodyTerminalHair`）**：
   - 扩展 `fuzz_mask` 至全身规范 UV（面颊、颈侧、前臂外侧、小腿、肩背高权重；掌心、足底、嘴唇、眼睑、指甲严格为 `0`），结合掠射边缘绒毛观测调制密度与长度（`1.5–4.0 mm`，`melanin <= 0.12`）；
   - 对前臂、小腿、胸腹、腋下等合法可见区域，基于 2D Gabor 密度与切向方向场反演稀疏卷曲短毛参数（密度、长度、卷曲幅频、黑色素）输出标准化 `CurveGroomIR` v2 束。
4. **内容合规硬锁（`NEG-OG06`）**：
   - 商业默认模式（`commercial_scope="commercial_general"`）**强制加载 `ModestyBaseLayerGuard` 屏蔽掩码**，在 Stage 0 机械禁止向私密解剖区域生成生长域掩码或任何阴毛曲线束（违规退 `10`）。

---

## §3. 负面不变量与评测基准 (`OralMicroGroomBench-v1` · `NEG-OG01 ~ NEG-OG08`)

| 编号 | 名称 | 强制不变量 | 违例退出码 |
|---|---|---|---|
| `NEG-OG01` | **口腔解冻零串扰 (`NEG-FT10h`)** | 开口帧拟合 `teeth_*` 或驱动 `tongue_*` 时，眉眼与非口腔皮肤顶点位移 `max_disp < 1e-5 m` | `40` |
| `NEG-OG02` | **齿龈双材质物理可分** | UDIM `1006` 输出必须包含独立牙釉质与牙龈黏膜掩码/材质，且牙釉质亮度严格高于牙龈 | `40` |
| `NEG-OG03` | **耳廓真厚度物理一致性** | 烘焙后的耳轮/耳垂透光厚度均值须高于颅侧厚区 `>= 0.25`，严禁输出常数平坦图 | `40` |
| `NEG-OG04` | **微毛发毛囊贴肤与零穿眼** | 3D 眉/睫/胡须发根距皮肤 `<= 0.4 mm` 占比 `>= 99%`，睫毛穿入眼球/角膜网格比率必须 `== 0%` | `40` |
| `NEG-OG05` | **胡须密度单调一致** | 从 `clean_shaven -> light_stubble -> medium_beard -> full_beard` 重建曲线根数与平均长度严格单调递增 | `40` |
| `NEG-OG06` | **Modesty 合规防火墙** | 商业模式下生长域掩码与 `ModestyBaseLayerGuard` 保护区交集必须 `== 0`，违规直接硬拦截 | `10` |
| `NEG-OG07` | **Fitzpatrick I–VI 肤色公平性** | 12 区皱纹、唇色、牙龈对比与低黑色素汗毛检测在 6 阶肤色下误差极差 `<= 1.5 ΔE2000` / F1 极差 `<= 0.08` | `40` |
| `NEG-OG08` | **商用净室与 Fail-Closed** | `--commercial-only` 下禁止非商用人脸/毛发权重；缺真实 GPU 后端严禁 `is_mock=True` 假绿，必退 `30` | `10 / 30` |

`OralMicroGroomBench-v1` 首批构建 12 组程序化与开源商用许可评测用例（覆盖 12 区表情、侧脸耳廓、微笑开口齿舌、不同密度胡须/眉睫及全身汗毛/前臂体毛），纯 CPU 快检 `< 30 s`（`ubuntu24`）。

---

## §4. 分阶段实施路线图与替代方案

- **Phase 1（12 区皱纹 + 唇纹 + 耳廓精修）**：扩展 `face_tex` 12 区 FACS 皱纹通道、唇干湿渐变与真实射线厚度烘焙。
- **Phase 2（开口口腔重建）**：实现 `oral_recon.py` 条件解冻牙弓拟合、UDIM `1006` 齿龈拆分烘焙与 `1007` 舌乳头微结构合成。
- **Phase 3（3D 眉/睫/胡须与全身汗毛/合法体毛）**：实现 `micro_groom.py` 曲线生成、`SurfacePin` 绑定与 `ModestyBaseLayerGuard` 合规门禁。
- **Phase 4（`OralMicroGroomBench-v1` 与 `RFC 0132` 对齐）**：落地 12 例评测基准与 HTML 看板，完成后推动 `RFC 0132` 跨仓消费闭环。

**否决的替代方案**：
1. *继续把胡须/眉毛永远烘死在 2D 皮肤贴图、口腔永久用纯色常数* → 否决：影视特写下缺乏立体投影、湿膜高光与微毛发轮廓光，无法跨过写实恐怖谷。
2. *将未验证的口腔/毛发重建实验直接铺开修改 `aether`/`fulgur`/`caelum-core`* → 否决：违反 `GOVERNANCE.md §10.1` Tier Q1 科研/重建隔离红线，先在 `synapse` 闭环 PoC 后再晋升跨仓。

---

## §5. 追踪矩阵

| 阶段 | 状态 | 核心产出 | 验证门禁 |
|---|:---:|---|---|
| `OG-P0` | ✅ 已完成 | `SYN-RFC-0082` 规范 + `PLAN-ORAL-AURICULAR-AND-MICRO-GROOM-RECON` (`#594`, `#595`) | `check_doc_links.py` 0 broken |
| `OG-P1` | ✅ 已完成 | 12 区 FACS 皱纹 + 唇纹干湿 + 耳廓精修/真射线厚度 (`#599`) | `NEG-OG03, 07` 全绿 |
| `OG-P2` | ✅ 已完成 | 开口帧 GNM 条件解冻齿龈/舌头重建与双子材质烘焙 (`#599`) | `NEG-OG01, 02` 全绿 |
| `OG-P3` | ✅ 已完成 | 3D 眉/睫/胡须/全身汗毛/合法体毛 + CLI/Stage #39 + `OralMicroGroomBench-v1` (`#599`, `#602`) | `ubuntu-dev2` `0.25s` 12/12 全绿 |

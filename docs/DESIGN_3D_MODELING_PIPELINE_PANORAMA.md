---
type: Design
design_id: "SYN-PANORAMA-3D-PIPELINE"
title: "DESIGN: Synapse 3D 建模与重建全景流水线架构设计 (Static · Dynamic · Multi-Precision Panorama)"
description: "统合 Synapse (Layer 2.5) 静态多品类/高定资产建模、写实人脸 PBR 与 GNM-v3、毛发曲线/发片、动态 4D 视频数字孪生与 HY-Motion/可微闭环、可控形态迁移、P0-P3 四档精度体系、双轴评估与防作弊门禁、RL/RSI 自演进飞轮及未来演进路线的全景设计文档。"
tags: [synapse, design, 3d_modeling, pipeline, panorama, static, dynamic, precision, pbr, evaluation]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-13"
stale_after: 2027-12-11T00:00:00Z
related_repos: [synapse, aether, wgp, fulgur, caelum-core, forgekit, foundary, asset-vault, grand-studio]
sources:
  - resource: "../ARCHITECTURE.md"
    title: "Synapse 系统架构与跨文档对齐总纲 (SSOT)"
  - resource: "DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md"
    title: "公共骨架 + 品类特化插件多品类 3D 重建架构设计"
  - resource: "SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md"
    title: "SYN-RFC-0071: ReconBench-v1"
  - resource: "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
    title: "SYN-RFC-0072: FaceTexRecon-v1 (含 GNM-v3)"
  - resource: "SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md"
    title: "SYN-RFC-0073: CoutureHeroSynth-v1"
  - resource: "SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md"
    title: "SYN-RFC-0074: HairGroomPack-v1"
  - resource: "SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md"
    title: "SYN-RFC-0075: HY-Motion 1.0 Text-to-Motion"
  - resource: "DESIGN_OMNIMORPH_ASSET_MORPHING.md"
    title: "RFC 0124: OmniMorph-Forge"
---
# Synapse 3D 建模与重建全景流水线架构设计 (`Static · Dynamic · Multi-Precision Panorama`)

> **基线对齐说明**：本文档基于 `synapse` 当前 `main` 架构与落地基线编写（总纲见 [ARCHITECTURE.md](../ARCHITECTURE.md) 与 [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)），从**任务形态（静态 / 垂类专项 / 动态 4D 与动作 / 可控形态迁移）**、**精度与合规档位（P0–P3）**、**各环节核心技术栈**、**双轴量化评估与防作弊门禁**、**L0–L2 分流与 RL/RSI 演进飞轮**以及**现行缺口与未来演进路线**六个维度提供统一工程视图。

---

## 1. 系统定位与五项架构铁律

`synapse` 位于 DervGen 生态 **Layer 2.5（面向电影与游戏的 AI 原生 3D 资产构建流水线算法核、无状态推理容器执行核、受控单卡 GPU 侧车与 3D 资产评测基准）**，聚焦将前沿 AI 进展（`TRELLIS.2-4B`、`Direct3D-V3`、`Hi3DGen`、`Part3D`、`MapAnything`、`MeshAnythingV2`、`GNM-v3`、`Marigold-IID`、`AllTracker`、`Kimodo`、`HY-Motion 1.0`、`UniRig`、`Qwen4`、`DeepSeek-V4.1` 等）组织为可交付的 3D 资产构建流水线，并在流水线中按需综合调用下层经典确定性算法与渲染核（目标收敛总纲见 [design-synapse-v9-ai-3d-asset-core.md](design-synapse-v9-ai-3d-asset-core.md) 与 [PLAN-0239](plan-synapse-ai-3d-asset-core-rearchitecture.md)）。

1. **AI 流水线与经典核/中间语言/交互工具的四向硬边界（`NG-7` / `PLAN-0239`）**：
   - 传统经典确定性算法（流形修复、精确布尔、Quad 重拓扑、UV 展开、LOD、CoACD 碰撞体、Cage 烘焙、骨骼 IK、物理仿真、ACEScg 色彩与实时/离线双轨渲染）全部归属 **`aether` / `fulgur` / `caelum-core`**，`synapse` 组合调用而不重复实现；
   - 描述**场景、空间定位、镜头、世界设定与情节**的中间语言库统一归属 **`wgp` (Layer 0.5)**，`synapse` 大模型直接建模（`WGP-Geo`）原生消费 `wgp` 契约；
   - 全部交互式 3D 编辑工具、视口审阅、MCP 会话控制与 HITL 审批归属 **`forgekit` 及其上层工坊宿主**（`grand-studio` [已依 RFC 0152 整合原 `asset-forge` / `scene-forge` / `film-studio` / `avatar-stage` / `loreforge` 为 `packages/workshop-*`]、`kalpa`）。
2. **无状态单步执行与算力解耦（`R-GO-01` / `R-OPS-04` / `RFC 0116`）**：所有建模流水线以纯 Python SDK、单次退出的无状态 CLI / `JobBundleWorker`（40 个已注册 Stage）或受控于 Go `foundary` 的薄单卡推理侧车（`python/dervgen_serving/`）运行；多阶段 DAG 编排与队列归 Go `render-farm`/`foundary`，闭源云端大模型仅走 HTTP 代理（零本地 GPU 槽位）。
3. **双轨许可与地域防火墙（`NEG-RB01` / `NEG-FT01` / `NEG-HM01`）**：由 [profiles.py](../python/synapse/models/profiles.py) 与 [provider_router.py](../python/synapse/orchestration/provider_router.py) 强制执行 `commercial_only`、EU-27/UK/GB/KR 地域隔离、MAU 上限及无条件反蒸馏防火墙。
4. **跨仓双轨互验与白模防呆（`NG-3` / `RFC 0044`）**：重拓扑、BVH、流形校验、精确布尔与色彩度量收敛至 Layer 0 `@aether//geo` / `@aether//metrics`，Python 端仅保留轻量确定性 Reference Oracle；严禁 `< 1500` 顶点或无铰接四肢的粗白模直接反投视频纹理。
5. **Fail-Closed 与零静默假绿（`R-GOV-03`）**：缺 GPU 服务/权重严格退码 `30`，契约/SPDX 违规退码 `10`，资产缺失或哈希不一致退码 `20`，门禁不达标或 `900s` HITL 熔断退码 `40`，奖励作弊/退化/物理发散退码 `60 / 61 / 62`。

---

## 2. 全景总览图：多类型 × 多精度 3D 建模架构

```mermaid
flowchart TB
    subgraph IN["1. 多模态输入与契约路由层"]
        IN_S["静态输入: 单图 / 多视角图 / 概念文本 / 环绕白模图"]
        IN_D["动态输入: 单目或双目视频 / FGPP 15通道 EXR / 动作文本"]
        IN_M["修改输入: 已有 3D 供体资产 + 参考图或局部缺陷清单"]
        SPEC["声明式契约路由: AssetReconSpec / FaceTexConfig / CoutureAssetSpec / MorphTargetSpec"]
        IN_S --> SPEC
        IN_D --> SPEC
        IN_M --> SPEC
    end

    subgraph ROUTE["2. 合规防火墙、算力编排与精度档位选择"]
        POLICY["许可与合规防火墙: commercial_only / EU-27与MAU检查 / 反蒸馏门禁"]
        TIER["精度与成本档位: P0 CPU基线 / P1 实时游戏 / P2 影棚高定 / P3 研究SOTA上限"]
        SPEC --> POLICY --> TIER
    end

    subgraph PIPES["3. 四大核心建模流水线簇"]
        P_STAT["轨道 A · 静态多品类与高定资产建模\nCommon Backbone + 4 DomainPacks + CoutureHeroSynth"]
        P_FACE_HAIR["轨道 B · 高精人物局部专项建模\nFaceTexRecon-v1 (GNM-v3/OpenPBR人脸) + HairGroomPack (曲线与发片)"]
        P_DYN["轨道 C · 动态 4D 数字孪生与动作重建\nReconPipeline + 防滑IK + HY-Motion + Mitsuba/Analytic可微闭环"]
        P_MORPH["轨道 D · 可控形态迁移与局部手术刀精修\nOmniMorph-Forge (5路由) + LocalRefinement (512x512瓦片缝合)"]
        TIER --> P_STAT
        TIER --> P_FACE_HAIR
        TIER --> P_DYN
        TIER --> P_MORPH
    end

    subgraph EVAL["4. 双轴量化评估、物理仿真与防作弊硬门禁"]
        AX1["Axis 1 · 有参考 GT 对比\nSim3配准 Chamfer / HD95 / F-Score / 重渲染 / W-MPJPE / UV Delta E00"]
        AX2["Axis 2 · 无参考资产健康与物理校验\n双轨流形水密 / QuadScore / ZMP与MuJoCo仿真 / Visual-JEV & FaceJevCritic"]
        GATE["不可覆盖硬门禁与 NEG 红线\nNEG-RB01~07 / NEG-FT01~10 / NEG-HM01 / 退出码 0,10,20,30,40,60,61,62"]
        P_STAT --> AX1
        P_FACE_HAIR --> AX1
        P_DYN --> AX1
        P_MORPH --> AX1
        P_STAT --> AX2
        P_FACE_HAIR --> AX2
        P_DYN --> AX2
        P_MORPH --> AX2
        AX1 --> GATE
        AX2 --> GATE
    end

    subgraph EVOL["5. L0-L2 智能分流与 RL/RSI 自演进飞轮"]
        L0["L0 自动入库: asset-vault OpenUSD/GLB"]
        L1["L1 确定性自愈: MeshOpt-Pipe / RootSnap / 对称修复"]
        L2["L2 HITL 人工精修: 15分钟熔断 + CommandIR 回收"]
        RSI["三层演进飞轮: 日级Recipe消融 -> 周级M-DPO与Flow-GRPO -> 月级基座替换"]
        GATE -->|"Pass"| L0
        GATE -->|"可自愈"| L1
        L1 -->|"复检通过"| L0
        L1 -->|"超限升级"| L2
        L2 -->|"Preference & PRM"| RSI
        L0 -->|"20%黄金锚点"| RSI
        RSI -.->|"单调晋级门禁 promotion_gate"| P_STAT
        RSI -.->|"权重与配方更新"| P_DYN
    end
```

---

## 3. 分类体系：按任务类型与精度档位划分

### 3.1 按建模类型划分（四大流水线簇）

| 建模大类 | 核心输入 | 几何与材质表达 | 主责模块与规范 | 典型产出物 |
|---|---|---|---|---|
| **A. 静态通用与多品类资产** | 单图 / 多视角 / 环绕白模图 / 文本 | 水密实体（`generic_rigid`）、开放薄壳（`apparel`）、带内腔镜像装配体（`footwear`）、微距高亏格分件（`jewelry` / `couture`） | [recon/domains/](../python/synapse/recon/domains/__init__.py) · [couture/synth.py](../python/synapse/couture/synth.py) (`SYN-RFC-0071 / 0073`) | 分件 `.glb`、`extras.openpbr`、`KHR_materials_*`、`wearable_anchor.json` |
| **B1. 写实人脸 PBR 贴图与头模** | 单图 / 多视角 / 单目表情视频 | 规范 UV（`gnm_v3` 7-UDIM `Apache-2.0` / `dervgen_head_v1` / `mpfb2_head` / `metahuman_compat` / `flame_2023`）+ 10+1 通道 OpenPBR + 口腔眼眸 + `ARKit52`/`Viseme15` | [recon/face_tex/pipeline.py](../python/synapse/recon/face_tex/pipeline.py) · [gnm_model.py](../python/synapse/recon/face_tex/gnm_model.py) (`SYN-RFC-0072`) | `albedo` / `normal` / `micro_normal` / `roughness` / `thickness` / `wrinkle_maps` / `iris_detail` + 16F EXR / 7-Primitive GLB |
| **B2. 影视/实时毛发建模** | 单图 / 多视角 + 头皮代理 | 非水密表达：1D 空间曲线束（`strand_curves`）或分层半透明发片（`hair_cards`）+ Marschner 光学 | [domains/hair_groom.py](../python/synapse/recon/domains/hair_groom.py) (`SYN-RFC-0074`) | `.abc` 曲线束或 `.glb` 发片 + Flow/Alpha 贴图 |
| **C. 动态 4D 数字孪生与动作生成** | 单目/多视角实拍视频 + 可选 FGPP EXR / 深度 / Mask / 动作文本 | 时变 6-DoF 相机 + `Humanoid53`/`Humanoid65`/`SMPL-22` 骨骼 + `o6dp` 201D 编解码 + 防滑 IK + 动态交互/15-Viseme 口型 + 可微反演 PBR + 3DGS | [recon/pipeline.py](../python/synapse/recon/pipeline.py) · [hymotion_codec.py](../python/synapse/mocap/hymotion_codec.py) · [recon/loop/](../python/synapse/recon/loop/closed_loop_runner.py) (`SYN-RFC-0060 / 0062 / 0075`) | `.usda` OpenUSD、绑骨动画 `.glb`、`KHR_gaussian_splatting` (`.glb`/SPZ) |
| **D. 供体形态迁移与局部精修** | 已有 3D 供体 + 参考图/文本/局部缺陷热区 | 双层几何/UV 冻结约束下的 5 路由形变（`M1-A..D`, `M2`）+ `512x512` 解剖瓦片融合缝合 | [morph/](../python/synapse/morph/__init__.py) · [refine/pipeline.py](../python/synapse/refine/pipeline.py) (`RFC 0124 / SYN-RFC-0061`) | 局部保持/结构迁移后的 `.glb`、无缝修复视频序列 |

---

### 3.2 按精度与算力合规档位划分（Tier P0 – Tier P3）

| 档位 | 目标定位 | 几何与拓扑规格 | 贴图与材质规格 | 典型算法与模型组合 | 商业合规与典型耗时 |
|---|---|---|---|---|---|
| **P0 · 极速确定性基线**（`cpu_classical` / `VisualHull-SDF`） | 零 GPU CI 回归、快速结构预览、数学下界基线 | 向量化轮廓刻蚀（`grid_res=42`）+ 轻量 PCA 3DMM / 纯 NumPy LBS；可叠加 `full_classical` 拓扑焊接 | 解析 Huber SH2 去光照 + 对称/Poisson 补洞 + 经典物理 PBR 推导（`256–1024px`） | `VisualHull-SDF`、`cpu_gnm` / `cpu_classical`、解析 `AnalyticUV`、零 MuJoCo 解析 `ZMP` | 100% 商用（`Apache-2.0`），CPU `< 0.2s ~ 20s` |
| **P1 · 实时引擎级**（`game_ready` / 实时预览） | 实时渲染引擎（`fulgur`）、批量预生成、实时数字人预览 | `12k–50k` 三角面；`MeshOpt-Pipe: game_ready` QEM 简面；毛发走 `hair_cards` 分层发片 | `1K–2K` PNG PBR（Albedo/Normal/Roughness/Metallic/AO）+ Toksvig 粗糙度抗闪烁 + 16px Gutter | `InstantMesh`、`TripoSG 1.5B`、`TRELLIS v1`、`Hunyuan3D-2mini-Turbo`、`MediaPipe + OpenSkin 2K` | 商用轨优先（`InstantMesh`/`TripoSG`/`TRELLIS`），L4 单卡 `4s ~ 15s` |
| **P2 · 影棚与高定英雄级**（`gpu_commercial` / `sculpt_quad` / `CoutureHeroSynth`） | 电影近景、数字人主资产、高定走秀 T 台（`caelum-core` Lookdev） | `50k–300k` 面或 `MeshOpt-Pipe: sculpt_quad`（40° 特征边锚定 + `QuadFlow` 四边面）；`gnm_v3` 7-UDIM `35,324` 面人头；`strand_curves (.abc)` | `2K–4K` 16F OpenEXR（`ACEScg`）+ 分件 `OpenPBR`（色散/各向异性/双叶皮肤 SSS/动态 `ARKit52` 皱纹）+ 可选 `VDM 8K` | `FLUX.1 [dev]` + `SAM2/BiRefNet` + `TRELLIS.2-4B` (`CuMesh`) / `Hi3DGen` + `gnm_v3` + `IC-Light`/`OpenDelight` + `ControlNet-UV` + `Nano Banana` 局部/4K细节增强 | 100% 商用合规（`commercial_only=True`），L4/A100 `10s ~ 数分钟` |
| **P3 · 学术 SOTA 与社区受限轨**（`gpu_sota_research` / 受限社区模型） | 内部画质标杆、研究对标、特定合规隔离场景 | 4 视角真立体 / 12 视角前馈点云 Screened Poisson / `VHAP-FLAME 2023` 光度 BA | `DiffusionRenderer (Cosmos 7B)` 逆向 PBR、`FFHQ-UV`、`HiFi3D++` 4K 皮肤反射率 | `Hunyuan3D-2mv-Turbo`、`VGGT-1B`、`DUSt3R+SAM2`、`GVHMR`、`HY-Motion 1.0`、`MICA/SMIRK`、`ArcFace R100` | ❌ 非商用或带地域/MAU/反蒸馏限制（`NEG-FT01/RB01/HM01` 拦截），A100 跑标杆 |

---

## 4. 各类建模流水线详图与阶段技术拆解

### 4.1 轨道 A：静态多品类与高定英雄资产建模（Common Backbone + DomainPacks + Couture）

```mermaid
flowchart LR
    S0["S0 契约与尺度锁\nAssetReconSpec / CoutureAssetSpec\nSPDX白名单 + 公制包围盒 + 槽位代理"] --> S1
    S1["S1 前处理与视角准备\n经典: alpha_crop_center / D65曝光\n神经: BiRefNet / SAM2抠像 + MV扩视或FLUX/NanoBanana参考图"] --> S2
    S2["S2 品类路由 3D 重建\ngeneric_rigid: TRELLIS.2 / Hi3DGen / VGGT / Hunyuan3D-2mv\napparel: 开放壳+刚柔拆件 / 2D纸样\nfootwear: 单左脚生成+X轴镜像+鞋楦挖腔\njewelry: 微距扩视+切面宝石/链环混编"] --> S3
    S3["S3 逆向去光照与分件 OpenPBR\nDiffusionRenderer / MV-Adapter+IC-Light\n写入 KHR_materials_* 与 extras.openpbr"] --> S4
    S4["S4 @aether//geo 精修与槽位配准\nMeshOpt-Pipe: 贴地/剔内壳/Taubin/Quad重拓扑/QEM\nHighHeelFootIK / 穿模松弛 / 16px Gutter"] --> S5
    S5["S5 跨渲染器交付\nfulgur 实时GLB / caelum-core 路径追踪OpenPBR"]
```

**关键阶段技术与工程落地要点**：
1. **可插拔前处理（[preprocess.py](../python/synapse/recon/preprocess.py)）**：
   * 包含 7 个经典 CV 算子（`alpha_crop_center` 同步精确更新针孔内参 `fx/fy/cx/cy`）与 5 个 Fail-Closed 神经算子（`rembg_birefnet`, `sam2_mask`, `mv_expand_zero123`, `sr_upscale_2x`, `intrinsic_delight_pre`）。
   * **多模型输入规范差异**（`ReconBench-v1` 实测锁定）：`TRELLIS` 需黑底 Alpha 乘积 `518x518`（Z-up 输出由 `align_mesh_to_gt` 转 Y-up）；`Hunyuan3D` 与 `TripoSG` 需白底 RGB，且 `TripoSG` 严禁对高瘦人体紧凑裁剪（需 `pad_ratio >= 0.25` 防截腿幻觉）；`TRELLIS.2-4B` 必须锁定 `transformers==4.57.6` 并编译 `o-voxel + FlexGEMM + CuMesh`，禁用 `spconv`。
2. **品类特化插件（[recon/domains/](../python/synapse/recon/domains/__init__.py)）**：
   * **`GenericRigidPack`**：默认 2-流形水密闭合；对树叶、薄壳器皿等开放表面开启 `open_surface_allowed`（`NEG-RB06`）。
   * **`ApparelPack`**：强制 `open_surface_allowed`，保护领口/袖口/下摆开放边界环不被封口；刚性五金拉链/扣件与柔性布料分 Prim 导出并基于人体 Proxy 松弛防穿模。
   * **`FootwearPack`**：只生成单侧左脚高精度网格与分件（鞋面/鞋跟/钻扣/内底），经 `mirror_mesh_x()` 确定性镜像右脚（同步翻转面绕序与切线手性），对齐标准鞋楦 SDF 挖腔与 `HighHeelFootIK` 跟高/跖屈角。
   * **`JewelryPack`**：高倍率微距输入 + 艺术托架神经生成 + 参数化切面宝石/咬合链环混编，防止 `0.3–1.5 mm` 微结构粘连并强制去高光。
3. **高定英雄资产与分件 OpenPBR（[couture/synth.py](../python/synapse/couture/synth.py)）**：在 S3/S4 为 14 类高定单品注入真实物理参数（水晶 `ior=1.74, dispersion=0.038`，钻石 `ior=2.42, dispersion=0.044`，薄壁透射欧根纱 `thin_walled=true`，真丝各向异性 `anisotropy_strength=0.65`，羊毛毡 `sheen_weight=0.85`）。

---

### 4.2 轨道 B1 & B2：写实人脸 PBR 贴图与毛发专项建模

#### B1. 写实人脸 10+1 通道 OpenPBR 贴图与 GNM-v3 头模管线（`FaceTexRecon-v1`）

```mermaid
flowchart LR
    F1["Stage 1 摄取与双库分流\n单图 / 多视角 / 视频\nMediaPipe 478点 + SegFormer 19类遮挡剔除\nYaw x Pitch分桶 -> Neutral Bank 与 Expression Bank"] --> F2
    F2["Stage 2 参数化 3D 头部拟合\n商用SOTA轨: Google GNM-v3 (Apache-2.0, 4关节LBS+活跃子空间BA)\n经典商用轨: PCA 3DMM (dervgen_head_v1)\n研究轨: MICA/SMIRK + VHAP多帧光度FLAME BA"] --> F3
    F3["Stage 3 可见性加权 UV 烘焙\nZ-Buffer自遮挡 + cos^alpha掠射衰减\n拉普拉斯金字塔融合 + StaticUVRasterCache 加速 + 视频亚像素SR"] --> F4
    F4["Stage 4 去光照、盲区补全与 10+1 PBR\n去光照: 正半球SH2色团约束 / IC-Light / DiffusionRenderer\n盲区补全: 对称Poisson 或 ControlNet-UV/NanoBanana (硬锁高置信可见区)\nPBR分解: Albedo / Normal / MicroNormal / Roughness(Toksvig) / SSS / Fuzz / ARKit52皱纹 / 去高光虹膜"] --> F5
    F5["Stage 5 跨拓扑迁移与 7-UDIM 打包\nUVTransferLUT (BVH+k=12重心) + 切空间法线旋正 + 16px Gutter\n输出 MaterialIR v2 + 16F EXR + 7-Primitive 口腔眼眸 GLB"]
```

* **`Google GNM Head v3.0` (`Apache-2.0`) 集成亮点**：[gnm_model.py](../python/synapse/recon/face_tex/gnm_model.py) 与 [gnm_rig_bridge.py](../python/synapse/recon/face_tex/gnm_rig_bridge.py) 落地了商用合规 SOTA 人头拓扑（`17,821` 顶点、`35,324` 面、4 关节 LBS + Pose Correctives、7-UDIM `1001–1007` 口腔/牙齿/舌/眼眸分件及 `Viseme15/ARKit52 <-> GNM 383` 隔离块驱动），使商用轨无需依赖非商 `FLAME 2023` 即可获得完整口腔眼眸结构。
* **2K/4K 通用图像生成大模型（如 Nano Banana 3 / `gemini-nano-banana-3`）在贴图链路中的四个精准补强位**（API 边界与采纳审查详见 [review-nano-banana3-practices-and-adoption.md](review-nano-banana3-practices-and-adoption.md)）：
  1. **Stage 1 前置补全与扩视**：概念人像单图生成多视角均匀漫射光视图（强制 **Reset Context 单轮锚定** 或 4K `2×2` 同屏切格防跨视角色偏）；戴眼镜/重刘海输入先做 2D 遮挡预去除。
  2. **Stage 4A 盲区 UV Inpaint（防御性 `<= 2K` 两段式 + 代码硬锁）**：挂接于 [delight_pbr.py](../python/synapse/recon/face_tex/delight_pbr.py) 的 `face_uv_inpaint` 推理接口，先在 `<= 2K` 下通过 `v1beta` Hard-Mask（`ImageContent.annotations` `image_metadata` `base_image`+`mask`，EXIF 对齐无损 PNG）补全耳后、下颌底、遮挡孔洞，取回后**必须由代码级硬锁高置信可见区**（`visibility_mask >= visible_protect_threshold`，`np.where` 强覆写，保证 `NEG-FT03` 可见区色差漂移 `<= 1.5`，绝不盲信单次编辑掩码外 100% 像素恒等）+ 边界 LAB 匹配，再按需经 `generation_config.image_config={"task": "upscale"}`（纯图像输入、禁 `prompt`/`aspect_ratio`/`tools`）升至 4K。
  3. **Stage 4B 高频微细节残差注入（最优落地路径）**：由生成模型将局部 1K 贴图重绘为 4K 皮肤毛孔/织物微结构后（对比 `thinking_level="medium"` vs `"high"` 防塑料蜡像平滑，严禁 `"low"`），**仅抽取高通高频残差**写入 `micro_normal`（`coat_normal_map`）、`displacement` 与 `ao_cavity`，避免覆盖 `albedo` 低频色彩导致肤色偏差或五官身份漂移。
  4. **Stage 4B/扩展 局部子贴图与外观变体**：用于低清虹膜去角膜高光补全（`extract_eye_iris_subpack`）、发丝 Alpha 卡（优先采用 `v1beta` Layer Decomposition `response_format.background="auto"` + `"do not re-center or crop"` 替代直出透明底以规避 Alpha Halo 灰边渗色）及战损/妆容/衰老 Delta 差分图层生成。

#### B2. 影视/实时毛发建模（`HairGroomPack-v1`）

```mermaid
flowchart LR
    H0["S0 非水密契约锁\n拒绝 watertight_mesh\n锁定 strand_curves 或 hair_cards"] --> H1
    H1["S1 2D 方向场提取\nextract_hair_orientation_map\n结构张量切线图 + 置信度图"] --> H2
    H2["S2-S3 曲线重建与 Marschner 光学\nHairStep / NeuralHaircut / Perm / GaussianHaircut\n注入 melanin / ior=1.55 / 双粗糙度"] --> H3
    H3["S4 头皮配准与发片烘焙\n头皮根部吸附 + HatCrownSuppressionSDF 避让\n按需 bake_strands_to_hair_cards 烘焙发片"] --> H4
    H4["S5 硬门禁与 L1 自愈\nG-HR-01~05 一票否决 + snap_roots / push_outside_sdf / 剪飞丝"]
```

---

### 4.3 轨道 C：动态 4D 视频逆向数字孪生、动作生成与可微闭环（`SYN-RFC-0060 / 0062 / 0075`）

```mermaid
flowchart LR
    D1["Stage 1 · 4D 追踪与动作恢复/生成\n视频路径: tracking.py 4D稠密点追踪 + 6-DoF相机与重力轨迹 + GVHMR\n文本路径: HY-Motion 1.0 o6dp 201D编解码 -> SMPL22 (NEG-HM01防火墙)\n交互与表演: 15-Viseme口型 + 手/武器交互追踪"] --> D2
    D2["Stage 2 · 多视角初始化与白模门禁\nMultiViewInitializer: 轮廓刻蚀 + 深度反投影 TSDF\n校验 RFC 0044 底线: 顶点 >= 1500 且含铰接四肢"] --> D3
    D3["Stage 3 · 双轨可微逆向联合优化\nradiometric.py: ACEScg 线性 L1 + Display sRGB LPIPS\nMitsuba 3 (cuda_ad_rgb) / AnalyticUV (CPU) 联合更新网格与PBR贴图\nLookDev 预卷 T=4k+1 与 kappa=1.0 切镜隔离阴影"] --> D4
    D4["Stage 4 · 物理约束与防滑蒸馏\nTwoBoneIK 足底零滑动 (< 0.2~0.3 cm/s)\nAnalyticalPhysicsEvaluator (Y-up ZMP) + 可选 MuJoCo 刚体仿真"] --> D5
    D5["Stage 5 · 解剖局部修补与多格式导出\nLocalRefinement (512x512瓦片 + MANO/Anchor) + 16px LAB手术刀缝合\n导出 OpenUSD (.usda) / ComposableHuman+GNM GLB / KHR_gaussian_splatting"]
```

**关键技术亮点**：
* **渲染与反向微分正交解耦**：`fulgur` 专注前向实时渲染与 FGPP 导出（含轻量 `DifferentiableRasterResidualPass`），重型物理可微反演由 `Mitsuba 3`（GPU）与纯 NumPy `AnalyticUVInverseOptimizer`（CPU）承担。
* **严格的辐射度空间契约**：在 [radiometric.py](../python/synapse/recon/loop/radiometric.py) 与 [aces_color.py](../python/synapse/style/aces_color.py) 中，像素 L1 残差在场景线性 ACEScg 计算，LPIPS 必须经解析可逆 $C^1$ 二次双射软肩 $T(y)$ 映射至显示 sRGB 后再比对。
* **纯 NumPy `o6dp` 动作编解码与防滑物理桥**：[hymotion_codec.py](../python/synapse/mocap/hymotion_codec.py) 实现 `HY-Motion 1.0` 201 维特征与骨骼运动零滑步 IK 对齐，支持后续与 `ComposableHuman + GNM 7-UDIM Head` 单权颈首融合导出。

---

### 4.4 轨道 D：可控形态迁移与局部解剖精修（`OmniMorph-Forge` & `LocalRefinement`）

* **多模态参考形态迁移（[morph/](../python/synapse/morph/__init__.py) · `RFC 0124`）**：
  * **Phase 0–2**：`ReferenceSanitizer` 执行双轨 SPDX 检查与 `DualLevelFreezeSpec`（冻结不可变形顶点与 UV 区域）；`DualEllipseRevolveCalibrator` 纠正旋转对称体俯仰/滚转偏差（`NEG-124-01`）；`OmniDiffEngine` + 5 维空域归因（UV Albedo / 7 区遮挡 / 3D 比例 / `0°/±35°/±70°` 姿态分层 ID / 冻结域静默）定位结构差异。
  * **Phase 3–4 五路由编排**：按域分流至 `M1-A`（参数化旋转轮廓）、`M1-B`（硬表面分件重塑）、`M1-C`（解剖保持面部/肢体形变）、`M1-D`（发卡开放曲面迁移）、`M2`（受 `NEG-124-07` 守卫的生成式重塑）；硬熔断 `<= 8` 轮、`<= 900s`、连续 `2` 轮无改善自动回滚。
* **局部解剖瓦片手术刀（`synapse.refine` · `SYN-RFC-0061`）**：针对手部崩坏（`MANO` 先验）与面部身份漂移（`CanonicalAnchorGallery`），经卡尔曼跟踪 ROI → `512x512` 瓦片多模型融合 → `16px` 环带 CIE LAB 匹配与光流 Warp EMA 时域泊松缝合。

---

## 5. 全维度评估体系、门禁矩阵与防作弊红线

### 5.1 五大基准套件全景覆盖

| 评测套件 | 覆盖管道 | 核心资产与隔离协议 | 核心量化指标与门禁 | 交付产物 |
|---|---|---|---|---|
| **`ReconBench-v1`**（`SYN-RFC-0071`） | 静态通用 3D 重建 + 前/后处理消融 | 6-Tier (`A–F`) 24 商用高精资产；隔离 `rig_eval_novel_12v` ($\ge 20^\circ$ 夹角) | 5 大支柱：Metric vs `Sim(3)` 精确点到面 Chamfer/HD95/F@1%/3D IoU、新视角重渲染、拓扑健康、人体对称与比例、`Visual-JEV` 13 探针 | 零 CDN HTML（5 维 SVG 雷达 + 消融热力表 + 3D 误差图 + 360° MP4）+ `.tbevt` |
| **`DomainReconBench` & `Couture-Bench`** | `hair_groom` / `apparel` / `footwear` / `jewelry` / `couture` | 4 大垂类套件 + 退化注入 + 7 品类高定（`G-CHS-01..06`） | 公共双轴分 + **品类硬门禁一票否决**：`G-HR-01..05`（附着/穿模/方向场）、`G-AP`（开放边界/防穿模）、`G-FW`（镜像/鞋楦净空）、`G-JW`（微距链环/OpenPBR 能量） | 分域 Scorecard + L1 自愈轮次统计 |
| **`FaceTexBench-v2`**（`SYN-RFC-0072`） | 写实人脸 10+1 PBR 与 `GNM-v3` 消融 | **Track A** 20 例 3D 往返（隔离 `8V` $23.0^\circ$ + `Eval-Rim-Backlight-SSS`）+ **Track B** 实拍 `Holdout-CV` ($\ge 15^\circ$) & 双侧光配对 | `light_flip_albedo_delta_e00`、UV 可见/盲区 $\Delta E_{00}$、毛孔 PSD、SSS 一致性、`ArcFace` 跨光照 ID、`FaceJevCritic` 10 探针 + Fitzpatrick `I–VI` 公平极差（`<= 2.5`）+ `NEG-FT10` | UV 误差热力图 + 4× 微距切片 + 360° 扫光 MP4 + ARKit52 表情 MP4 |
| **`MotionBench-v1.1` & `Synapse-Bench`** | 动态 4D 视频数字孪生、动作生成与闭环 | 50 标准场景 (`T1–T5`) + EMDB / AIST++ / AMASS / BEDLAM / 3DPW + `tier_h_t2m_roundtrip` | 世界系 `W-MPJPE`/`PA-MPJPE`/`SO(3)` 关节测地线误差、`foot_sliding_cm`、`RMS Jerk`、`Y-up ZMP`、`MuJoCo` 穿透、`fulgur` vs `caelum` 双渲染器 IoU 一致性 | 5 维雷达图 HTML + Traceboard `.tbevt` |
| **`OmniMorph Benchmark`**（`RFC 0124`） | 供体形态迁移与 5 维归因 | `Slice-0` (`S0-1..6`) + 46 用例黄金基准（Glassware / Face / Character） | Tier-0 拓扑/净空 + Tier-1 径向轮廓 `r_true(y)`/3-view ID/冻结静默 + Tier-2 光学/VLM | JSON 报告 + 归因热区 |

### 5.2 三级质量门禁档位（对齐 `profiles.py` SSOT）与四档 CI 调度

来自 [metrics/profiles.py](../python/synapse/metrics/profiles.py) 与 [inspect/model_evaluator.py](../python/synapse/inspect/model_evaluator.py) 的递增阈值：

| 门禁指标 | `TRACK_B_VIDEO`（实时预览/视频草稿） | `TRACK_A_ASSET`（标准资产准出） | `RSI_PROMOTION`（LoRA/RSI 晋级硬门禁） |
|---|---|---|---|
| **拓扑底线** | 强制 2-流形（允许开放曲面） | 2-流形 + 水密（或域白名单豁免）+ 零简并/自交/浮空碎岛 | 同 `TRACK_A_ASSET` 零容忍 |
| **`chamfer_mm` / `f_score_1mm`** | `<= 8.0 mm` / `>= 0.40` | `<= 5.0 mm` / `>= 0.70` | `<= 4.0 mm` / `>= 0.78`（详见 `profiles.py`） |
| **`depth_rmse_m` / `normal_angular_error_deg`** | `<= 0.05 m` / `<= 15.0°` | `<= 0.04 m` / `<= 12.0°` | `<= 0.03 m` / `<= 12.0°` |
| **`foot_sliding_cm` / `volume_breathing_pct`** | `<= 0.5 cm` / `<= 5.0%` | `<= 0.3 cm` / `<= 3.0%` | `<= 0.2 cm` / `<= 2.5%` |
| **`albedo_delta_e00` / `border_ring_ciede2000`** | `<= 5.0` / `<= 3.0` | `<= 2.5` / `<= 2.5` | `<= 2.5` / `<= 2.0` |

**四档自动化调度（对应 [justfile](../justfile) 9 大评测套件）**：
* **`fast`（PR 快检，`< 30s`）**：在 `ubuntu24` 纯 CPU 验证代表用例与双轨 Oracle（`just recon-bench-fast` / `just face-tex-bench-v2-fast` / `just domain-recon-bench-fast` / `just couture-bench-fast` / `just motion-bench-fast`）。
* **`cpu-replay`（每日全量回放）**：`ubuntu24` 全量跑完预推理缓存与确定性 CPU 基线。
* **`gpu-nightly`（Colab / Foundary 夜跑）**：核心代表资产实卡推理，带 3 资产前置冒烟拦截（防 `surface_roughness_var > 0.35` 或扁平坍缩）。
* **`gpu-weekly-all`（周度全量消融）**：全资产 × 多模型 × 多配方实卡消融，生成交互式 HTML 仪表盘、360° 视频并归档 Google Drive SSOT。

### 5.3 防作弊与安全红线总表（`NEG-*`）

| 红线分组 | 核心防作弊机制 | 拦截退出码 |
|---|---|---|
| **许可与地域/反蒸馏防火墙** | `NEG-RB01 / FT01`（商用轨阻断非商模型）；`NEG-HM01`（EU-27/UK/GB/KR 阻断 + 1M MAU + 无条件禁跨模型蒸馏） | `10` |
| **防数据泄漏与视角隔离** | `NEG-RB02`（`SimHash64` 几何指纹防撞）；`NEG-RB03 / FT08 / FT10`（评测视角与输入夹角 $\ge 15^\circ$，光场目录物理隔离） | `10` / `60` |
| **Fail-Closed 严禁假绿** | `NEG-RB04 / FT02 / HM02`（GPU/Serving 缺权重或无 CUDA 严禁静默降级 CPU 返回假绿） | `30` / `503` |
| **VLM 绝不可覆盖硬门禁** | `NEG-RB05 / FT09`（`Visual-JEV` / `FaceJevCritic` 满分 `1.0` 绝不放行非流形/穿模/烘焙阴影失败资产） | `40` |
| **可见区零漂移与肤色公平** | `NEG-FT03`（`visible_protect_delta_e00 <= 1.5`）；`NEG-FT09`（Fitzpatrick `I–VI` 肤色去光照极差 `<= 2.5`） | `40` |
| **白模防呆与开放曲面豁免** | `RFC 0044`（粗白模 `< 1500` 顶点禁直接反投）；`NEG-RB06`（服装/薄壳不误杀水密） | `10` |
| **奖励破解与物理/算力熔断** | `RewardHackingDetector` 4 信号防 Goodhart；`Flow-GRPO` 全零方差拦截；ZMP/MuJoCo 发散拦截；`NEG-RB07 / FT07` Colab `finally` 停机审计 | `60 / 61 / 62` |

---

## 6. L0–L2 分流与三层 RL/RSI 自演进飞轮

```mermaid
flowchart LR
    OUT["流水线输出资产与 Scorecard"] --> TRI["Tier-0 分流路由器"]
    TRI -->|"全门禁绿灯"| L0["L0 自动放行\n归档 OpenUSD/GLB -> asset-vault"]
    TRI -->|"仅可修复缺陷"| L1["L1 品类确定性自愈 (<= 2轮)\nMeshOpt-Pipe / RootSnap / 对称修复 / 软肩去光修复"]
    L1 -->|"复检通过"| L0
    L1 -->|"仍失败或语义缺陷"| L2["L2 HITL 人工精修包 (900s熔断)\n导出至 grand-studio (workshop-asset) 并录制 RFC 0020 CommandIR"]
    L0 -->|"采样 >=20% 黄金锚点"| PAIR["PreferenceDatasetBuilder\n4层词典序复合奖励 + 双轨验算"]
    L2 -->|"人工精修轨迹"| PAIR
    PAIR -->|"日级消融"| T1["Tier-1: Recipe 配方参数优化"]
    PAIR -->|"周级微调"| T2["Tier-2: M-DPO / LocalDPO / DenseDPO / Flow-GRPO (Cryptomatte隔离LoRA)"]
    PAIR -->|"月级升级"| T3["Tier-3: 基座模型替换 (如 TRELLIS -> TRELLIS.2 / GNM-v3)"]
    T1 --> PG["promotion_gate\n全量 T1-T5 与域基准单调不退化门禁"]
    T2 --> PG
    T3 --> PG
```

1. **三层质检闭环**：L1 自动拦截并确定性修复流形碎壳、发根漂移、简单穿模与接缝色差；仅将复杂语义/美学修线转交 L2（`900s` 硬熔断）并通过 `RFC 0020` `CommandIR` 回收为高质量偏好轨迹。
2. **物理锚定抗模型崩溃**：以 `@aether//geo`、`fulgur`、`caelum-core` 与 `synapse.physics` 作为不可欺骗的物理硬验算器，叠加 `>= 20%` L0 黄金锚点回放与 `promotion_gate` 单调晋级门禁，杜绝自生成数据导致的模型崩溃。

---

## 7. 现行实态盘点与未来演进路线

### 7.1 当前已落地基线 vs 源码核验缺口（`2026-12-13` 穿透审计）

| 领域 | 当前已落地能力 (`v8.1.3` `L2`) | 源码实证缺口与 `v9.0` 改造方向 (`PLAN-0239`) |
|---|---|---|
| **AI 3D 重建与原生/部件生成** | `ReconBench-v1` 24 资产框架、5 大 `DomainPack`、`Couture-Bench` (`G-CHS-01..06`)；Google Drive 已实盘入库 `trellis2_4b` / `direct3d_v3` / `hi3dgen` / `map_anything_apache` / `meshanything_v2` / `marigold_iid` / `pbrfusion4` | ① `trellis2_worker.py` 仍实跑 TRELLIS v1、`couture_synth_worker` 返回未分件单网格；② 7 条平行 3D 管线碎片化，需收敛至统一 4 条 AI+经典混合管线并补齐 Part3D 原生分件与 `@aether//geo` LOD/CoACD/Cage 烘焙；③ 尚无 `Tier-G` 实卡真权重基准报告，且 `ReconBench` 存在 perturbed-GT 与 `cross_renderer_iou=1.0` 硬编码漏洞待清零 |
| **写实人脸 PBR、数字人与动捕/自动绑骨** | `FaceTexturePipeline`、`Google GNM-v3` 7-UDIM、`HY-Motion 1.0` `o6dp` 编解码与 SSAE、`Kimodo`/`AllTracker` 权重已入 Drive | ① `FaceTexBench` 仍以 8×8 下采样替代 `id_cosine_sim` 且无真实 GPU 轨跑分；② `SYN-RFC-0079..0083` 存在纯正弦波/反相呼吸/稠密 `(3N, 3N)` 22.9GB FEM 与未实现 `nonverbal_audio_synth` 桩，需下沉物理至 `fulgur`/`aether` 并将无真权重启发式降级为 `experimental`；③ 补齐真实 `UniRig` 神经自动绑骨与真实碰撞物理评估（堵住浮空 0.98 漏洞） |
| **LLM/VLM 大模型直接 3D 建模 (`WGP-Geo`)** | `WGP-Geo` DSL 解析器、`WGP-RoundTrip-Bench v1` 24 例真值框架、`WGP-Calib-v1` 与 `wgp_geo_reward.py` | ① `synapse/recon/wgp_geo/` 当前对 `wgp` 仓零导入，且底层几何算子用 `36³` 体素化近似布尔破坏硬表面折边；需接入真实 `wgp` 中间语言库并将精确布尔/倒角/扫掠下沉 `@aether//geo`；② 接通 `fulgur` 多视角真实渲染反馈 + `Qwen4`/`DeepSeek-V4.1` 真 VLM 实跑 + `wgp_geo_reward` RLVR 后训练 |
| **边界净化、实卡基线与跨仓收敛** | `M88–M103` CPU 闭环与 11/11 静态契约门禁已合入 | ① 剥离越界工具与编排：`morph_http`/`morph` MCP 会话控制迁回 `forgekit`/`grand-studio` (`workshop-asset`)，`video_to_asset` 编排迁回 Go `render-farm`，`dervgen_serving` 队列/Webhook 迁回 Go `foundary` 并加单卡推理锁；② 历史视频栈隔离至 `video_legacy`；③ 协同 [PLAN-0236](plan-pipeline-model-refresh-and-gdrive-sync.md) 清理 `401` 幻觉仓并按 [PLAN-0239](plan-synapse-ai-3d-asset-core-rearchitecture.md) 完成 `3D-VS1..3D-VS4` `Tier-G` 实卡签收 |

### 7.2 未来演进路线图（`v9.0` AI 3D 资产核演进三阶段）

1. **近期（`PLAN-0239` Wave W0–W2）：止血、下沉经典核与剥离交互工具**
   * 立即修复 10/40 Stage 缺失 `output_paths`、`exit_code=40` 被吞为 Exit 0、`dervgen_serving` 并发竞态、`fgpp/frame.py` Vulkan 投影与 `aces_color.py` 无界软肩缺陷，清退 `401` 幻觉仓并将无真权重启发式标为 `experimental`；
   * 下沉稠密 FEM、精确布尔/倒角/扫掠、LOD/CoACD/Cage 烘焙与真 MikkTSpace 至 `@aether//geo` / `fulgur`，接入真实 `wgp` 中间语言库，把 `morph_http`/MCP 控制器/`video_to_asset` 编排/HTML 看板分别归位 `forgekit`/`grand-studio` (`workshop-asset`)/Go `render-farm`/`foundary`，并将历史视频栈隔离至 `video_legacy`。
2. **中期（`PLAN-0239` Wave W3–W4）：激活 647 GiB 真实 AI 权重与闭环推理期扩展**
   * 将 Google Drive 已入库的 `TRELLIS.2-4B`、`Direct3D-V3`、`Hi3DGen`、`MapAnything`、`MeshAnythingV2`、`Marigold-IID`、`AllTracker`、`Kimodo`、`HY-Motion`、`GNM-v3` 接通生产路径，合并 7 条碎片管线为 4 条混合流水线；
   * 用 `fulgur` 真实 PBR 渲染图驱动 `Qwen4`/`Qwen3-VL` `Visual-JEV` 与 `Best-of-N` Test-Time Scaling，并打通 `WGP-Geo` + `wgp_geo_reward` RLVR 闭环与 Nano Banana 3（`cloud_http` 禁训）受控 4K 高频微细节残差对照。
3. **远期（`PLAN-0239` Wave W5 & `v9.x`）：全量 `Tier-G` 实卡签收与 3D 资产自演进飞轮**
   * 彻底清零自对比/代理漏洞，完成 `3D-VS1..3D-VS4` 实卡 `L3` `Tier-G` 签收（`ReconBench-v1` / `FaceTexBench-v2` / `MotionBench` / `WGP-RoundTrip-Bench`）；
   * 规模化回流 `forgekit`/`grand-studio` (`workshop-asset`) 真实人工精修 `CommandIR` 轨迹，持续驱动 3D 生成、大模型直接建模与 `Visual-JEV` 判官的单调提质飞轮。

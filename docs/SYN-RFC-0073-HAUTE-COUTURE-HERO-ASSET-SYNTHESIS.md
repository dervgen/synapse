---
type: RFC
rfc_status: Implementing
rfc_id: "SYN-RFC-0073"
title: "SYN-RFC-0073: 面向电影特写级高定服饰、鞋履与微距珠宝的神经 3D 英雄资产合成管线 (CoutureHeroSynth-v1)"
description: "定义基于 FLUX.1 [dev] + TRELLIS.2-4B / Hunyuan3D-2.1 / Hunyuan3D-Part + DiffusionRenderer (Cosmos 7B) + @aether//geo MeshOpt-Pipe 的电影近景级高定英雄资产（水晶高跟鞋、细跟漆皮靴、真丝礼服、立体皮衣、宽檐礼帽及耳环/项链/脖圈/手镯/脚链）自动化合成、物理材质反演、人体槽位精准配准与 OpenPBR 导出规范。"
tags: [synapse, rfc, 3d_generation, haute_couture, hero_asset, trellis2, hunyuan3d, flux, diffusion_renderer, openpbr, wearable, footwear, jewelry]
status: active
created_date: "2026-12-06"
last_revised: "2026-12-08"
stale_after: 2028-12-06T00:00:00Z
related_repos: [synapse, aether, caelum-core, fulgur, asset-vault, vfx-showcase, foundary]
---
# SYN-RFC-0073: 面向电影特写级高定服饰、鞋履与微距珠宝的神经 3D 英雄资产合成管线 (`CoutureHeroSynth-v1`)

> **Namespace Alias**: `SYN-RFC-0073` (repo-local design RFC). 与生态级 `all-overview/rfcs/0073` 独立编号，互补承接 [SYN-RFC-0071](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) (`ReconBench-v1`)、[SYN-RFC-0072](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) (`FaceTexRecon-v1`) 与 [SYN-RFC-0074](SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md) (`HairGroomPack`)。

- **RFC 编号**: `SYN-RFC-0073`
- **标题**: 面向电影特写级高定服饰、鞋履与微距珠宝的神经 3D 英雄资产合成管线 (`CoutureHeroSynth-v1`)
- **状态**: `Implementing (Partial / Fail-Closed Baseline & DomainPacks Landed (`PR #402` 合入 `synapse.couture.synth` 与 `synapse couture-synth`；`PR #404` 收敛三大 DomainPack 插件至 `synapse.recon.domains`；`PR #410` 合入 Fail-Closed 门禁、`dervgen_serving` `trellis2_4b`/`hunyuan3d_part` 适配与 WAV RMS 视素；全量 S1–S6 多阶段端到端 GPU Orchestration 与 `batch` 子命令为后续 M88–M90 演进目标)`
- **创建日期**: `2026-12-06`
- **发起方**: DervGen 3D 生成与高定资产架构组 (`[gemini4-neon]`)
- **关联仓内规范**: [SYN-RFC-0061](SYN-RFC-0061-LOCAL-REFINEMENT-AND-MULTI-MODEL-FUSION.md) · [SYN-RFC-0062](SYN-RFC-0062-INVERSE-RENDERING-AND-3D-NEURAL-CLOSED-LOOP.md) · [SYN-RFC-0071](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · [SYN-RFC-0072](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [profiles.py](../python/synapse/models/profiles.py) · [postprocess.py](../python/dervgen_serving/postprocess.py)
- **关联生态规约**: `RFC 0039`（资产入 `asset-vault` / 算力走 `foundary`）· `RFC 0093`（18/19 槽位可穿戴数字人）· `RFC 0099`（Colab 多模型 3D 重建 Web Studio）· `RFC 0100`（`MeshOpt-Pipe`）· `RFC 0106`（`Visual-JEV`）· `PLAN-0173`（`17_haute_couture_runway` 走秀 T 台）

---

## §0 仓库与云端权重就绪矩阵 (`2026-12-06` 实盘核验)

| 资产 / 仓库 | 状态 | 位置与实测规格 | 在本 RFC 中的职责 |
|---|:---:|---|---|
| **`FLUX.1 [dev]`** | ✅ 已入库 | `gdrive:/dervgen/data/models/foundation/` | 正交多视角高定英雄单品设计原画与材质细节图生成（中性影棚光、纯白/中性灰抠像底） |
| **`TRELLIS.2-4B`** (`MIT`) | ✅ 已入库 | `gdrive:/dervgen/data/models/3d_recon/trellis2_4b/` (`15.12 GiB`) | **首选英雄单品 3D 生成器**：直接产出高精网格 + 原生解耦 PBR（Albedo / Metallic / Roughness / Normal） |
| **`Hunyuan3D-2.1` / `2mv` / `Part`** | ✅ 已入库 | `gdrive:/dervgen/data/models/3d_recon/hunyuan3d_{2_1,2mv,part}/` | **多部件鞋履/珠宝/服装拆件生成与 2K Paint 精绘**（鞋跟/鞋面/宝石扣/拉链分部件独立材质） |
| **`DiffusionRenderer (Cosmos 7B)`** | ✅ 已入库 | `gdrive:/dervgen/data/models/texture_gen/diffusion_renderer/` (`26.95 GiB`) | 逆渲染去光照（Delighting）与真实微表面 Albedo / Roughness / Metallic / Normal 重建 |
| **`@aether//geo` & `aether::wearables`** | ✅ 生产级 | `aether` (`MeshOpt-Pipe` S0–S6, `WearableSlot::kHeadwear`, `HighHeelFootIK`, `HatCrownSuppressionSDF`) | 水密修复、重拓扑减面、UV 重展、足部跖屈鞋楦对齐与帽冠发丝避让 |
| **`caelum-core` OpenPBR** | ✅ 生产级 | `caelum-core` (`OpenPBRParams`, `CrystalFootwearDispersionPreset`, RandomWalk SSS, Zeltner Sheen, Thin-Walled Sheer) | 离线物理路径追踪验收与 `extras.openpbr` / `KHR_materials_*` 材质真值验证 |
| **`synapse` `ReconBench-v1` / `Visual-JEV`** | ✅ 生产级 | [model_evaluator.py](../python/synapse/inspect/model_evaluator.py) · [jev_critic.py](../python/synapse/inspect/jev_critic.py) | 自动化拓扑流形、水密性、多视角自洽与 VLM 视觉瑕疵门禁（`Qwen2.5-VL-7B`） |

---

## §1 背景、动机与核心痛点

在 `PLAN-0173`（`17_haute_couture_runway` 高定走秀 T 台）的 Cinema V1→V3 实战中，社区开源资产（MakeHuman / MPFB2）与程序化几何在**近景特写镜头**下暴露出不可逾越的画质天花板：

1. **高定鞋履微距细节匮乏 (`cam03`)**：程序化放样的水晶高跟鞋缺乏真实鞋楦曲线、多面切割水晶棱角、金属爪镶（Prong Setting）、鞋垫走线与足弓贴合度，在 50mm 低机位近景下呈“透明硅胶套”塑料感。
2. **微距高级珠宝结构单薄 (`cam06`)**：程序球/方块拼装的吊灯耳环、链节项链、镶钻脚链、绒面脖圈与宽手镯缺少真实的爪镶戒托、链环咬合穿插与微米级金属倒角高光。
3. **高定成衣缺乏真实裁剪缝纫与五金细节 (`cam02`/`cam04`/`cam05`)**：开源低模贴皮服装缺失立体翻领、肩垫结构、真拉链齿、明线车缝（Topstitching）、纽扣扣眼与多层里衬。
4. **开源扫描库存在“高定长尾空白”**：`ABO`（154 GiB）与 `CloSe-D`（21.6 GiB）虽能提供优秀的日常商业鞋履与真实扫描服饰，但对于**梦幻多面折射水晶细高跟、复杂钻石流苏吊灯耳环/脚链、奢华高定礼帽与定制机车皮衣**，仍需要可控、可复现、直接输出 OpenPBR 分件网格的神经 3D 英雄资产合成流水线。

### 1.1 目标 (`Goals`)

1. **端到端声明式高定单品合成流水线 (`CoutureHeroSynth-v1`)**：以 `CoutureAssetSpec` JSON/YAML 为输入，串联 `FLUX.1 [dev]` 多视角参考图 → `BiRefNet/SAM2` 精确抠像 → `TRELLIS.2-4B` / `Hunyuan3D-2.1` + `Hunyuan3D-Part` 部件化 3D 生成 → `DiffusionRenderer` 逆向去光照 PBR 精修 → `@aether//geo` `MeshOpt-Pipe` → `OpenPBR` 扩展注入与人体槽位配准。
2. **部件语义拆分与物理材质解耦**：强制将复合高定单品拆为独立物理材质子网格（例如水晶高跟鞋 = `crystal_prism_upper` + `crystal_stiletto_heel` + `diamond_buckle` + `metal_prong_setting` + `leather_insole` + `lacquered_outsole`），避免“整双鞋糊成一张贴图、水晶被烤成灰白漫反射”。
3. **与人体解剖和可穿戴槽位严格对齐**：所有生成资产按公制米（Y-Up 右手系）归一化并绑定到 `aether::wearables::WearableSlot`（含 `HighHeelFootIK` 足弓/跟高契约、`HatCrownSuppressionSDF` 帽冠包络、手腕/脚踝/颈部骨骼锚点），可直接无穿模挂载至 **AWS Noa、MetaHuman、DAZ Genesis 9 或 MPFB2** 角色。
4. **严格 Fail-Closed 门禁与资产治理**：每件产物必须通过拓扑健康门禁、渲染无穿模/去光照校验与 `Visual-JEV` 视觉评分，附带 `provenance.json`（模型权重哈希、随机种子、许可标签），归档至 `gdrive:/dervgen/data/cg/hero_couture_synth/` 与 `asset-vault`。

### 1.2 非目标 (`Non-Goals`)

- **不替代真实真人扫描皮肤/人脸重建**：写实人脸贴图与微毛孔重建归属 [SYN-RFC-0072](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md)（`FaceTexRecon-v1`），本 RFC 专攻**服饰、鞋履、帽饰与珠宝等可穿戴英雄单品**。
- **不违反 Server-side Zero-Python (`R-OPS-04`)**：所有 GPU 推理以单次退出的无状态 CLI / `dervgen_serving` `JobBundleWorker` Stage 在 Colab（T4/L4/A100）或 `foundary` 节点运行，不建常驻 Python Web 服务。
- **不向 Git 提交大型二进制 `.glb`/`.exr`/`.png`**：Git 仅存代码、Schema、合成配方与单测，生成资产走 Google Drive SSOT 与 `asset-vault`。

---

## §2 端到端架构与六阶段流水线 (`Pipeline Architecture`)

```mermaid
flowchart LR
  S0["Stage 0: Spec & Anchor Lock<br/>CoutureAssetSpec + Body/Foot/Head Proxy"] --> S1
  S1["Stage 1: Reference Sheet Synthesis<br/>FLUX.1 [dev] 4-View Studio Turnaround<br/>(Front / Side3/4 / Back / Macro Detail)"] --> S2
  S2["Stage 2: Foreground Isolation & Mask<br/>SAM2 + BiRefNet Alpha Matting"] --> S3
  S3["Stage 3: Part-Aware 3D Hero Generation<br/>TRELLIS.2-4B (Native PBR) / Hunyuan3D-2.1 + Part"] --> S4
  S4["Stage 4: Inverse PBR Delighting & OpenPBR<br/>DiffusionRenderer (Cosmos 7B) + KHR/extras.openpbr"] --> S5
  S5["Stage 5: Geometry Refine & Slot Alignment<br/>@aether//geo MeshOpt-Pipe + FootIK/Wrist/Neck Fit"] --> S6
  S6["Stage 6: Multi-View Path-Traced Gate<br/>caelum-core OpenPBR + Visual-JEV + Asset-Vault"]
```

### 2.1 六阶段职责与输入/输出契约

| 阶段 | 核心模型 / 工具 | 输入 | 确定性输出产物 | 失败熔断条件（退出码） |
|---|---|---|---|---|
| **S0 契约与尺度锁** | `synapse.couture.spec` | `CoutureAssetSpec` + 目标角色骨骼/足楦代理尺寸 | `asset_spec.resolved.json`（精确米制包围盒、跟高、内径） | 非法槽位 / 非物理尺度（`10`） |
| **S1 影棚参考图生成** | `FLUX.1 [dev]`（可选 LoRA / ControlNet 线稿） | 结构化材质/工艺提示词 + 尺度比例框 | 4 视角 `1024×1024` 中性漫射光影棚图（`front`/`side`/`back`/`macro`） | `Visual-JEV` 构图畸变/多跟/缺件（重试 ≤ 3 次，超限 `40`） |
| **S2 精细前景分割** | `SAM2` + `BiRefNet` | 4 视角原画 | 干净 RGBA 抠像图 + 部件语义掩码（如鞋面/鞋跟/钻扣） | 边缘残留面积 > 2% 或主目标截断（`40`） |
| **S3 分部件 3D 生成** | `TRELLIS.2-4B`（主轨）或 `Hunyuan3D-2.1` + `Hunyuan3D-Part`（分件轨） | 4 视角 RGBA + 部件掩码 | `raw_hero.glb`（`50k–300k` 三角面，独立部件 Prim） | 非流形边占比 > 5% / 拓扑空洞 / 缺件（`40`）或显存不足（`30`） |
| **S4 逆向 PBR 与 OpenPBR 注入** | `DiffusionRenderer (Cosmos 7B)` + `OpenPBR` 预设映射器 | `raw_hero.glb` + 多视角渲染 | 去光照 `2K/4K` `BaseColor` / `Roughness` / `Metallic` / `Normal` + `KHR_materials_{transmission,ior,dispersion,sheen,anisotropy,clearcoat}` + `extras.openpbr` | 烘焙光影残余方差超阈 / 物理能量不守恒（`40`） |
| **S5 几何精修与槽位配准** | `@aether//geo` `MeshOpt-Pipe` + `aether::wearables` | `pbr_hero.glb` + 目标骨骼锚点 | `hero_aligned.glb`（水密/流形、Gram-Schmidt 切线、精确贴合鞋楦/颈围/腕围/头围） | 对齐后穿模深度 > `1.0 mm` 或包围盒偏差 > 5%（`40`） |
| **S6 离屏光追与 VLM 质检** | `caelum_core_cli` (OpenPBR GPU) + `Visual-JEV` (`Qwen2.5-VL-7B`) | `hero_aligned.glb` | 6 角度近景 OpenPBR 渲染图 + `couture_gate_report.json` + `provenance.json` | 任一硬门禁不通过（`40`） |

---

## §3 十四类高定单品分部件与 OpenPBR 材质映射规范

为根治“整件单品糊在一张漫反射贴图上”的塑料假感，每个品类在 Stage 3–4 强制执行**部件级材质覆盖契约**（自动写入 glTF `KHR_materials_*` 与 `extras.openpbr`）：

| 品类域 | 代表高定单品 | 强制部件拆分 (`Part Prim`) | OpenPBR 关键物理参数覆盖 | 槽位与物理对齐契约 |
|---|---|---|---|---|
| **鞋履 (`footwear`)** | **水晶细高跟 (`crystal_stiletto`)** | `crystal_vamp`, `crystal_heel_spike`, `diamond_sunburst_buckle`, `metal_prong_frame`, `leather_insole`, `outsole` | 水晶 `transmission=0.96, ior=1.74, dispersion=0.038, roughness=0.03`；钻石 `ior=2.42, dispersion=0.044`；爪镶 `metallic=1.0, roughness=0.08` | 对齐 `HighHeelFootIK`（跟高 `10–11 cm`，跖屈角 `32°–36°`，脚背开放净空 ≥ `2 mm`） |
| **鞋履 (`footwear`)** | **漆皮红底高跟 (`patent_stiletto`)** / **过膝皮靴 (`knee_leather_boot`)** | `calfskin_upper`, `stitching_seam`, `zipper_metal`, `heel_spike`, `crimson_lacquer_sole` | 漆皮 `roughness=0.08, clearcoat=1.0, clearcoat_roughness=0.02`；全粒面小牛皮 `roughness=0.22–0.32, normal_strength=0.65` + `ambientCG 4K` 皮革微法线 | 左右对称镜像生成（单次生成左脚 + 确定性 X 轴镜像法线翻转得右脚，消除左右脚不一致） |
| **服饰 (`apparel`)** | **真丝礼服 (`silk_evening_gown`)** / **立体皮衣 (`biker_leather_jacket`)** / **百褶短裙 (`pleated_mini_skirt`)** | `primary_fabric_shell`, `collar_lapel`, `zipper_teeth_hardware`, `buttons_buckles`, `waist_belt` | 真丝 `anisotropy_strength=0.65, sheen_weight=0.75, roughness=0.22`；皮衣主片与五金拉链/按扣严格分离（五金 `metallic=1.0`） | 输出高密度布料网格供 Blender / `fulgur` 绑定或布料二次解算，严禁将刚性五金参与柔性布料拉伸 |
| **半透明纱 (`sheer`)** | **欧根纱外裙 / 头纱 / 披风 (`sheer_organza`)** | `organza_veil_mesh`, `embroidered_trim`, `waist_sash` | `thin_walled=true, transmission=0.82, ior=1.03, sheen_weight=0.90, roughness=0.12`（走连续薄壁透射，**禁用粗糙二值镂空**） | 边缘锁边刺绣单独分材质，保持透明与不透明过渡锐利 |
| **帽饰 (`headwear`)** | **宽檐羊毛毡礼帽 (`wide_brim_hat`)** / **皮质贝雷帽 (`leather_beret`)** | `felt_crown_brim`, `silk_ribbon_band`, `metal_brooch_pin`, `birdcage_veil` | 羊毛毡 `sheen_weight=0.85, sheen_roughness=0.65, roughness=0.82`；真丝帽带 `anisotropy=0.55` | 导出内帽冠 `HatCrownSuppressionSDF` 半径与中心偏移，防止发丝穿透帽顶 |
| **微距珠宝 (`jewelry`)** | **吊灯耳环 / 项链 / 脖圈 / 手镯 / 脚链 (`fine_jewelry`)** | `precious_metal_setting`, `faceted_gemstones`, `pearl_beads`, `velvet_choker_ribbon` | 18K 金/铂金 `metallic=1.0, roughness=0.07–0.12`；切面钻石 `ior=2.42, dispersion=0.044`；南洋珍珠 `clearcoat=0.95, iridescence=0.25` | 按真实毫米级内径缩放（脖圈 `Ø116 mm`、手镯 `Ø60 mm`、脚链 `Ø82 mm`、耳坠长 `55–75 mm`），并带 `wearable_anchor.json` |

---

## §4 数据契约、CLI 接口与算力调度

### 4.1 声明式输入契约 (`schemas/couture_asset_spec.v1.schema.json`)

```json
{
  "schema": "dervgen.couture_asset_spec.v1",
  "asset_id": "look01_crystal_stiletto_v1",
  "category": "footwear.crystal_stiletto",
  "wearable_slot": "footwear_pair",
  "prompt_design": "Parisian haute couture open-instep faceted lead-crystal stiletto pump, 11cm needle crystal heel, diamond sunburst toe brooch in platinum prong setting, champagne leather insole, studio product photography, neutral softbox lighting, pure white background",
  "symmetry_mode": "mirror_pair_x",
  "target_bounds_m": { "length": 0.245, "width": 0.088, "height": 0.165, "heel_height": 0.108 },
  "generator_backend": "trellis2_4b",
  "part_refiner": "hunyuan3d_part",
  "delighter": "diffusion_renderer_cosmos_7b",
  "openpbr_part_overrides": {
    "crystal_upper": { "transmission": 0.96, "ior": 1.74, "dispersion": 0.038, "roughness": 0.03 },
    "diamond_buckle": { "transmission": 0.98, "ior": 2.42, "dispersion": 0.044, "roughness": 0.02 },
    "metal_prong": { "metallic": 1.0, "roughness": 0.08, "base_color": [0.95, 0.96, 0.98] }
  },
  "seed": 20261206
}
```

### 4.2 CLI-First 接口与确定性退出码

已落地基线入口 `synapse couture-synth`（`PR #402` + `PR #410` / `RFC 0120`，对齐 `AGENTS.md §3` 退出码契约，实现于 `python/synapse/cli/_couture.py` 与 `python/synapse/couture/synth.py`；并由 `PR #404` 在 `synapse.recon.domains` 落地 `ApparelPack`/`FootwearPack`/`JewelryPack` 统一插件）：

```bash
# 1. Fail-Closed 真实 GPU Serving 推理（未配置 --serving-url / DERVGEN_SERVING_URL / SYNAPSE_COUTURE_WEIGHTS_DIR 时严格退码 30）
synapse couture-synth \
  --category footwear.crystal_stiletto \
  --ref specs/look01_crystal_stiletto.png \
  --out /tmp/couture_out/look01_crystal_stiletto \
  --backend trellis2_4b \
  --serving-url http://127.0.0.1:8080 \
  --shoe-last-clearance-mm 1.8 \
  --seed 42 \
  --json

# 2. 显式纯 CPU 契约/微表面/门禁干跑模式（execution_mode="dry_run_contract"）
synapse couture-synth \
  --category footwear.crystal_stiletto \
  --ref specs/look01_crystal_stiletto.png \
  --out /tmp/couture_out/look01_crystal_stiletto \
  --backend trellis2_4b \
  --dry-run-contract \
  --json
```

> **实现进度与规划态边界说明**：
> 1. **`PR #410` 已收紧 Fail-Closed 语义**：默认不再静默生成合成占位输出；缺省无 GPU Serving 端点/权重且未传 `--dry-run-contract` 时严格返回 `ExitCode.BACKEND_UNAVAILABLE (30)`，同时 `dervgen_serving.adapters` 已注册 `trellis2_4b` 与 `hunyuan3d_part` 路由（跨仓实卡全链路捕捉追踪于生态 `PLAN-0195`）。
> 2. **已收敛至统一 DomainPack (`PR #404`)**：服饰/鞋履/珠宝的部件 OpenPBR 预设、镜像对称、鞋楦挖腔、硬门禁与 L1 自愈已收敛入 [DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md](DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md)，可通过 `synapse recon run-domain` 与 `synapse bench recon-domain` 调用。
> 3. **规划态范围**：下文中的分拆子命令（`validate --spec` / `run --spec` / `batch --manifest`）与独立 `schemas/couture_asset_spec.v1.schema.json` 属于后续 `M88–M90` 演进目标，尚未实施（多品类统一 Spec Schema 已优先落地于 `schemas/asset_recon_spec.v1.schema.json`）。

```bash
# [Planned M88–M90] 后续分拆工作流示例（尚待实施）
synapse couture-synth validate --spec specs/look01_crystal_stiletto.json --json
synapse couture-synth run --spec specs/look01_crystal_stiletto.json --body-anchor-json anchors/supermodel_a_anchors.json --output-dir /tmp/couture_out/look01_crystal_stiletto --renderer caelum --json
synapse couture-synth batch --manifest specs/runway_wardrobe_v4.json --json
```

### 4.3 Colab / Foundary GPU 显存分段调度策略

为避免单卡 OOM 并兼容低成本节点（遵循 `distributed-render-calibration` 性价比纪律），管线支持 **`stage_offload` 分阶段显存回收**（每阶段结束显式 `del model; torch.cuda.empty_cache()`）：

| 阶段 | 峰值显存 (`fp16`/`bf16`) | 推荐节点 | 单件预计耗时 |
|---|---:|---|---:|
| S1 `FLUX.1 [dev]` (4-view, nf4/fp8 offload) | `12.5 GB` | Colab L4 (24 GB) / T4 High-RAM | ~45 s |
| S2 `SAM2` + `BiRefNet` | `3.5 GB` | T4 / L4 | ~4 s |
| S3 `TRELLIS.2-4B` / `Hunyuan3D-2.1` | `14.0–18.5 GB` | Colab L4 (24 GB) / A100 | ~35–60 s |
| S4 `DiffusionRenderer (Cosmos 7B)` | `16.0 GB` | Colab L4 (24 GB) | ~40 s |
| S5 `@aether//geo` `MeshOpt-Pipe` | CPU Only | 任意 CPU | ~6 s |
| S6 `caelum_core_cli` OpenPBR + `Visual-JEV` | `6.0 GB` | T4 / L4 | ~25 s |

> **关键硬约束**：在 L4 (24 GB) 上开启分阶段模型卸载后，单件高定英雄资产从设计稿到通过 OpenPBR 门禁全闭环仅需 **~3 分钟**，整场 4 套高定秀场的核心英雄单品（约 10–12 件鞋履/珠宝/帽饰/核心服装）可在 **35 分钟内**全部生成并归档至 Google Drive，随后可被任意写实角色（AWS Noa / MetaHuman / DAZ Genesis 9）无限复用。

---

## §5 质量验收门禁 (`CoutureHeroGate-v1`)

每件产物合入 `asset-vault` / `vfx-showcase` 前必须通过 6 项不可绕过门禁（`R-GOV-03`）：

| 门禁 ID | 检查项 | 通过阈值 | 执行工具 |
|---|---|---|---|
| `G-CHS-01` | **几何拓扑与流形健康** | 非流形边 `< 0.5%`，零 NaN/退化面，有效切线空间 `100%` | `@aether//geo` `MeshOpt-Pipe` |
| `G-CHS-02` | **部件材质分离校验** | 复合单品（鞋/珠宝/带五金皮衣）独立材质槽数 `>= spec.min_parts`，水晶/钻石/金属部件具备正确 `IOR`/`metallic`/`dispersion` | `synapse.couture.validator` |
| `G-CHS-03` | **真实公制尺度与槽位对齐** | 实测包围盒与 `target_bounds_m` 偏差 `<= 5%`；装配至参考人体代理后最大穿模深度 `<= 1.0 mm` | `aether::wearables` + BVH 距离 |
| `G-CHS-04` | **逆向 PBR 去光照纯度** | `BaseColor` 贴图高光死白占比 `< 1%`、阴影死黑占比 `< 2%`；粗糙度方差 `> 0.015`（防平坦塑料单值） | `synapse.metrics.pbr_purity` |
| `G-CHS-05` | **OpenPBR 离线路径追踪验证** | `caelum_core_cli` 6 角度近景渲染非黑、无 NaN、`clipped_ratio <= 0.01`、折射/色散与金属高光能量守恒 | `caelum_core_cli` (`--device gpu`) |
| `G-CHS-06` | **Visual-JEV 多模态审美与瑕疵否决** | `Qwen2.5-VL-7B` 6 视角审查无“熔化几何、错位鞋跟、粘连饰品、贴图错乱”，综合分 `>= 4.0 / 5.0` | `synapse.inspect.jev_critic` |

---

## §6 实施里程碑 (`PLAN-M87-M90` 草案)

| 里程碑 | 交付范围 | 预计 PR 数 | 验收标准 |
|---|---|---:|---|
| **M87** | `CoutureAssetSpec` Schema + 14 类 OpenPBR 部件预设表 + `synapse couture-synth validate` CLI + 纯 CPU 单测 | 1–2 PR | `ruff`/`mypy --strict`/`pytest` 全绿 |
| **M88** | `FLUX.1` → `SAM2/BiRefNet` → `TRELLIS.2-4B` / `Hunyuan3D-2.1` 适配器与 `stage_offload` 显存管线 | 2 PR | Colab L4 端到端产出首批水晶高跟鞋 & 吊灯耳环 `.glb` |
| **M89** | `DiffusionRenderer` 去光照 + 部件级 `KHR_materials_*` / `extras.openpbr` 注入器 + `@aether//geo` 槽位配准器 | 2 PR | 6 项 `G-CHS-01..06` 门禁实跑全绿 |
| **M90** | 对接 `vfx-showcase` (`17_haute_couture_runway`) 批量生产 12 件秀场英雄单品并归档 `asset-vault` / Google Drive | 1 PR | 替换 `cam03`/`cam04`/`cam06` 特写单品并通过电影级目视验收 |

---
type: RFC
rfc_id: "SYN-RFC-0080"
rfc_status: Implemented
title: "SYN-RFC-0080: 末端肢体（五指全关节、指甲、脚、脚趾、足底与脚踝）高精皮肤纹理与动态折痕重建规范 (ExtremitySkinRecon-v1)"
description: "承接 SYN-RFC-0079 与跨仓 RFC 0131，将双姿态微褶皱与微距皮肤 PBR 重建从单食指/手掌基线全面扩展至五指全关节、指甲与甲小皮（kNailKeratin）、脚踝、脚背、五趾、足底纹与脚跟粗皮角质层，并建立 ExtremitySkinBench-v1 评测体系。"
tags: [synapse, rfc, skin_detail, extremity, hand, fingers, nail, foot, ankle, plantar, wrinkle, openpbr, benchmark]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
author: "DervGen 3D Character Reconstruction Team ([gemini4-neon])"
stale_after: "2028-12-11T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, forgekit, asset-forge]
sources:
  - "SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md"
  - "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
---

# SYN-RFC-0080: 末端肢体（五指全关节、指甲、脚、脚趾、足底与脚踝）高精皮肤纹理与动态折痕重建规范 (`ExtremitySkinRecon-v1`)

- **RFC 编号**: `SYN-RFC-0080`（仓内重建规范，对接生态跨仓渲染规范 `all-overview/rfcs/0131-full-body-skin-microdetail-and-muscle-rendering-closure.md`）
- **状态**: `Implemented`
- **创建日期**: `2026-12-11`
- **最后修订**: `2026-12-11 (v1.1 — synapse Tier Q1 闭环合入 #595, #597, #600)`
- **发起方**: DervGen 数字人重建与算法组 (`[gemini4-neon]`)
- **前置依赖**: [SYN-RFC-0079 (皮肤微褶皱与手部/全身关节动态折痕系统 v1)](SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md) · [SYN-RFC-0072 (人脸 PBR 贴图重建)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [SYN-RFC-0077 (蓝图切片生长与组装)](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md)
- **关联实施计划**: [PLAN-EXTREMITY-SKIN-RECON (`PR-EX01 ~ PR-EX05`)](archive/plans/PLAN-EXTREMITY-SKIN-RECON.md)
- **关联仓库**: `synapse`（Tier Q1 主施工与 PoC 验证仓）；下游消费仓 `aether`、`fulgur`、`caelum-core`、`forgekit`、`asset-forge`（通过 `RFC 0131` 衔接）

---

## §0. 仓内就绪状态与实核缺口 (`As-Built Reality · 2026-12-11`)

基于 `synapse` 主干（`87c86c9`）实核，[SYN-RFC-0079](SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md) 已完成 `skin_detail` 首版闭环（`contracts.py`、`baker.py`、`dual_pose_align.py`、`topology_guard.py`、`verifier.py`、`SkinWrinkleBench-v1`），但面向完整写实人类末端肢体仍存在 **4 项关键缺口**：

| 维度 | 当前实装 (`SYN-RFC-0079` v1) | 核心缺口 (`ExtremitySkinRecon-v1` 目标) |
|---|---|---|
| **五指独立分区** | `default_hand_wrinkle_bindings` 仅绑食指 `index_01..03` + `hand` 4 通道；默认掩码 `_build_default_hand_region_mask_rgba` 为程序化横向高斯带 | 扩展至五指全部 15 个指节（`thumb CMC/MCP/IP` + 四指 `MCP/PIP/DIP`）+ 掌心三大主纹（生命/智慧/感情线）+ 大小鱼际，基于 21 点解剖地标生成真实 UV 分区掩码 |
| **脚、脚趾与脚踝** | `SkinWrinkleRegion` 枚举与烘焙器中**完全缺失**；仅 `rig_spec.py` 有 5 趾骨骼、`footwear.py` 有鞋楦跖屈 | 补齐脚踝背屈/跖屈折痕、内外踝骨拉伸区、跟腱褶皱、脚背伸肌腱凸起、五趾 `MTP/IP` 关节、足弓/足底纹及脚跟粗皮角质微粗糙度/微置换重建 |
| **指甲与甲小皮** | 无指甲几何分割、甲床/游离缘透光掩码或甲缘倒刺/甲沟 AO 烘焙 | 新增指/趾甲语义分割、甲半月（lunula）与游离缘半透明厚度图、甲板纵向微棱法线与甲小皮（cuticle）凹槽 AO，1:1 对齐 `aether` `MaterialCategory::kNailKeratin` |
| **输入模态** | 仅支持 2D 双姿态单视图特写板亮度积分（`baker.py`） | 支持**多视角 3D UV 光度烘焙 + 双姿态（伸直/握拳、立姿/踮脚跖屈）差分**双模态，并保持无 GPU 纯 CPU 确定性基线 |

---

## §1. 摘要与架构边界 (Summary & Architecture)

本 RFC 在 `synapse` 仓库内（严守 Tier Q1 单仓 PoC 隔离，不擅改 `aether`/`fulgur` 生产底座）扩展 `python/synapse/recon/skin_detail/`，构建覆盖**手部五指、指/趾甲、脚部五趾、足底与脚踝**的高精度皮肤 PBR 与动态双态折痕重建流水线：

```mermaid
flowchart TB
    subgraph IN["多模态末端输入 (单/双姿态微距板 或 多视角照片/视频)"]
        H_IN["手部输入\n(手背/掌心 伸直 + 握拳/抓握)"]
        F_IN["足踝输入\n(脚背/足底/内外踝 中立 + 踮脚跖屈/背屈)"]
    end

    subgraph S1["Stage 1: 末端解剖地标与语义解析 (extremity_ingest.py)"]
        LMK["手 21 点 + 脚 24 点解剖地标\n(踝/跟/跖趾/五趾尖/甲床分割)"]
        TOPO["L1 3-Loop 拓扑守卫扩展\n(五指 MCP/PIP/DIP + 踝/五趾 MTP)"]
    end

    subgraph S2["Stage 2: 跨姿态 TPS / 多视角 UV 配准 (extremity_align.py)"]
        ALIGN["分段骨骼引导 TPS Warp\n+ Z-Buffer 可见性加权多视角融合"]
    end

    subgraph S3["Stage 3: 末端特化 PBR 与双态折痕分解 (extremity_baker.py)"]
        SKIN["去光照 Albedo + 三频段 Base/Compress/Stretch/Pore 法线\n+ 掌纹/足底沟壑 Cavity + 位移(手<=2mm, 足<=3mm)"]
        CALLUS["足跟/足底高角质粗糙度图 (0.62..0.88)\n+ 脚背伸肌腱微置换"]
        NAIL["指/趾甲子包 (kNailKeratin)\n甲板色度 / 游离缘 thickness / 甲小皮 AO"]
    end

    subgraph S4["Stage 4: 契约导出与评测 (ExtremitySkinBench-v1)"]
        OUT["SkinWrinkleBank v2 JSON + Multi-Atlas RGBA Mask\n+ MaterialIR v2 + Nail SubPack"]
        BENCH["ExtremitySkinBench-v1\n(Fitzpatrick I-VI 公平 + NEG-EX01..07)"]
    end

    H_IN & F_IN --> LMK & TOPO --> ALIGN --> SKIN & CALLUS & NAIL --> OUT --> BENCH
```

### 5-Tier Import DAG 与编码边界
- 新增模块收敛于 `Tier 2`（`python/synapse/recon/skin_detail/` 新增 `extremity_contracts.py`、`extremity_align.py`、`extremity_baker.py`、`nail_pbr.py`）、`Tier 3`（`python/synapse/bench/extremity_skin_bench.py`）与 `Tier 4`（`cli/_recon.py` 子命令与 `stages/recon.py` Stage），零新增顶级包；
- 严禁纯 Python 逐像素循环（全部向量化 NumPy + `@aether//geo` 优先），严格遵守 `AGENTS.md` 退出码契约（`0 / 10 / 20 / 30 / 40`）与 `--json` 纯 JSON 输出。

---

## §2. 核心技术规约 (Core Specifications)

### 2.1 末端解剖分区与多图集掩码布局 (`extremity_contracts.py`)
1. **手部五指全覆盖（18 分区，2 张 RGBA 掩码 / UDIM）**：
   - 将单手分解为：拇指（`CMC/MCP/IP`）、食/中/无名/小指（各 `MCP/PIP/DIP`）、掌心主屈曲纹（`palmar_flexion`）、大小鱼际（`thenar`/`hypothenar`）及指间蹼/腕纹；
   - 通过 21 点手部地标在规范手部 UV 空间自动生成非重叠柔边掩码（取代 v1 横向条带近似），每指 `MCP/PIP/DIP` 绑定至 `_human_rig.py` 小写 `snake_case` 对应指骨（`thumb_01..03_{l,r}`、`index/middle/ring/pinky_01..03_{l,r}`）。
2. **脚部与脚踝覆盖（8 分区，2 张 RGBA 掩码 / UDIM）**：
   - 踝前背屈折痕（`ankle_anterior_crease`）、跟腱后侧褶皱（`ankle_achilles_fold`）、内外踝骨绷紧拉伸区（`ankle_malleolus_stretch`）、脚背伸肌腱（`foot_dorsum_tendon`）、五趾跖趾与趾间关节（`foot_toe_mtp`/`foot_toe_ip`）、足弓软皮区（`foot_plantar_arch`）与脚跟/前掌厚角质区（`foot_heel_callus`）；
   - 绑定至 `CINEMA_FULL_BODY_SKELETON_SPEC` 对应脚踝与五趾骨骼（`foot_{l,r}`、`ball_{l,r}`、`toe_{1..5}_{l,r}`）。
3. **足底/脚跟角质层与肘膝粗皮 PBR 先验**：
   - 区分薄皮肤区（手背/脚背/腕内侧，毛孔可见、SSS 厚度值偏高、`roughness 0.42–0.52`）与厚角质无毛区（掌心/指腹指纹、足底/脚跟，`fuzz_mask == 0`、无皮脂腺、`roughness 0.58–0.85`、局部高对比皱脊微置换）。

### 2.2 指甲与趾甲子包重建 (`nail_pbr.py`)
- 输入手背/脚背微距视角后，执行甲床-甲游离缘-甲小皮三区语义分割：
  - `nail_albedo`：去除表面高光斑后的甲床粉红底色与甲半月（lunula）亮区；
  - `nail_free_edge_thickness`：甲游离缘薄透掩码（驱动 `fulgur` `evaluateNailPlateOptics` 游离缘散射）；
  - `nail_micro_normal`：沿指甲生长轴的微弱纵向脊纹法线（`z_mean >= 0.96`）；
  - `cuticle_ao_cavity`：甲周皮肤折襞与甲沟短距微遮蔽，防止指甲“贴纸感”。

### 2.3 CLI 与 JobBundle 接口
- CLI：`synapse recon skin-detail extremity-bake --domain {hand_full,foot_ankle,elbow_knee} --side {l,r} --neutral <dir|img> --flexed <dir|img> --out <dir> --json`
- 新增 JobBundle Stage：`extremity_skin_bake`（可衔接在 `blueprint_assemble` 之后，输出严格镜像 `RFC 0131` `SkinWrinkleBankIR` v2 JSON）。

---

## §3. 负面不变量与评测基准 (`ExtremitySkinBench-v1` · `NEG-EX01 ~ NEG-EX07`)

| 编号 | 名称 | 强制不变量 | 违例退出码 |
|---|---|---|---|
| `NEG-EX01` | **全指/趾 3-Loop 拓扑门禁** | 声明五指或五趾关节绑定的基础网格在对应关节 `+-4 mm` 内须具 `>= 3` 条闭合 `deformation_loop`，零非流形边 | `10` |
| `NEG-EX02` | **掌心与足底零毳毛不变量** | 掌心、指腹、足底、脚跟与指/趾甲区域的 `fuzz_mask` 均值必须 `<= 0.01`（符合人体无毛厚皮肤解剖） | `40` |
| `NEG-EX03` | **双态角差防退化** | 伸直 vs 握拳（手）与立姿 vs 跖屈/背屈（足踝）活跃区 `compress_normal` 与 `stretch_normal` 平均角差 `>= 3.5 deg` | `40` |
| `NEG-EX04` | **角质粗糙度解剖单调性** | 脚跟/足底角质区重建粗糙度均值须显著高于脚背皮肤区（`delta_roughness >= 0.12`） | `40` |
| `NEG-EX05` | **Fitzpatrick I–VI 肤色公平性** | 6 阶肤色下末端去光照 `ΔE2000 <= 4.0`，且手背/掌心自然色差（掌跖色素较浅）不被去光照算法误抹平，跨肤色极差 `<= 1.5` | `40` |
| `NEG-EX06` | **物理置换安全上限** | 手部 `<= 2.0 mm`、足踝 `<= 3.0 mm`、指甲微棱 `<= 0.25 mm`，严禁触发网格自穿插 | `10` |
| `NEG-EX07` | **商用溯源与零静默回退** | 参考板如来自外部生图服务须标 `training_allowed: false`；`strict_native=True` 缺 `aether_geo` 立即退 `30` | `10 / 30` |

`ExtremitySkinBench-v1` 首批包含 12 组标准用例（左/右手五指+指甲 × 3 肤色组、左/右足踝+足底 × 3 肤色组），纯 CPU 回归 `< 30 s`（`ubuntu24`），并输出零 CDN HTML 4× 微距对比看板。

---

## §4. 分阶段实施路线图与替代方案

- **Phase 1（契约与拓扑守卫）**：在 `synapse.recon.skin_detail` 落地五指/足踝/指甲数据结构与 `topology_guard` 扩展。
- **Phase 2（对齐与烘焙核）**：实现手 21 点/脚 24 点分段 TPS 对齐、多视角 UV 融合、足跟角质与 `nail_pbr` 烘焙器。
- **Phase 3（CLI/Stage 与 `ExtremitySkinBench-v1`）**：接入 CLI/JobBundle、12 例评测集、HTML 看板与 `NEG-EX01..07` 门禁。
- **Phase 4（晋升对齐 `RFC 0131`）**：在 `synapse` 完成真数据 PoC 验证后，向 `aether`/`fulgur`/`caelum-core` 提报 `RFC 0131` 跨仓消费对接。

**否决的替代方案**：
1. *仅复制食指贴图平铺到其余四指与脚趾* → 否决：大拇指 CMC 鞍状关节折痕、小指比例、足底指纹与脚跟角质形态与食指完全不同，特写必然穿帮。
2. *靠体素高密雕刻掌纹和足底纹* → 否决：违反 `NEG-SW01` 面数与蒙皮预算。

---

## §5. 追踪矩阵

| 阶段 | 状态 | 核心产出 | 验证门禁 |
|---|:---:|---|---|
| `EX-P0` | ✅ 已完成 | `SYN-RFC-0080` 规范 + `PLAN-EXTREMITY-SKIN-RECON` (`#594`, `#595`) | `check_doc_links.py` 0 broken |
| `EX-P1` | ✅ 已完成 | 五指 18 区/足踝 8 区/指甲契约与全指/五趾 3-Loop 守卫 (`#597`) | `pytest tests/test_extremity_skin_*.py` |
| `EX-P2` | ✅ 已完成 | 21/24 点分段对齐 + 足跟角质 + `nail_pbr` 烘焙器 (`#597`) | `NEG-EX01..07` 全绿 |
| `EX-P3` | ✅ 已完成 | CLI + Stage #37 + `ExtremitySkinBench-v1` 12 例看板 + `wire_guard` (`#600`) | `ubuntu-dev2` `0.30s` 12/12 全绿 |

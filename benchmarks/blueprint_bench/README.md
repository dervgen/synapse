---
type: Guide
title: "BlueprintBench-v1 测试集合与人工核查准入规范 (Curated Gold Testset)"
description: "定义 BlueprintBench-v1 (SYN-RFC-0077) 测试集合的三步构建流水线：Nano Banana 3 基准 Prompt 生图 -> 512 层切片生长与多部件组装生模 -> 6 项人工核查 Rubric 签核与 SHA256/SimHash64 锁死准入。"
tags: [synapse, benchmark, blueprint_bench, nano_banana_3, hitl, curation, rfc0077]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-12-10T00:00:00Z"
related_repos: [synapse, aether, forgekit, asset-forge]
---
# BlueprintBench-v1 测试集合与人工核查准入规范 (`Curated Gold Testset`)

> **归属规范**：[SYN-RFC-0077 (`BlueprintAssembly-v1`)](../../docs/SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [5-Phase 15-PR 实施计划](../../docs/PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [Nano Banana 3 分件出图手册](../../docs/guide-nano-banana3-blueprint-assembly-sop.md)

---

## §1 三步闭环准入流水线

本测试集合并非纯程序化合成玩具，而是以 **Nano Banana 3 真实生图 → 实际 3D 生长/组装成模 → 人工逐例目视与拓扑核查签收** 构建的黄金回归测试集（10 例分层覆盖 `Tier S1 ~ S4`）：

```mermaid
flowchart LR
    S1["Step 1 · Prompt 题库生图\nnano_banana3_prompts_v1.yaml (BP01..BP10)\n在 Nano Banana 3 生成 2K 正交图 + 4K Contact Sheet + 4色布线\n落盘 data/blueprints_staging/<slot_id>/"]
    S2["Step 2 · 3D 生成与自动预检\nsynapse recon blueprint validate -> grow-part / assemble\n+ curate build-review 导出 .glb 与零CDN人工核查HTML看板"]
    S3["Step 3 · 人工核查准入 (NEG-BP09)\n对照 6 项 Rubric 审核 (APPROVED / NEEDS_REGEN / REJECTED)\ncurate approve 锁死 SHA256/SimHash64 -> 写入 manifest_v1.json\n大文件归档 Tier-Drive (MyDrive/dervgen/data/benchmarks/blueprint_bench_v1/)"]
    S1 --> S2 --> S3
```

---

## §2 10 例分层测试题库概览 (`nano_banana3_prompts_v1.yaml`)

| Tier | 槽位 ID | 资产描述 | 切片与成模引擎 | 核心考察能力 |
| :--- | :--- | :--- | :--- | :--- |
| **S1 · 单件与内腔** | `BP01_ceramic_mug_hollow` | 带把手与中空内腔的陶瓷马克杯 | `slice_sdf_512` (Y) | 内腔挖空不实心化 + 把手镂空防断 |
| **S1 · 单件与内腔** | `BP02_mechanical_bracket_slots` | 带阶梯孔与镂空槽的硬表面工业支架 | `slice_triplanar_512` (XYZ) | 三轴互锁抗水平悬挑塌陷 + 90° 硬折痕 |
| **S1 · 单件与内腔** | `BP03_stiletto_shoe_cavity` | 带内部鞋腔的高定尖头细跟鞋 | `slice_triplanar_512` (XYZ) | 曲面外包络 + 内部鞋腔 + 细跟抗断裂 |
| **S2 · 局部与微结构** | `BP04_human_arm_quadloft` | 独立左臂（肩口→腕口） | `quad_loft` (沿臂轴) | 原生全四边面扫掠 + 两端开放接口环保护 (`NEG-BP05`) |
| **S2 · 局部与微结构** | `BP05_human_hand_five_fingers` | 独立高精左手（`0.20 m` 微距） | `slice_triplanar_512` (XYZ) | `0.39 mm` 精度五指零粘连 + 指节蓝环引导 |
| **S2 · 局部与微结构** | `BP06_human_head_neutral` | 独立中性表情人头（含颈根） | `slice_triplanar_512` (XYZ) | 五官微起伏 + 眼/唇循环边 + 24 边颈口环 |
| **S3 · 非水密头发** | `BP07_hair_layered_wavy_cards` | 写实中长波浪发（独立于头模） | `hair_groom_pack` | 2D 发流方向场 + 发根吸附 (`G-HR-01`) + 零穿模 (`G-HR-02`) |
| **S3 · 非水密头发** | `BP08_hair_stylized_clumps` | 风格化分块发簇（帽+刘海+侧+后） | `hair_clumps` + `scalp_surface_attach` | 拆块生长 + `WearableSlot.HairScalp` 零穿模装配 |
| **S4 · 整机分件组装** | `BP09_humanoid_modular_assembly` | 模块化完整人体（躯干+头+臂+五指手+镜像+独立发） | 全套 4 大连接器 | `SeamLoopBridge` / `SdfSmoothUnion` / `MirrorSocketClone` / `ScalpSurfaceAttach` 全链路 |
| **S4 · 整机分件组装** | `BP10_armored_character_with_props` | 着装角色 + 刚性护肩/盔甲配件 | `open_surface_allowed` + `rigid_socket_mount` | 开放服饰边界保护 + 刚性关节挂点装配 |

---

## §3 人工核查准入 6 项 Rubric（`human_review.json` 必填签核项）

每条候选样本在 `PR-BP13A` 生成的零 CDN 审核看板（含 6 视角转台图、关键切片叠加对照图、五指/接口焊缝微距截图与自动几何指标）中，须由人工逐项核验并全部标记通过（`pass`）方可晋升 `curated_gold`：

1. **`R1_blueprint_fidelity`（源图规范度）**：正交消隐无背面透视线干扰，4K Contact Sheet 格序正确、无严重跨格跳变，4 色布线色槽纯净。
2. **`R2_silhouette_and_proportion`（剪影与比例一致度）**：3D 产出 6 视角投影与原正交线框吻合，无扁平坍缩或明显比例拉伸（自动指标参考 `ortho_silhouette_iou >= 0.88`）。
3. **`R3_cavity_and_micro_separation`（内腔/镂空/五指分离度）**：杯腔、支架槽孔、鞋腔与手部五指指缝清晰通透、无粘连或实心填充。
4. **`R4_surface_smoothness`（无 Z 轴阶梯抖动）**：512 层插值表面过渡自然，无明显水平阶梯纹、煎饼锯齿或局部破洞。
5. **`R5_topology_and_seam_quality`（布线与接口焊缝质量）**：折痕与循环边走向合理、无明显非流形褶皱；组装件肩/腕/颈焊缝光滑连续无错位裂痕（自动指标参考 2-流形率 `100%`）。
6. **`R6_hair_and_slot_isolation`（头发与分件隔离合规）**：独立头发无穿入颅骨、无浮空断层、未与皮肤发生错误布尔合并（单件无发样本记为 `not_applicable`）。

### 签核状态机与防污染红线 (`NEG-BP09` / `NEG-BP03`)
- 状态流转：`pending_generation` → `images_staged` → `mesh_generated_pending_review` → `approved`（准入 `curated_gold`）或 `needs_regen`（回炉微调 Prompt 重新生图）/ `rejected`。
- **`NEG-BP09` 强门禁**：评测器加载 `manifest_v1.json` 运行正式回归时，仅采纳 `review_status == "approved"` 且具备非空 `input_pack_sha256`、`reference_mesh_sha256`、`simhash64`、`human_review.reviewer` 与 `training_allowed == false` 的条目；任何未签核样本若被强标为 `curated_gold` 将立即报错退码 `10`。
- **算存分离**：Git 仓库仅追踪轻量的 `nano_banana3_prompts_v1.yaml`、`manifest_v1.json` 与 `human_review` 元数据摘要；大体积 4K PNG 与 `.glb` 参考模型统一归档至 Google Drive `MyDrive/dervgen/data/benchmarks/blueprint_bench_v1/`（本地工作区 `data/blueprints_staging/` 已入 `.gitignore`）。

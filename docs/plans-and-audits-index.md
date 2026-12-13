---
type: Index
title: "Synapse 核心计划、审计与设计文档索引"
description: "Synapse 全量现行规范、RFC、设计文档与已归档历史里程碑导航索引。"
tags: [synapse, index]
status: active
last_revised: 2026-12-13
stale_after: 2028-11-13T00:00:00Z
---
# Synapse 核心计划、审计与设计文档索引

> 全仓活文档 SSOT 与设计规约导航；按字母序自动清单见 [index.md](index.md)，已封板历史计划（`M1–M103`）与审计总目见 [archive/README.md](archive/README.md)。

- **系统架构与设计权威总纲（必读 SSOT）**：[ARCHITECTURE.md](../ARCHITECTURE.md) · [WIRE_CONTRACTS.md](WIRE_CONTRACTS.md)
- **Synapse `v9.0` AI 原生 3D 资产构建算法核目标架构与转型改造计划（`PLAN-0239` · 📋 Draft · 9 仓 12 卡）**：[v9.0 目标架构设计](design-synapse-v9-ai-3d-asset-core.md) · [Synapse 侧转型与边界收敛实施计划 (`PLAN-0239`)](plan-synapse-ai-3d-asset-core-rearchitecture.md)（确立面向电影/游戏的 AI 3D 资产流水线算法核定位、经典算法下沉 `aether`/`fulgur`/`caelum-core`、原生接入 `wgp` 五维中间语言库、交互工具迁出至 `forgekit` 及其派生工坊、收敛 7→4 条混合流水线并完成 `3D-VS1..3D-VS4` `Tier-G` 实卡签收）
- **已封板 `v8.1.0` 全维度审查与整顿归档（`PLAN-M97-M101` · 24 原子 PR）**：[Post-v8.0 全维度深度审查报告 (Rev 2)](archive/audits/audit-synapse-v8-post-landing-review-2026-12.md) · [PLAN-M97-M101 止血、跨仓合龙、去冗余与文档瘦身实施计划 (`M97–M101` · 24 PRs)](archive/plans/plan-m97-m101-synapse-v8-1-consolidation-and-hygiene.md)
- **2026-12 全仓设计目标、各环节实现与差距深度审查、v8.0 改进设计目标及可落地计划（`PLAN-M92-M96` · 30 原子 PR）**：[全仓深度审查与 48 项差距台账](archive/audits/AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md) · [Synapse v8.0 改进设计目标与北极星](DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md) · [PLAN-M92-M96 可落地实施计划 (`M92–M96` · 10 Waves · 30 PRs)](archive/plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md)
- **Synapse 3D 建模与重建全景流水线架构设计（静态 / 动态 / P0–P3 多精度 / 评估 / 演进路线）**：[DESIGN_3D_MODELING_PIPELINE_PANORAMA.md](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md)
- **副语言非语言发声合成、Audio-to-Physio 生理曲线反推与无重力静止态/妆容解耦重建规范 (`SYN-RFC-0083` / `PhysioAV-GravRecon-v1` · ✅ Implemented)**：[SYN-RFC-0083 规范](SYN-RFC-0083-NONVERBAL-AUDIO-TO-PHYSIO-AND-GRAVITY-FREE-DERMAL-RECON.md) · [4-Phase 4-PR 实施计划 (`PR-AV00..03`)](PLAN-PHYSIO-AV-AND-GRAVITY-DERMAL-RECON.md) · [PhysioAV-GravBench-v1 12 例基准](../benchmarks/physio_av_grav_bench/README.md)（对接生态 `RFC 0134` / `RFC 0135`）
- **精细面部皱纹/唇纹、耳廓与口腔（牙/龈/舌）及 3D 立体面部/体表微毛发逆向重建规范 (`SYN-RFC-0082` / `OralAuricularMicroGroomRecon-v1` · ✅ Implemented)**：[SYN-RFC-0082 规范](SYN-RFC-0082-ORAL-AURICULAR-AND-3D-FACIAL-BODY-HAIR-RECON.md) · [4-Phase 6-PR 实施计划 (`PR-OG01..06`)](PLAN-ORAL-AURICULAR-AND-MICRO-GROOM-RECON.md) · [OralMicroGroomBench-v1 12 例基准](../benchmarks/oral_micro_groom_bench/README.md)（对接生态 `RFC 0132`）
- **多视角与动作视频驱动的个性化肌群、软组织参数与皮下微细节逆向重建规范 (`SYN-RFC-0081` / `InverseMuscleRecon-v1` · ✅ Implemented)**：[SYN-RFC-0081 规范](SYN-RFC-0081-INVERSE-MUSCLE-SOFT-TISSUE-AND-SUBDERMAL-DETAIL-RECON.md) · [4-Phase 5-PR 实施计划 (`PR-MR01..05`)](PLAN-INVERSE-MUSCLE-SOFT-TISSUE-RECON.md) · [MuscleReconBench-v1 8 场景基准](../benchmarks/muscle_recon_bench/README.md)（对接生态 `RFC 0110` / `RFC 0131`）
- **末端肢体（五指全关节、指甲、脚、脚趾、足底与脚踝）高精皮肤纹理与动态折痕重建规范 (`SYN-RFC-0080` / `ExtremitySkinRecon-v1` · ✅ Implemented)**：[SYN-RFC-0080 规范](SYN-RFC-0080-EXTREMITY-FOOT-ANKLE-NAIL-AND-MULTI-FINGER-SKIN-RECON.md) · [4-Phase 5-PR 实施计划 (`PR-EX01..05`)](PLAN-EXTREMITY-SKIN-RECON.md) · [ExtremitySkinBench-v1 12 例基准](../benchmarks/extremity_skin_bench/README.md)（扩展 `SYN-RFC-0079`、对接生态 `RFC 0131`）
- **皮肤微褶皱与手部/全身关节动态折痕系统规范 (`SYN-RFC-0079` / `SkinWrinkleSystem-v1` · ✅ Implemented)**：[SYN-RFC-0079 规范](SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md) · [4-Phase 10-PR 跨仓实施计划 (`PR-SW01..10`)](PLAN-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE.md) · [SkinWrinkleBench-v1 6 例肤色公平与关节折痕基准](../benchmarks/skin_wrinkle_bench/README.md)
- **基于 `WGP-Geo` 确定性建模语言、逆向视觉拆解与 Google Drive 真值往返评测规范 (`SYN-RFC-0078` / `WgpGeoRoundTrip-v1` & `WGP-Calib-v1` · ✅ Implemented)**：[交付与使用说明文档](SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md) · [SYN-RFC-0078 规范](SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md) · [4-Phase 10-PR 跨仓实施计划 (`PR-WG01..10`)](archive/plans/PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md) · [WGP-RoundTrip-Bench v1 24 例真值往返基准](../benchmarks/wgp_roundtrip_bench/README.md) · [WGP-Calib-v1 四重独立标定验证计划 (`PR-WC01..03`)](archive/plans/PLAN-WGP-CALIB-VERIFICATION-SUITE.md) · [WGP-Calib-v1 10 件套标定模型库](../benchmarks/wgp_calib_v1/README.md)
- **基于 2D 线框蓝图的 512 层切片生长、语义布线重拓扑与多部件组装建模规范 (`SYN-RFC-0077` / `BlueprintAssembly-v1` · ✅ Implemented & Hardened)**：[交付与使用说明文档](SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md) · [SYN-RFC-0077 规范](SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [5-Phase 15-PR 跨仓实施计划 (`PR-BP01..14`)](PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [Nano Banana 3 4K Contact Sheet 切片与分件组装出图手册](guide-nano-banana3-blueprint-assembly-sop.md) · [BlueprintBench-v1 测试集与 10 例 Prompt 题库](../benchmarks/blueprint_bench/README.md)
- **Nano Banana 3 网页版评估数据制造手册与评估增强协同计划（`PR-NB01..04` · `NEG-WEB01..05` · 归口 `SYN-RFC-0076`）**：[guide-nano-banana3-web-eval-data-and-plan.md](guide-nano-banana3-web-eval-data-and-plan.md) · [NB3 网络实践调研与现有设计审查报告 (涵盖 RFC 0076–0080)](review-nano-banana3-practices-and-adoption.md)
- **全链路评估能力扩展、Nano Banana 3 协同造数、可控缺陷注入与 4D/RSI 闭环评测规范 (`SYN-RFC-0076` / `EvalExpand-v1` · 🟡 Pilot Sealed)**：[SYN-RFC-0076 规范 (v1.1)](SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md) · [详细工程设计 (`DESIGN-SYN-0076`)](DESIGN_EVAL_CAPABILITY_EXPANSION.md) · [PR #469 源码评审 (`REVIEW-PR469`)](archive/audits/REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md) · [原子实施计划 (`v2.0` · Waves `E1–E4` · 13 PRs)](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md)
- **全景可落地实施总计划（`M1–M103` · `v8.1.3` 基线与去重收敛）**：[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)
  - **全链路候选模型升级、许可边界纠偏与 Google Drive 资产同步计划 (`PLAN-0236` · 📋 Draft)**：[plan-pipeline-model-refresh-and-gdrive-sync.md](plan-pipeline-model-refresh-and-gdrive-sync.md)（整合 `Qwen 4`、`DeepSeek-V4.1`、`MiniMax-M4/M3/H3` 隔离、`Wan 2.2`、`Direct3D-V3`/`Kimodo`/`AllTracker` 与 `foundary`/`synapse` 401/许可纠偏及 `INDEX.json v2.0.0`）
  - 已封板历史子计划（已统一归档至 `docs/archive/plans/`）：[M1–M101 全量归档索引](archive/README.md#3-已封板阶段实施子计划docsarchiveplans--43-篇) · [PLAN-M88-M91 总计划 (v2.0)](archive/plans/plan-pipeline-eval-and-dataset-closure.md) · [PLAN-M92-M96 (`v8.0.0`)](archive/plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md) · [PLAN-M97-M101 (`v8.1.0`)](archive/plans/plan-m97-m101-synapse-v8-1-consolidation-and-hygiene.md)
- **历史总览审计与阶段复审报告（已归档）**：[DESIGN_REVIEW_AND_ALIGNMENT.md](archive/audits/DESIGN_REVIEW_AND_ALIGNMENT.md) · [AUDIT_AND_ARCHITECTURE.md](archive/audits/AUDIT_AND_ARCHITECTURE.md) · [全量审计归档合集](archive/README.md#2-历史审计与阶段复审报告docsarchiveaudits--17-篇)
- **行业成熟流水线对比差距与代偿设计规范**：[DESIGN_INDUSTRY_GAP_AND_COMPENSATION.md](DESIGN_INDUSTRY_GAP_AND_COMPENSATION.md)
- **行业前沿技术追踪、演进趋势与架构启示录**：[INDUSTRY_TRACKING_AND_TRENDS.md](INDUSTRY_TRACKING_AND_TRENDS.md)
- **全系统工程设计增强规范（已归档）**：[archive/DESIGN_SYSTEM_ENHANCEMENT.md](archive/DESIGN_SYSTEM_ENHANCEMENT.md)
- **LoRA & PEFT 微调流水线设计规范**：[DESIGN_LORA_PIPELINE.md](DESIGN_LORA_PIPELINE.md)
- **训练数据可视化检查器方案（已退役归档）**：[archive/DESIGN_DATA_INSPECTOR.md](archive/DESIGN_DATA_INSPECTOR.md) · [退役决议](archive/RETIREMENT-DATA-INSPECTOR.md)
- **3D 建模智能质检、增强与精修数据飞轮设计规范**：[DESIGN_3D_INSPECTION_AND_REFINEMENT.md](DESIGN_3D_INSPECTION_AND_REFINEMENT.md) · [DESIGN_3D_MODEL_ENHANCEMENT_AND_DATA_SPEC.md](DESIGN_3D_MODEL_ENHANCEMENT_AND_DATA_SPEC.md)
- **真实视频逆向 3D 动态数字孪生与联合反演规范 (SYN-RFC-0060)**：[SYN-RFC-0060 规范](SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) · [详细设计](DESIGN_REAL_VIDEO_TO_3D_INVERSE_RENDERING.md)
- **递归自我提升 (RSI) 与物理驱动自演进飞轮设计规范**：[DESIGN_RSI_FLYWHEEL.md](DESIGN_RSI_FLYWHEEL.md)
- **RL 增强 3D 模型 LoRA 训练与数据收集框架 (SYN-RFC-0070)**：[SYN-RFC-0070 规范](SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md) · [详细设计 (v2.0)](DESIGN_RL_AUGMENTED_LORA_TRAINING.md) · [落地计划 (PLAN-M65-M70)](archive/plans/PLAN-M65-M70-RL-AUGMENTED-LORA-TRAINING.md)
- **面向白模多视角与视频的 3D 模型重建评测基准与全链路消融框架 (SYN-RFC-0071 / ReconBench-v1)**：[SYN-RFC-0071 规范](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · [测试与消融指南](recon-bench-testing-guide.md) · [M87 排行榜 README](../benchmarks/recon_bench/README.md) · [落地与加固计划 (归档)](archive/plans/PLAN-M87-RECON-BENCH-HARDENING.md)
- **面向单图、多视角与视频的写实人脸 PBR 贴图重建管线与评测规范 (SYN-RFC-0072 / FaceTexRecon-v1 & FaceTexBench-v2)**：[SYN-RFC-0072 规范 (v1.3 · 含 §10 GNM-v3)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [Google GNM-v3 详细设计](DESIGN_GNM_HEAD_INTEGRATION.md) · [PR #415 源码评审](archive/audits/REVIEW-PR415-GNM-HEAD-INTEGRATION.md) · [Google GNM-v3 接入计划 (v2.0 · PR-GNM01..07)](archive/plans/PLAN-GNM-HEAD-INTEGRATION.md) · [完整评估体系设计 (FaceTexBench-v2)](DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md) · [测试与消融指南](face-tex-bench-testing-guide.md) · [FaceTexBench README](../benchmarks/face_tex_bench/README.md)
- **面向电影特写级高定服饰、鞋履与微距珠宝的神经 3D 英雄资产合成管线 (`SYN-RFC-0073` / `RFC 0120`)**：[SYN-RFC-0073 规范](SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md)（已合入 `PR #402` + `PR #410` Fail-Closed 门禁与 serving 适配）
- **「公共骨架 + 品类特化插件」多品类 3D 模型重建、评估与迭代体系架构设计（毛发/衣物/鞋履/饰品 · `PR #404`）**：[DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md](DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md)
- **面向影视级发丝曲线与实时发片的毛发 3D 重建与评测规范 (SYN-RFC-0074 / HairGroomPack-v1 · `PR #404`)**：[SYN-RFC-0074 规范](SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md)
- **面向文本驱动 3D 人体动作生成与合规隔离评测的互操作规范 (SYN-RFC-0075 / HY-Motion 1.0 · ✅ Implemented)**：[SYN-RFC-0075 规范 (v1.1)](SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) · [HY-Motion 1.0 详细设计](DESIGN_HY_MOTION_INTEGRATION.md) · [PR #416 源码评审](archive/audits/REVIEW-PR416-HY-MOTION-INTEGRATION.md) · [HY-Motion 1.0 接入计划 (v2.0 · PR-HM01..07)](archive/plans/PLAN-HY-MOTION-INTEGRATION.md)
- **OmniMorph-Forge 多模态参考形态迁移、解剖适配与一致性闭环 (`RFC 0124` / `PLAN-0192` · `v7.2.0`)**：[DESIGN_OMNIMORPH_ASSET_MORPHING.md](DESIGN_OMNIMORPH_ASSET_MORPHING.md)（`PR #405, #407, #408` 已封板合入）
- **局部解剖智能修正与多模型融合设计规范 (SYN-RFC-0061)**：[SYN-RFC-0061 规范](SYN-RFC-0061-LOCAL-REFINEMENT-AND-MULTI-MODEL-FUSION.md) · [详细设计](DESIGN_LOCAL_REFINEMENT_AND_MULTI_MODEL_FUSION.md)
- **ForgeKit 解剖局部精修工具链设计规范**：[DESIGN_FORGEKIT_ANATOMICAL_REFINE_TOOLING.md](DESIGN_FORGEKIT_ANATOMICAL_REFINE_TOOLING.md)
- **3D 动画引导生成、可微逆向渲染与局部修补双向闭环设计规范 (SYN-RFC-0062)**：[SYN-RFC-0062 规范](SYN-RFC-0062-INVERSE-RENDERING-AND-3D-NEURAL-CLOSED-LOOP.md) · [详细设计](DESIGN_INVERSE_RENDERING_CLOSED_LOOP.md)
- **质量保障、测试验证机制与行业横向评测基准规范 (SYN-RFC-0063)**：[SYN-RFC-0063 规范](SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md) · [详细设计](DESIGN_INDUSTRY_GAP_AND_COMPENSATION.md) · [MotionBench README](../benchmarks/motion_bench/README.md)
- **Traceboard Python SDK 与 Synapse 可观测性集成**：[集成架构设计](DESIGN_TRACEBOARD_INTEGRATION.md) · [集成台账与硬化计划 (归档)](archive/plans/PLAN-TRACEBOARD-REMEDIATION-AND-HARDENING.md)
- **Google Colab 实验与微调运行环境指南**：[workenv/google-colab/README.md](../workenv/google-colab/README.md) · [io_spec.md](../workenv/google-colab/io_spec.md)

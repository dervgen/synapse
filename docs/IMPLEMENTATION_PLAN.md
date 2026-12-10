---
type: Implementation
title: "Synapse 全景可落地工程实施总计划 (Master Implementation Roadmap)"
description: "Synapse M1–M101 全景演进总台账与现行 v8.1 实施导航：压缩历史冗余（详细历史子计划均归档于 docs/archive/plans/），聚焦现行 v8.0.0 基线与 PLAN-M97-M101 整顿路线。"
tags: [synapse, plan, roadmap, v8_1]
status: active
created_date: "2026-11-15"
last_revised: "2026-12-10"
stale_after: "2027-06-10T00:00:00Z"
---
# Synapse 全景可落地工程实施总计划 (`Master Implementation Roadmap`)

> **权威入口**：系统架构 SSOT 见 [ARCHITECTURE.md](../ARCHITECTURE.md) · 线格式契约见 [WIRE_CONTRACTS.md](WIRE_CONTRACTS.md) · 全部 Plan/Audit/RFC 索引见 [plans-and-audits-index.md](plans-and-audits-index.md) · 历史子计划完整原文已统一归档至 [docs/archive/plans/](archive/README.md)。
>
> **精简说明 (`PR-M100-03`)**：原 `184 KB` 单体计划中 `M1–M91` 详细逐 PR 历史已全部独立归档于 `docs/archive/plans/`；本文仅保留高密度总览、里程碑映射表与现行活跃路线，严控在 `< 15 KB` 以消除多份拷贝漂移。

---

## 1. 当前活跃主线 (`Release v8.0.0` → `v8.1.0`)

- **已封板基线 (`v8.0.0` / `dervgen-serving v1.0.0`)**：覆盖 **36 个注册 Stage（35 独立处理器 + 1 别名）**、**42 项 Serving 服务**（含 `clip_embed`）、**10 份 JSON Schema**、**305+ 测试文件**与 **48 条 `justfile` 配方**；`SYN-RFC-0060..0078` 全部核心能力已合入 `main`。
- **最新封板整顿计划**：[**`PLAN-M97-M101` (`v2.0` · 5 Waves · 24/24 PRs 已合入 `v8.1.0`)**](plan-m97-m101-synapse-v8-1-consolidation-and-hygiene.md)
  - **上游审计依据**：[Synapse v8.0 封板后全维度深度审查报告 (`Rev 2` · 48 项缺陷台账)](audit-synapse-v8-post-landing-review-2026-12.md)
  - **Wave 1 (`M97`, 7 PRs · ✅ 已封板 `#552–#558`)**：恢复 Fail-Closed `just py-lint`/`py-typecheck`、斩断 `cli ↔ pipeline` 顶层循环、注册 `clip_embed` 与 `dervgen_serving` 安全止血、清零远程 Pickle/SSRF、清零 CLI/基准假绿、**159 项 `mypy --strict` 归零**、加固 `SYN-RFC-0077/0078` 与 `WGP-Calib-v1` 四重 Oracle（`architecture_hygiene_guard` 0 违规）。
  - **Wave 4 (`M100`, 4 PRs · 🚧 进行中 `#559+`)**：线格式 SSOT 纠偏、顶层文档与 `SYN-RFC-0078` 手册修复、滞留文档归档与本计划瘦身、Colab/Skills/Benchmarks 卫生清理。
  - **Wave 2 (`M98`, 5 PRs · 待合入)**：`SYN-RFC-0077/0078` 四仓契约合龙（`aether`/`wgp`/`forgekit`/`asset-forge`）、彻底清零文件级循环 SCC、Layer 2.5 边界收口与根配置/CI/`uv.lock` 卫生。
  - **Wave 3 (`M99`, 5 PRs · 待合入)**：清偿 9 组机械拆分债、收口四大公共底座（I/O、软光栅、HTML 报告、HTTP）、退役废弃垫片与脚本/测试瘦身。
  - **Wave 5 (`M101`, 3 PRs · 待合入)**：补齐核心 Serving Worker、Colab L4/A100 真实 `Tier-G` 基线入库与 `v8.1.0` `L3` 封板。

---

## 2. 全景里程碑演进总账 (`M1–M101`)

| 阶段 / 版本 | 里程碑范围 | 核心交付与历史成果 | 权威归档 / 活跃计划 |
| :--- | :---: | :--- | :--- |
| **Horizon 1–2** (`v1–v2`) | `M1–M8` | FGPP 15ch EXR、双轨视频适配器、ACEScg 风格合成、LoRA 训练、3D 质检/RSI 飞轮与早期 Data Inspector（后于 `PR-M96-01` 退役） | [PLAN-M1-M2](archive/plans/PLAN-M1-M2-FOUNDATION-AND-ADAPTERS.md) · [M3-M4](archive/plans/PLAN-M3-M4-STYLE-COMPOSITE-AND-BENCH.md) · [M5](archive/plans/PLAN-M5-LORA-TRAINING-PIPELINE.md) · [M6-M7](archive/plans/PLAN-M6-M7-INSPECTION-AND-RSI-FLYWHEEL.md) · [M8](archive/plans/PLAN-M8-DATA-INSPECTOR-DESKTOP.md) |
| **Horizon 3–5** (`v3.0`) | `M9–M20` | `SYN-RFC-0060/0061/0062/0063` 逆向数字孪生、解剖精修、可微闭环、4 轨道基准与 `render_core` 抽离 | [M9-M12](archive/plans/PLAN-M9-M12-HORIZON3-LANDING.md) · [M13-M16](archive/plans/PLAN-M13-M16-POST-REFACTOR-REMEDIATION.md) · [M17-M20](archive/plans/PLAN-M17-M20-QUALITY-GOVERNANCE-AND-BENCHMARK-LANDING.md) |
| **Horizon 6–10** (`v3.6–v4.1`) | `M21–M40` | 生产硬化、5-Tier Import DAG、EXR `UINT32`/软肩/`JobBundle` 1:1 对齐与 14 项硬门禁封板 `v4.1.0` | [M21-M24](archive/plans/PLAN-M21-M24-POST-H5-PRODUCTION-HARDENING.md) · [M25-M28](archive/plans/PLAN-M25-M28-POST-H6-TRUE-CLOSURE.md) · [M29-M32](archive/plans/PLAN-M29-M32-POST-H7-PRODUCTION-CLOSURE.md) · [M33-M36](archive/plans/PLAN-M33-M36-HOLISTIC-REMEDIATION-AND-EVOLUTION.md) · [M37-M40](archive/plans/PLAN-M37-M40-POST-RECONCILIATION-TRUE-CLOSURE.md) |
| **Horizon 11–13** (`v4.2–v5.0`) | `M41–M52` | 全仓安全/SSRF/HITL 硬化、Video-to-3D Twin + 3DGS 压缩、40 场景感知/几何指标、Traceboard SDK 与 4 轨道排行榜 | [M45-M48](archive/plans/PLAN-M45-M48-PLAN0100-WAVE4-INVERSE-TWIN-AND-3DGS.md) · [M49-M50](archive/plans/PLAN-M49-M50-EVAL-METRICS-PR189-AND-EXTERNAL-DATASETS.md) · [M51-M52](archive/plans/PLAN-M51-M52-POST-H10-STRATEGIC-GOVERNANCE-AND-BENCH.md) · [Traceboard](archive/plans/PLAN-TRACEBOARD-PYTHON-AND-SYNAPSE.md) |
| **Horizon 14–15** (`v6.0–v6.1`) | `M53–M64` | 9 大前沿集成（VACE/DiffusionRenderer/TRELLIS.2/SAM2.1/Spatia/3DGS）50 场景；直连 `@aether`/`caelum`/`fulgur` 去重 | [M53-M60](archive/plans/PLAN-M53-M60-HORIZON14-INDUSTRY-INTEGRATION.md) · [M61-M63](archive/plans/PLAN-M61-M63-UPSTREAM-REUSE-AND-DEDUPLICATION.md) |
| **Horizon 16** (`v7.0`) | `M65–M76` | `SYN-RFC-0070` RL-LoRA（M/Local/Dense-DPO + Flow-GRPO + MuJoCo 物理奖励）、技术债收口与 `dervgen_serving` 推理侧车 | [M65-M70](archive/plans/PLAN-M65-M70-RL-AUGMENTED-LORA-TRAINING.md) · [M71-M73](archive/plans/PLAN-M71-M73-TECH-DEBT-CLOSURE.md) · [M74-M76](archive/plans/PLAN-M74-M76-ARCHITECTURE-AND-DEBT-CLOSURE.md) |
| **Bench & Domain** (`v7.1–v7.2`) | `M77–M87` | `ReconBench-v1` (24 资产)、`FaceTexRecon-v1`/`FaceTexBench-v2`、`MotionBench-v1.1`、高定 `SYN-RFC-0073`、毛发 `SYN-RFC-0074`、OmniMorph `RFC 0124` | [M77-M81](archive/plans/PLAN-M77-M81-RECON-BENCH-V1.md) · [M82-M86](archive/plans/PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md) · [M87](archive/plans/PLAN-M87-RECON-BENCH-HARDENING.md) · [FaceTexBench-v2](archive/plans/PLAN-FACE-TEX-BENCH-V2.md) · [MotionBench](archive/plans/PLAN-MOTION-MATRIX-BENCHMARK-V2.md) |
| **Closure & `v8.0`** (`v8.0.0`) | `M88–M96` | GNM-v3 人头、HY-Motion 1.0 (`SYN-RFC-0075`)、EvalExpand-v1 (`SYN-RFC-0076`)、管线/数据/评测收口及 `PLAN-M92-M96` 30 PRs 纵深止血与 `tools/data-inspector/` 退役 | [M88-M91 总控](archive/plans/plan-pipeline-eval-and-dataset-closure.md) · [GNM-v3](archive/plans/PLAN-GNM-HEAD-INTEGRATION.md) · [HY-Motion](archive/plans/PLAN-HY-MOTION-INTEGRATION.md) · [EvalExpand](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md) · [PLAN-M92-M96](archive/plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md) |
| **Blueprint & WGP-Geo** (`#534–#550`) | `RFC-0077/78` | `SYN-RFC-0077` 512 层蓝图生长组装、`SYN-RFC-0078` `WGP-Geo` 确定性建模与 24 例往返基准、`WGP-Calib-v1` 四重独立标定套件 | [PLAN-BLUEPRINT](PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md) · [PLAN-WGP-GEO](archive/plans/PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md) · [PLAN-WGP-CALIB](archive/plans/PLAN-WGP-CALIB-VERIFICATION-SUITE.md) |
| **Consolidation (`v8.1.0`)** | **`M97–M101`** | **已封板 (`L2` / 24 PRs · 待 GPU `Tier-G`)**：核心门禁 100% 恢复、安全与 VLM 止血、11/11 跨仓契约合龙、机械拆分与代码/文档/Skill 去冗余、核心 Worker、7 套件防污染锁与 `v8.1.0` 签收 | [**`PLAN-M97-M101` (已完成)**](plan-m97-m101-synapse-v8-1-consolidation-and-hygiene.md) |

---

## 3. 工程执行铁律与合入验收门禁 (`R-GIT-01..03` / `R-GOV-03`)

1. **分支隔离与控量 (`R-GIT-01`/`02`)**：严禁直推 `main`，每个原子 PR 使用独立 `git worktree` 走 `分支 → PR → Squash Merge`，单 PLAN 每日 **`<= 12 PR`**，标题遵循 `<type>(<scope>): <desc> [<model-tag>]`。
2. **Tier-1 零容忍门禁 (`R-GIT-03`)**：合入前必须本地或 `ubuntu24` 全绿通过：
   - `just py-lint`（强制串行执行 `ruff check`、`ruff format --check`、`import_dag_guard`、`architecture_hygiene_guard`、`wire_guard`、`sync_ruff_ssot`）；
   - `just py-typecheck`（`mypy --strict python/synapse python/dervgen_serving tools/`，零 `|| true`）；
   - `python3 scripts/check_doc_links.py`（全仓 Markdown 0 断链）与受影响域 `pytest`。
3. **诚实分级与防作弊 (`R-GOV-03`)**：严格区分 `Tier-S`（确定性自检/合成）、`Tier-C`（CPU 回放）与 `Tier-G`（实卡 GPU 真值）；严禁硬编码假绿、未接线桩返回退出码 `0` 或静默回退自对比。

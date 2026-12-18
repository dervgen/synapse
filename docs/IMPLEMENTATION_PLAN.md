---
type: Implementation
title: "Synapse 全景可落地工程实施总计划 (Master Implementation Roadmap)"
description: "Synapse M1–M103 全景演进总台账与现行 v9.0.2 AI 3D 资产算法核实施导航。"
tags: [synapse, plan, roadmap, v8_1]
status: active
created_date: "2026-11-15"
last_revised: "2026-12-19"
stale_after: "2027-06-10T00:00:00Z"
---
# Synapse 全景可落地工程实施总计划 (`Master Implementation Roadmap`)

> **权威入口**：系统架构 SSOT 见 [ARCHITECTURE.md](../ARCHITECTURE.md) · 线格式契约见 [WIRE_CONTRACTS.md](WIRE_CONTRACTS.md) · 全部 Plan/Audit/RFC 索引见 [plans-and-audits-index.md](plans-and-audits-index.md) · 历史子计划完整原文已统一归档至 [docs/archive/plans/](archive/README.md)。
>
> **精简说明 (`PR-M100-03`)**：原 `184 KB` 单体计划中 `M1–M91` 详细逐 PR 历史已全部独立归档于 `docs/archive/plans/`；本文仅保留高密度总览、里程碑映射表与现行活跃路线，严控在 `< 15 KB` 以消除多份拷贝漂移。

---

## 1. 当前活跃主线 (`Release v9.0.2` · `PLAN-0239` AI 3D 资产核转型 + Wave R & `PLAN-0236` 模型刷新)

- **当前封板基线 (`v9.0.2` / `dervgen-serving v1.1.2`)**：覆盖 **4 条标准 AI-3D 混合主线（`Pipeline A/B/C/D1`）**、**40 个注册 Stage（0 别名）**、**46 项 Serving 服务**（含 `clip_embed`、`nonverbal_audio_synth`、RFC 0145 `audio_to_viseme` / `fauna_pose_recon` / `compositional_scene_recon`）、**8 份 JSON Schema**、**340+ 测试文件**与 **56 条 `justfile` 配方**；`SYN-RFC-0060..0083`、`RFC 0145`、`RFC 0146 / PLAN-0241` 与 `PLAN-0239`（含 Wave R 跨仓真实原生联调收口）均已合入 `main`。
- **Post-`v9.0.2` 全维度审查与 `v9.1` 系统性整顿计划（[`PLAN-M104-M108` · `status: draft`](plan-m104-m108-synapse-v9-1-consolidation-and-closure.md) · [审计报告](audit-synapse-v9-holistic-review-2026-12.md)）**：基于 `HEAD = 8a8c7f8`（`PR #659`）实核 `GAP-104-01..36` 共 36 项 P0/P1/P2 问题，规划 5 波次 22 原子 PR 恢复全量静态门禁、清退 `dervgen_serving` 内存伪队列与路径逃逸、锁死原生 C++ 桥接与 `Topic 04/08` 防火墙、合龙 `reverse`/`terrain`/`NB3` 组件与单测并冲击 `v9.1.0`。
- **核心转型计划（[`PLAN-0239`](plan-synapse-ai-3d-asset-core-rearchitecture.md) · 目标架构 [v9.0](design-synapse-v9-ai-3d-asset-core.md)）****：确立 `synapse` 为面向电影与游戏的 **AI 原生 3D 资产构建流水线算法核**（AI 3D 重建与原生/部件生成、AI 动捕/动作生成/自动绑骨与数字人 PBR、LLM/VLM 大模型直接建模、AI 3D 质检/`Visual-JEV` 与 3D RLVR 后训练）；在流水线内综合调用 `aether`/`fulgur`/`caelum-core` 传统经典确定性核，原生消费 `wgp`（场景/定位/镜头/世界设定/情节）中间语言库；将交互工具/MCP 会话控制/队列与多阶段编排分别归位 `forgekit`/`grand-studio` (`workshop-asset`)/Go `foundary`/`render-farm`，隔离历史视频栈为 `video_legacy`，并基于 Drive `647.71 GiB` 实盘权重推进 `3D-VS1..3D-VS4` `Tier-G` 实卡签收。
- **在途拟议计划（[`PLAN-0236` · `status: draft`](plan-pipeline-model-refresh-and-gdrive-sync.md)）**：在 `foundary#271` 配方对齐与 Drive `2026-12-10`（`951` 文件 / `647.71 GiB`）先期入库基础上，清退 `profiles.py` / `serving_recipes.go` 残余 `401` 仓（含 `Tencent-Hunyuan`、`TRELLIS.2-large`、`Wan4-Open`、`DeepSeek-V4`、`cotracker3`、`hair_strand_comm`），纠偏 `wham`/`multi_hmr`/`buddi`/`qwen2.5-vl-72b` 商用误标，引入 **`Qwen/Qwen4-35B-A3B[-FP8]`（`Apache-2.0`）** / `Qwen4-Max`、**`DeepSeek-V4.1-Flash-1017` / `V4-Flash-Vision-Exp` / `V4-Pro-0813`（`MIT`）**、**`MiniMax-M4/M3.1-Flash/M3/H3`（API / `Track-R` 隔离）**、**`Wan 2.2`** / `lingbot-world` / `Kimodo` / `Direct3D-V3` / `AllTracker` / `Z-Image-Turbo`，并推高云盘清册至 `INDEX.json v2.0.0`。
- **已完成深度去重与收敛主线 (`M102`, 6 PRs, `#577–#582`)**：针对 `v8.1.0` 封板后复核发现的“底座建而未迁、入口多套并行、未导出模块与重复夹具滞留”问题，按 `<= 12 PR/day` 节奏全部落地：
  - **PR-1 (`#577`, `M102-01`)**：归档已封板 `v8.1` 审计/计划，同步 `ARCHITECTURE.md` / `IMPLEMENTATION_PLAN.md` / 索引版本与状态，清理 `test_wire_contracts_doc_sync.py` 过期豁免；
  - **PR-2 (`#578`, `M102-02`)**：将剩余 12 个手拼 HTML 报告迁入 `synapse.io.report_kit` 并移除 0 调用方 `viewer/report_kit.py`；
  - **PR-3 (`#579`, `M102-03`)**：将分散的 `urllib.request` JSON 请求、Gemini 凭证引导与 `_compute_sha256` 助手统一收口至 `bridge/http_json.py` 与 `io/hashing.py`；
  - **PR-4 (`#580`, `M102-04`)**：收口重复 GLB/OBJ/PNG 编解码、`MeshData.compute_normals` 与 `mocap/kinematics.py` 四元数乘法；
  - **PR-5 (`#581`, `M102-05`)**：抽离 `synapse.cli.common.run_script_cli`，统一 7 个基准 CLI 脚本的错误映射与 `--json` 输出包装；
  - **PR-6 (`#582`, `M102-06`)**：将 5 个已测未导出模块接入包级 `__init__.py` 公开导出，将重复 CLI/Camera/FGPP 测试夹具收口至 `tests/_helpers/` 并全量门禁签收。
- **已完成未发布兼容包袱清退主线 (`M103`, 3 PRs, `#584–#586`)**：因尚未正式发布，彻底清退历史兼容契约与过渡垫片：
  - **PR-1 (`#584`, `M103-01`)**：删除 `style_profile.v2.0.0` / `inspection.v1.0` Schema 与 `InspectionReportV1`，移除 `inverse_reconstruct` 阶段别名与旧版嵌入模型别名（收口至 8 份 Schema / 35 个 Stage）；
  - **PR-2 (`#585`, `M103-02`)**：删除废弃 `bridge/vg_bridge.py`（迁入 `bridge/backend.py`）、`main_data_gen`/`--serve-local`/`--scenarios` 旧 CLI 桩、FLOAT `Cryptomatte.ID` 回退与 4 个单用途兼容别名；
  - **PR-3 (`#586`, `M103-03`)**：退役 `justfile` 旧版 `FaceTexBench-v1` 配方并全量同步 SSOT 指标与文档。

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
| **Consolidation (`v8.1.0`)** | **`M97–M101`** | **已封板 (`L2` / 24 PRs · 待 GPU `Tier-G`)**：核心门禁 100% 恢复、安全与 VLM 止血、11/11 跨仓契约合龙、机械拆分与代码/文档/Skill 去冗余、核心 Worker、7 套件防污染锁与 `v8.1.0` 签收 | [**`PLAN-M97-M101` (已归档)**](archive/plans/plan-m97-m101-synapse-v8-1-consolidation-and-hygiene.md) |
| **Deep Dedup (`v8.1.1`)** | **`M102`** | **已封板 (`#577–#582`, 6 PRs)**：文档归档与 SSOT 对齐、12 HTML 报告迁移 `report_kit`、HTTP/Gemini/SHA256 统一、GLB/OBJ/PNG 与法线/四元数收口、7 基准脚本 CLI 包装统一、包级公开导出与 `tests/_helpers/` 夹具收口 | 本文 `§1` |
| **Compat Purge (`v8.1.2`)** | **`M103`** | **已封板 (`#584–#586`, 3 PRs)**：删除未发布旧版 Schema（`v2.0.0`/`v1.0`）与 `InspectionReportV1`、清退 `vg_bridge`/旧 CLI 桩/FLOAT `Cryptomatte`/兼容别名、退役 `FaceTexBench-v1` `justfile` 配方并同步 SSOT | 本文 `§1` |
| **Model Refresh (`Draft`)** | **`PLAN-0236`** | **拟议计划 (`8` 单仓卡 · 📋 Draft)**：接入 `Qwen4-35B-A3B`/`Qwen4-Max`、`DeepSeek-V4.1-Flash`/`V4-Pro`、`MiniMax-M4/M3/H3`（合规隔离）、`Wan 2.2`、`Direct3D-V3`、`Kimodo`，清退 `401` 幻觉仓并同步 Drive `INDEX v2.0.0` | [模型升级与 Drive 同步计划](plan-pipeline-model-refresh-and-gdrive-sync.md) |
| **AI 3D Core (`v9.0` Draft)** | **`PLAN-0239`** | **拟议计划 (9 仓 12 卡 · 📋 Draft)**：转型面向电影/游戏的 AI 原生 3D 资产构建算法核，下沉经典核至 `aether`/`fulgur`、原生接入 `wgp`、工具迁出至 `forgekit`/Go、收敛 7→4 混合流水线并完成 `3D-VS1..3D-VS4` `Tier-G` 实卡签收 | [v9.0 目标设计](design-synapse-v9-ai-3d-asset-core.md) · [PLAN-0239 改造计划](plan-synapse-ai-3d-asset-core-rearchitecture.md) |
| **Post-`v9.0.2` Hardening (`v9.1` Draft)** | **`M104–M108`** | **拟议计划 (5 Waves · 22 PRs · 📋 Draft)**：闭环 `8a8c7f8` 36 项五维审计缺口（恢复门禁、清退侧车伪队列/路径逃逸、原生核 Fail-Closed、`reverse`/`terrain`/`NB3` 接线拆瘦、OKF/RFC/Skill 对齐与 `Tier-G` 封板） | [v9.0.2 深度审查](audit-synapse-v9-holistic-review-2026-12.md) · [PLAN-M104-M108](plan-m104-m108-synapse-v9-1-consolidation-and-closure.md) |

---

## 3. 工程执行铁律与合入验收门禁 (`R-GIT-01..03` / `R-GOV-03`)

1. **分支隔离与控量 (`R-GIT-01`/`02`)**：严禁直推 `main`，每个原子 PR 使用独立 `git worktree` 走 `分支 → PR → Squash Merge`，单 PLAN 每日 **`<= 12 PR`**，标题遵循 `<type>(<scope>): <desc> [<model-tag>]`。
2. **Tier-1 零容忍门禁 (`R-GIT-03`)**：合入前必须本地或 `ubuntu24` 全绿通过：
   - `just py-lint`（强制串行执行 `ruff check`、`ruff format --check`、`import_dag_guard`、`architecture_hygiene_guard`、`wire_guard`、`sync_ruff_ssot`）；
   - `just py-typecheck`（`mypy --strict python/synapse python/dervgen_serving tools/`，零 `|| true`）；
   - `python3 scripts/check_doc_links.py`（全仓 Markdown 0 断链）与受影响域 `pytest`。
3. **诚实分级与防作弊 (`R-GOV-03`)**：严格区分 `Tier-S`（确定性自检/合成）、`Tier-C`（CPU 回放）与 `Tier-G`（实卡 GPU 真值）；严禁硬编码假绿、未接线桩返回退出码 `0` 或静默回退自对比。

---
type: Implementation
title: "PLAN-M88-M91 (v2.0): Synapse 全链路工程闭环、评估基准补齐与数据集建设实施总计划"
description: "基于 PR #414 深度源码评审与架构改善决议（REVIEW-PR414），将 M88–M91 重构为 8 波次（Waves W69–W76）共 24 张可独立落地的原子 PR，并拆解为 4 份里程碑可执行子计划与 1 份评审报告。"
tags: [synapse, plan, pipeline, evaluation, benchmark, dataset, serving, testing, m88, m89, m90, m91]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2027-06-09T00:00:00Z
related_repos: [synapse, aether, foundary, fulgur, caelum-core, all-overview]
sources:
  - resource: "REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md"
    title: "PR #414 深度源码复核、问题评审与架构改善报告"
  - resource: "PLAN-GNM-HEAD-INTEGRATION.md"
    title: "PLAN-GNM-HEAD-INTEGRATION: Google GNM (gnm-v3) 商用 SOTA 人头接入计划"
---
# PLAN-M88-M91 (`v2.0`): Synapse 全链路工程闭环、评估基准补齐与数据集建设实施总计划

> **上游基线**：[ARCHITECTURE.md](../ARCHITECTURE.md) · [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) · [WIRE_CONTRACTS.md](WIRE_CONTRACTS.md)
> **源码核验与评审基线**：`main` @ `f43462d`（含 `PR #409 / #410 / #412 / #413 / #414 / #415`）
> **深度评审与架构改善依据**：↳ [REVIEW-PR414: PR #414 源码复核、问题评审与 8 项架构改善决议](REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md)

---

## 1. 拆解导航（Review + 4 份可落地里程碑子计划）

`v1.0`（PR #414）在单页内合并了 12 张巨型 PR，经逐行源码核验检出 `6×P0 + 4×P1 + 3×P2` 共 13 项问题（含 `../Justfile` 断链、`cli ↔ pipeline` DAG 环路、`import_fgpp` 单文件加载必败、36 个 Serving 适配器死代码与契约分裂、7 条动捕非商用许可错标为 `Apache-2.0`、`spatial_memory: true` 实跑崩溃与滞后于 PR #413 `LiveForgeKitMcpExecutor` 等）。

本 `v2.0` 总计划作为**伞状总控索引**，将原计划彻底拆解为 **1 份实证评审报告 + 4 份可直接领卡执行的子计划（8 个 Worktree 波次 · 24 张 `300~600 LOC` 原子 PR）**：

| 文档 | 类型 | 覆盖里程碑 / 波次 | 原子 PR 数 | CPU/GPU 分工 |
| :--- | :---: | :--- | :---: | :--- |
| **[REVIEW-PR414](REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md)** | `Review` | PR #414 实证评审、`13` 项缺陷、`ADR-M88-01..08` 与 `12 → 24 PR` 映射 | — | 评审依据 |
| **[PLAN-M88](archive/plans/PLAN-M88-PIPELINE-AND-SERVING-CLOSURE.md)** | `Implementation` | **`M88`**（Waves `W69–W70`）：FGPP 透传、Core 阶段与 `VaceAdapter`、`dervgen_serving` 36 适配器去替身、4D `DiffusionRenderer`、子管线真推理、`video-to-asset` 下沉破环与 LoRA/RL 真核 | **7/7 ✅ 已合入**<br>(`#421, #422, #424, #425, #428, #431, #432`) | **7/7 `ubuntu24` CPU 闭环** |
| **[PLAN-M89](archive/plans/PLAN-M89-DATASETS-ASSETS-AND-LICENSE-CLOSURE.md)** | `Implementation` | **`M89`**（Waves `W71–W72`）：全仓许可错标止血与 `decontam_simhash.lock.json`、FGPP Track B Beauty GT 与 `97f` 修复、`AssetRegistry` 10 外部资产、`ReconBench` 轨道视频、`Domain`/`FaceTexBench`/`MotionBench` 与 `<=15 MiB` Tier-Git 夹具 | **6/6 ✅ 已合入**<br>(`#420, #436, #437, #438, #439, #440`) | **6/6 `ubuntu24` CPU 闭环**<br>重数据走 Mirror / Drive |
| **[PLAN-M90](PLAN-M90-EVAL-METRICS-AND-BASELINES-CLOSURE.md)** | `Implementation` | **`M90`**（Waves `W73–W74`）：14/16/22 指标 SSOT 与 `100×` 量纲桥、修 `spatial_memory` 崩溃、真 `.exr` 读取、防“跳项假绿”、三大基准去自测、`OmniMorph` 接 PR #413 MCP、`Couture-Bench`、`justfile` 9 套件与 6 大真卡基线 | **5/6 ✅ CPU 已合入**<br>(`#430, #434, #443, #445, #447`; `M90-06` ⏳ GPU 窗口) | 5/5 `ubuntu24` CPU 闭环<br>1 张 (`PR-M90-06`) 待 Colab GPU |
| **[PLAN-M91](PLAN-M91-VERIFICATION-PARITY-AND-SEAL.md)** | `Implementation` | **`M91`**（Waves `W75–W76`）：`run_cpu_verification.py` E1–E7 真跑、`colab_runner.py` 彻底去 Mock（含 E5/E6/E7）、离线 vs HTTP Serving 实卡 Parity + CUDA VRAM LRU 压测、全域商用防火墙终审与 `M88–M91` CPU 报告/文档封板 | **5/5 ✅ 代码与 CPU 封板已合入**<br>(`#442, #444, #446, #448, #449`) | CPU 全闭环 ✅<br>Colab GPU 实跑 (`M91-02`/`03`) 待窗口 |

---

## 2. 经实证纠偏后的现状缺口总览（Reconciled Baseline @ `f43462d`）

| 领域 | 关键验证断点（已纠偏 PR #414 原文偏差） | 对应子计划 |
| :--- | :--- | :--- |
| **主干与 Serving (`G-P1..P5`)** | 1. `stages/recon.py` 与 `cli/_recon.py` 对单 `.exr` 调 `import_fgpp()` 必败被吞，`ReconPipeline.run` 缺 `normals` 且 `depths` 忽略 `masks`、`cameras` 被覆盖；<br>2. `core.py` 忽略 `fgpp_dir`/`sam2_mask`/`caelum_aov`/`style_profile`，`wan.py` 未在 `VideoResult.metadata` 透传 `reanchor_requests`，`VaceAdapter` 无实卡 `VaceBackendTransport`；<br>3. `dervgen_serving` 12 旧适配器调 `neural_models.py`、`CoutureSynth`/`Dinov2Embed`/`ArcfaceR100` 为伪推理/硬桩、4 个适配器漏覆写 `weights_ready()`、`Rfc0116ServingAdapter` 旁路 `strict_real_3d`、`FoundaryDiffusionRendererBackend` 与服务端 4D/depth/forward 契约断裂；<br>4. `couture/synth.py` 设 `DERVGEN_SERVING_URL` 仍不发 HTTP 却标 `live_inference`；`video-to-asset` 逻辑耦合在 `cli/` 直接注册 Stage 会触发 `cli ↔ pipeline` DAG 死锁；`feature_store`/`local_dpo`/`flow_grpo` 均硬编码测试代理且无训练许可守卫。 | [PLAN-M88](archive/plans/PLAN-M88-PIPELINE-AND-SERVING-CLOSURE.md) |
| **数据集与合规 (`G-D1..D4`)** | 1. **三级存储边界**：`.gitignore` 排除 `data/golden_datasets/` 与 `data/benchmarks/` 是预期算存分离（`R-ENV-03`），真缺口是清单/哈希/拉取与校验脚本；<br>2. **P0 许可事故**：`motion_bench/manifest_v1.json` 缺 `commercial_allowed` 且将 7 条 `CC-BY-NC-ND-4.0`/`SFU-Academic` 错标为 `Apache-2.0`；`assets/assets_manifest.json` 违规在公网 HF 托管 Mixamo 且与 `benchmark_assets_manifest.json` 存在 3 处 SHA-256 冲突；<br>3. **FGPP 与外部资产**：Track A 已有 Beauty GT，缺 Beauty GT 且有 `idx % 17` 相机像素错位的是 **Track B**；`DatasetConfig` 默认 `num_frames=60` 违背 `4k+1`；`AssetRegistry` 丢弃 `asset.url` 且与 `prepare_benchmark_assets.py` 路径脱节；<br>4. **下游语料**：`ReconBench` 24/24 无轨道视频；`Domain Recon` 32 条缺实样；`FaceTexBench-v2` 28 条 `simhash64` 全为顺序假占位符且 Track B 缺路径与肖像授权分层；`decontam_simhash.lock.json` 缺失；`MotionBench` `D01` 为纯骨骼重定向非视频；`morph/benchmarks.py` 仍含 9 条 `vault://` + 21 条 `file:///fixtures/` 虚构 URI。 | [PLAN-M89](archive/plans/PLAN-M89-DATASETS-ASSETS-AND-LICENSE-CLOSURE.md) |
| **评估体系与基线 (`G-E1..E4`)** | 1. **指标口径与崩溃**：`compare.py`（14 项）与 `profiles.py`（16/22 项）分裂，`watertight_pct`（`0..100`）与 `is_watertight`（`0..1`）差 `100×`，`uv_stretch` 零实现；`_try_load_exr_sequence` 只读 `.npy` 不读 `.exr`；`t5_spatia_corridor_200f_memory.json` 传 `"spatial_memory": true` 触发 `wan.py → scheduler.py:580` 崩溃；<br>2. **防跳项假绿**：`evaluate_bundle` 仅校对已测键、`aggregate_four_track_scores` 跳过空赛道、`bench_runner.py:496` 丢弃 `dino_cosine_sim`/`lpips_vgg`；`temporal.py` 为 **R3D-18**（非 I3D）；`test_m51_governance.py` 硬锁 `mock_clean` 为冠军；<br>3. **下游去自测**：`run_e2e_eval` 不跑 Stage 1–5；`run_face_tex_bench.py` v2 忽略 `--data-dir`、`face_tex_ablation.py` B2 硬编码 `light_flip_de=1.5` 且 B1/B3 漏 `renderer`；`OmniMorph` 仅需将 PR #413 已交付的 `LiveForgeKitMcpExecutor` 接入 `morph/benchmarks.py`；`Couture` 缺 `G-CHS-01..06` 批量评估器；小写 [justfile](../justfile) 仅覆盖 3/9 大评测套件。 | [PLAN-M90](PLAN-M90-EVAL-METRICS-AND-BASELINES-CLOSURE.md) |
| **全真验证与 Parity (`G-E3` / `M91`)** | 1. `run_cpu_verification.py` 漏 `e6`、E5 只数文件、E7 造合成报告；<br>2. `colab_runner.py` `EXPERIMENTS` 漏 `e5`/`e6`、未知 stage 静默 `"PASS"`、`real-gpu` 下 E1 无消融、E2/E3 回跑 CPU、E4/E7 用 `build_mock_dit_backbone`、E6 用 48×48 正弦+球体+`python` 后端；<br>3. 既有单测已覆盖 GPL/RFC-0116 防火墙/HITL 900s/CPU VRAM LRU，真缺口为 **离线库 vs HTTP Serving 实卡 Parity**、**真 CUDA VRAM LRU 压测** 与 **旧 RFC-0094/`ProviderRouter` 商业策略补漏**。 | [PLAN-M91](PLAN-M91-VERIFICATION-PARITY-AND-SEAL.md) |

---

## 3. 全局 8 波次依赖拓扑与并轨策略 (`Waves W69–W76` · 24 原子 PR)

```mermaid
flowchart TD
    classDef m88 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef m89 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef m90 fill:#312e81,stroke:#6366f1,color:#eef2ff
    classDef m91 fill:#7c2d12,stroke:#f97316,color:#fff7ed
    classDef gpu fill:#7f1d1d,stroke:#ef4444,color:#fef2f2

    W69["Wave W69 (M88)<br/>PR-M88-01 ∥ 02 ∥ 03 ∥ 04<br/>FGPP / Core+VACE / Serving 去替身"]:::m88
    W71["Wave W71 (M89)<br/>PR-M89-01 (P0合规) ∥ 02 (FGPP) ∥ 03 (10外资)"]:::m89
    W70["Wave W70 (M88)<br/>PR-M88-05 ∥ 06 (破环+3 Stage) ∥ 07 (LoRA/RL)"]:::m88
    W72["Wave W72 (M89)<br/>PR-M89-04 (Recon/Domain) ∥ 05 (FaceTex) ∥ 06 (Motion/Fixtures)"]:::m89
    W73["Wave W73 (M90)<br/>PR-M90-01 → 02 (全指标+反假绿) ∥ 03 (去自测)"]:::m90
    W74["Wave W74 (M90)<br/>PR-M90-04 (Morph/Couture/justfile) → 05 (双区榜+NEG)"]:::m90
    W75["Wave W75 (M91)<br/>PR-M91-01 (CPU E1-E7) ∥ PR-M91-04 (商用防火墙终审)"]:::m91
    GPU_WIN["Colab L4/A100 实卡窗口<br/>PR-M90-06 (6大真基线) ∥ PR-M91-02 (Colab真跑) ∥ PR-M91-03 (Serving Parity)"]:::gpu
    SEAL["Wave W76 收口<br/>PR-M91-05 (双端报告刷新 · 文档/技能同步 · 封板)"]:::m91

    W69 --> W70
    W71 --> W72
    W69 & W70 & W72 --> W73 --> W74
    W70 & W73 --> W75
    W74 & W75 --> GPU_WIN --> SEAL
```

> **并行度与并发协同提示**：
> 1. **跨里程碑并行**：`Wave W69`（`M88` 主干接线）与 `Wave W71`（`M89-01` P0 许可证止血与清单修复）互不冲突，可立即在 3–4 个独立 `git worktree` 中同步启动；
> 2. **与 [PLAN-GNM-HEAD-INTEGRATION.md](archive/plans/PLAN-GNM-HEAD-INTEGRATION.md) (`PR #415`) 零冲突**：遵循 `ADR-M88-08`，`PR-M88-04` 保留 `FACE_TEX_ADAPTER_CLASSES` 扩展槽，`PR-M89-05` / `PR-M90-03` 仅扩展 `manifest_v2.json` Track B 路径与实拍加载，不改动 GNM 消融轨与 `gnm_model.py`；
> 3. **日均 PR 限额合规 (`R-GIT-02`)**：单日同一 PLAN `<= 12 PR`，建议按 2 个 Wave/天（6–7 PR/天）节奏稳态合入。

---

## 4. 关键红线与反作弊验证不变量 (`Verification Invariants`)

1. **禁止无真值“自我对表” (`R-GOV-03`)**：`FaceTexBench-v2` Track B、`Domain Recon`、`OmniMorph` 46 用例与 `Recon-E2E` 在严格评测模式下不得回退程序化生成或静态硬编码数值（缺真资产退码 `20`，缺实引擎退码 `30`）。
2. **禁止隐式跳过未测指标与空赛道 (`ADR-M88-05`)**：`Synapse-Bench` 4-Track 汇总与 `evaluate_bundle` 必须校验必测集合完整率 `coverage_ratio` 并统一 `watertight_pct` (`100×`) 与 `uv_area_distortion_ratio` 口径，缺失必测项一律判红失败。
3. **测试替身与生产服务严格物理隔离 (`ADR-M88-02`)**：`neural_models.py` 12 个合成网、`_project_primary_weight` 标量投影、`LinearProjectionEncoder`、`MockJevTransport`、`SimulatedForgeKitExecutor` 仅在显式 mock/simulate 标志下可用且输出必须带 `"is_mock": true`，生产默认路径 100% Fail-Closed；严禁未调用远端模型却写入 `"execution_mode": "live_inference"`。
4. **商用许可证物理隔离与零污染 (`ADR-M88-04`)**：Bandai/LAFAN1 (`CC-BY-NC-ND-4.0`)、SFU (`SFU-Academic`)、Mixamo (`Adobe-Mixamo-ToS`) 与非商用权重（`DiffusionRenderer`/`GVHMR`/`Hunyuan3D-Part`/`HairStep`/`ArcFace-R100`/`SMIRK`/`HaMeR`）严禁出现在公网商用镜像、商业训练分片或 `commercial_only=True` 路由池中。
5. **5-Tier Import DAG 与双端门禁零破损 (`ADR-M88-01`)**：每次合入前自跑 `just py-lint`、`mypy --strict`、`just py-test`、`tools/import_dag_guard.py --check`、`tools/wire_guard.py --check --require-aether` 与 `scripts/check_doc_links.py`（严禁大小写断链）。

---

## 5. 总验收完成定义（Overall DoD）

- [x] **M88 全流程零断链（7/7 ✅ `#421, #422, #424, #425, #428, #431, #432`）**：7 张原子 PR 全绿合入；FGPP → 视频生成/编辑 → 手术刀合成 → Video-to-3D → 重拓扑/质检/精修 → LoRA/RL 飞轮与 31 个 `JobBundleWorker` Stage 在真实契约下零静默丢弃、零假 `live_inference`、零 `cli ↔ pipeline` 环路。
- [x] **M89 数据集齐备且合规零污点（6/6 ✅ `#420, #436, #437, #438, #439, #440`）**：6 张原子 PR 全绿合入；`motion_bench` 7 条非商用许可与公网 Mixamo 违规彻底清零，`decontam_simhash.lock.json`（52 资产指纹）落地，Track B Beauty GT + 97f 帧对齐 + `4k+1` 默认帧数修复，三级存储（`Tier-Git 0.47 MiB <= 15 MiB` / `Tier-Mirror` / `Tier-Drive`）所有拉取与校验脚本均通过 `--verify`。
- [ ] **M90 评估体系无假绿且 6 榜真卡锚定（5/6 CPU 代码 ✅ `#430, #434, #443, #445, #447`；`PR-M90-06` ⏳ 待 Colab L4/A100 GPU 窗口）**：指标 SSOT / `100×` 量纲桥 / 真 `.exr` / 反跳项假绿 / 三大基准去程序化自测 / `OmniMorph` Live MCP / `Couture-Bench` `G-CHS-01..06` / 小写 [justfile](../justfile) 9 大套件 / `4track.v2` 双区隔离排行榜与 `NEG-M90-01..06` 全绿合入；待在 Colab L4/A100 窗口执行 `PR-M90-06` 补齐 6 份真实非 Mock GPU 锚点。
- [ ] **M91 双端真跑与 Parity 封板（5/5 代码与 CPU 验收 ✅ `#442, #444, #446, #448, #449`；Colab GPU 实跑 ⏳ 待窗口）**：`ubuntu24` 原生 `@aether//geo` E1–E7 全真跑通并刷新 `ubuntu24_cpu_verification_report.json`（50 场景、`131/131` EXR SHA-256 核验），全域 38 服务商用防火墙终审与 `colab_runner`/`run_serving_parity_suite` 零 Mock AST/CPU 契约全绿；待在 Colab L4/A100 实卡窗口补跑 `colab_runner.py --mode real-gpu --exp all` 与 `run_serving_parity_suite.py --mode real-gpu --json` 并归档 GPU 摘要。

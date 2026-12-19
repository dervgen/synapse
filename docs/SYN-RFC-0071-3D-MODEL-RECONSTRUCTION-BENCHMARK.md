---
type: RFC
rfc_status: Implemented
rfc_id: "SYN-RFC-0071"
title: "SYN-RFC-0071: 面向白模多视角与视频的 3D 模型重建评测基准与全链路消融框架 (ReconBench-v1)"
description: "参照 MotionBench-v1 骨骼动画重建评测范式，构建涵盖 6 级复杂度高质量 3D GT 模型集（简单几何至人体全身/服饰）、双渲染器确定性白模多视角与环绕视频渲染、可插拔经典/神经前处理与后处理消融管线、Sim(3) 规范配准下 GT 对比与独立 3D 质量双维评测，以及四档自动化回归门禁与 Colab GPU 调度体系的完整规范。"
tags: [synapse, rfc, benchmark, 3d_reconstruction, whitebox, multi_view, ablation, evaluation, recon_bench]
status: active
created_date: "2026-12-07"
last_revised: "2026-12-08"
stale_after: 2028-12-07T00:00:00Z
related_repos: [synapse, aether, fulgur, caelum-core, foundary, all-overview]
---
# SYN-RFC-0071: 面向白模多视角与视频的 3D 模型重建评测基准与全链路消融框架 (`ReconBench-v1`)

> **Namespace Alias**: `SYN-RFC-0071` (repo-local design RFC). Not to be confused with ecosystem-canonical `all-overview/rfcs/0071` (`unified-declarative-python-scene-and-render-graph-assembler.md`).

- **RFC 编号**: `SYN-RFC-0071`
- **标题**: 面向白模多视角与视频的 3D 模型重建评测基准与全链路消融框架 (`ReconBench-v1`)
- **状态**: `Implemented (v1.0 — PLAN-M77-M81 M77–M81 全量落地封板)`
- **创建日期**: `2026-12-07`
- **最后修订**: `2026-12-07 (v1.0 — 全量 M77–M81 代码、测试与门禁落地完成)`
- **发起方**: DervGen 三维重建与评测架构组 (`[gemini4-neon]`)
- **关联 PR / Issue**: `PR #374`（RFC/Plan）、`PR #376`（M77）、`PR #377`（M78）、`PR #378`（M79）、`PR #379`（M80）及 M81 封板 PR
- **关联落地计划 (Layer C)**: [PLAN-M77-M81-RECON-BENCH-V1.md](archive/plans/PLAN-M77-M81-RECON-BENCH-V1.md)（`M77–M81` · Waves `W64–W68` · 14 项原子 PR `PR-RB01 ~ PR-RB14`）
- **参照范式与仓库内基线**: [MotionBench-v1 README](../benchmarks/motion_bench/README.md) · [motion_bench.py](../python/synapse/bench/motion_bench.py) · [model_evaluator.py](../python/synapse/inspect/model_evaluator.py) · [profiles.py](../python/synapse/models/profiles.py) · [postprocess.py](../python/dervgen_serving/postprocess.py)
- **关联仓库与生态规约**: `synapse`, `aether`, `fulgur`, `caelum-core`, `foundary`, `all-overview` · [SYN-RFC-0060](SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) · [SYN-RFC-0062](SYN-RFC-0062-INVERSE-RENDERING-AND-3D-NEURAL-CLOSED-LOOP.md) · [SYN-RFC-0063](SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md) · [SYN-RFC-0070](SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md) · 生态 `RFC 0039` / `RFC 0044` / `RFC 0098` / `RFC 0099` / `RFC 0100` / `RFC 0105` / `RFC 0106`

---

## §0 仓库与模块就绪状态矩阵 (`Repository Readiness Matrix · 2026-12-07 实核`)

> [!IMPORTANT]
> 本 RFC 涉及 `6` 个生态仓库的协同契约，但全部新增基准代码与调度包装**收敛于 `synapse` 仓库落地**，其余 5 个仓库仅以既有稳定接口作为只读上游/运行底座，零跨仓破坏性变更。下表按 `2026-12-07` 实核状态诚实填报。

| 仓库 (层级) | 存在 | 代码成熟度 | 无头模式 | 已有可直接复用的底座与符号 | 本 RFC (`ReconBench-v1`) 增量范围 |
|---|:---:|:---:|:---:|---|---|
| **`synapse`** (`L2.5` · `b031612`) | ✅ | 🟢 生产级 | ✅ | `MotionBench-v1` 全套范式（[motion_bench.py](../python/synapse/bench/motion_bench.py)、[run_motion_bench.py](../scripts/run_motion_bench.py)、[run_motion_bench_nightly_gpu.py](../scripts/run_motion_bench_nightly_gpu.py)）；`STUDIO_MODEL_PROFILES`（10 档案）；`dervgen_serving/postprocess.py`；`inspect/{model_evaluator,align,geometry_gate,jev_critic,eval_report}.py`；`metrics/{roundtrip,profiles,image_quality,perceptual}.py`；`bench/{registry,jev_eval_bench,traceboard_export}.py` | **主施工仓（14 卡）**：新增 `ReconBench-v1` 6 级 GT 清单与白模多视角/环绕视频工厂、Sim(3) 配准与双维评测核、可插拔 `Pre -> Recon -> Post` 消融引擎、统一 Runner/HTML/Traceboard、CLI/Worker Stage 与 Colab GPU Nightly/Weekly 包装 |
| **`aether`** (`L0`) | ✅ | 🟢 生产级 | ✅ | `@aether//geo`（`optimize_reconstructed_mesh`、`MeshOpt-Pipe` S0–S6、`remesh_guided_cross_field_quad`、`evaluate_quad_quality_and_diagnose`、`compute_geometry_simhash64`、`kd_tree_closest_points`、`compute_chamfer_distance`）；`@aether//metrics`（`hausdorff95`）；`@aether//io`（5 格式导出） | **零改造消费**：经 `synapse.bridge.aether_bridge` 与 `aether_geo` (`cp312`) 调用所有重计算几何算子与后处理流水线 |
| **`fulgur`** (`L1`) | ✅ | 🟢 生产级 | ✅ | `tools/asset-viewer --headless --require-rhi --camera-path-json --diag-mode <pbr\|clay_normal\|wireframe_overlay\|uv_checker>`；实时 Vulkan/D3D12 离屏渲染 | **零改造消费**：作为 `ReconBench-v1` 默认白模多视角与 60 帧环绕视频真值渲染器（与 `MotionBench-v1` 默认渲染器一致） |
| **`caelum-core`** (`L2`) | ✅ | 🟢 生产级 | ✅ | 离线路径追踪与 `fgpp_exporter`，物理级白模/PBR 真值渲染 | **零改造消费**：作为 `--renderer caelum` 离线光追参考真值与 `--renderer both` 跨渲染器一致性检验对标轨 |
| **`foundary`** (`L1`) | ✅ | 🟢 生产级 | ✅ | `serving_recipes.go`（`Qwen2.5-VL-7B/72B` + `visual_jev` LoRA、`--limit-mm-per-prompt image=8`）与 Colab 算力调度 | **零改造消费**：可选挂载 `QuadJevCritic` / `EnsembleJevCritic` 执行无参考感知缺陷评估 |
| **`all-overview`** (`L-1`) | ✅ | 🟢 生产级 | ⬜ | `RFC 0077`（SPDX 许可白名单）、`RFC 0098/0099/0100/0105/0106`、Google Drive SSOT V2.1 算存分离规范 | **只读参考**：复用 SPDX 白名单、Google Drive `/dervgen/data/benchmarks/` 目录规范与 `SimHash64` 防污染标准 |

---

## §1 摘要、动机、目标与非目标 (`Summary, Goals & Non-Goals`)

### 1.1 背景与痛点

`synapse` 在骨骼动画重建方向已建成一套成熟且经受实战检验的自动化评测体系 **`MotionBench-v1`**（`PR #364–#372`）：
- 以**版本化分级 GT 清单**（`manifest_v1.json`，Tier A–G，SHA256 校验，大文件归档 Google Drive）为单一事实源；
- 用 **`fulgur` / `caelum-core` 双渲染器**将已知 3D 骨骼真值渲染为确定性视频；
- 统一驱动多重建后端（`GVHMR`、`PromptHMR` 等）与后处理算子（`zero_slip_ik`、多 Rig 重定向）输出 3D 骨骼；
- 计算多维量化指标、执行 **Hard Gate + Baseline Delta Gate**（退出码 `0/20/30/40`），产出 **5 维 SVG 雷达图 HTML 仪表盘 + Traceboard `.tbevt`**，并以 **4 档执行模式**（`fast` / `cpu-replay` / `gpu-nightly` / `gpu-weekly-all`）无缝接入调度系统。

反观 **3D 网格/模型重建方向**（多视角图片与环绕视频 -> 3D 网格重建），尽管生态内已具备零散积木——如 `STUDIO_MODEL_PROFILES`（9 族 10 档案）、`RFC 0100 MeshOpt-Pipe`、`inspect/model_evaluator.py`（批量单模型拓扑/渲染评估）、`scripts/run_roundtrip_verification.py`（单球体玩具对比）以及 `RFC 0106 Jev-Eval-Bench`（专测 VLM 判官自身）——但仍存在 **5 大系统性空白**：

1. **缺乏从简到繁的分级 3D GT 白模评测集**：现有 `run_roundtrip_verification.py` 仅用单个 UV 球体，无法暴露硬表面锐棱塌陷、薄壳/树叶误封口、复杂雕刻细节流失，以及**人体全身/四肢/五指/面容解剖比例与对称性畸变**等真实生产痛点；
2. **纹理/光照与纯几何重建误差混杂**：直接用带复杂贴图和强高光的 RGB 图评测 3D 重建模型时，难以区分误差来自“模型几何恢复失败”还是“阴影/反光烘焙干扰”。通过 **3D 渲染中性白模（Clay / Whitebox）多视角图与环绕视频**，可将**几何重建能力**与**光照/纹理变量**严格解耦，同时支持按需切换 `textured` 对照轨；
3. **缺少统一可插拔的「前处理 × 重建模型 × 后处理」消融矩阵**：无法在同一套 GT、同一组相机、同一套指标下，量化回答诸如“增加 `BiRefNet + CLAHE` 前处理提升多少 Chamfer？”、“`TRELLIS.2` 裸出模 vs 叠加 `@aether//geo` `MeshOpt-Pipe` vs 叠加 `Judge-Solver Hybrid H3` 分别带来多少 `F-Score`、`HD95`、`QuadScore` 与 `Visual-JEV` 净增益？”；
4. **缺少统一的 `Sim(3)` 刚体/尺度双轨配准与双维评估体系**：不同 3D 重建模型输出的朝向、质心与尺度各不相同；直接算 Chamfer 往往被尺度/姿态漂移淹没。需要像 `MotionBench-v1` 区分 `MPJPE` 与 `PA-MPJPE` 一样，同时输出 **Metric 原始尺度误差** 与 **`Sim(3)` 对齐后纯形体误差**，并把 **GT 有参考对比（Accuracy / Completeness / HD95 / 3D IoU / 新视角重渲染一致性）** 与 **无参考生成质量评估（拓扑流形/水密/四边面边流/曲率噪声/`Visual-JEV` 感知缺陷）** 收敛至一张统一评分卡；
5. **缺少 PR/Daily/Weekly 四档无状态回归门禁**：改动前处理、重建适配器或 `@aether//geo` 后处理参数后，缺乏 `< 30s` PR 快检与 Colab GPU Nightly/Weekly 自动化基线比对机制。

### 1.2 核心目标 (`Goals`)

直接承接四项核心需求并完全对齐 `MotionBench-v1` 工程范式：
1. **构建 6 级复杂度高质量 3D GT 模型集 (`Tier A–F`，24 模型)**：覆盖简单几何体、硬表面机械/道具、薄壁开放表面/植被、高细节有机雕塑、**标准与复杂人体（T-Pose/A-Pose 裸模、手足面部特写、分层服饰数字人）** 及对抗压力用例；严格遵循 SPDX 商用许可分级与 `SimHash64` 去污染锁，大体积资产托管 Google Drive SSOT。
2. **建立确定性 3D 白模多视角与环绕视频渲染管线**：默认以 `fulgur`（实时 Vulkan/D3D12）与可选 `caelum-core`（离线路径追踪）渲染中性白模（`clay_matte` / `clay_normal` / 可选 `textured_pbr`）多视角图片（`Rig-4V` / `6V` / `8V` / `12V`）及 60 帧环绕视频（`Rig-Orbit-60F`），同步导出精确相机内外参（`camera_rig.json`）与 FGPP 深度/法线/轮廓真值。
3. **打造可插拔「前处理 → 多模型 3D 重建 → 后处理」消融引擎**：统一注册经典算法与神经模型两类前处理算子、多族 3D 重建模型适配器（含纯 CPU `visual_hull_sdf` 几何基线、`replay` 回放轨、`TRELLIS`/`TRELLIS.2`/`TripoSG`/`InstantMesh`/`Hunyuan3D`/`DUSt3R+SAM2`/`ComposableHuman`/`ReconPipeline`）及经典（`RFC 0100 MeshOpt-Pipe`）与混合（`RFC 0105/0106 Judge-Solver Hybrid`）后处理算子，通过声明式配方（`recipes_v1.yaml`）一键执行多路消融对比。
4. **建立双维评测评分卡（GT 差异对比 × 独立生成质量）与四档回归门禁**：完成粗到精 `Sim(3)`/`SE(3)` 规范配准，输出覆盖 5 大支柱（`3D Geometry` / `Multi-View Fidelity` / `Topology & Mesh Health` / `Anatomy & Detail` / `Visual-JEV & Readiness`）的统一评分卡、Hard Gate + Baseline Delta Gate（确定性退出码 `0/10/20/30/40/60`）、自包含 HTML 仪表盘（5 维 SVG 雷达图 + 模型×配方消融热力表 + 多视角 GT/Pred 对比图带 + 历史趋势折线）与 Traceboard `.tbevt` 导出。

### 1.3 明确非目标 (`Non-Goals`)

- **严禁违反 Server-side Zero-Python 铁律 (`R-GO-01` / `R-OPS-04`)**：不构建常驻 HTTP/WebSocket 评测大盘或本地定时守护进程；所有评测与 Colab GPU 包装器均为单次执行即退出的无状态 CLI / `JobBundleWorker` Stage。
- **严禁向 Git 仓库提交大型二进制网格或视频文件**：Git 仅存放轻量化 JSON/YAML 清单、基线数字、`fast` 模式程序化配方与文档；所有高质量 GT `.glb`/`.fmesh.bin`、多视角 PNG、环绕 MP4 与回放包统一存放在 Google Drive SSOT（`gdrive:dervgen/data/benchmarks/recon_bench_v1/`）。
- **严禁引入 GPL 依赖或纯 Python 逐面重算 (`R-LIC-01` / `R-PY-01`)**：严禁在 `synapse` 生产与基准核心中引入 `pymeshlab` / `CGAL`；重网格、BVH 距离与 Quad 拓扑分析优先走 `@aether//geo` / `@aether//metrics` C++20 扩展，Python 端仅保留 NumPy/SciPy 向量化 Oracle 回退。
- **严禁以随机噪声或假网格掩盖缺失模型 (`R-GOV-03`)**：GPU 套件模式缺失真实权重或推理服务时必须 Fail-Closed 抛出 `BackendUnavailableError`（退出码 `30`），严禁静默降级为球体/噪声返回 `0`。
- **不取代 `QuadFlow-Bench` (`RFC 0100`) 或 `Jev-Eval-Bench` (`RFC 0106`)**：二者分别专攻“纯重拓扑布线”与“VLM 判官自身校准”；`ReconBench-v1` 聚焦**端到端“白模多视角/视频 → 前处理 → 3D 模型重建 → 后处理”全链路重建精度与资产可用性评测**，并向上复用二者的指标契约。

---

## §2 与 `MotionBench-v1` 及生态 RFC 的对标与正交边界

### 2.1 `MotionBench-v1` → `ReconBench-v1` 架构 1:1 映射表

| 设计维度 | `MotionBench-v1`（骨骼动画重建基准 · 已落地） | **`ReconBench-v1`（3D 模型重建基准 · 本 RFC）** |
|---|---|---|
| **清单与门禁核心模块** | [python/synapse/bench/motion_bench.py](../python/synapse/bench/motion_bench.py) | `python/synapse/bench/recon_bench.py` |
| **核心领域评测指标模块** | `python/synapse/metrics/motion_fidelity.py` | `python/synapse/metrics/recon_fidelity.py`（复用 [roundtrip.py](../python/synapse/metrics/roundtrip.py) & [profiles.py](../python/synapse/metrics/profiles.py)） |
| **空间配准策略** | 原始世界系 `MPJPE`/`W-MPJPE` vs Procrustes 对齐 `PA-MPJPE` | 原始尺度 `metric_chamfer_mm`/`scale_abs_err` vs `Sim(3)` 配准 `sim3_chamfer_mm`（`inspect/mesh_align_3d.py`） |
| **版本化清单与基线** | `benchmarks/motion_bench/{manifest_v1,baseline_v1}.json` | `benchmarks/recon_bench/{manifest_v1,baseline_v1}.json` + `recipes_v1.yaml` |
| **GT 数据与渲染构建脚本** | [scripts/build_motion_bench_dataset.py](../scripts/build_motion_bench_dataset.py) | `scripts/build_recon_bench_dataset.py` + `scripts/fetch_recon_bench_assets.py` |
| **默认与对标渲染器** | `fulgur`（默认） / `caelum` / `both` | `fulgur`（默认 `--diag-mode clay_normal/whitebox`） / `caelum` / `both` |
| **统一多后端执行器** | [scripts/run_motion_bench.py](../scripts/run_motion_bench.py) | `scripts/run_recon_bench.py`（支持 `--models` × `--recipes` 二维消融矩阵） |
| **HTML 仪表盘与 Traceboard** | `python/synapse/bench/motion_report.py`（5 维 SVG 雷达 + 趋势图） | `python/synapse/bench/recon_report.py`（5 维 SVG 雷达 + 消融热力表 + 多视角 GT/Pred 图带 + 趋势图） |
| **Colab GPU 调度包装器** | [scripts/run_motion_bench_nightly_gpu.py](../scripts/run_motion_bench_nightly_gpu.py) | `scripts/run_recon_bench_nightly_gpu.py`（`--suite nightly-6 \| weekly-all`） |
| **`justfile` 快捷入口** | `just motion-bench-{fast,replay,weekly}` | `just recon-bench-{fast,replay,weekly}` |
| **Google Drive SSOT 根目录** | `gdrive:dervgen/data/benchmarks/motion_bench_v1` | `gdrive:dervgen/data/benchmarks/recon_bench_v1` |
| **确定性退出码** | `0` / `20` / `30` / `40` | `0` / `10` / `20` / `30` / `40` / `60`（含 `SimHash64` 污染拦截） |

### 2.2 与相邻 RFC 的正交边界

| 上下游规范 | 既有职责 | `SYN-RFC-0071` (`ReconBench-v1`) 的复用与增量边界 |
|---|---|---|
| **生态 `RFC 0099`** | 9 族 10 档案多模型在线推理工作台（`STUDIO_MODEL_PROFILES`） | 直接复用 `STUDIO_MODEL_PROFILES` 与 `VRAMBudgetManager` 执行多模型横向评测，不另建重复模型注册表 |
| **生态 `RFC 0100`** | 纯 C++20 7 阶段经典网格优化 `MeshOpt-Pipe` | 将 `MeshOpt-Pipe` 各阶段（S1–S6 及 5 档预设）注册为 `PostprocessStage`，用真实重建输出量化消融每阶段增益 |
| **生态 `RFC 0105 / 0106`** | Quad+Rig+UV 语料、13 探针 `QuadJevCritic` 与 `Judge-Solver Hybrid` | 复用 `SimHash64` 防污染核、`QuadScore`、`QuadJevCritic`（独立质量轴）及 `H1/H3`（神经混合后处理阶段） |
| **仓库 `SYN-RFC-0063`** | 4 级测试金字塔与防静默失败三问 | `ReconBench-v1` 的 `fast` 归入 Tier-1/2 CI，`cpu-replay` 与 `gpu-nightly/weekly` 归入 Tier-3 回归体系 |
| **仓库 `SYN-RFC-0070`** | RL 增强 LoRA 训练与 RSI 晋级门禁 | `ReconBenchScorecard` 可直接导出为 `RL/RSI` 单调晋级门禁与消融证据源 |

---

## §3 总体架构与端到端数据流

```mermaid
flowchart TB
    subgraph S1["Stage 1: 6 级高质量 3D GT 模型集 (24 Assets · SPDX + SimHash64)"]
        GT["Tier A 几何基元 · Tier B 硬表面 · Tier C 薄壳/拓扑<br/>Tier D 复杂雕塑 · Tier E 人体全谱系 (基础/细节/服饰) · Tier F 对抗"]
    end

    subgraph S2["Stage 2: 确定性白模多视角 & 环绕视频渲染 (fulgur 默认 / caelum 对标)"]
        REND["build_recon_bench_dataset.py<br/>Clay Matte / Clay Normal / Textured (可选)<br/>Rig-4V / 6V / 8V / 12V / Orbit-60F + camera_rig.json + FGPP GT"]
    end

    subgraph S3["Stage 3: 可插拔「前处理 -> 3D 重建 -> 后处理」消融流水线"]
        PRE["PreprocessStage[]<br/>经典: Alpha抠图/居中裁剪/D65白平衡/CLAHE/关键帧选择<br/>模型: BiRefNet/SAM2/SR-2x/MV-Adapter扩视/Delight"]
        REC["ReconModelAdapter<br/>CPU基线: visual_hull_sdf / replay<br/>多视角&单图: InstantMesh / TripoSG / TRELLIS / TRELLIS.2 / Hunyuan3D<br/>视频&人体: DUSt3R+SAM2 / ReconPipeline / ComposableHuman"]
        POST["PostprocessStage[]<br/>经典(@aether//geo): PCA贴地/26向内壳剔除/Taubin+Remesh/Quad重拓扑/QEM/xatlas烘焙<br/>混合(RFC 0105/0106): UV-Delight / Hybrid H1 / H3微距手术 / UniRig弯曲检查"]
        PRE --> REC --> POST
    end

    subgraph S4["Stage 4: Sim(3) 规范配准与双维对比评估"]
        ALN["mesh_align_3d.py: 粗配准(PCA+八面体/Fibonacci轮廓) -> 精配准(Multi-Start ICP)<br/>同时保留 Metric 原始尺度误差 与 Sim(3) 纯形体误差"]
        AX1["Axis 1: 有参考 GT 对比 (Δ-Fidelity)<br/>Accuracy/Completeness Chamfer · HD95 · F-Score · 3D IoU · Normal Cos<br/>未见新视角重渲染 IoU/Depth/Normal/SSIM/DINO · 人体局部ROI & 对称性"]
        AX2["Axis 2: 无参考生成质量 (Intrinsic Quality)<br/>Tier-0 流形/水密/自交/碎壳 · QuadScore/边流/极点 · 曲率粗糙度<br/>可选 QuadJevCritic 13 探针 · 耗时/显存/面数"]
        ALN --> AX1
        POST --> AX2
    end

    subgraph S5["Stage 5: 门禁、消融榜单与调度归档"]
        GATE["ReconBenchGatePolicy (Hard Gate + Baseline Delta Gate)<br/>退出码 0 / 10 / 20 / 30 / 40 / 60"]
        REP["HTML 仪表盘 (5维SVG雷达 + 模型×配方消融热力表 + GT/Pred多视角图带)<br/>Traceboard .tbevt + baseline_v1.json"]
        AX1 & AX2 --> GATE --> REP
    end

    GT --> REND --> PRE
    GT -. "GT Mesh & Camera Rig" .-> ALN
```

---

## §4 分级高质量 3D Ground-Truth 模型集合规范 (`Tier A – Tier F`)

> **详细规约已下沉**: §4–§8（GT 集合、白模渲染协议、消融管线、双维指标与四档调度） 完整参数矩阵与细表已无损迁至 [SYN-RFC-0071-PIPELINE-AND-EVAL-SPEC.md](SYN-RFC-0071-PIPELINE-AND-EVAL-SPEC.md)，以保持本 RFC 主文档 `<= 30 KB`。

## §9 核心架构决策与替代方案权衡 (`ADRs & Alternatives`)

### 9.1 关键技术决议 (`ADR-RB-01` ~ `ADR-RB-06`)

| 编号 | 决策主题 | 选定方案 | 否决方案与权衡依据 |
|---|---|---|---|
| **`ADR-RB-01`** | **渲染输入介质** | **默认中性白模（`clay_matte`）为主评测轨，保留 `clay_normal` 与 `textured_pbr` 可选对照开关** | 否决“仅用原贴图渲染”：带贴图与高光会混淆几何误差与材质/光照误差，无法公平对比无贴图几何重建模型（如 `TripoSG` / `Visual Hull`）与带 PBR 模型（`TRELLIS.2` / `Hunyuan3D`） |
| **`ADR-RB-02`** | **3D 配准策略** | **双轨配准：强制同时输出 `SE(3)` 真实尺度指标 + `Sim(3)` 缩放对齐指标** | 否决“仅算原始坐标 Chamfer”（会导致任意尺度的 SOTA 模型直接 0 分）或“仅算 `Sim(3)` 归一化 Chamfer”（会掩盖米制尺度失真，对数字人与场景装配致命） |
| **`ADR-RB-03`** | **CPU 零 GPU 几何基线** | **内建纯 CPU `visual_hull_sdf`（多视角剪影雕刻 + Marching Cubes）+ `replay` 双轨** | 否决“CPU 环境仅用 Mock 球体”：真实 CPU 几何重建基线能端到端检验从多视角白模渲染 → 前处理 → 建网 → `Sim(3)` 配准 → 后处理 → 指标评分全链路无假桩 |
| **`ADR-RB-04`** | **前后处理消融架构** | **声明式 `ReconPipelineRecipe`（`pre[] -> model -> post[]`）+ 复用 `@aether//geo` `MeshOpt-Pipe`** | 否决在评测脚本内硬编码 if/else：声明式配方天然支持 N-Way 消融、逐阶段计时与单阶段净增益归因，且 100% 复用 `RFC 0100` C++20 算子，零重复实现 |
| **`ADR-RB-05`** | **人体评测特化** | **对 `Tier E` 增设解剖 ROI 加权 Chamfer（头/手/足）+ 对称性 + 比例 + `RFC 0044` 底线** | 否决“仅看全局平均 Chamfer”：人体躯干占表面积 $> 65\%$，全局 Chamfer 对五指粘连和面部塌陷极不敏感 |
| **`ADR-RB-06`** | **大资产存储与版权边界** | **Git 仅存轻量化清单/配方/基线；大体积 GT 与多视角渲染包托管 Google Drive SSOT + SHA256 + `SimHash64`** | 否决大文件入 Git 或自动下载未审许可模型：避免仓库膨胀并严格守住 `R-LIC-01` 商用许可与 `SimHash64` 防泄露红线 |

### 9.2 开放讨论与待定事项 (`Open Questions`)

1. **`OQ-RB-01`（视频生成模型闭环扩展）**：`ReconBench-v1` 优先锁定“GT 3D 白模 → 确定性多视角/环绕视频 → 3D 重建”。后续 `v1.1` 可在 `PreprocessStage` 中无缝插入 `WanAdapter` / `KlingAdapter` 神经视频渲染作为“AI 视频 → 3D 重建”的端到端噪声鲁棒性评测子轨（当前预留 `source_type = "generative_video_orbit"` 扩展槽）。
2. **`OQ-RB-02`（无纹理白模下 `Visual-JEV` 探针子集）**：在 `clay_matte` 模式下，纹理类探针（`texture_stretch`、`plastic_shading`、`uv_checker_distortion_or_mip_bleed`）自动标记为 `not_applicable` 并从分母剔除，仅激活几何/拓扑/解剖类探针；开启 `--shading-mode textured_pbr` 时自动启用全部 13 探针。

---

## §10 量化验收门禁、负向防作弊红线与实施追踪矩阵

### 10.1 正向验收门禁 (`G-RB01` ~ `G-RB08`)

| Gate ID | 验证内容 | 量化通过标准 |
|---|---|---|
| **`G-RB01`** | 清单与资产完整性 | `manifest_v1.json` 完整覆盖 `Tier A–F` 24 模型；100% 通过 SPDX 白名单、`SimHash64` 计算与 SHA256 校验 |
| **`G-RB02`** | 确定性白模双渲染 | `build_recon_bench_dataset.py` 在 `fulgur`（默认）与 `caelum` 均可生成 `Rig-4V/8V/12V/Orbit-60F` + `camera_rig.json`；`R24` 跨渲染器 `cross_renderer_iou >= 0.95` |
| **`G-RB03`** | `Sim(3)` 配准精度 | 任意随机旋转 + 0.3×~3.0× 缩放 + 平移的 GT 自配准误差 `sim3_chamfer_mm <= 0.5 mm`、`normal_consistency_cos >= 0.995` |
| **`G-RB04`** | CPU 几何重建闭环 | `visual_hull_sdf` 在 `Tier A` 8 视角白模上端到端重建并产出非空流形网格（`novel_silhouette_iou >= 0.85`），全程零 GPU |
| **`G-RB05`** | 前/后处理消融可观测性 | 注入合成退化/噪声网格经 `post_meshopt_game` / `post_meshopt_quad` 后，`non_manifold_edges -> 0`、`floating_island_ratio -> 0` 且 `quad_score_composite` 与 `composite_score` 严格正提升 |
| **`G-RB06`** | 门禁与退出码确定性 | `just recon-bench-fast` 在 `< 30s` 内全绿退出 `0`；人工注入劣化基线精确触发 `ExitCode = 40`；缺失资产触发 `20`；缺失 GPU 后端触发 `30` |
| **`G-RB07`** | 可视化与可观测性 | 自包含 HTML 仪表盘离线单文件可渲染（含 5 维 SVG 雷达 + 模型×配方热力表 + GT/Pred 多视角图带 + 历史趋势折线）；Traceboard `.tbevt` 导出无报错 |
| **`G-RB08`** | 静态门禁与 DAG 合规 | `ruff check` & `ruff format --check`、`mypy --strict`、`tools/import_dag_guard.py --check`、`tools/wire_guard.py --check`、`scripts/check_doc_links.py` 全部 0 错误 |

### 10.2 负向防作弊红线 (`NEG-RB01` ~ `NEG-RB07`)

- **`NEG-RB01`**：严禁将非白名单许可（GPL / 未授权抓取）资产写入 `manifest_v1.json` 的 `commercial` 集合（必抛 `ContractValidationError(10)`）。
- **`NEG-RB02`**：待测模型训练/校准指纹与 `ReconBench-v1` 任意 GT 资产 `SimHash64` 汉明距离 `< 6` 时，整批评测判污染作废并抛 `RewardHackingError(60)`。
- **`NEG-RB03`**：严禁将隔离评估视角 `rig_eval_novel_12v` 泄露至重建模型输入上下文（单测强断言输入相机集与评估相机集夹角 $\ge 15°$ 且路径隔离）。
- **`NEG-RB04`**：`gpu-nightly` / `gpu-weekly-all` 模式下严禁缺失模型权重时静默回退 `replay` 或 `visual_hull_sdf`（必抛 `BackendUnavailableError(30)`）。
- **`NEG-RB05`**：严禁绕过 Tier-0 拓扑硬门禁仅凭 `Visual-JEV` 高分放行通过（沿用 `RFC 0105 NEG-105-08`）。
- **`NEG-RB06`**：严禁对 `kOpenSurfaceAllowed` 资产（`Tier C` 叶片/薄布）一刀切判非水密失败或强制封洞破坏开放边界。
- **`NEG-RB07`**：Colab GPU 脚本无论成功、失败还是超时，必须在 `finally` 清除临时 `rclone` 密钥并执行 `colab stop` 防止算力空转。

### 10.3 实施追踪矩阵 (`Tracking Matrix · PLAN-M77-M81`)

| 里程碑 | Wave | PR 范围 | 状态 | 核心交付物 | 详细计划锚点 | 完成日期 | 备注 |
|---|---|:---:|:---:|---|---|:---:|---|
| **`M77`** | `W64` | `PR-RB01 ~ RB03` | ✅ 已完成 | 清单/门禁 Schema、`Sim(3)` 配准与双维指标聚合核 | [PLAN-M77-M81 §3](archive/plans/PLAN-M77-M81-RECON-BENCH-V1.md#m77) | `2026-12-07` | PR #376 (`382024c`) |
| **`M78`** | `W65` | `PR-RB04 ~ RB06` | ✅ 已完成 | 24 模型 6 级 GT 目录、双渲染器白模多视角/环绕视频工厂与回放包 | [PLAN-M77-M81 §4](archive/plans/PLAN-M77-M81-RECON-BENCH-V1.md#m78) | `2026-12-07` | PR #377 (`29ace36`) |
| **`M79`** | `W66` | `PR-RB07 ~ RB09` | ✅ 已完成 | 可插拔前处理、多模型适配器（含 CPU `visual_hull_sdf`）与后处理消融引擎 | [PLAN-M77-M81 §5](archive/plans/PLAN-M77-M81-RECON-BENCH-V1.md#m79) | `2026-12-07` | PR #378 (`72e157c`) |
| **`M80`** | `W67` | `PR-RB10 ~ RB12` | ✅ 已完成 | 统一 Runner、HTML 消融仪表盘、Traceboard、CLI、`JobBundle` Stage 与 `just` | [PLAN-M77-M81 §6](archive/plans/PLAN-M77-M81-RECON-BENCH-V1.md#m80) | `2026-12-07` | PR #379 (`c7f1fb8`) |
| **`M81`** | `W68` | `PR-RB13 ~ RB14` | ✅ 已完成 | Colab GPU Nightly/Weekly 调度包装、全量反作弊套件与 M81 收官（随后 `PR #393` 完成 `PLAN-M87` 全链路加固并合入 `v7.1.0`） | [PLAN-M77-M81 §7](archive/plans/PLAN-M77-M81-RECON-BENCH-V1.md#m81) | `2026-12-07` | PR #380 (`c7f1b50`) |

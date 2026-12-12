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

### 4.1 复杂度分层设计（24 个核心标准模型，从简单到复杂，重点覆盖人体）

所有模型均以**右手 Y-Up、贴地 `Y_min = 0`、规范化边界球半径 `R = 1.0 m`（人体按真实米制身高 `1.65–1.80 m` 记录 `metric_height_m` 并在评估时支持双模式）**入库，同时保存原始高精三角/四边面 `.fmesh.bin`（v2 `PolyMeshIR`）与标准 `.glb`。

| Tier 编号 | 复杂度层级 | 模型数量 | 典型资产构成与几何挑战 | 关键检验目标 | 许可层级 |
|---|---|:---:|---|---|---|
| **`Tier A`** (`tier_a_primitives`) | L1 · 基础解析几何与组合体 | **4** (`R01–R04`) | `R01` 倒角立方体（锐棱）、`R02` 环面（亏格 $g=1$ 穿洞）、`R03` 组合布尔机械块（凹槽与阶梯）、`R04` 程序化参数化人偶（`humanoid_53`） | 检验基础尺度、穿洞拓扑保持（避免环面被糊死）、90° 锐棱保真；**支持 100% 离线程序化确定性生成（`fast` 套件核心）** | `Apache-2.0`（仓库内置程序化） |
| **`Tier B`** (`tier_b_hardsurface`) | L2 · 工业硬表面与日用道具 | **4** (`R05–R08`) | `R05` 马克杯/带手柄器皿（手柄细柱与空心内腔）、`R06` 机械齿轮/相机（密集精细结构与对称孔洞）、`R07` 复古椅子（细腿骨架与大比例负空间）、`R08` 复杂交通工具/头盔（曲率平滑与硬折线并存） | 检验细结构断裂、空腔/负空间误填充、硬边圆化与倒影几何变形（来源：GSO / Poly Haven / ABC MIT / Thingi10K MIT） | `Tier-C` (`CC0` / `CC-BY-4.0` / `MIT`) |
| **`Tier C`** (`tier_c_thin_and_topo`) | L3 · 薄壁、开放表面与高亏格结构 | **3** (`R09–R11`) | `R09` 盆栽植物/宽叶片（`kOpenSurfaceAllowed` 薄片）、`R10` 镂空花瓶/铁艺灯笼（高亏格多孔）、`R11` 飘逸披风/布料褶皱（单层薄布深褶） | 检验重建与后处理对**开放表面边界的保护**（禁误封口）、高亏格漏孔和薄片双面粘连 | `Tier-C` (`CC0` / `CC-BY-4.0`) |
| **`Tier D`** (`tier_d_organic_sculpt`) | L4 · 高细节有机生物与雕刻 | **3** (`R12–R14`) | `R12` 经典石膏雕像/半身像（高频皱纹与浮雕）、`R13` 四足动物（尾巴/耳朵/四肢细长拓扑）、`R14` 复杂幻想生物/龙雕（多附肢与鳞片高频细节） | 检验高频表面细节保留（`HD95`、`Normal Consistency`）、多附肢自遮挡与背面脑补合理性 | `Tier-C` (`CC0` / `CC-BY-4.0` / `MIT`) |
| **`Tier E`** (`tier_e_humanoid`) | L5 · 人体全谱系（从裸模白模到复杂动态服饰数字人） | **7** (`R15–R21`) | `R15` 标准 A-Pose 裸体人偶（MPFB2 / MakeHuman `CC0` 全身比例基线）；<br>`R16` T-Pose 写实人体（面部五官与耳廓保真）；<br>`R17` **五指张开手部高精局部/全身模型**（检验手指粘连与指缝拓扑）；<br>`R18` 动态动作姿态人体（非对称肢体遮挡，如跨步/举臂）；<br>`R19` 日常着装数字人（`Soldier.glb` / `Michelle.glb` 同源可商用资产，衣服褶皱与发丝轮廓）；<br>`R20` 宽松长裙/大衣数字人（裙摆空腔与肢体遮挡）；<br>`R21` 带道具交互人体（手持长杆/背包，测试接触区域粘连与比例畸变） | **人体专项核心战区**：校验全局/分部位（头部、双手、双足、躯干）加权 Chamfer、双侧对称性误差、四肢长度比例误差、五指分离度、`RFC 0044` 白模底线（$\ge 1500$ 顶点+铰接四肢）及可选 `UniRig` 绑定后弯曲形变健康度 | `Tier-C` (`CC0` / `MIT` / `Apache-2.0` / `CC-BY-4.0`) |
| **`Tier F`** (`tier_f_adversarial`) | L6 · 对抗压力与跨渲染器一致性 | **3** (`R22–R24`) | `R22` 强自遮挡螺旋/嵌套壳体（测试内壳剔除与深度歧义）；<br>`R23` 细长高纵横比物体（长剑/天线，测试采样稀疏断裂）；<br>`R24` 双渲染器一致性金标资产（`fulgur` vs `caelum-core` 跨渲染器白模对比基准） | 验证极端几何、跨渲染器一致性（`cross_renderer_iou >= 0.95`）及反作弊红线 | `Apache-2.0` / `CC0` |

### 4.2 许可隔离、去污染锁与算存分离

1. **SPDX 许可与商业安全闸 (`NEG-RB01`)**：
   - `Tier A–F` 全部 24 个 GT 模型必须通过 [prepare_benchmark_assets.py](../scripts/prepare_benchmark_assets.py) 的 `ALLOWED_TIER_GIT_SPDX`（`{"CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause", "CC-BY-4.0"}`）校验；
   - 被评测的 3D 重建模型自身按 `STUDIO_MODEL_PROFILES[model_id].commercial_allowed` 显式标记 `commercial_tier`（`commercial` vs `research_only`），排行榜支持 `--commercial-only` 一键过滤。
2. **`SimHash64` 评测集零泄露锁 (`NEG-RB02`)**：
   - 每个 GT 资产在入库清单时由 `@aether//geo` `compute_geometry_simhash64` 计算 64-bit 姿态不变几何指纹并写入 `manifest_v1.json`；
   - 评测经过后训练/LoRA 微调的自研模型时，复用 [jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py) 的 `audit_simhash_zero_collision`（汉明距离 `< 6` 强制抛 `RewardHackingError`，退出码 `60`），防止刷榜作弊。
3. **算存分离与 SHA256 完整性校验**：
   - 资产清单 `benchmarks/recon_bench/manifest_v1.json` 纳入 Git 版本控制（`< 64 KB`），记录每个模型的 `gt_mesh_sha256`、`views_manifest_sha256`、`orbit_video_sha256` 与 `simhash64`；
   - 原始高精 GT 模型、多视角图像包、60 帧环绕视频与 CPU 回放包托管于 `gdrive:dervgen/data/benchmarks/recon_bench_v1/`，本地开发与 Colab 节点通过 `rclone` 按需拉取并逐文件校验 SHA256（缺失或不匹配严格返回退出码 `20`）。

---

## §5 确定性 3D 白模多视角与环绕视频渲染协议 (`Whitebox Rendering Protocol`)

### 5.1 为什么默认使用「白模（Clay / Whitebox）」渲染？

1. **因果解耦**：白模采用统一的中性漫反射灰陶材质（Albedo = `0.72` 线性灰度，Roughness = `0.78`，Metallic = `0.0`，无贴图/无镜面假高光），彻底消除纹理高频图案与复杂材质反射对 3D 重建的干扰，直接度量模型从**纯剪影 + 明暗法线（Shape-from-Shading）+ 多视角几何视差**恢复真实 3D 形体的硬实力；
2. **契合业务闭环**：DervGen 管线（`RFC 0044` / `RFC 0099`）的核心链路正是“白模渲染/概念草图 → 3D 几何重建 → 拓扑优化 → 材质重绘/PBR 烘焙”；
3. **保留多模态扩展轨**：除默认 **`clay_matte`**（中性 D65 三点工作室软光白模）外，渲染器同时支持：
   - **`clay_normal`**（视空间/世界空间法线着色白模，用于测法线条件先验或与 `fulgur --diag-mode clay_normal` 对齐）；
   - **`textured_pbr`**（保留原资产 PBR 材质，用于对照评测“白模 vs 带贴图”对 `TRELLIS.2` / `Hunyuan3D` 重建精度的影响，作为专项消融开关 `--shading-mode`）。

### 5.2 标准相机阵列与视频协议 (`Camera Rig Presets`)

所有相机遵循统一右手 `Y-Up` 约定（与 `E2E_CAMERA_RIG_V1` 及 `MotionBench` 一致），焦距 `FOV = 40°`（默认），球面半径 `r = 2.2 × R_bsphere`（自动适配物体边界球，确保前景占画幅 70%–82% 零裁切），分辨率默认 `512×512`（可选 `1024×1024`），输出透明背景 RGBA PNG（Alpha 精确对应 FGPP 轮廓掩码）+ 中性灰底 RGB PNG（`#808080`）+ 同步 `camera_rig.json`（内外参 4×4 `w2c`、内参 `K`、FOV、相机坐标系标记）：

| 预设 ID | 视图/帧数 | 相机排布规范 | 适用重建模型族 |
|---|:---:|---|---|
| **`rig_1v_front`** | 1 图 | 正面偏转 `0°`（或 3/4 正面 `+25°`），仰角 `+15°` | 单图 3D 重建基线（`TripoSG`、`TRELLIS`、`InstantMesh` 单图模式） |
| **`rig_4v_ortho`** | 4 图 | 方位角 `0°, 90°, 180°, 270°`，仰角 `+15°` | 4 视图快速重建（`TRELLIS.2`、`Hunyuan3D`、`InstantMesh` MV） |
| **`rig_6v_hex`** | 6 图 | 方位角每 `60°` 均布，交替仰角 `+20° / -10°` | 六视角多仰角覆盖（对齐 `Zero123++` / `InstantMesh` 6-view 分布） |
| **`rig_8v_studio`** *(默认多视角)* | 8 图 | 方位角每 `45°` 均布，仰角 `+15°`（与 `E2E_CAMERA_RIG_V1` 100% 对齐） | 通用多视角重建主力档与 `Visual-JEV` 输入对齐 |
| **`rig_12v_multielev`** | 12 图 | 3 层仰角（`-10°`, `+15°`, `+45°`）× 4 方位角（含头顶/腋下/下颌覆盖） | **人体 (`Tier E`) 与复杂遮挡 (`Tier C/D/F`) 推荐档** |
| **`rig_orbit_60f`** *(默认环绕视频)* | 60 帧 (`30 fps`, 2.0s) | `360°` 平滑环绕 + 正弦微俯仰 `15° + 10°·sin(2θ)`，编码为无损/高码率 `H.264 MP4` | 视频转 3D 模型（`DUSt3R+SAM2`、`ReconPipeline`、视频基础模型重建） |
| **`rig_eval_novel_12v`** *(隔离评估视角)* | 12 图 | 黄金螺旋（Fibonacci Sphere）未见新视角（与输入视角最小夹角 $\ge 15°$） | **仅用于 Stage 4 重渲染新视角视觉一致性对比，严禁输入给重建模型 (`NEG-RB03`)** |

### 5.3 双渲染器与纯 CPU 快检回退契约

- **`fulgur`（默认真值渲染器）**：调用 `fulgur asset-viewer --headless --require-rhi --camera-path-json <rig.json> --diag-mode clay_normal|pbr`，同步输出多视角 RGBA PNG、线性深度与世界法线（FGPP 子集）；
- **`caelum`（离线路径追踪参考）**：通过 `caelum-core` 无头路径追踪导出物理软阴影与全局光照白模，用于消除实时光栅阴影偏差并执行 `--renderer both` 双渲染器一致性验证（要求同视角 `cross_renderer_iou >= 0.95`）；
- **纯 NumPy `SoftwareRasterizer`（仅限 `--mode fast` 离线单测）**：复用 `synapse.render_core.SoftwareRasterizer` 为 `Tier A` 程序化模型提供毫秒级零 GPU 渲染，但标记 `renderer_fidelity = "preview_sw"`，**严禁冒充 GPU/路径追踪真值进入 `gpu-nightly` / `gpu-weekly-all` 正式榜单**。

---

## §6 可插拔「前处理 → 3D 重建 → 后处理」管线与消融引擎

为了系统量化评估**不同重建模型 + 各类经典算法与神经模型前/后处理组合**的真实效果，本 RFC 定义标准化的三段式可插拔协议与声明式消融配方。

### 6.1 统一中间数据契约 (`ReconStageContext`)

```python
@dataclass
class ReconStageContext:
    asset_id: str
    views_rgba: list[np.ndarray]          # [N, H, W, 4] uint8/float32
    camera_rig: dict[str, Any]            # K, w2c[N, 4, 4], convention="opengl_y_up"
    video_path: Path | None = None        # 可选环绕视频路径
    aux_depths: list[np.ndarray] | None = None
    aux_normals: list[np.ndarray] | None = None
    mesh_path: Path | None = None         # 重建/后处理产出的 .glb / .fmesh.bin
    mesh_vertices: np.ndarray | None = None
    mesh_faces: np.ndarray | None = None
    stage_timings_sec: dict[str, float] = field(default_factory=dict)
    stage_metadata: dict[str, Any] = field(default_factory=dict)
```

### 6.2 可插拔前处理阶段注册表 (`PreprocessStage` · `synapse.recon.preprocess`)

| 类别 | Stage ID | 算法 / 模型说明 | 典型作用与消融假设 | 依赖层级 |
|---|---|---|---|---|
| **经典 CV** | `alpha_crop_center` | 基于 Alpha/前景掩码裁切并按 85% 安全边距正方形居中填充 | 消除不同视角物体占比抖动，稳定单图/多图 LRM 与 DiT 尺度 | 纯 NumPy（基础） |
| **经典 CV** | `bg_chroma_flood` | 无 Alpha 场景下的边缘洪泛/GrabCut 背景抠图与毛刺腐蚀 | 评测无 GT 掩码时的经典抠图鲁棒性 | `[image]` (`cv2`) |
| **经典 CV** | `d65_exposure_norm` | 白平衡与直方图分位数曝光归一化 | 对抗跨渲染器（`fulgur` vs `caelum`）亮度偏移 | 纯 NumPy |
| **经典 CV** | `clahe_clay_enhance` | LAB 亮度通道受限自适应直方图均衡（CLAHE） | 强化白模微弱法线明暗起伏，检验是否改善高频雕刻细节恢复 | `[image]` (`cv2`) |
| **经典 CV** | `bilateral_denoise` | 保边双边滤波 | 抑制路径追踪低 SPP 噪点或视频压缩块效应 | `[image]` (`cv2`) |
| **经典 CV** | `video_sharp_keyframe` | 基于拉普拉斯方差与相机角距均匀性的环绕视频关键帧筛选（60f → 8/12 帧） | 为多视角重建模型自动从环绕视频抽取最优清晰正交帧 | 纯 NumPy / `[image]` |
| **经典 CV** | `pose_noise_inject` | 可控相机外参扰动注入（仅用于抗噪压力消融） | 量化重建模型对估计相机误差的敏感度 | 纯 NumPy |
| **神经模型** | `rembg_birefnet` / `sam2_mask` | BiRefNet / SAM2 语义前景分割（经 `dervgen_serving` 或本地懒加载） | 对比真实抠图模型与 GT Alpha 掩码的精度落差 | `[gpu]` / Serving |
| **神经模型** | `mv_expand_zero123` / `mv_adapter` | 单图输入扩展为 6/8 视角一致性白模图（`MV-Adapter` / `Zero123++`） | 量化“单图直出 3D” vs “单图 → 多视角扩散 → 多视角 3D 重建”的净提升 | `[gpu]` / Serving |
| **神经模型** | `sr_upscale_2x` | 2× 轻量超分前处理（针对低分辨率 256px 退化输入消融） | 验证超分前处理对细结构（手指/锐棱）的挽救效果 | `[gpu]` / Serving |
| **神经模型** | `intrinsic_delight_pre` | 图像空间本征去光照（`synapse.recon.delight`） | 用于 `textured_pbr` 对照轨去除强阴影干扰 | `synapse.recon` |

### 6.3 统一 3D 重建模型适配器注册表 (`ReconModelAdapter` · `synapse.recon.bench_adapters`)

| Adapter ID | 输入模态 | 底层实现 | 商用许可 (`commercial_allowed`) | 运行环境 |
|---|---|---|---|---|
| **`replay`** | 预生成归档 | 读取 Drive/本地回放目录中已锚定的重建 `.glb`/`.npz` | `True` | CPU（`fast` / `cpu-replay`） |
| **`visual_hull_sdf`** | 多视角 RGBA + `camera_rig` | 纯 CPU 多视角剪影雕刻（Visual Hull）+ Marching Cubes 经典 3D 重建基线 | `True` (`Apache-2.0`) | CPU（零 GPU 可跑真几何重建！） |
| **`instantmesh`** | `single_image` / `multi_view` | `dervgen_serving` `instantmesh`（LRM） | `True` (`Apache-2.0`) | Colab T4/L4 GPU |
| **`triposg`** | `single_image` | `dervgen_serving` `triposg`（SDF-DiT） | `True` (`MIT`) | Colab T4/L4 GPU |
| **`trellis`** | `single_image` | `dervgen_serving` `trellis`（v1 Base） | `True` (`MIT`) | Colab T4/L4 GPU |
| **`trellis2`** | `single_image` / `multi_view` | `dervgen_serving` `trellis2`（O-Voxel Native） | `True` (`MIT`) | Colab L4/A100 GPU |
| **`hunyuan3d`** | `single_image` / `multi_view` | `dervgen_serving` `hunyuan3d`（Shape+Paint） | `False` (`Tier-R`) | Colab L4/A100 GPU |
| **`dust3r_sam2`** | `multi_view` / `video_orbit` | `dervgen_serving` `dust3r_sam2`（视频/多视角稠密点云+泊松建网） | `False` (`Tier-R`) | Colab T4/L4 GPU |
| **`synapse_recon`** | `video_orbit` / `multi_view` | 仓库原生 `synapse.recon.ReconPipeline` | `True` (`Apache-2.0`) | CPU / GPU |
| **`composable_human`** | `single_image` / `video_orbit` | `dervgen_serving` `composable_human`（`RFC 0093` 人体专用） | `False` (`Tier-R`) | Colab L4 GPU（`Tier E` 专项） |

### 6.4 可插拔后处理阶段注册表 (`PostprocessStage` · `synapse.recon.postprocess_pipeline`)

严格遵守 `RFC 0100` / `R-PY-01`，所有网格拓扑与几何重算优先调用 `@aether//geo`（`aether_geo` `cp312`），绝不编写纯 Python 逐顶点/逐面循环：

| 类别 | Stage ID | 算法 / 模型说明 | 对应上游契约 |
|---|---|---|---|
| **经典几何 (`@aether//geo`)** | `pca_canonicalize_ground` | PCA 规范轴向对正 + `Y_min = 0` 贴地 + 尺度归一化 | `RFC 0100` Stage 1 |
| **经典几何 (`@aether//geo`)** | `sanitize_cull_shells` | 焊接 + 碎屑清除 + 26 向 BVH 隐蔽内壳剔除 + 绕向统一 + 拓扑策略感知补洞/水密 SDF 包络 | `RFC 0100` Stage 2 (`kStrict` / `kOpenSurfaceAllowed`) |
| **经典几何 (`@aether//geo`)** | `taubin_isotropic_remesh` | Taubin $\lambda\|\mu$ 保体积去阶梯波纹 + HalfEdge 各向同性重网格化 | `RFC 0100` Stage 3a |
| **经典几何 (`@aether//geo`)** | `cross_field_quad_retopo` | 纯 C++20 交叉场四边面重拓扑（`PolyMeshIR`） | `RFC 0100` Stage 3b |
| **经典几何 (`@aether//geo`)** | `guided_anatomy_quad_retopo` | 注入人体手臂/腿部/五指/面容解剖先验环的引导四边重拓扑（`Tier E` 专用） | `RFC 0100` `topology_guide.h` |
| **经典几何 (`@aether//geo`)** | `qem_simplify_normals` | 属性锁边 QEM 简化 + 按二面角裂分硬法线 + 正交切线重构 | `RFC 0100` Stage 4 |
| **经典几何 (`@aether//geo`)** | `meshopt_preset:<name>` | 一键调用 `RFC 0100` 完整 5 档封装（`game_ready` / `sculpt_quad` / `print_watertight` / `foliage_open` / `lookdev_high`） | `dervgen_serving/postprocess.py` |
| **经典几何 (`@aether//geo`)** | `bilateral_symmetry_snap` | 可选 X 轴双侧镜像对称校准（用于硬表面与 A/T-Pose 人体） | `RFC 0100` Stage 1 |
| **神经/混合** | `uv_space_delight` | 烘焙后 UV 空间本征去高光阴影（用于 `textured_pbr` 轨） | `apply_uv_space_delight` |
| **神经/混合** | `hybrid_h1_best_of_n` | `N=4` 参数组并行优化 + L0–L2 过滤 + `QuadJevCritic` 重排选优 | `RFC 0105` `Judge-Solver H1` |
| **神经/混合** | `hybrid_h3_macro_surgery` | `QuadDiag` 热点 → `macro_camera` → `QuadJevCritic` 复核 → C++ 可撤销局部手术（带 `HD95` 回滚保护） | `RFC 0105/0106` `Judge-Solver H3` |
| **神经/混合** | `unirig_deform_audit` | 对 `Tier E` 人体模型执行自动绑骨 + 肘/膝 90° 弯曲形变健康审计（只读评分） | `RFC 0099/0105` `UniRig` |

### 6.5 声明式消融配方 (`benchmarks/recon_bench/recipes_v1.yaml`)

基准内置 6 组标准消融配方，支持任意 `--models M1,M2 --recipes R1,R2` 笛卡尔积执行并自动计算相对 `raw_baseline` 的逐项 $\Delta$ 增益：
1. `raw_baseline`：`pre=[]` → `model` → `post=[]`（裸模型原始能力下限）；
2. `pre_classical`：`pre=[alpha_crop_center, d65_exposure_norm, clahe_clay_enhance]` → `model` → `post=[]`；
3. `post_meshopt_game`：`pre=[alpha_crop_center]` → `model` → `post=[meshopt_preset:game_ready]`；
4. `post_meshopt_quad`：`pre=[alpha_crop_center]` → `model` → `post=[meshopt_preset:sculpt_quad]`；
5. `full_classical`：`pre=[alpha_crop_center, d65_exposure_norm, video_sharp_keyframe]` → `model` → `post=[sanitize_cull_shells, guided_anatomy_quad_retopo, qem_simplify_normals]`；
6. `full_hybrid_jev`：`pre=[sam2_mask, alpha_crop_center, mv_expand_zero123]` → `model` → `post=[meshopt_preset:sculpt_quad, hybrid_h3_macro_surgery]`。

---

## §7 双维对比与独立质量评测体系 (`Dual-Axis Evaluation Protocol`)

### 7.1 Step 0：确定性 3D 规范配准 (`python/synapse/inspect/mesh_align_3d.py`)

为彻底解决神经 3D 重建模型输出坐标原点、朝向与尺度不统一的问题，在计算任何几何对比指标前强制执行两阶段规范配准：
1. **阶段 A — 粗配准 (`Coarse Global Alignment`)**：
   - 将 GT 与预测网格按面积加权均匀采样 $N = 10,000$ 表面点（`sample_mesh_surface`），先做质心对齐与 RMS 半径归一；
   - 在 `24` 组八面体主轴旋转群（正交旋转，含 $90°$ 步进偏航/滚转/俯仰）上并行搜索初始朝向（针对对称物体辅以 `synapse.inspect.align` 轮廓 IoU 消歧），取双边 Chamfer 最小 Top-3 候选；
2. **阶段 B — 精配准 (`Multi-Start ICP`)**：
   - 从 Top-3 候选启动点到点 / 点到面迭代最近点（ICP，带 trimmed 90% 抗离群点截断），分别求解：
     - **`SE(3)` 刚体变换** $(R, t)$（用于度量真实尺度的 `metric_scale_abs_err` 与 `se3_chamfer_mm`）；
     - **`Sim(3)` 相似变换** $(s, R, t)$（用于度量尺度无关纯形体还原度的 `sim3_chamfer_mm`、`accuracy_mm`、`completeness_mm`、`hd95_bbox_pct`、`f_score_1pct`、`volumetric_iou_3d`）。
   - **双轨输出铁律**：仿照 `MotionBench-v1` 同时报告 `MPJPE` 与 `PA-MPJPE`，评分卡**同时记录 `metric_scale_abs_err` 与 `sim3_*` 指标**，防止“仅靠任意缩放掩盖尺度崩坏”。

### 7.2 Axis 1：GT vs 重建模型有参考对比指标 (`Δ-Fidelity`)

| 子维度 | 指标键名 (`TRACKED_RECON_METRICS`) | 优化方向 | 数学定义与实现底座 |
|---|---|:---:|---|
| **3D 几何精度与完备性** | `sim3_chamfer_mm` | ↓ | `Sim(3)` 对齐后对称双边 Chamfer 均值（`aether_geo` / [roundtrip.py](../python/synapse/metrics/roundtrip.py)，同步记录 PointNet `sum` 口径） |
| | `accuracy_p2s_mm` | ↓ | 预测点到 GT 表面的单向均距（`Pred → GT`），暴露“凭空长出的伪影/浮壳” |
| | `completeness_p2s_mm` | ↓ | GT 点到预测表面的单向均距（`GT → Pred`），暴露“缺失的手指/背面塌陷/细腿丢失” |
| | `hd95_bbox_pct` | ↓ | 第 95 百分位双边 Hausdorff 距离占 GT 边界框对角线百分比（抗单点毛刺且锁定局部最大几何漂移） |
| | `f_score_1pct` / `f_score_2pct` | ↑ | 容差 $\tau = 1\%$ 与 $2\%$ BBox 对角线处的 Precision–Recall 调和均值 |
| | `normal_consistency_cos` | ↑ | 最近邻匹配表面点间的法线余弦相似度均值（直接反映光滑曲面与锐棱法线质量） |
| | `volumetric_iou_3d` | ↑ | $64^3$ 规范体素网格内的占用体素 3D 交并比（对水密实心网格检验体积保真） |
| | `metric_scale_abs_err` | ↓ | 预测尺度相对 GT 的绝对比例偏差 $|s - 1|$ |
| **未见新视角视觉一致性** *(12 个隔离 Fibonacci 视角重渲染)* | `novel_silhouette_iou` | ↑ | 未见新视角下预测与 GT 白模剪影平均 IoU |
| | `novel_depth_l1_norm` | ↓ | 前景交集区域归一化线性深度 L1 误差 |
| | `novel_normal_err_deg` | ↓ | 未见新视角渲染法线图平均夹角误差（°） |
| | `novel_ssim` / `novel_psnr_db` | ↑ | 同光照白模重渲染 SSIM（`11×11`）与 PSNR（dB） |
| | `novel_dino_cos_sim` | ↑ | DINOv2 多视角语义特征余弦相似度（可选 `[gpu]` 指标） |
| | `cross_renderer_iou` | ↑ | `--renderer both` 时 `fulgur` vs `caelum-core` 渲染一致性 IoU |
| **人体与细节专项** *(`Tier E` 必算)* | `roi_head_hand_foot_chamfer_mm` | ↓ | 按 GT 解剖语义分区（头/双手/双足）计算的局部加权 Chamfer，防止大面积躯干掩盖五指/面部崩坏 |
| | `bilateral_symmetry_err_mm` | ↓ | 对称体（A/T-Pose 人体与对称硬表面）沿主对称面镜像翻转后的 Chamfer 偏差 |
| | `limb_proportion_err_pct` | ↓ | 躯干/上下肢包络比例相对 GT 的最大百分比偏差 |
| | `whitebox_coarseness_pass` | ↑ | `RFC 0044` 白模底线门禁（顶点数 $\ge 1500$ + 铰接四肢可分性，`validate_whitebox_coarseness_floor`） |

### 7.3 Axis 2：无参考独立生成 3D 质量评估 (`Intrinsic Quality`)

完全复用 `synapse.inspect` 与 `RFC 0100/0105/0106` 既有指标，即使脱离 GT 也能独立判定产出模型是否达到资产入库/生产可用标准：

| 子维度 | 指标键名 | 优化方向 | 说明与实现底座 |
|---|---|:---:|---|
| **Tier-0 拓扑硬健康** | `is_manifold` / `non_manifold_edges` | ↑ / ↓ | 流形完整性（`validate_mesh_geometry` + `@aether//geo`） |
| | `is_watertight` | ↑ | 闭合水密性（对 `kOpenSurfaceAllowed` 薄片自动豁免并转检 `open_boundary_preserved`） |
| | `self_intersecting_ratio` | ↓ | 自穿插三角对占比 |
| | `floating_island_ratio` | ↓ | 孤立浮游碎壳面数占比 |
| | `sliver_face_ratio` | ↓ | 长宽比 $> 20:1$ 的狭长畸变面占比 |
| | `interior_shell_ratio` | ↓ | 26 向可见性判定的隐蔽内部空壳面数占比（检出 Goodhart 空壳废面） |
| **表面平滑与四边布线** | `surface_roughness_var` | ↓ | 表面高频锯齿/体素阶梯粗糙度方差（`synapse.recon.geometry`） |
| | `quad_score_composite` | ↑ | `RFC 0105` `QuadScore`（启用四边面重拓扑配方时必算，涵盖 `quad_ratio` / `v4_ratio` / `Js_p10` / 螺旋与关节极点） |
| | `acmr_vcache` | ↓ | `meshoptimizer` 顶点缓存未命中率（实时引擎就绪度） |
| **Visual-JEV 感知缺陷** *(可选 GPU/vLLM)* | `jev_cleanliness_score` | ↑ | $1 - \max_k P_{\text{defect},k}$ 或加权清洁度，基于 13 探针校准 `QuadJevCritic`（严守 `NEG-105-08`：仅作附加感知轴，绝不覆写 Tier-0 拓扑硬门禁） |
| **工程效率与契约** | `total_pipeline_sec` / `peak_vram_gb` | ↓ | 端到端耗时（拆分为 `pre_sec` / `recon_sec` / `post_sec`）与峰值显存 |
| | `glb_export_contract_pass` | ↑ | 输出 `.glb` 严格通过有限顶点、非空面片与 `@aether//io` 往返解析检查 |

### 7.4 5 大支柱归一化雷达分 (`0..100`) 与 Hard Gate + Baseline Delta Gate

仿照 `MotionBench-v1` 的 `MotionBenchGatePolicy` 与 `compare_scorecard_to_baseline`：
1. **5 大支柱综合得分 (`composite_score ∈ [0, 100]`)**：
   - **P1 · `3D Geometry` (30%)**：`sim3_chamfer_mm`、`accuracy_p2s_mm`、`completeness_p2s_mm`、`hd95_bbox_pct`、`f_score_1pct`、`normal_consistency_cos`、`volumetric_iou_3d`；
   - **P2 · `Multi-View Fidelity` (20%)**：`novel_silhouette_iou`、`novel_depth_l1_norm`、`novel_normal_err_deg`、`novel_ssim`、`cross_renderer_iou`；
   - **P3 · `Topology & Mesh Health` (20%)**：`is_manifold`、`is_watertight`/`open_boundary_preserved`、`self_intersecting_ratio`、`floating_island_ratio`、`sliver_face_ratio`、`surface_roughness_var`、`quad_score_composite`；
   - **P4 · `Anatomy & Detail` (15%)**：`roi_head_hand_foot_chamfer_mm`、`bilateral_symmetry_err_mm`、`limb_proportion_err_pct`、`whitebox_coarseness_pass`（非人体模型按高频曲率与细节保真权重重归一化）；
   - **P5 · `Visual-JEV & Readiness` (15%)**：`jev_cleanliness_score`（无 vLLM 时按可用子项重归一）、`glb_export_contract_pass`、`acmr_vcache`。
2. **双层回归门禁 (`ReconBenchGatePolicy`)**：
   - **Hard Gate（绝对底线）**：按资产 Tier 分级设置阈值（例如 `Tier A` 要求 `sim3_chamfer_mm <= 8.0`、`novel_silhouette_iou >= 0.90`；`Tier E` 人体要求 `whitebox_coarseness_pass == 1.0`、`roi_head_hand_foot_chamfer_mm <= 22.0`；经 `MeshOpt-Pipe` 后处理配方强制 `non_manifold_edges == 0`、`floating_island_ratio <= 0.005`）；
   - **Baseline Delta Gate（防静默退化）**：与 `benchmarks/recon_bench/baseline_v1.json` 逐指标比对，任何追踪指标劣化超过容差 `delta_tolerance`（如 `sim3_chamfer_mm` 恶化 `> +1.5 mm`、`f_score_1pct` 下降 `> 0.02`、`composite_score` 下降 `> 2.0`）立即返回 **`ExitCode = 40` (`QualityGateError`)**。

---

## §8 四档运行模式、5-Tier DAG 与调度集成

### 8.1 四档执行矩阵（100% 对齐 `MotionBench-v1`）

| 档位 (`--mode`) | 触发频次与节点 | 覆盖规模 | 典型执行命令 | 耗时预算 | 退出码契约 |
|---|---|---|---|---|---|
| **`fast`** | 每个 PR（`ubuntu24` / 本地冒烟） | 4 个核心模型（`R01, R02, R04, R15`）× `replay` & `visual_hull_sdf` × 经典后处理消融 | `just recon-bench-fast` | **`< 30s` CPU** | `0` / `40` |
| **`cpu-replay`** | 每日 `02:30 CST`（`ubuntu24`） | 全量 24 模型 × 回放模型集 × 全套 `@aether//geo` 经典后处理消融 + HTML/Traceboard | `just recon-bench-replay --output-dir out/daily_cpu` | `< 4 min` CPU | `0` / `20` / `40` / `60` |
| **`gpu-nightly`** | 每日 `03:30 CST`（Colab T4/L4） | 6 个跨层代表模型（每 Tier 1 例，含 2 例人体 `R15, R17`）× 2 个主力商用模型（`triposg`, `trellis2`）× `raw` vs `post_meshopt_game` | `python3 scripts/run_recon_bench_nightly_gpu.py --suite nightly-6 --renderer fulgur --json` | `< 18 min` GPU | `0` / `20` / `30` / `40` / `60` |
| **`gpu-weekly-all`** | 每周日 `05:00 CST`（Colab L4/A100） | 全量 24 模型 × 全模型族 × 6 组消融配方 + 可选 `QuadJevCritic` + `fulgur/caelum` 双渲染对比 | `python3 scripts/run_recon_bench_nightly_gpu.py --suite weekly-all --renderer fulgur --json` | `< 90 min` GPU | `0` / `20` / `30` / `40` / `60` |

> **Colab 安全与成本铁律**：`run_recon_bench_nightly_gpu.py` 复用 `run_motion_bench_nightly_gpu.py` 的全部安全护栏——`--skip-if-unchanged` 防空转、`VRAMBudgetManager` 单卡 LRU 槽位轮换、`--max-wall-minutes` 硬超时、以及 `try ... finally` 强制删除 `/content/.rclone_drive.conf`、执行 `colab --auth=adc stop -s <session>` 并输出 `usage`。

### 8.2 `synapse` 5-Tier Import DAG 严格合规

所有新增模块严格遵循 [tools/import_dag_guard.py](../tools/import_dag_guard.py) 的无环分层拓扑（无需新增顶级包）：
- **Tier 1 (`metrics`)**：`python/synapse/metrics/recon_fidelity.py`（仅依赖 `errors`、`bridge`、`metrics/{roundtrip,profiles,image_quality,perceptual}`）；
- **Tier 2 (`inspect` / `recon`)**：
  - `python/synapse/inspect/mesh_align_3d.py`（`Sim(3)`/`SE(3)` 配准，依赖 `inspect/align`、`metrics/roundtrip`、`bridge`）；
  - `python/synapse/recon/preprocess.py`（前处理注册表）；
  - `python/synapse/recon/bench_adapters.py`（统一模型适配器与 `visual_hull_sdf` CPU 几何基线）；
  - `python/synapse/recon/postprocess_pipeline.py`（后处理注册表与 `ReconPipelineRecipe` 消融编排）；
- **Tier 3 (`bench`)**：
  - `python/synapse/bench/recon_bench.py`（清单、门禁、评分卡、基线对比）；
  - `python/synapse/bench/recon_report.py`（HTML 仪表盘 + Traceboard `.tbevt` 导出）；
- **Tier 4 (`cli` / `pipeline`)**：
  - `synapse bench recon` 子命令（`cli/_bench.py`）；
  - `JobBundleWorker` `recon_bench_eval` 无状态 Stage（`pipeline/stages/`）；
  - `scripts/{fetch_recon_bench_assets,build_recon_bench_dataset,run_recon_bench,run_recon_bench_nightly_gpu}.py`。

---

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

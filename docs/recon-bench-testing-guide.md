---
type: Guide
title: "ReconBench-v1 3D 模型重建测试与四模型消融操作指南"
description: "ReconBench-v1 全量 24 资产 6 梯度测试体系、ubuntu24 双模式单测、Colab NVIDIA L4 四模型（Microsoft TRELLIS / Hunyuan3D-2mini-Turbo / TripoSG 1.5B / VisualHull-SDF）实卡评测与图文/360° 视频报告生成完整指南。"
tags: [synapse, benchmark, testing, 3d_reconstruction, recon_bench, colab, ablation, guide]
status: active
stale_after: 2027-12-07T00:00:00Z
---

# ReconBench-v1 3D 模型重建测试与四模型消融操作指南

> 本指南沉淀了 `SYN-RFC-0071`（[SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md)）与 `PLAN-M77-M81`（[PLAN-M77-M81-RECON-BENCH-V1.md](plans/PLAN-M77-M81-RECON-BENCH-V1.md)）落地后的完整测试闭环、实卡标定基线（`synapse@9f55bf3` / PR #381）以及面向开发者与 Agent 的操作手册。配套 Agent Skill 见 [synapse-recon-bench](../.agents/skills/synapse-recon-bench/SKILL.md)。

---

## 1. 测试体系总览

`ReconBench-v1` 参照骨骼动画评测 `MotionBench-v1` 的方法论，构建了从**高质量 3D 真值目录 → D65 三点白模多视角渲染 → 可插拔前处理 + 多模型 3D 重建 + 可插拔后处理 → 精确 `Sim(3)` 3D 对齐与双轴评测**的端到端自动化评测体系：

1. **6 梯度 24 资产真值集（`R01–R24`，100% 商用 SPDX 白名单）**：
   - `Tier A`（基础解析几何 `R01–R04`）、`Tier B`（硬表面 `R05–R08`）、`Tier C`（薄壁/开放曲面/高亏格 `R09–R11`，遵循 `NEG-RB06`）、`Tier D`（有机雕塑 `R12–R14`）、`Tier E`（7 个带 `anatomy_rois` 的全谱系人体 `R15–R21`）、`Tier F`（对抗遮挡/高长宽比/双引擎一致 `R22–R24`）。
2. **零裁边白模渲染与视角隔离**：
   - 7 套 Y-up 相机阵默认采用 `distance_multiplier=3.2` + 视场角包围球下界 $r_{\min} = 1.08 R / \sin(\text{fov}/2)$，实测 24 资产 **`border_clipped = 0/24`**；
   - 评测专用新视角阵 `rig_eval_novel_12v` 分布于 $+65^\circ / -30^\circ$ 极带，与全部 6 套输入相机阵最小球面夹角为 **`20.2°`**（严格满足 `NEG-RB03 >= 15°`）。
3. **双轴量化指标 + 五维 0–100 评分**：
   - **Axis-1（对比 GT 真值）**：24 轴八面体 + 多起点裁剪 `Sim(3)` ICP + 点到面精配后的精确点到三角形表面距离（`sim3_chamfer_mm`, `hd95_bbox_pct`, `f_score_1pct`, `f_score_2pct`, `normal_consistency_cos`, `volumetric_iou_3d`）、隔离新视角轮廓 IoU/PSNR/SSIM、以及人体头/手/脚 ROI Chamfer、左右对称误差、肢体比例误差与 RFC-0044 白模底线；
   - **Axis-2（无参考独立资产质量）**：2-流形率、水密/开放边界保持、退化面/狭长面比例、碎片孤岛率（多部件阈值 `< max(24, 2%·F)` 防误删人体四肢）、表面粗糙度与 `Visual-JEV` 洁净度（粘土模式自动过滤纯贴图探针 `OQ-RB-02`，不可覆盖 Tier-0 拓扑门禁 `NEG-RB05`）。

---

## 2. `ubuntu24` 单元测试与本地快速门禁

在 `ubuntu24` 隔离工作区执行全套 14 个 `ReconBench-v1` 测试文件（**47 项用例**），务必同时验证 **原生 `aether_geo.so`** 与 **纯 Python 回退** 双轨一致性：

```bash
cd /root/work/workspaces/<user>/<task>/synapse
VENV=/root/venv-synapse/bin

# 静态门禁（0 错误）
"$VENV/ruff" check python/synapse/bench/recon_*.py python/synapse/bench/whitebox_rig.py \
  python/synapse/inspect/mesh_align_3d.py python/synapse/metrics/recon_fidelity.py \
  python/synapse/recon/preprocess.py python/synapse/recon/bench_adapters.py \
  python/synapse/recon/postprocess_pipeline.py scripts/*recon_bench*.py tests/test_recon_*.py
"$VENV/mypy" --strict --follow-imports=silent python/synapse/bench/recon_*.py \
  python/synapse/bench/whitebox_rig.py python/synapse/inspect/mesh_align_3d.py \
  python/synapse/metrics/recon_fidelity.py python/synapse/recon/preprocess.py \
  python/synapse/recon/bench_adapters.py python/synapse/recon/postprocess_pipeline.py \
  scripts/*recon_bench*.py tests/test_recon_*.py
"$VENV/python" tools/import_dag_guard.py --check
"$VENV/python" scripts/check_doc_links.py

# 双模式 47/47 单测（加载 aether_geo.so + 纯 Python）
PYTHONPATH=python:../aether/bazel-bin/python "$VENV/pytest" -n auto -q tests/test_recon_*.py
PYTHONPATH=python "$VENV/pytest" -n auto -q tests/test_recon_*.py

# 极速 CLI 端到端冒烟（<30s，生成 HTML 报告与 JSON）
just recon-bench-fast
just recon-bench-replay
```

---

## 3. Google Colab GPU 全量四模型消融与图文/视频报告流程

遵循 `Ubuntu Build → Copy 到 Colab /content/venv312 (cp312 ABI) → 按需拉取模型 → 分阶段断点运行 → 归档 Drive & 清理停机` 闭环：

1. **Ubuntu 侧预构建**：在 `ubuntu24` 编好 `//python:aether_geo`、`//python:aether_metrics`、`//python:aether_compress`（`ldd` 验证零外部依赖）以及 `synapse` / `aether_traceboard` wheel，随 `git archive HEAD` 打包为单个 ~41 MB payload。
2. **Colab GPU 选型**：优先 `--gpu L4`（24 GB VRAM，单次四模型 384 组全量评测 + 25 图 + 7 段 MP4 仅耗时 ~30 分钟、约 **`2.41 CU`**），降级链为 `L4 → A100 → T4 --high-mem`（T4 必须使用 `float16`）。
3. **模型拉取与依赖对齐**：
   - **Microsoft `TRELLIS-image-large` (MIT)**：从 HuggingFace 选择性拉取 shape + mesh 解码器（`2.6 GB`），初始化 `flexicubes` 子模块，装 `spconv-cu126` + `open3d` + `xformers` + `mslk (cu132)`，稠密注意力设 `ATTN_BACKEND=sdpa`、稀疏注意力走 `xformers`，注入轻量 `kaolin.utils.testing.check_tensor` shim；
   - **Tencent `Hunyuan3D-2mini-Turbo`**：从 Drive `gdrive:dervgen/data/models/3d_recon/hunyuan3d_2mini` 仅拉 `*-turbo/*.fp16.safetensors`（`4.0 GB`），装 `pymeshlab`，使用 `dtype=torch.float16`, `steps=6`, `octree_resolution=128`；
   - **VAST AI `TripoSG 1.5B` (MIT)**：从 Drive `gdrive:dervgen/data/models/3d_recon/triposg` 拉取（`7.5 GB`），装 `typeguard`，使用 `use_flash_decoder=False`（层次化提取防 `NaN`）、`torch.float16`；
   - **Classical `VisualHull-SDF` (Apache-2.0)**：内建多视角轮廓雕刻基线（`grid_res=42`）。
4. **可视化与视频报告产物**：
   - **24 张全量资产六栏对比 PNG**（`Whitebox Input | GT 3D | MS TRELLIS | Hunyuan3D-2mini | TripoSG 1.5B | VisualHull-SDF`）；
   - **前后处理消融与顶点级 3D 表面误差热力图 PNG**（蓝 `0 mm` → 绿 `30 mm` → 红 `>= 60 mm`）；
   - **6 段分梯度五栏 360° 同步旋转对比视频**（H.264 `yuv420p` MP4，24 fps）+ **1 段全梯度汇总展示视频**；
   - **零 CDN 交互式 HTML 仪表盘**（五维 SVG 雷达叠加图、16 组消融 Delta 表、梯度/人体解剖专表、HTML5 `<video>` 播放器、可筛选 24 资产图库）+ `scorecards_v1.json` + 16 份 Traceboard `.tbevt`。
5. **收尾铁律 (`NEG-RB07`)**：归档至 `gdrive:dervgen/work/recon_bench_runs/<run_id>/` 并下载到本地后，强制删除 `/content/.rclone_drive.conf`，执行 `colab --auth=adc stop -s <session>` 并核验 `Active assignments: 0`。

---

## 4. NVIDIA L4 实卡四模型参考标定结果（`v1.1.0` 真实高精度 24 资产, 384 组评测）

> 资产包 `gt_hires_v2` 全部由真实高精度商用 SPDX 模型构成（12 个 Khronos glTF-Sample-Assets + 7 个 Blender Studio CC0 Human Base Meshes v1.4.1 写实人体/头雕/5 指手部/完整骨骼 + 871K Stanford Dragon + 346K Stanford Armadillo + 69K Stanford Bunny + 细分 Utah Teapot，经 Open3D QEM 精准规整至 `3K–22K` 三角面并归档于 `gdrive:dervgen/data/benchmarks/recon_bench_v1/gt_hires_v2/`）。总计耗用 **`2.13 CU`**，停机核验 `Active assignments: 0`。

### 4.1 总体消融汇总（真实高精度 24 资产均值）

| 模型 | 许可 | 最优配方 | 原始综合分 | 最优综合分 (`ΔRaw`) | Sim(3) Chamfer | F@1% | 3D Vol IoU | Novel 2D IoU | 流形率 | L4 单次耗时 / 显存 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tencent Hunyuan3D-2mini-Turbo** | Non-Comm | `full_classical` | 74.31 | **75.92** (`+1.61`) | **6.77 mm** | **0.797** | **0.705** | **0.857** | **100.0%** | `4.6s` / `4.48 GB` |
| **Microsoft TRELLIS-image-large** | **MIT** | `full_classical` | 67.32 | **70.95** (`+3.63`) | 12.49 mm | 0.643 | 0.581 | 0.762 | **100.0%** | `6.0s` / `10.5 GB` |
| **Classical VisualHull-SDF** | **Apache-2.0** | `full_classical` | 64.75 | **67.98** (`+3.23`) | 20.29 mm | 0.488 | 0.464 | 0.713 | **100.0%** | `0.15s` / CPU |
| **VAST AI TripoSG 1.5B** | **MIT** | `raw_baseline` | 65.68 | **65.68** (`0.00`) | 13.00 mm | 0.657 | 0.565 | 0.727 | 66.7% (`100%` post) | `7.9s` / `5.14 GB` |

### 4.2 分梯度综合得分（`Tier A–F` 最优配方均值）

| 梯度 | 代表真实资产 | Hunyuan3D-2mini | MS TRELLIS (MIT) | TripoSG 1.5B (MIT) | VisualHull-SDF |
|---|---|---:|---:|---:|---:|
| **Tier A 基础/经典扫描 (`R01–R04`)** | Teapot, 69K Bunny | **79.56** | 73.75 | 76.70 | 72.97 |
| **Tier B 硬表面 (`R05–R08`)** | DamagedHelmet, AntiqueCamera, FlightHelmet | **62.46** | 57.35 | 50.61 | 60.05 |
| **Tier C 薄壁/开放/高亏格 (`R09–R11`)** | PottedPlant, Lantern, Corset | 67.49 | **71.87** | 54.10 | **72.42** |
| **Tier D 高精度有机雕塑 (`R12–R14`)** | BarramundiFish, 346K Armadillo, 871K Dragon | 73.96 | **75.71** | 69.93 | 73.36 |
| **Tier E Blender CC0 人体与骨骼 (`R15–R21`)** | 写实男女/头雕/5 指手部/完整人体骨骼 | **87.59** | 78.32 | 73.84 | 67.43 |
| **Tier F 对抗薄框/细饰 (`R22–R24`)** | BarnLamp, Sunglasses, Detailed Sneaker | **72.20** | 62.49 | 59.41 | 63.38 |

### 4.3 高精度真值直接暴露的真实工程缺陷（定位问题清单）

1. **Microsoft TRELLIS 的单视角手部 Janus 多手幻觉（`R18 human_spread_hand_5finger`）**：在孤立 5 指写实手部输入下，TRELLIS 沿正交方向幻觉出 3 只星形分叉手（`CD=8.4mm, IoU=0.41`），并在写实头雕颈部（`R17`）出现细小穿孔；但在薄叶（`R09`）、薄服装（`R11`）、极薄太阳镜镜片（`R23`）与高细节龙雕塑（`R14`）上表现领先。
2. **Hunyuan3D-2mini 的极薄曲面 SDF 同心圆振铃（`R23 sunglasses_thin_frames`）**：`128³` Marching Cubes 隐式场在极薄弧形镜片上产生明显的同心 Fresnel 环状波纹；但在人体全身（`R15 95.9 / 4.8mm`, `R16 95.5 / 4.2mm`）、5 指手部（`R18 1.5mm`）与 135 块骨骼解剖骨架（`R21 81.1 / 7.1mm`）上全面领先。
3. **TripoSG 1.5B 的高亏格/细杆断裂崩塌（`R21` 骨骼 / `R23` 太阳镜 / `R08` 头盔薄壳）**：在骨骼肋骨/四肢（`CD=60.0mm`）与极薄眼镜框（`IoU=0.01`）上出现严重碎片化或几乎完全消失，且手背皮肤带有竖向高频条纹噪声。
4. **评测管线自查捕获的 `Sim(3)` 单向裁剪上下翻转 Bug（`R08 flight_helmet`）**：原 `align_mesh_to_gt` 在多起点 ICP 择优时使用了单向裁剪 `pred→gt` 距离，在底座与头盔质量近似的垂直对称资产上会诱导 `180°` 倒置收缩。已在 `mesh_align_3d.py` 修复为**完整双向 Chamfer (`0.5*(d_p2g + d_g2p)`) 择优**并增补回归单测。
5. **前/后处理稳健结论**：`MeshOpt-Pipe` 将全部 4 个模型的流形率稳定提升至 **100.0%**；`pre_classical`（无损 `alpha_crop_center + d65_exposure_norm`）令 `Hunyuan3D` Chamfer 由 `7.64mm → 6.77mm`、`TRELLIS` 提分 `+3.63`；`TripoSG` 须保留原始宽留白构图（禁紧裁剪）。

---

## 5. NVIDIA A100-40GB Next-Gen SOTA 四模型标定与两代横评（`v1.1.0`, 384 组评测）

> 在相同 24 个真实高精度商用 GT 资产（`gt_hires_v2`）与 PR #385 双向 `Sim(3)` 对齐核上，实卡完成了新一代四强 **Tencent `Hunyuan3D-2mv-Turbo`（真 4 视角）**、**ByteDance `Hi3DGen`（MIT 法线桥接）**、**Meta `VGGT-1B`（12 视角前馈点云 + Screened Poisson）** 与 **Microsoft `TRELLIS.2-4B`（MIT 4B O-Voxel `FlexGEMM`）** 全量 384 组评测与视觉/视频归档（`gdrive:dervgen/work/recon_bench_runs/reconbench_v3_sota_4model_20261207_030946`）。

### 5.1 Next-Gen SOTA 四模型总体成绩（A100-40GB）

| 模型 | 输入范式 & 协议 | 最优配方 | Raw | Best (`ΔRaw`) | Sim(3) Chamfer | F@1% | 3D IoU | 流形率 | Tier-E 人体 | A100 均速 / 显存 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tencent `Hunyuan3D-2mv-Turbo`** | **真 4 视角正交** (Non-Comm) | `post_meshopt_game` | 75.25 | **76.71** (`+1.46`) | **6.81 mm** | **0.787** | **0.715** (`0.720` raw) | **100.0%** | **91.12** | `6.0s` / `5.4 GB` |
| **ByteDance `Hi3DGen` (MIT 冠军)** | 单视角 **Normal-Bridged** (**MIT**) | `post_meshopt_game` | 69.34 | **73.94** (`+4.60`) | **8.27 mm** (`8.16` full) | 0.731 (`0.748` full) | 0.659 (`0.668` pre) | **100.0%** | 82.10 | **`4.8s`** / `14.1 GB` |
| **Meta / Oxford `VGGT-1B`** | **12 视角前馈 + Poisson** (VGGT) | `post_meshopt_game` | 66.28 | **70.29** (`+4.01`) | 22.45 mm* | 0.703 (`0.727` raw) | 0.598 (`0.617` raw) | 95.8% | 84.21 | `6.8s` / `9.6 GB` |
| **Microsoft `TRELLIS.2-4B` (`FlexGEMM`)** | 单视角 4B **O-Voxel** (**MIT**) | `pre_classical` | 61.15 | **67.54** (`+6.39`) | 10.29 mm (`9.09` full) | 0.713 (`0.729` full) | 0.629 (`0.642` full) | **100.0%** | 79.46 | `9.1s` / **`3.0 GB`** |

### 5.2 分梯度优势分布与关键工程诊断

| 梯度 | `Hunyuan3D-2mv` (4V) | `Hi3DGen` (MIT) | `VGGT-1B` (12V) | `TRELLIS.2-4B` (MIT) |
|---|---:|---:|---:|---:|
| **Tier A 基础几何 (`R01–R04`)** | 74.79 | **79.56** | 57.09 | 77.27 |
| **Tier B 硬表面 (`R05–R08`)** | 63.88 | **64.03** | 60.43 | 54.07 |
| **Tier C 高亏格薄壳 (`R09–R11`)** | 68.27 | 67.64 | **73.92** | 62.44 |
| **Tier D 有机雕刻 (`R12–R14`)** | **74.45** | 70.79 | 68.60 | 53.17 |
| **Tier E 人体与五指 (`R15–R21`)** | **91.12** | 82.10 | 84.21 | 79.46 |
| **Tier F 对抗薄框 (`R22–R24`)** | **73.45** | 70.07 | 66.61 | 64.17 |

1. **多视角真 4 视角根治背面幻觉与菲涅尔环**：`Hunyuan3D-2mv` 在 `R15/R16` 写实人体达 `95.2 / 95.3`、`R18` 五指手部达 `89.8 (1.4 mm)`、`R21` 骨架达 `84.8 (7.3 mm)`、`R23` 太阳镜达 `76.4 (1.4 mm)`，彻底消除单视角模型的背面飘移和同心环振铃。
2. **MIT 协议单视角新标杆**：`ByteDance Hi3DGen` 相比 Gen-1 MIT 模型 `TRELLIS v1`（`70.95 / 12.49 mm`）提分 **`+2.99`**、Chamfer 暴降 **`-33.8%`**，且 `R23` 太阳镜取得全场最高 **`IoU = 0.81 (1.5 mm)`**，推理耗时仅 **`4.8s`**。
3. **`TRELLIS.2-4B` 部署三大工程避坑（实测定位）**：
   - 严禁使用 `SPARSE_CONV_BACKEND=spconv`（会静默破坏 `shape_dec_next_dc` 退化为残片，得分仅 `47.22`），必须编译官方 **`FlexGEMM`**（CUDA 13 宿主机需补丁 `-std=c++20`）；
   - `TRELLIS.2-4B` 在 9/24 资产上实际取得**全场最低 Chamfer**（`R04 0.1 mm`、`R24 2.6 mm / IoU 0.79`、`R15 5.6 mm / IoU 0.82`、`R16 4.3 mm`），但缺失官方 `CuMesh` 时直接用 Open3D 对百万面 O-Voxel 双重轮廓网格 QEM 简化会触发跨壳面绕序翻转、压低法线一致性；生产部署务必补齐 `CuMesh`；
   - `transformers 5.26` 对 `DINOv3-L` RoPE 接口改名后的 `hidden_states[-1]` 回退会在复杂多部件物体（`R08/R13/R14`）引起条件特征衰减，建议锁定 `TRELLIS.2` 官方依赖栈。
4. **`VGGT-1B` 特征匹配边界**：纯无纹理对称体素（`R01/R02`）会因缺乏视觉对应而匹配退化；在其余 22 个真实复杂物体上其零幻觉几何优势极为突出（`R08 4.6 mm`、`R13 3.5 mm`、`R14 7.4 mm`、`R18 1.3 mm`、`R22 3.2 mm`）。

### 5.3 PLAN-M87 审计加固与两代 8 模型同口径校准榜

经 [PLAN-M87-RECON-BENCH-HARDENING.md](plans/PLAN-M87-RECON-BENCH-HARDENING.md) 去除非人体 `metric_scale` 抽签、移除未接 JEV 时的 Pillar 5 固定 100 分注水、并统一两代支柱口径与 Median/P90 统计后，两代 8 模型在相同 24 个真实高精度 GT 资产上的权威纯净排序为：

1. **#1 `Hunyuan3D-2mv-Turbo` (Gen-2, 4-View)**：**`85.52`** (`Med 88.17` | `CD 6.81 / Med 6.06 / P90 12.4 mm` | `P1=77.9, P3=96.8` | `3D-IoU=0.715`)
2. **#2 `Hunyuan3D-2mini-Turbo` (Gen-1)**：`84.59` (`Med 88.16` | `CD 6.77 / Med 5.30 / P90 12.9 mm` | `P1=77.6, P3=94.7` | `3D-IoU=0.705`)
3. **#3 `ByteDance Hi3DGen` (Gen-2, MIT 冠军)**：**`78.20`** (`Med 80.49` | `CD 8.27 / Med 7.76 / P90 14.4 mm` | `P1=71.2, P3=88.4` | `3D-IoU=0.659`)
4. **#4 `MS TRELLIS v1` (Gen-1, MIT)**：`74.87` (`Med 77.88` | `CD 12.49 / Med 8.37 / P90 21.5 mm` | `P1=63.3, P3=91.6`)
5. **#5 `MS TRELLIS.2-4B` (Gen-2, MIT, `FlexGEMM + CuMesh + transformers==4.57.6`)**：**`74.77`**（`full_classical`, `Med 78.18` | `pre_classical` `CD 8.71 mm / P90 17.0 mm / F@1%=0.744 / 2D-IoU=0.798` | `P1=68.3, P3=83.9` | 仅 **`2.77 GB`** 显存）— 补齐 `CuMesh` 与原生 `DINOv3-L RoPE` 后较初版暴涨 **`+6.23`**、表面粗糙度下降 **19 倍**（`0.580 → 0.031`），`R24` 运动鞋达 **`0.3 mm / F@1%=0.997 / 2D-IoU=0.99`**，`R13` 穿山甲从 `49.2 mm → 9.6 mm`；归档于 `gdrive:dervgen/work/recon_bench_runs/reconbench_v3_trellis2_cumesh_20261207_065139`
6. **#6 `Meta VGGT-1B` (Gen-2, 12-View)**：`70.78` (`Med 74.63` | `CD 22.45 / Med 6.43 / P90 32.3 mm` | `P1=63.3, P3=81.0`)
7. **#7 `VAST AI TripoSG 1.5B` (Gen-1, MIT)**：`70.26` (`Med 76.68` | `CD 13.00 / Med 8.88 / P90 22.4 mm` | `P1=63.0, P3=82.3`)
8. **#8 `VisualHull-SDF` (Classical)**：`63.22` (`Med 67.32` | `CD 20.29 / Med 14.79 / P90 35.4 mm` | `P1=45.3, P3=85.5`)

> **SSOT 评测入口（防 Colab 漂移）**：后续 Colab 推理脚本仅保存原始 `.npz/.obj` 预测，统一调用 `python scripts/run_recon_bench_from_predictions.py --predictions-dir <dir> --output-dir <out>` 先跑 3 资产前置冒烟门禁（`run_recon_preflight_smoke`），再严格经 `recipes_v1.yaml` + `run_recon_bench`（必含 Pillar 2 新视角）+ `render_recon_bench_html` 出报告。

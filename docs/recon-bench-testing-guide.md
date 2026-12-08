---
type: Guide
title: "ReconBench-v1 3D 模型重建测试与双代 8 模型消融操作指南"
description: "ReconBench-v1 全量 24 资产 6 梯度测试体系、ubuntu24 双模式单测（49+5 项核心/M87）、Colab NVIDIA L4/A100 两代 8 模型实卡评测与图文/360° 视频报告生成完整指南（榜单 SSOT 见 benchmarks/recon_bench/README.md）。"
tags: [synapse, benchmark, testing, 3d_reconstruction, recon_bench, colab, ablation, guide]
status: active
last_revised: "2026-12-08"
stale_after: 2027-12-07T00:00:00Z
---

# ReconBench-v1 3D 模型重建测试与双代 8 模型消融操作指南

> 本指南沉淀了 `SYN-RFC-0071`（[SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md)）与已归档的 `PLAN-M77-M81`（[PLAN-M77-M81-RECON-BENCH-V1.md](archive/plans/PLAN-M77-M81-RECON-BENCH-V1.md)）及 `PLAN-M87`（[PLAN-M87-RECON-BENCH-HARDENING.md](archive/plans/PLAN-M87-RECON-BENCH-HARDENING.md)）落地后的端到端操作与排障手册；**统一 8 模型同口径榜单与评测配方 SSOT 见 [benchmarks/recon_bench/README.md](../benchmarks/recon_bench/README.md)**，配套 Agent Skill 见 [synapse-recon-bench](../.agents/skills/synapse-recon-bench/SKILL.md)。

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

在 `ubuntu24` 隔离工作区执行全套 14 个 `ReconBench-v1` 测试文件（**49 项用例**；连同 `M87` 加固套件 `tests/test_recon_hardening_m87.py` 5 项共 **54 项**，全部 22 个 `tests/test_recon_*.py` 共 **162 项**），务必同时验证 **原生 `aether_geo.so`** 与 **纯 Python 回退** 双轨一致性：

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

# 双模式全部 recon 单测（162 项：加载 aether_geo.so + 纯 Python 回退）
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

## 4. 实卡标定榜单与工程诊断结论（去重收口）

> **排行榜唯一事实源（SSOT）**：Gen-1（L4）与 Gen-2 Next-Gen SOTA（A100）全量 24 资产 × 384 组评测成绩，以及 `PLAN-M87` 去注水重算后的**两代 8 模型同口径校准榜**，统一维护于 **[benchmarks/recon_bench/README.md](../benchmarks/recon_bench/README.md#reference-leaderboards-real-high-res-24-asset-v110-384-evaluations-each)**，本文不再重复粘贴榜单表格。

### 4.1 高精度真值暴露的关键工程规律与避坑要点

1. **多视角与 MIT 单视角模型边界**：
   - 真 4 视角 `Hunyuan3D-2mv-Turbo` 消除了单视角背面飘移与 `128³` 同心 Fresnel 振铃（Rank #1，M87 校准分 `85.52`）；
   - MIT 协议首选单视角 `ByteDance Hi3DGen`（Rank #3，M87 `78.20`）显著优于 Gen-1 `TRELLIS v1`（`74.87`），`R23` 太阳镜细框取得全场最高 `2D IoU=0.81 (1.5 mm)`；
   - `TripoSG 1.5B` 在高亏格骨骼/细镜框上易碎片化，且**必须保留原始宽留白构图**（禁紧裁剪）；`VGGT-1B` 在纯无纹理对称体素（`R01/R02`）缺乏匹配点，但在复杂多视角资产上 Median Chamfer 仅 `6.43 mm`。
2. **`TRELLIS.2-4B` 部署三大避坑（实测定位）**：
   - 严禁使用 `SPARSE_CONV_BACKEND=spconv`（会静默破坏 `shape_dec_next_dc` 退化为残片，得分仅 `47.22`），必须编译官方 **`FlexGEMM`**（CUDA 13 宿主机需补丁 `-std=c++20`）；
   - 必须补齐官方 **`CuMesh`** + `transformers==4.57.6` 原生 `DINOv3-L` RoPE（M87 校准分 `68.54 → 74.77`，表面粗糙度下降 **19×**：`0.580 → 0.031`，显存仅 `2.77 GB`）；缺失 `CuMesh` 时直接用 Open3D QEM 简化百万面 O-Voxel 网格会触发跨壳绕序翻转。
3. **评测管线与前/后处理 SSOT 护栏（M87 加固）**：
   - **`Sim(3)` 双向对称裁剪 ICP**（`mesh_align_3d.py`）：已从单向裁剪升级为双向对称对应 ICP + `top_k_starts=8` + `[0.65, 1.55]` 尺度防坍缩，彻底消除 `R08/R05` 垂直对称资产 180° 倒置翻转；
   - **`MeshOpt-Pipe` 与前处理配方**：将 Gen-1/Gen-2 流形率拉升至 `100.0%`；`pre_classical`（无损 `alpha_crop_center + d65_exposure_norm`）对 `Hunyuan3D` / `TRELLIS` 稳定提分；
   - **SSOT 统一入口（防 Colab 漂移）**：后续 Colab 推理脚本仅保存原始 `.npz/.obj` 预测，统一调用 `python scripts/run_recon_bench_from_predictions.py --predictions-dir <dir> --output-dir <out>` 先跑 3 资产前置冒烟门禁（`run_recon_preflight_smoke`），再严格经 `recipes_v1.yaml` + `run_recon_bench`（必含 Pillar 2 新视角）+ `render_recon_bench_html` 出报告。

---
type: Implementation
title: "PLAN-M87: ReconBench-v1.2 评测核、对齐器与全流程整体修复计划"
description: "针对 ReconBench-v1 Next-Gen SOTA 四模型 A100 评测审查发现的 P0/P1/P2 问题（非人体 metric_scale 抽签、Pillar 5 注水、Gen-1 3D IoU 勘误、Sim(3) 对齐翻转、Colab SSOT 漂移与 3 资产前置冒烟门禁），制定并落地全链路加固计划。"
tags: [synapse, plan, recon_bench, benchmark, hardening, m87]
status: superseded
stale_after: 2027-12-07T00:00:00Z
superseded_by: [../../SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md]
last_revised: "2026-12-08"
---

# PLAN-M87: ReconBench-v1.2 评测核、对齐器与全流程整体修复计划

> **上游规范**：[SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md](../../SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · [PLAN-M77-M81-RECON-BENCH-V1.md](PLAN-M77-M81-RECON-BENCH-V1.md)

## 1. 审查根因清单与修复映射

| 优先级 | 缺陷描述 | 根因定位 | 修复方案 |
|---|---|---|---|
| **P0-1** | 非人体资产（17/24）`Pillar 4 (Anatomy & Detail)` 退化为无米制先验的 `metric_scale_abs_err` 抽签（±18 分倒挂，如 `R01`/`R10`） | `python/synapse/metrics/recon_fidelity.py` | 新增 `evaluate_metric_scale: bool = False`，仅标定多视角模型（`metric_scale_calibrated=True`）将米制尺度纳入 Pillar 4；非人体无米制模型 Pillar 4 置 `None` |
| **P0-2** | 未接 `Visual-JEV` / `ACMR` 时 `Pillar 5` 靠硬编码 `glb_export_contract_pass=1.0` 对全员白送 100 分注水 | `python/synapse/metrics/recon_fidelity.py` | 实现真实导出契约检查（非空、有效索引、非零包围盒、非全退化）；无 JEV/ACMR 且契约通过时 Pillar 5 置 `None`，失败置 `0.0` 并触发 `NEG-RB05` |
| **P0-3** | 文档中 Gen-1 `3D IoU` 列错标为 2D `novel_silhouette_iou`（`0.857` vs 实际 `0.705`） | `benchmarks/recon_bench/README.md`<br>`docs/recon-bench-testing-guide.md` | 严格分列 `3D Vol IoU` 与 `Novel 2D IoU`，并同步 `PLAN-M87` 同口径重算 8 模型榜 |
| **P0-4** | Colab 临时脚本绕开 `recipes_v1.yaml` 导致 `post_meshopt_game` 跳过 `alpha_crop_center` 且漏跑 Pillar 2 新视角 | `scripts/run_recon_bench_from_predictions.py` | 提供薄 SSOT 评估入口，将外部 GPU 原始预测 `.npz/.obj` 全部接入 `run_recon_bench` + `recipes_v1.yaml` + 强制 Pillar 2 |
| **P1-2** | `R08`/`R05` 垂直或近球形对称物体仍偶发 `Sim(3)` 180° 倒置或 90° 侧翻 | `python/synapse/inspect/mesh_align_3d.py` | `_run_trimmed_icp` 升级为**对称双向对应 ICP** + 尺度坍缩护栏（`[0.65, 1.55]`）；新增 45° 步进 yaw 候选与 `top_k_starts=8`；输出 `alignment_warning` |
| **P1-3** | Colab 跑完 30 分钟 A100 后才发现 `TRELLIS.2` 缺 `CuMesh` 法线撕裂或画框坍缩 | `python/synapse/bench/recon_runner.py` | 新增 `run_recon_preflight_smoke` 3 资产前置健康门禁（检查 `surface_roughness_var <= 0.35` 与 `bbox_flatness >= 0.03`） |
| **P1-4** | `_compute_voxel_iou_3d` 仅 `16³` 无填充体素 | `python/synapse/metrics/recon_fidelity.py` | 升级为采样密度自适应 `32³` + `binary_fill_holes` 实心体积占用 IoU |
| **P2-1~3** | 缺少 Median/P90 鲁棒统计；HTML 退化为单模型雷达与单表 | `python/synapse/bench/recon_bench.py`<br>`python/synapse/bench/recon_report.py` | `recompute_aggregates` 输出 `sim3_chamfer_median_mm`/`p90_mm` 与 `composite_score_median`；HTML 升级多模型叠加 5 维 SVG 雷达、Median/P90 列、Tier A–F 横评表与 Tier 筛选 |

## 2. 验收清单

- [x] WP-1：`recon_fidelity.py` & `recon_bench.py` 评分、导出契约、`32³` 实心体素 IoU、Median/P90 与失败分类落地
- [x] WP-2：`mesh_align_3d.py` 对称双向 ICP、尺度坍缩护栏、45° yaw 候选与 `alignment_warning` 落地
- [x] WP-3：`bench_adapters.py` 补齐 `hunyuan3d_2mv`/`hi3dgen`/`vggt_1b`，`recon_runner.py` 落地 `run_recon_preflight_smoke`，新增 `scripts/run_recon_bench_from_predictions.py`
- [x] WP-4：`recon_report.py` 升级多模型叠加雷达、Mean/Med/P90、3D/2D IoU 分列、Tier 横评表与筛选控件
- [x] WP-5：修正文档 Gen-1 `3D IoU` 笔误并完成两代 8 模型零 GPU 同口径离线校准重算
- [x] WP-6：`ubuntu24` 双模式（原生 `aether_geo.so` + 纯 Python）全量单测、静态门禁与 PR 合入

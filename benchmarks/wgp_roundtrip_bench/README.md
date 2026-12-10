---
type: Guide
title: "WGP-RoundTrip-Bench v1 真值往返测试集合与三门禁评测规范"
description: "定义 SYN-RFC-0078 基于 Google Drive 24 例四梯度电影级/高精真值模型的三门禁往返评测基准：Gate A 确定性编译器上限、Gate B 匈牙利部件图匹配逆向拆解准度与 Gate C 渲染轮廓残差闭环精调。"
tags: [synapse, benchmark, wgp, wgp_geo, roundtrip_bench, google_drive, rfc0078]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-12-10T00:00:00Z"
related_repos: [synapse, wgp, aether, forgekit]
---
# WGP-RoundTrip-Bench v1 真值往返测试集合与三门禁评测规范

> **归属规范**：[SYN-RFC-0078 (`WgpGeoRoundTrip-v1`)](../../docs/SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md) · [交付与使用手册](../../docs/SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md) · [4-Phase 10-PR 实施计划](../../docs/archive/plans/PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md) · [WGP-Calib-v1 四重独立验证套件](../wgp_calib_v1/README.md) · [衔接 SYN-RFC-0077](../../docs/SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md)

---

## §1 为什么需要基于 Google Drive 真值模型的三门禁往返基准

相比仅从文本 Prompt 生图的 `BlueprintBench-v1`，本测试集合从已入库 Google Drive 实盘的 **24 例电影级/高精度 3D 真值母版（`RT01..RT24`）** 出发，自动派生输入渲染图 $I_{\text{GT}}$、8 隔离新视角 $V_{\text{holdout}}$（最小机位夹角 $\ge 23^\circ$）与程序化精确切片 $B_{\text{GT}}$，并通过 **三道正交门禁** 彻底解耦误差来源：

1. **Gate A（`Compile(W_GT) vs. M_GT` — 测语言与确定性编译器上限）**：零 AI 介入，验证双次编译漂移 `0.0 m`、流形率 `100%`、双向点到面 Chamfer、`F1@2mm`、内腔召回率与 8 隔离新视角 SSIM。
2. **Gate B（`W_hat vs. W_GT` — 测 `Image → WGP` 逆向拆解准度）**：采用**执行感知的 3D 部件 IoU 匈牙利最大匹配 F1（`part_graph_f1`）**，既豁免不同 CSG/旋转体写法的语法非唯一性，又严厉惩罚未拆件的“单坨网格退化”。
3. **Gate C（`Compile(W_hat) vs. M_GT` — 测端到端往返与渲染残差闭环精调）**：对比单次直出（`Round 0`）与基于正交轮廓残差的连续参数精调（`Round K`）在 3D 几何与 8 隔离视角上的真实增益。

---

## §2 快速运行命令

```bash
# 1. 运行四梯度先导真值 Gate A + Gate B + Gate C 闭环门禁 (< 10s 纯 CPU)
just wgp-roundtrip-bench-fast

# 2. 运行全量 24 例 RT01..RT24 (G1..G4 各 6 例) 往返基准与零 CDN HTML 看板
just wgp-roundtrip-bench-replay

# 3. 从 Google Drive 实盘网格 (.glb/.obj/.npz) 暂存四元组与去污锁 (DecontamLock)
PYTHONPATH=python python3 scripts/stage_wgp_roundtrip_gdrive.py \
  --manifest benchmarks/wgp_roundtrip_bench/manifest_v1.json \
  --asset-id RT01_ceramic_mug_polyhaven \
  --source-mesh /path/to/gdrive/ceramic_mug.glb \
  --output-root data/wgp_roundtrip_staged --json

# 4. 使用统一 CLI 对任意图像/蓝图执行静态校验、编译、轮廓捕捉或 3 轮逆向拆解
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo verify <file.wgp> --json
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo compile <file.wgp> -o out_dir --strict-determinism --json
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo snap-contour --mask <mask.png> --mode extrude --json
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo decompose --views-dir <ortho_views_dir> --max-rounds 3 -o out_dir --json
```

---

## §3 `ubuntu24` 实测基线与配套校验

- **默认 24 例回放 (`just wgp-roundtrip-bench-replay`，无 `--staged-dir`)**：运行在 **`Tier-S` 编译器自检模式**（`tautological_self_check=true`, `staged_gt_count=0`，24/24 PASS 仅证明确定性编译与 Gate B DSL 闭环解析无损，不等同于外部 GT 评分）；真实外部真值评测需传 `--staged-dir data/wgp_roundtrip_staged`。
- **Gate C 渲染残差闭环**：`RT01` 经 3 轮轮廓残差参数精调后，Chamfer 由 `7.72 mm` 降至 `0.32 mm`，8 隔离新视角 Holdout SSIM 由 `0.628` 提升至 `0.995`。
- **编译器非自对比独立标定**：参见配套套件 [WGP-Calib-v1](../wgp_calib_v1/README.md)（`10/10 PASS`，`@aether` C++20 跨内核差分 `CD = 0.0000 mm`）。

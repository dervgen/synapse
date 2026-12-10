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

> **归属规范**：[SYN-RFC-0078 (`WgpGeoRoundTrip-v1`)](../../docs/SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md) · [4-Phase 10-PR 实施计划](../../docs/PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md) · [衔接 SYN-RFC-0077](../../docs/SYN-RFC-0077-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md)

---

## §1 为什么需要基于 Google Drive 真值模型的三门禁往返基准

相比仅从文本 Prompt 生图的 `BlueprintBench-v1`，本测试集合从已入库 Google Drive 实盘的 **24 例电影级/高精度 3D 真值母版（`RT01..RT24`）** 出发，自动派生输入渲染图 $I_{\text{GT}}$、8 隔离新视角 $V_{\text{holdout}}$（最小机位夹角 $\ge 23^\circ$）与程序化精确切片 $B_{\text{GT}}$，并通过 **三道正交门禁** 彻底解耦误差来源：

1. **Gate A（`Compile(W_GT) vs. M_GT` — 测语言与确定性编译器上限）**：零 AI 介入，验证双次编译漂移 `0.0 m`、流形率 `100%`、双向点到面 Chamfer、`F1@2mm`、内腔召回率与 8 隔离新视角 SSIM。
2. **Gate B（`W_hat vs. W_GT` — 测 `Image → WGP` 逆向拆解准度）**：采用**执行感知的 3D 部件 IoU 匈牙利最大匹配 F1（`part_graph_f1`）**，既豁免不同 CSG/旋转体写法的语法非唯一性，又严厉惩罚未拆件的“单坨网格退化”。
3. **Gate C（`Compile(W_hat) vs. M_GT` — 测端到端往返与渲染残差闭环精调）**：对比单次直出（`Round 0`）与基于正交轮廓残差的连续参数精调（`Round K`）在 3D 几何与 8 隔离视角上的真实增益。

---

## §2 快速运行命令

```bash
# 运行四梯度先导真值 Gate A + Gate B + Gate C 闭环门禁 (< 10s 纯 CPU)
just wgp-roundtrip-bench-fast

# 指定输出目录导出 JSON 与零 CDN HTML 三门禁报告
PYTHONPATH=python python3 scripts/run_wgp_roundtrip_bench.py --mode fast --output outputs/wgp_roundtrip_fast --json
```

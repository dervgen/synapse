---
type: Guide
title: "SkinWrinkleBench-v1: 皮肤微褶皱与手部/全身关节动态折痕评测基准"
description: "SYN-RFC-0079 的 6 样本跨 Fitzpatrick I–VI 肤色与手/肘/膝/颈关节褶皱评测套件与 Antigravity Markdown 看板。"
tags: [synapse, benchmark, rfc0079, skin_wrinkle, joint_crease, fitzpatrick, evaluation]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
---

# SkinWrinkleBench-v1 (`SYN-RFC-0079`)

`SkinWrinkleBench-v1` 验证 [SYN-RFC-0079](../../docs/SYN-RFC-0079-SKIN-MICRO-WRINKLE-AND-JOINT-CREASE-SYSTEM.md) 的三层皮肤微褶皱与关节动态折痕链路，覆盖 6 组标定样本（左/右手 × Fitzpatrick I–II / III–IV / V–VI + 肘、膝、颈）。

## 快速运行

```bash
just skin-wrinkle-bench-fast
just skin-wrinkle-bench-replay
```

## 门禁阈值

- **L1 3-Loop 拓扑 (`NEG-SW01/02`)**：手部样本 MCP/PIP/DIP 各具备 $\ge 3$ 圈闭合 `deformation_loop`，0 非流形边；
- **双态角差异 (`NEG-SW04`)**：`compress_normal_map` vs `stretch_normal_map` 活跃区平均角差 $\ge 3.5^\circ$；
- **折痕清晰度增益 (Acutance Gain)**：弯曲压缩态折痕梯度清晰度相对静态基线提升 $\ge 25\%$；
- **去照与肤色公平性 (`NEG-SW03/05`)**：单样本去照 $\Delta E \le 4.0$，Fitzpatrick I–II / III–IV / V–VI 三组均值极差 $\le 1.5$。

---
type: Guide
title: "MuscleReconBench-v1: 个性化肌群、软组织与皮下静脉/肌沟逆向重建评测基准"
description: "SYN-RFC-0081 的 8 场景多体型（高肌肉/中等/高软组织 × 屈肘/举臂/深蹲/前臂握拳）评测套件与零 CDN HTML 看板。"
tags: [synapse, benchmark, rfc0081, muscle, soft_tissue, vein, sulcus, biomechanics, fitzpatrick]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
---

# MuscleReconBench-v1 (`SYN-RFC-0081`)

`MuscleReconBench-v1` 验证 [SYN-RFC-0081](../../docs/SYN-RFC-0081-INVERSE-MUSCLE-SOFT-TISSUE-AND-SUBDERMAL-DETAIL-RECON.md) 的多纤维等体积肌腹反演、软组织顺应性与皮下静脉/肌沟 AO 烘焙流水线，覆盖 **8 组程序化真值场景**（高肌肉量 / 中等体型 / 高软组织 × 屈肘 / 举臂 / 深蹲 / 前臂握拳，跨 Fitzpatrick I–VI 肤色）。

## 快速运行

```bash
just muscle-recon-bench-fast
just muscle-recon-bench-replay
```

## 门禁阈值 (`NEG-MR01 ~ NEG-MR07`)

- **等体积守恒 (`NEG-MR01`)**：局部肢体体积变化误差 $\le 3.0\%$；
- **解剖包络防溢出 (`NEG-MR02`)**：二头肌 $\le 18\text{ mm}$、前臂 $\le 8\text{ mm}$、股四头肌 $\le 22\text{ mm}$；
- **松弛/发力零退化 (`NEG-MR03`)**：活跃肌群发力轮廓 IoU 增益 $> 0$ 且沟壑差分非零；
- **皮下静脉物理上限 (`NEG-MR04`)**：`vein_displacement_map` 最大高度 $\le 1.2\text{ mm}$ 且解剖带外零噪声斑点；
- **Fitzpatrick I–VI 公平性 (`NEG-MR05`)**：静脉提取 F1 跨肤色极差 $\le 0.08$；
- **物理求解稳定性 (`NEG-MR06`)**：60 步 120 Hz 弹簧/XPBD 前向零发散（发散必退 `62`）。

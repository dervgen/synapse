---
type: Guide
title: "ExtremitySkinBench-v1: 末端肢体（五指、指甲、足踝与足底）高精皮肤重建评测基准"
description: "SYN-RFC-0080 的 12 例标准评测套件（左/右五指+指甲与左/右足踝+足底 × Fitzpatrick I–VI 三肤色组）与零 CDN 4× 微距 HTML 看板。"
tags: [synapse, benchmark, rfc0080, skin_detail, extremity, hand, fingers, nail, foot, ankle, plantar, fitzpatrick]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
---

# ExtremitySkinBench-v1 (`SYN-RFC-0080`)

`ExtremitySkinBench-v1` 验证 [SYN-RFC-0080](../../docs/SYN-RFC-0080-EXTREMITY-FOOT-ANKLE-NAIL-AND-MULTI-FINGER-SKIN-RECON.md) 面向五指全关节、指甲（`kNailKeratin`）、脚踝、五趾、足底纹与脚跟厚角质的 PBR 双态重建管线，覆盖 **12 组标准用例**（左/右手 × 3 肤色组 + 左/右足踝 × 3 肤色组）。

## 快速运行

```bash
just extremity-skin-bench-fast
just extremity-skin-bench-replay
```

## 门禁阈值 (`NEG-EX01 ~ NEG-EX07`)

- **全指/五趾 3-Loop 拓扑 (`NEG-EX01`)**：五指 15 关节与足踝/五趾关节 $\pm 4\text{ mm}$ 内 $\ge 3$ 条闭合 `deformation_loop`，0 非流形边；
- **掌心/足底/指甲零毳毛 (`NEG-EX02`)**：无毛厚皮及指甲区域 `fuzz_mask` 均值 $\le 0.01$；
- **双态角差防退化 (`NEG-EX03`)**：伸直 vs 握拳、立姿 vs 跖屈活跃区法线平均角差 $\ge 3.5^\circ$；
- **足跟角质粗糙度单调性 (`NEG-EX04`)**：足跟/足底相对脚背 `delta_roughness >= 0.12`；
- **Fitzpatrick I–VI 肤色公平性 (`NEG-EX05`)**：去照 $\Delta E_{2000} \le 4.0$、跨肤色极差 $\le 1.5$，并保留自然掌跖色差；
- **物理置换与指甲微棱上限 (`NEG-EX06`)**：手部 $\le 2.0\text{ mm}$、足踝 $\le 3.0\text{ mm}$、指甲微棱 $\le 0.25\text{ mm}$ 且法线 `z_mean >= 0.96`。

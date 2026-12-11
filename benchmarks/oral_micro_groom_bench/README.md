---
type: Guide
title: "OralMicroGroomBench-v1: 12 区 FACS/唇纹、耳廓真厚度、口腔与 3D 微毛发评测基准"
description: "SYN-RFC-0082 的 12 例标准评测套件（12 区皱纹/唇纹、侧脸耳廓、开口齿龈舌、3D 眉/睫/须/体毛与 ModestyBaseLayerGuard 防火墙 × Fitzpatrick I–VI）与零 CDN HTML 看板。"
tags: [synapse, benchmark, rfc0082, face_tex, lips, ear, teeth, gums, tongue, micro_groom, compliance, fitzpatrick]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
---

# OralMicroGroomBench-v1 (`SYN-RFC-0082`)

`OralMicroGroomBench-v1` 验证 [SYN-RFC-0082](../../docs/SYN-RFC-0082-ORAL-AURICULAR-AND-3D-FACIAL-BODY-HAIR-RECON.md) 的四大高注意力局部重建域，覆盖 **12 组标准用例**（12 区 FACS/唇纹 × 3 肤色组、侧脸耳廓精修与真厚度 × 3 肤色组、微笑开口齿龈舌 × 3 肤色组、3D 眉/睫/胡须/全身汗毛/合法终毛 × 3 肤色组）及 `ModestyBaseLayerGuard` 合规探针。

## 快速运行

```bash
just oral-micro-groom-bench-fast
just oral-micro-groom-bench-replay
```

## 门禁阈值 (`NEG-OG01 ~ NEG-OG08`)

- **口腔解冻零串扰 (`NEG-OG01` / `NEG-FT10h`)**：非口腔与眉眼顶点位移 `< 1e-5 m`；
- **齿龈双材质物理可分 (`NEG-OG02`)**：UDIM `1006` 牙釉质亮度严格高于牙龈黏膜；
- **耳廓真厚度 (`NEG-OG03`)**：耳轮/耳垂透光厚度高于颅侧厚区 $\ge 0.25$，禁止常数平坦图；
- **微毛发毛囊贴肤与零穿眼 (`NEG-OG04`)**：发根距皮肤 $\le 0.4\text{ mm}$ 占比 $\ge 99\%$，睫毛穿眼 `== 0%`；
- **胡须 4 档单调递增 (`NEG-OG05`)**：`clean_shaven -> light_stubble -> medium_beard -> full_beard` 根数与长度严格单调；
- **Modesty 合规防火墙 (`NEG-OG06`)**：商业模式下生长域与保护区交集 `== 0`，探针必硬拦截退 `10`；
- **Fitzpatrick I–VI 肤色公平性 (`NEG-OG07`)**：跨肤色组极差 $\le 0.08$。

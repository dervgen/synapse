---
type: Guide
title: "PhysioAV-GravBench-v1: 副语言声画锁相、无重力反解与妆容解耦评测基准"
description: "SYN-RFC-0083 的 12 例标准评测套件（4 组副语言发声波形、4 组 11 区软组织站/卧反解体模、4 组跨 Fitzpatrick I–VI 有妆/素颜用例 + NEG-AV83-06 商用净室与无权重 Fail-Closed 门禁）与零 CDN HTML 看板。"
tags: [synapse, benchmark, rfc0083, audio_physio, gravity_inversion, makeup_decoupling, fitzpatrick]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
---

# PhysioAV-GravBench-v1 (`SYN-RFC-0083`)

`PhysioAV-GravBench-v1` 验证 [SYN-RFC-0083](../../docs/SYN-RFC-0083-NONVERBAL-AUDIO-TO-PHYSIO-AND-GRAVITY-FREE-DERMAL-RECON.md) 的三大正交子管线，覆盖 **12 组确定性基准用例**：
- **4 组声学-生理波形**（慢呼吸 `0.35 Hz`、高频喘息 `2.0 Hz`、声带叹息、气声/声带交替）；
- **4 组软组织无重力反解体模**（`kCheekLip`、`kTorsoAbdomen`、`kBreastMammary`、`kGluteal` 站姿反解 + 站立/仰卧/侧卧三体位前向校验）；
- **4 组妆容-裸肤解耦用例**（Fitzpatrick I & VI 有妆三层分离 + Fitzpatrick II & VI 素颜零误检公平性）。

## 快速运行

```bash
just physio-av-grav-bench-fast
just physio-av-grav-bench-replay
```

## 门禁阈值 (`NEG-AV83-01 ~ NEG-AV83-06`)

- **锁相与呼吸相位 (`NEG-AV83-01`)**：`clock_locked == True`，呼吸包络过零误差 `<= 12 ms`；
- **气声 vs 声带可分性 (`NEG-AV83-02`)**：`vocal_effort` 分离 `AUC >= 0.92`，严禁常量退化；
- **无重力反解精度与发散熔断 (`NEG-AV83-03`)**：站姿 `1g` 回放 `RMSE <= 0.6 mm`、全四面体 `det(D_m) > 0`，反转/发散立即返回退出码 `62`；
- **多体位重力再分布 (`NEG-AV83-04`)**：仰卧/侧卧质心沿重力轴单调偏移且体积漂移 `< 3%`；
- **妆容解耦守恒与肤色公平 (`NEG-AV83-05`)**：Alpha 合成还原 `PSNR >= 34 dB`，Fitzpatrick I–VI 素颜误检率 `< 3%`；
- **商用净室与无权重 Fail-Closed (`NEG-AV83-06`)**：`--commercial-only` 阻断非商用权重（`Exit 10`），`nonverbal_audio_synth` 缺真实权重直接退 `30`（严禁伪正弦波假绿）。

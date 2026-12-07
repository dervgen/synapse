---
type: Guide
title: "FaceTexBench-v1: 人脸 PBR 贴图重建与重打光不变性评测基准"
description: "SYN-RFC-0072 配套评测基准操作指南，涵盖 F1–F4 16 套评测用例、双侧换光不变性门禁、HTML 仪表盘与 Colab GPU 调度。"
tags: [synapse, benchmark, facial_texture, pbr, relighting, face_tex_bench]
status: active
stale_after: 2028-12-07T00:00:00Z
---
# FaceTexBench-v1: 人脸 PBR 贴图重建与重打光不变性评测基准

> 关联架构规约：[SYN-RFC-0072](../../docs/SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · 落地计划：[PLAN-M82-M86](../../docs/plans/PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md)

## 快速运行

```bash
# 1. PR 极速 CPU 回归门禁 (<20s, Tier F1 4 肤色 + 换光不变性 + 跨拓扑法线旋正)
just face-tex-bench-fast

# 2. 全量 16 例 CPU 回放与 HTML 报告产出
just face-tex-bench-replay --output-dir out/face_tex_replay

# 3. 命令行直接重建单张人像 / 多视角 / 视频的人脸 PBR 贴图包
synapse recon face-texture --input portrait.png --mode single_image --recipe cpu_classical --resolution 2048 --output out/face_01 --json
```

## 退出码契约

- `0`：全部 Hard Gate 与 Baseline Delta Gate 通过；
- `10`：参数错误或 `--commercial-only` 许可拦截（`NEG-FT01`）；
- `20`：输入或基准资产缺失 / SHA256 失配；
- `30`：GPU 推理服务或权重不可达（`NEG-FT02` Fail-Closed）；
- `40`：物理健康门禁（`NEG-FT04`）、Hard Gate 或基线退化拦截。

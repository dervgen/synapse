---
type: Guide
title: "FaceTexBench-v1 / v2: 写实人脸 PBR 贴图重建双轨评测基准"
description: "SYN-RFC-0072 与 FaceTexBench-v2 评测基准操作指南，涵盖 Track A（20 例 3D 真值 3D→2D→重建→3D 重打光往返）与 Track B（8 例实拍 Holdout-CV 与双侧光配对）、Model × R0..R5 二维消融、FaceJevCritic 10 探针、360° 扫光/ARKit52 动画报告与 NEG-FT01~09 防作弊门禁。"
tags: [synapse, benchmark, facial_texture, pbr, relighting, face_tex_bench, ablation, vlm_critic]
status: active
stale_after: 2028-12-07T00:00:00Z
---
# FaceTexBench-v1 / v2：写实人脸 PBR 贴图重建双轨评测基准

> 关联文档：[SYN-RFC-0072](../../docs/SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [FaceTexBench-v2 完整评估架构设计](../../docs/DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md) · [落地计划 (PLAN-FACE-TEX-BENCH-V2)](../../docs/archive/plans/PLAN-FACE-TEX-BENCH-V2.md) · [详细测试与实卡指南](../../docs/face-tex-bench-testing-guide.md)

## 清单与配方总览

- **`manifest_v2.json`**（28 例，100% SPDX 商用白名单 + 唯一 `SimHash64`）：
  - **Track A（20 例有 3D 真值，`FT01–FT20`）**：`F1` Fitzpatrick `I/III/IV/VI` 4 例 + `F2` 高精写实人头 6 例 + `F3` 极端光照/油光/眼镜遮挡/低清视频 5 例 + `F4` 60 帧动态表情皱纹/虹膜微距/跨拓扑迁移 5 例；评测视角 `rig_eval_novel_8v`（最小夹角 `23.0° >= 15°`）与 `Eval-*` 4 套光场（含 `Eval-Rim-Backlight-SSS`）物理隔离（`NEG-FT08`）。
  - **Track B（8 例无 UV 真值实拍，`RB01–RB08`）**：`B1` 影棚左右双侧光配对 4 例 + `B2` 手机转头表情视频 `Holdout-CV >= 15°` 2 例 + `B3` 真实眼镜/刘海遮挡 2 例。
- **`recipes_v2.yaml`**：声明式二维消融矩阵（`cpu_classical` / `gpu_commercial` / `gpu_sota_research` × `R0_raw_uv_bake` → `R1_laplacian_delight` → `R2_masked_complete` → `R3_full_pbr_2k` → `R4_video_sr_wrinkles` → `R5_cross_topo_glb`）。

## 快速运行命令

```bash
# 1. FaceTexBench-v2 PR 极速门禁（真 3D->2D->Pipeline->3D 往返，R0 vs R5 消融 + NEG-FT08/09）
just face-tex-bench-v2-fast --output-dir out/ftb_v2_fast --render-videos

# 2. FaceTexBench-v2 全量 28 例 CPU 回放（Track A 20 + Track B 8 + FaceJevCritic + 动画 HTML 报告）
just face-tex-bench-v2-replay --output-dir out/ftb_v2_replay

# 3. FaceTexBench-v2 Colab GPU 周度全模型消融 + H.264 扫光视频（强制 NEG-FT07 清理停机）
just face-tex-bench-v2-weekly

# 4. 兼容保留的 FaceTexBench-v1 快速/全量门禁
just face-tex-bench-fast
just face-tex-bench-replay --output-dir out/ftb_v1_replay
```

## 退出码契约

- `0`：全部 Hard Gate、`NEG-FT08` 隔离锁、`NEG-FT09` 肤色公平性护栏（极差 $\le 2.5$）与基线 Delta 门禁通过；
- `10`：参数、SPDX/SimHash64 或 `--commercial-only` 许可拦截（`NEG-FT01`）；
- `20`：资产清单或输入文件缺失 / SHA256 失配；
- `30`：GPU 推理侧车或 VLM 端点不可达（`NEG-FT02` Fail-Closed）；
- `40`：物理健康门禁（`NEG-FT04`）、Hard Gate、`NEG-FT09` 肤色公平性退化或基线退化拦截。

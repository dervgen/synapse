---
type: Guide
title: "FaceTexBench-v2 写实人脸 PBR 贴图双轨评测与二维消融操作指南"
description: "FaceTexBench-v2（SYN-RFC-0072 & PLAN-FACE-TEX-BENCH-V2）完整测试闭环、ubuntu24 实测 R0..R5 因果消融标定基线、Fitzpatrick I–VI 肤色公平性守卫（NEG-FT09）、FaceJevCritic 10 探针审校、360° 扫光/ARKit52 动画报告与 Google Colab GPU SOP。"
tags: [synapse, benchmark, testing, facial_texture, face_tex_bench, colab, ablation, vlm_critic, guide]
status: active
created_date: "2026-12-07"
last_revised: "2026-12-07"
stale_after: 2028-12-07T00:00:00Z
---
# FaceTexBench-v2 写实人脸 PBR 贴图双轨评测与二维消融操作指南

> 本指南沉淀了 [DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md](DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md) 与 [PLAN-FACE-TEX-BENCH-V2](archive/plans/PLAN-FACE-TEX-BENCH-V2.md) 全四阶段落地后的完整评测闭环、实测 `R0..R5` 消融基线以及开发者/Agent 操作 SOP。配套内置技能见 [synapse-face-tex-bench](../.agents/skills/synapse-face-tex-bench/SKILL.md)。

---

## 1. 评测体系全景

`FaceTexBench-v2` 填补了 `v1` UV 空间简化测试的 4 大断层，形成与 `ReconBench-v1` 同等级别的不可作弊评测闭环：

1. **双轨 28 例黄金清单 (`manifest_v2.json`, 100% SPDX 商用白名单 + 唯一 `SimHash64`)**：
   - **Track A（20 例有 3D 真值，`FT01–FT20`）**：从高精 3D 人头真值渲染隔离 2D 输入视图/视频，喂给完整 `FaceTexturePipeline`（Stage 1→5），再将重建的 10+1 通道 PBR 贴图重新挂回 3D 头模，在严格物理隔离的新视角（`rig_eval_novel_8v`，最小夹角 `23.0° >= 15°`，`NEG-FT08`）× 新光场（`Eval-Studio-3Point`、`Eval-Opposite-Hard`、`Eval-Overcast-HDRI`、`Eval-Rim-Backlight-SSS`）下重渲染评估。
   - **Track B（8 例无 UV 真值真实拍摄，`RB01–RB08`）**：`B1` 影棚双侧光配对直测 `light_flip_albedo_delta_e00`；`B2` 转头表情视频自动切分 $\ge 15^\circ$ 留出帧做 `Holdout-CV` 重渲染评估；`B3` 真实眼镜/刘海遮挡洁净度评估。
2. **二维消融引擎 (`recipes_v2.yaml`)**：支持 `Model Lane`（`cpu_classical` / `gpu_commercial` / `gpu_sota_research`）× `Stage Recipe`（`R0_raw_uv_bake` → `R1_laplacian_delight` → `R2_masked_complete` → `R3_full_pbr_2k` → `R4_video_sr_wrinkles` → `R5_cross_topo_glb`），共享 Stage 1–3 烘焙与 `UVTransferLUT` 缓存，自动计算相对 `R0` 的净增益 $\Delta$。
3. **`FaceJevCritic` 10 探针与 `NEG-FT09` 双护栏**：
   - 10 项人脸缺陷探针支持 Foundary `Qwen2.5-VL` HTTP 端点与离线确定性启发式物理信号回退；
   - `NEG-FT09` 强锁定：**VLM 满分 `1.0` 绝不可覆盖任何物理/换光硬门禁**，且 **Fitzpatrick `I–VI` 跨肤色组 `light_flip_albedo_delta_e00` 极差必须 `<= 2.5`**（该护栏在 Phase E2 落地首跑时直接捕获并修复了深肤色 `fitz_vi` 暗部亮度截断偏差，将 `FT04` 换光色差从 `6.58` 降至 `3.54`）。

---

## 2. `ubuntu24` 实测二维因果消融标定基线 (`F1` 四肤色真 3D 往返)

实跑命令：`scripts/run_face_tex_bench.py --version v2 --mode fast --resolution 64 --render-size 96 --stage-recipes R0_raw_uv_bake,R1_laplacian_delight,R3_full_pbr_2k,R5_cross_topo_glb --render-videos`：

| 消融阶段 (`cpu_classical`) | 综合分 (`ΔR0`) | 换光色差 $\Delta E_{00}$ ↓ (`ΔR0`) | 新光重渲染 SSIM ↑ (`ΔR0`) | 背面光 SSS ↑ (`ΔR0`) | 身份余弦 ↑ | 跨拓扑法线误差 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **`R0_raw_uv_bake`**（硬拼接原图） | `60.77` (`0.00`) | `19.91` (`0.00`) | `0.6265` (`0.00`) | `0.4086` (`0.00`) | `0.8506` | — |
| **`R1_laplacian_delight`**（+融合与去光） | `71.04` (`+10.27`) | **`3.55`** (`-16.36`, **-82.2%**) | `0.7007` (`+0.074`) | `0.4264` (`+0.018`) | `0.9594` | — |
| **`R3_full_pbr_2k`**（+遮挡补全与 10 通道 PBR） | `84.72` (`+23.95`) | **`2.49`** (`-17.42`, **-87.5%**) | **`0.8336`** (`+0.207`) | **`0.9585`** (`+0.550`) | **`0.9901`** | — |
| **`R5_cross_topo_glb`**（+皱纹/跨拓扑/16px Gutter） | **`84.27`** (`+23.50`) | **`2.54`** (`-17.37`, **-87.2%**) | **`0.8306`** (`+0.204`) | **`0.9578`** (`+0.549`) | **`0.9898`** | **`0.065°`** |

- **Fitzpatrick `I–VI` 肤色公平性实测 (`NEG-FT09`)**：`fitz_i = 2.81` · `fitz_iii = 1.54` · `fitz_iv = 2.28` · `fitz_vi = 3.54` → **最大最小极差 `2.00 <= 2.5` (`PASS`)**。

---

## 3. `ubuntu24` 单元测试与本地/CI 门禁命令

```bash
cd /root/work/workspaces/<user>/<task>/synapse
VENV=/root/venv-synapse/bin

# 静态门禁（0 错误）
"$VENV/ruff" check python/synapse/metrics/face_texture.py python/synapse/inspect/face_jev_critic.py \
  python/synapse/bench/face_tex_*.py scripts/*face_tex*.py tests/test_face_*.py
"$VENV/ruff" format --check python/synapse/metrics/face_texture.py python/synapse/inspect/face_jev_critic.py \
  python/synapse/bench/face_tex_*.py scripts/*face_tex*.py tests/test_face_*.py
"$VENV/mypy" --strict --follow-imports=silent python/synapse/metrics/face_texture.py \
  python/synapse/inspect/face_jev_critic.py python/synapse/bench/face_tex_*.py \
  scripts/*face_tex*.py tests/test_face_*.py
PYTHONPATH=python "$VENV/python" tools/import_dag_guard.py --check
"$VENV/python" scripts/check_doc_links.py

# 全量单测（v1 + v2 全部 52 项用例）
PYTHONPATH=python "$VENV/pytest" tests/test_face_tex_*.py tests/test_face_jev_*.py -n auto -q

# FaceTexBench-v2 快速门禁 & 富媒体 HTML/动画报告
just face-tex-bench-v2-fast --output-dir out/ftb_v2_fast --render-videos
just face-tex-bench-v2-replay --output-dir out/ftb_v2_replay
```

---

## 4. Google Colab GPU 周度多模型评测 SOP

1. 在 Colab L4 / A100 启动 `dervgen_serving` 加载 `gpu_commercial`（`MediaPipe + SegFormer + IC-Light + ControlNet-UV + OpenSkin PBR`）及可选 `gpu_sota_research` 权重。
2. 调度器入口（内置 `NEG-FT07` `finally` 删除 `/content/.rclone_drive.conf` 并强制 `colab stop` + `usage` 核验）：
   ```bash
   python3 scripts/run_face_tex_bench_nightly_gpu.py --version v2 --suite weekly-all --render-videos --json
   ```
3. 评测产物自动包含：零 CDN `report.html`、`scorecards_v2.json`、`ablation_deltas.json`、`face_jev_audit.json`、`fairness_neg_ft09.json` 与 `videos/*_{light_sweep_360,expr_turntable}.mp4`（无 `ffmpeg` 环境自动降级为内嵌 PNG 帧动画与拼接长条图）。

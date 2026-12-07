---
name: synapse-face-tex-bench
description: >-
  FaceTexBench-v2（SYN-RFC-0072 & PLAN-FACE-TEX-BENCH-V2）写实人脸 PBR 贴图重建双轨评测与二维消融实战指南。
  涵盖 Track A 20 例高精 3D 真值（3D→2D→FaceTexturePipeline→3D 隔离新视角×新光场重渲染，含 Eval-Rim-Backlight-SSS）、
  Track B 8 例真实拍摄 Holdout-CV (>=15°) 与双侧光配对、Model × R0..R5 二维消融矩阵、FaceJevCritic 10 项人脸缺陷探针、
  Fitzpatrick I–VI 肤色公平性护栏（NEG-FT09）、UV 误差热力图/4×微距切片/360° 扫光与 ARKit52 表情视频报告以及 Colab GPU SOP。
  在运行人脸贴图评测、排查去光照/深肤色偏差或维护 FaceTexBench 时使用。
---

# FaceTexBench-v2 写实人脸 PBR 贴图评测与消融技能 (`SYN-RFC-0072`)

> 本技能规范 **`FaceTexBench-v2`** 在 `ubuntu24`（CPU 全量单测、`fast` / `cpu-replay` 门禁）与 **Google Colab GPU（NVIDIA L4 / A100 / T4 High-RAM）** 上的全流程执行、二维消融归因与富媒体报告生成。架构设计见 [DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md](../../../docs/DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md)，详细操作指南见 [face-tex-bench-testing-guide.md](../../../docs/face-tex-bench-testing-guide.md)。

---

## 一、核心模块与资产地图

| 类别 | 路径 | 职责说明 |
| :--- | :--- | :--- |
| **3D→2D→3D 往返工厂** | `python/synapse/bench/face_tex_rig.py` | 4 套 Y-up 人脸相机阵（`rig_eval_novel_8v` 夹角 `23.0° >= 15°`）、4 输入 vs 4 评测隔离光场（含 `Eval-Rim-Backlight-SSS`）、`HeadGBuffer` 毫秒级多光源复用光栅器、`NEG-FT08` 物理隔离锁 |
| **二维消融与双轨引擎** | `python/synapse/bench/face_tex_ablation.py`<br>`benchmarks/face_tex_bench/recipes_v2.yaml`<br>`benchmarks/face_tex_bench/manifest_v2.json` | `R0_raw_uv_bake` → `R5_cross_topo_glb` 纵向消融（共享 Stage 1–3 Bake 缓存与 `UVTransferLUT` 缓存）、Track A 20 例 + Track B 8 例（`Holdout-CV >= 15°` + 双侧光配对）、`NEG-FT09` Fitzpatrick I–VI 肤色公平性守卫 |
| **双域指标与五支柱评分** | `python/synapse/metrics/face_texture.py` | UV 逐通道 GT 误差（可见/盲区 $\Delta E_{00}$、法线角度误差、Roughness MAE + 像素级误差图）、3D 重渲染 PSNR/SSIM/FLIP/LPIPS/ArcFace ID、SSS 背面光透光一致性、Fitzpatrick 极差计算 |
| **10 探针人脸 VLM 审校** | `python/synapse/inspect/face_jev_critic.py` | 10 项人脸缺陷探针（`baked_shadow_or_highlight`, `plastic_wax_skin`, `identity_drift`, `uv_seam_or_stretch`, `occluder_bleed`, `double_feature_ghosting`, `eye_catchlight_baked`, `neck_skin_mismatch`, `wrinkle_noise_artifact`, `ear_nostril_collapse`）；支持 `Qwen2.5-VL` HTTP 与离线确定性启发式传输；`merge_face_jev_with_hard_gates()` 强制 `NEG-FT09` 不可覆盖硬门禁 |
| **富媒体报告与视频引擎** | `python/synapse/bench/face_tex_report.py` | UV $\Delta E_{00}$ / 法线热力图（带可见区轮廓线）、4× 鼻翼毛孔/眼角微法线/虹膜切片、6 栏对比、`360° Light-Sweep` & `ARKit52` H.264 MP4（无 ffmpeg 时自动内嵌交互帧动画）与零 CDN HTML v2 仪表盘 |
| **统一执行器与 Colab 调度** | `scripts/run_face_tex_bench.py`<br>`scripts/run_face_tex_bench_nightly_gpu.py`<br>`scripts/build_face_tex_bench_dataset.py`<br>`scripts/fetch_face_tex_bench_assets.py` | `--version {v1,v2}` 统一 CLI、Track A 隔离数据集生成器、SPDX/SimHash64 审计器与 Colab 无状态调度器（`NEG-FT07` `try...finally` 强制清理停机） |

---

## 二、标准验证与执行流程

### 2.1 `ubuntu24` 静态门禁与全量单元测试（每次修改必跑）

```bash
cd /root/work/workspaces/<user>/<task>/synapse
VENV=/root/venv-synapse/bin

"$VENV/ruff" check python/synapse/metrics/face_texture.py python/synapse/inspect/face_jev_critic.py \
  python/synapse/bench/face_tex_*.py scripts/*face_tex*.py tests/test_face_*.py
"$VENV/ruff" format --check python/synapse/metrics/face_texture.py python/synapse/inspect/face_jev_critic.py \
  python/synapse/bench/face_tex_*.py scripts/*face_tex*.py tests/test_face_*.py
"$VENV/mypy" --strict --follow-imports=silent python/synapse/metrics/face_texture.py \
  python/synapse/inspect/face_jev_critic.py python/synapse/bench/face_tex_*.py \
  scripts/*face_tex*.py tests/test_face_*.py
PYTHONPATH=python "$VENV/python" tools/import_dag_guard.py --check
"$VENV/python" scripts/check_doc_links.py
PYTHONPATH=python "$VENV/pytest" tests/test_face_tex_*.py tests/test_face_jev_*.py -n auto -q
```

### 2.2 四档自动化调度命令

```bash
# 1. PR Fast Gate (F1 4 肤色真 3D 往返, R0 vs R5 消融 + NEG-FT08/09)
just face-tex-bench-v2-fast --output-dir out/ftb_v2_fast --render-videos

# 2. 每日全量 CPU Replay (Track A 20 + Track B 8 + FaceJevCritic + HTML v2)
just face-tex-bench-v2-replay --output-dir out/ftb_v2_replay

# 3. Colab GPU 周度多模型消融 + 360° Light-Sweep H.264 MP4
just face-tex-bench-v2-weekly
```

---

## 三、9 条防作弊红线与常见排障

1. **`NEG-FT01`**：`--commercial-only`（默认开启）严禁加载 `gpu_sota_research` / `flame_2023` 等非商模型或拓扑，触发退 `10`。
2. **`NEG-FT02`**：GPU 模型轨缺失 `serving_client` 必须 Fail-Closed 退 `30`，严禁静默回退 CPU。
3. **`NEG-FT03`**：盲区 UV 补全对高置信可见皮肤区域须保持 `visible_protect_delta_e00 <= 1.5`。
4. **`NEG-FT04`**：物理范围（反照率亮度 `[0.04, 0.85]`）、单位法线（误差 `<= 0.01`）与零 `NaN/Inf` 硬拦截（退 `40`）。
5. **`NEG-FT08`**：`rig_eval_novel_8v` 与任意输入相机最小夹角必须 `>= 15°`（实测 `23.0°`），光场名与目录 `views_input/` / `views_eval/` 严格隔离。
6. **`NEG-FT09`**：`FaceJevCritic` 满分 `1.0` 绝不可覆盖物理/换光硬门禁；Fitzpatrick `I–VI` 跨肤色组 `light_flip_albedo_delta_e00` 极差必须 `<= 2.5`（若深肤色 `fitz_vi` 指标异常升高，优先检查 Stage 3/4 暗部亮度截断阈值是否误杀深肤色暗面）。
7. **`NEG-FT07`**：Colab GPU 评测结束务必在 `finally` 中删除 `/content/.rclone_drive.conf` 并执行 `colab --auth=adc stop` + `usage` 核验 `Active assignments: 0`。

---
type: Reference
title: "SYN-RFC-0076 详细规约：核心技术规约与 13 原子 PR 追踪矩阵"
description: "SYN-RFC-0076 (EvalExpand-v1) §4 与 §9 完整规约与追踪表（自 38.7 KB 主 RFC 无损拆出）。"
tags: [synapse, rfc, reference, spec]
status: active
last_revised: "2026-12-19"
stale_after: "2027-06-19T00:00:00Z"
---
# SYN-RFC-0076 详细规约：核心技术规约与 13 原子 PR 追踪矩阵

> **主规范回链**: [SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md](SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md)（本文件自原超 30 KB RFC 无损拆出，保留全部参数矩阵与细表。）

## §4 核心技术规约

> 全部数据结构、精确数学公式、纯 stdlib PNG/棋盘格算法、侧清单路径与防作弊代码契约详见 Layer-B **[DESIGN_EVAL_CAPABILITY_EXPANSION.md](DESIGN_EVAL_CAPABILITY_EXPANSION.md)**。

### §4.1 `Synapse-Bench` 4 轨道 `14/14` 全指标修复 (`PR-EV01`)

1. **真根因修复**：保留已完备实现全部 5 项的 [`_bench_bundle_metrics.py`](../python/synapse/pipeline/_bench_bundle_metrics.py) 与 `_bench_bundle_eval.py`（`<= 550 LOC`）；通过新增 `python/synapse/bench/_four_track_probes.py` 在 [`run_4track_baseline.py`](../scripts/run_4track_baseline.py) 中补齐 Track-1 `uv_stretch`、Track-2/3 运动学与体积稳定性（`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct`）及 Track-4 `depth_rmse_m`（Mock 参照显式标 `probe_mode="synthetic_self_probe"` / `"monocular_photometric_probe"` 且注入真实退化扰动，严禁抄写 GT；真实模型走逆渲染/深度/动捕反演通道）。
2. **默认严格全覆盖 (`NEG-EV02`)**：[`run_4track_baseline.py`](../scripts/run_4track_baseline.py) 默认开启 `--strict-coverage`（透传 `compare_runs(..., strict_coverage=True)`），缺失任意 14 项之一立即以 `QualityGateError (ExitCode 40)` 失败；仅在显式传入 `--allow-partial` 时允许输出不完整榜单。

### §4.2 Tier-1 跨模态精细评测指标包（10 项新增指标 · `PR-EV02`）

按领域拆分为 `metrics/face_detail_4k.py`（4 项）、`metrics/couture_optics.py`（2 项）、`metrics/dynamic_4d.py`（4 项），纯 NumPy 零重依赖实现，登记方向至 [`metrics/profiles.py`](../python/synapse/metrics/profiles.py) `_METRIC_DIRECTIONS`，并在独立专域字典 `FACE_GEN_4K_THRESHOLDS` / `COUTURE_OPTICS_THRESHOLDS` / `DYNAMIC_4D_THRESHOLDS` 固化门禁（**不污染基础 `TRACK_B_VIDEO` / `TRACK_A_ASSET` / `RSI_PROMOTION` 必填键集合**，确保 `evaluate_bundle(strict_coverage=True)` 与 [`test_profiles_doc_sync.py`](../tests/test_profiles_doc_sync.py) 100% 绿灯）：

| 分组（独立 Tier-1 模块） | 指标 ID | 方向 | 专域默认阈值 | 核心物理/数学语义（详式见 [DESIGN §3](DESIGN_EVAL_CAPABILITY_EXPANSION.md#3-tier-1-十项精细评测指标数学规约与专域门禁-pr-ev02)） |
|---|---|---:|---|---|
| **人脸 4K 细节 (`face_detail_4k.py`)** | `identity_drift_core_vs_blind` | $\downarrow$ | `<= 0.15` | 五官核心区与盲区 Sobel 梯度余弦失配 + 归一化 $\Delta E_{00}$ 复合漂移，专防生图“换脸” |
| **人脸 4K 细节 (`face_detail_4k.py`)** | `hf_micro_detail_snr` | $\uparrow$ | `>= 6.0 dB` | 2D Hann-FFT 皮肤毛孔带通 $[4, 24]\text{ cyc/cm}$ 相对高频噪声底信噪比（dB） |
| **人脸 4K 细节 (`face_detail_4k.py`)** | `albedo_hf_leak_ratio` | $\downarrow$ | `<= 0.20` | 高频残差注入后 Albedo 与 Micro-Normal 高通能量增量比，拦截“毛孔阴影误烤进漫反射” |
| **人脸 4K 细节 (`face_detail_4k.py`)** | `uv_seam_sss_chromatic_err` | $\downarrow$ | `<= 2.5` | 皮肤三通道高斯 SSS 卷积核下跨 UV 接缝 4px 环带 $\Delta E_{00}$ P95 误差 |
| **高定光学 (`couture_optics.py`)** | `transmission_dispersion_energy_err` | $\downarrow$ | `<= 0.18` | Fresnel 反射+透射总通量与 R-B 通道色散梯度偏差（拦截“水晶/欧根纱烤成恒灰漫反射”） |
| **高定光学 (`couture_optics.py`)** | `anisotropy_direction_consistency` | $\uparrow$ | `>= 0.85` | 双倍角复数场 $(\cos 2\theta, \sin 2\theta)$ 4 邻域方向连续性均值 $\in [0, 1]$ |
| **4D 动态耦合 (`dynamic_4d.py`)** | `dynamic_cloth_penetration_mm` | $\downarrow$ | `<= 2.0 mm` | 开放壳服饰网格穿入人体代理 SDF 深度 `P95`（mm） |
| **4D 动态耦合 (`dynamic_4d.py`)** | `hair_temporal_flicker_score` | $\downarrow$ | `<= 0.06` | 发丝/发片区域二阶时间差分相对一阶运动的归一化闪烁能量 |
| **4D 动态耦合 (`dynamic_4d.py`)** | `multi_subject_clearance_err_mm` | $\downarrow$ | `<= 5.0 mm` | 多主体或手部-道具交互最小净空与期望接触距离平均误差（mm） |
| **4D 动态耦合 (`dynamic_4d.py`)** | `viseme_jaw_consistency` | $\uparrow$ | `>= 0.75` | `15-Viseme` 开口音素激活轨与下颌角/唇裂距时序 Pearson 相关系数 |

### §4.3 四大自动化与 Web 协同评估数据工厂（不可变主清单 + 增量侧清单）

1. **可控缺陷注入数据工厂 (`synapse.bench.defect_synth` · `PR-EV03`)**：
   - 复用 Tier-2 [`recon/geometry/defects.py`](../python/synapse/recon/geometry/defects.py) 自动标注 `DefectAnnotation3D`，覆盖 4 大缺陷域 × 3 档严格单调严重度（`mild < medium < severe`）；
   - 记录 `parent_task_id` 并登记至独立锁域 `"defect-synth-v1"`（不自杀父 GT，但反向拦截任何训练集与缺陷副本碰撞 `dist < 6`）。
2. **双渲染器重渲视频与商用侧清单补齐 (`PR-EV04A` & `PR-EV04B`)**：
   - `PR-EV04A`：补全 `ReconBench` `24/24` `60f` 环绕视频并回填 [`benchmarks/recon_bench/manifest_v1.json`](../benchmarks/recon_bench/manifest_v1.json) `orbit_video_sha256`；在 `benchmarks/recon_bench/domains/*_suite_ext_v1.json` 扩充四品类商用夹具（保持原 `8` 资产 `*_suite_v1.json` 兼容）；
   - `PR-EV04B`：新增 `CC0`/`Apache-2.0` 全商用 `MotionBench` 侧清单 `benchmarks/motion_bench/manifest_commercial_v1.json` 并补齐 `video_sha256`（保持原 22 片段 `manifest_v1.json` 与 `test_m89_01` 兼容）。
3. **`GNM-v3` (`Apache-2.0`) 全商用人脸扩增工厂 (`Track A-Plus` · `PR-EV05`)**：
   - 基于 `Apache-2.0` `Google GNM-v3` 与 `CC0` `MPFB2` 由 `caelum-core` + `fulgur` 生成 **24 例全商用 `Track A-Plus`**，写入独立侧清单 `benchmarks/face_tex_bench/manifest_track_a_plus_v1.json`（锁域 `"face-tex-track-a-plus-v1"`，强保 `views_eval/` 夹角 `>= 20° > 15°`，原 28 例 `manifest_v2.json` 零破坏）。
4. **混合生成式压力集与 Nano Banana 3 Web 协同入库 (`PR-EV06A` & `PR-EV06B`)**：
   - **Web 入库体检 (`PR-EV06A`)**：先将 `data/benchmarks_staging/` 与 `outputs/` 写入 [`.gitignore`](../.gitignore)；提供纯 stdlib PNG 解码、分辨率门禁（`2K >= 1536` / `4K >= 3072`）、零误报假 Alpha 棋盘格检测、纯 NumPy 2D 感知 `SimHash64`（`hash_space="image_perceptual_2d"`, `dist < 6` 退码 `60`）；强制 `is_synthetic_web=True`、`eval_allowed=True`、`training_allowed=False` 并在 [`_license_guard.py`](../python/synapse/models/spdx.py) 无条件阻断 `ai_generated_web` / `nano_banana_3_web` 流入任何训练集；
   - **API 压力生成器 (`PR-EV06B`)**：读取 [`google_flow_prompts.yaml`](../benchmarks/motion_bench/google_flow_prompts.yaml) 经 `ProviderRouter` 调用已注册商用模型（`wan4_open` / `wan21` + `flux`），产出 `benchmarks/motion_bench/manifest_probes_v1.json`（$T=4k+1$、`Holdout-CV >= 15°`、`is_synthetic_probe=True`）。

### §4.4 四套盲区端到端评测器与基线锚定 (`PR-EV07` ~ `PR-EV10`)

1. **`Couture S1→S6 E2E` 与 `HairGroom` 曲线协议 (`PR-EV07`)**：新建 Tier-3 `bench/couture_e2e_bench.py` 与 `scripts/run_couture_e2e_bench.py`；修复 [`recon/domains/orchestrator.py`](../python/synapse/recon/domains/orchestrator.py) 对 `hairstep` / 发丝曲线端点的路由与 `StrandCurveBundle` 反序列化，并强制 `commercial_only=True` 拦截 `hairstep_strand_v1`。
2. **`GenTex-Bench` & `Jev` NB3 成对人脸桥接 (`PR-EV08A`)**：新建独立 `bench/gen_tex_bench.py` + `benchmarks/face_tex_bench/gentex_recipes_v1.yaml` 实现 `R6a/R6b/R6c` 三路消融（保持 1,989L `face_tex_ablation.py` 改动 `<= 30` 行）；新增 `build_face_jev_eval_bundle_from_web_samples()` 成对注入 `(clean_ref=0, defect=1)` 经 `FaceJevCritic` 评分（杜绝 `compute_binary_auroc` 单类崩溃并强制 `NEG-EV01` 非同族评委校验）。
3. **`Dynamic4D-Bench` (`PR-EV08B`)**：新建 `bench/dynamic_4d_bench.py` + `scripts/run_dynamic_4d_bench.py` 耦合人体动作 + 服饰开放壳 + `GNM-v3` 15-Viseme/皱纹 + 毛发并验证 `fulgur` vs `caelum-core` 双渲染器一致度。
4. **`RSI-Flywheel-Eval`、`NEG-EV` 门禁合流与真卡基线封板 (`PR-EV09` & `PR-EV10`)**：顶层脚本 `scripts/run_rsi_flywheel_eval.py` 串联完整自演进闭环；`PR-EV09` 固化 `NEG-EV01..05` 负向集与 `justfile` 快捷命令；`PR-EV10` 在 Colab L4/A100 + `win-dev` + `ubuntu24` 固化全套真实非 Mock 基线 JSON 并锁步更新 [`test_m90_anticheat_gates.py`](../tests/test_m90_anticheat_gates.py)。

---


---

## §9 实施追踪矩阵 (`Tracking Matrix · 13 Atomic PRs`)

| 里程碑 / PR | Wave | 状态 | 关联 PR | 关联计划章节 | 备注 |
|---|:---:|:---:|---|---|---|
| `PR-EV01`: 4 轨道 `14/14` 真根因探针与严格覆盖 | E1 | ✅ 已合入 | `#471` | [PLAN PR-EV01](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev01) | `_four_track_probes.py` + `run_4track_baseline.py` (`coverage=1.0`) |
| `PR-EV02`: Tier-1 10 项精细指标（3 模块）与专域阈值 | E1 | ✅ 已合入 | `#472` | [PLAN PR-EV02](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev02) | 不污染基础 4 档，对齐 `test_profiles_doc_sync.py` |
| `PR-EV03`: Tier-1 双空间 `DecontamLock` + `defect_synth` | E1 | ✅ 已合入 | `#473` | [PLAN PR-EV03](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev03) | 消 `bench↔training` 环；复用 `recon/geometry/defects.py` |
| `PR-EV06A`: `NB3` Web 入库体检 + `.gitignore` + ToS 守卫 (`=PR-NB01`) | E1 | ✅ 已合入 | `#474` | [PLAN PR-EV06A](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev06a) | 纯 stdlib PNG/零误报棋盘格/2D `SimHash64` (`dist < 6`) |
| `PR-EV04A`: `ReconBench` 24×60f 视频 + `Domain` 商用扩展侧清单 | E2 | ✅ 已合入 | `#475` | [PLAN PR-EV04A](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev04a) | 清零 `24/24` 空哈希，保持 `*_suite_v1.json` 兼容 |
| `PR-EV04B`: `MotionBench` `CC0/Apache-2.0` 商用侧清单与视频哈希 | E2 | ✅ 已合入 | `#476` | [PLAN PR-EV04B](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev04b) | 保持原 22 片段 `manifest_v1.json` 兼容 + `--extra-manifest` |
| `PR-EV05`: `GNM-v3` `Track A-Plus` 24 例商用人脸侧清单 | E2 | ✅ 已合入 | `#477` | [PLAN PR-EV05](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev05) | `manifest_track_a_plus_v1.json` (`Holdout >= 20°`) |
| `PR-EV06B`: API 压力探针生成器 (`G01–G04` + 光照对) | E2 | ✅ 已合入 | `#478` | [PLAN PR-EV06B](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev06b) | 经 `ProviderRouter` 路由 `wan4_open`/`flux`，产出 `manifest_probes_v1.json` |
| `PR-EV07`: Tier-3 `Couture S1→S6 E2E` & `HairGroom` 曲线协议 | E3 | ✅ 已合入 | `#479` | [PLAN PR-EV07](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev07) | 修复 `orchestrator.py` 发丝路由，零 DAG 违规 |
| `PR-EV08A`: `GenTex-Bench` (`R6a/b/c`) & `Jev` NB3 成对人脸桥接 | E3 | ✅ 已合入 | `#480` | [PLAN PR-EV08A](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev08a) | 独立 `gen_tex_bench.py`；防 `compute_binary_auroc` 单类崩溃 |
| `PR-EV08B`: `Dynamic4D-Bench` 多子系统 4D 联合耦合评测器 | E3 | ✅ 已合入 | `#481` | [PLAN PR-EV08B](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev08b) | 人体 + 服饰 + GNM 皱纹 + 毛发双渲染器一致度 |
| `PR-EV09`: `RSI-Flywheel-Eval` + `MODEL_FAMILY_MAP`/`NEG-EV` + `justfile` | E3 | ✅ 已合入 | `#482` | [PLAN PR-EV09](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev09) | 防作弊全矩阵与统一 `--json` 快捷入口 |
| `PR-EV10`: 多机实卡标定、缺失基线固化与锁步更新 (`=PR-NB04`) | E4 | 🟡 Pilot Sealed | `#489` / 待 `PR-M94-06` | [PLAN PR-EV10](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev10) | 先导 L4 已合入；`Tier-G` 真实多卡/双渲染器终验并入 `PR-M94-06` |


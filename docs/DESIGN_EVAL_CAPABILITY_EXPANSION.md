---
type: Design
design_id: "SYN-0076-EVALEXPAND"
title: "DESIGN: Synapse EvalExpand-v1 全链路评估能力扩展、Nano Banana 3 协同造数、可控缺陷注入与 4D/RSI 闭环详细工程设计"
description: "承接 SYN-RFC-0076 (v1.1) 与 REVIEW-PR469 全部 18 项源码审计决议，定义 EvalExpand-v1 的完整工程架构：全作用域 5-Tier DAG（含 Tier-1 models/decontam.py 下沉消环）、4 轨道 14/14 真根因探针补齐、10 项纯 NumPy Tier-1 精细指标数学规约与专域门禁、纯 stdlib PNG/假 Alpha 棋盘格与双空间 SimHash64 (dist < 6)、四大自动化/Web 协同数据工厂、四大盲区 E2E 评测器、MODEL_FAMILY_MAP 防同源评委及 G-EV01..08 验收门禁。"
tags: [synapse, design, rfc0076, evaluation, benchmark, dataset, metrics, nano_banana_3, defect_synth, gentex_bench, dynamic_4d, rsi_flywheel, anticheat]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: "2028-12-09T00:00:00Z"
related_repos: [synapse]
sources:
  - resource: "SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md"
    title: "SYN-RFC-0076 (v1.1): EvalExpand-v1 全链路评估扩展与协同评测规范"
  - resource: "REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md"
    title: "REVIEW-PR469: PR #469 深度拆解、源码核验与架构改进评审"
  - resource: "PLAN-EVAL-CAPABILITY-EXPANSION.md"
    title: "PLAN-EVAL-CAPABILITY-EXPANSION (v2.0): 4-Wave 13-PR 原子实施计划"
  - resource: "guide-nano-banana3-web-eval-data-and-plan.md"
    title: "Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划"
---
# DESIGN-SYN-0076-EVALEXPAND: 全链路评估能力扩展详细工程设计

- **所属架构规约 (Layer A)**: [SYN-RFC-0076 (`v1.1`)](SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md)
- **前序评审依据**: [REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md](archive/audits/REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md)（吸收全部 18 项源码审计决议 `RV-469-01 ~ RV-469-18`）
- **落地实施计划 (Layer C)**: [PLAN-EVAL-CAPABILITY-EXPANSION.md (`v2.0` · 4 Waves · 13 张原子 PR)](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md)
- **治理边界**: 严格遵守 `all-overview/rfcs/GOVERNANCE.md §10` **Tier Q1 单仓隔离红线**——全部代码与脚本 100% 收敛于 `synapse` 仓库（零修改 `aether` / `fulgur` / `caelum-core` / `foundary`）；严守 `R-PY-01` 核心依赖 `[numpy, pydantic]`。

---

## §0 现状对齐看板 (`As-Built vs RFC Target & Active PLAN`)

> 严格遵循 `GOVERNANCE.md §9.3` 现状↔理想对齐铁律，以下状态基于 `main @ 75b88c3`（Wave E1–E3 全部 12 PR 已合入）及 **Colab NVIDIA L4 (`22GB`)** 实卡先导标定证据（`PR-EV10` Pilot Seal：真实 `Wan2.1-T2V-1.3B` BF16 4 场景 + 真实 `DINOv2`/`LPIPS`/`R3D-18 FVD` 达 `coverage_ratio=1.0`, `missing_metrics=[]`, `fvd_is_proxy=False`；`run_gpu_smoke --strict-real` 峰值 `17.63 GB` / `84.89s` PASS，`fgpp_scene_id=synthetic_fallback`；其余 5 套子基线诚实标定为 `cpu_deterministic_fixture`/`cpu_analytic_replay`；`win-dev` 物理 GPU 跨渲染器实机抽样与 50 场景训练后 ControlNeXt 跑批待补）。

| 子系统 / 能力维度 | 当前真实状态 (`As-Built @ PR-EV10`) | 真实文件映射 | 落地 PR 与实测证据 |
|---|:---:|---|---|
| **4-Track `14/14` 指标覆盖** | ✅ `14/14` (`1.0000`) | [`_four_track_probes.py`](../python/synapse/bench/_four_track_probes.py) · [`run_4track_baseline.py`](../scripts/run_4track_baseline.py) · [`leaderboard.json`](../data/baselines/synapse_bench_4track/leaderboard.json) | **`PR-EV01` (`#471`)** + **`PR-EV10`**：默认 `--strict-coverage` (Exit 40)，实卡 `wan21_1_3b_l4_suite` 达 `14/14` (`fvd_is_proxy=False`) |
| **Tier-1 精细指标与专域门禁** | ✅ 10 项指标已落地 | [`metrics/face_detail_4k.py`](../python/synapse/metrics/face_detail_4k.py) · [`metrics/couture_optics.py`](../python/synapse/metrics/couture_optics.py) · [`metrics/dynamic_4d.py`](../python/synapse/metrics/dynamic_4d.py) · [`metrics/profiles.py`](../python/synapse/metrics/profiles.py) | **`PR-EV02` (`#472`)**：纯 NumPy 10 项指标与独立专域阈值常量，零污染基础 4 档 |
| **双空间 `SimHash64` 与可控缺陷工厂** | ✅ 76 条锁 + 4 域 × 3 档 | [`models/decontam.py`](../python/synapse/models/decontam.py)（Tier 1）· [`bench/defect_synth.py`](../python/synapse/bench/defect_synth.py)（Tier 3）· [`verify_decontam_lock.py`](../scripts/verify_decontam_lock.py) | **`PR-EV03` (`#474`)**：下沉 Tier-1 消环，`import_dag_guard --check` 0 越层/0 环 |
| **Nano Banana 3 Web 入库与 ToS 防护** | ✅ 纯 stdlib + 反蒸馏守卫 | [`.gitignore`](../.gitignore) · [`bench/web_data_ingest.py`](../python/synapse/bench/web_data_ingest.py) · [`ingest_web_eval_assets.py`](../scripts/ingest_web_eval_assets.py) · [`_license_guard.py`](../python/synapse/training/_license_guard.py) | **`PR-EV06A` (`#475`)**：零误报假棋盘格检测、2D `SimHash64` (`dist < 6` Exit 60)、无条件拦截 `ai_generated_web` 训练 (Exit 10) |
| **ReconBench / Domain / Motion 数据补齐** | ✅ `24/24` 视频 + 8 商用动捕 | [`benchmarks/recon_bench/manifest_v1.json`](../benchmarks/recon_bench/manifest_v1.json) · [`benchmarks/motion_bench/manifest_commercial_v1.json`](../benchmarks/motion_bench/manifest_commercial_v1.json) | **`PR-EV04A` (`#477`)** & **`PR-EV04B` (`#476`)**：`24/24` 60f 环绕视频哈希、4 品类商用侧清单、8 条零 Mixamo 商用动捕 |
| **`GNM-v3` `Track A-Plus` 商用人脸工厂** | ✅ 24 例全商用均衡 | [`benchmarks/face_tex_bench/manifest_track_a_plus_v1.json`](../benchmarks/face_tex_bench/manifest_track_a_plus_v1.json) · [`decontam_simhash.lock.json`](../data/manifests/decontam_simhash.lock.json) | **`PR-EV05` (`#478`)**：Fitzpatrick I–VI 各 4 例、`min_view_separation_deg=23.0°`、76 条锁全绿 |
| **API 压力集生成器 (`G01–G04` + 光照对)** | ✅ 离线/在线双模落地 | [`scripts/generate_eval_probes.py`](../scripts/generate_eval_probes.py) · [`benchmarks/motion_bench/manifest_probes_v1.json`](../benchmarks/motion_bench/manifest_probes_v1.json) | **`PR-EV06B` (`#479`)**：强校验 $T=4k+1$、`Holdout >= 15°`、缺失端点退码 `30` |
| **Couture S1→S6 E2E & HairGroom 接线** | ✅ S1–S6 全链 + 曲线协议修复 | [`bench/couture_e2e_bench.py`](../python/synapse/bench/couture_e2e_bench.py) · [`scripts/run_couture_e2e_bench.py`](../scripts/run_couture_e2e_bench.py) · [`recon/domains/orchestrator.py`](../python/synapse/recon/domains/orchestrator.py) | **`PR-EV07` (`#480`)**：修复 `hairstep` 路由与 `StrandCurveBundle` 反序列化，商用阻断 Exit 10 |
| **`GenTex-Bench` & `Jev` NB3 负例桥接** | ✅ `R6a/R6b/R6c` + 成对桥接 | [`benchmarks/face_tex_bench/gentex_recipes_v1.yaml`](../benchmarks/face_tex_bench/gentex_recipes_v1.yaml) · [`bench/gen_tex_bench.py`](../python/synapse/bench/gen_tex_bench.py) · [`bench/jev_eval_bench.py`](../python/synapse/bench/jev_eval_bench.py) | **`PR-EV08A` (`#481`)**：成对 `(clean=0, defect=1)` 桥接 + `NEG-EV01` 同族 VLM 阻断 Exit 40 |
| **`Dynamic4D-Bench` 联合耦合套件** | ✅ 33f 耦合评测与基线封板 | [`bench/dynamic_4d_bench.py`](../python/synapse/bench/dynamic_4d_bench.py) · [`scripts/run_dynamic_4d_bench.py`](../scripts/run_dynamic_4d_bench.py) · [`benchmarks/dynamic_4d_bench/baseline_v1.json`](../benchmarks/dynamic_4d_bench/baseline_v1.json) | **`PR-EV08B` (`#482`)** + **`PR-EV10`**：人体+服饰+表情+毛发联合评测与 `NEG-HM01` 继承 |
| **`RSI-Flywheel-Eval`、`NEG-EV` 与 `justfile`** | ✅ 闭环编排 + 全量负向门禁 | [`scripts/run_rsi_flywheel_eval.py`](../scripts/run_rsi_flywheel_eval.py) · [`tests/test_eval_expand_anticheat_gates.py`](../tests/test_eval_expand_anticheat_gates.py) · [`justfile`](../justfile) | **`PR-EV09` (`#484`)**：`NEG-EV01..05` & `NEG-WEB01..05` 全绿，新增 5 条统一 `--json` `just` 入口 |
| **多机实卡标定与缺失基线固化** | ✅ 6 套基线 + L4 实卡榜封板 | [`benchmarks/couture_bench/baseline_v1.json`](../benchmarks/couture_bench/baseline_v1.json) · [`benchmarks/jev_eval_bench/baseline_v1.json`](../benchmarks/jev_eval_bench/baseline_v1.json) · [`benchmarks/jev_eval_bench/baseline_face_v1.json`](../benchmarks/jev_eval_bench/baseline_face_v1.json) · [`benchmarks/face_tex_bench/baseline_v2.json`](../benchmarks/face_tex_bench/baseline_v2.json) · [`benchmarks/motion_bench/baseline_v1.json`](../benchmarks/motion_bench/baseline_v1.json) · [`benchmarks/dynamic_4d_bench/baseline_v1.json`](../benchmarks/dynamic_4d_bench/baseline_v1.json) · [`leaderboard.json`](../data/baselines/synapse_bench_4track/leaderboard.json) | **`PR-EV10` (`=PR-NB04`)**：Colab NVIDIA L4 (`Wan2.1-T2V-1.3B` BF16 + `DINOv2`/`LPIPS`/`R3D-18`) 固化 6 套基线 JSON 与 `4track.v2` 实卡榜，锁步更新 `test_m90_anticheat_gates.py` |

---

## §1 全作用域 5-Tier Import DAG 架构边界（根治 `RV-469-02`）

[`tools/import_dag_guard.py:608-610`](../tools/import_dag_guard.py#L608-L610) 对 `python/synapse/` 内**所有作用域（模块顶层 + 函数/方法局部懒导入）**执行两项零豁免硬检查：
1. `tier[src] >= tier[dst]`（严禁任何跨层向上导入，含懒导入）；
2. 全图零强连通分量循环（Tarjan SCC 全为单节点），且主干已存在边 **`training → bench`**、**`rsi → bench`**、**`rl → training`**、**`rl → rsi`**、**`morph → bench`**。

因此本设计强制三条拓扑铁律：
- **铁律 1（Tier-1 下沉消环）**：将 `DecontamLock` / `DecontamLockEntry` / `hamming_distance_hex64` / `compute_image_simhash64` / `MODEL_FAMILY_MAP` / `assert_no_same_family_judge` / `WEB_ANTI_DISTILLATION_PROVENANCE` 下沉至 **Tier 1 `python/synapse/models/decontam.py`**（零依赖 `training`/`bench`/`recon`），使 `synapse.bench`（T3）与 `synapse.training`/`rl`/`rsi`（T3）共同单向依赖 Tier 1，**彻底杜绝 `bench ↔ training` 与 `bench ↔ rsi` 环**。
- **铁律 2（`bench` 禁入同层兄弟包）**：`python/synapse/bench/*` 严禁以任何形式（含函数内懒导入）导入 `synapse.training`、`synapse.rsi`、`synapse.rl`、`synapse.morph`；跨 `bench + rl + rsi` 的飞轮编排收口在顶层脚本 `scripts/run_rsi_flywheel_eval.py`。
- **铁律 3（Tier 2 `couture` 严禁导入 Tier 3 `bench`）**：纯数组高定光学指标置于 Tier 1 `python/synapse/metrics/couture_optics.py`（供 Tier 2 `couture/bench.py` 与 Tier 3 `bench/couture_e2e_bench.py` 共享）；S1→S6 端到端评估器统一落位 Tier 3 `python/synapse/bench/couture_e2e_bench.py`（彻底废除 Web 手册旧文中的 `couture/e2e_eval.py`）。

```mermaid
flowchart TB
    subgraph T0["Tier 0 — Foundation"]
        ERR["synapse.errors\nContractValidationError(10) / AssetNotFoundError(20)\nBackendUnavailableError(30) / QualityGateError(40) / RewardHackingError(60)"]
        RC["synapse.render_core & bridge.aether_bridge"]
    end

    subgraph T1["Tier 1 — Shared Services (零 recon/couture/bench/training 导入)"]
        DEC["synapse.models.decontam (NEW)\nDecontamLock(geometry_3d | image_perceptual_2d)\nhamming_distance_hex64 (dist < 6) / compute_image_simhash64\nMODEL_FAMILY_MAP / assert_no_same_family_judge"]
        M4K["synapse.metrics.face_detail_4k (NEW)\n4 项人脸 4K 细节与身份防漂移指标"]
        MCO["synapse.metrics.couture_optics (NEW)\n2 项高定折射色散与各向异性指标"]
        M4D["synapse.metrics.dynamic_4d (NEW)\n4 项 4D 穿模/发丝闪烁/净空/口型指标"]
        MPR["synapse.metrics.profiles\n_METRIC_DIRECTIONS + 专域阈值表 (不污染基础 4 档)"]
        ROUT["synapse.orchestration.provider_router"]
    end

    subgraph T2["Tier 2 — Domain Algorithms"]
        DEF["recon.geometry.defects\nextract_defect_face_mask"]
        DOM["recon.domains (hair_groom + orchestrator 曲线协议)"]
        COU["couture.bench & couture.synth"]
        JEV_C["inspect.face_jev_critic & geometry_gate"]
    end

    subgraph T3["Tier 3 — Evaluation & Training (单向依赖: training/rsi/rl -> bench, 严禁反向!)"]
        B_P["bench._four_track_probes (NEW)"]
        B_D["bench.defect_synth (NEW)"]
        B_W["bench.web_data_ingest (NEW)"]
        B_C["bench.couture_e2e_bench (NEW)"]
        B_G["bench.gen_tex_bench (NEW) + jev_eval_bench 桥接"]
        B_4D["bench.dynamic_4d_bench (NEW)"]
        TRG["training._license_guard & quad_corpus_ingestor\n(re-export DecontamLock + 拦截 ai_generated_web)"]
        RL["rl.orchestrator & rsi.promotion_gate"]
    end

    subgraph T4["Tier 4 & Scripts — Top-Level Orchestrators"]
        SC["scripts/run_4track_baseline.py\nscripts/ingest_web_eval_assets.py\nscripts/generate_eval_probes.py\nscripts/run_couture_e2e_bench.py\nscripts/run_gentex_bench.py\nscripts/run_dynamic_4d_bench.py\nscripts/run_rsi_flywheel_eval.py"]
    end

    ERR --> DEC & M4K & MCO & M4D & MPR
    MCO --> COU & B_C
    M4K --> B_G
    M4D --> B_4D
    DEC --> B_D & B_W & B_G & TRG
    DEF --> B_D
    DOM --> B_C & B_4D
    COU --> B_C
    JEV_C --> B_G
    ROUT --> B_G & SC
    B_P & B_D & B_W & B_C & B_G & B_4D & TRG & RL --> SC
```

---

## §2 `Synapse-Bench` 4 轨道 `14/14` 真根因修复设计（`PR-EV01` · 根治 `RV-469-01`）

### 2.1 根因定位

经实核，[`_bench_bundle_metrics.py`](../python/synapse/pipeline/_bench_bundle_metrics.py) 与 [`_bench_bundle_eval.py`](../python/synapse/pipeline/_bench_bundle_eval.py) 已具备全部 5 项缺失指标的计算逻辑，且 `_bench_bundle_eval.py` 受 [`test_td04_module_splits.py:126`](../tests/test_td04_module_splits.py#L126) `<= 550 LOC` 硬帽约束。`leaderboard.json` 中 `coverage_ratio = 0.642857`（`9/14`）的实际缺失链路位于 [`scripts/run_4track_baseline.py`](../scripts/run_4track_baseline.py)：
1. **Track 1 (`uv_stretch`)**：`_evaluate_track1_geometry()`（`L114-154`）仅计算 `chamfer_mm`、`f_score_1mm`、`is_watertight`，未为测试基元生成规范球面/盒式 UV 并调用 `compute_uv_area_distortion_ratio()`；
2. **Track 2 (`foot_sliding_cm`) & Track 3 (`bone_length_drift_pct`, `volume_breathing_pct`)**：`MockVideoAdapter` 与纯 RGB 视频适配器返回 `VideoResult` 仅含 `frames_srgb_u8`（无 `skeleton`/`meshes_per_frame`）；
3. **Track 4 (`depth_rmse_m`)**：`VideoResult.depth` 默认为 `None`，`ScenarioRunReport.to_dict()`（`bench_runner.py:112-113`）输出 `"N/A (not_produced)"`；
4. **门禁默认松弛**：`run_4track_baseline.py:443-446` 调用 `compare_runs()` 未透传 `strict_coverage`。

### 2.2 反作弊双轨补齐协议 (`python/synapse/bench/_four_track_probes.py`)

为严守 `NEG-EV01` 与 `R-GOV-03`（绝不抄写 GT 作为预测值假绿），新增轻量模块 `python/synapse/bench/_four_track_probes.py`（Tier 3，约 `220 LOC`），按适配器真假严格分轨：

1. **Track-1 补齐 `uv_stretch`**：
   - 在 `evaluate_track1_geometry_probe(perturbation_m, seed)` 中为 `("cube", "sphere", "torus")` 构建确定性球面/柱面参数化 UV（避免极点退化），对扰动网格同时施加 `perturbation_m` 顶点位移后调用 [`compute_uv_area_distortion_ratio()`](../python/synapse/metrics/roundtrip.py)，输出真实 `uv_stretch`（`mock_clean == 1.0`，`mock_perturbed > 1.0` 呈严格单调退化）。
2. **Track-2/3 补齐 `foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct`**：
   - **Mock 参照轨 (`is_mock=True`)**：运行确定性合成步行骨架/时序体积探针 `evaluate_synthetic_kinematics_and_volume_probe(perturbation_m, num_frames, seed)`（复用 [`build_synthetic_o6dp_walk_fixture`](../python/synapse/recon/hymotion_codec.py) 与变形闭合球体序列），当 `perturbation_m > 0` 时对支撑足与骨长/半径注入可控扰动并实算 `foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct`；**显式写入 `kinematics_probe_mode="synthetic_self_probe"`**；
   - **真实模型轨 (`is_mock=False`)**：从生成 RGB 视频调用逆向运动学提取器 / 逆渲染深度估计通道（或消费实跑生成的 `pred_mesh.npz` / `kinematics.npz` / `depth.npy`）；若真实模型未启用逆渲染/动捕探针且未传 `--allow-partial`，在 `strict_coverage=True` 下**直接 Fail-Closed 退码 `40`（`QualityGateError`）**，杜绝伪零填表。
3. **Track-4 补齐 `depth_rmse_m`**：
   - 经由 `evaluate_video_depth_probe(gen_frames_float, fgpp_frames, is_mock=...)`：基于生成视频亮度/梯度单目逆深度回归（最小二乘拟合有效前景域相对深度，与 GT `CameraLinearDepth.Z` 计算真实 `depth_rmse_m`，**严禁读取 GT 深度当预测深度**；仅在标度校准中求解全局尺度因子并测量结构残差），使 `mock_clean` 与 `mock_perturbed` 产出可区分的真实非零误差（标 `depth_probe_mode="monocular_photometric_probe"`，真实模型在可用时走 `DepthAnything` / `VGGT` 逆渲染通道）。
4. **严格覆盖 CLI 门禁 (`run_4track_baseline.py`)**：
   - 新增 `--strict-coverage`（默认 `True`）与 `--allow-partial`（显式放行 `coverage_ratio < 1.0`）；当 `strict_coverage=True` 且 `comparison.incomplete` 为真时抛出 `QualityGateError (ExitCode 40)` 并附 `missing_metrics` 与 `agent_fix_hint`。

---

<a id="3-tier-1-十项精细评测指标数学规约与专域门禁-pr-ev02"></a>
## §3 Tier-1 十项精细评测指标数学规约与专域门禁 (`PR-EV02` · 根治 `RV-469-03`, `RV-469-12`, `RV-469-14`)

全部 10 项指标遵循 **`R-PY-01` 纯 NumPy 零 `torch`/零 `scipy`/零网络** 实现，按领域拆分为 3 个独立轻量 Tier-1 模块（避免膨胀已有 `1,563L` 的 `motion_fidelity.py`），并统一登记方向至 [`metrics/profiles.py`](../python/synapse/metrics/profiles.py) `_METRIC_DIRECTIONS`。

> [!IMPORTANT]
> **专域阈值物理隔离（防击毁 `evaluate_bundle`）**：10 项指标的门槛固化在 [`metrics/profiles.py`](../python/synapse/metrics/profiles.py) 新增的独立字典 `FACE_GEN_4K_THRESHOLDS`、`COUTURE_OPTICS_THRESHOLDS`、`DYNAMIC_4D_THRESHOLDS`（并导出 `get_domain_thresholds(domain)`），**绝不插入**基础 `TRACK_B_VIDEO` / `TRACK_A_ASSET` / `RSI_PROMOTION` / `RSI_PROMOTION_TARGET` 必填键集合。

### 3.1 人脸 4K 生成与细节模块（`python/synapse/metrics/face_detail_4k.py` · 4 项）

所有输入图约定为线性 `[0, 1]` `float32/float64`（若传入 `uint8` 自动按 `srgb_to_linear` 转换）；所有空掩码（有效像素 `< 16`）抛出 `ContractValidationError (ExitCode 10)`。

| 指标函数 | 输入签名 | 精确数学公式与物理意义 | 方向 | 默认门禁阈值 (`FACE_GEN_4K_THRESHOLDS`) |
|---|---|---|---:|---|
| `compute_identity_drift_core_vs_blind` | `(pred_uv, ref_uv, core_mask, blind_mask)` | 分别在五官核心区 `core_mask`（眼/鼻/唇）与 UV 盲区 `blind_mask` 计算 Sobel 梯度余弦失配 $1 - \cos(\nabla I_{\text{pred}}, \nabla I_{\text{ref}})$ 与归一化 CIE $\Delta E_{00} / 20$ 加权和 $D_{\text{core}}, D_{\text{blind}}$，输出综合漂移 `core_drift_score = 0.7 * D_core + 0.3 * max(0, D_core - D_blind)`（核心区变化大于盲区时重罚“改脸”） | $\downarrow$ | `<= 0.15` |
| `compute_hf_micro_detail_snr` | `(detail_map, skin_mask, uv_width_cm=22.0)` | 对切空间 `micro_normal`（取 $n_x, n_y$ 模长）或 `displacement` 图作 2D Hann 加窗 FFT，将径向空间频率按 `cycles_per_cm = freq_cycles / uv_width_cm` 映射到物理频带：信号带 $B_{\text{pore}} = [4, 24]\,\text{cyc/cm}$ 功率 $P_{\text{sig}}$，噪声底带 $B_{\text{noise}} = (32, f_{\text{Nyq}}]$ 中位功率 $P_{\text{noise}}$（底限 $10^{-10}$），输出 $10 \log_{10}(P_{\text{sig}} / P_{\text{noise}})$（dB） | $\uparrow$ | `>= 6.0 dB` |
| `compute_albedo_hf_leak_ratio` | `(pred_albedo, base_albedo, pred_normal, base_normal, skin_mask)` | 计算 Laplacian 高通能量增量 $\Delta E_{\text{alb}} = \|\text{HP}(A_{\text{pred}}) - \text{HP}(A_{\text{base}})\|_2^2$ 与 $\Delta E_{\text{nrm}} = \|\text{HP}(N_{\text{pred}}) - \text{HP}(N_{\text{base}})\|_2^2$，输出 $\Delta E_{\text{alb}} / (\Delta E_{\text{nrm}} + \epsilon)$（$\epsilon = 10^{-6}$）；捕获把毛孔阴影误烤进 Albedo | $\downarrow$ | `<= 0.20` |
| `compute_uv_seam_sss_chromatic_err` | `(albedo_uv, seam_mask, sss_sigma_px=3.0)` | 对 `albedo_uv` 施加纯 NumPy 可分离高斯 SSS 核（$\sigma = 3\,\text{px}$，R/G/B 通道权重 `[1.0, 0.45, 0.25]` 近似皮肤次表面半径），统计接缝两侧 `4px` 环带内跨缝像素对的 CIE $\Delta E_{00}$ `P95` 值 | $\downarrow$ | `<= 2.5` |

### 3.2 高定光学与各向异性模块（`python/synapse/metrics/couture_optics.py` · 2 项）

置于 Tier 1，供 Tier 2 [`couture/bench.py`](../python/synapse/couture/bench.py) 与 Tier 3 `bench/couture_e2e_bench.py` 无环复用。

| 指标函数 | 输入签名 | 精确数学公式与物理意义 | 方向 | 默认门禁阈值 (`COUTURE_OPTICS_THRESHOLDS`) |
|---|---|---|---:|---|
| `compute_transmission_dispersion_energy_err` | `(render_rgb_linear, part_mask, ior=1.54, transmission_weight=0.85, abbe_number=55.0)` | 在线性 RGB 前景 `part_mask` 内计算：(1) 总能量比与 Fresnel 理论反射+透射总通量 $E_{\text{theory}} = R_0(\text{IOR}) + (1-R_0)\cdot w_{\text{trans}}$ 的偏差；(2) R-B 通道局部边界色散梯度差相对理论色散系数 $1 / \text{Abbe}$ 的偏差；(3) 对恒灰漫反射（亮度 P95-P5 `< 0.08` 且高光尾缺失）施加惩罚，合成无量纲能量误差 $\in [0, 2]$ | $\downarrow$ | `<= 0.18` |
| `compute_anisotropy_direction_consistency` | `(tangent_angle_or_vec_map, valid_mask)` | 将切线方向角 $\theta \in [0, \pi)$ 编码为双倍角复数场 $z = (\cos 2\theta, \sin 2\theta)$（天然消除 $\theta$ 与 $\theta+\pi$ 反向奇异性），计算有效 4 邻域平均点积 $\frac{1}{2}(1 + \mathbb{E}[\langle z_p, z_q \rangle]) \in [0, 1]$ | $\uparrow$ | `>= 0.85` |

### 3.3 4D 动态与多主体耦合模块（`python/synapse/metrics/dynamic_4d.py` · 4 项）

| 指标函数 | 输入签名 | 精确数学公式与物理意义 | 方向 | 默认门禁阈值 (`DYNAMIC_4D_THRESHOLDS`) |
|---|---|---|---:|---|
| `compute_dynamic_cloth_penetration_mm` | `(cloth_verts_seq, body_sdf_seq_or_centers_radii)` | 给定 $(T, V, 3)$ 服饰顶点序列与逐帧有符号距离 `sdf_m (T, V)`（或人体胶囊体/球代理参数计算解析有符号距离），取穿透深度 $d_{\text{pen}} = \max(0, -\text{sdf\_m}) \times 1000$（mm），返回 `p95_mm`（主指标，并附 `max_mm`、`penetrating_ratio`） | $\downarrow$ | `<= 2.0 mm` |
| `compute_hair_temporal_flicker_score` | `(hair_frames_float, hair_mask_seq)` | 在有效 `hair_mask` 交集像素上计算相邻三帧二阶时间差分 $\|\Delta^2 I_t\|_1 = \|I_{t+1} - 2 I_t + I_{t-1}\|_1$ 相对一阶运动均值 $\|\Delta I_t\|_1 + 0.05$ 的归一化闪烁能量，返回时间序列均值 | $\downarrow$ | `<= 0.06` |
| `compute_multi_subject_clearance_err_mm` | `(pts_a_seq, pts_b_seq, target_clearance_mm=0.0)` | 对 $(T, N_a, 3)$ 与 $(T, N_b, 3)$ 逐帧计算精确最小欧氏距离 $d_{\min}(t) = \min_{i,j} \|a_{t,i} - b_{t,j}\|_2 \times 1000$，输出 $\frac{1}{T}\sum_t |d_{\min}(t) - d_{\text{target}}|$（穿插时 $d_{\min}$ 计负或由代理 SDF 符号给出） | $\downarrow$ | `<= 5.0 mm` |
| `compute_viseme_jaw_consistency` | `(viseme_weights_seq, jaw_open_deg_seq, lip_aperture_mm_seq=None)` | 给定 $(T, 15)$ `15-Viseme` 权重轨（聚合开口音素权重 $w_{\text{open}}(t)$）与逐帧下颌开合角 `jaw_open_deg (T,)`（可选加权唇裂距），计算去均值 Pearson 相关系数 $r \in [-1, 1]$；常量静默轨若两者方差均 `< 1e-8` 返回 `1.0`，单边常量返回 `0.0` | $\uparrow$ | `>= 0.75` |

---

## §4 四大评估数据工厂、双空间 `SimHash64` 与 Web 入库体检（`PR-EV03` ~ `PR-EV06B`）

### 4.1 Tier-1 双空间 `DecontamLock` 契约 (`python/synapse/models/decontam.py` · 根治 `RV-469-02`, `RV-469-04`)

1. **统一汉明阈值口径**：全仓严格锁定 **`dist < hamming_threshold`**（默认 `hamming_threshold = 6`，即 `0..5` 位视为碰撞泄露，**`>= 6` 位视为通过**），与既有 [`quad_corpus_ingestor.py:175`](../python/synapse/training/quad_corpus_ingestor.py#L175)、[`jev_eval_bench.py:167`](../python/synapse/bench/jev_eval_bench.py#L167)、[`test_m89_05:96`](../tests/test_m89_05_face_tex_manifest_and_trackb.py#L96) 100% 一致。
2. **双哈希空间 Schema（向后兼容 `decontam_simhash_lock_v1`）**：
   ```python
   HashSpace = Literal["geometry_3d", "image_perceptual_2d"]

   class DecontamLockEntry(BaseModel):
       benchmark: str
       task_id: str
       sha256: str
       geometry_simhash64: str                     # 0x[0-9a-f]{16}; 当 hash_space=="image_perceptual_2d" 时仍填主 64-bit 哈希保持 v1 兼容
       skeleton_hash: str | None = None
       hash_space: HashSpace = "geometry_3d"       # 默认向后兼容既有 52 条记录
       parent_task_id: str | None = None           # defect_synth 衍生样本标注父 GT ID，防自杀拦截
   ```
   - `DecontamLock.find_collision(*, simhash64, sha256=None, hash_space="geometry_3d", ignore_task_ids=())` **仅在同一 `hash_space` 内计算汉明距离**（绝不拿 2D 感知哈希与 3D 顶点哈希混算 XOR），且跳过显式声明的 `ignore_task_ids`（仅限 `defect_synth` 登记衍生副本时跳过父 GT，训练集入库时 `ignore_task_ids=()` 严格全库拦截）。
   - **纯 NumPy 2D 感知 `SimHash64` (`compute_image_simhash64(rgb_or_rgba)`)**：灰度化（Rec.709）→ 面积平均下采样至 `32×32` → 纯 NumPy 2D DCT-II（预计算 `32×32` 余弦矩阵乘法，零 `scipy`）→ 取低频 `8×8` 块（排除 `(0,0)` DC 项，改以 `(8,0)` 补满 64 位）相对中位数二值化为 64-bit 整数 `0x{val:016x}`，天然满足局部敏感性（同图轻改色/压缩 `dist <= 3`，不同主体 `dist >= 16`）。
3. **与 `verify_decontam_lock.py` 兼容**：继续对 `"recon-bench-v1"`（24 条）与 `"face-tex-bench-v2"`（28 条）执行 1:1 清单一致性校验；对新增锁域（`"face-tex-track-a-plus-v1"`、`"defect-synth-v1"`、`"web-nb3-v1"`）执行格式/非伪哈希/非连续序列校验。

<a id="42-nano-banana-3-web-入库体检纯-stdlib-png假-alpha-棋盘格与-tos-防护"></a>
### 4.2 Nano Banana 3 Web 入库体检：纯 stdlib PNG、假 Alpha 棋盘格与 ToS 防护 (`PR-EV06A` · 根治 `RV-469-06`, `RV-469-10`)

1. **`.gitignore` 强制补丁**：`PR-EV06A` 在 [`.gitignore`](../.gitignore) 增补 `data/benchmarks_staging/` 与 `outputs/`，彻底杜绝大 PNG/MP4 误提交 Git。
2. **纯 stdlib PNG 解码器 (`decode_png_strict(path)`)**：
   - 验证前 8 字节 PNG 魔数 `\x89PNG\r\n\x1a\n`（拦截 JPEG/WebP 改后缀，退码 `10`）；
   - 解析 `IHDR`（校验 `width`, `height`, `bit_depth ∈ {8, 16}`, `color_type ∈ {2 (RGB), 6 (RGBA)}`, `interlace == 0`）、拼接所有 `IDAT` 块后 `zlib.decompress` 并执行标准 5 种 PNG 行滤镜重构（`None/Sub/Up/Average/Paeth`），零依赖 `Pillow`/`cv2`（`Pillow` 存在时仅作加速且魔数/IHDR 仍由严格校验器先审）；
   - 分辨率硬门槛：标称 `2k` 须 `min(H, W) >= 1536`；标称 `4k` 须 `min(H, W) >= 3072`；低于门槛直接抛 `ContractValidationError (ExitCode 10)`。
3. **零误报假 Alpha 棋盘格检测器 (`detect_fake_alpha_checkerboard(rgba, *, require_alpha)`)**：
   - 若 `require_alpha=False`（如 Category 1A 纯色 `#808080`/`#181818` 棚拍底）：直接跳过棋盘格阻断，但校验 `color_type` 合法；
   - 若 `require_alpha=True`（如 Category 2 高定单品 4 视角 RGBA）：
     - 首先要求 `color_type == 6` 且透明背景像素占比 `(alpha < 16).mean() >= 0.05`（若 `alpha.min() >= 250` 则直接判无真实透明通道，退码 `10`）；
     - 同时对图像外环 `8%` 边界带执行周期性双灰棋盘格检测：筛选低饱和像素 `max(R,G,B) - min(R,G,B) <= 14`，检验在块宽 $b \in \{4, 8, 12, 16, 24, 32\}$ 下水平与垂直翻转步长 $b$ 的亮度反相相关（$|L(x,y) - L(x+b, y)| \ge 20$ 且 $|L(x,y) - L(x+2b, y)| \le 6$ 占比 $\ge 0.45$），精准拦截截图/伪棋盘格 PNG 且对纯色棚拍底 **0% 误报**。
4. **`web_synth_sample.v1` 法律字段修正 (`NEG-EV03` / `NEG-WEB01/05`)**：
   ```json
   {
     "schema_version": "web_synth_sample.v1",
     "sample_id": "WEB_FT01_fitz_iv",
     "target_benchmark": "gen_tex_bench",
     "category": "face_cross_light",
     "source_provenance": "ai_generated_web",
     "generator_model": "nano_banana_3_web",
     "generator_ui": "google_ai_studio_web",
     "is_synthetic_web": true,
     "eval_allowed": true,
     "training_allowed": false,
     "commercial_eval_allowed": true,
     "resolution_tier": "2k",
     "has_alpha": false,
     "holdout_protocol": "cross_light_pair_and_holdout_cv_15deg",
     "paired_files": {"even_diffuse": "even_diffuse.png", "light_left": "light_left_key.png", "light_right": "light_right_key.png"}
   }
   ```
   - 任何试图将 `source_provenance="ai_generated_web"` 写入 `target_benchmark="track_b_real_capture"` 或设为 `training_allowed=true` 的 Sidecar 立即抛 `ContractValidationError (ExitCode 10)`；
   - 在 [`python/synapse/training/_license_guard.py`](../python/synapse/training/_license_guard.py) 将 `"nano_banana_3_web"`, `"ai_generated_web"`, `"google_ai_studio_web"`, `"gemini_web"` 加入无条件训练/蒸馏拦截集（`ExitCode 10`）。

### 4.3 可控缺陷工厂与不可变基线侧清单 (`PR-EV03`, `PR-EV04A/04B`, `PR-EV05`, `PR-EV06B`)

1. **`synapse.bench.defect_synth` (`PR-EV03`)**：
   - 统一入口 `synthesize_defect_sample(clean_input, domain, defect_type, severity, seed)`（`severity ∈ {"mild", "medium", "severe"}`）；
   - 几何缺陷复用 Tier-2 [`extract_defect_face_mask()`](../python/synapse/recon/geometry/defects.py#L50) 自动生成面级真值掩码 `DefectAnnotation3D`；
   - PBR 去光照逆向真值对干净 `albedo` 注入解析方向光阴影 + Specular 高光（记录精确光照参数作为 `light_flip` / 去光照 GT）；
   - 人脸与 4D 缺陷注入确定性五官偏移、高斯糊化蜡像皮肤、接缝色差、足底滑移与服饰顶点内陷穿模；
   - 保证 3 档严重度在对应 Tier-1 指标上严格单调递增（`mild < medium < severe`）。
2. **不可变主清单 + 增量侧清单（根治 `RV-469-05`）**：
   - `ReconBench` (`PR-EV04A`)：原地回填 [`benchmarks/recon_bench/manifest_v1.json`](../benchmarks/recon_bench/manifest_v1.json) 的 `24/24` `orbit_video_sha256`（保持 24 资产数与现有 `test_m89_04` 100% 兼容）；Domain 扩增商用资产写入 `benchmarks/recon_bench/domains/*_suite_ext_v1.json`（保持原 `8` 资产 `*_suite_v1.json` 与 `test_m89_04:287` 兼容）；
   - `MotionBench` (`PR-EV04B`)：保持原 22 片段 `manifest_v1.json`（及其 `test_m89_01` `commercial_all == []` 约束）不变并支持回填其 `video_sha256`；新增独立全商用 `CC0/Apache-2.0` 侧清单 `benchmarks/motion_bench/manifest_commercial_v1.json`（`run_motion_bench.py` 新增 `--extra-manifest` 合并）；
   - `FaceTexBench Track A-Plus` (`PR-EV05`)：基于 `Apache-2.0` `Google GNM-v3` + `CC0` `MPFB2` 产出 24 例 Fitzpatrick `I–VI` + 遮挡样本至独立侧清单 `benchmarks/face_tex_bench/manifest_track_a_plus_v1.json`（强制 `min_view_separation_deg >= 20.0 > 15.0`，锁域 `"face-tex-track-a-plus-v1"`），保持原 28 例 `manifest_v2.json` 零破坏；
   - `API 压力探针` (`PR-EV06B`)：读取 [`google_flow_prompts.yaml`](../benchmarks/motion_bench/google_flow_prompts.yaml) 经 `ProviderRouter` 调用已注册商用模型（`wan4_open` / `wan21` + `flux`），产出 `benchmarks/motion_bench/manifest_probes_v1.json`（$T=4k+1$、`is_synthetic_probe=True`、`Holdout-CV >= 15°`）。

---

## §5 四套盲区端到端评测器工程设计 (`PR-EV07` ~ `PR-EV09`)

### 5.1 `Couture S1→S6 E2E` 与 `HairGroom` 发丝曲线接线 (`PR-EV07` · 根治 `RV-469-07`)

1. **Tier-3 `python/synapse/bench/couture_e2e_bench.py`**：
   - 串联 S1 参考图构图合规 → S2 抠像边缘 Alpha 残留（支持对比 NB3 Native Alpha 真值）→ S3 部件数量与流形（复用 `couture/bench.py` `G-CHS-01`）→ S4 去光照能量与 Tier-1 `couture_optics.py`（`transmission_dispersion_energy_err`、`anisotropy_direction_consistency`）→ S5 人体槽位代理穿模深度（复用 `compute_dynamic_cloth_penetration_mm <= 1.0 mm`）→ S6 双渲染器重渲染与 `G-CHS-01..06` 全汇总；
   - 配套 CLI 脚本 `scripts/run_couture_e2e_bench.py`（支持 `--mode fast|replay`、`--json`、`--write-baseline`、`--baseline`）。
2. **修复 `HairGroomPack` Serving 路由与曲线解析 (`recon/domains/orchestrator.py`)**：
   - 扩展 `_resolve_domain_serving_endpoint()` 识别 `hairstep` / `strand` 模型前缀（映射至 `/v1/hairstep_strand_v1` 而非退化为 `/v1/trellis`）；
   - 扩展 `build_serving_domain_generator()` 响应解析分支：当 `outputs` 含 `strand_curves` / `root_uvs` 时构建 `StrandCurveBundle` 并挂接至 `ctx.strand_curves`；
   - 强校验 `spec.execution.commercial_only=True` 时拒绝 `hairstep_strand_v1`（`ExitCode 10`），默认商用轨走程序化/Apache-2.0 方向场引导曲线合成 + `bake_strands_to_hair_cards` + `hair_temporal_flicker_score`。

### 5.2 `GenTex-Bench` (`R6_generative_4k_hf`) 与 `Jev` NB3 人脸桥接 (`PR-EV08A` · 根治 `RV-469-08`, `RV-469-12`)

1. **独立模块 `python/synapse/bench/gen_tex_bench.py`**（保持 1,989L 的 `face_tex_ablation.py` 改动 `<= 30` 行）：
   - 读取独立配方文件 `benchmarks/face_tex_bench/gentex_recipes_v1.yaml` 定义 `R6_generative_4k_hf` 的 3 种子模式：
     - `R6a_full_repaint`（整图生成重绘 — 预期触发 `identity_drift_core_vs_blind` 惩罚与 `albedo_hf_leak_ratio` 告警）；
     - `R6b_hard_mask_inpaint`（盲区 Hard-Mask 补全 + 可见五官区硬锁 — 要求 `visible_protect_delta_e00 <= 1.5`）；
     - `R6c_4k_hf_residual`（仅高频带通残差注入 `micro_normal`/`displacement` — 要求 `hf_micro_detail_snr` 净增益 `>= +2.0 dB` 且 `albedo_hf_leak_ratio <= 0.20`）；
   - 复用 `face_detail_4k.py` 4 项指标、`FaceTexBench-v2` 3D 重渲染隔离与 `NEG-FT08/09`，提供 CLI `scripts/run_gentex_bench.py --mode fast|replay --json`。
2. **NB3 困难负例 → `FaceJevCritic` → `JevEvalBundle` 桥接器 (`build_face_jev_eval_bundle_from_web_samples`)**：
   - 读取 `PR-EV06A` 体检通过的 `jev_hard_negatives/` 批次，强制成对构造 `(clean_ref.png → probe_labels[p]=0)` 与 `(defect_sample.png → probe_labels[p]=1)`（杜绝 `compute_binary_auroc` 单类崩溃）；
   - 映射至合法 `JevEvalSplitName`（`"Blind-RoundTrip"` / `"Blind-Goodhart-Trap"`），调用 [`FaceJevCritic`](../python/synapse/inspect/face_jev_critic.py) 评分并在评估前强制执行 `assert_no_same_family_judge(sample.generator_model, critic_model_id)`（`NEG-EV01`）；
   - CPU 启发式评分器诚实标定 `production_eligible=False`；真实 GPU 校准 VLM 标定 `production_eligible=True` 并独立输出 `benchmarks/jev_eval_bench/baseline_face_v1.json`。

### 5.3 `Dynamic4D-Bench` (`PR-EV08B`) 与 `RSI-Flywheel-Eval` (`PR-EV09`)

1. **Tier-3 `python/synapse/bench/dynamic_4d_bench.py` + `scripts/run_dynamic_4d_bench.py`**：
   - 串联 `HY-Motion 1.0` / `Apache-2.0` 骨骼动作 + `Apparel` 开放壳 + `GNM-v3` 15-Viseme/皱纹 + `HairGroom` 曲线/发片，调用 `dynamic_4d.py` 4 项指标 + `foot_sliding_cm` + `fulgur` vs `caelum-core` 双渲染器一致度；
   - CPU `fast` 模式提供确定性 17 帧（$T=4k+1$）合成代理全链路 `< 15s` 通过；所有 `HY-Motion` 衍生场景自动继承 `NEG-HM01` 标记（`commercial_allowed=False`、`training_allowed=False`）。
2. **顶层编排 `scripts/run_rsi_flywheel_eval.py` (`PR-EV09`)**：
   - 位于 `scripts/`（彻底避免 `bench ↔ rsi ↔ rl` 循环依赖），串联 `defect_synth`（3 档缺陷池）→ L1 确定性修复 → [`RLRSIClosedLoopOrchestrator`](../python/synapse/rl/orchestrator.py) / `Flow-GRPO` → [`evaluate_monotonic_promotion`](../python/synapse/rsi/promotion_gate.py)，断言多轮评分单调非降、`>= 20%` L0 黄金锚点比例、触发退化时精确回滚并写隔离清单（`quarantine_manifest.json`）。

---

## §6 防作弊与合规红线机械化实现 (`NEG-EV01 ~ NEG-EV05` · 根治 `RV-469-14`, `RV-469-17`)

<a id="61-neg-ev01-跨族评委防火墙-model_family_map"></a>
### 6.1 `NEG-EV01` 跨族评委防火墙 (`MODEL_FAMILY_MAP`)

固化于 Tier-1 `python/synapse/models/decontam.py`：

```python
MODEL_FAMILY_MAP: dict[str, str] = {
    "nano_banana_3_web": "google_gemini_family",
    "nano_banana": "google_gemini_family",
    "gemini-4-hydrogen": "google_gemini_family",
    "gemini-4-pro": "google_gemini_family",
    "veo": "google_gemini_family",
    "wan21": "alibaba_qwen_wan_family",
    "wan4_open": "alibaba_qwen_wan_family",
    "qwen2.5-vl": "alibaba_qwen_wan_family",
    "qwen3-vl": "alibaba_qwen_wan_family",
    "flux": "bfl_flux_family",
    "hy_motion_1_0": "tencent_hunyuan_family",
    "hy_motion_1_0_lite": "tencent_hunyuan_family",
    "hunyuan3d": "tencent_hunyuan_family",
}
```
- `resolve_model_family(model_id)` 做大小写/连字符前缀归一化匹配；
- `assert_no_same_family_judge(generator_model, judge_model, *, has_physical_anchor: bool)`：当两模型同族且缺少物理重渲染/3D GT 锚定时，立即抛出 **`QualityGateError (ExitCode 40)`**；即使存在跨族 VLM，最终 `passed` 亦不得覆盖失败的物理/几何硬门禁（继承 `NEG-FT09`）。

### 6.2 确定性退出码与 `--json` 信封契约

所有新增脚本（`ingest_web_eval_assets.py`、`generate_eval_probes.py`、`run_couture_e2e_bench.py`、`run_gentex_bench.py`、`run_dynamic_4d_bench.py`、`run_rsi_flywheel_eval.py`）强制支持 `--json` 纯 JSON stdout、报错携带 `"agent_fix_hint"`，严格映射 [`synapse/errors.py`](../python/synapse/errors.py)：

| 退出码 | 异常类 | 触发场景（`EvalExpand-v1`） |
| :---: | :--- | :--- |
| **`0`** | — | 全门禁通过并输出完整基线/评测报告 |
| **`10`** | `ContractValidationError` | PNG 魔数/分辨率/假棋盘格校验失败（`NEG-WEB03`）、AI 图冒充 Track B（`NEG-WEB01`）、ToS/SPDX 违规或 `ai_generated_web`/`HY-Motion` 流入训练集（`NEG-EV03`）、空掩码/非法参数 |
| **`20`** | `AssetNotFoundError` | 清单/图像/基线文件缺失或 SHA-256 校验不匹配 |
| **`30`** | `BackendUnavailableError` | 真实推理/VLM 评测缺少 GPU、Serving 端点或 API 凭证 |
| **`40`** | `QualityGateError` | 同族 VLM 自评（`NEG-EV01`）、`strict_coverage=True` 下缺必填指标（`NEG-EV02`）、评测指标或基线回归不达标 |
| **`60`** | `RewardHackingError` | `SimHash64` 同空间汉明距离 `< 6` 撞库泄露（`NEG-EV04` / `NEG-WEB04`）、RSI 奖励作弊或崩溃 |

---

<a id="7-量化验收门禁矩阵-g-ev01--g-ev08"></a>
## §7 量化验收门禁矩阵 (`G-EV01 ~ G-EV08`)

| Gate ID | 验收目标 | 自动化通过标准 |
| :---: |---|---|
| **`G-EV01`** | 4-Track `14/14` 全覆盖 | `run_4track_baseline.py --limit 6 --json` 输出 `coverage_ratio == 1.0`、`missing_metrics == []`、`incomplete == False`；缺指标时默认退码 `40` |
| **`G-EV02`** | 10 项 Tier-1 指标正交单调性 | 10 项指标纯 NumPy 零重依赖、全部登记 `_METRIC_DIRECTIONS`、不污染 `TRACK_B_VIDEO`/`TRACK_A_ASSET`/`RSI_PROMOTION`、退化注入严格单调；`test_profiles_doc_sync.py` 全绿 |
| **`G-EV03`** | `defect_synth` 复现与单调性 | 同种子 100% 位级复现；4 域 × 3 档（`mild < medium < severe`）严格单调退化；`extract_defect_face_mask` 掩码非空；登记至 `defect-synth-v1` 锁域 |
| **`G-EV04`** | NB3 Web 入库体检与 ToS 隔离 | 伪棋盘格/低分辨率/非 PNG/冒充 Track B 精准退码 `10`；同空间 `SimHash64` `dist < 6` 退码 `60`；纯色棚底 `#808080`/`#181818` 0 误报；`ai_generated_web` 进入训练集被 `_license_guard.py` 退码 `10` 拦截；`.gitignore` 屏蔽 `data/benchmarks_staging/` |
| **`G-EV05`** | 数据集 SHA 与商用扩增零破坏 | `ReconBench` `24/24` `orbit_video_sha256`、`MotionBench` 商用侧清单、`GNM-v3 Track A-Plus` 24 例商用（`Holdout >= 20°`）与 `G01–G04` 探针侧清单校验全绿，既有 `M89` 单测零回归 |
| **`G-EV06`** | 四套盲区评测器 CPU `fast` 闭环 | `Couture S1→S6 E2E` + `HairGroom` 曲线、`GenTex-Bench (R6a/R6b/R6c)` + `Jev` 人脸配对桥接、`Dynamic4D-Bench` 与 `RSI-Flywheel-Eval` 均可在 `ubuntu24` 纯 CPU `< 30s` 全绿跑通 |
| **`G-EV07`** | 全仓静态、DAG 与 LOC 红线 | `just py-lint`、`mypy --strict`、`import_dag_guard.py --check`（0 越层/0 SCC 环）、`wire_guard.py --check`、`check_doc_links.py`、`test_td04_module_splits.py` 与 `test_commercial_firewall_e2e.py` 全绿 |
| **`G-EV08`** | 真卡基线封板与真假隔离 | `PR-EV10` 固化 `couture_bench` / `jev_eval_bench`（含人脸子集）/ `GenTex` / `Dynamic4D` / `4-Track` 真实非 Mock 基线 JSON，强制带 `git_sha`、`hardware`、`is_mock`、`source_provenance` 且 Colab `Active assignments: 0` |

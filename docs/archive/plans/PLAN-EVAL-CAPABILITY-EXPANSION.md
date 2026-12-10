---
type: Implementation
title: "PLAN-EVAL-CAPABILITY-EXPANSION (v2.0): Synapse EvalExpand-v1 4-Wave 13-PR 原子实施计划 (PR-EV01 ~ PR-EV10)"
description: "基于 REVIEW-PR469 全部 18 项源码审计决议与 Layer-B 详细工程设计，严格遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则与全作用域 5-Tier Import DAG，将 SYN-RFC-0076 (EvalExpand-v1) 与 Nano Banana 3 Web 协同造数 (PR-NB01..04) 重构拆解为 4 个波次 (Waves E1–E4) 共 13 张高内聚单仓原子 PR（每张 300–520 行），配备精确文件映射、锁步单测清单、ubuntu24 可执行验收命令与 Done Definition。"
tags: [synapse, plan, evaluation, benchmark, dataset, metrics, nano_banana_3, defect_synth, gentex_bench, dynamic_4d, rsi_flywheel, anticheat]
status: superseded
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: "2028-06-09T00:00:00Z"
related_repos: [synapse]
sources:
  - resource: "SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md"
    title: "SYN-RFC-0076 (v1.1): EvalExpand-v1 全链路评估扩展与协同评测规范"
  - resource: "DESIGN_EVAL_CAPABILITY_EXPANSION.md"
    title: "DESIGN-SYN-0076-EVALEXPAND: 全链路评估能力扩展详细工程设计"
  - resource: "REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md"
    title: "REVIEW-PR469: PR #469 深度拆解、源码核验与架构改进评审"
  - resource: "guide-nano-banana3-web-eval-data-and-plan.md"
    title: "Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划"
---
# PLAN-EVAL-CAPABILITY-EXPANSION (`v2.0`): Synapse 全链路评估能力扩展实施计划 (`13 Atomic PRs`)

- **计划版本**: **`v2.0`**（吸收 [REVIEW-PR469](../audits/REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md) 全部 18 项发现，由 `v1.0` 11 张含超载的 PR 精炼重构为 **4 Waves · 13 张高内聚原子 PR**，拆出 `PR-EV04A/04B` 与 `PR-EV08A/08B`）
- **基线起点**: `dervgen/synapse` @ `origin/main`（`c03fec3`，已合入 `M88–M91` CPU 闭环、`GNM-v3`、`SYN-RFC-0075 HY-Motion 1.0 Implemented`、`PLAN-0203 CLIP/DINOv2` 及 `#465/#469`）
- **三层治理导航**:
  - **Layer A (RFC 契约)**: [SYN-RFC-0076 (`v1.1`)](../../SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md)
  - **Layer B (详细设计)**: [DESIGN_EVAL_CAPABILITY_EXPANSION.md](../../DESIGN_EVAL_CAPABILITY_EXPANSION.md)（所有数据结构、数学公式、双空间 `SimHash64`、纯 stdlib PNG/棋盘格算法、`MODEL_FAMILY_MAP` 与门禁阈值以此为准）
  - **前序评审**: [REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md](../audits/REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md)
- **交付规模**: **4 个 Wave（`E1–E4`）· 13 张单仓原子 PR（100% 收敛在 `synapse` 仓库 · 每张净增严格控制于 `300–520` 行 · 并发工期约 9–11 工作日）**

> [!IMPORTANT]
> **执行铁律（对齐 `AGENTS.md` & `REVIEW-PR469`）**：
> 1. **Tier Q1 单仓隔离**：零修改 `aether` / `fulgur` / `caelum-core` / `foundary`；每张 PR 在独立 `git worktree` 开发并走 Squash Merge，遵守单 PLAN 每日 `<= 12 PR`（`R-GIT-02`）。
> 2. **全作用域 5-Tier Import DAG 零越层/零环 (`RV-469-02`)**：`tools/import_dag_guard.py --check` 检查全部作用域（含函数内懒导入）。**`synapse.bench` 严禁导入 `synapse.training` / `synapse.rsi` / `synapse.rl` / `synapse.morph`**；共享 `DecontamLock` 与 `MODEL_FAMILY_MAP` 统一下沉 Tier-1 `synapse.models.decontam`。
> 3. **不可变基线清单 + 专域阈值隔离 (`RV-469-03` / `RV-469-05`)**：不向基础 `TRACK_B_VIDEO` / `TRACK_A_ASSET` / `RSI_PROMOTION` 塞入 10 项专域指标；扩展数据集采用独立侧清单，保护既有 `M89`/`M90`/`TD04`/`FaceTex` 锁步单测 100% 绿灯。
> 4. **零重型核心依赖 & 巨石文件防膨胀 (`R-PY-01` / `RV-469-12`)**：`pyproject.toml` 根依赖严守 `[numpy, pydantic]`；保持 `_bench_bundle_eval.py <= 550L`、`bench_runner.py <= 700L`；新指标与新评测器独立建模块。
> 5. **每 PR 独立自跑 Tier-1 门禁 (`R-GIT-03`)**：忽略 GitHub Actions CI 状态，合入前于 `ubuntu24` 跑通 `just py-lint`、`mypy --strict`、`import_dag_guard.py --check`、`wire_guard.py --check`、`check_doc_links.py` 及对应单测。
> 6. **文档链接卫生**：尚未创建的新文件路径均以反引号标注，确保 `scripts/check_doc_links.py` 始终 `0 broken`。

---

## §1 全局依赖拓扑与并行排期 (`Global Dependency DAG · 4 Waves · 13 PRs`)

```mermaid
flowchart LR
    classDef w1 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef w2 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef w3 fill:#4c1d95,stroke:#8b5cf6,color:#f5f3ff
    classDef w4 fill:#7c2d12,stroke:#f97316,color:#fff7ed

    subgraph W1["Wave E1: 底座、双空间锁、缺陷与Web入库 (ubuntu24 CPU · 4 PRs)"]
        EV01["PR-EV01 (~380L)\n4-Track 14/14 真根因探针\n_four_track_probes + strict_coverage"]:::w1
        EV02["PR-EV02 (~460L)\n3个Tier-1模块 (10项指标)\n+ 独立专域阈值表"]:::w1
        EV03["PR-EV03 (~500L)\nTier-1 models/decontam.py\n+ defect_synth (复用defects.py)"]:::w1
        EV06A["PR-EV06A [=PR-NB01] (~440L)\n.gitignore + 纯stdlib PNG/假Alpha\n+ 2D SimHash64 + ToS反蒸馏"]:::w1
    end

    subgraph W2["Wave E2: 不可变侧清单数据工厂与压力探针 (ubuntu24 + GPU渲染 · 4 PRs)"]
        EV04A["PR-EV04A (~420L)\nReconBench 24x60f 视频哈希\n+ Domain 商用扩展侧清单"]:::w2
        EV04B["PR-EV04B (~420L)\nMotionBench 商用侧清单\n(CC0/Apache-2.0) + 视频哈希"]:::w2
        EV05["PR-EV05 (~450L)\nGNM-v3 Track A-Plus 24例\n独立商用人脸侧清单 (>=20deg)"]:::w2
        EV06B["PR-EV06B (~400L)\ngenerate_eval_probes.py\nwan4_open/flux (G01-G04侧清单)"]:::w2
    end

    subgraph W3["Wave E3: 四大盲区端到端评测器与防作弊合流 (ubuntu24 CPU · 4 PRs)"]
        EV07["PR-EV07 (~480L)\nTier-3 couture_e2e_bench (S1-S6)\n+ HairGroom 曲线路由修复"]:::w3
        EV08A["PR-EV08A (~480L)\n独立 gen_tex_bench (R6a/b/c)\n+ Jev NB3 成对 FaceJevCritic 桥"]:::w3
        EV08B["PR-EV08B (~480L)\nDynamic4D-Bench 联合耦合\n(人体+服饰+GNM皱纹+毛发)"]:::w3
        EV09["PR-EV09 (~420L)\nRSI-Flywheel-Eval + NEG-EV01..05\n+ MODEL_FAMILY_MAP + justfile"]:::w3
    end

    subgraph W4["Wave E4: 多机实卡标定与真基线封板 (Colab + win-dev + ubuntu24 · 1 PR)"]
        EV10["PR-EV10 [=PR-NB04] (~380L)\n固化全套真卡基线 JSON\n+ 锁步更新 test_m90_anticheat"]:::w4
    end

    EV03 --> EV06A
    EV03 --> EV05 & EV06B & EV09
    EV01 --> EV08B & EV10
    EV02 --> EV07 & EV08A & EV08B
    EV06A --> EV07 & EV08A & EV09
    EV04A --> EV07 & EV10
    EV04B --> EV08B & EV10
    EV05 --> EV08A & EV10
    EV06B --> EV08B & EV09
    EV07 & EV08A & EV08B & EV09 --> EV10
```

> **并行加速窗口**：
> - **Wave E1 启动日**：`PR-EV01`、`PR-EV02`、`PR-EV03` 可三路 100% 并行；`PR-EV03`（合入 Tier-1 `models/decontam.py`）落盘后立即启动 `PR-EV06A`；
> - **Wave E2 并行**：`PR-EV04A`、`PR-EV04B`、`PR-EV05`、`PR-EV06B` 四路互不冲突，可全并发推进；
> - **Wave E3 并行**：`PR-EV07`、`PR-EV08A`、`PR-EV08B` 三套盲区评测器可并行开发，`PR-EV09` 收口防作弊全集与 `justfile`。

---

## §2 13 张原子 PR 总览矩阵 (`PR-EV01 ~ PR-EV10`)

| PR 编号 | Wave | 建议 Worktree 分支名 | 前置依赖 | 预估规模 | 工时 | 核心交付摘要 | 关键门禁 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **[`PR-EV01`](#pr-ev01)** | E1 | `feat/ev01-4track-probes-and-strict-coverage` | `c03fec3` | ~380 行 | 1.0d | `bench/_four_track_probes.py` + `run_4track_baseline.py` 补全 5 项缺失指标与默认 `strict_coverage=True`（保持 `_bench_bundle_eval.py <= 550L`） | `G-EV01` + `NEG-EV02` + `test_td04_module_splits.py` |
| **[`PR-EV02`](#pr-ev02)** | E1 | `feat/ev02-tier1-fine-grained-metrics` | `c03fec3` | ~460 行 | 1.5d | `metrics/face_detail_4k.py`、`metrics/couture_optics.py`、`metrics/dynamic_4d.py`（10 项纯 NumPy 指标）+ `profiles.py` 方向与独立专域阈值表 | `G-EV02` + `test_profiles_doc_sync.py` + `import_dag_guard` |
| **[`PR-EV03`](#pr-ev03)** | E1 | `feat/ev03-tier1-decontam-and-defect-synth` | `c03fec3` | ~500 行 | 1.5d | Tier-1 `models/decontam.py`（双空间 `SimHash64` `dist < 6` + `MODEL_FAMILY_MAP`，消环）+ `bench/defect_synth.py`（复用 `recon/geometry/defects.py`）+ `verify_decontam_lock.py` 扩展 | `G-EV03` + `NEG-EV04` + `test_m89_01/05` |
| **[`PR-EV06A`](#pr-ev06a)** | E1 | `feat/ev06a-nb3-web-ingest-and-tos-guard` | `PR-EV03` | ~440 行 | 1.5d | `.gitignore` 补丁 + `bench/web_data_ingest.py`（纯 stdlib PNG + 零误报假 Alpha 棋盘格 + 2D `SimHash64`）+ `scripts/ingest_web_eval_assets.py` + `_license_guard.py` 拦截 `ai_generated_web` | `G-EV04` + `NEG-WEB01..05` + `test_commercial_firewall_e2e` |
| **[`PR-EV04A`](#pr-ev04a)** | E2 | `feat/ev04a-recon-orbit-videos-and-domain-ext` | `c03fec3` | ~420 行 | 1.5d | `build_recon_bench_dataset.py` 补全 `24/24` `60f` 视频并回填 `orbit_video_sha256`；新增 4 品类商用扩展侧清单 `*_suite_ext_v1.json` | `G-EV05` + `test_m89_04` + `verify_decontam_lock` |
| **[`PR-EV04B`](#pr-ev04b)** | E2 | `feat/ev04b-motion-commercial-subset-and-sha` | `c03fec3` | ~420 行 | 1.5d | `build_motion_bench_dataset.py` + `run_motion_bench.py --extra-manifest`；新增 `CC0/Apache-2.0` 全商用侧清单 `manifest_commercial_v1.json` 与 `video_sha256` 回填 | `G-EV05` + `test_m89_01/06` |
| **[`PR-EV05`](#pr-ev05)** | E2 | `feat/ev05-gnm-track-a-plus-factory` | `PR-EV03` | ~450 行 | 1.5d | `build_face_tex_bench_dataset.py` + `face_tex_rig.py` 产出 24 例全商用 `GNM-v3` `manifest_track_a_plus_v1.json`（`Holdout >= 20°`）并锁入 `"face-tex-track-a-plus-v1"` | `G-EV05` + `NEG-FT08/09` + `test_m89_05` |
| **[`PR-EV06B`](#pr-ev06b)** | E2 | `feat/ev06b-api-generative-eval-probes` | `PR-EV03` | ~400 行 | 1.0d | `scripts/generate_eval_probes.py` 读取 `google_flow_prompts.yaml` 经 `ProviderRouter` 路由 `wan4_open`/`flux`，产出 `manifest_probes_v1.json`（$T=4k+1$, `Holdout >= 15°`） | `G-EV05` + `NEG-EV04/05` |
| **[`PR-EV07`](#pr-ev07)** | E3 | `feat/ev07-couture-e2e-and-hairgroom-curves` | `PR-EV02`, `PR-EV04A`, `PR-EV06A` | ~480 行 | 1.5d | Tier-3 `bench/couture_e2e_bench.py` + `scripts/run_couture_e2e_bench.py`；修复 `recon/domains/orchestrator.py` 发丝曲线路由与商业门禁 + `domain_recon_bench.py` 接线 | `G-EV06` + `import_dag_guard` + `test_rfc0120`/`test_m90_04` |
| **[`PR-EV08A`](#pr-ev08a)** | E3 | `feat/ev08a-gentex-bench-and-jev-face-bridge` | `PR-EV02`, `PR-EV05`, `PR-EV06A` | ~480 行 | 1.5d | 独立 `bench/gen_tex_bench.py` + `gentex_recipes_v1.yaml` (`R6a/R6b/R6c`) + `scripts/run_gentex_bench.py`；`jev_eval_bench.py` 新增成对 `(clean=0, defect=1)` 人脸 NB3 桥接与 `NEG-EV01` 检查 | `G-EV06` + `NEG-EV01` + `test_face_tex_ablation_v2` |
| **[`PR-EV08B`](#pr-ev08b)** | E3 | `feat/ev08b-dynamic-4d-coupled-bench` | `PR-EV01`, `PR-EV02`, `PR-EV04B`, `PR-EV06B` | ~480 行 | 1.5d | Tier-3 `bench/dynamic_4d_bench.py` + `scripts/run_dynamic_4d_bench.py`（HY-Motion + 服饰 + GNM-v3 15-Viseme/皱纹 + 毛发 + `fulgur` vs `caelum-core` 双渲染器一致度） | `G-EV06` + `NEG-HM01` + `import_dag_guard` |
| **[`PR-EV09`](#pr-ev09)** | E3 | `feat/ev09-rsi-flywheel-eval-and-anticheat` | `PR-EV03`, `PR-EV06A`, `PR-EV06B`, `PR-EV07`, `PR-EV08A`, `PR-EV08B` | ~420 行 | 1.5d | `scripts/run_rsi_flywheel_eval.py`（顶层编排防环）+ `tests/test_eval_expand_anticheat_gates.py`（`NEG-EV01..05` 全矩阵）+ `justfile` 5 条统一 `--json` 命令 | `G-EV06/07` + `NEG-EV01..05` |
| **[`PR-EV10`](#pr-ev10)** | E4 | `chore/ev10-real-gpu-baselines-seal` | `Wave E1–E3` | ~380 行 | 1.5d | Colab L4/A100 + `win-dev` + `ubuntu24` 跑批固化 `couture`/`jev`（3D+人脸）/`GenTex`/`Dynamic4D`/`4-Track` 真实基线 JSON，锁步更新 `test_m90_anticheat_gates.py` 并升格 RFC 为 `Implemented` | `G-EV07/08` + Colab `Active assignments: 0` |

---

## §3 逐波次原子 PR 详细蓝图 (`PR-EV01 ~ PR-EV10`)

### Wave E1：底座、双空间防污染锁、缺陷工厂与 Web 入库（`ubuntu24` 纯 CPU 闭环）

<a id="pr-ev01"></a>
#### `PR-EV01`: 打通 `Synapse-Bench` 4 轨道 `14/14` 真根因探针与严格覆盖门禁
- **分支**: `feat/ev01-4track-probes-and-strict-coverage` · **前置**: `c03fec3` · **预估规模**: ~380 行 · **工时**: 1.0d
- **解决评审缺陷**: `RV-469-01`（定位真根因至 `run_4track_baseline.py`，保护 `_bench_bundle_eval.py <= 550L`）、`RV-469-16`
- **涉及文件**:
  - 新增 `` `python/synapse/bench/_four_track_probes.py` ``：实现 `evaluate_track1_geometry_probe()`（含规范球面/盒式 UV 与 `uv_stretch`）、`evaluate_synthetic_kinematics_and_volume_probe()`（`foot_sliding_cm`, `bone_length_drift_pct`, `volume_breathing_pct`, 显式标 `kinematics_probe_mode="synthetic_self_probe"`）及 `evaluate_video_depth_probe()`（单目逆深度结构残差实算 `depth_rmse_m`，严禁抄写 GT）；
  - 修改 [`scripts/run_4track_baseline.py`](../../../scripts/run_4track_baseline.py)：接入 `_four_track_probes.py`；新增 `--strict-coverage`（默认 `True`）与 `--allow-partial`；在 `strict_coverage=True` 且 `comparison.incomplete` 时抛出 `QualityGateError (ExitCode 40)`；
  - 修改 [`python/synapse/bench/compare.py`](../../../python/synapse/bench/compare.py)：仅确认并补充缺失指标时的结构化诊断透传（零破坏 `4track.v2` Schema）；
  - 新增 `` `tests/test_eval_4track_coverage.py` ``：验证 `run_4track_baseline.py --limit 6` 达到 `14/14` (`coverage_ratio == 1.0`, `missing_metrics == []`)、`mock_perturbed` 在 5 项新指标上严格差于 `mock_clean`、缺失任意指标时 `--strict-coverage` 返回 `ExitCode 40` 而 `--allow-partial` 返回 `0`。
- **锁步核验**: [`tests/test_m90_anticheat_gates.py`](../../../tests/test_m90_anticheat_gates.py)（不修改已入库 `leaderboard.json` 真实行断言）、[`tests/test_td04_module_splits.py`](../../../tests/test_td04_module_splits.py)（确认 `_bench_bundle_eval.py <= 550L`）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run mypy --strict python/synapse/bench/_four_track_probes.py python/synapse/bench/compare.py scripts/run_4track_baseline.py tests/test_eval_4track_coverage.py
  PYTHONPATH=python python3 tools/import_dag_guard.py --check
  uv run pytest tests/test_eval_4track_coverage.py tests/test_m90_anticheat_gates.py tests/test_td04_module_splits.py -q
  ```
- **Done Definition**:
  - [ ] `run_4track_baseline.py --limit 6 --output-dir /tmp/ev01_check --json` 输出 `coverage_ratio == 1.0` 且 `missing_metrics == []`；
  - [ ] `mock_clean` 与 `mock_perturbed` 在 5 项补齐指标上呈真实可区分的单调差值，且显式标注 `probe_mode`；
  - [ ] `_bench_bundle_eval.py <= 550 LOC` 且 `test_m90_anticheat_gates.py` 100% 绿灯。

<a id="pr-ev02"></a>
#### `PR-EV02`: 新增 Tier-1 三模块 10 项精细评测指标与独立专域阈值表
- **分支**: `feat/ev02-tier1-fine-grained-metrics` · **前置**: `c03fec3` · **预估规模**: ~460 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-03`（不污染基础 4 档必填键）、`RV-469-12`（分拆 3 个轻模块避免千行膨胀）、`RV-469-14`（精确数学公式与边界防护）
- **涉及文件**:
  - 新增 `` `python/synapse/metrics/face_detail_4k.py` ``：实现 `compute_identity_drift_core_vs_blind`、`compute_hf_micro_detail_snr`、`compute_albedo_hf_leak_ratio`、`compute_uv_seam_sss_chromatic_err`（并在 [`metrics/face_texture.py`](../../../python/synapse/metrics/face_texture.py) 薄再导出）；
  - 新增 `` `python/synapse/metrics/couture_optics.py` ``：实现 `compute_transmission_dispersion_energy_err`、`compute_anisotropy_direction_consistency`（并在 [`couture/bench.py`](../../../python/synapse/couture/bench.py) 薄再导出）；
  - 新增 `` `python/synapse/metrics/dynamic_4d.py` ``：实现 `compute_dynamic_cloth_penetration_mm`、`compute_hair_temporal_flicker_score`、`compute_multi_subject_clearance_err_mm`、`compute_viseme_jaw_consistency`（并在 [`metrics/motion_fidelity.py`](../../../python/synapse/metrics/motion_fidelity.py) 薄再导出）；
  - 修改 [`python/synapse/metrics/profiles.py`](../../../python/synapse/metrics/profiles.py)：将 10 项指标登记至 `_METRIC_DIRECTIONS`，新增独立字典 `FACE_GEN_4K_THRESHOLDS`、`COUTURE_OPTICS_THRESHOLDS`、`DYNAMIC_4D_THRESHOLDS` 与 `get_domain_thresholds()`（**零改动 `TRACK_B_VIDEO`/`TRACK_A_ASSET`/`RSI_PROMOTION`/`RSI_PROMOTION_TARGET`**）；
  - 新增 `` `tests/test_eval_tier1_metrics.py` ``：验证 10 项指标纯 NumPy（断言 `sys.modules` 无 `torch`/`scipy`）、空掩码退码 `10`、退化梯度严格单调与通用 `evaluate_bundle(strict_coverage=True)` 零回归。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run mypy --strict python/synapse/metrics/face_detail_4k.py python/synapse/metrics/couture_optics.py python/synapse/metrics/dynamic_4d.py python/synapse/metrics/profiles.py tests/test_eval_tier1_metrics.py
  PYTHONPATH=python python3 tools/import_dag_guard.py --check
  uv run pytest tests/test_eval_tier1_metrics.py tests/test_profiles_doc_sync.py tests/test_m90_02_full_metrics_and_strict_gates.py -q
  ```
- **Done Definition**:
  - [ ] 全部 10 项指标满足 [DESIGN §3](../../DESIGN_EVAL_CAPABILITY_EXPANSION.md#3-tier-1-十项精细评测指标数学规约与专域门禁-pr-ev02) 数学契约且零 `torch`/`scipy` 导入；
  - [ ] `test_profiles_doc_sync.py` 与既有 `evaluate_bundle(strict_coverage=True)` 测试 100% 绿灯；
  - [ ] `import_dag_guard.py --check` 0 告警。

<a id="pr-ev03"></a>
#### `PR-EV03`: Tier-1 双空间 `DecontamLock` 下沉消环与可控缺陷工厂 (`synapse.bench.defect_synth`)
- **分支**: `feat/ev03-tier1-decontam-and-defect-synth` · **前置**: `c03fec3` · **预估规模**: ~500 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-02`（下沉至 Tier-1 彻底消除 `bench ↔ training` 环）、`RV-469-04`（`dist < 6` + 双 `hash_space` + `parent_task_id` + `verify_decontam_lock` 兼容）、`RV-469-09`（复用 `recon/geometry/defects.py`）
- **涉及文件**:
  - 新增 `` `python/synapse/models/decontam.py` ``（**Tier 1**）：承载 `HashSpace`、`DecontamLockEntry`（增可选 `hash_space="geometry_3d"`, `parent_task_id=None`）、`DecontamLock`（按 `hash_space` 隔离查重 `dist < hamming_threshold`, `ignore_task_ids`）、`hamming_distance_hex64`、纯 NumPy 2D DCT `compute_image_simhash64`、`MODEL_FAMILY_MAP`、`resolve_model_family`、`assert_no_same_family_judge`；
  - 修改 [`python/synapse/training/quad_corpus_ingestor.py`](../../../python/synapse/training/quad_corpus_ingestor.py)：改为从 `synapse.models.decontam` 导入并原位再导出 `DecontamLock` / `DecontamLockEntry` / `hamming_distance_hex64` / `load_decontam_lock`（100% 向后兼容）；
  - 修改 [`scripts/verify_decontam_lock.py`](../../../scripts/verify_decontam_lock.py)：保持 `recon-bench-v1` (24) 与 `face-tex-bench-v2` (28) 1:1 校验不变，并对新增锁域执行格式与非伪哈希检查；
  - 新增 `` `python/synapse/bench/defect_synth.py` ``（**Tier 3，零导入 `training`/`rsi`/`rl`**）：确定性 4 域 × 3 档（`mild`/`medium`/`severe`）可控缺陷注入，几何域复用 [`recon/geometry/defects.py:extract_defect_face_mask`](../../../python/synapse/recon/geometry/defects.py#L50) 生成 `DefectAnnotation3D`，输出中性 JSONL 契约供 `jev_defect_factory` 单向消费；
  - 新增 `` `tests/test_defect_synth.py` ``：覆盖同种子位级复现、3 档单调退化、双 `hash_space` 隔离、`parent_task_id` 防自杀、训练集撞库抛 `RewardHackingError(60)` 与 `import_dag_guard` 零环。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run mypy --strict python/synapse/models/decontam.py python/synapse/bench/defect_synth.py python/synapse/training/quad_corpus_ingestor.py scripts/verify_decontam_lock.py tests/test_defect_synth.py
  PYTHONPATH=python python3 tools/import_dag_guard.py --check
  PYTHONPATH=python python3 scripts/verify_decontam_lock.py --json
  uv run pytest tests/test_defect_synth.py tests/test_m89_01_license_and_manifests.py tests/test_m89_05_face_tex_manifest_and_trackb.py tests/test_jev_defect_factory.py -q
  ```
- **Done Definition**:
  - [ ] `import_dag_guard.py --check` 0 越层、0 SCC 循环（`bench` 零导入 `training`）；
  - [ ] `defect_synth` 4 域 × 3 档严格单调且同种子 100% 可复现；
  - [ ] `verify_decontam_lock.py` 与既有 `M89`/`jev_defect_factory` 单测全绿。

<a id="pr-ev06a"></a>
#### `PR-EV06A` (`= PR-NB01`): Nano Banana 3 Web 入库体检、`.gitignore` 补丁与 ToS 反蒸馏守卫
- **分支**: `feat/ev06a-nb3-web-ingest-and-tos-guard` · **前置**: `PR-EV03` · **预估规模**: ~440 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-02`（复用 Tier-1 `models/decontam.py` 零环）、`RV-469-06`（补 `.gitignore` + `training_allowed=False` + `_license_guard.py` 拦截 `ai_generated_web`）、`RV-469-10`（纯 stdlib PNG 解码 + 零误报假棋盘格检测）
- **涉及文件**:
  - 修改 [`.gitignore`](../../../.gitignore)：新增 `data/benchmarks_staging/` 与 `outputs/`；
  - 新增 `` `python/synapse/bench/web_data_ingest.py` ``（**Tier 3**）：实现 `WebSynthSampleV1`（强校验 `is_synthetic_web=True`, `eval_allowed=True`, `training_allowed=False`, 禁止 `target_benchmark="track_b_real_capture"`）、纯 stdlib `decode_png_strict()`（支持 8/16-bit RGB/RGBA 与 5 种 PNG 滤镜，拦截伪后缀 JPEG/截断/低分辨率 `2K < 1536` / `4K < 3072`）、零误报 `detect_fake_alpha_checkerboard()`（对纯色 `#808080`/`#181818` 棚底 0 误报，对无透明通道或边界双灰周期格退码 `10`）、经 Tier-1 `compute_image_simhash64()` 在 `image_perceptual_2d` 空间执行 `dist < 6` 查重（撞库抛 `RewardHackingError(60)`）；
  - 新增 `` `scripts/ingest_web_eval_assets.py` ``：支持 `--staging-dir`, `--lock-path`, `--out-manifest`, `--write-lock`, `--json`，输出纯 JSON 与确定性退出码 `0/10/20/60`；
  - 修改 [`python/synapse/training/_license_guard.py`](../../../python/synapse/training/_license_guard.py)：将 `nano_banana_3_web` / `ai_generated_web` / `google_ai_studio_web` / `gemini_web` 纳入无条件训练/蒸馏拦截集（`ExitCode 10`）；
  - 新增 `` `tests/test_web_data_ingest.py` ``：覆盖纯 stdlib PNG 解码（无 Pillow 场景）、伪棋盘格拒收（`10`）、纯色 `#808080`/`#181818` 合法放行（`0`）、冒充 Track B 拒收（`10`）、2D `SimHash64` 撞库（`60`）、`_license_guard.py` 拦截 `nano_banana_3_web` 进入 LoRA/DPO/GRPO 训练集（`10`）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run mypy --strict python/synapse/bench/web_data_ingest.py scripts/ingest_web_eval_assets.py python/synapse/training/_license_guard.py tests/test_web_data_ingest.py
  PYTHONPATH=python python3 tools/import_dag_guard.py --check
  uv run pytest tests/test_web_data_ingest.py tests/test_hymotion_license_firewall.py tests/test_commercial_firewall_e2e.py -q
  ```
- **Done Definition**:
  - [ ] `.gitignore` 已屏蔽 `data/benchmarks_staging/` 与 `outputs/`；
  - [ ] 伪棋盘格/低分辨率/冒充 Track B 精准退码 `10`，2D `SimHash64` `dist < 6` 精准退码 `60`，纯色棚拍底 0 误报；
  - [ ] `ai_generated_web` / `nano_banana_3_web` 在 `commercial_only=True/False` 下均被 `_license_guard.py` 拦截退码 `10`。

---

### Wave E2：不可变侧清单自动化数据集渲染与生成式压力探针（`ubuntu24` + GPU 渲染）

<a id="pr-ev04a"></a>
#### `PR-EV04A`: 补齐 `ReconBench` `24/24` 环绕视频哈希与 `Domain` 四品类商用扩展侧清单
- **分支**: `feat/ev04a-recon-orbit-videos-and-domain-ext` · **前置**: `c03fec3` · **预估规模**: ~420 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-05`（保持原 `*_suite_v1.json == 8` 与 `manifest_v1.json == 24` 零破坏）、`RV-469-13`（从原超载 `PR-EV04` 拆出独立静态 3D PR）
- **涉及文件**:
  - 修改 [`scripts/build_recon_bench_dataset.py`](../../../scripts/build_recon_bench_dataset.py)：完善 `60f` 环绕视频生成与 `orbit_video_sha256` 回填，增加 `--verify-orbit-hashes` 校验模式（缺失/失配退码 `20`）；
  - 更新 [`benchmarks/recon_bench/manifest_v1.json`](../../../benchmarks/recon_bench/manifest_v1.json)：原地回填 `24/24` 非空 `orbit_video_sha256`（保持 `24` 资产与现有 `gt_mesh_sha256`/`simhash64` 零变更）；
  - 新增 4 份增量商用扩展侧清单 `` `benchmarks/recon_bench/domains/{hair,apparel,footwear,jewelry}_suite_ext_v1.json` ``（全部 `commercial_allowed=True`，保持原有 `*_suite_v1.json` 8 资产不可变）；
  - 新增 `` `tests/test_ev04a_recon_orbit_and_domain_ext.py` ``：验证 `24/24` `orbit_video_sha256` 非空且符合 64-hex、`verify_decontam_lock.py` 通过、4 份扩展侧清单可由 `domain_recon_bench` 加载并通过商用 SPDX 校验。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  PYTHONPATH=python python3 scripts/verify_decontam_lock.py --json
  uv run pytest tests/test_ev04a_recon_orbit_and_domain_ext.py tests/test_m89_04_recon_orbit_and_domain_assets.py tests/test_recon_bench_catalog.py -q
  ```
- **Done Definition**:
  - [ ] `benchmarks/recon_bench/manifest_v1.json` 达到 `24/24` 非空 64-hex `orbit_video_sha256`；
  - [ ] 既有 `test_m89_04_recon_orbit_and_domain_assets.py` 与 `verify_decontam_lock.py` 100% 绿灯。

<a id="pr-ev04b"></a>
#### `PR-EV04B`: 新增 `MotionBench` `CC0/Apache-2.0` 全商用侧清单与视频哈希补齐
- **分支**: `feat/ev04b-motion-commercial-subset-and-sha` · **前置**: `c03fec3` · **预估规模**: ~420 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-05`（保护原 22 片段 `manifest_v1.json` 及其 `test_m89_01:75,126` `commercial_all == []` 锁步断言）、`RV-469-13`
- **涉及文件**:
  - 修改 [`scripts/build_motion_bench_dataset.py`](../../../scripts/build_motion_bench_dataset.py) 与 [`scripts/run_motion_bench.py`](../../../scripts/run_motion_bench.py)：支持 `--extra-manifest` 合并加载商用侧清单，并支持生成/校验 `video_sha256`；
  - 新增 `` `benchmarks/motion_bench/manifest_commercial_v1.json` ``：基于 `Apache-2.0` `Humanoid-53` / `CC0` 开源动捕配方构建 8+ 条全商用授权（`commercial_allowed=True`、`license ∈ {"Apache-2.0", "CC0-1.0"}`、零 Mixamo 骨架）重渲片段并锁定 `video_sha256`；
  - 新增 `` `tests/test_ev04b_motion_commercial_subset.py` ``：验证商用侧清单经 `select_clips(commercial_only=True)` 100% 放行、无 Mixamo 污染、且原 `manifest_v1.json` 22 片段与 `test_m89_01`/`test_m89_06` 零破坏。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run pytest tests/test_ev04b_motion_commercial_subset.py tests/test_m89_01_license_and_manifests.py tests/test_m89_06_motion_and_downstream_fixtures.py tests/test_motion_bench_runner.py -q
  ```
- **Done Definition**:
  - [ ] `manifest_commercial_v1.json` 全量满足 `commercial_allowed == True`、非空 `video_sha256` 与零 Mixamo；
  - [ ] `test_m89_01` 与 `test_m89_06` 100% 绿灯。

<a id="pr-ev05"></a>
#### `PR-EV05`: 基于 `GNM-v3` (`Apache-2.0`) 的全商用人脸自动扩增工厂 (`Track A-Plus` 侧清单)
- **分支**: `feat/ev05-gnm-track-a-plus-factory` · **前置**: `PR-EV03` · **预估规模**: ~450 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-04`（独立锁域 `"face-tex-track-a-plus-v1"`）、`RV-469-05`（保持 28 例 `manifest_v2.json` 不可变，保护 `test_m89_05:76,109,287`）
- **涉及文件**:
  - 修改 [`scripts/build_face_tex_bench_dataset.py`](../../../scripts/build_face_tex_bench_dataset.py) 与 [`python/synapse/bench/face_tex_rig.py`](../../../python/synapse/bench/face_tex_rig.py)：新增 `--build-track-a-plus` 模式，以 `Apache-2.0` `Google GNM-v3` + `CC0` `MPFB2` 为基底，参数化采样 Fitzpatrick `I–VI`（每型 4 例，共 24 例）、雀斑/胡茬/皱纹/油光及虚拟遮挡（眼镜/帽子/刘海），强制 `views_eval/` 视角夹角 `>= 20.0°`（`NEG-FT08`）并支持 `fulgur`/`caelum-core` 双渲染器；
  - 新增 `` `benchmarks/face_tex_bench/manifest_track_a_plus_v1.json` ``（24 例全商用 `commercial_allowed=True`，含真实 `compute_face_asset_simhash64` 指纹），同步在 [`data/manifests/decontam_simhash.lock.json`](../../../data/manifests/decontam_simhash.lock.json) 新增 `"face-tex-track-a-plus-v1"` 锁域（24 条，与原 52 条均满足 `dist >= 6`）；
  - 新增 `` `tests/test_ev05_gnm_track_a_plus.py` ``：验证 24/24 商用授权、Fitzpatrick `I–VI` 均衡分布、`min_view_separation_deg >= 20.0`、76 条 `SimHash64` 两两分离 `>= 6` 与 `verify_decontam_lock.py` 全绿。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  PYTHONPATH=python python3 scripts/verify_decontam_lock.py --json
  uv run pytest tests/test_ev05_gnm_track_a_plus.py tests/test_m89_05_face_tex_manifest_and_trackb.py tests/test_face_tex_gnm_bench.py -q
  ```
- **Done Definition**:
  - [ ] `manifest_track_a_plus_v1.json` 含 24 例 `Apache-2.0` 商用人脸、`min_view_separation_deg >= 20.0°`；
  - [ ] `decontam_simhash.lock.json` 通过 `verify_decontam_lock.py` 且既有 28 例 `test_m89_05` 全绿。

<a id="pr-ev06b"></a>
#### `PR-EV06B`: 生成式大模型 API 压力探针构建器 (`scripts/generate_eval_probes.py`)
- **分支**: `feat/ev06b-api-generative-eval-probes` · **前置**: `PR-EV03` · **预估规模**: ~400 行 · **工时**: 1.0d
- **解决评审缺陷**: `RV-469-05`（产出独立侧清单 `manifest_probes_v1.json`）、`RV-469-11`（仅路由 `ProviderRouter` 已注册商用模型 `wan4_open`/`flux`，读取 `google_flow_prompts.yaml`）
- **涉及文件**:
  - 新增 `` `scripts/generate_eval_probes.py` ``：读取 [`benchmarks/motion_bench/google_flow_prompts.yaml`](../../../benchmarks/motion_bench/google_flow_prompts.yaml) 中 `G01_flow_studio_walk..G04_flow_boxing_combo`，经 [`ProviderRouter`](../../../python/synapse/orchestration/provider_router.py) 路由已注册商用模型（`wan4_open` / `wan21` + `flux`，支持 `--serving-url` 与 `--dry-run-offline` CPU 夹具模式），强校验 $T=4k+1$、`Holdout-CV >= 15°`、双空间 `SimHash64` 去重，输出 `` `benchmarks/motion_bench/manifest_probes_v1.json` ``（强制 `is_synthetic_probe=True`, `source_provenance="ai_generated_api"`）；
  - 新增 `` `tests/test_generate_eval_probes.py` ``：覆盖 `--dry-run-offline --json` CPU 全绿、非 $4k+1$ 帧长退码 `10`、`Holdout < 15°` 退码 `10`、缺 Serving 端点非 dry-run 退码 `30`、`SimHash64` 撞库退码 `60`。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run mypy --strict scripts/generate_eval_probes.py tests/test_generate_eval_probes.py
  uv run pytest tests/test_generate_eval_probes.py tests/test_commercial_firewall_e2e.py -q
  ```
- **Done Definition**:
  - [ ] `--dry-run-offline --json` 纯 CPU 全绿产出合规 `manifest_probes_v1.json`；
  - [ ] 缺失实时端点精确退码 `30`，违背 $T=4k+1$ 或 `Holdout < 15°` 精确退码 `10`。

---

### Wave E3：四套盲区端到端评测器与防作弊门禁合流（`ubuntu24` CPU 闭环）

<a id="pr-ev07"></a>
#### `PR-EV07`: Tier-3 `Couture S1→S6 E2E` 评测器 & `HairGroom` 神经曲线协议修复
- **分支**: `feat/ev07-couture-e2e-and-hairgroom-curves` · **前置**: `PR-EV02`, `PR-EV04A`, `PR-EV06A` · **预估规模**: ~480 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-02`（严格落位 Tier-3 `bench/couture_e2e_bench.py`）、`RV-469-07`（修复 `orchestrator.py` 将 `hairstep` 错路由至 `/v1/trellis` 并补齐 `StrandCurveBundle` 反序列化与商用门禁）
- **涉及文件**:
  - 新增 `` `python/synapse/bench/couture_e2e_bench.py` ``（**Tier 3**）与 `` `scripts/run_couture_e2e_bench.py` ``：串联 S1 参考构图 → S2 抠像 Alpha 残留（支持 NB3 Native Alpha 真值对比）→ S3 部件流形（复用 `couture/bench.py`）→ S4 去光照与 `couture_optics.py`（`transmission_dispersion_energy_err`, `anisotropy_direction_consistency`）→ S5 人体槽位穿模深度（`<= 1.0 mm`）→ S6 双渲染器重渲染分与 `G-CHS-01..06` 汇总；支持 `--mode fast|replay --json --write-baseline --baseline`；
  - 修改 [`python/synapse/recon/domains/orchestrator.py`](../../../python/synapse/recon/domains/orchestrator.py)：修复 `_resolve_domain_serving_endpoint()` 识别 `hairstep` / `strand` 模型（不再静默落入 `/v1/trellis`），补齐 `strand_curves`/`root_uvs` 反序列化为 `StrandCurveBundle`；
  - 修改 [`python/synapse/bench/domain_recon_bench.py`](../../../python/synapse/bench/domain_recon_bench.py)：接通 `HairGroomPack` 曲线/发片双输出与 `hair_temporal_flicker_score`，并在 `commercial_only=True` 阻断 `hairstep_strand_v1`（退码 `10`）；
  - 新增 `` `tests/test_couture_e2e_bench.py` ``：覆盖 S1–S6 全链 CPU `fast < 15s`、透明材质烤灰拦截、槽位穿模 `> 1.0 mm` 拦截、`hairstep` 路由与商用拦截及曲线反序列化。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run mypy --strict python/synapse/bench/couture_e2e_bench.py scripts/run_couture_e2e_bench.py python/synapse/recon/domains/orchestrator.py tests/test_couture_e2e_bench.py
  PYTHONPATH=python python3 tools/import_dag_guard.py --check
  uv run pytest tests/test_couture_e2e_bench.py tests/test_rfc0120_couture_and_viseme.py tests/test_m90_04_morph_couture_justfile.py tests/test_domain_recon_bench_and_flywheel.py -q
  ```
- **Done Definition**:
  - [ ] `import_dag_guard.py --check` 0 越层/0 环；
  - [ ] `run_couture_e2e_bench.py --mode fast --json` `< 20s` 全绿并完整输出 S1–S6 归因；
  - [ ] `HairGroom` 远端路由不再误发 `/v1/trellis` 且 `commercial_only=True` 严格阻断 `hairstep_strand_v1`。

<a id="pr-ev08a"></a>
#### `PR-EV08A`: `GenTex-Bench` (`R6a/R6b/R6c` 三路消融) & `Jev-Eval-Bench` NB3 人脸成对桥接
- **分支**: `feat/ev08a-gentex-bench-and-jev-face-bridge` · **前置**: `PR-EV02`, `PR-EV05`, `PR-EV06A` · **预估规模**: ~480 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-05`（独立 `gentex_recipes_v1.yaml` 保护 `test_face_tex_ablation_v2:42`）、`RV-469-08`（成对 `(clean=0, defect=1)` 桥接防 `compute_binary_auroc` 单类崩溃）、`RV-469-12`（独立 `gen_tex_bench.py` 零膨胀 1,989L `face_tex_ablation.py`）、`RV-469-13`（拆分原超载 `PR-EV08`）
- **涉及文件**:
  - 新增 `` `benchmarks/face_tex_bench/gentex_recipes_v1.yaml` ``：声明 `R6_generative_4k_hf` 三路子配方（`R6a_full_repaint` / `R6b_hard_mask_inpaint` / `R6c_4k_hf_residual`）；
  - 新增 `` `python/synapse/bench/gen_tex_bench.py` ``（**Tier 3**）与 `` `scripts/run_gentex_bench.py` ``：在隔离新视角 × 新光场 3D 重渲染下执行 `R6a/R6b/R6c` 消融，调用 `face_detail_4k.py` 4 项指标验证“整图重绘被 `identity_drift_core_vs_blind` 惩罚、盲区 Inpaint 满足 `visible_protect_delta_e00 <= 1.5`、高频残差注入提升 `hf_micro_detail_snr` 且 `albedo_hf_leak_ratio <= 0.20`”；
  - 修改 [`python/synapse/bench/jev_eval_bench.py`](../../../python/synapse/bench/jev_eval_bench.py)：新增 `build_face_jev_eval_bundle_from_web_samples()`，强制成对加载 `(clean_ref.png → label=0, defect_sample.png → label=1)` 经 [`FaceJevCritic`](../../../python/synapse/inspect/face_jev_critic.py) 评分（CPU 模式标 `production_eligible=False`，并调用 Tier-1 `assert_no_same_family_judge()` 拦同族 VLM 自评）；
  - 新增 `` `tests/test_gentex_and_jev_face_bridge.py` ``：覆盖 `R6a/R6b/R6c` 三路消融排序断言、单类无负例拦截、同族 VLM（`nano_banana_3_web` vs `gemini-4-pro`）退码 `40` 与既有 `test_face_tex_ablation_v2.py` / `test_jev_eval_bench.py` 全绿。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run mypy --strict python/synapse/bench/gen_tex_bench.py scripts/run_gentex_bench.py python/synapse/bench/jev_eval_bench.py tests/test_gentex_and_jev_face_bridge.py
  PYTHONPATH=python python3 tools/import_dag_guard.py --check
  uv run pytest tests/test_gentex_and_jev_face_bridge.py tests/test_face_tex_ablation_v2.py tests/test_jev_eval_bench.py tests/test_face_jev_and_report_v2.py -q
  ```
- **Done Definition**:
  - [ ] `run_gentex_bench.py --mode fast --json` `< 20s` 全绿且三路消融符合预期物理排序；
  - [ ] NB3 人脸困难负例通过成对桥接无 `compute_binary_auroc` 崩溃，且同族 VLM 自评精准退码 `40`；
  - [ ] `face_tex_ablation.py` 与 `test_face_tex_ablation_v2.py` 零回归。

<a id="pr-ev08b"></a>
#### `PR-EV08B`: `Dynamic4D-Bench` 人体-服饰-表情-毛发联合耦合评测器
- **分支**: `feat/ev08b-dynamic-4d-coupled-bench` · **前置**: `PR-EV01`, `PR-EV02`, `PR-EV04B`, `PR-EV06B` · **预估规模**: ~480 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-13`（拆分原超载 `PR-EV08`）、`RV-469-02`（严守 Tier-3 无 `training`/`rl`/`rsi` 导入）
- **涉及文件**:
  - 新增 `` `python/synapse/bench/dynamic_4d_bench.py` ``（**Tier 3**）与 `` `scripts/run_dynamic_4d_bench.py` ``：耦合人体骨骼动作（复用 `HY-Motion` / `Apache-2.0` 运动学序列）+ 开放壳服饰网格 + `GNM-v3` 15-Viseme/动态皱纹 + `HairGroom` 曲线/发片，联合计算 `dynamic_4d.py` 4 项指标 + `foot_sliding_cm` + `fulgur` vs `caelum-core` 双渲染器一致度；所有 `HY-Motion` 衍生场景强标 `commercial_allowed=False` / `training_allowed=False`；支持 `--mode fast|replay --json --write-baseline --baseline`；
  - 新增 `` `tests/test_dynamic_4d_bench.py` ``：覆盖 CPU `fast`（17 帧 $T=4k+1$）`< 15s` 全链、服饰穿模注入被 `dynamic_cloth_penetration_mm` 精确检出（退码 `40`）、发丝闪烁与口型不同步退化检出、双渲染器偏移告警与 `NEG-HM01` 标记继承。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run mypy --strict python/synapse/bench/dynamic_4d_bench.py scripts/run_dynamic_4d_bench.py tests/test_dynamic_4d_bench.py
  PYTHONPATH=python python3 tools/import_dag_guard.py --check
  uv run pytest tests/test_dynamic_4d_bench.py tests/test_hymotion_composable_fusion.py -q
  ```
- **Done Definition**:
  - [ ] `run_dynamic_4d_bench.py --mode fast --json` `< 15s` 全绿；
  - [ ] 注入穿模/闪烁/口型错位分别被对应指标门禁精准拦截（退码 `40`）。

<a id="pr-ev09"></a>
#### `PR-EV09`: `RSI-Flywheel-Eval` 顶层闭环编排、`NEG-EV01..05` 负向门禁集与 `justfile` 统一扩展
- **分支**: `feat/ev09-rsi-flywheel-eval-and-anticheat` · **前置**: `PR-EV03`, `PR-EV06A`, `PR-EV06B`, `PR-EV07`, `PR-EV08A`, `PR-EV08B` · **预估规模**: ~420 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-02`（顶层脚本编排彻底避免 `bench ↔ rsi ↔ rl` 环）、`RV-469-14`（全矩阵校验 `MODEL_FAMILY_MAP`）、`RV-469-17`（全脚本 `--json` 与确定性退出码）
- **涉及文件**:
  - 新增 `` `scripts/run_rsi_flywheel_eval.py` ``：串联 `defect_synth`（3 档池）→ L1 确定性修复 → [`RLRSIClosedLoopOrchestrator`](../../../python/synapse/rl/orchestrator.py) / `Flow-GRPO` → [`evaluate_monotonic_promotion`](../../../python/synapse/rsi/promotion_gate.py)，输出多轮单调曲线、`>= 20%` L0 黄金锚点审计与退化回滚验证（支持 `--mode fast|replay --json`）；
  - 修改 [`justfile`](../../../justfile)：新增 5 条统一 `--json` 快捷入口：`web-eval-ingest`、`gen-tex-bench-fast`、`couture-e2e-bench`、`dynamic-4d-bench`、`rsi-flywheel-eval`；
  - 新增 `` `tests/test_eval_expand_anticheat_gates.py` ``：全量固化 **`NEG-EV01 ~ NEG-EV05`** 与 **`NEG-WEB01 ~ NEG-WEB05`**（覆盖 `MODEL_FAMILY_MAP` 跨族/同族判定、缺指标退码 `40`、ToS 训练阻断退码 `10`、双空间 `SimHash64` `dist < 6` 退码 `60`、AI 图冒充 Track B 退码 `10`、RSI 退化触发回滚与黄金锚点比例 `< 20%` 拒收）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint
  uv run mypy --strict scripts/run_rsi_flywheel_eval.py tests/test_eval_expand_anticheat_gates.py
  PYTHONPATH=python python3 tools/import_dag_guard.py --check
  PYTHONPATH=python python3 tools/wire_guard.py --check
  uv run pytest tests/test_eval_expand_anticheat_gates.py tests/test_m90_anticheat_gates.py tests/test_rl_closed_loop_orchestrator.py tests/test_rsi_promotion_gate.py -q
  ```
- **Done Definition**:
  - [ ] `NEG-EV01..05` 与 `NEG-WEB01..05` 全部负向用例 100% Fail-Closed；
  - [ ] 新增 5 条 `just` 命令全部纯 CPU `< 30s` 通过且输出纯 JSON stdout。

---

### Wave E4：多机实卡标定与真基线封板（`Colab` + `win-dev` + `ubuntu24`）

<a id="pr-ev10"></a>
#### `PR-EV10` (`= PR-NB04`): 全量真卡评测跑批、缺失基线 JSON 固化与锁步更新
- **分支**: `chore/ev10-real-gpu-baselines-seal` · **前置**: `Wave E1–E3` 全部合入 · **预估规模**: ~380 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-469-05`（锁步更新 `test_m90_anticheat_gates.py:552-555`）、`RV-469-17`、`RV-469-18`
- **执行调度（遵循 `AGENTS.md` 多机分工与 `synapse-colab-testing`）**:
  1. **Colab GPU (`L4` / `A100`)**（协同 `M90-06` 窗口，严格在 `try...finally` 内释放并核验 `Active assignments: 0`）：
     - 跑批固化缺失真基线 JSON：`` `benchmarks/couture_bench/baseline_v1.json` ``、`` `benchmarks/jev_eval_bench/baseline_v1.json` ``（3D 网格盲测）与 `` `benchmarks/jev_eval_bench/baseline_face_v1.json` ``（含 NB3 `batch_nb3_pilot_v1` 人脸困难负样本 + 非同族校准 VLM）、[`benchmarks/face_tex_bench/baseline_v2.json`](../../../benchmarks/face_tex_bench/baseline_v2.json)（增补 GPU / `GenTex R6` 轨）、[`benchmarks/motion_bench/baseline_v1.json`](../../../benchmarks/motion_bench/baseline_v1.json)（商用子集与全量行）及 `` `benchmarks/dynamic_4d_bench/baseline_v1.json` ``；
     - 重跑 [`scripts/run_4track_baseline.py`](../../../scripts/run_4track_baseline.py) 固化 [`data/baselines/synapse_bench_4track/leaderboard.json`](../../../data/baselines/synapse_bench_4track/leaderboard.json) 的 `coverage_ratio = 1.0`、`strict_coverage = true` 与真实 GPU 模型行（严守 `4track.v2` 双区隔离）。
  2. **`win-dev` 物理 GPU**：抽样执行 `fulgur`（Vulkan/D3D12）vs `caelum-core`（CUDA/OptiX）跨渲染器一致性实机校验（`ReconBench` / `FaceTexBench Track A-Plus` / `Dynamic4D`）。
  3. **`ubuntu24` 终审封板**：
     - 锁步更新 [`tests/test_m90_anticheat_gates.py`](../../../tests/test_m90_anticheat_gates.py)（L552-555 由 `real_models == []` 升级为断言“存在合法非 Mock 实卡行且 `mock_clean` 仍被隔离于 `mock_references`”）；
     - 回写 [DESIGN_EVAL_CAPABILITY_EXPANSION.md](../../DESIGN_EVAL_CAPABILITY_EXPANSION.md) `§0` 现状看板为真实实测证据，升格 [SYN-RFC-0076](../../SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md) 状态为 `Implemented`，同步 [`docs/plans-and-audits-index.md`](../../plans-and-audits-index.md) 与 [`docs/IMPLEMENTATION_PLAN.md`](../../IMPLEMENTATION_PLAN.md)。
- **Done Definition**:
  - [ ] 全部 6 套缺失/增量基线 JSON 落地，携带完整 `git_sha`、`timestamp_utc`、`hardware`、`is_mock`、`source_provenance`；
  - [ ] `leaderboard.json` 达到 `coverage_ratio == 1.0`、`missing_metrics == []` 且 `test_m90_anticheat_gates.py` 全绿；
  - [ ] Colab 核验 `Active assignments: 0`，`ubuntu24` 全仓静态门禁与全量单测 100% 绿灯。

---

## §4 统一验收门禁清单 (`ubuntu24` PR 合入必跑 · 已修复 `RV-469-16` 路径错误)

```bash
# 1. 静态门禁、全作用域 DAG 拓扑、线格式、防污染锁与文档链接
just py-lint
uv run mypy --strict python/synapse python/dervgen_serving tests/ scripts/ tools/
PYTHONPATH=python python3 tools/import_dag_guard.py --check
PYTHONPATH=python python3 tools/wire_guard.py --check
PYTHONPATH=python python3 scripts/verify_decontam_lock.py --json
python3 scripts/check_doc_links.py

# 2. 阈值 SSOT、LOC 预算、商业防火墙、防作弊红线与领域回归单测
uv run pytest \
  tests/test_profiles_doc_sync.py \
  tests/test_td04_module_splits.py \
  tests/test_commercial_firewall_e2e.py \
  tests/test_m89_01_license_and_manifests.py \
  tests/test_m89_04_recon_orbit_and_domain_assets.py \
  tests/test_m89_05_face_tex_manifest_and_trackb.py \
  tests/test_m89_06_motion_and_downstream_fixtures.py \
  tests/test_m90_anticheat_gates.py \
  tests/test_m90_04_morph_couture_justfile.py \
  tests/test_rfc0120_couture_and_viseme.py \
  tests/test_face_tex_ablation_v2.py \
  tests/test_jev_eval_bench.py \
  -n auto -q

# 3. PR Fast Gate (<30s 确定性全链)
just recon-bench-fast
just face-tex-bench-v2-fast
just face-tex-bench-v2-gnm
just domain-recon-bench-fast
just couture-bench-fast
just synapse-bench-fast
# (PR-EV09 合入后追加执行)
# just gen-tex-bench-fast
# just couture-e2e-bench
# just dynamic-4d-bench
# just rsi-flywheel-eval
```

---

## §5 阶段性退出门禁与 Tier Q1 晋升边界

仅当 **`PR-EV01 ~ PR-EV10`（全部 13 张原子 PR）** 合入并同时满足以下 3 项硬性条件，方可封板 `SYN-RFC-0076` 为 `Implemented`：
1. **覆盖与实卡双达标 (`G-EV01/05/08`)**：`leaderboard.json` 达 `14/14` (`coverage_ratio == 1.0`)；`ReconBench` `24/24` 视频、`MotionBench` 商用侧清单、`GNM-v3 Track A-Plus` 24 例与 `couture`/`jev`/`GenTex`/`Dynamic4D` 真卡基线 JSON 全部落盘并过 `--baseline` 校验；
2. **防作弊与法律净室零漏洞 (`G-EV04/07`, `NEG-EV01..05`)**：`import_dag_guard.py --check` 0 越层/0 环；`MODEL_FAMILY_MAP` 跨族评委、双空间 `SimHash64` (`dist < 6`)、纯 stdlib 假棋盘格检测、`.gitignore` 隔离与 `_license_guard.py` 对 `ai_generated_web` / `HY-Motion` / `hairstep_strand_v1` 的训练拦截 100% 绿灯；
3. **三层文档与锁步零漂移**：`DESIGN_EVAL_CAPABILITY_EXPANSION.md §0` 看板回写实测证据，全仓 `just py-lint`、`mypy --strict`、`wire_guard.py --check`、`check_doc_links.py` 与 `test_profiles_doc_sync.py` 100% 绿灯，维持 `synapse` 单仓隔离不向跨仓扩散未验证契约。

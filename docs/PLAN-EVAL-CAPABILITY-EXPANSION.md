---
type: Implementation
title: "PLAN-EVAL-CAPABILITY-EXPANSION (v1.0): Synapse 全链路评估能力扩展、NB3 协同与 4D/RSI 闭环实施计划 (PR-EV01 ~ PR-EV10)"
description: "SYN-RFC-0076 (EvalExpand-v1) 的 Layer C 原子实施总计划。遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则与 5-Tier Import DAG，将评估扩展拆解为 4 个波次 (Waves E1–E4) 共 11 张单仓原子 PR，统筹合并 Nano Banana 3 Web 造数落盘 (PR-NB01..04) 与 4 轨道全覆盖、10 项 Tier-1 精细指标、四大自动化数据工厂、GenTex-Bench / Couture S1→S6 E2E / Dynamic4D-Bench / RSI-Flywheel-Eval 及双端真卡基线固化。"
tags: [synapse, plan, evaluation, benchmark, dataset, metrics, nano_banana_3, defect_synth, gentex_bench, dynamic_4d, rsi_flywheel]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: "2028-06-09T00:00:00Z"
related_repos: [synapse]
sources:
  - resource: "SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md"
    title: "SYN-RFC-0076 (EvalExpand-v1): 全链路评估能力扩展与协同评测规范"
  - resource: "guide-nano-banana3-web-eval-data-and-plan.md"
    title: "Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划"
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91 (v2.0): 全链路工程闭环与数据集建设总计划"
---
# PLAN-EVAL-CAPABILITY-EXPANSION (`v1.0`): Synapse 全链路评估能力扩展实施计划 (`PR-EV01 ~ PR-EV10`)

- **计划版本**: `v1.0`（承接 [SYN-RFC-0076 (`v1.0 · Draft`)](SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md)，并与 [Nano Banana 3 Web 评估手册](guide-nano-banana3-web-eval-data-and-plan.md) 的 `PR-NB01..04` 统一收口）
- **基线起点**: `dervgen/synapse` @ `origin/main`（`3d54905`，已合入 `M88–M91` CPU 闭环、`GNM-v3`、`HY-Motion 1.0` `SYN-RFC-0075` 及 `#465` Nano Banana 3 Web 指南）
- **协同边界**：严格正交于 `M90-06`（6 大现有榜单 GPU 基线固化）与 `M91-02/03`（Colab E1–E7 / Serving Parity 压测）；**零修改** `aether` / `fulgur` / `caelum-core` / `foundary`。
- **交付规模**: **4 个 Wave（`E1–E4`）· 11 张单仓原子 PR（每张净增代码控制于 `300–520` 行）**

> [!IMPORTANT]
> **执行铁律（对齐 `AGENTS.md` & `SYN-RFC-0076 §3.2`）**：
> 1. **Tier Q1 单仓隔离**：所有新增模块、指标、数据工厂、评测器与脚本 100% 收敛在 `synapse` 仓内，每个 PR 在独立 `git worktree` 开发并走 Squash Merge。
> 2. **5-Tier Import DAG 零越层**：纯数组光学/皮肤/运动指标放 Tier 1 `synapse.metrics`；`Couture S1→S6 E2E`、`GenTex-Bench`、`Dynamic4D-Bench`、`defect_synth`、`web_data_ingest` 放 Tier 3 `synapse.bench`（`synapse.couture` Tier 2 严禁顶层导入 `synapse.bench`；`bench` 与 `rsi` 严禁双向互导）。
> 3. **零重型核心依赖 (`R-PY-01`)**：[pyproject.toml](../pyproject.toml) 根依赖严守 `[numpy, pydantic]`；所有评测器具备纯 NumPy CPU `fast` 模式（`< 30s`）。
> 4. **文档链接卫生**：下文尚未创建的新文件路径均以反引号标注，确保 `scripts/check_doc_links.py` 始终 `0 broken`。

---

## §1 现状靶心盘点与 `PR-NB01..04` 统一映射

| 评测维度 | 当前主干实态 (`origin/main` 已实核) | 本计划目标状态 |
|---|---|---|
| **4-Track 指标覆盖** | [`leaderboard.json`](../data/baselines/synapse_bench_4track/leaderboard.json) `coverage_ratio = 0.642857`（`9/14`，缺 `uv_stretch`、`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct`、`depth_rmse_m`） | `PR-EV01` 修复后 **`14/14`（`coverage_ratio == 1.0`, `missing_metrics == []`）** |
| **精细域指标** | 缺人脸 4K 细节与核心区身份防漂移、缺高定折射色散/各向异性、缺 4D 穿模/发丝闪烁/多主体净空 | `PR-EV02` 在 Tier 1 `synapse.metrics` 新增 10 项纯 NumPy 指标并接入 `profiles.py` |
| **数据集 SHA 与授权** | `ReconBench` `0/24` `orbit_video_sha256`；`MotionBench` `0/22` `video_sha256` 且 `0/22` 商用（`G01–G04` 空缺）；`FaceTexBench-v2` Track B `0/8` 商用且 `0/8` 哈希 | `PR-EV03/04/05/06A/06B` 补齐四大自动化/Web 工厂、`SimHash64` 全局锁（现 `52` 条）与 `Track A-Plus` 24 例商用人脸 |
| **盲区 E2E 与基线** | 缺 `Couture S1→S6 E2E`、`GenTex-Bench`、`Dynamic4D-Bench`、`RSI-Flywheel-Eval`；缺 `couture_bench/baseline_v1.json` 与 `jev_eval_bench/baseline_v1.json` | `PR-EV07/08/09/10` 全部打通并通过实卡锚定真实非 Mock 基线 JSON |

### `PR-NB01..04`（Web 手册）↔ `PR-EV01..10` 统一映射表

- **`PR-NB01`**（Web NB3 数据体检与入库）→ **`PR-EV06A`**
- **`PR-NB02`**（4 轨道 `14/14` 修复 + 新增精细指标）→ **`PR-EV01` + `PR-EV02`**
- **`PR-NB03`**（`GenTex-Bench` + `Couture S1→S6` + `Jev` 困难负样本）→ **`PR-EV07` + `PR-EV08`**
- **`PR-NB04`**（`justfile` 统一命令 + 实测基线 JSON 固化）→ **`PR-EV09` + `PR-EV10`**

---

## §2 四波次实施拓扑 (`Waves E1–E4 · 11 PRs`)

```mermaid
flowchart LR
    classDef w1 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef w2 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef w3 fill:#4c1d95,stroke:#8b5cf6,color:#f5f3ff
    classDef w4 fill:#7c2d12,stroke:#f97316,color:#fff7ed

    subgraph W1["Wave E1: 指标底座与缺陷/Web入库基石 (ubuntu24 CPU)"]
        EV01["PR-EV01 (~380L)\n4轨道 14/14 全指标接通\n(coverage_ratio=1.0)"]:::w1
        EV02["PR-EV02 (~460L)\nTier-1 10项精细指标包\n(人脸4K/高定光学/4D耦合)"]:::w1
        EV03["PR-EV03 (~500L)\ndefect_synth 可控缺陷工厂\n6类缺陷 + SimHash64锁定"]:::w1
        EV06A["PR-EV06A [=PR-NB01] (~400L)\nweb_data_ingest + ingest_web_eval_assets\nNB3真Alpha/棋盘格/去重门禁"]:::w1
    end

    subgraph W2["Wave E2: 自动化真值数据集构建与混合压力集 (ubuntu24 + GPU渲染)"]
        EV04["PR-EV04 (~480L)\nReconBench 24视频 + Domain夹具\n+ MotionBench 商用重渲子集"]:::w2
        EV05["PR-EV05 (~450L)\nGNM-v3 Track A-Plus\n24例全商用人脸扩增工厂"]:::w2
        EV06B["PR-EV06B (~420L)\ngenerate_eval_probes.py\nWan 2.1/2.2(G01-G04) + FLUX压力对"]:::w2
    end

    subgraph W3["Wave E3: 盲区端到端评测器与防作弊门禁合流 (ubuntu24 CPU)"]
        EV07["PR-EV07 (~480L)\ncouture_e2e_bench (S1->S6)\n+ HairGroom 神经曲线接入"]:::w3
        EV08["PR-EV08 (~500L)\nGenTex-Bench (R6_generative_4k_hf)\n+ Dynamic4D-Bench + Jev NB3负例"]:::w3
        EV09["PR-EV09 (~420L)\nRSI-Flywheel-Eval + NEG-EV01..05\n+ justfile 统一扩展"]:::w3
    end

    subgraph W4["Wave E4: 多机实卡标定与真基线封板 (Colab + win-dev + ubuntu24)"]
        EV10["PR-EV10 [=PR-NB04] (~380L)\n固化 Couture/JEV/GenTex/Dynamic4D/\n4-Track 真卡基线 + 文档同步"]:::w4
    end

    EV01 --> EV08
    EV02 --> EV07 & EV08
    EV03 --> EV08 & EV09
    EV06A --> EV08 & EV09
    EV04 --> EV07 & EV10
    EV05 --> EV08 & EV10
    EV06B --> EV08 & EV09
    EV07 & EV08 & EV09 --> EV10
```

---

## §3 逐波次原子 PR 详细规格

### Wave E1：指标底座、缺陷工厂与 Web 数据入库（`ubuntu24` 纯 CPU 闭环）

<a id="pr-ev01"></a>
#### `PR-EV01`: 打通 `Synapse-Bench` 4 轨道 `14/14` 全指标覆盖
- **分支**: `feat/ev01-4track-full-metric-coverage` · **预估规模**: ~380 行
- **解决问题**：消除 [`leaderboard.json`](../data/baselines/synapse_bench_4track/leaderboard.json) 缺失 `uv_stretch`、`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct`、`depth_rmse_m` 导致的 `coverage_ratio = 0.642857`。
- **改动范围**：
  - 修改 [`python/synapse/pipeline/_bench_bundle_metrics.py`](../python/synapse/pipeline/_bench_bundle_metrics.py) 与 `_bench_bundle_eval.py`：在默认 `InspectionBundle` 路径下补全上述 5 项实算调用（复用 `recon/geometry`、`metrics/roundtrip.py`、`metrics/fgpp_fidelity.py`）；
  - 修改 [`scripts/run_4track_baseline.py`](../scripts/run_4track_baseline.py) 与 [`python/synapse/bench/compare.py`](../python/synapse/bench/compare.py)：增加覆盖度完整性强制断言；
  - 新增/扩展单测 `tests/test_eval_4track_coverage.py`。
- **验收门禁**：`run_4track_baseline.py --limit 6` 输出 `coverage_ratio == 1.0` 且 `missing_metrics == []`。

<a id="pr-ev02"></a>
#### `PR-EV02`: 新增 Tier-1 跨模态精细评测指标包（10 项指标）
- **分支**: `feat/ev02-tier1-fine-grained-metrics` · **预估规模**: ~460 行
- **改动范围**（严格遵循 Tier-1 纯 NumPy、零重型依赖）：
  1. 扩展 [`python/synapse/metrics/face_texture.py`](../python/synapse/metrics/face_texture.py)：新增 `identity_drift_core_vs_blind`、`hf_micro_detail_snr`、`albedo_hf_leak_ratio`、`uv_seam_sss_chromatic_err`；
  2. 新增 `python/synapse/metrics/couture_optics.py`（Tier-1 纯数组光学算子，同步由 Tier-2 [`python/synapse/couture/bench.py`](../python/synapse/couture/bench.py) 导出复用）：新增 `transmission_dispersion_energy_err`、`anisotropy_direction_consistency`；
  3. 扩展 [`python/synapse/metrics/motion_fidelity.py`](../python/synapse/metrics/motion_fidelity.py)：新增 `dynamic_cloth_penetration_mm`、`hair_temporal_flicker_score`、`multi_subject_clearance_err_mm`、`viseme_jaw_consistency`；
  4. 扩展 [`python/synapse/metrics/profiles.py`](../python/synapse/metrics/profiles.py) 登记方向与阈值，扩展 `tests/test_eval_tier1_metrics.py`。
- **验收门禁**：`import_dag_guard.py --check` 0 越层；[`tests/test_profiles_doc_sync.py`](../tests/test_profiles_doc_sync.py) 全绿；全部 10 项指标正交单调性退化测试通过。

<a id="pr-ev03"></a>
#### `PR-EV03`: 可控缺陷注入自动化数据工厂 (`synapse.bench.defect_synth`)
- **分支**: `feat/ev03-defect-synth-factory` · **预估规模**: ~500 行
- **改动范围**：
  - 新增 `python/synapse/bench/defect_synth.py`（Tier 3）与 `tests/test_defect_synth.py`；
  - 确定性程序化注入几何拓扑、UV/PBR（含强加阴影/高光用于去光照真值校验）、人脸生成伪影与 4D 穿模/滑步缺陷（`severity ∈ {mild, medium, severe}`），输出 `(DegradedInput, GroundTruth, DefectAnnotation3D)`；
  - 集成 [`data/manifests/decontam_simhash.lock.json`](../data/manifests/decontam_simhash.lock.json) `SimHash64` 碰撞校验。
- **验收门禁**：同种子 100% 位级可复现；3 档严重度呈严格单调指标退化；撞库样本精确拦截（`ExitCode 10` / `60`）。

<a id="pr-ev06a"></a>
#### `PR-EV06A` (`= PR-NB01`): Nano Banana 3 Web 评估数据体检与入库管线
- **分支**: `feat/ev06a-nb3-web-data-ingest` · **预估规模**: ~400 行
- **改动范围**：
  - 新增 `python/synapse/bench/web_data_ingest.py`（Tier 3）、`scripts/ingest_web_eval_assets.py`、`tests/test_web_data_ingest.py`；
  - 实现 `web_synth_sample.v1` Sidecar 校验、PNG 魔数与分辨率校验（2K `>= 1536` / 4K `>= 3072`）、**假 Alpha 棋盘格检测**、感知 `SimHash64`（`d <= 6` 拦截）、`source_provenance="ai_generated_web"` & `generator_model="nano_banana_3_web"` 溯源锁定及 `Track B` 混入隔离（`NEG-WEB01/03/04/05`）。
- **验收门禁**：伪棋盘格/低分辨率/冒充 Track B 准确返回 `ExitCode 10`；撞库返回 `ExitCode 60`；合规批次返回 `0` 与纯 JSON 清单。

---

### Wave E2：自动化真值数据渲染与生成式压力集（`ubuntu24` + GPU 渲染）

<a id="pr-ev04"></a>
#### `PR-EV04`: 补齐 `ReconBench` 24 轨道视频、`Domain` 夹具与 `MotionBench` 商用子集
- **分支**: `feat/ev04-recon-domain-motion-datasets` · **预估规模**: ~480 行
- **改动范围**：
  - 扩展 `scripts/build_recon_bench_dataset.py`（及 `scripts/build_motion_bench_dataset.py`）：产出 24 资产 `orbit_60f.mp4` + 15ch FGPP GT 并回填 [`benchmarks/recon_bench/manifest_v1.json`](../benchmarks/recon_bench/manifest_v1.json) `orbit_video_sha256`；
  - 扩展 `benchmarks/recon_bench/domains/*_suite_v1.json` 四品类高精开源商用夹具；
  - 从开源 `CC0`/`Apache-2.0` 动捕库构建商用全授权 `MotionBench` 重渲子集，回填 [`benchmarks/motion_bench/manifest_v1.json`](../benchmarks/motion_bench/manifest_v1.json) `video_sha256` 与 `commercial_allowed` 标记。
- **验收门禁**：`ReconBench` `24/24`、`MotionBench` 商用子集 SHA-256 校验 `--verify` 100% 通过。

<a id="pr-ev05"></a>
#### `PR-EV05`: 基于 `GNM-v3` (`Apache-2.0`) 的全商用人脸自动扩增工厂 (`Track A-Plus`)
- **分支**: `feat/ev05-gnm-track-a-plus-factory` · **预估规模**: ~450 行
- **改动范围**：
  - 扩展 `scripts/build_face_tex_bench_dataset.py` 与 [`python/synapse/bench/face_tex_rig.py`](../python/synapse/bench/face_tex_rig.py)：以 `Apache-2.0` `Google GNM-v3` 与 `CC0` `MPFB2` 为基底，参数化采样 Fitzpatrick `I–VI` 肤色、雀斑/胡茬/皱纹及虚拟遮挡（眼镜/帽子/刘海）；
  - 通过 `caelum-core`（Random-Walk SSS）与 `fulgur` 双渲染器生成 **24 例 `Track A-Plus` 商用全授权数据集**，强制 `views_eval/` 夹角 `>= 20°` 与 `SimHash64` 注册。
- **验收门禁**：`24/24` `commercial_allowed == True`；最小 Holdout 视角夹角 `>= 20° > 15°`（`NEG-FT08`）；皮肤去光照 Fitzpatrick 跨度 `<= 2.5`（`NEG-FT09`）。

<a id="pr-ev06b"></a>
#### `PR-EV06B`: 生成式大模型 API 评估压力集构建器 (`scripts/generate_eval_probes.py`)
- **分支**: `feat/ev06b-generative-eval-probes` · **预估规模**: ~420 行
- **改动范围**：
  - 新增 `scripts/generate_eval_probes.py` 与 `tests/test_generate_eval_probes.py`；
  - 调用商用合规开源 `Wan 2.1` / `Wan 2.2`（配合 `FGPP` 控制，$T=4k+1$）填补 `MotionBench` `G01_flow_studio_walk ~ G04_flow_boxing_combo` 外部槽位，并强制绑定 `Holdout-CV >= 15°` 元数据；
  - 对接合规 2D 生图接口（如 `FLUX` / `Z-Image-Turbo`）对已知 3D 人头/材质渲染锚点生成受控强光/霓虹/遮挡压力样本对（严格锁定几何 GT）。
- **验收门禁**：离线 Mock/Dry-Run 模式可在 CPU 全绿跑通；输出清单强制标注 `is_synthetic_probe = true` 且经过 `SimHash64` 查重。

---

### Wave E3：盲区端到端评测器与防作弊门禁（`ubuntu24` CPU 闭环）

<a id="pr-ev07"></a>
#### `PR-EV07`: `Couture S1→S6 E2E` 端到端评估器 & `HairGroom` 神经曲线实测接线
- **分支**: `feat/ev07-couture-e2e-and-hairgroom` · **预估规模**: ~480 行
- **改动范围**：
  - 新增 `python/synapse/bench/couture_e2e_bench.py`（Tier 3）与 `scripts/run_couture_e2e_bench.py`，串联 S1 构图 → S2 抠像边缘残留（兼容 NB3 Native Alpha 对比）→ S3 部件分离 → S4 去光照与 `transmission_dispersion_energy_err` → S5 槽位穿模深度 (`<= 1.0 mm`) → S6 `caelum-core` 重渲染分；
  - 扩展 [`python/synapse/bench/domain_recon_bench.py`](../python/synapse/bench/domain_recon_bench.py) 接通 `HairGroomPack` 神经发丝曲线生成器传输与 `hair_temporal_flicker_score` 评测；
  - 新增 `tests/test_couture_e2e_bench.py`。
- **验收门禁**：`import_dag_guard.py --check` 0 越层；纯 CPU `fast` 模式可在 `< 20s` 内跑通全部 S1–S6 与 HairGroom 端到端归因。

<a id="pr-ev08"></a>
#### `PR-EV08`: `GenTex-Bench` (4K 生成贴图消融) & `Dynamic4D-Bench` & Jev 困难负例接入
- **分支**: `feat/ev08-gentex-and-dynamic4d-bench` · **预估规模**: ~500 行
- **改动范围**：
  - 扩展 [`python/synapse/bench/face_tex_ablation.py`](../python/synapse/bench/face_tex_ablation.py) 与 [`benchmarks/face_tex_bench/recipes_v2.yaml`](../benchmarks/face_tex_bench/recipes_v2.yaml) 新增 `R6_generative_4k_hf`（消融对比整图重绘 vs Hard-Mask 盲区 Inpaint vs 仅 4K 高频残差注入 `micro_normal`/`displacement`）；
  - 新增 `python/synapse/bench/dynamic_4d_bench.py`（Tier 3），联合串联人体动作 + 服饰开放壳 + `GNM-v3` 动态皱纹 + 毛发，校验 `fulgur` vs `caelum-core` 双渲染器一致度；
  - 扩展 `Jev-Eval-Bench` 加载 `PR-EV06A` 入库的 Nano Banana 3 困难负样本（`plastic_wax_skin`, `uv_seam_or_stretch`, `double_feature_ghosting`）；
  - 新增 `tests/test_gentex_and_dynamic4d_bench.py`。
- **验收门禁**：CPU `fast` 模式全链可测；整图改脸样本被 `identity_drift_core_vs_blind` 准确拦截；4D 穿模注入被 `dynamic_cloth_penetration_mm` 精确检出。

<a id="pr-ev09"></a>
#### `PR-EV09`: `RSI` 飞轮闭环评测器、防作弊门禁 (`NEG-EV01..05`) 与 `justfile` 扩展
- **分支**: `feat/ev09-rsi-flywheel-eval-and-anticheat` · **预估规模**: ~420 行
- **改动范围**：
  - 新增 `scripts/run_rsi_flywheel_eval.py`（串联 `defect_synth` → L1 修复 → `Flow-GRPO` → `promotion_gate`，验证多轮单调提升及 `>= 20%` L0 黄金锚点）；
  - 新增 `tests/test_eval_expand_anticheat_gates.py` 全面固化 `NEG-EV01 ~ NEG-EV05` 与 `NEG-WEB01..05` 负向门禁；
  - 更新 [`justfile`](../justfile) 新增 `web-eval-ingest`、`gen-tex-bench-fast`、`couture-e2e-bench`、`dynamic-4d-bench`、`rsi-flywheel-eval` 快捷入口。
- **验收门禁**：全部负向测试（同源 VLM 自评、缺失指标跳过、AI 图冒充 Track B、SimHash 撞库）100% Fail-Closed；`just` 命令均支持 `--json`。

---

### Wave E4：多机实卡标定与真基线封板（`Colab` + `win-dev` + `ubuntu24`）

<a id="pr-ev10"></a>
#### `PR-EV10` (`= PR-NB04`): 全量真卡评测跑批与缺失基线 JSON 固化
- **分支**: `chore/ev10-real-gpu-baselines-seal` · **预估规模**: ~380 行
- **执行调度（遵循 `AGENTS.md` 机器分工与 `synapse-colab-testing`）**：
  1. **Colab GPU (`L4` / `A100`)**（协同 `M90-06` 窗口，在 `try...finally` 清理并核验 `Active assignments: 0`）：
     - 跑批固化缺失基线文件：`benchmarks/couture_bench/baseline_v1.json`、`benchmarks/jev_eval_bench/baseline_v1.json`（含 `Qwen3-VL`/`Qwen2.5-VL` 校准与 NB3 困难负样本）、[`benchmarks/face_tex_bench/baseline_v2.json`](../benchmarks/face_tex_bench/baseline_v2.json) GPU/GenTex 轨、[`benchmarks/motion_bench/baseline_v1.json`](../benchmarks/motion_bench/baseline_v1.json) 22 片段完整行及 `benchmarks/dynamic_4d_bench/baseline_v1.json`；
     - 固化 [`data/baselines/synapse_bench_4track/leaderboard.json`](../data/baselines/synapse_bench_4track/leaderboard.json) 的 `coverage_ratio = 1.0` 与真实模型行。
  2. **`win-dev` 物理 GPU**：抽样执行 `fulgur`（Vulkan/D3D12）vs `caelum-core`（CUDA/OptiX）跨渲染器一致性实机校验（`ReconBench` / `FaceTexBench` / `Dynamic4D`）。
  3. **`ubuntu24` 终审封板**：运行全量静态门禁、文档索引与 `fast` 门禁，更新 [SYN-RFC-0076](SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md) 状态为 `Implemented`。

---

## §4 统一验收门禁清单 (`ubuntu24` PR 合入必跑)

```bash
# 1. 静态门禁、DAG 拓扑、线格式与文档链接
just py-lint
uv run mypy --strict python/synapse python/dervgen_serving tests/ scripts/ tools/
python3 tools/import_dag_guard.py --check
python3 tools/wire_guard.py --check
python3 scripts/check_doc_links.py

# 2. 阈值 SSOT、防作弊红线与新增评测器单测
uv run pytest tests/test_profiles_doc_sync.py tests/test_m90_anticheat_gates.py \
  tests/test_face_tex_*.py tests/test_recon_*.py tests/test_couture*.py -n auto -q

# 3. PR Fast Gate (<30s 确定性全链)
just recon-bench-fast
just face-tex-bench-v2-fast
just face-tex-bench-v2-gnm
just domain-recon-bench-fast
just couture-bench-fast
just synapse-bench-fast
```

---
type: Implementation
title: "Post-v7.0.0 全仓技术债务审计与治理收口落地计划 (PLAN-M71-M73 · PR-TD201 ~ PR-TD206)"
description: "记录 2026-12 对 synapse v7.0.0 代码库开展的 12 项系统性技术债务清理、架构解耦、静态与真值验证及文档归档全量落地台账。"
tags: [synapse, tech-debt, governance, plan, remediation]
status: superseded
stale_after: 2027-12-01T00:00:00Z
last_revised: "2026-12-08"
---
# Post-v7.0.0 全仓技术债务审计与治理收口落地计划 (`PLAN-M71-M73`)

> - **基线起点**: `v7.0.0` (`main` @ `a44801e`, 2026-12-01)
> - **执行范围**: **Wave A (`P0-01 ~ P0-02`) + Wave B (`P1-01 ~ P1-06`) + Wave C (`P2-01 ~ P2-04`)**，共计 **12 项技术债务**，通过 **6 个原子 PR (`PR #295 ~ #299`, `#301`)** 闭环交付。
> - **状态**: ✅ **已全量交付并完成单项 + 全局真值核验**

---

## 1. PR 执行波次总览

| 波次 / 编号 | GitHub PR | Merge Commit | 覆盖技术债项 | 核心交付摘要 |
| :---: | :---: | :---: | :--- | :--- |
| **`PR-TD201`** | **PR #295** | `30f266b` | `P0-01`, `P0-02` | `FlowGRPOTrainer` 真实默认潜空间候选构建 + `update_scheduler`/`observe_hacking` 显式开关 + `skipped_steps` 透传；`MuJoCoPhysicsEvaluator` 全 16 刚体 articulation MJCF 仿真、Y-Up 地面碰撞组与 DoF/CoM 稳定性评分 |
| **`PR-TD202`** | **PR #296** | `3f7c1c2` | `P1-01`, `P2-01` (C++) | `tools/data-inspector/native/inspector_shm_server.*` 零 OS 原始头文件迁移至 `@aether//fs` + `@aether//pal:shm`；`inspector_app.cc` (1,923 LOC) 拆分为 `inspector_mesh_io`、`inspector_rasterizer` 与瘦身 `inspector_app` (`<= 625 LOC`) 并消除 `#ifdef SYNAPSE_HAS_TINYEXR` |
| **`PR-TD203`** | **PR #297** | `10da2e0` | `P1-02`, `P1-04` | 收敛 `run_anatomical_refine_job`（消除 `cli/_refine` 与 `stages/refine` 双实现）；提取 `run_flow_grpo_training` / `run_local_dpo_construct_job` 并解除 `cli/_lora` `min(max_steps, 5)` 静默截断；`RLRSIRoundSummary` 接入 `EnsembleJevCritic` 与 `ActiveLearningSelector` |
| **`PR-TD204`** | **PR #298** | `67771db` | `P1-05`, `P1-03`, `P1-06` | 下线 `synapse.generators/` 与 `synapse.bench.{camera,conditions,procedural,rasterizer}` 等 `v7.0.0` 日落垫片；解除 `build_native.py` 与 `.agents/skills` `/var/cache/bazel` 硬编码并增 `--all-extensions`；`colab_runner.py` 复用 `build_mock_dit_backbone`；LPIPS 模型线程安全单例缓存；`GateVerdict.skipped_checks` 可观测记录 |
| **`PR-TD205`** | **PR #299** | `c2cec07` | `P2-01` (Python), `P2-02`, `P2-03` | 拆分 4 大 Python 单体文件（`bench_runner.py`, `recon/delight.py`, `training/trainer.py`, `scripts/prepare_datasets.py`）均压降至 `<= 722 LOC` 且 100% 保持 re-export；收敛 5 模块宽泛 `except Exception`；消除 `camera.py`、`cli/_rl.py`、`cli/_rsi.py`、`cli/_inspect.py` 的 `# type: ignore[arg-type]`/`[type-arg]` |
| **`PR-TD206`** | **PR #301** | *squash landing* | `P2-04` + 归档与落地 | `.github/workflows/ci.yml` mypy 下限升至 `300+`（实测 `326`）并去除 `npm ci` 静默回退；`AGENTS.md` 同步 `>=3.12`；清理遗留 `synapse._c_geometry` / `Placeholder` 注释文档；归档 7 份已完成计划至 `docs/archive/plans/` 并落地本收口台账 |

---

## 2. 12 项技术债务逐项核销台账 (Item-Level Ledger)

| 编号 | 级别 | 问题摘要 | 修复位置 | 单项核验依据 | 状态 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **`P0-01`** | P0 | `FlowGRPOTrainer` 默认候选构建器缺失、`RLRSIClosedLoopOrchestrator` 直接置空 trainer 字段、阶段与 CLI 丢弃 `skipped_steps` | `python/synapse/rl/{flow_grpo,orchestrator}.py`, `cli/_lora.py`, `pipeline/stages/{rl,training}.py` | `test_rl_flow_grpo.py`, `test_rl_closed_loop_orchestrator.py`, `test_rl_cli_and_stages.py` | ✅ |
| **`P0-02`** | P0 | `MuJoCoPhysicsEvaluator` 退化为单胶囊空模仿真且未校验关节加速度/CoM 漂移 | `python/synapse/physics/mujoco_evaluator.py` | `test_physics_mujoco_and_verifier.py`（含真实 `mujoco==4.0.1` 16 刚体仿真单测） | ✅ |
| **`P1-01`** | P1 | `inspector_shm_server.cc` 直接包含 `<windows.h>`/`<fcntl.h>`/`<unistd.h>`/`<sys/stat.h>` 与裸系统调用 | `tools/data-inspector/native/inspector_shm_server.{h,cc}` | `ZERO_OS_HEADERS_OK`；`bazel test //...` (`25/25` passed)；Node SHM E2E (`31/31` passed) | ✅ |
| **`P1-02`** | P1 | `cli/_refine` 与 `pipeline/stages/refine` 两份解剖精修实现及 ROI 校验重复；`cli/_lora` 私设 `min(max_steps, 5)` 上限 | `refine/pipeline.py`, `rl/flow_grpo.py`, `training/local_dpo.py`, `cli/{_refine,_lora,_rl}.py`, `pipeline/stages/{refine,rl,training}.py` | `test_refine_cli_wire.py`, `test_pipeline_stage_adapters.py`, `test_rl_lora_cli_modes.py`（`max_steps=6` 实测） | ✅ |
| **`P1-03`** | P1 | `build_native.py`/`prepare_datasets.py` 及 `.agents/skills` 硬编码 `/var/cache/bazel` 与 `/root/work/dervgen` 前缀，且缺可选扩展目标 | `scripts/{build_native,prepare_datasets}.py`, `.agents/skills/*/SKILL.md` | `test_geometry_tier0.py` (`TestBuildNativeScript` 含 `--all-extensions --dry-run --json`) | ✅ |
| **`P1-04`** | P1 | `RLRSIClosedLoopOrchestrator` 存在 `"Phase-2 Stubs"` 文档债且未接线 `EnsembleJevCritic` / `ActiveLearningSelector` | `python/synapse/rl/orchestrator.py` | `test_rl_closed_loop_orchestrator.py`（`ensemble_jev_result` & `active_learning_candidates` 断言） | ✅ |
| **`P1-05`** | P1 | `synapse.generators/*`, `bench/{camera,conditions,procedural,rasterizer}.py`, `_lab_to_srgb_float`, `to_preference_pair` 等 `v7.0.0` 日落垫片未清理 | `python/synapse/`, `tools/import_dag_guard.py`, `tests/` | `test_dataset_and_viewer.py`, `test_m52_consolidation_and_compare.py`, `test_rsi_verifier_and_pairs.py`（`ModuleNotFoundError` 断言） | ✅ |
| **`P1-06`** | P1 | `colab_runner.py` 重复实现 `_ToyAttnBlock`；`lpips` / `lpips_vgg` 每次调用重复构建网络；`refine/gates.py` 静默跳过 Tier 2 | `scripts/colab_runner.py`, `metrics/{image_quality,perceptual}.py`, `refine/gates.py` | `test_colab_runner.py`, `test_m49_eval_metrics.py` (`test_lpips_net_cache_reuses_single_instance`), `test_refine_stitcher_gates.py` | ✅ |
| **`P2-01`** | P2 | C++ `inspector_app.cc` (1,923 LOC) 及 Python 4 大单体文件（1,277–1,437 LOC）过胖且含死 `SYNAPSE_HAS_TINYEXR` 宏分支 | `tools/data-inspector/native/`, `pipeline/_bench_*.py`, `recon/_delight_*.py`, `training/_lora_*.py`, `scripts/_prepare_*.py` | `test_td04_module_splits.py` + `bazel test //...` (`25/25`) | ✅ |
| **`P2-02`** | P2 | `adapters/base.py`, `adapters/wan_diffusers.py`, `metrics/roundtrip.py`, `viewer/server.py`, `recon/multiview.py` 残余宽泛 `except Exception` | 上述 5 模块 | `test_td04_module_splits.py` (`test_td205_narrowed_exceptions_and_clean_types`), `test_wan_diffusers.py`, `test_adapters_base.py` | ✅ |
| **`P2-03`** | P2 | `render_core/camera.py`, `cli/{_rl,_rsi,_inspect}.py`, `cli/common.py` 含 19 处可消除 `# type: ignore[arg-type]` / `[type-arg]` | 上述 5 模块 | `mypy --strict` (`326` 源文件 0 错误) & `test_td04_module_splits.py` | ✅ |
| **`P2-04`** | P2 | `.github/workflows/ci.yml` mypy 文件数门槛滞留 `207`；`AGENTS.md` 版本漂移 `>=3.10`；`docs/plans/` 滞留 7 份已完成计划及旧 `synapse._c_geometry` 注释 | `.github/workflows/ci.yml`, `AGENTS.md`, `docs/`, `gates.py`, `multiview.py` | `scripts/check_doc_links.py` (0 broken)；GitHub Actions 5/5 Jobs | ✅ |

---

## 3. 全量实测验收记录 (Observed Verification Results)

1. **架构、契约与文档静态门禁（本地 macOS 伴随 `../aether` + 远端 `ubuntu-dev2`）**：
   - `python3 tools/import_dag_guard.py --check`：`OK: import DAG is clean.`
   - `python3 tools/wire_guard.py --check --require-aether --require-style`：`RESULT: All checks passed`（15 通道、`34 B/px`、`StyleDescriptor v2.0.0`、8 个 JSON Schema、C++ `fgpp_types.h` 与 H14/H15/H16 契约全一致）
   - `python3 scripts/check_doc_links.py`：`0 broken`
   - 冷导入契约：`import synapse` 后 `torch` / `mujoco` / `cv2` / `trimesh` 均未载入 (`COLD_IMPORT_OK`)
   - `ruff check python/ tests/ scripts/ tools/`：`All checks passed!`
   - `mypy --strict python/synapse tests/ scripts/ tools/`：`Success: no issues found in 326 source files`
2. **原生 C++20 & Electron SHM 检查器（`ubuntu-dev1`，`-std=c++20 -Werror`）**：
   - `bazel test //...` (`//:test_inspector`)：`25 tests from 2 test suites ran. [ PASSED ] 25 tests.` (`0.3s`)
   - `SYNAPSE_ALLOW_MISSING_NATIVE_BIN=0 node tools/data-inspector/test/test-bundle-loading.js`：`31 passed, 0 failed`
3. **数据集打包与全链路 CPU 验证（`ubuntu-dev2`）**：
   - `scripts/prepare_datasets.py`：生成 `track_b_17f` (`17/17`)、`track_b_97f` (`97/97`)、`track_a_17f` (`17/17`) 校验通过并输出 `17.42 MB` Colab 包
   - `scripts/run_cpu_verification.py --exp all`：`ALL E1-E5 & E7 CPU BASELINE VERIFICATIONS PASSED!`
4. **全量 Pytest 回归（`ubuntu-dev2` 无 CUDA / 无同级 C++ 编译产物环境）**：
   - `pytest tests/ -m 'not slow' -n auto -rs -W error::scipy.linalg.LinAlgWarning`：**`1,636 passed, 38 skipped`**（38 skip 均为缺少可选同级 `@aether`/`@fulgur`/`caelum`/`render-farm`/`data-inspector-native` 二进制或头文件）
   - `pytest tests/ -m slow -n auto -rs`：**`379 passed, 10 skipped`**（10 skip 为 6 项 CUDA 设备用例 + 4 项可选同级仓/导出目录用例）
   - 合计：**`2,015 passed, 0 failed, 48 environment-conditional skipped`**

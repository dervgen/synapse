---
type: Implementation
title: "Post-RFC0106 全仓安全加固、真模型收口与架构债务治理落地台账 (PLAN-M74-M76 · PR-TD301 ~ PR-TD303)"
description: "记录 2026-12 对 synapse v7.0.1 及同仓 dervgen-serving v0.2.0 开展的 3 波次安全加固、VRAM 接线、Fail-Closed 真模型门禁、QLoRA 实训器、Stage 注册、单体拆分与文档 SSOT 对齐落地台账。"
tags: [synapse, tech-debt, security, governance, plan, remediation]
status: superseded
stale_after: 2027-12-05T00:00:00Z
last_revised: "2026-12-08"
---
# Post-RFC0106 全仓安全加固、真模型收口与架构债务治理台账 (`PLAN-M74-M76`)

> - **基线起点**: `main` @ `56cdb94`（`v7.0.1` + `dervgen-serving v0.2.0`，2026-12-05）
> - **执行波次**: **Wave 1 (`PR-TD301`) + Wave 2 (`PR-TD302`) + Wave 3 (`PR-TD303`)**，通过 3 个隔离 `git worktree` 原子 PR 闭环交付。
> - **状态**: ✅ **全量落地并通过 `ubuntu24` 门禁回归验证**

## 1. PR 执行波次总览

| 波次 / 编号 | GitHub PR | 覆盖技术债项 | 核心交付摘要 |
| :---: | :---: | :--- | :--- |
| **`PR-TD301`** (Wave 1) | **PR #352** (`55f2cf9`) | `TD-P0-01`, `TD-P1-01`, `TD-P1-02` | 封堵 `dervgen_serving` HTTP `params['worker_cmd']` RCE、`decode_ndarray` zlib 解压炸弹与 `image_path` 目录穿越；提取 `synapse.models.profiles` 打破跨包循环导入并在 `python/pyproject.toml` 声明 `synapse>=7.0.1`；`tools/data-inspector` 迁移 `pnpm-lock.yaml` 与 `Apache-2.0` 许可。 |
| **`PR-TD302`** (Wave 2) | **PR #353** (`efee1d8`) | `TD-P0-02`, `TD-P0-03`, `TD-P0-04`, `TD-P0-05` | `VRAMBudgetManager` 接入 `ServingEngine.infer/_run_async_job` 并自动清理驱逐句柄；默认开启 `strict_real_3d=True` 并覆盖 `composable_human` / `mv_adapter_iclight`；移除 `BuddiAdapter` / `MvAdapterTextureAdapter` 硬编码假指标；为 `JevTwoStageTrainer` 与 `QuadForgeTrackTrainer` 实装 PyTorch 4-bit `QLoRALinear` 训练与导出；修复 `VisualJevCritic` 漏存 `_calibration_profile` 缺陷并接入 `run_quadforge_rsi_round` 实时异构双判官。 |
| **`PR-TD303`** (Wave 3) | **PR #354** (`5dd966b`) | `TD-P1-03`, `TD-P2-01..04` | 注册 `composable_human_export` / `judge_solver_hybrid` / `rsi_quadforge_round` 三个 `JobBundleWorker` Stage；将 `2,400` LOC `composable_human.py` 拆分为 4 个高内聚子模块（全部 `<= 800` LOC）+ 薄 Facade；为 `qlora.py` 接通 CUDA `bitsandbytes` 优先路径；清除僵尸 `[jit] numba` 依赖、补齐 `.sh` `R-PY-02` 例外头并同步 `AGENTS.md` / `README.md` / `ARCHITECTURE.md`。 |

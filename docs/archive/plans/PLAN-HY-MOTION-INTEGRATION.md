---
type: Implementation
title: "PLAN-HY-MOTION-INTEGRATION (v2.0): Tencent HY-Motion 1.0 Text-to-Motion 可落地实施计划 (PR-HM01 ~ PR-HM07)"
description: "基于 REVIEW-PR416 深度源码评审与 Layer-B 详细设计，严格遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则，将 Tencent HY-Motion 1.0 (1.0B / 0.46B-Lite) 接入拆解为 3 Waves 共 7 张高内聚原子 PR（PR-HM01 ~ PR-HM07），覆盖 EU-27/MAU/无条件反蒸馏防火墙、纯 NumPy o6dp 201 维编解码与零滑步 IK、dervgen_serving 两阶段顺序卸载侧车、CLI/Stage/CAS 校验、ComposableHuman+GNM Head 单权融合 GLB、Clean-Room SSAE/MotionBench-v1.1 及 Colab L4/A100 真权重实测裁决。"
tags: [synapse, plan, hy_motion, motion_generation, text_to_motion, kinematics, glb, gnm, ssae, license, serving, benchmark]
status: completed
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: "2028-12-09T00:00:00Z"
related_repos: [synapse]
sources:
  - resource: "SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md"
    title: "SYN-RFC-0075 (v1.1): HY-Motion 1.0 Text-to-Motion 互操作规范"
  - resource: "DESIGN_HY_MOTION_INTEGRATION.md"
    title: "DESIGN-SYN-0075-HYMOTION: HY-Motion 1.0 接入详细工程设计"
  - resource: "REVIEW-PR416-HY-MOTION-INTEGRATION.md"
    title: "REVIEW-PR416: PR #416 深度拆解与架构评审报告"
---
# Tencent HY-Motion 1.0 接入可落地实施计划 (`v2.0` · `PR-HM01 ~ PR-HM07`)

- **计划版本**: `v2.0`（承接 [REVIEW-PR416](../audits/REVIEW-PR416-HY-MOTION-INTEGRATION.md) 全部 16 项改进，由 `v1.0` 4 张超载 PR 精炼重构为 **3 Waves · 7 张原子 PR**）
- **基线起点**: `dervgen/synapse` @ `0c29292`（`v7.2.0` + `PR-GNM01..08` + `PR-M88..M91` CPU 闭环 + `PR #416..#449` 合入后主干）
- **三层治理导航**:
  - **Layer A (RFC 契约)**: [SYN-RFC-0075 (`v1.1`)](../../SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md)
  - **Layer B (详细设计)**: [DESIGN_HY_MOTION_INTEGRATION.md](../../DESIGN_HY_MOTION_INTEGRATION.md)（全部数据结构、数学公式、地域/反蒸馏策略、L4 顺序卸载协议、GNM 颈首融合与 SSAE 分层以此为准）
  - **前序评审**: [REVIEW-PR416-HY-MOTION-INTEGRATION.md](../audits/REVIEW-PR416-HY-MOTION-INTEGRATION.md)
- **交付规模**: **3 个 Wave · 7 张单仓原子 PR（`PR-HM01 ~ PR-HM07`，100% 收敛在 `synapse` 仓库 · ✅ 全部开发合入并通过 Colab NVIDIA L4 真权重端到端验收）**

> [!IMPORTANT]
> **执行铁律（对齐 `all-overview/rfcs/GOVERNANCE.md §10` & [AGENTS.md](../../../AGENTS.md)）**：
> 1. **Tier Q1 单仓隔离红线**：在 `PR-HM07` 完成真实 `0.46B-Lite` / `1.0B` Colab L4/A100 GPU 推理、零滑步 IK 验收、SSAE 量化报告与净室合规审计前，**严禁**修改 `aether` / `fulgur` / `caelum-core` / `foundary` 及跨仓 `ClosureType` 枚举。
> 2. **零新增核心依赖与零 Pickle (`R-PY-01` / `NEG-HM03` / `NEG-HM04`)**：[pyproject.toml](../../../pyproject.toml) 根依赖严守 `[numpy, pydantic]`（**零 `torch`、零 `scipy`、零 `fbxsdkpy`**）；所有 `.npy`/`.npz` 强制 `allow_pickle=False`；严禁将 `dump_wooden` 或非商用 `SMPL-NC` `.pkl` 提交至 `synapse` Git。
> 3. **法律合规双保险 (`NEG-HM01`)**：`EU-27` 全部 27 国 ISO 码 + `EU`/`EEA`/`UK`/`GB`/`KR` 地域阻断、`> 1M MAU` 阻断、`commercial_only=True` 阻断在 `ProviderRouter` 与 `dervgen_serving` 双端强制；反蒸馏守卫在 `_license_guard.py` **无条件执行（即使 `commercial_only=False` 仍拦截）** 并覆盖全部 8 处训练/RL/打包入口。
> 4. **每 PR 独立锁步全绿 (`G-HM05` / `G-HM06`)**：每张 PR 在独立 `git worktree` 开发，合入前于 `ubuntu24` 自跑 `ruff check/format`、`mypy --strict`、`import_dag_guard.py --check`、`wire_guard.py --check`、`check_doc_links.py` 及受影响全量单测（含商业防火墙与锁步测试，忽略 GitHub Actions CI 状态）。
> 5. **文档链接卫生**：尚未创建的新文件路径均以反引号标注，确保 `scripts/check_doc_links.py` 始终 `0 broken`。

---

## §1 全局依赖拓扑与并行排期 (`Global Dependency DAG`)

```mermaid
flowchart LR
    classDef w1 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef w2 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef w3 fill:#7c2d12,stroke:#f97316,color:#fff7ed

    subgraph W1["Wave 1: 合规防火墙全仓加固与纯 NumPy o6dp 编解码"]
        H01["PR-HM01 (~460L)<br/>EU-27/MAU/无条件反蒸馏防火墙<br/>Profiles + Router + RL/LoRA 全接线<br/>+ MocapKinematics 溯源持久化"]:::w1
        H02["PR-HM02 (~520L)<br/>纯NumPy o6dp 201D 编解码<br/>行主序6D + WXYZ->XYZW + 纯NumPy SavGol/Markley<br/>+ HY-Motion 骨长对齐 & 零滑步 IK 桥"]:::w1
    end

    subgraph W2["Wave 2: 无状态 GPU 侧车、隔离 Worker 与 CLI/Stage"]
        H03["PR-HM03 (~540L)<br/>dervgen_serving 双路由侧车<br/>两阶段顺序卸载 (L4 22.5GB 兼容)<br/>+ hymotion_worker.py + 防火墙 E2E 同步"]:::w2
        H04["PR-HM04 (~440L)<br/>hymotion_client.py + CLI text-to-motion<br/>+ JobBundle text_to_motion Stage<br/>+ fetch_hymotion_assets.py (--verify)"]:::w2
    end

    subgraph W3["Wave 3: GNM 躯首 GLB 融合、Clean-Room SSAE 与实卡门禁"]
        H05["PR-HM05 (~520L)<br/>复接 retargeting + glb_anim_injector weights 轨道<br/>+ human_motion_fusion.py (ComposableHuman+GNM)<br/>单权颈首融合 (零 fbxsdkpy)"]:::w3
        H06["PR-HM06 (~500L)<br/>Tier-1 motion_ssae.py + Tier-3 motion_ssae_eval.py<br/>(零 GCS / 零 DAG 违规) + MotionBench-v1.1<br/>T2M 闭环与 HTML 报告升级"]:::w3
        H07["PR-HM07 (~340L)<br/>Colab L4/A100 0.46B-Lite/1.0B 实卡闭环<br/>+ run_hymotion_eval.py + justfile/Skills 同步<br/>+ FlowHMR 预研与 Tier Q1 准出裁决"]:::w3
    end

    H01 --> H02 --> H03 --> H04 --> H07
    H02 --> H05 --> H07
    H01 --> H06
    H04 --> H06 --> H07
```

> **并行加速窗口**：`PR-HM02` 合入后，**`PR-HM03`（Serving 侧车与 Worker）** 与 **`PR-HM05`（ComposableHuman + GNM Head GLB 融合）** 可完全并行推进；`PR-HM01` 合入后即可提前启动 **`PR-HM06`** 中 Tier-1 `motion_ssae.py` 纯函数与 `MotionBench` Schema 改造。并发工期约 **6–8 个工作日**（串行约 **11 人日**）。

---

## §2 7 张原子 PR 总览矩阵 (`PR-HM01 ~ PR-HM07`)

| PR 编号 | Wave | 建议 Worktree 分支名 | 前置依赖 | 预估规模 | 工时 | 核心交付摘要 | 关键门禁 | 状态 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| **[`PR-HM01`](#pr-hm01)** | W1 | `feat/hymotion-01-license-firewall-and-provenance` | `0c29292` | ~460 行 | 1.5d | `EU_27_ISO_CODES`、`ModelProfileV1` 地域/MAU/反蒸馏字段、`MOTION_GEN_MODEL_PROFILES`、`ProviderRouter` 策略、`_license_guard.py` 无条件反蒸馏覆盖全仓训练/RL 入口、`MocapKinematics` `.npz` 溯源持久化 | `NEG-HM01` + `G-HM06` | ✅ 已合并 (`#451`) |
| **[`PR-HM02`](#pr-hm02)** | W1 | `feat/hymotion-02-o6dp-codec-and-zero-slip-ik` | `PR-HM01` | ~520 行 | 2.0d | 纯 NumPy `hymotion_codec.py`（201D 编解码、`Mean/Std` `allow_pickle=False`、行主序 6D、退化回退、`WXYZ↔XYZW`、纯 NumPy Vandermonde SavGol + Markley、HY-Motion 骨长对齐、足底/踝净空触地检测与 `apply_zero_slip_ik_with_rotations` 闭环） | `G-HM01` (`<=1e-5`) + `G-HM02` (`<=0.5 cm`, `<=0.02 mm`) + `NEG-HM03/06` | ✅ 已合并 (`#453`) |
| **[`PR-HM03`](#pr-hm03)** | W2 | `feat/hymotion-03-serving-adapter-and-worker` | `PR-HM02` | ~540 行 | 2.0d | `HyMotionParamsV1`、`SERVING_SERVICES` 双路由、`hymotion_adapter.py`（L4 `22.5 GB` 两阶段顺序卸载 + 双端地域/MAU 策略 + `strict_real_3d` 503）、隔离脚本 `scripts/workers/hymotion_worker.py` 与商业防火墙 E2E 同步 | `NEG-HM02/05` + `test_commercial_firewall_e2e.py` | ✅ 已合并 (`#455`) |
| **[`PR-HM04`](#pr-hm04)** | W2 | `feat/hymotion-04-client-cli-and-job-stage` | `PR-HM03` | ~440 行 | 1.5d | `hymotion_client.py`（HTTP 传输 + 测试 Hook + 退出码 `10/20/30` 映射）、CLI `synapse recon text-to-motion --json`、`text_to_motion` Stage（`stages/recon.py` + `stages/__init__.py`）与三权重校验脚本 `fetch_hymotion_assets.py --verify` | `test_hymotion_cli_and_stage.py` + `wire_guard.py --check` | ✅ 已合并 (`#458`) |
| **[`PR-HM05`](#pr-hm05)** | W3 | `feat/hymotion-05-retarget-glb-and-gnm-fusion` | `PR-HM02` | ~520 行 | 1.5d | 复接 `retargeting.py`、扩展 `glb_anim_injector.py` 支持 `weights` (`ARKit52`) 轨道、新增 `human_motion_fusion.py` 实现 `ComposableHuman` 65 骨 + GNM 7-UDIM Head 单权颈首融合（零 `fbxsdkpy`）与可选外部 `dump_wooden` 安全读取 | `G-HM03` + `NEG-HM04` + 下半身 IK 零干扰断言 | ✅ 已合并 (`#460`) |
| **[`PR-HM06`](#pr-hm06)** | W3 | `feat/hymotion-06-ssae-metrics-and-motion-bench` | `PR-HM01`, `PR-HM04` | ~500 行 | 1.5d | Tier-1 `synapse/metrics/motion_ssae.py`（6 类探针 + 严格解析 + `N/A`）、Tier-3 `synapse/bench/motion_ssae_eval.py`（`2×4` 关键帧拼图 + `ProviderRouter` 多模态 HTTP 评审，零 GCS）、`MotionBench-v1.1` T2M 闭环与 `motion_report.py` 升级 | `G-HM04` + `import_dag_guard.py --check` 0 越层 | ✅ 已合并 (`#462`) |
| **[`PR-HM07`](#pr-hm07)** | W3 | `chore/hymotion-07-colab-l4-smoke-and-gate` | `PR-HM04`, `PR-HM05`, `PR-HM06` | ~340 行 | 1.0d | `scripts/run_hymotion_eval.py`（CPU fast + Colab L4/A100 真权重闭环）、`justfile` 快捷门禁、Skills/Docs 同步与 Tier Q1 单仓隔离裁决 | `just hymotion-test` + `just hymotion-bench-fast` + Colab L4 SOP | ✅ 已合并 (`#463`) |

---

## §3 Wave 1 详细蓝图：全仓合规防火墙与纯 NumPy `o6dp` 编解码 (`PR-HM01 ~ PR-HM02`)

<a id="pr-hm01"></a>
### `PR-HM01`: 地域 (EU-27/UK/KR) / MAU / 无条件反蒸馏防火墙与 `MocapKinematics` 溯源持久化

- **分支**: `feat/hymotion-01-license-firewall-and-provenance` · **预估规模**: ~460 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-416-01`（无条件反蒸馏 + 全仓 8 处接线 + `.npz` 溯源）、`RV-416-02`（`STUDIO_MODEL_PROFILES` / `postprocess.py` 锁步与既有单测同步）、`RV-416-03`（`supports_offload=True` & L4 `20.5 GB` 预算元数据）、`RV-416-05`（EU-27 ISO 码与 `ProviderRouter` 策略字段）
- **涉及文件**:
  - 修改 [python/synapse/models/profiles.py](../../../python/synapse/models/profiles.py)：
    - 定义 `EU_27_ISO_CODES` 与 `HY_MOTION_EXCLUDED_TERRITORIES`；
    - `ModelProfileV1` 新增可选默认字段 `excluded_territories: tuple[str, ...] = ()`、`max_mau: int | None = None`、`forbid_cross_model_training: bool = False`、`requires_restricted_community_opt_in: bool = False`；
    - 注册 `STUDIO_MODEL_PROFILES["hy_motion_1_0"]`（`min_vram_gb=26.0`, `supports_offload=True`, `commercial_allowed=False`, `max_mau=1_000_000`）与 `STUDIO_MODEL_PROFILES["hy_motion_1_0_lite"]`（`min_vram_gb=20.5`, `supports_offload=True`, `commercial_allowed=False`, `max_mau=1_000_000`）；
    - 新增共享校验函数 `assert_restricted_community_policy(...)`（缺省地域/命中 EU-27/UK/GB/KR/`mau > 1M`/未 opt-in 均抛 `ContractValidationError (ExitCode 10)`）。
  - 修改 [python/synapse/orchestration/provider_router.py](../../../python/synapse/orchestration/provider_router.py)：
    - `ProviderRouter.resolve()` 与 `plan_pipeline()` 增补向后兼容关键字参数 `territory: str | None = None`、`mau_estimate: int | None = None`、`allow_restricted_community: bool = False` 并调用 `assert_restricted_community_policy`。
  - 修改 [python/synapse/training/_license_guard.py](../../../python/synapse/training/_license_guard.py)：
    - 新增 `NO_CROSS_MODEL_TRAINING_MODELS`、`NO_CROSS_MODEL_TRAINING_LICENSES` 与 `assert_anti_distillation_policy(..., target_model_family: str | None = None)`；
    - 在 `assert_commercial_training_license()` 顶部（**`if not commercial_only: return` 之前**）无条件执行反蒸馏拦截，并把 `hy_motion_1_0` / `hy_motion_1_0_lite` 加入 `NON_COMMERCIAL_SOURCE_MODELS`。
  - 修改 [python/synapse/training/packager.py](../../../python/synapse/training/packager.py)、[python/synapse/training/jev_trainer.py](../../../python/synapse/training/jev_trainer.py)、[python/synapse/rl/flow_grpo.py](../../../python/synapse/rl/flow_grpo.py)、[python/synapse/rl/data_mining.py](../../../python/synapse/rl/data_mining.py)、[python/synapse/rl/orchestrator.py](../../../python/synapse/rl/orchestrator.py)：接入 `assert_anti_distillation_policy` 校验输入样本/rollout/manifest 的 `provenance`/`source_model_id`/`license_spdx`。
  - 修改 [python/synapse/recon/types.py](../../../python/synapse/recon/types.py)：`MocapKinematics` 新增 `provenance: str | None = None`、`license_id: str | None = None`，并在 `to_npz()` / `from_npz()` 无损持久化与向后兼容反序列化。
  - 修改 [python/dervgen_serving/postprocess.py](../../../python/dervgen_serving/postprocess.py)：在 `STUDIO_MESH_OPT_RECIPES` 同步登记 `"hy_motion_1_0"` 与 `"hy_motion_1_0_lite"`（`route="bypass_t2m"`），保持 1:1 锁步（16 项）。
  - 同步更新既有锁步测试：[tests/test_studio_models_and_weights.py](../../../tests/test_studio_models_and_weights.py)（`14 -> 16`）与 [tests/test_commercial_firewall_e2e.py](../../../tests/test_commercial_firewall_e2e.py)（`EXPECTED_NC_ROUTER_MODELS` 增补两项）。
  - 新增 `` `tests/test_hymotion_license_firewall.py` ``：覆盖 `NEG-HM01` 全矩阵（EU-27 抽样 `DE`/`FR`/`NL`/`IE` + `EU`/`UK`/`GB`/`KR` + 空地域 + `mau=1_000_001` + `commercial_only=False` 下 `FeatureStore`/`LocalDPO`/`FlowGRPO`/`LoRAManifest`/`JevTrainer` 全阻断 + `target_model_family="hy_motion_derivative"` 合法放行 + `.npz` 溯源往返）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/models/profiles.py python/synapse/orchestration/provider_router.py python/synapse/training python/synapse/rl python/synapse/recon/types.py python/dervgen_serving/postprocess.py tests/test_hymotion_license_firewall.py tests/test_studio_models_and_weights.py tests/test_commercial_firewall_e2e.py
  ruff format --check python/synapse/models/profiles.py python/synapse/orchestration/provider_router.py python/synapse/training python/synapse/rl python/synapse/recon/types.py python/dervgen_serving/postprocess.py tests/test_hymotion_license_firewall.py tests/test_studio_models_and_weights.py tests/test_commercial_firewall_e2e.py
  mypy --strict python/synapse/models/profiles.py python/synapse/orchestration/provider_router.py python/synapse/training/_license_guard.py python/synapse/recon/types.py python/dervgen_serving/postprocess.py tests/test_hymotion_license_firewall.py
  PYTHONPATH=python python tools/import_dag_guard.py --check && PYTHONPATH=python python tools/wire_guard.py --check
  PYTHONPATH=python pytest tests/test_hymotion_license_firewall.py tests/test_commercial_firewall_e2e.py tests/test_studio_models_and_weights.py tests/test_postprocess_recon_opt.py tests/test_rfc0116_video_to_asset.py -q
  ```
- **Done Definition (`PR-HM01` · `#451`)**:
  - [x] `commercial_only=False` 下向 8 处训练/RL/打包入口注入 `hy_motion_*` 全部抛出 `ContractValidationError (ExitCode 10)`；
  - [x] EU-27 国家码（如 `DE`/`FR`）、`UK`/`GB`/`KR`、空地域及 `> 1M MAU` 全部 Fail-Closed；
  - [x] 既有 4 套商业防火墙与锁步单测 100% 绿灯。

---

<a id="pr-hm02"></a>
### `PR-HM02`: 纯 NumPy `o6dp` 201 维编解码、纯 NumPy 平滑与零滑步 IK 桥

- **分支**: `feat/hymotion-02-o6dp-codec-and-zero-slip-ik` · **前置**: `PR-HM01` · **预估规模**: ~520 行 · **工时**: 2.0d
- **解决评审缺陷**: `RV-416-04`（修正 `apply_zero_slip_ik_with_rotations`、HY-Motion 骨长对齐与足底/踝净空触地检测）、`RV-416-08`（纯 NumPy SavGol/Markley 零 `scipy`、`allow_pickle=False` 安全加载与 6D 退化保护）、`RV-416-15`（`20..360` 帧边界 Fail-Closed）、`RV-416-16`（暴露 `FlowHMR` 共用数组原语）
- **涉及文件**:
  - 新增 `` `python/synapse/recon/hymotion_codec.py` ``：
    - 常量与配置：`O6DP_DIM = 201`、`HYMOTION_FPS = 30.0`、`HYMOTION_MIN_FRAMES = 20`、`HYMOTION_MAX_FRAMES = 360`、`HYMOTION_SMPL22_REST_LOCAL_POSITIONS_M`、`HyMotionStats`、`HyMotionDecodeConfig`；
    - 安全加载：`resolve_hymotion_stats_dir()` + `load_hymotion_stats()`（强制 `np.load(..., allow_pickle=False)`，缺失/SHA256 错抛 `AssetNotFoundError (20)`，形状/NaN 错抛 `ContractValidationError (10)`）；
    - 几何原语：`rotation_6d_to_matrix_row_major` / `matrix_to_rotation_6d_row_major`（行主序 + 退化回退 + `det=+1`）、`matrix_to_quat_xyzw` / `quat_xyzw_to_matrix`、`quat_wxyz_to_xyzw` / `quat_xyzw_to_wxyz`、`enforce_quaternion_continuity`；
    - 纯 NumPy 平滑（零 `scipy`）：`savgol_smooth_trajectory(arr, window=11, poly=5)`（Vandermonde 闭式核）与 `gaussian_markley_quat_smooth(quats_xyzw, sigma=1.0)`；
    - 顶层编解码与 IK 桥：`decode_o6dp_array`、`encode_o6dp_array`、`decode_o6dp_to_kinematics`（含 `[135:201]` 中位骨长对齐、首帧 `min_y -> 0` 贴地、显式 `compute_hymotion_foot_contacts`、调用 [`apply_zero_slip_ik_with_rotations`](../../../python/synapse/recon/kinematics.py#L976) 并自动注入 `provenance` / `license_id`）与 `encode_kinematics_to_o6dp`；
    - 确定性合成测试夹具 `build_synthetic_o6dp_walk_fixture(num_frames=90)`（仅限单测与显式 `--allow-mock`）。
  - 修改 [python/synapse/recon/__init__.py](../../../python/synapse/recon/__init__.py)：导出核心 `o6dp` 编解码符号（懒加载零重量级导入）。
  - 新增 `` `tests/test_hymotion_o6dp_codec.py` ``：覆盖 `G-HM01`（数值往返误差 `<= 1e-5`、行主序 vs 列主序互斥校验、`WXYZ↔XYZW`、`Std[135:138] < 1e-3` 零除零）、`G-HM02`（`max_foot_slide_cm <= 0.5 cm`、`clamped_foot_slip_cm_s < 0.3 cm/s`、`max_bone_length_drift_mm <= 0.02 mm`、首帧贴地）、`NEG-HM03`（断言 `sys.modules` 无 `torch`/`scipy`/`fbxsdkpy`）与 `NEG-HM06`（`T=19`, `T=361`, `NaN` 全抛 `ExitCode 10`）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/recon/hymotion_codec.py python/synapse/recon/__init__.py tests/test_hymotion_o6dp_codec.py
  ruff format --check python/synapse/recon/hymotion_codec.py python/synapse/recon/__init__.py tests/test_hymotion_o6dp_codec.py
  mypy --strict python/synapse/recon/hymotion_codec.py tests/test_hymotion_o6dp_codec.py
  PYTHONPATH=python python tools/import_dag_guard.py --check
  PYTHONPATH=python pytest tests/test_hymotion_o6dp_codec.py tests/test_kinematics*.py -q
  ```
- **Done Definition (`PR-HM02` · `#453`)**:
  - [x] `encode -> decode` 往返误差 `<= 1e-5` 且零 `torch`/`scipy` 导入；
  - [x] 合成与带滑步扰动的 `o6dp` 序列经 `apply_zero_slip_ik_with_rotations` 后全部满足 `G-HM02` 阈值；
  - [x] `frames < 20` / `> 360` / `NaN` 与缺 `Mean/Std` 精确返回 `ExitCode 10` / `20`。

---

## §4 Wave 2 详细蓝图：无状态 GPU 侧车、隔离 Worker 与 CLI/Stage (`PR-HM03 ~ PR-HM04`)

<a id="pr-hm03"></a>
### `PR-HM03`: `dervgen_serving` 双路由侧车、L4 两阶段顺序卸载与隔离推理 Worker

- **分支**: `feat/hymotion-03-serving-adapter-and-worker` · **前置**: `PR-HM02` · **预估规模**: ~540 行 · **工时**: 2.0d
- **解决评审缺陷**: `RV-416-02`（`SERVING_SERVICES` / `EXPECTED_NC_SERVING_SERVICES` / `server.py` 启动契约）、`RV-416-03`（Colab L4 `22.5 GB` 两阶段顺序卸载）、`RV-416-05`（侧车直连地域/MAU 策略）、`RV-416-09`（双路由 + `HyMotionParamsV1` + 隔离 Worker 协议）
- **涉及文件**:
  - 修改 [python/dervgen_serving/schemas.py](../../../python/dervgen_serving/schemas.py)：`SERVING_SERVICES` 增补 `"hy_motion_1_0"` 与 `"hy_motion_1_0_lite"`；新增 `HyMotionParamsV1`。
  - 新增 `` `python/dervgen_serving/hymotion_adapter.py` ``：
    - `_BaseHyMotionAdapter(Rfc0116ServingAdapter)`：`commercial_allowed = False`、覆写 `assert_commercial_policy(params)` 调用 Tier-1 `assert_restricted_community_policy()`（违规抛 `CommercialLicenseViolationError` → HTTP `403`）；校验 `HyMotionParamsV1` 边界（违规抛 `ValueError` → HTTP `400`）；
    - `HyMotion1Adapter`（`/v1/hy_motion_1_0`, `min_vram_gb=26`, `supports_offload=True`）与 `HyMotion1LiteAdapter`（`/v1/hy_motion_1_0_lite`, `min_vram_gb=21`, `supports_offload=True`）；
    - 调度顺序：`ReconModelRunnerRegistry` → 隔离 Worker `DERVGEN_RECON_WORKER_HY_MOTION`（透传 `USE_HF_MODELS=0`、`disable_prompt_engineering`、`sequential_offload=offloaded`）；默认 `strict_real_3d=True` 缺权重/缺 Worker 返回 HTTP `503`（`NEG-HM02`）；响应使用 `encode_ndarray` 打包 `o6dp` 并强制携带 `provenance` / `license_id` / `peak_vram_gb`。
  - 修改 [python/dervgen_serving/studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py)：将 `HyMotion1Adapter` 与 `HyMotion1LiteAdapter` 注册至 `STUDIO_ADAPTER_CLASSES`。
  - 新增 `` `scripts/workers/hymotion_worker.py` ``：独立隔离进程入口（仅在运行真实 GPU 环境时懒加载 `torch` / `transformers` / `HY-Motion`），强制实现两阶段顺序卸载（`Qwen3-8B + CLIP-L` 编码 → `.to("cpu") + del + cuda.empty_cache()` → `HY-Motion DiT` Euler ODE 50 步 → 输出 `o6dp` JSON/NPZ）。
  - 同步更新 [tests/test_commercial_firewall_e2e.py](../../../tests/test_commercial_firewall_e2e.py)：`EXPECTED_NC_SERVING_SERVICES` 增补 `"hy_motion_1_0"`, `"hy_motion_1_0_lite"`。
  - 新增 `` `tests/test_hymotion_serving.py` ``：验证 `/v1/hy_motion_1_0` & `/v1/hy_motion_1_0_lite` 同步/异步路由、`VRAMBudgetManager.for_profile("colab-l4")` 接纳 `hy_motion_1_0_lite`（`NEG-HM05`）、EU-27/UK/KR/MAU/`commercial_only=True` 返回 HTTP `403`、缺权重 `strict_real_3d=True` 返回 HTTP `503`（`NEG-HM02`）及注册测试 runner 完整往返。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/dervgen_serving/schemas.py python/dervgen_serving/hymotion_adapter.py python/dervgen_serving/studio_adapters.py scripts/workers/hymotion_worker.py tests/test_hymotion_serving.py tests/test_commercial_firewall_e2e.py
  ruff format --check python/dervgen_serving/schemas.py python/dervgen_serving/hymotion_adapter.py python/dervgen_serving/studio_adapters.py scripts/workers/hymotion_worker.py tests/test_hymotion_serving.py tests/test_commercial_firewall_e2e.py
  mypy --strict python/dervgen_serving/schemas.py python/dervgen_serving/hymotion_adapter.py tests/test_hymotion_serving.py
  PYTHONPATH=python python tools/wire_guard.py --check
  PYTHONPATH=python pytest tests/test_hymotion_serving.py tests/test_commercial_firewall_e2e.py tests/test_dervgen_serving.py tests/test_m88_03_serving_adapters_deproxy.py -q
  ```
- **Done Definition (`PR-HM03` · `#455`)**:
  - [x] `ServingEngine(commercial_only=True)` 全部服务（含新增 2 项）通过 `test_commercial_firewall_e2e.py`；
  - [x] `VRAMBudgetManager.for_profile("colab-l4")` (`22.5 GB`) 成功装载 `hy_motion_1_0_lite`（`allow_offload=True`）；
  - [x] 无权重/无 GPU 严格 HTTP `503`，EU-27/UK/KR/MAU 严格 HTTP `403`。

---

<a id="pr-hm04"></a>
### `PR-HM04`: `hymotion_client`、CLI `synapse recon text-to-motion`、`text_to_motion` Stage 与三权重 CAS 校验器

- **分支**: `feat/hymotion-04-client-cli-and-job-stage` · **前置**: `PR-HM03` · **预估规模**: ~440 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-416-10`（CLI 分发、`stages/__init__.py` 显式导入、`ClosureType` Tier Q1 隔离）、`RV-416-13`（三权重 CAS `--verify` 校验脚本）
- **涉及文件**:
  - 新增 `` `python/synapse/recon/hymotion_client.py` ``：
    - `TextToMotionConfig`、`TextToMotionResult`、`HyMotionRunnerRegistry`（内存测试 Hook）；
    - `generate_text_to_motion(prompt, config)`：先经 `ProviderRouter().resolve()` 强校验地域/MAU/社区策略（违规抛 `ContractValidationError (10)`），再通过 stdlib `urllib.request` 调用 `dervgen_serving` `/v1/hy_motion_1_0[_lite]` 或注册 Hook，经 `hymotion_codec.decode_o6dp_to_kinematics()` 解码与零滑步 IK 落地并持久化 `motion.npz`（含 `provenance` / `license_id`）；服务不可达或 HTTP `503` 映射为 `BackendUnavailableError (30)`，HTTP `403` 映射为 `ContractValidationError (10)`。
  - 修改 [python/synapse/cli/_recon.py](../../../python/synapse/cli/_recon.py)：新增 `synapse recon text-to-motion` 子命令与处理函数（支持 `--prompt`, `--model hy_motion_1_0|hy_motion_1_0_lite`, `--duration`, `--seed`, `--serving-url`, `--stats-dir`, `--territory`, `--allow-restricted-community`, `--commercial-only`, `--mau-estimate`, `--output`, `--strict-slip-gate`, `--allow-mock`, `--json`）。
  - 修改 [python/synapse/pipeline/stages/recon.py](../../../python/synapse/pipeline/stages/recon.py) 与 [python/synapse/pipeline/stages/__init__.py](../../../python/synapse/pipeline/stages/__init__.py)：注册并导出 `@register_stage("text_to_motion") def handle_text_to_motion(manifest)`（不修改跨仓 `ClosureType`）。
  - 新增 `` `scripts/fetch_hymotion_assets.py` ``：支持 `--verify` 只读校验（`stats/{Mean,Std}.npy`, `HY-Motion-1.0[-Lite]`, `qwen3_8b`, `clip_vit_large_patch14`，缺失或 SHA256 不匹配退出 `20`）与 `--variant lite|full` CAS 拉取辅助。
  - 新增 `` `tests/test_hymotion_cli_and_stage.py` ``：覆盖 CLI `--json` 纯 JSON 输出与退出码 `0/10/20/30/40`、`JobBundleWorker` `text_to_motion` Stage 调度、`fetch_hymotion_assets.py --verify` 缺失退码 `20`。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/recon/hymotion_client.py python/synapse/cli/_recon.py python/synapse/pipeline/stages/recon.py python/synapse/pipeline/stages/__init__.py scripts/fetch_hymotion_assets.py tests/test_hymotion_cli_and_stage.py
  ruff format --check python/synapse/recon/hymotion_client.py python/synapse/cli/_recon.py python/synapse/pipeline/stages/recon.py python/synapse/pipeline/stages/__init__.py scripts/fetch_hymotion_assets.py tests/test_hymotion_cli_and_stage.py
  mypy --strict python/synapse/recon/hymotion_client.py python/synapse/cli/_recon.py python/synapse/pipeline/stages/recon.py scripts/fetch_hymotion_assets.py tests/test_hymotion_cli_and_stage.py
  PYTHONPATH=python python tools/import_dag_guard.py --check && PYTHONPATH=python python tools/wire_guard.py --check
  PYTHONPATH=python pytest tests/test_hymotion_cli_and_stage.py tests/test_profiles_doc_sync.py -q
  ```
- **Done Definition (`PR-HM04` · `#458`)**:
  - [x] `synapse recon text-to-motion --json` 严格返回纯 JSON 与确定性退出码 `0/10/20/30/40`；
  - [x] `JobBundleWorker` 成功发现并执行 `text_to_motion` Stage；
  - [x] `fetch_hymotion_assets.py --verify` 在空 CAS 下零网络返回 `ExitCode 20`。

---

## §5 Wave 3 详细蓝图：GNM 躯首融合、Clean-Room SSAE 与实卡门禁 (`PR-HM05 ~ PR-HM07`)

<a id="pr-hm05"></a>
### `PR-HM05`: `ComposableHuman` 65 骨重定向、`glb_anim_injector` 表情轨道与 `GNM Head` 单权融合

- **分支**: `feat/hymotion-05-retarget-glb-and-gnm-fusion` · **前置**: `PR-HM02`（可与 `PR-HM03/04` 并行） · **预估规模**: ~520 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-416-06`（复接 `retargeting.py`/`glb_anim_injector.py`/`export_gnm_head_glb`、补齐 `weights` 表情轨道、单权颈首融合杜绝双重旋转）、`RV-416-11`（零 `dump_wooden` 入仓 + 外挂安全读取）
- **涉及文件**:
  - 修改 [python/synapse/recon/glb_anim_injector.py](../../../python/synapse/recon/glb_anim_injector.py)：扩展 `inject_motion_into_glb()` 支持可选 `morph_weights: np.ndarray | None = None` (`(T, M)` float32) 与 `morph_target_node_name: str | None = None`，写入规范 glTF `target.path = "weights"` 通道并校验 `M == len(mesh.primitives[0].targets)`。
  - 新增 `` `python/synapse/recon/human_motion_fusion.py` ``：
    - `NeckHeadBlendConfig(gnm_neck_weight: float = 0.0, gnm_head_weight: float = 0.0, preserve_lower_body_ik: bool = True)`（强校验权重在 `[0, 1]`，恒满足 `w_body + w_gnm == 1.0`）；
    - `export_hymotion_composable_glb(...)`：将 `SMPL22` `MocapKinematics` 经 [`retarget_motion_to_rig()`](../../../python/synapse/recon/retargeting.py) 重定向至 `Humanoid65` 或任意 Hero `.glb`（Soldier/Michelle）并调用 `inject_motion_into_glb()` 输出无 `fbxsdkpy` 蒙皮动画 `.glb`；
    - `export_body_with_gnm_head_glb(...)`：将 `ComposableHuman` 65 骨动画与 `PR-GNM06` [`export_gnm_head_glb()`](../../../python/synapse/recon/_human_glb_io.py#L834) 产出的 7-Primitive UDIM `1001..1007` GNM Head + 52 `ARKit` `weights` 逐帧曲线融合输出单一合法 `.glb`（GNM 局部 `neck`/`head` 归零防双重旋转，保留 `left_eye`/`right_eye` 眼球转动，下半身 IK 零漂移）；
    - `load_external_wooden_template(dir_path)`：可选外部 `dump_wooden` 安全读取器（边界校验 + 零 pickle + 强标 `license_id="Tencent-HY-Motion-1.0-Community"`, `commercial_allowed=False`）。
  - 修改 [python/synapse/recon/composable_human.py](../../../python/synapse/recon/composable_human.py)：保持薄门面定位，仅做符号再导出。
  - 新增 `` `tests/test_hymotion_composable_fusion.py` ``：解析生成 `.glb` JSON/BIN 块验证 65 骨 `translation`/`rotation` 通道 + 52 `ARKit` `weights` 通道 + 7 UDIM 材质槽、验证单权颈首无双重旋转（$\alpha \in \{0.0, 0.5, 1.0\}$）、验证下半身骨长漂移 `<= 0.02 mm` 与 `foot_sliding_cm <= 0.5 cm`、验证畸形 `dump_wooden` 二进制被安全拒绝。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/recon/glb_anim_injector.py python/synapse/recon/human_motion_fusion.py python/synapse/recon/composable_human.py tests/test_hymotion_composable_fusion.py
  ruff format --check python/synapse/recon/glb_anim_injector.py python/synapse/recon/human_motion_fusion.py python/synapse/recon/composable_human.py tests/test_hymotion_composable_fusion.py
  mypy --strict python/synapse/recon/glb_anim_injector.py python/synapse/recon/human_motion_fusion.py tests/test_hymotion_composable_fusion.py
  PYTHONPATH=python python tools/import_dag_guard.py --check
  PYTHONPATH=python pytest tests/test_hymotion_composable_fusion.py tests/test_gnm_oral_ocular_glb.py tests/test_retargeting*.py -q
  ```
- **Done Definition (`PR-HM05` · `#460`)**:
  - [x] 生成 `.glb` 同时携带 65 骨动画、7-Primitive GNM Head 与 52 维 `ARKit` `weights` 动画轨道；
  - [x] 颈首合成旋转严格满足单权 `slerp`，且下半身关节坐标与未融合前差异 `<= 1e-6 m`；
  - [x] 全链路零 `fbxsdkpy`、零 `SMPL-NC` `.pkl`、零 `dump_wooden` 入仓。

---

<a id="pr-hm06"></a>
### `PR-HM06`: 5-Tier DAG 合规的 Clean-Room `SSAE` 与 `MotionBench-v1.1` T2M 闭环

- **分支**: `feat/hymotion-06-ssae-metrics-and-motion-bench` · **前置**: `PR-HM01`, `PR-HM04` · **预估规模**: ~500 行 · **工时**: 1.5d
- **解决评审缺陷**: `RV-416-07`（Tier-1 纯指标 vs Tier-3 VLM 评测分层解耦、零 GCS 关键帧拼图 HTTP 传输、`MotionBench` T2M 轨道与 HTML 报告升级）、`RV-416-16`（社区样本 `commercial_allowed=False` 自动过滤）
- **涉及文件**:
  - 新增 `` `python/synapse/metrics/motion_ssae.py` ``（**Tier 1 — 严禁导入 `recon`/`bench`/网络库**）：
    - `SSAE_CATEGORIES = ("daily", "fitness", "game", "locomotion", "social", "sports")`；
    - `SsaeAtomicCheck`、`SsaePromptSpec`、`SsaeScoreResult`、`VlmJudgeCallable`；
    - Clean-Room 规则化原子拆解器 `decompose_motion_prompt_to_ssae(prompt, category)`（识别左右侧性、顺序连接词与步态方向）、严格 JSON `Yes/No` 解析器 `parse_ssae_judge_response()` 与汇总器 `aggregate_ssae_scores()`（未实测返回 `None` / `is_measured=False`）。
  - 新增 `` `python/synapse/bench/motion_ssae_eval.py` ``（**Tier 3**）：
    - `build_motion_contact_sheet_png(frames, fps)`：均匀采样 8 帧合成带时间戳与 `L / R` 方向角标的 `2×4` PNG（纯 NumPy + `_write_png_stdlib`，零 `gs://` 上传）；
    - `HttpVlmSsaeJudge`：经 [`ProviderRouter().resolve(judge_model, require_gpu_slot=False)`](../../../python/synapse/orchestration/provider_router.py) 读取端点环境变量，使用 stdlib `urllib.request` 调用 Gemini/OpenAI 兼容多模态端点；缺凭证或端点不可达抛 `BackendUnavailableError (ExitCode 30)`；
    - `evaluate_t2m_roundtrip_clip(...)`：串联 `prompt -> MocapKinematics -> 离屏渲染 -> SSAE + V2M (gvhmr/wham_comm) 闭环误差`。
  - 修改 [python/synapse/bench/motion_bench.py](../../../python/synapse/bench/motion_bench.py)：增补 `tier_h_t2m_roundtrip`、`source_type="text_to_motion"` 与 `TRACKED_MOTION_METRICS["ssae_score"]`。
  - 修改 [python/synapse/bench/motion_report.py](../../../python/synapse/bench/motion_report.py)：雷达图与明细表支持可选 `Semantic (SSAE)` 展示（未测标 `N/A`，禁伪造 `85.0`）。
  - 新增 `` `tests/test_hymotion_ssae_and_bench.py` ``：覆盖 6 类探针拆解/侧性/顺序校验、缺失凭证 `ExitCode 30`、注入 Mock HTTP Judge 闭环、HTML 报告 `N/A` 与实测分渲染、`MotionBenchManifest.select_clips(commercial_only=True)` 自动过滤 `HY-Motion` 样本。
- **验收命令 (`ubuntu24`)**:
  ```bash
  ruff check python/synapse/metrics/motion_ssae.py python/synapse/bench/motion_ssae_eval.py python/synapse/bench/motion_bench.py python/synapse/bench/motion_report.py tests/test_hymotion_ssae_and_bench.py
  ruff format --check python/synapse/metrics/motion_ssae.py python/synapse/bench/motion_ssae_eval.py python/synapse/bench/motion_bench.py python/synapse/bench/motion_report.py tests/test_hymotion_ssae_and_bench.py
  mypy --strict python/synapse/metrics/motion_ssae.py python/synapse/bench/motion_ssae_eval.py python/synapse/bench/motion_bench.py python/synapse/bench/motion_report.py tests/test_hymotion_ssae_and_bench.py
  PYTHONPATH=python python tools/import_dag_guard.py --check
  PYTHONPATH=python pytest tests/test_hymotion_ssae_and_bench.py tests/test_motion_bench*.py tests/test_commercial_firewall_e2e.py -q
  ```
- **Done Definition (`PR-HM06` · `#462`)**:
  - [x] `import_dag_guard.py --check` 0 告警（Tier-1 `motion_ssae.py` 零越层导入）；
  - [x] 零 GCS 依赖，缺失 VLM 凭证精准退码 `30`，未实测报告严格渲染 `N/A`；
  - [x] `MotionBench` 商用筛选零泄漏社区样本。

---

<a id="pr-hm07"></a>
### `PR-HM07`: Colab L4/A100 真权重闭环脚本、`justfile` / Skills 同步与 Tier Q1 晋升裁决

- **分支**: `chore/hymotion-07-colab-l4-smoke-and-gate` · **前置**: `PR-HM04`, `PR-HM05`, `PR-HM06` · **预估规模**: ~340 行 · **工时**: 1.0d
- **解决评审缺陷**: `RV-416-13`（`justfile` 快捷命令 + Colab L4/A100 SOP 闭环）、`RV-416-14`（三层文档 As-Built 回写与 Skills 同步）、`RV-416-16`（`FlowHMR` 预研基线）
- **涉及文件**:
  - 新增 `` `scripts/run_hymotion_eval.py` ``：支持 `--mode cpu-fast`（纯 CPU 契约与防火墙全检）与 `--mode gpu-colab`（Colab L4/A100 加载真实 `HY-Motion-1.0-Lite` `0.46B` / `1.0B`，跑 6 类标准提示词：`prompt -> o6dp -> apply_zero_slip_ik_with_rotations -> ComposableHuman+GNM .glb -> fulgur/preview 渲染 -> SSAE + MotionBench` 并记录真实峰值显存与耗时，遵循 `MyDrive/dervgen/work/{user}/synapse/` 算存分离）。
  - 修改 [justfile](../../../justfile)：新增 `hymotion-test`（全量 `PR-HM01..06` 单测 + 静态门禁）与 `hymotion-bench-fast`。
  - 同步回写 [docs/DESIGN_HY_MOTION_INTEGRATION.md](../../DESIGN_HY_MOTION_INTEGRATION.md) `§0` 现状看板、[docs/SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md](../../SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) 状态与 [.agents/skills/synapse-overview/SKILL.md](../../../.agents/skills/synapse-overview/SKILL.md)，记录实卡量化指标与 `FlowHMR` 复用评估结论。
- **验收命令 (`ubuntu24` + Colab L4)**:
  ```bash
  # ubuntu24 全仓 Tier-1 门禁
  just hymotion-test
  python scripts/check_doc_links.py
  # Colab L4 (24GB) 真权重实测（结束后务必 runtime.unassign）
  USE_HF_MODELS=0 PYTHONPATH=python python scripts/run_hymotion_eval.py --mode gpu-colab --model hy_motion_1_0_lite --territory US --allow-restricted-community
  ```
- **Done Definition (`PR-HM07` · `#463` + Colab L4 真权重实测)**:
  - [x] Colab L4 (`22.03 GB`) 使用真实 `HY-Motion-1.0-Lite` (`0.46B`) + `Qwen3-8B (bf16)` + `CLIP-L` 完成 6 类提示词端到端闭环：Phase 1 峰值 `15.897 GB` → 卸载 `0.010 GB` → Phase 2 DiT 峰值 `1.846 GB`（严格 `<= 22.0 GB`），`G-HM01` 数值误差 `<= 3.8e-6`，均值滑速 `0.044 cm/s`，骨长漂移 `0.0002 mm`，权重与报告已归档 Google Drive；
  - [x] `G-HM01 ~ G-HM06` 与 `NEG-HM01 ~ NEG-HM06` 全量验收并形成 Tier Q1 裁决：维持 `synapse` 单仓隔离，暂不跨仓提升。

---

## §6 阶段性退出门禁与生态晋升边界

仅当 **`PR-HM01 ~ PR-HM07`** 全部合入且满足以下 3 项硬性条件，方可向 `all-overview` 提议将通用 6D 动作编解码原语（不含任何 HY-Motion 权重或社区代码）晋升至跨仓层：
1. **Colab L4/A100 实卡全链实证**：真实 `HY-Motion-1.0-Lite` (`0.46B`) 在 L4 `22.5 GB` 预算内稳定跑通 `prompt -> o6dp -> apply_zero_slip_ik_with_rotations -> ComposableHuman+GNM .glb -> fulgur 渲染 -> SSAE + MotionBench`，满足 `max_foot_slide_cm <= 0.5 cm`、`max_bone_length_drift_mm <= 0.02 mm`；
2. **法律净室审计零越界**：`NEG-HM01` 在全栈（`ProviderRouter` + `dervgen_serving` + 8 处训练/RL/打包入口 + `MotionBench` 商用筛选）100% 拦截 EU-27/UK/GB/KR、>1M MAU 与跨模型蒸馏，全仓无 `fbxsdkpy`、`SMPL-NC` `.pkl` 与 `dump_wooden` 二进制入仓；
3. **三层文档与锁步零漂移**：`DESIGN_HY_MOTION_INTEGRATION.md` `§0` 看板全部回写为真实实测证据，`SYN-RFC-0075` 生命周期同步更新，全仓静态门禁与商业防火墙 E2E 100% 绿灯。

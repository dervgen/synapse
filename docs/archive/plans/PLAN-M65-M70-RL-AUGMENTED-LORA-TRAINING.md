---
type: Implementation
title: "M65–M70 RL 增强 3D 模型 LoRA 训练与数据飞轮落地计划 (Horizon 16 Blueprint v1.0)"
description: "承接 SYN-RFC-0070 (v2.0) 与 DESIGN_RL_AUGMENTED_LORA_TRAINING (v2.0)，将三轨 RL（离线 M-DPO/LocalDPO/DenseDPO、在线 Flow-GRPO、四层复合奖励与 PhyMotion 物理验证）拆解为 Horizon 16 (M65–M70 · Waves 58–63) 共 16 个可独立验收的原子 PR (PR-RL01 ~ PR-RL16)，目标封板 Release v7.0.0。"
tags: [synapse, rl, lora, rsi, physics, plan]
status: superseded
stale_after: 2027-11-30T00:00:00Z
---
# M65–M70 RL 增强 3D 模型 LoRA 训练与数据飞轮落地计划 (Horizon 16 Blueprint v1.0)

> **Namespace Alias**: 关联本地架构提案 `SYN-RFC-0070`（区别于生态 `all-overview/rfcs/0070`）。

- **计划版本**: `v1.0`（对应主总纲 [`IMPLEMENTATION_PLAN.md`](../../IMPLEMENTATION_PLAN.md) §4.19）
- **基线版本**: `sautille-stroke/synapse` @ `7ea0d61`（`Release v6.1.0` · Horizon 15 `M61–M64` 全量封板）
- **前置架构与设计文档**:
  - Layer A (架构决议): [`SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md`](../../SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md)
  - Layer B (详细设计 `v2.0`): [`DESIGN_RL_AUGMENTED_LORA_TRAINING.md`](../../DESIGN_RL_AUGMENTED_LORA_TRAINING.md)
- **修订日期**: `2026-11-30` · **操作模型标识**: `[gemini4]`
- **交付规模**: **6 个里程碑（`M65–M70` · Waves 58–63）· `16` 个原子 PR（`PR-RL01 ~ PR-RL16`，单 PR `300~650` 净增行）· ✅ 已全量交付并封板 `Release v7.0.0`**

> [!IMPORTANT]
> **执行铁律（与 [`AGENTS.md`](../../../AGENTS.md) 对齐）**：
> 1. **Worktree 隔离铁律**：每个原子 PR 必须在 `/tmp/synapse-wt-<branch>` 独立 worktree 中实施，严禁直接 push `main`，Commit/PR 标题及首行必须携带 `[<model-tag>]`。
> 2. **轻量核心依赖铁律**：[`pyproject.toml`](../../../pyproject.toml) 基础依赖必须维持 `[numpy, pydantic]`；`mujoco` 置于可选 `[physics]` extra 并强制函数内懒加载；所有新模块确保零 GPU 条件下 `import synapse` 冷导入零重型库加载且单进程 `pytest -m 'not slow' <= 20s`。
> 3. **防静默失败三问与 Fail-Closed 铁律**：严禁以 `np.random` 伪造渲染/评估输出掩盖缺失后端；严格模式缺失依赖或物理发散必须抛对应 `ExitCode`（`10/20/30/40/50/60/61/62`）与 `"agent_fix_hint"`；每项 PR 标记 `✅` 前需同时满足**存在问、接线问、执行问**。
> 4. **5-Tier Import DAG 无环铁律**：[`tools/import_dag_guard.py`](../../../tools/import_dag_guard.py) 注册 `physics` = Tier 2、`rl` = Tier 3，严禁跨层逆向导入或任何循环依赖。
> 5. **文档链接规范**：尚未落地的源码/测试路径（如 `` `python/synapse/rl/...` ``）及跨仓路径（如 `` `../aether/...` ``）在文档中一律使用反引号标注，确保 [`check_doc_links.py`](../../../scripts/check_doc_links.py) 保持 `0 broken links`。

---

## 1. 全局依赖拓扑图 (`Global Dependency DAG`)

```mermaid
flowchart LR
    classDef m65 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef m66 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef m67 fill:#312e81,stroke:#6366f1,color:#eef2ff
    classDef m68 fill:#581c87,stroke:#a855f7,color:#faf5ff
    classDef m69 fill:#7c2d12,stroke:#f97316,color:#fff7ed
    classDef m70 fill:#7f1d1d,stroke:#ef4444,color:#fef2f2

    subgraph W58 ["Wave 58 - M65: Track 1 离线局部偏好对齐"]
        RL01["PR-RL01: 拓扑面掩码/Hausdorff与M-DPO损失"]:::m65
        RL02["PR-RL02: LocalDPO双轨腐蚀与DenseDPO分段"]:::m65
        RL03["PR-RL03: 成对分片与Trainer/Manifest接线"]:::m65
        RL04["PR-RL04: LoRA --mode CLI与Worker Stage"]:::m65
    end

    subgraph W59 ["Wave 59 - M66: Track 3 复合奖励与防Hacking"]
        RL05["PR-RL05: Exit 60-62/DAG/Schemas/Jev Ensemble"]:::m66
        RL06["PR-RL06: 四层CompositeReward与Profile归一化"]:::m66
        RL07["PR-RL07: Self-Paced调度与4信号Hacking检测"]:::m66
    end

    subgraph W60 ["Wave 60 - M67: Track 2 Flow-GRPO与主动挖掘"]
        RL08["PR-RL08: t0-to-1 SDEExplorer与去噪裁剪"]:::m67
        RL09["PR-RL09: 3阶段FlowGRPOTrainer (含QLoRA)"]:::m67
        RL10["PR-RL10: MultiSeed挖掘与4信号ActiveLearning"]:::m67
    end

    subgraph W61 ["Wave 61 - M68: PhyMotion 双轨物理引擎"]
        RL11["PR-RL11: Tier-2解析ZMP/BVH与Humanoid53拟合"]:::m68
        RL12["PR-RL12: 可选MuJoCo与DualVerifier/Reward接线"]:::m68
    end

    subgraph W62 ["Wave 62 - M69: 外部语料与RSI闭环"]
        RL13["PR-RL13: 复用AssetRegistry的6大3D训练语料流"]:::m69
        RL14["PR-RL14: 50场景RL-RSI无状态闭环编排器"]:::m69
    end

    subgraph W63 ["Wave 63 - M70: CLI/Worker/Colab E7与v7封板"]
        RL15["PR-RL15: synapse rl CLI与JobBundle 4 Stages"]:::m70
        RL16["PR-RL16: E7双端验证/wire_guard与v7.0.0封板"]:::m70
    end

    RL01 --> RL02 --> RL03 --> RL04
    RL05 --> RL06 --> RL07
    RL05 --> RL11 --> RL12
    RL06 & RL07 --> RL08 --> RL09
    RL06 & RL03 --> RL10
    RL09 & RL10 & RL12 --> RL13
    RL09 & RL10 & RL12 --> RL14
    RL04 & RL13 & RL14 --> RL15 --> RL16
```

---

## 2. 16 原子 PR 排期矩阵 (`PR-RL01 ~ PR-RL16`)

> **并行度提示**：`M66`（`PR-RL05 ~ RL07`）与 `M68`（`PR-RL11 ~ RL12`）在 `PR-RL05` 合并后可与 `M65` 并行推进。按 Wave 并发约 **12–15 个工作日**（串行约 **26.5 人日**）。

| PR 编号 | 里程碑 / Wave | Worktree 分支名 | 前置依赖 | 预估规模 | 工时 | 核心文件范围 | 验收门禁命令 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **[`PR-RL01`](#pr-rl01)** | M65 / W58 | `feat/rl01-topology-mask-hausdorff-and-mdpo-loss` | `7ea0d61` | ~420 行 | 1.5d | `recon/geometry/metrics.py`, `metrics/roundtrip.py`, `bridge/aether_bridge.py`, `training/losses.py`, `` `tests/test_rl_mdpo_losses.py` `` | `pytest tests/test_rl_mdpo_losses.py tests/test_lora_trainer.py -v` |
| **[`PR-RL02`](#pr-rl02)** | M65 / W58 | `feat/rl02-local-dpo-corruptor-and-dense-dpo` | `PR-RL01` | ~460 行 | 1.5d | `` `training/local_dpo.py` ``, `` `training/dense_dpo.py` ``, `` `tests/test_rl_local_and_dense_dpo.py` `` | `pytest tests/test_rl_local_and_dense_dpo.py -v` |
| **[`PR-RL03`](#pr-rl03)** | M65 / W58 | `feat/rl03-paired-feature-shards-and-trainer-wiring` | `PR-RL02` | ~480 行 | 2.0d | `training/{feature_store,trainer,backbone}.py`, `adapters/lora/manifest.py`, `` `tests/test_rl_paired_trainer.py` `` | `pytest tests/test_rl_paired_trainer.py tests/test_lora_*.py -v` |
| **[`PR-RL04`](#pr-rl04)** | M65 / W58 | `feat/rl04-lora-cli-modes-and-worker-stage` | `PR-RL03` | ~340 行 | 1.0d | `cli/_lora.py`, `pipeline/stages/training.py`, `` `tests/test_rl_lora_cli_modes.py` `` | `pytest tests/test_rl_lora_cli_modes.py tests/test_cli*.py -v` |
| **[`PR-RL05`](#pr-rl05)** | M66 / W59 | `feat/rl05-rl-errors-dag-schemas-and-jev-ensemble` | `7ea0d61` | ~480 行 | 1.5d | `errors.py`, `tools/import_dag_guard.py`, `` `rl/{__init__,schemas}.py` ``, `inspect/jev_critic.py`, `metrics/perceptual.py`, `` `tests/test_rl_schemas_and_jev.py` `` | `python tools/import_dag_guard.py --check && pytest tests/test_rl_schemas_and_jev.py -v` |
| **[`PR-RL06`](#pr-rl06)** | M66 / W59 | `feat/rl06-composite-reward-model` | `PR-RL01`, `PR-RL05` | ~460 行 | 2.0d | `` `rl/reward_model.py` ``, `` `tests/test_rl_composite_reward.py` `` | `pytest tests/test_rl_composite_reward.py -v` |
| **[`PR-RL07`](#pr-rl07)** | M66 / W59 | `feat/rl07-self-paced-scheduler-and-hacking-detector` | `PR-RL06` | ~420 行 | 1.5d | `` `rl/{reward_scheduler,hacking_detector}.py` ``, `` `tests/test_rl_scheduler_and_hacking.py` `` | `pytest tests/test_rl_scheduler_and_hacking.py -v` |
| **[`PR-RL08`](#pr-rl08)** | M67 / W60 | `feat/rl08-sde-explorer-and-denoising-reduction` | `PR-RL07` | ~440 行 | 1.5d | `` `rl/{sde_explorer,denoising_reduction}.py` ``, `` `tests/test_rl_sde_explorer.py` `` | `pytest tests/test_rl_sde_explorer.py -v` |
| **[`PR-RL09`](#pr-rl09)** | M67 / W60 | `feat/rl09-flow-grpo-trainer` | `PR-RL03`, `PR-RL08` | ~560 行 | 2.5d | `` `rl/flow_grpo.py` ``, `` `tests/test_rl_flow_grpo.py` `` | `pytest tests/test_rl_flow_grpo.py -v` |
| **[`PR-RL10`](#pr-rl10)** | M67 / W60 | `feat/rl10-multiseed-mining-and-active-learning` | `PR-RL06`, `PR-RL03` | ~420 行 | 1.5d | `` `rl/data_mining.py` ``, `` `tests/test_rl_data_mining.py` `` | `pytest tests/test_rl_data_mining.py tests/test_rsi_*.py -v` |
| **[`PR-RL11`](#pr-rl11)** | M68 / W61 | `feat/rl11-analytical-physics-and-skeleton-protocol` | `PR-RL05` | ~520 行 | 2.0d | `` `physics/{__init__,schemas,skeleton_recovery,kinematic_validator,analytical_evaluator}.py` ``, `` `tests/test_physics_analytical.py` `` | `pytest tests/test_physics_analytical.py -v && python tools/import_dag_guard.py --check` |
| **[`PR-RL12`](#pr-rl12)** | M68 / W61 | `feat/rl12-mujoco-evaluator-and-dual-verifier-wiring` | `PR-RL11`, `PR-RL06` | ~420 行 | 1.5d | `` `physics/mujoco_evaluator.py` ``, `pyproject.toml`, `rsi/dual_verifier.py`, `` `rl/reward_model.py` ``, `` `tests/test_physics_mujoco_and_verifier.py` `` | `pytest tests/test_physics_mujoco_and_verifier.py tests/test_rsi_*.py -v` |
| **[`PR-RL13`](#pr-rl13)** | M69 / W62 | `feat/rl13-external-corpus-ingestion-over-registry` | `PR-RL09`, `PR-RL10` | ~440 行 | 1.5d | `bench/{scenario,registry}.py`, `` `training/dataset_ingestion.py` ``, `` `tests/test_external_corpus_ingestion.py` `` | `pytest tests/test_external_corpus_ingestion.py tests/test_bench.py -v` |
| **[`PR-RL14`](#pr-rl14)** | M69 / W62 | `feat/rl14-rl-rsi-closed-loop-orchestrator` | `PR-RL09`, `PR-RL10`, `PR-RL12` | ~460 行 | 2.0d | `` `rl/orchestrator.py` ``, `` `tests/test_rl_closed_loop_orchestrator.py` `` | `pytest tests/test_rl_closed_loop_orchestrator.py -v` |
| **[`PR-RL15`](#pr-rl15)** | M70 / W63 | `feat/rl15-rl-cli-and-job-bundle-stages` | `PR-RL04`, `PR-RL13`, `PR-RL14` | ~520 行 | 2.0d | `` `cli/_rl.py` ``, `cli/{_app,_lora}.py`, `` `pipeline/stages/rl.py` ``, `` `tests/test_rl_cli_and_stages.py` `` | `pytest tests/test_rl_cli_and_stages.py tests/test_cli*.py -v` |
| **[`PR-RL16`](#pr-rl16)** | M70 / W63 | `chore/rl16-e7-colab-wire-guard-and-v7-seal` | `PR-RL15` | ~380 行 | 1.5d | `scripts/{run_cpu_verification,colab_runner}.py`, `tools/wire_guard.py`, `docs/WIRE_CONTRACTS.md`, `AGENTS.md`, `pyproject.toml`, `` `tests/test_horizon16_seal.py` `` | 全套 `G-RL1 ~ G-RL8` + `ubuntu24` 全量回归 + `E7` |

---

## 3. M65 (Wave 58)：Track 1 离线局部偏好对齐 (`PR-RL01 ~ PR-RL04`)

<a id="pr-rl01"></a>
### `PR-RL01`: 拓扑缺陷面掩码、`hausdorff_mm` 与掩码感知 `DiffusionDPOLoss`
- **元信息**: 分支 `feat/rl01-topology-mask-hausdorff-and-mdpo-loss` · ~420 行 · 1.5d · 前置 `7ea0d61`
- **目标与现有基线**:
  - 修补 `RV-RL01` 与 `RV-RL03`：对齐 [`recon/geometry/metrics.py`](../../../python/synapse/recon/geometry/metrics.py)、[`aether_bridge.py`](../../../python/synapse/bridge/aether_bridge.py) 与 [`metrics/roundtrip.py`](../../../python/synapse/metrics/roundtrip.py)；为 [`losses.py`](../../../python/synapse/training/losses.py#L347-L427) 扩展正确的 M-DPO/LocalDPO/DenseDPO 掩码与区域感知损失。
- **详细改造清单**:
  1. [`python/synapse/recon/geometry/metrics.py`](../../../python/synapse/recon/geometry/metrics.py)：
     - 新增 `compute_boundary_edge_ratio(vertices, faces) -> float`（基于共享边统计开放边界比例 `boundary_edges / total_unique_edges`）；
     - 新增 `extract_defect_face_mask(vertices, faces, *, check_intersections=True) -> dict[str, Any]`，聚合 [`count_non_manifold_edges`](../../../python/synapse/recon/geometry/metrics.py#L60)、[`count_non_manifold_vertices`](../../../python/synapse/recon/geometry/metrics.py#L118)、`check_degenerate_faces`、`check_self_intersections` 与开放边界相邻面，输出 `face_mask: np.ndarray[bool]`（长度 `F`）、`defect_ratio` 与分类计数；
     - 新增 `project_face_mask_to_frames(vertices, faces, face_mask, cameras, width, height) -> np.ndarray`，利用 [`SoftwareRasterizer`](../../../python/synapse/render_core/rasterizer.py) 三角形重心光栅输出 `[T, H, W]` 像素级可见缺陷掩码，并校验白模投影像素覆盖率。
  2. [`python/synapse/bridge/aether_bridge.py`](../../../python/synapse/bridge/aether_bridge.py) & [`python/synapse/metrics/roundtrip.py`](../../../python/synapse/metrics/roundtrip.py)：
     - 新增 `native_compute_hausdorff(points_a, points_b) -> float | None` 读取 `aether_metrics.compute_chamfer_distance` 返回结果中的 `hausdorff_mm`；
     - 新增 `hausdorff_mm(points_a, points_b, ...) -> float`（支持采样表面与纯 NumPy 双向最大最近邻距离回退）。
  3. [`python/synapse/training/losses.py`](../../../python/synapse/training/losses.py)：
     - 为 `DiffusionDPOLoss.__call__` 新增向后兼容关键字参数 `mask: Any | None = None`、`background_weight: float = 0.05`、`region_masks: list[Any] | None = None`、`segment_weights: Any | None = None`；
     - 当 `mask=None` 且 `region_masks=None` 且 `segment_weights=None` 时走原路径保证 100% 向后兼容；
     - 当传入 `mask` 时，用 `_align_mask_for_loss` 对齐到 `v_tw` 形状，采用**掩码内加权均值归约**（`w = m * (1 - bg_w) + bg_w`）计算 $e_\theta^{(w)}, e_\theta^{(l)}, e_{\text{ref}}^{(w)}, e_{\text{ref}}^{(l)}$；
     - 当传入 `region_masks` 时，独立计算每个区域 $r$ 的 `bg_w=0` 掩码归约 4 项差分 $\Delta^{(r)}$ 并按 $|\mathbf{R}|$ 归一化（空区域防护跳过）；
     - 同步更新 `diffusion_dpo_loss` NumPy parity 函数支持 `mask` 与 `background_weight`。
- **单测与验收** (`` `tests/test_rl_mdpo_losses.py` ``):
  - 断言 `v_theta == v_ref` 时 M-DPO / LocalDPO / DenseDPO 严格等于 $\ln(2)$（误差 `< 1e-6`）；
  - 断言仅在掩码外存在大幅误差时，M-DPO 对掩码外梯度屏蔽（$\lambda_{\text{bg}}=0$ 时掩码外梯度为 `0.0`）；
  - 断言 `region_masks` 复制两份完全相同 ROI 后 loss 数值不变（验证按区域数归一化消除 $\beta$ 倍增 bug）；
  - PyTorch vs NumPy 双轨数值误差 `<= 1e-5`；`hausdorff_mm` 与 `@aether//metrics` 误差 `<= 1e-4`。

---

<a id="pr-rl02"></a>
### `PR-RL02`: `LocalDPO` 双轨局部腐蚀器与 `DenseDPO` 时间分段对齐构造器
- **元信息**: 分支 `feat/rl02-local-dpo-corruptor-and-dense-dpo` · ~460 行 · 1.5d · 前置 `PR-RL01`
- **详细实现清单**:
  1. 新建 `` `python/synapse/training/local_dpo.py` ``：
     - `LocalCorruptConfig`（Pydantic：`spatial_size=(512, 512)`, `temporal_window=(8, 16)`, `num_regions=(1, 3)`, `min_coverage=0.01`, `max_coverage=0.65`, `degradation_mode: Literal["model_inpaint", "procedural_artifact"]`, `seed: int = 42`）；
     - `generate_spatiotemporal_roi_masks(shape_thw, ...) -> list[np.ndarray]`：自适应钳制 ROI 大小不超过 `(H, W)` 并强制校验 R8 覆盖率上下界；
     - `LocalDPOPairConstructor`：
       - `degradation_mode="model_inpaint"`：将加噪 ROI 通过 [`VaceAdapter`](../../../python/synapse/adapters/vace.py)（`VaceTaskMode.MASKED_VIDEO_TO_VIDEO` + `VCUPayload`）执行局部重绘作为 `rejected`，使用 [`ScalpelStitcher`](../../../python/synapse/refine/stitcher.py) / [`border_ring_lab_match`](../../../python/synapse/composite/blend.py) 记录边界环色差；后端不可用时抛 `BackendUnavailableError(30)`；
       - `degradation_mode="procedural_artifact"`：零 GPU 确定性退化（ROI 内局部高斯高频模糊、色块量化条纹或边界撕裂偏移），输出 `(chosen, rejected, region_masks)` 供 CPU/CI 与混合训练使用。
  2. 新建 `` `python/synapse/training/dense_dpo.py` ``：
     - `DenseDPOConfig`（`t_align_range=(0.3, 0.6)`, `segment_frames=17` 对齐 Wan `4k+1`, `tie_margin=0.03`, `static_flow_floor_ratio=0.25`）；
     - `DenseDPOAligner`：按 `t: 0→1` 线性插值构造共享起噪隐态 $x_{t_{\text{align}}} = (1 - t_{\text{align}})x_0 + t_{\text{align}} x_1$，注入双分支局部去噪产生对齐 `(cand_a, cand_b)`；
     - `compute_segment_polarities(scores_a, scores_b, tie_margin)`：输出分段极性 `list[int]`（`+1` / `-1` / `0`）及有效时间权重掩码；
     - `compute_motion_stratification_weights(fgpp_motion_vectors, generated_flows)`：计算样本光流能量分桶权重与 R7 静态退化惩罚因子。
- **单测与验收** (`` `tests/test_rl_local_and_dense_dpo.py` ``):
  - 校验 ROI 掩码覆盖率越界时被 R8 自动截断或拒收；
  - 校验 `model_inpaint` 缺真实传输端时 fail-closed 抛 `BackendUnavailableError(30)`；
  - 校验 `DenseDPO` 在静止序列上触发 R7 静态惩罚，高动态运动且局部一致序列保留正偏好极性。

---

<a id="pr-rl03"></a>
### `PR-RL03`: 成对 WebDataset 分片扩展、`StatelessLoRATrainer` 多模式接线与 `LoRAManifest` 对齐
- **元信息**: 分支 `feat/rl03-paired-feature-shards-and-trainer-wiring` · ~480 行 · 2.0d · 前置 `PR-RL02`
- **详细改造清单**:
  1. [`python/synapse/training/feature_store.py`](../../../python/synapse/training/feature_store.py)：
     - 扩展 `FeatureStoreBuilder.add_preference_sample(sample_id, chosen_frames, rejected_frames, caption, *, defect_mask=None, region_masks=None, segment_polarities=None, fgpp_cond=None)`；
     - `iter_feature_shards` 无损透传 `.chosen_latent.npy`、`.rejected_latent.npy`、`.defect_mask.npy`、`.region_masks.npy`、`.segment_polarities.json`，单样本 SFT 分片读回 100% 兼容。
  2. [`python/synapse/training/trainer.py`](../../../python/synapse/training/trainer.py) & [`backbone.py`](../../../python/synapse/training/backbone.py)：
     - `LoRATrainConfig.loss_mode` 扩展为 `Literal["sft", "dpo", "mdpo", "local_dpo", "dense_dpo"]`，新增 `dpo_background_weight: float = 0.05` 与 `max_region_steps: int = 50`；
     - `_dpo_step` 根据 `loss_mode` 自动提取 `defect_mask`（支持从 `fgpp_cond` 或外部投影掩码对齐）、`region_masks`、`segment_polarities`，实施 **R8 掩码覆盖率校验**（超出 `[0.01, 0.65]` 记告警或按配置熔断）并将 `dpo_mode`、`mask_coverage` 写入 Traceboard；
     - `prepare_lora_training_batch` 与 `run_lora_shard_training` 自动适配成对样本键（`chosen`/`rejected`/`defect_mask`/`region_masks`）。
  3. [`python/synapse/adapters/lora/manifest.py`](../../../python/synapse/adapters/lora/manifest.py#L66-L69)：
     - 修补 `RV-RL13`：在 `_CATEGORY_WHITELIST["motion"]` 兼容 Diffusers `WanTransformer3DModel` 3D 注意力 `blocks\.(?:\d+|\*)\.attn1\..*`（保留既有 `temporal_attn\..*`），使 `motion` LoRA 打包与加载门禁一致放行。
- **单测与验收** (`` `tests/test_rl_paired_trainer.py` ``):
  - 端到端构造包含 `.chosen_latent.npy`/`.rejected_latent.npy`/`.defect_mask.npy` 的 WebDataset `.tar` 分片，依次以 `mdpo`、`local_dpo`、`dense_dpo` 跑通 `StatelessLoRATrainer` 反向传播并验证梯度非零且仅 LoRA 参数更新；
  - 验证 `LoRAManifest(category="motion", target_modules=["blocks.*.attn1.*"])` 校验通过。

---

<a id="pr-rl04"></a>
### `PR-RL04`: `synapse lora train --mode` CLI 语法糖与 `lora_train` Stage 对齐
- **元信息**: 分支 `feat/rl04-lora-cli-modes-and-worker-stage` · ~340 行 · 1.0d · 前置 `PR-RL03`
- **详细改造清单**:
  1. [`python/synapse/cli/_lora.py`](../../../python/synapse/cli/_lora.py)：
     - 为 `synapse lora train` 增加 `--mode` 参数（`choices=["sft", "dpo", "mdpo", "local-dpo", "dense-dpo"]`，注：`grpo` 将于 `PR-RL15` 接入）；
     - 显式实现优先级规则：传入 `--mode` 时归一化连字符（`local-dpo → local_dpo`, `dense-dpo → dense_dpo`）并覆盖 `--config` JSON 中的 `loss_mode`；未传 `--mode` 时沿用 JSON 内 `loss_mode`（默认 `"sft"`）。
  2. [`python/synapse/pipeline/stages/training.py`](../../../python/synapse/pipeline/stages/training.py)：
     - 更新 `handle_lora_train` 透传成对分片与 `loss_mode` 校验，确保 RFC 0039 `JobBundle` 支持离线局部 DPO 全部模式。
- **单测与验收** (`` `tests/test_rl_lora_cli_modes.py` ``):
  - 测试 `--mode` 覆盖 `--config` 优先级、缺分片或非法 mode 时 `--json` 模式返回确定性退出码 `10`/`20` 与 `agent_fix_hint`。

---

## 4. M66 (Wave 59)：Track 3 四层复合奖励、Self-Paced 调度与防 Hacking (`PR-RL05 ~ PR-RL07`)

<a id="pr-rl05"></a>
### `PR-RL05`: 退出码 `60/61/62`、DAG Tier 注册、Schemas、`VisualJev` Hi3DEval Ensemble 与 `identity_embedding_sim`
- **元信息**: 分支 `feat/rl05-rl-errors-dag-schemas-and-jev-ensemble` · ~480 行 · 1.5d · 前置 `7ea0d61`
- **详细实现清单**:
  1. [`python/synapse/errors.py`](../../../python/synapse/errors.py)：新增 `ExitCode.RL_REWARD_HACKING = 60`、`RL_ALL_REJECTED = 61`、`PHYSICS_SIM_FAILURE = 62` 与 `RewardHackingError`、`EmptyAdvantageGroupError`、`PhysicsSimulationError`。
  2. [`tools/import_dag_guard.py`](../../../tools/import_dag_guard.py#L43-L70)：在 `TIER_MAP` 注册 `"physics": 2` 与 `"rl": 3`。
  3. 新建 `` `python/synapse/rl/__init__.py` `` & `` `python/synapse/rl/schemas.py` ``：定义 `CandidateAsset`（双模几何/视频联合校验）、`RewardBreakdown`、`RewardResult`、`FlowGRPOConfig`、`HackingReport`。
  4. [`python/synapse/inspect/jev_critic.py`](../../../python/synapse/inspect/jev_critic.py)：
     - 新增 `VisualJevCritic.compute_reward_score(report) -> float`（基于 6 类严重度的加权 log-odds + soft-max 平滑函数）；
     - 新增 `evaluate_hi3deval(asset_id, image_uris)`（Object / Part / Material 三级 Rubric 评估）；
     - 新增 `EnsembleJevCritic(transports, weights=None)` 输出 `(mean_reward, disagreement_var, reports)`。
  5. [`python/synapse/metrics/perceptual.py`](../../../python/synapse/metrics/perceptual.py)：
     - 新增 `identity_embedding_sim(img_a, img_b, *, backend="auto"|"hog_oracle"|"onnx_arcface")`（默认纯 NumPy 主体/中心裁剪 HOG+色彩特征，可选懒加载用户本地 ONNX ArcFace 模型，零硬编码权重要求）。
- **单测与验收** (`` `tests/test_rl_schemas_and_jev.py` ``):
  - 校验退出码 `60/61/62` JSON 信封序列化；`EnsembleJevCritic` 多运输层分歧方差准确计算；`import_dag_guard.py --check` 零告警。

---

<a id="pr-rl06"></a>
### `PR-RL06`: 四层 `CompositeRewardModel` 与 `profiles.py` 锚定归一化
- **元信息**: 分支 `feat/rl06-composite-reward-model` · ~460 行 · 2.0d · 前置 `PR-RL01`, `PR-RL05`
- **详细实现清单** (`` `python/synapse/rl/reward_model.py` ``):
  1. **Layer 0 硬约束检查**：整合 `validate_mesh_geometry`（可配置 `require_watertight`）、`validate_whitebox_coarseness_floor`（角色白模 $\ge 1500$ 顶点+四肢）、图像 `validate_output_non_degenerate`。
     - `veto_mode="hard_veto"`：任意失败返回 `RewardResult(score=-1.0, verdict="REJECT")`；
     - `veto_mode="grpo_shaped"`：按失败项比例计算 `score = -1.0 + 0.5 * (1.0 - severity) ∈ [-1.0, -0.5]` 与 `verdict="PENALIZED"`，恒严格低于任何合法样本得分 $\ge 0.0$。
  2. **Layer 1 / Layer 2 / Layer 3 软信号评估与归一化**：
     - 所有指标阈值直接从 [`synapse.metrics.profiles`](../../../python/synapse/metrics/profiles.py)（`get_profile_thresholds(profile_name)`，默认 `"rsi_promotion"`）读取，绝不硬编码平行常数表；
     - 按「越低越好」指数衰减与「越高越好」区间映射归一化至 `[0, 1]`，按 `axis_scores={"geom", "texture", "physics", "neural"}` 输出；
     - 在 `PR-RL12` 落地前 Layer 2 通过 `PhysicsEvaluatorProtocol` 默认评估 `foot_sliding_cm` / `bone_length_drift_pct` / `volume_breathing_pct`（接入现有 `metrics.roundtrip`），`PR-RL12` 合入后自动接入完整 `synapse.physics` ZMP/BVH/MuJoCo 评估器。
  3. 集成 Traceboard `rl/reward/*` 埋点。
- **单测与验收** (`` `tests/test_rl_composite_reward.py` ``):
  - 属性断言：任何非流形/自交样本无论纹理/VLM 多高，其总分恒 $\le -0.5 < \text{任意合法样本总分}$；
  - 验证阈值变更自动随 `profiles.py` 联动；验证纯 3D 资产与纯视频资产两种 `CandidateAsset` 均正常评分。

---

<a id="pr-rl07"></a>
### `PR-RL07`: `SelfPacedRewardScheduler`（迟滞+冷却）与四信号 `RewardHackingDetector`
- **元信息**: 分支 `feat/rl07-self-paced-scheduler-and-hacking-detector` · ~420 行 · 1.5d · 前置 `PR-RL06`
- **详细实现清单**:
  1. 新建 `` `python/synapse/rl/reward_scheduler.py` ``：
     - 规范 4 轴权重表 `_PHASE_WEIGHTS`（`{1, 2, 3}` 各阶段均有完整 `{"geom", "texture", "physics", "neural"}` 键且严格和为 `1.0`）；
     - 实现 EMA 更新、最小阶段停留步数 `min_phase_steps`、连续达标次数 `patience`（迟滞防抖）、几何崩溃回退保护（`EMA(geom) < 0.70` 退回 Phase 1）与完整 `state_dict()`/`load_state_dict()`。
  2. 新建 `` `python/synapse/rl/hacking_detector.py` ``：
     - 实现 DESIGN §7.2 定义的 4 路信号（MAD 尖峰、Goodhart 确定性/神经负相关背离、EMA KL 失控、组内多样性坍塌 + R5 自适应噪声上调建议）；
     - 支持 `warmup_steps` 与升阶后 `cooldown_steps` 抑制误报；提供 `raise_if_hacking()` 抛出 `RewardHackingError(60)`；
     - 发射 `rl/hacking/*` Traceboard 标量。
- **单测与验收** (`` `tests/test_rl_scheduler_and_hacking.py` ``):
  - 验证权重和恒等于 `1.0`；验证阈值边界小幅波动不引发反复跳相；
  - 构造合成 Goodhart 攻击（VLM 分飙升但 Chamfer 暴增）精准触发 `goodhart_divergence=True`；构造组内全同样本触发 R5 噪声放大信号，持续 3 步后抛 `RewardHackingError(60)`。

---

## 5. M67 (Wave 60)：Track 2 在线 Flow-GRPO 引擎与主动数据挖掘 (`PR-RL08 ~ PR-RL10`)

<a id="pr-rl08"></a>
### `PR-RL08`: 锁定 `t: 0→1` 的 `SDEExplorer` 与 `DenoisingReductionSchedule`
- **元信息**: 分支 `feat/rl08-sde-explorer-and-denoising-reduction` · ~440 行 · 1.5d · 前置 `PR-RL07`
- **详细实现清单**:
  1. 新建 `` `python/synapse/rl/sde_explorer.py` ``：
     - 严格实现 DESIGN §3.1 推导的 `t: 0→1` 公式：`compute_score_from_velocity(x_t, v_theta, t)`、`compute_sde_drift(...)`、边界安全 `compute_sigma_t(t, noise_scale, t_min=0.02)`；
     - `step_euler_maruyama(...)` 返回 `(x_next, mean_next, log_prob_per_dim)`；
     - `compute_gaussian_log_prob_per_dim(x_next, mean_next, sigma_t, dt)`（严格按 $D$ 维归一化）；
     - `compute_closed_form_kl_per_dim(mean_theta, mean_ref, sigma_t, dt)`；
     - 支持 R5 `boost_noise_scale(factor)`（受 `[noise_min, noise_max]` 钳制）。
  2. 新建 `` `python/synapse/rl/denoising_reduction.py` ``：
     - `DenoisingReductionSchedule(inference_steps=50, active_steps=20, strategy="uniform_mid"|"entropy_weighted")` 生成严格单调递增时间步网格 $0 = t_0 < t_1 < \dots < t_K = 1$ 及活跃 RL 步索引集合 $S_{\text{active}}$。
- **单测与验收** (`` `tests/test_rl_sde_explorer.py` ``):
  - **数学闭式检验**：线性高斯源分布 $x_0 \sim \mathcal{N}(0, I), x_1 \sim \mathcal{N}(\mu_1, \sigma_1^2 I)$ 下，精确速度场驱动的 SDE 经 $K=50$ 步演进到 $t=1$ 后，采样均值与理论 $\mu_1$、方差与 $\sigma_1^2$ 匹配误差 `< 5%`；
  - 断言 `t=0.0` 与 `t=1.0` 全流程零 `NaN`/`Inf`；断言 $D=10^5$ 潜张量下 `exp(log_prob_new - log_prob_old)` 保持在安全浮点区间不溢出。

---

<a id="pr-rl09"></a>
### `PR-RL09`: 三阶段内存安全 `FlowGRPOTrainer`（含 QLoRA、梯度累积与断点续跑）
- **元信息**: 分支 `feat/rl09-flow-grpo-trainer` · ~560 行 · 2.5d · 前置 `PR-RL03`, `PR-RL08`
- **详细实现清单** (`` `python/synapse/rl/flow_grpo.py` ``):
  - 实现 DESIGN §3.2 三阶段执行核：
    1. **Phase A (No-Grad SDE Rollout)**：用同一 Prompt 为 $N$ 个候选执行 `SDEExplorer` 采样，在 `k ∈ S_active` 缓存 detached `(x_t, x_next, t_k, old_log_prob)` 到 CPU 列表；
    2. **Phase B (Reward & Group Advantage)**：把每条轨迹 $x_1^{(i)}$ 通过可插拔解码/光栅/资产回调转为 `CandidateAsset` 送入 `CompositeRewardModel`；检验全拒退码 `61` (`EmptyAdvantageGroupError`) 与零方差安全跳过；调用 `RewardHackingDetector`（触发 R5 增噪或抛退码 `60`）；更新 `SelfPacedRewardScheduler`；
    3. **Phase C (Micro-Batched PPO-Clip + KL)**：对每个 `(i, k)` 重新前向，借助 [`_disable_lora_adapters`](../../../python/synapse/training/trainer.py#L175) 获取 `mean_ref`，累加计算 PPO-Clip + $\beta_{\text{KL}} \bar{D}_{\text{KL}}$，裁剪梯度范数后更新 AdamW（支持 4-bit NF4 `use_qlora` 与 `gradient_checkpointing`）；
  - 复用 `StatelessLoRATrainer` 的 `.safetensors` PEFT 导出及完整 `save_state_dict` / `load_state_dict`（包含优化器、调度器 EMA/阶段、HackingDetector 历史窗口）。
- **单测与验收** (`` `tests/test_rl_flow_grpo.py` ``):
  - 用 `_WhitelistDiT` Mock Backbone + 合成可微目标验证连续 8 步训练后平均奖励显著上升且权重真实更新；
  - 验证全组 Layer-0 失败抛 `EmptyAdvantageGroupError(61)`；全组同分跳过更新并返回 `0`；
  - 验证 `save_state_dict` → 新建实例 `load_state_dict` 后 `step`、scheduler 阶段与下一轮梯度确定性一致；
  - 验证 `use_qlora=True` 模式下照常注入并完成梯度更新。

---

<a id="pr-rl10"></a>
### `PR-RL10`: `MultiSeedVariationMiner` 与四信号 `ActiveLearningSelector`
- **元信息**: 分支 `feat/rl10-multiseed-mining-and-active-learning` · ~420 行 · 1.5d · 前置 `PR-RL06`, `PR-RL03`
- **详细实现清单** (`` `python/synapse/rl/data_mining.py` ``):
  1. **`MultiSeedVariationMiner`**：
     - 同一 Prompt 多种子生成 $N$ 个候选，经 `CompositeRewardModel(veto_mode="hard_veto")` 打分排序；
     - 强制校验 `chosen.layer0_passed == True` 且 `score_chosen - score_rejected >= min_margin`；
     - 完整生成合规 `PreferencePair`（`pair_id`, `prompt`, `chosen_uri`, `rejected_uri`, `condition_key`, `category`, `source="self"`）；
     - 提供 `build_with_golden_anchors(mined_pairs, golden_pairs, builder=...)` 通过 [`PreferenceDatasetBuilder`](../../../python/synapse/rsi/pair_builder.py) 强制满足 **R2 ($\ge 20\%$ L0 黄金样本)**。
  2. **`ActiveLearningSelector`**：
     - 实现 DESIGN §5.2 四信号采集函数（`EnsembleJevCritic` 方差 + 确定性/神经跨层绝对差 `|r_det - r_neural|` + Prompt 跨种子方差 + Jev 信息熵），支持批内去重多样性筛选；
     - 严禁出现任何确定性函数重复调用求方差伪代码。
- **单测与验收** (`` `tests/test_rl_data_mining.py` ``):
  - 验证两个均未过 Layer-0 的候选不产生任何偏序对；低于 `min_margin` 的平局对被过滤；缺黄金对直接被 `PreferenceDatasetBuilder` 拦截（退码 `10`）；
  - 验证对同一高分低分确定性差异与高 VLM 分歧样本，`ActiveLearningSelector` 排序精确高于低分歧确定样本。

---

## 6. M68 (Wave 61)：PhyMotion 双轨物理引擎 (`PR-RL11 ~ PR-RL12`)

<a id="pr-rl11"></a>
### `PR-RL11`: `synapse.physics` (Tier 2) 解析运动学/ZMP/BVH 评估与 `SkeletonRecoveryProtocol`
- **元信息**: 分支 `feat/rl11-analytical-physics-and-skeleton-protocol` · ~520 行 · 2.0d · 前置 `PR-RL05`
- **详细实现清单** (`` `python/synapse/physics/` ``, Tier 2):
  1. `schemas.py`：`SkeletonSequence`（Y-Up `[T, J, 3]` 关节、骨骼连接、接触相、质量分布）、`ZMPResult`、`PhysicsEvalResult`（`kinematic_plausibility`, `contact_balance_score`, `dynamic_feasibility`, `penetration_depth_mm`, `zmp_margin_m`, `composite_physics_score`）及 `PhysicsEvaluatorProtocol`。
  2. `skeleton_recovery.py`：`SkeletonRecoveryProtocol` 协议；内置 Apache-2.0 `Humanoid53SkeletonFitter`（基于 `synapse.render_core.procedural` 14 段人体结构自动拟合骨骼点）；可选 `ExternalSMPLXRecoveryAdapter`（仅读取 `SYNAPSE_SMPLX_MODEL_DIR`，缺失时报错 `AssetNotFoundError(20)` 或按默认策略切换 `Humanoid53`）。
  3. `kinematic_validator.py` & `analytical_evaluator.py`：
     - 运动学限位与三阶导平滑度（Jerk）；
     - Y-Up 重力方向严格求解零力矩点 $(p_x, p_z)$ 并计算到双足支撑凸包的有符号安全裕度 `zmp_margin_m`（联合 `metrics.roundtrip.foot_sliding_cm`）；
     - 利用 `aether_geo.bvh_closest_points` 计算交叉三角形连续穿透深度 `penetration_depth_mm`（保留纯 NumPy/KDTree 回退）。
- **单测与验收** (`` `tests/test_physics_analytical.py` ``):
  - 静态/匀速站立稳定序列得分 `> 0.85`；前倾摔倒（COM 投影大幅偏出足底多边形）或违反膝关节反向折弯/高频 Jerk 抖动被准确判低分；
  - `import_dag_guard.py --check` 验证 `physics` 位于 Tier 2 零越层依赖。

---

<a id="pr-rl12"></a>
### `PR-RL12`: 可选 `[physics]` `MuJoCoPhysicsEvaluator` 与 `DualVerifier` / `CompositeReward` 接线
- **元信息**: 分支 `feat/rl12-mujoco-evaluator-and-dual-verifier-wiring` · ~420 行 · 1.5d · 前置 `PR-RL11`, `PR-RL06`
- **详细改造清单**:
  1. 新建 `` `python/synapse/physics/mujoco_evaluator.py` ``：
     - 严格在方法内部懒加载 `import mujoco`；缺失时在 `backend="mujoco"` 模式下抛 `BackendUnavailableError(30)`（附 `pip install 'synapse[physics]'` 指引）；
     - 基于 `SkeletonSequence` 动态生成最小 MJCF 铰链刚体模型，在重力下运行前向受控 PD 仿真，评估姿态失稳倾倒时间与最大执行器力矩可行性；
     - 监测时间步 `NaN`/发散爆炸及墙钟超时，立即中断并抛出 `PhysicsSimulationError(62)`。
  2. [`pyproject.toml`](../../../pyproject.toml)：新增可选 extra `physics = ["mujoco>=3.1.0"]`（同步纳入 `[full]`）并在 `[[tool.mypy.overrides]]` 加入 `"mujoco"`, `"mujoco.*"` 的 `ignore_missing_imports = true`。
  3. [`python/synapse/rsi/dual_verifier.py`](../../../python/synapse/rsi/dual_verifier.py)：为 `PhysicsThresholds` 增补可选阈值（`max_penetration_depth_mm`, `min_zmp_margin_m`, `min_kinematic_plausibility`），**仅当输入提供对应指标时校验，100% 不破坏原有 3 个必选指标契约**。
  4. `` `python/synapse/rl/reward_model.py` ``：Layer 2 正式接入 `AnalyticalPhysicsEvaluator`（默认）与可选 `MuJoCoPhysicsEvaluator`。
- **单测与验收** (`` `tests/test_physics_mujoco_and_verifier.py` ``):
  - Mock `mujoco` 发散/超时用例严格返回退出码 `62`；缺真实 `mujoco` 包时冷导入 `synapse` 零异常、显式 `backend="mujoco"` 退码 `30`；
  - 既有 `tests/test_rsi_*.py` 全数零回归通过。

---

## 7. M69 (Wave 62)：外部 3D 训练语料复用与自演进闭环 (`PR-RL13 ~ PR-RL14`)

<a id="pr-rl13"></a>
### `PR-RL13`: 基于 `AssetRegistry` 的 6 大外部 3D 数据集训练流式接入
- **元信息**: 分支 `feat/rl13-external-corpus-ingestion-over-registry` · ~440 行 · 1.5d · 前置 `PR-RL09`, `PR-RL10`
- **详细改造清单**:
  1. [`python/synapse/bench/scenario.py`](../../../python/synapse/bench/scenario.py) & [`registry.py`](../../../python/synapse/bench/registry.py)：
     - `AssetSource` 增加 `TANKS_AND_TEMPLES = "tanks_and_temples"`；
     - `AssetRegistry` 新增 `scan_local_corpus(source, root_dir, limit=None)` 批量读取本地外部目录并关联 `ExternalDatasetSpec`。
  2. 新建 `` `python/synapse/training/dataset_ingestion.py` ``（复用而非重建）：
     - 统一流式迭代器 `iter_external_3d_corpus(sources, ..., strict_external=False)`，覆盖 **GSO、Objaverse-XL、ABO、OmniObject3D、Thingi10K、Tanks & Temples**；
     - 逐资产严格执行 `validate_external_license` → `normalize_external_mesh` → `filter_stage0_quality`；
     - 本地离线或 `strict_external=False` 时无缝回退程序化几何代理（确保无外网 CI 100% 跑通）；支持将通过筛选的资产多视角渲染直连 `MultiSeedVariationMiner` 或 `FeatureStoreBuilder`。
- **单测与验收** (`` `tests/test_external_corpus_ingestion.py` ``):
  - 测试 6 类 `AssetSource` 均通过许可证白名单与 Z-up→Y-up 归一化校验；测试禁用许可证（如 `"Proprietary"`）被拒绝退码 `10`；测试零网环境离线通过 `fallback_procedural`。

---

<a id="pr-rl14"></a>
### `PR-RL14`: 50 场景 `RL-RSI` 无状态自演进闭环编排器
- **元信息**: 分支 `feat/rl14-rl-rsi-closed-loop-orchestrator` · ~460 行 · 2.0d · 前置 `PR-RL09`, `PR-RL10`, `PR-RL12`
- **详细实现清单** (`` `python/synapse/rl/orchestrator.py` ``):
  - 实现无状态单轮/多轮闭环器 `RLRSIClosedLoopOrchestrator`（纯 Python + 显式状态序列化，无后台线程或 HTTP 驻留）：
    1. 读取上轮 50 场景 `BenchReport`，由 [`CurriculumManager`](../../../python/synapse/rsi/curriculum.py#L275) 规划弱点挑战场景；
    2. 按配置分支运行 Track 1（`MultiSeedVariationMiner` + `LocalDPOPairConstructor` + `PreferenceDatasetBuilder` + M-DPO/LocalDPO/DenseDPO）或 Track 2（`FlowGRPOTrainer` + `SelfPacedRewardScheduler` + `RewardHackingDetector`）；
    3. 全量产出在 50 场景上计算候选 `BenchReport`，强制调用 [`evaluate_monotonic_promotion(min_scenarios=50, raise_on_reject=False)`](../../../python/synapse/rsi/promotion_gate.py#L145)；
    4. 若未晋升则调用 `record_quarantine` 写入隔离清单、触发定向归因与正交 checkpoint 回滚；若晋升则允许进入 [`MultiLoRAManager`](../../../python/synapse/adapters/lora/manager.py)（附带与既有其它类别 LoRA 的正交投影检查）。
- **单测与验收** (`` `tests/test_rl_closed_loop_orchestrator.py` ``):
  - 模拟 2 轮完整自演进闭环：Round 1 构造单场景退化分支确认触发隔离清单写入与回滚；Round 2 构造全 50 场景单调提升确认晋升 `promoted=True` 并导出安全 `.safetensors`。

---

## 8. M70 (Wave 63)：CLI、`JobBundleWorker`、Colab `E7` 与 `v7.0.0` 封板 (`PR-RL15 ~ PR-RL16`)

<a id="pr-rl15"></a>
### `PR-RL15`: `synapse rl` CLI 命令树、`lora --mode=grpo` 与 `JobBundleWorker` 4 Stages
- **元信息**: 分支 `feat/rl15-rl-cli-and-job-bundle-stages` · ~520 行 · 2.0d · 前置 `PR-RL04`, `PR-RL13`, `PR-RL14`
- **详细实现清单**:
  1. 新建 `` `python/synapse/cli/_rl.py` `` 并挂载到 [`cli/_app.py`](../../../python/synapse/cli/_app.py)：
     - 实现 5 个确定性子命令：`train-grpo`、`mine-pairs`、`construct-local`、`eval-reward`、`schedule`；
     - 全面接入 `_run_with_json_mode` 与 `--traceboard` 开关，异常退出码严格覆盖 `10/20/30/40/50/60/61/62` 并自带 `agent_fix_hint`。
  2. [`python/synapse/cli/_lora.py`](../../../python/synapse/cli/_lora.py)：`--mode` 选项正式加入 `grpo` 路由至 `FlowGRPOTrainer`。
  3. 新建 `` `python/synapse/pipeline/stages/rl.py` ``（并在 `pipeline/stages/__init__.py` 导入注册）：
     - 注册 RFC 0039 `JobBundleWorker` 4 大无状态 Stage：`rl_pair_mine`、`rl_local_dpo_construct`、`rl_reward_eval`、`rl_flow_grpo_train`。
- **单测与验收** (`` `tests/test_rl_cli_and_stages.py` ``):
  - 全覆盖 5 个 `synapse rl` 子命令、`synapse lora train --mode=grpo --mock-backbone --json` 与 4 个 `JobBundle` Stage 的 `--json` 输出校验、缺文件退 `20`、全拒退 `61` 与 Hacking 退 `60`。

---

<a id="pr-rl16"></a>
### `PR-RL16`: `E7` 无卡/Colab 双端实验闭环、`wire_guard` 守卫扩展与 `Release v7.0.0` 封板
- **元信息**: 分支 `chore/rl16-e7-colab-wire-guard-and-v7-seal` · ~380 行 · 1.5d · 前置 `PR-RL15`
- **详细改造清单**:
  1. [`scripts/run_cpu_verification.py`](../../../scripts/run_cpu_verification.py)：新增 **`E7`** 无卡验证闭环（覆盖 M-DPO/LocalDPO/DenseDPO + CompositeReward + Flow-GRPO Mock + Analytical Physics + `RewardHackingDetector` + 50 场景门禁）。
  2. [`scripts/colab_runner.py`](../../../scripts/colab_runner.py)：新增 **`E7`** Google Colab GPU 实验流（自适应 T4/L4/A100 显存预算、4-bit NF4 QLoRA `Wan2.1-1.3B` GRPO、`state.json` 断点续跑、`SIGTERM` 保存、Google Drive SSOT V2.0 `/dervgen/work/{user}/synapse/{date}/{job_id}/` 与 `runtime.unassign()`）。
  3. [`tools/wire_guard.py`](../../../tools/wire_guard.py)：新增 `_check_horizon16_contracts()`，校验 `pyproject.toml == synapse.__version__ >= 7.0.0`、`ExitCode` 包含 `60/61/62`、`synapse.physics`/`synapse.rl` 导出与 5-Tier DAG 注册。
  4. 更新 [`docs/WIRE_CONTRACTS.md`](../../WIRE_CONTRACTS.md)、[`AGENTS.md`](../../../AGENTS.md)、[`CHANGELOG.md`](../../../CHANGELOG.md)、[`pyproject.toml`](../../../pyproject.toml) 至 `7.0.0` 并新增 `` `tests/test_horizon16_seal.py` ``。
- **单测与验收**: `ubuntu24` 与 GitHub Actions 全绿跑通全部 `G-RL1 ~ G-RL8` 反作弊门禁。

---

## 9. 专项风险登记与工程防御矩阵 (`RK-RL01 ~ RK-RL10`)

| 风险编号 | 风险描述 | 触发阶段 | 锁死的工程防御机制 |
| :---: | :--- | :---: | :--- |
| **RK-RL01** | SDE 方向反号（$t: 1\to 0$ 错套 $t: 0\to 1$）或高维 `exp(log_ratio)` 数值溢出 | `M67 (PR-RL08/09)` | 数学推导严格锁定 `trainer.py` `t: 0→1`；均值维度归一化对数似然比 + 钳制 `[-10, 10]`；高斯闭式方差演化单测锁死 |
| **RK-RL02** | `N=4~8` 候选同时保留计算图引发 CUDA OOM | `M67 (PR-RL09)` | 强制三阶段分离：Phase A `no_grad` Rollout 卸载 CPU → Phase B 打分 → Phase C 逐候选逐活跃步微批重算 + 支持 4-bit NF4 QLoRA |
| **RK-RL03** | M-DPO 外侧乘掩码导致 $\ln 2$ 梯度稀释，或 LocalDPO 缺失 `ref_w/theta_l` 项 | `M65 (PR-RL01)` | 掩码内加权归约 + $\lambda_{\text{bg}}=0.05$；4 项区域均值差分 + 与 `v_theta == v_ref ⇒ ln(2)` 恒等测试 |
| **RK-RL04** | `rl ↔ rsi` / `rl ↔ training` 或未注册包名击穿 `import_dag_guard.py` | `M66/M68 (PR-RL05/11)` | `physics=Tier 2`, `rl=Tier 3`；强制单向依赖（禁 `training`/`rsi`/`bench`/`physics` 引 `rl`）并纳入 PR CI 门禁 |
| **RK-RL05** | 早期策略全组微瑕返回 `-1.0` 引发 GRPO 优势为零卡死 | `M66/M67 (PR-RL06/09)` | 分离 `hard_veto`（准入固定 `-1.0`）与 `grpo_shaped`（`[-1.0, -0.5]` 连续惩罚），全拒抛退码 `61`、合法零方差安全跳过 |
| **RK-RL06** | 策略利用 VLM 偏见或高光过拟合骗取高奖励（Reward Hacking） | `M66/M67 (PR-RL07)` | Layer-0 词典序硬屏障 + 4 信号 `RewardHackingDetector`（MAD 尖峰 + Goodhart 背离 + KL 漂移 + 多样性坍塌）触发退码 `60` |
| **RK-RL07** | `SMPL-X` 非商用许可污染或强制 `mujoco` 破坏轻量化 `[numpy, pydantic]` | `M68 (PR-RL11/12)` | 默认 Apache-2.0 `Humanoid53SkeletonFitter` + 纯 NumPy/BVH 解析 ZMP Oracle；`mujoco` 进可选 `[physics]` 懒加载且发散退 `62` |
| **RK-RL08** | `ActiveLearningSelector` 对确定性函数重复求方差恒为 `0` | `M67 (PR-RL10)` | 以 `EnsembleJevCritic` 方差、跨层物理/神经背离度、跨种子方差及 Jev 熵四因子替代无效循环 |
| **RK-RL09** | `motion` LoRA 使用 Diffusers `blocks.*.attn1.*` 被 `LoRAManifest` 拦截 | `M65 (PR-RL03)` | 统一对齐 `manifest.py` `_CATEGORY_WHITELIST["motion"]` 与 `backbone.py` 目标模式并加单测锁死 |
| **RK-RL10** | 外部 3D 数据集下载中断拖垮离线 CI 或出现非宽松协议资产 | `M69 (PR-RL13)` | 强制复用 `AssetRegistry` 许可证白名单、`fallback_procedural` 离线回退及 `@pytest.mark.external_data` 测试隔离 |

---

## 10. 八项可程序化执行反作弊硬门禁 (`G-RL1 ~ G-RL8`)

在 `Horizon 16` 收口及每次阶段验收时，必须在 `ubuntu24` 与本地（快速门禁）依次通过以下 8 项不可篡改的工程门禁：

| 门禁 | 检验目标 | 可执行验证准则 |
| :---: | :--- | :--- |
| **`G-RL1`** | **静态门禁与 5-Tier DAG 零环** | `ruff check python/ tests/ scripts/ tools/ && mypy --strict python/synapse tests/ scripts/ tools/ && python tools/import_dag_guard.py --check && python tools/wire_guard.py --check` 全绿退出 `0` |
| **`G-RL2`** | **轻量化冷导入隔离（零隐式 GPU/MuJoCo/Torch）** | 干净子进程执行 `python -c "import sys, synapse; bad=[m for m in ('torch','mujoco','diffusers','cv2','trimesh') if m in sys.modules]; assert not bad, bad"` 严格通过 |
| **`G-RL3`** | **M-DPO / LocalDPO / DenseDPO 数学恒等与掩码屏蔽** | `v_theta == v_ref` 恒等于 `ln(2)`；掩码外扰动 $\lambda_{\text{bg}}=0$ 时对掩码梯度绝对零影响；PyTorch vs NumPy 误差 `<= 1e-5` |
| **`G-RL4`** | **Flow-GRPO `t: 0→1` SDE 边际一致与无溢出** | 线性高斯场 50 步 SDE 演进分布方差误差 `< 5%`；$D=10^5$ 维度零 `NaN`/`Inf`；模拟 8 步训练奖励单调上升且权重变化 `> 0` |
| **`G-RL5`** | **Layer-0 词典序不可欺骗不变量** | 在随机/对抗样本集上验证 $\max\{\text{score}(\text{invalid})\} \le -0.5 < 0.0 \le \min\{\text{score}(\text{valid})\}$，任何情况下非流形资产均不可超越合法资产 |
| **`G-RL6`** | **四信号 Hacking 检测与 R2 20% 黄金锚点** | 注入 Goodhart 背离或多样性坍塌精确触发 `RewardHackingError(60)`；缺乏黄金锚点或覆盖率越界触发 `ContractValidationError(10)` |
| **`G-RL7`** | **PhyMotion 物理反例拦截与退出码覆盖** | 前倾倾倒 ZMP 越界与关节 Jerk 异常分数显著低于稳态；MuJoCo 发散或超时抛退出码 `62`；全组 Layer-0 失败抛退出码 `61` |
| **`G-RL8`** | **快测 SLA、50 场景门禁与 `E7` 双端闭环** | 单进程 `pytest -m 'not slow' <= 20s`；50 场景单调晋升门禁通过；`scripts/run_cpu_verification.py --exp E7` 全绿且 `check_doc_links.py` 报告 `0 broken links` |

```bash
# ubuntu24 P0 主力机 Horizon 16 全量门禁参考命令
ssh ubuntu24 "cd ~/work/dervgen/synapse && \
  /root/venv-synapse/bin/pytest tests/ -m 'not slow' -q && \
  /root/venv-synapse/bin/ruff check python/ tests/ scripts/ tools/ && \
  /root/venv-synapse/bin/mypy --strict python/synapse tests/ scripts/ tools/ && \
  /root/venv-synapse/bin/python tools/import_dag_guard.py --check && \
  /root/venv-synapse/bin/python tools/wire_guard.py --check --require-aether --require-style && \
  /root/venv-synapse/bin/python scripts/check_doc_links.py && \
  /root/venv-synapse/bin/python scripts/run_cpu_verification.py --exp E7"
```

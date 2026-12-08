---
type: Implementation
title: "MotionBench-v1.1 / v2 视频动作矩阵评估与开源数据集接入改进计划"
description: "修复 MotionBench-v1 评估管线中的 6 项设计缺陷与静默失败隐患，升级 SO(3)/SE(3) 动作矩阵与世界轨迹指标，并落地 EMDB/AIST++/AMASS/BEDLAM/3DPW 标准化适配器与 Staging CLI。"
tags: [synapse, benchmark, motion, recon, metrics, plan]
status: superseded
stale_after: 2027-12-07T00:00:00Z
last_revised: "2026-12-08"
---
# MotionBench-v1.1 / v2 视频动作矩阵评估与开源数据集接入改进计划

- **目标范围**：`synapse.metrics.motion_fidelity` · `synapse.recon.open_motion_datasets` · `synapse.bench.motion_bench` · `synapse.bench.motion_report` · `scripts/run_motion_bench.py` · `scripts/stage_open_motion_benchmark.py` · `benchmarks/motion_bench/`
- **操作模型标识**：`[gemini4-neon]`
- **关联规范**：`R-GOV-03`（零静默失败与防自对比）、`R-GIT-01`~`03`（分支 PR 与零 Lint 门禁）、`R-ENV-03`（节点分流）

---

## 1. 背景与现状审计结论

针对 `MotionBench-v1` 评估“从单目/多视角视频中提取动作矩阵（关节局部旋转 $R_j \in SO(3)$、根位姿 $T_{\text{root}} \in SE(3)$ 与 3D 骨骼轨迹）”的能力，全链路代码审查识别出 6 项高优先级缺陷：

| 编号 | 缺陷模块 | 根因与风险 |
| :--- | :--- | :--- |
| **G1** | `motion_fidelity.py` | `w_mpjpe_mm` 未做刚体 $SE(3)$ 对齐直接算 `||p - g||`，真实数据集（EMDB/AIST++/3DPW）任意世界原点或全局 Yaw 偏移会导致假失败；且世界轨迹精度未纳入综合评分。 |
| **G2** | `motion_fidelity.py` | `compute_joint_geodesic_error_deg` 将 Joint 0（全局 Root 朝向）与 Joints 1..21（父级相对局部旋转）混算，不支持 `(T, J, 3, 3)` / `(T, J, 4, 4)` 矩阵直接输入，缺少 FK 链式旋转累积误差与角速度误差。 |
| **G3** | `run_motion_bench.py` | Tier F（`F01–F03`）`gt_skeleton_relpath` 指向 `multi_person_summary.json`，Runner 仍调用 `MocapKinematics.from_npz()` 导致实机崩溃，且从未接线 `evaluate_multi_person_fidelity()`；`D02` 双渲染器一致性格子亦缺少专用处理器。 |
| **G4** | `run_motion_bench.py` | GPU 模式下先开启 `apply_zero_slip_ik=True` 再令 `raw_kin = pred_kin`，导致 `swing_lift_preservation` 恒为假绿 `1.0`（违背 `R-GOV-03`）。 |
| **G5** | `run_motion_bench.py` + `motion_report.py` | 未加载 `gt_camera_relpath` 计算 2D 重投影 `PCK@0.05` / `RMSE`；同时 HTML 雷达图在指标缺失时静默填充 `default=85.0`，伪造 `Reprojection (85)`。 |
| **G6** | `motion_bench.py` + 数据集接入 | `max_rms_jerk_mps3` 为未校验死代码；缺少开源视频真值集（**EMDB / AIST++ / AMASS / BEDLAM / 3DPW**）统一适配器、离线无 Pickle 规范化 Staging CLI 及非商用学术协议隔离护栏。 |

---

## 2. 改进架构与工作包拆解（WP1–WP5）

```mermaid
flowchart LR
    OPEN["开源动作数据集<br/>EMDB / AIST++ / AMASS<br/>BEDLAM / 3DPW"] -->|"open_motion_datasets.py<br/>+ stage_open_motion_benchmark.py"| CANON["规范 Y-up 米制 SMPL-22<br/>gt/*.npz + camera.json<br/>+ Tier G Manifest (SHA256)"]
    SYN["自研渲染真值 & 多人<br/>Tier A-F (Fulgur / Caelum)"] --> RUNNER["scripts/run_motion_bench.py<br/>Raw Pre-IK + Zero-Slip IK<br/>2D Reproj + D02 + Tier F"]
    CANON --> RUNNER
    RUNNER --> METRICS["synapse.metrics.motion_fidelity<br/>WA-MPJPE / W-MPJPE-First / RTE%<br/>Local/Root/FK-Global SO(3) / AngVel"]
    METRICS --> GATE["MotionBenchGatePolicy<br/>+ 诚实 HTML 雷达图 (N/A 显式标注)"]
```

### WP1：SO(3)/SE(3) 动作矩阵与世界轨迹指标升级
- **交付文件**：`python/synapse/metrics/motion_fidelity.py`、`python/synapse/metrics/__init__.py`
- **关键改动**：
  - 提供纯 NumPy 双向转换 `quats_xyzw_to_matrices` / `matrices_to_quats_xyzw` 与 FK 累积旋转 `compute_fk_global_rotations`，无缝兼容 `(T, J, 4)`、`(T, J, 3, 3)` 与 `(T, J, 4, 4)`。
  - 实现 `compute_world_trajectory_errors`：输出分块刚体对齐 `wa_mpjpe_mm`、首 2 帧对齐漂移 `w_mpjpe_first_mm`（均无尺度作弊）及路径归一化根位移误差 `rte_pct`（原地动作返回 `None` 防除零）。
  - 实现 `compute_motion_matrix_rotation_errors`：拆分 `local_joint_geodesic_err_deg`（Joints `1..J-1`）、`root_rot_err_deg`（扣除常数世界偏移的 Root 跟踪误差）、`global_bone_geodesic_err_deg`（FK 链式误差）和 `angular_vel_err_deg_s`（帧间相对矩阵角速度误差）。
  - 将 `wa_mpjpe_mm`、`local_joint_geodesic_err_deg`、`root_rot_err_deg` 接入 `compute_motion_composite_score`。

### WP2：开源动作数据集统一适配器与离线 Staging CLI
- **交付文件**：`python/synapse/recon/open_motion_datasets.py`、`python/synapse/recon/__init__.py`、`scripts/stage_open_motion_benchmark.py`
- **关键改动**：
  - 支持 **EMDB**（含 `good_frames_mask` 与动态 OpenCV 相机）、**AIST++**（60→30fps 重采样、厘米级 `smpl_scaling` 归一化与多机位标定 JSON）、**AMASS / BEDLAM**（Z-up → Y-up 精确旋转与相机转换）、**3DPW**（多人 track 选择与 OpenCV → Y-up 投影不变变换）。
  - 所有外部研究数据集携带 `OpenMotionDatasetInfo(commercial_allowed=False)` 合规元数据；`stage_open_motion_benchmark.py` 拒绝写入商用训练路径，将 `.pkl` 一次性转为无 Pickle 的规范 `.npz` + `camera.json` + Tier G `MotionBenchManifest`（带 SHA256 摘要）。

### WP3：门禁契约补全与诚实可视化报告
- **交付文件**：`python/synapse/bench/motion_bench.py`、`python/synapse/bench/motion_report.py`
- **关键改动**：
  - 扩展 `MotionBenchClip`（`tier_g_open_real_gt`、`open_benchmark_gt`、`gt_format`、`camera_convention`、`person_count`）与 `ClipEvalOutcome.multi_person_report`。
  - 在 `MotionBenchGatePolicy` 中激活 `max_rms_jerk_mps3`（校准为 `3500.0 m/s^3` 兼顾高速拳击/武术真值与帧间跳变拦截），新增矩阵与世界轨迹硬门禁及 `TRACKED_MOTION_METRICS` 回归追踪项。
  - 修复 `motion_report.py` 雷达图假分：未测量维度渲染 `(N/A)` 而非伪造 `85`；明细表新增 `WA-MPJPE (mm)` 与 `Local SO(3)` 列。

### WP4：Runner 全链路闭环修复与 Manifest/文档同步
- **交付文件**：`scripts/run_motion_bench.py`、`benchmarks/motion_bench/manifest_v1.json`、`benchmarks/motion_bench/README.md`、`justfile`
- **关键改动**：
  - 新增 `_evaluate_multi_person_clip`（加载 `MultiPersonMotionResult.from_dir` 并接线 `evaluate_multi_person_fidelity`）与 `_evaluate_dual_renderer_parity_d02`（校验 `D02` 双渲染器轮廓/投影一致性）。
  - 修复 GPU 模式自对比：以 `apply_zero_slip_ik=False` 获取真实 `raw_kin`，再执行 `apply_zero_slip_ik_with_rotations(raw_kin)`。
  - 接线 `gt_camera_relpath` / 开源数据集相机参数计算 2D 重投影 `PCK@0.05` 与 `RMSE`。
  - 同步 `manifest_v1.json`（为 `F01–F03` 补充显式 `person_count` / `gt_format`）、`benchmarks/motion_bench/README.md`（修正 22-clip 与 Tier A–G 说明）及 `justfile`。

### WP5：测试覆盖、静态门禁与分支 PR 落地
- **交付文件**：`tests/test_open_motion_datasets.py`、`tests/test_motion_bench_metrics.py`、`tests/test_motion_bench_runner.py`
- **验收标准**：
  - `pytest` 全量 motion 相关单测与集成测试 100% 通过；
  - `ruff check` 与 `ruff format --check` 0 告警；
  - `mypy --strict` 0 错误；
  - `python tools/import_dag_guard.py --check` 0 违规；
  - 按 `R-GIT-01` / `R-GIT-02` 在独立分支提交并开启 PR（携带 `[gemini4-neon]` 标识）。

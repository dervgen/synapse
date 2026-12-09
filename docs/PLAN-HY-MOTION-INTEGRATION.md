---
type: Implementation
title: "PLAN-HY-MOTION-INTEGRATION: Tencent HY-Motion 1.0 Text-to-Motion 互操作、许可防火墙与 SSAE 评测接入计划"
description: "遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则，分 4 个原子 PR（PR-HM01 ~ PR-HM04）在 synapse 内接入 HY-Motion 1.0 (1.0B / 0.46B-Lite)：纯 NumPy 201 维 o6dp 编解码与合规防火墙、dervgen_serving 推理侧车与 CLI/Stage、ComposableHuman GLB/零滑步融合及 Clean-Room SSAE 语义对齐评测。"
tags: [synapse, plan, hy_motion, motion_generation, text_to_motion, kinematics, ssae, license, benchmark]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2028-12-09T00:00:00Z
related_repos: [synapse]
---
# Tencent HY-Motion 1.0 接入实施计划 (`PR-HM01 ~ PR-HM04`)

- **计划版本**: `v1.0`
- **基线起点**: `dervgen/synapse` @ `f43462d`（`v7.2.0` + `#414 M88-M91 Plan` + `#415 GNM Plan/RFC` 合入后主干）
- **前置架构规约**: [`SYN-RFC-0075`](SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md)
- **执行模型标识**: `[gemini4-hydrogen]`
- **交付规模**: **4 个单仓原子 PR（`PR-HM01 ~ PR-HM04`，全部严格收敛在 `synapse` 仓库 · 📋 待开始）**

> [!IMPORTANT]
> **治理与合规硬约束（对齐 `all-overview/rfcs/GOVERNANCE.md §10` & [`AGENTS.md`](../AGENTS.md)）**：
> 1. **Tier Q1 单仓实验隔离**：在 `synapse` 内完成真实权重（`0.46B-Lite` / `1.0B`）L4/A100 GPU 推理、零滑步 IK 验收与 SSAE 基准评测前，**严禁**向 `aether` / `fulgur` / `caelum-core` / `foundary` 发起跨仓接口改造。
> 2. **零新增核心依赖 (`R-PY-01`)**：[`pyproject.toml`](../pyproject.toml) 根依赖严守 `[numpy, pydantic]`。`torch` / `torchdiffeq` / `transformers` 仅在 `dervgen_serving` 无状态 GPU 侧车（或独立隔离 Worker）按需懒加载；拒绝引入专有 `fbxsdkpy`。
> 3. **`Tencent HY-Motion 1.0 Community License` 合规防火墙 (`NEG-HM01`)**：
>    - `STUDIO_MODEL_PROFILES` 中标定 `license_id="Tencent-HY-Motion-1.0-Community"`、`commercial_allowed=False`；
>    - 阻断 `commercial_only=True`、域外地区（**EU / UK / KR**）及 **>1M MAU** 未授权调用；
>    - 严格依据 `License.txt §5(b)` 禁止 `HY-Motion` 生成样本流入任何非 HY-Motion 系 AI 模型训练/蒸馏管线（`FeatureStoreBuilder` / `LocalDPO` / `FlowGRPO`）。
> 4. **与 `M88–M91` 并发无冲突**：`M88-02` / `M90-03` 改造既有 V2M 侧车（`GVHMR`/`WHAM`），本计划新增 T2M `o6dp` 编解码与侧车端口，物理隔离不碰撞。

---

## 1. 实核 `Tencent-Hunyuan/HY-Motion-1.0` 技术基线与防踩坑清单

经实盘审查 `Tencent-Hunyuan/HY-Motion-1.0` 源码、`License.txt`、`stats/{Mean,Std}.npy` 与 `dump_wooden` 资产，关键对齐边界如下：

| 维度 | 实测规格 (`HY-Motion-1.0`) | `synapse` 适配重点与防踩坑 |
|---|---|---|
| **模型族与算力门槛** | `HY-Motion-1.0`（`1.0B`, min `26 GB` VRAM）<br/>`HY-Motion-1.0-Lite`（`0.46B`, min `24 GB` VRAM，支持禁用/卸载 LLM 改写器）<br/>Flow Matching `euler` ODE 50 步 + `Qwen3-8B` (`4096D`) + `CLIP-ViT-L/14` (`768D`) | 通过 `dervgen_serving` LRU 单卡侧车管理显存；支持 `USE_HF_MODELS=0` 本地离线挂载及 `disable_prompt_engineering=True` 在单张 `L4 (24GB)` 跑通 `0.46B-Lite` |
| **动作向量与统计量** | `o6dp` `201` 维向量（`Mean.npy`/`Std.npy` 实测 `shape (201,) float64`，其中 `[135, 136, 137]` `Std < 1e-3` 为骨盆相对自身零偏移） | 纯 NumPy 反标准化与切分：`[0:3]` 全局 `transl`、`[3:9]` Root 6D、`[9:135]` 21 局部关节 6D、`[135:201]` 22×3 辅助坐标；严防 `Std` 近零维除零/放噪 |
| **6D 旋转与四元数序陷阱** | `matrix_to_rotation_6d` 取旋转矩阵**前两行 `[R[0,:], R[1,:]]`**；`matrix_to_quaternion` 返回 **`WXYZ`**（实部在前）；平滑使用 SavGol(`11,5`) + SLERP(`sigma=1.0`) | **高危坑点**：`synapse.recon.types.MocapKinematics` 与 `motion_fidelity.py` 全链路严格采用 **`XYZW`** 四元数序且常见列向正交化差异；`hymotion_codec.py` 必须按行做 Gram-Schmidt 正交化并显式执行 `WXYZ -> XYZW` 转换 |
| **骨骼层级与坐标系** | `dump_wooden/joint_names.json` 前 22 关节为 `Pelvis..R_Wrist`，`kintree.bin[:22] = [-1, 0, 0, 0, ...]`，右手系 **Y-Up `+Z` 前向 `+X` 左侧**，高度 `~1.731 m` | 与 `synapse.recon.motion_extract.SMPL22_JOINT_NAMES` / `SMPL22_PARENTS` **100% 序号对齐**；但 `dump_wooden` 静止足底在 `y=-1.161 m`，需做地面 `min_y -> 0` 校准并衔接 `kinematics.py` Two-Bone IK 锁定脚滑（`<= 0.5 cm`） |
| **时长 / 帧率 / 后处理** | `output_mesh_fps=30`，默认 `train_frames=360`（单次 `0.67s ~ 12.0s` / `20 ~ 360 frames`）；`t2m_runtime` 可选调用 `fbxsdkpy`（未装则回退 `dict`） | 放弃专有 `fbxsdkpy`，直接输出 `MocapKinematics`、规范无 Pickle `.npz` 与 `ComposableHuman` 蒙皮 `.glb` 动画 |

---

## 2. 四张原子 PR 拆解 (`PR-HM01 ~ PR-HM04`)

```mermaid
flowchart LR
    H01["PR-HM01<br/>纯NumPy o6dp 201维编解码<br/>+ WXYZ/XYZW 桥 & 零滑步 IK<br/>+ 地域/MAU/零蒸馏防火墙"]
    H02["PR-HM02<br/>dervgen_serving HYMotion1Adapter<br/>+ text-to-motion CLI & Stage<br/>(Fail-Closed 30)"]
    H03["PR-HM03<br/>ComposableHuman 65骨重定向<br/>+ GLB 导出 (零 fbxsdkpy)<br/>+ 与 GNM Head 躯首融合"]
    H04["PR-HM04<br/>Clean-Room SSAE 语义评测<br/>+ MotionBench 闭环 & Colab SOP<br/>+ FlowHMR/跨仓评估决策"]

    H01 --> H02 --> H03 --> H04
```

| PR 编号 | 分支名（拟定） | 预估规模 | 核心文件范围（拟定） | 验收标准与门禁 | 状态 |
|---|---|---:|---|---|---|
| **`PR-HM01`** | `feat/hymotion-01-o6dp-codec-and-firewall` | ~520 行 | `python/synapse/recon/hymotion_codec.py`, `python/synapse/models/profiles.py`, `python/synapse/orchestration/provider_router.py`, `python/synapse/training/feature_store.py`, `tests/test_hymotion_codec_and_firewall.py` | 1. 纯 NumPy `decode_o6dp_to_kinematics` / `encode_kinematics_to_o6dp` 含行主序 6D、Gram-Schmidt、`WXYZ↔XYZW`、`Mean/Std`（1e-3 掩码）及与 `kinematics.py` Two-Bone IK 闭环（`foot_sliding_cm <= 0.5 cm`），数值对比参考实现 `<= 1e-5`；<br/>2. `STUDIO_MODEL_PROFILES` 注册 `hy_motion_1_0` / `hy_motion_1_0_lite`（`commercial_allowed=False`, `Tencent-HY-Motion-1.0-Community`）；<br/>3. `NEG-HM01` 单元测试验证 `commercial_only=True`、EU/UK/KR 地域及向 `FeatureStoreBuilder`/RL 注入 `hy_motion` 样本全部抛 `ContractValidationError(10)`；<br/>4. `ruff` / `mypy --strict` / `import_dag_guard` 全绿 | 🔲 待开始 |
| **`PR-HM02`** | `feat/hymotion-02-serving-and-cli-stage` | ~560 行 | `python/dervgen_serving/hymotion_adapter.py`, `python/dervgen_serving/studio_adapters.py`, `python/synapse/recon/hymotion_client.py`, `python/synapse/cli/_recon.py`, `python/synapse/pipeline/stages/recon.py`, `tests/test_hymotion_serving_and_cli.py` | 1. `HYMotion1Adapter` 接入 `VRAMBudgetManager` LRU，支持 `1.0B` / `0.46B-Lite`、`USE_HF_MODELS=0` 离线目录与 `disable_prompt_engineering`；<br/>2. 注册 CLI `synapse recon text-to-motion --json` 与 `JobBundleWorker` `text_to_motion` Stage；<br/>3. 缺权重或 GPU 不可用严格退码 `30`（`NEG-HM02`）；Mock 传输测试全链输出规范 `MocapKinematics` | 🔲 待开始 |
| **`PR-HM03`** | `feat/hymotion-03-retarget-glb-and-gnm-fusion` | ~500 行 | `python/synapse/recon/_human_rig.py`, `python/synapse/recon/composable_human.py`, `python/synapse/recon/motion_extract.py`, `tests/test_hymotion_composable_export.py` | 1. 新增 `SMPL22 -> Soldier/Michelle/ComposableHuman-65` 全链无 `fbxsdkpy` 蒙皮 `.glb` 动画导出与可选 `dump_wooden` 二进制模板加载；<br/>2. 支持将 `HY-Motion` 躯干/下肢骨骼序列与 `SYN-RFC-0072 §10` (`GNM Head`) 表情 `ARKit52` / 颈首混合叠加到同一 `ComposableHuman` `.glb`，骨长漂移 `<= 0.02 mm`、`foot_sliding_cm <= 0.5 cm` | 🔲 待开始 |
| **`PR-HM04`** | `feat/hymotion-04-ssae-metrics-and-bench` | ~480 行 | `python/synapse/metrics/motion_ssae.py`, `python/synapse/bench/motion_bench.py`, `python/synapse/bench/motion_report.py`, `scripts/run_hymotion_eval.py`, `tests/test_hymotion_ssae_and_bench.py` | 1. Clean-Room 实现 `motion_ssae.py`（6 类提示词探针 `Yes/No` 语义对齐打分 + 复用 `ProviderRouter` 视觉 API，零 GCS 绑定）；<br/>2. 在 `MotionBench-v1.1` 打通 “文本生动作 → 渲染视频 → `gvhmr/wham_comm` 逆向重建” 双端闭环及 Colab `L4/A100` 实卡烟测脚本；<br/>3. 输出 `HY-Motion 1.0` 量化与 `FlowHMR` 预研评审报告 | 🔲 待开始 |

---

## 3. 阶段性退出门禁与生态晋升边界

仅当 **`PR-HM01 ~ PR-HM04`** 全部完成且满足以下条件，才评估是否向 `all-overview` 提议将部分标准 6D 动作表示或引擎侧播放扩展晋升至跨仓层：
1. **L4/A100 实卡全链实证**：在 Colab GPU 使用真实 `HY-Motion-1.0-Lite` (`0.46B`) 完成端到端 `prompt -> o6dp -> zero-slip IK -> ComposableHuman .glb -> fulgur 渲染 -> SSAE + MotionBench` 全链闭环；
2. **法律净室审计零越界**：确认 `NEG-HM01` 完全阻断 EU/UK/KR 未授权商用分发与跨模型训练蒸馏路径，且全域无 `fbxsdkpy` 与非商用 SMPL `.pkl` 强依赖。

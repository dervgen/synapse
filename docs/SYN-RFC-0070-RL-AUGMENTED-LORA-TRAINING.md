---
type: RFC
rfc_status: Implemented
title: "SYN-RFC-0070: RL 增强 3D 模型 LoRA 训练与数据收集框架 (RL-Augmented 3D Model LoRA Training & Data Collection Framework)"
description: "确立 Synapse Horizon 16 (M65–M70) 三轨强化学习（离线局部偏好 M-DPO/LocalDPO/DenseDPO、在线 Flow-GRPO 与四层复合奖励）及正交 LoRA 自演进数据闭环的顶层架构决策与跨模块契约。"
tags: [synapse, rl, lora, rsi, training]
status: active
last_revised: "2026-12-08"
stale_after: 2027-11-30T00:00:00Z
rfc_id: "SYN-RFC-0070"
---
# SYN-RFC-0070: RL 增强 3D 模型 LoRA 训练与数据收集框架
# (RL-Augmented 3D Model LoRA Training & Data Collection Framework)

> **Namespace Alias**: `SYN-RFC-0070` (repo-local design RFC). Not to be confused with ecosystem-canonical `all-overview/rfcs/0070` (`fulgur-web-core-and-web-runtime-architecture.md`).

- **RFC 编号**: `SYN-RFC-0070`
- **文档状态**: `Implemented (v2.0 — Horizon 16 M65–M70 已合入并随 Release v7.0.0 封板；M71–M73 完成 MuJoCo 16 刚体与工作流加固)`
- **创建与修订**: v1.0 (`2026-11-30`, `[opus4.6]`) → **v2.0 源码级评审与三层拆分 (`2026-11-30`, `[gemini4]`)**
- **关联详细设计 (Layer B)**: [DESIGN_RL_AUGMENTED_LORA_TRAINING.md](DESIGN_RL_AUGMENTED_LORA_TRAINING.md)（完整数学公式、接口签名、状态机与纠偏台账 `RV-RL01 ~ RV-RL18`）
- **关联落地计划 (Layer C)**: [plans/PLAN-M65-M70-RL-AUGMENTED-LORA-TRAINING.md](archive/plans/PLAN-M65-M70-RL-AUGMENTED-LORA-TRAINING.md)（`M65–M70` · Waves 58–63 · `PR-RL01 ~ PR-RL16`）
- **延伸与衔接规范**: [DESIGN_LORA_PIPELINE.md](DESIGN_LORA_PIPELINE.md) · [DESIGN_RSI_FLYWHEEL.md](DESIGN_RSI_FLYWHEEL.md) · [PLAN-ALGO-TRAINING-DATA-PIPELINE.md](archive/plans/PLAN-ALGO-TRAINING-DATA-PIPELINE.md)
- **关联生态规约**: [SYN-RFC-0060](SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) · [SYN-RFC-0061](SYN-RFC-0061-LOCAL-REFINEMENT-AND-MULTI-MODEL-FUSION.md) · [SYN-RFC-0062](SYN-RFC-0062-INVERSE-RENDERING-AND-3D-NEURAL-CLOSED-LOOP.md) · [SYN-RFC-0063](SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md) · `RFC 0039` (`JobBundle`) · `RFC 0044` (`FGPP` & 15 分钟熔断)

---

## 1. 摘要、目标与非目标 (Summary, Goals & Non-Goals)

### 1.1 核心目标 (Goals)
1. **突破纯离线 DPO 分布天花板**：在保留现有参考锚定 `DiffusionDPOLoss`（$\beta=500$）与 `PreferenceDatasetBuilder`（$\ge 20\%$ 黄金锚点）为基线的前提下，构建「**Track 1 局部离线偏好（M-DPO / LocalDPO / DenseDPO）→ Track 2 在线探索（Flow-GRPO + Self-Paced Curriculum）→ Track 3 四层复合奖励（确定性验证器 + 几何 + 物理 + VLM Ensemble）**」三轨协同体系。
2. **消除运动偏置与全局粒度失配**：通过掩码内加权 `M-DPO`、ROI 局部 `LocalDPO` 与部分加噪时间分段 `DenseDPO`，将梯度精确聚焦至非流形/自交/伪影区域，并消除对高动态物理运动的惩罚。
3. **打通自包含、零幻觉的工程闭环**：严格遵守 `synapse` `v6.1.0` 五层单向依赖 DAG（`tools/import_dag_guard.py`）、Rectified Flow `t: 0→1` 数学约定、双轨纯 NumPy/可选重依赖策略与 `Synapse-Bench` `50` 场景单调晋升门禁。

### 1.2 非目标 (Non-Goals)
- **严禁违反 Server-side Zero-Python 铁律**：不新增常驻 HTTP/WebSocket 训练大盘或调度守护进程；在线 RL 与数据挖掘均作为无状态 CLI / RFC 0039 `JobBundleWorker` 单步阶段运行后即刻退出。
- **严禁破坏基础轻量化依赖契约**：`pyproject.toml` 核心依赖保持 `[numpy, pydantic]`；`mujoco` 放入可选 `[physics]` extra 并强制延迟加载，默认提供纯 NumPy 解析物理 Oracle。
- **严禁捆绑非商用授权权重**：不内置 SMPL-X 商用受限资产或 ArcFace 权重；默认提供 Apache-2.0 `Humanoid-53` 骨骼拟合器与纯 NumPy 特征 Oracle，并支持用户显式挂接外部权重。
- **严禁新建平行的 `synapse/datasets/`**：外部 3D 数据集准入规范、许可证白名单与缓存定位统一复用既有 `synapse.bench.scenario` 与 `synapse.bench.registry`（`M50` 成果），批量训练流式读取置于 `synapse.training.dataset_ingestion`。

---

## 2. 背景与 v1.0 评审纠偏摘要 (Context & Review Remediation)

v1.0 草案提出了三轨 RL 宏观方向，但在对照 `synapse` `v6.1.0`（`7ea0d61`）源码与跨仓基线核验时，共检出 **18 项实现偏差与数学漏洞（`RV-RL01 ~ RV-RL18`）**。以下摘要 P0 级必改项，全量逐行对照见 Layer B [DESIGN_RL_AUGMENTED_LORA_TRAINING.md §0](DESIGN_RL_AUGMENTED_LORA_TRAINING.md#rv-rl-ledger)：

| 编号 | 级别 | v1.0 隐患摘要 | v2.0 架构决议 |
| :--- | :---: | :--- | :--- |
| **`RV-RL01`** | 🔴 P0 | M-DPO 将 3D 面掩码直接乘在全局标量 loss 外侧（产生常数 $\ln 2$ 稀释）；LocalDPO 误用 DDPM 2 项差分且缺面积归一化；引用不存在的 `base_model.inpaint` / `composite.scalpel` | 改用掩码内加权均值 + $\lambda_{\text{bg}}$ 背景防漂移，3D 缺陷面经光栅化投影至潜空间 `[B, 1, τ, H//8, W//8]`；LocalDPO 修正为 4 项参考锚定速度场差值并用 `VaceAdapter` + `ScalpelStitcher` |
| **`RV-RL02`** | 🔴 P0 | Flow-GRPO 未绑定 `synapse` 的 `t: 0→1`（$x_0$ 噪声→$x_1$ 数据）方向，缺少 $\sigma_t$ 边界除零防护、高维对数似然比溢出防护及 3 阶段显存控制 | 锁定 `t: 0→1` 精确正交 SDE 漂移与解析 KL 公式；采用维均值归一化对数比与「无梯度 Rollout → 评分 → 微批重算梯度」三阶段设计（兼容 QLoRA 与断点续跑） |
| **`RV-RL03`** | 🔴 P0 | 引用不存在模块/符号；写死已过时的 `30` 场景与已封板的 `M64`；忽略既有的 `bench.registry` 与 `fulgur::dynamics` 纯 Jolt 无 Python 绑定现状 | 全部对齐 `v6.1.0` 真实符号；场景数锁定 `>= 50`；里程碑重新编号为 **Horizon 16 (`M65–M70`)**；复用 `bench.registry` + `aether_metrics.compute_chamfer_distance` |
| **`RV-RL04`** | 🔴 P0 | `rl/data_mining ↔ rsi/pair_builder`、`rl/reward_scheduler ↔ rsi/curriculum` 与 `rl ↔ training` 双向循环依赖将击穿 `import_dag_guard.py` | 严格注册 **`physics` = Tier 2**、**`rl` = Tier 3**；禁止 `rsi`/`training`/`bench` 反向导入 `rl`，由 Tier 4 (`cli`/`pipeline`) 与单向 `rl → training/rsi/bench` 编排 |

---

## 3. 总体架构：三轨 RL × 五类正交 LoRA × 5-Tier DAG

### 3.1 5-Tier 无环包拓扑与三轨数据流

```mermaid
flowchart LR
    subgraph T01 ["Tier 0-1: 契约与指标底座"]
        ERR["errors (Exit 60/61/62)"]
        BR["bridge (aether_geo/metrics)"]
        MET["metrics (profiles/perceptual/roundtrip)"]
    end

    subgraph T2 ["Tier 2: 领域算法与物理"]
        RECON["recon / inspect (Jev & Topo Gate)"]
        PHY["physics (Tier 2 新增: ZMP/BVH/MuJoCo)"]
    end

    subgraph T3 ["Tier 3: 训练、评测、RSI 与 RL"]
        TRN["training (M-DPO/LocalDPO/DenseDPO/Ingestion)"]
        RSI["rsi (DualVerifier/PairBuilder/Curriculum)"]
        BENCH["bench (50 Scenarios / AssetRegistry)"]
        RL["rl (Tier 3 新增: FlowGRPO/Reward/Mining)"]
    end

    subgraph T4 ["Tier 4: 无状态执行入口"]
        PIPE["pipeline.stages.rl & training"]
        CLI["cli._rl & cli._lora"]
    end

    ERR & BR --> MET
    MET --> RECON & PHY
    RECON --> PHY
    RECON & PHY --> RSI
    RECON & MET --> TRN
    BENCH --> TRN & RSI & RL
    TRN & RSI & PHY & RECON --> RL
    RL & TRN & RSI --> PIPE & CLI
```

### 3.2 五类正交 LoRA × 三轨 RL 训练矩阵（对齐 `synapse.metrics.profiles`）

| LoRA 类别 | Track 1 (离线偏好) | Track 2 (在线探索) | 主导奖励信号 (`profiles.py` 规范键名) |
| :--- | :--- | :--- | :--- |
| `style` | 参考锚定 DPO (ACEScg 分级对) | Flow-GRPO | `border_ring_ciede2000`, `light_dir_error_deg`, `albedo_delta_e00` |
| `identity` | 参考锚定 DPO (多视角转台对) | Flow-GRPO | `dino_cosine_sim`, `identity_embedding_sim`, `lpips_vgg` |
| `control` | **M-DPO** (2D/潜空间拓扑缺陷掩码) | Flow-GRPO | `depth_rmse_m`, `normal_angular_error_deg`, `silhouette_iou`, `hausdorff_mm` |
| `whitebox` | **LocalDPO** (`512×512` ROI 区域对齐) | Flow-GRPO | `chamfer_mm`, `f_score_1mm`, `psnr_db`, `patch_lpips` |
| `motion` | **DenseDPO** (分段时序 + 运动分层) | Flow-GRPO | `foot_sliding_cm`, `bone_length_drift_pct`, `volume_breathing_pct`, `temporal_warp_error` |

---

## 4. 核心规约与安全红线 (Technical Principles & Contracts)

1. **Rectified Flow 时间方向锁定（`t: 0 → 1`）**：与 `StatelessLoRATrainer` 一致，固定插值 $x_t = (1-t)x_0 + t x_1$（$x_0$ 为高斯噪声，$x_1$ 为真值目标，$v = x_1 - x_0$）。所有离线 DPO 变体与在线 Flow-GRPO SDE 均在此唯一时间约定下推导。
2. **四层复合奖励与词典序硬屏障 (Lexicographic Barrier)**：
   - **Layer 0（确定性几何/物理验证器）**：流形度、水密性（按需）、退化面、BVH 自交、白模下限拥有绝对优先权。提供 `hard_veto`（严格数据集准入/门禁固定返回 `-1.0` 与 `"REJECT"`）与 `grpo_shaped`（仅在组内 RL 探索时将违规映射到 $[-1.0, -0.5]$ 连续惩罚，严格低于合法样本最低分 $0.0$），兼顾 R1 不可欺骗红线与早期梯度可用性。
   - **Layer 1（可微几何与 FGPP 保真度）**、**Layer 2（PhyMotion 动力学：`AnalyticalPhysicsEvaluator` 零依赖 Oracle + 可选 `MuJoCoPhysicsEvaluator`）**、**Layer 3（`EnsembleJevCritic` Hi3DEval + `dino_cosine_sim` + `identity_embedding_sim` + `lpips_vgg`）** 统一归一化至 `synapse.metrics.profiles` 阈值坐标系，由 `SelfPacedRewardScheduler`（`geom` → `texture` → `physics` + `neural` 含迟滞冷却）动态聚合。
3. **防坍塌八大红线 (`R1–R8`)**：
   - 继承 `R1` 禁止纯神经回声室、`R2` 强制混采 $\ge 20\%$ L0 黄金样本（经 `PreferenceDatasetBuilder`）、`R3` 50 场景单调晋升门禁 + 正交隔离回滚、`R4` 阈值单调不降；
   - 新增 `R5` 自适应 SDE 噪声注入防模式坍缩、`R6` 四信号 `RewardHackingDetector`（MAD 尖峰 + Goodhart 主/辅脱钩 + KL 漂移 + 组内多样性坍塌）、`R7` `DenseDPO` 光流分层抗静止偏置、`R8` 掩码覆盖率上下界 `[0.01, 0.65]` 与单区域最大步数防局部过拟合。
4. **确定性退出码与无状态编排**：
   - 新增 `ExitCode.RL_REWARD_HACKING = 60`、`ExitCode.RL_ALL_REJECTED = 61`、`ExitCode.PHYSICS_SIM_FAILURE = 62`（均携带 `"agent_fix_hint"` 并支持 `--json` 纯结构化输出）；
   - 新增 `synapse rl {train-grpo, mine-pairs, construct-local, eval-reward, schedule}`、增强 `synapse lora train --mode={sft,dpo,mdpo,local-dpo,dense-dpo,grpo}`，并映射为 `JobBundleWorker` 4 个标准阶段；
   - 全程集成 `synapse.observability.get_probe()` 低基数 Traceboard 标量与表格埋点。

---

## 5. 分阶段实施路线图 (Horizon 16 · M65–M70 ✅ 已随 `Release v7.0.0` 封板)

总工程量已按 **6 个里程碑（`M65–M70` / Waves 58–63）、16 个原子 PR（`PR-RL01 ~ PR-RL16`）**全量交付并封板 **`Release v7.0.0`**（`PR #282, #284–#287`；后续 `M71–M73` / `PR #295, #297` 完成 16 刚体 `MuJoCoPhysicsEvaluator` 与共享作业封装）：

| 里程碑 / Wave | PR 范围 | 核心交付物 | 前置条件 | 关键门禁 |
| :--- | :--- | :--- | :--- | :--- |
| **M65 (W58)** | `PR-RL01 ~ RL04` | M-DPO/LocalDPO/DenseDPO 损失核、双轨局部腐蚀器、成对分片存储与 `--mode` CLI 接线 | `v6.1.0` (`7ea0d61`) | `DiffusionDPOLoss` 恒等/掩码梯度单测 + `import_dag_guard` |
| **M66 (W59)** | `PR-RL05 ~ RL07` | Exit Code `60/61/62`、DAG Tier 注册、`VisualJev` Hi3DEval Ensemble、`CompositeRewardModel`、Self-Paced 调度器与 4 信号 Hacking 检测器 | `M65`（可部分并行） | Layer-0 词典序不变量测试 + `profiles` 对齐测试 |
| **M67 (W60)** | `PR-RL08 ~ RL10` | `t: 0→1` `SDEExplorer`、去噪步裁剪、3 阶段 `FlowGRPOTrainer`（含 QLoRA/续跑）、`MultiSeedVariationMiner` 与真不确定性 `ActiveLearningSelector` | `M66` | SDE 边际分布方差等价性 + 模拟训练 reward 单调上升 |
| **M68 (W61)** | `PR-RL11 ~ RL12` | `synapse.physics`（Tier 2）双轨 ZMP/穿透/运动学验证、`Humanoid-53` 骨骼恢复、可选 `[physics]` MuJoCo 与 `DualVerifierEngine` 接线 | `PR-RL05` | 物理反例拦截 + 缺 MuJoCo 冷导入零崩溃与 `--strict` 退 `30`/`62` |
| **M69 (W62)** | `PR-RL13 ~ RL14` | 基于 `AssetRegistry` 的 6 大外部 3D 数据集流式训练接入 + 无状态 50 场景自演进闭环编排器 | `M67 + M68` | 离线 `fallback_procedural` 零网络全绿 + 闭环隔离回滚测试 |
| **M70 (W63)** | `PR-RL15 ~ RL16` | `synapse rl` 全套 CLI、`JobBundleWorker` 4 阶段、`run_cpu_verification`/`colab_runner` `E7` 闭环、`wire_guard` H16 守卫与 `v7.0.0` 封板 | `M69` | `G-RL1 ~ G-RL8` 8 项反作弊硬门禁 + `ubuntu24` & Colab 双端全绿 |

---

## 6. 关键架构决策与替代方案权衡 (Decisions & Trade-offs)

| 决策维度 | 选定方案 | 否决方案及原因 |
| :--- | :--- | :--- |
| **在线 RL 范式** | **Flow-GRPO（组内相对优势）** | 否决 PPO：视频 DiT 上维护与策略等大的 Value/Critic 网络将额外耗尽 40%+ 显存且冷启动极易震荡 |
| **3D 物理引擎桥接** | **Tier 2 解析 ZMP/BVH Oracle + 可选 `[physics]` MuJoCo + 插件化 `PhysicsEvaluatorProtocol`** | 否决硬绑定 `fulgur::dynamics`/SMPL-X：当前 `fulgur` Jolt 物理尚无 Python 绑定且 SMPL-X 权重具非商用限制，双轨协议既保证零 GPU CI 可验又保留原生/MuJoCo 挂接点 |
| **Layer-0 否决形态** | **双模式（数据集准入固定 `-1.0`；GRPO 探索组内词典序连续惩罚 `[-1.0, -0.5]`）** | 否决单一二值 `-1.0`：早期白模或新域探索常在整组产生轻度自交，纯 `-1.0` 会频繁触发全部淘汰导致零有效优势梯度 |
| **外部 3D 语料复用** | **扩展 `bench.registry` + 新建 `training.dataset_ingestion`** | 否决新建 `synapse/datasets/`：会与 M50 落地的 `AssetSource`/`ExternalDatasetSpec`/许可证白名单形成重复注册表与双份实现 |

---

## 7. 上下游依赖矩阵 (Cross-RFC Dependency Matrix)

| 上下游规范 | 交互契约 | 本 RFC 约束与增量 |
| :--- | :--- | :--- |
| **RFC 0039 (`JobBundle`)** | 无状态容器单步执行 | 新增 `rl_mine_pairs`, `rl_construct_local`, `rl_eval_reward`, `rl_train_grpo` Stage；扩展退出码 `60/61/62` |
| **RFC 0044 (`FGPP` & 白模底线)** | 15 通道 `34 B/px` 与 $\ge 1500$ 顶点白模检查 | 作为 Layer-0 前置守卫及 `M-DPO` / `DenseDPO` 光流与掩码真值源 |
| **SYN-RFC-0060 / 0062** | 逆向 3D 重建与可微光栅闭环 | 闭环材质对齐输出入池训练样本，重建门禁指标复用至 Reward Layer 1 |
| **SYN-RFC-0061** | `512×512` ROI 局部修补与 `ScalpelStitcher` | 共用 ROI 掩码生成、16px CIE LAB 边界匹配与 `VaceAdapter` MV2V 局部修补 |
| **SYN-RFC-0063** | 4 级测试金字塔与 50 场景门禁 | RL 全部门禁与 `E7` 纳入 Tier-2/Tier-3 回归及 `G-RL1 ~ G-RL8` |

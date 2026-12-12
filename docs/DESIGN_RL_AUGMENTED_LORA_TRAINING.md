---
type: Design
title: "RL 增强 3D 模型 LoRA 训练与数据收集框架详细设计 (SYN-RFC-0070 Layer B Specification)"
description: "SYN-RFC-0070 v2.0 详细工程设计规范：涵盖 RV-RL01~RV-RL18 源码级评审纠偏、5-Tier 无环 DAG、Rectified Flow t:0->1 数学闭式推导、M-DPO/LocalDPO/DenseDPO、Flow-GRPO 三阶段内存优化执行核、四层复合奖励、PhyMotion 物理验证与防坍塌红线。"
tags: [synapse, rl, lora, rsi, physics, training]
status: active
last_revised: "2026-12-08"
stale_after: 2027-11-30T00:00:00Z
---
# RL 增强 3D 模型 LoRA 训练与数据收集框架详细设计 (SYN-RFC-0070 Layer B)

> **Namespace Alias**: `SYN-RFC-0070` (repo-local design RFC). Not to be confused with ecosystem-canonical `all-overview/rfcs/0070` (`fulgur-web-core-and-web-runtime-architecture.md`).

- **设计版本**: `v2.0`（立项评审基于 `v6.1.0` @ `7ea0d61`；**现已于 `Horizon 16` (`M65–M70` · `PR #282, #284–#287`) 全量落地并随 `Release v7.0.0` 封板**，`M71–M73` (`PR #295, #297`) 进一步补齐 16 刚体 MuJoCo 与工作流聚合）
- **关联规范 (Layer A)**: [SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md](SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md)
- **关联实施计划 (Layer C)**: [plans/PLAN-M65-M70-RL-AUGMENTED-LORA-TRAINING.md](archive/plans/PLAN-M65-M70-RL-AUGMENTED-LORA-TRAINING.md)（Horizon 16 · `M65–M70` · Waves 58–63 · `PR-RL01 ~ PR-RL16`）
- **基线前序文档**: [DESIGN_LORA_PIPELINE.md](DESIGN_LORA_PIPELINE.md) · [DESIGN_RSI_FLYWHEEL.md](DESIGN_RSI_FLYWHEEL.md) · [PLAN-ALGO-TRAINING-DATA-PIPELINE.md](archive/plans/PLAN-ALGO-TRAINING-DATA-PIPELINE.md)
- **操作模型标识**: v1.0 (`[opus4.6]`) → v2.0 深度评审与工程化修订 (`[gemini4]`)

---

<a id="rv-rl-ledger"></a>
## 0. v1.0 → v2.0 源码级深度评审纠偏台账 (`RV-RL01 ~ RV-RL18` · ✅ 均已随 M65–M70 落地收口)

对照立项时 `synapse` `v6.1.0` 源码及兄弟仓库基线，对 v1.0 草案实施逐条审计并锁死以下 18 项纠偏（以下 `RV-RL01 ~ RV-RL18` 均已在 `Release v7.0.0` M65–M70 合入代码中修复交付）：

| 纠偏编号 | 严重度 | v1.0 问题与实证位置 | v2.0 精确工程修正 |
| :---: | :---: | :--- | :--- |
| **`RV-RL01`** | 🔴 P0 | **M-DPO / LocalDPO 数学与作用域错误**：(1) [`losses.py:347`](../python/synapse/training/losses.py#L347) `DiffusionDPOLoss` 作用于 5D 潜变量 `[B, C, τ, H//8, W//8]` 而非 3D 网格面序列 `[F]`；(2) v1.0 将面掩码 $\mathbf{M}$ 乘在标量 $\log\sigma(\cdot)$ 外侧导致未选中区产生常数 $\ln 2$ 梯度稀释；(3) v1.0 L154 的 LocalDPO 公式丢弃了 $\epsilon_\theta(x_L)$ 与 $\epsilon_{\text{ref}}(x_W)$（退化为无排斥且在 $\theta=\text{ref}$ 处非零），混用 DDPM $\epsilon$ 与无归一化 $\sum_r$；(4) 引用不存在的 `base_model.inpaint` 与 `synapse.composite.scalpel`。 | (1) 3D 面缺陷经光栅化投影至 `[T, H, W]` 后由 `_temporal_compress_and_spatial_ds`（`trainer.py:193`）与 `_align_mask_for_loss`（`losses.py:31`）对齐到潜网格，同时单列未来 3D Token `[B, L]` 域分支；(2) 掩码内加权均值 + 背景保底权重 $\lambda_{\text{bg}}\in[0.05,0.1]$（对齐 `FlowMatchingLoss`）；(3) 修正 LocalDPO 为 4 项参考锚定速度场区域均值差；(4) 改用 `synapse.adapters.vace.VaceAdapter` (`MV2V`) 与 `synapse.refine.stitcher.ScalpelStitcher`。 |
| **`RV-RL02`** | 🔴 P0 | **Flow-GRPO 缺乏与 `synapse` `t: 0→1` 约定的匹配及显存保护**：[`trainer.py:984`](../python/synapse/training/trainer.py#L984) 使用 $x_t = (1-t)x_0 + t x_1$；v1.0 未给出 ODE→SDE 精确漂移符号、$\sigma_t$ 在 $t\to 0/1$ 边界奇点防护、百万维潜空间 `exp(log_ratio)` 数值溢出防护与 OOM 规避。 | 给出锁定 `t: 0→1` 的严格 SDE 漂移 $\mu_\theta$、边界安全噪声 $\sigma_t = a\sqrt{(1-t)/\max(t, t_{\min})}$、维均值归一化对数似然比、`_disable_lora_adapters` 解析 KL 公式，以及「无梯度 Rollout → Reward → 微批重算梯度」三阶段内存安全执行器（含完整 `save_state_dict`/`load_state_dict` 断点续跑）。 |
| **`RV-RL03`** | 🔴 P0 | **幻觉符号、过期计数与里程碑撞号**：(1) `topology.py` 无 `check_boundary_edges`/`euler_characteristic`/`non_manifold_edges`；`metrics.py` 无 `hausdorff_distance`；`intersections.py` 为 `check_self_intersections`；(2) [`cli/_lora.py:474`](../python/synapse/cli/_lora.py#L474) 无 `--mode` 参数；(3) `Synapse-Bench` 已在 v6.0.0 扩至 **`50` 场景**（`test_horizon14_seal.py:35`），非 `30` 场景；(4) **`M64` 已于 `#277` 封板**；(5) `bench.scenario`/`bench.registry`（M50）已实现 5 大外部数据集模型与许可证/Stage-0 过滤，无需再新建平行 `synapse/datasets/`；(6) `../fulgur/engine/dynamics/` 为纯 Jolt 实现且无 Python 绑定。 | (1) 对齐 [`recon/geometry/metrics.py`](../python/synapse/recon/geometry/metrics.py)（`compute_euler_characteristic`, `count_non_manifold_edges`）与 [`intersections.py`](../python/synapse/recon/geometry/intersections.py)（`check_self_intersections`），在 `metrics/roundtrip.py` + `aether_bridge.py` 暴露 `hausdorff_mm`（`aether_metrics.compute_chamfer_distance` 已自带 `hausdorff_mm`）与 `compute_boundary_edge_ratio`；(2) 规划 `--mode` CLI 语法糖；(3) 统一锁定 `50` 场景；(4) 重新编排为 **Horizon 16 (`M65–M70`, Waves 58–63)**；(5) 扩展 `bench.registry` + `training.dataset_ingestion`；(6) 明确 `fulgur::dynamics` 当前无 Python 绑定。 |
| **`RV-RL04`** | 🔴 P0 | **5-Tier Import DAG 循环依赖与未注册包报错**：[`tools/import_dag_guard.py`](../tools/import_dag_guard.py#L43-L70) 强制全作用域（含函数内懒加载）`tier[src] >= tier[dst]` 且严禁循环与未登记包；v1.0 中 `rl ↔ rsi`、`rl ↔ training` 与新建 `datasets/` 将直接导致 DAG 校验崩溃。 | 在 `TIER_MAP` 注册 **`physics` = Tier 2**、**`rl` = Tier 3**；锁死单向引用规则：`rl` 可单向引入 `{training, rsi, bench, physics, inspect, recon}`，但 `training`/`rsi`/`bench`/`physics` **严禁**引入 `rl`（Tier 4 `cli`/`pipeline` 负责外部编排）。 |
| **`RV-RL05`** | 🟠 P1 | **生态 RFC 撞号与 OKF 三层治理缺失**：`../all-overview/rfcs/0070-fulgur-web-core-and-web-runtime-architecture.md` 已占用 0070；原文档缺 OKF Frontmatter、Namespace Alias 与 RFC/Design/Plan 分层，且未接入 `docs/index.md` 与 `IMPLEMENTATION_PLAN.md`。 | 拆分为 Layer A [`SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md`](SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md)（$\le 450$ 行）、Layer B 本文档（`v2.0`）、Layer C [`PLAN-M65-M70`](archive/plans/PLAN-M65-M70-RL-AUGMENTED-LORA-TRAINING.md)，补齐 OKF 头、Namespace Alias 与三大索引同步。 |
| **`RV-RL06`** | 🟠 P1 | **`CompositeRewardModel` 键名崩溃与粗粒度 `-1.0` 停滞**：v1.0 `SelfPacedRewardScheduler` 返回 `w_geom/w_tex/w_phys` 而 `CompositeRewardModel` 读取 `geom/physics/neural` 必抛 `KeyError`；且未定义 `CandidateAsset`、未绑定 `profiles.py` 量纲、未考虑早期全组略微自交均返回 `-1.0` 导致 GRPO 优势退化。 | 统一规范 4 轴权重键名 `{"geom", "texture", "physics", "neural"}`；增加升阶迟滞与冷却周期；定义 Pydantic `CandidateAsset` 联合体；区分严格 `hard_veto`（固定 `-1.0`）与 `grpo_shaped` 词典序连续惩罚区间 `[-1.0, -0.5]`；所有软指标归一化锚定 `synapse.metrics.profiles`。 |
| **`RV-RL07`** | 🟠 P1 | **`ActiveLearningSelector` 确定性伪不确定性与 `PreferencePair` 缺字段**：对确定性 `compute_reward(c)` 循环 5 次其方差恒为 `0`；`MultiSeedVariationMiner` 漏填必需字段 `pair_id`/`prompt`/`category` 且未校验 Layer-0 胜出底线及 R2 20% 黄金锚点。 | 用「Ensemble VLM 分歧度 + 确定性/神经跨层分歧 `|r_det - r_neural|` + Prompt 跨种子奖励方差 + Jev 信息熵」替代无效循环；补全 `PreferencePair` 必填字段与 `min_margin` 过滤，强制经 `PreferenceDatasetBuilder` 混采 $\ge 20\%$ 黄金锚点。 |
| **`RV-RL08`** | 🟠 P1 | **DenseDPO 规范空心化**：仅 4 行概述，未给出 `t: 0→1` 共享噪声对齐点、时间分段极性阈值及静态偏置对冲机制。 | 完整定义部分加噪对齐点 $t_{\text{align}} \in [0.3, 0.6]$、Wan `4k+1` 子片段切分、带平局容差 $\delta$ 的片段偏好极性，以及基于 FGPP `MotionVector.XY` 的运动能量分层抽样与静态退化惩罚。 |
| **`RV-RL09`** | 🟠 P1 | **离线成对分片、Worker Stages 与可观测性缺失**：`FeatureStoreBuilder` 当前仅支持单样本 `.latent.npy`，无从训练 M-DPO/LocalDPO/DenseDPO；缺失 RFC 0039 `JobBundleWorker` Stages 与 Traceboard 埋点契约。 | 扩展 `FeatureStoreBuilder` 支持成对分片格式；规划 `pipeline/stages/rl.py` 4 个无状态 Stage 与 `rl/*`、`physics/*` 低基数 Traceboard 指标集。 |
| **`RV-RL10`** | 🟠 P1 | **退出码 `60/61/62` 仅有注释**：[`errors.py`](../python/synapse/errors.py#L24) 尚无 `ExitCode` 枚举值、异常子类及 `render-farm` 恢复语义。 | 在 `errors.py` 正式增补 `RL_REWARD_HACKING = 60`、`RL_ALL_REJECTED = 61`、`PHYSICS_SIM_FAILURE = 62` 及对应 `SynapseError` 子类（含 `"agent_fix_hint"`）。 |
| **`RV-RL11`** | 🟠 P1 | **SMPL-X 版权与 MuJoCo 重依赖阻塞轻量化契约**：SMPL-X 权重具非商用限制；`mujoco` 若进核心依赖将破坏 `[numpy, pydantic]` 原则与冷导入速度。 | `SkeletonRecoveryProtocol` 默认使用 Apache-2.0 `Humanoid-53` 骨骼拟合，SMPL-X 仅作用户自供路径挂接；`mujoco` 放入可选 `[physics]` extra 懒加载，默认由纯 NumPy `AnalyticalPhysicsEvaluator` 计算 Y-up ZMP 稳定裕度与 `aether_geo` BVH 连续穿透深度。 |
| **`RV-RL12`** | 🟠 P1 | **`RewardHackingDetector` 空桩与 R5/R8 未落位**：仅 2 个占位方法，缺统计阈值定义，且未落实 R5（自适应噪声）与 R8（掩码覆盖率防过拟合）。 | 设计四信号检测器：MAD 滑动尖峰检测（带暖启动与升阶冷却）、Goodhart 确定性/神经背离度、EMA KL 散度失控检测、组内生成多样性坍塌（先行放大 R5 SDE 噪声，持续失败触发退出码 `60`）；R8 强制掩码覆盖率 `[0.01, 0.65]` 与单区域步数上限。 |
| **`RV-RL13`** | 🟠 P1 | **`LoRAManifest` 对 `motion` 类别与 Diffusers `attn1` 冲突及 QLoRA 兼容缺失**：[`manifest.py:66`](../python/synapse/adapters/lora/manifest.py#L66) 仅允许 `temporal_attn.*`，但 [`backbone.py:65`](../python/synapse/training/backbone.py#L65) 对 Diffusers `WanTransformer3DModel` 的 `motion` 映射为 `blocks.*.attn1.*`（3D 时空自注意）。 | 在 M65 `PR-RL03` 同步对齐 `_CATEGORY_WHITELIST["motion"]` 支持 Diffusers `blocks.*.attn1.*`；在 `FlowGRPOConfig` 显式集成 4-bit NF4 `use_qlora` 与 `gradient_checkpointing` 支持。 |
| **`RV-RL14`** | 🟠 P1 | **LocalDPO 腐蚀器双轨缺口**：v1.0 默认需加载真实基座模型执行 `inpaint`，导致无卡 CI 无法测试 LocalDPO 数据构造。 | 定义显式 `degradation_mode: "model_inpaint" | "procedural_artifact"`：GPU 侧调用 `VaceAdapter` MV2V 局部生成真实伪影；CPU/CI 侧提供确定性物理退化生成（条纹/块效应/法线抖动），严格模式不可隐式降级。 |
| **`RV-RL15`** | 🟠 P1 | **LoRA 矩阵指标名失配与 ArcFace 缺口**：`depth_rmse`、`normal_angular_error`、`ArcFace` 与 `profiles.py` 规范键名不一致且仓内尚无 `identity_embedding_sim`。 | 统一采用 `profiles.py` 规范键（`depth_rmse_m`, `normal_angular_error_deg`, `albedo_delta_e00`, `psnr_db` 等）；在 `metrics/perceptual.py` 新增可选 `identity_embedding_sim`（ONNX/ArcFace 可选 + 纯 NumPy 面部裁剪 HOG/色彩 Oracle）。 |
| **`RV-RL16`** | 🟡 P2 | **`VisualJevCritic` 梯度饱和与单模型偏见**：[`jev_critic.py:562`](../python/synapse/inspect/jev_critic.py#L562) `1 - max_sev` 导致次优样本打分全打平，缺乏 Hi3DEval 分级与多评审集成。 | 新增连续平滑聚合 `compute_reward_score`（加权 log-odds + 软最大值）、Hi3DEval Object/Part/Material 三级 Rubric 提示词与多传输层 `EnsembleJevCritic`（返回均值与分歧方差）。 |
| **`RV-RL17`** | 🟡 P2 | **缺少 Colab 显存预算矩阵与 `E7` 断点续跑规范**：Flow-GRPO 需多候选 rollout，未评估 T4 (16GB) / L4 (24GB) / A100 (40-80GB) 显存可行性。 | 补齐 T4/L4/A100 分级策略表（Denoising Reduction + NF4 QLoRA + CPU 卸载参考模型），新增 `E7` 实验接入 `run_cpu_verification.py` 与 `colab_runner.py`（Drive SSOT V2.0 + `SIGTERM` + `runtime.unassign()`）。 |
| **`RV-RL18`** | 🟡 P2 | **原 7 阶段路线图粒度过粗且缺反作弊门禁**：`M64–M71` 单步跨度 2–4 周（千行级 PR 违背 `300~750` 行铁律）。 | 拆解为 **Horizon 16（`M65–M70` · Waves 58–63 · `16` 个原子 PR `PR-RL01 ~ PR-RL16`）**，配套 `10` 项风险对策表与 `8` 项可程序化执行反作弊门禁 `G-RL1 ~ G-RL8`。 |

---

## 1. 架构总览：五类正交 LoRA × 5-Tier 无环包边界

### 1.1 五类正交 LoRA × 三轨 RL 规范矩阵（对齐 `synapse.metrics.profiles`）

| LoRA 类别 | Track 1 离线对齐 | Track 2 在线探索 | Track 3 主导奖励键名（100% 对齐 `profiles.py`） | 关键可微/物理约束 |
| :--- | :--- | :--- | :--- | :--- |
| **`style`** | 参考锚定 `DPO` (`ACEScg` 分级对) | `Flow-GRPO` | `border_ring_ciede2000`, `light_dir_error_deg`, `albedo_delta_e00` | ACEScg 线性能量守恒 + 软肩单调性 |
| **`identity`** | 参考锚定 `DPO` (多视角转台对) | `Flow-GRPO` | `dino_cosine_sim`, `identity_embedding_sim`, `lpips_vgg` | `Cryptomatte.ID` 前景空域掩码防背景串扰 |
| **`control`** | **`M-DPO`** (缺陷面光栅投影掩码) | `Flow-GRPO` | `depth_rmse_m`, `normal_angular_error_deg`, `silhouette_iou`, `hausdorff_mm` | Layer-0 `validate_mesh_geometry` 零容忍底线 |
| **`whitebox`** | **`LocalDPO`** (`512×512` ROI 区域对齐) | `Flow-GRPO` | `chamfer_mm`, `f_score_1mm`, `psnr_db`, `patch_lpips` | RFC 0044 白模底线（$\ge 1500$ 顶点 + 四肢） |
| **`motion`** | **`DenseDPO`** (`4k+1` 分段 + 运动分层) | `Flow-GRPO` | `foot_sliding_cm`, `bone_length_drift_pct`, `volume_breathing_pct`, `temporal_warp_error` | PhyMotion ZMP 平衡 + 禁止静态偏置惩罚 |

### 1.2 5-Tier Import DAG 注册与依赖防线

[`tools/import_dag_guard.py`](../tools/import_dag_guard.py) 在 **module-level 与函数内局部 import** 均强制 `tier[src] >= tier[dst]` 且全图强连通分量 (SCC) 严格为单点：

| 新增/扩展包 | 注册 Tier | 允许依赖的下游包 | 严禁被何层导入 |
| :--- | :---: | :--- | :--- |
| **`synapse.physics`** (新增) | **Tier 2** | `errors`, `bridge` (T0); `metrics` (T1); `recon`, `render_core` (T0/T2) | 严禁被 T0/T1 导入；`recon` 不得反引 `physics` |
| **`synapse.rl`** (新增) | **Tier 3** | `errors`, `observability`, `fgpp`, `bridge` (T0); `metrics`, `style` (T1); `adapters`, `inspect`, `recon`, `physics` (T2); `bench`, `rsi`, `training` (T3 单向) | **`training`, `rsi`, `bench`, `physics` 一律严禁反向导入 `rl`** |
| `synapse.training.local_dpo` / `dense_dpo` / `dataset_ingestion` | **Tier 3** | `errors`, `observability`, `bridge` (T0); `metrics`, `style` (T1); `adapters`, `composite`, `refine`, `inspect`, `recon` (T2); `bench` (T3 单向) | `bench` 与 T0–T2 严禁反向导入 `training` |
| `synapse.cli._rl` / `synapse.pipeline.stages.rl` | **Tier 4** | 所有 T0–T3（含 `rl`, `training`, `rsi`, `physics`） | 仅作无状态执行入口 |

```mermaid
flowchart TD
    T0["Tier 0: errors · bridge · fgpp · observability · render_core"]
    T1["Tier 1: metrics · style · models"]
    T2A["Tier 2: recon · inspect · adapters · refine · composite"]
    T2B["Tier 2 (新增): physics (Analytical + Optional MuJoCo)"]
    T3A["Tier 3: bench · training (M-DPO/LocalDPO/DenseDPO/Ingestion) · rsi"]
    T3B["Tier 3 (新增): rl (FlowGRPO · CompositeReward · Mining · Orchestrator)"]
    T4["Tier 4: cli._rl · cli._lora · pipeline.stages.rl"]

    T0 --> T1 --> T2A --> T2B
    T2A & T2B --> T3A
    T3A & T2B & T2A --> T3B
    T3A & T3B --> T4
```

---

## 2. Track 1: 离线局部偏好对齐 (`DPO → M-DPO → LocalDPO → DenseDPO`)

### 2.1 基线保留与 `DiffusionDPOLoss` 统一掩码扩展

保留现有 [`DiffusionDPOLoss`](../python/synapse/training/losses.py#L347-L427)（$\beta=500.0$）4/6 参语义为向后兼容基线（当 `mask=None` 且 `region_masks=None` 时数值 100% 不变）。

**修正后的 M-DPO 掩码内加权归约公式（解决 `RV-RL01` 稀释缺陷）**：
设空间-时间潜空间权重掩码为 $\mathbf{M} \in [0, 1]^{B \times 1 \times \tau \times H_z \times W_z}$，背景正则下界为 $\lambda_{\text{bg}} \in [0.0, 1.0)$（推荐默认 $0.05$，避免背景特征无梯度漂移），定义逐要素权重 $\mathbf{W} = \mathbf{M}(1 - \lambda_{\text{bg}}) + \lambda_{\text{bg}}$。则每个样本 $b$ 的策略与参考误差为：

$$e_{\theta}^{(w)} = \frac{\sum \mathbf{W} \odot \|v_{\theta}^{(w)} - v_{\text{target}}^{(w)}\|_2^2}{\max(\sum \mathbf{W}, 10^{-8})}, \quad e_{\theta}^{(l)} = \frac{\sum \mathbf{W} \odot \|v_{\theta}^{(l)} - v_{\text{target}}^{(l)}\|_2^2}{\max(\sum \mathbf{W}, 10^{-8})}$$

参考模型 $e_{\text{ref}}^{(w)}, e_{\text{ref}}^{(l)}$ 同理（复用 `_disable_lora_adapters(module)` 计算）。最终 M-DPO 损失为：

$$\mathcal{L}_{\text{M-DPO}} = -\mathbb{E}\left[\log\sigma\left(-\beta \Big((e_{\theta}^{(w)} - e_{\text{ref}}^{(w)}) - (e_{\theta}^{(l)} - e_{\text{ref}}^{(l)})\Big)\right)\right]$$

当 `v_theta == v_ref` 时，$\text{logit} \equiv 0 \implies \mathcal{L}_{\text{M-DPO}} \equiv \ln(2)$，与扩散 DPO 理论零点严格一致；且在 $\mathbf{M}=0, \lambda_{\text{bg}}=0$ 退化情形下用 `torch.where` 安全返还零梯度标量（与 `FlowMatchingLoss` 一致）。

### 2.2 3D Face 缺陷提取、光栅投影与双域适配

在 `synapse.recon.geometry.metrics` 与 `synapse.metrics.roundtrip` 对齐现有函数后新增以下基础设施：
1. **`extract_defect_face_mask(vertices, faces, ...)`**：综合 [`compute_euler_characteristic`](../python/synapse/recon/geometry/metrics.py#L19)、[`count_non_manifold_edges`](../python/synapse/recon/geometry/metrics.py#L60)、[`count_non_manifold_vertices`](../python/synapse/recon/geometry/metrics.py#L118)、`compute_boundary_edge_ratio`、[`check_degenerate_faces`](../python/synapse/recon/geometry/topology.py#L234) 与 [`check_self_intersections`](../python/synapse/recon/geometry/intersections.py#L13)（生产调用委托 [`validate_mesh_geometry`](../python/synapse/inspect/geometry_gate.py#L43)）输出逐面布尔缺陷向量 $\mathbf{m}_{\text{face}} \in \{0, 1\}^{F}$ 及置信权重。
2. **`hausdorff_mm(points_a, points_b)`**：在 [`aether_bridge.py`](../python/synapse/bridge/aether_bridge.py#L399) 新增 `native_compute_hausdorff` 直接读取 `aether_metrics.compute_chamfer_distance` 返回的 `ChamferResult.hausdorff_mm`，并在 `metrics/roundtrip.py` 提供纯 NumPy 双向极值距离回退。
3. **跨模态域桥梁（3D Mesh → 5D Video Latent）**：
   - **视频 DiT 主路径**：通过 `synapse.render_core.rasterizer.SoftwareRasterizer`（或 FGPP 面 ID 缓冲）将 $\mathbf{m}_{\text{face}}$ 投影为像素级二值掩码序列 `[T, H, W]`，经 [`_temporal_compress_and_spatial_ds`](../python/synapse/training/trainer.py#L193)（Wan 首帧隔离因果压缩）与 [`_align_mask_for_loss`](../python/synapse/training/losses.py#L31) 对齐至 `[B, 1, τ, H//8, W//8]`；
   - **未来 3D Token 域预留（`[B, L]` / O-Voxel）**：若输入潜张量为 3D 序列 `[B, L, D]`（来自 `TRELLIS.2` O-Voxel 或网格令牌），`_align_mask_for_loss` 支持直接按 1D/Token 维对齐。

### 2.3 LocalDPO：修正 4 项参考锚定公式与双轨 ROI 腐蚀器

针对 v1.0 L154 数学错误（`RV-RL01`）及缺失实现（`RV-RL14`）：
1. **区域归一化 4 项速度场 DPO 损失**：给定多时空腐蚀区域集合 $\mathbf{R} = \{\mathbf{M}_r\}_{r=1}^{|\mathbf{R}|}$（经 R8 覆盖率校验），每个区域独立计算前段带 $\lambda_{\text{bg}}=0$ 的掩码归约差分 $\Delta^{(r)} = (e_\theta^{(w,r)} - e_{\text{ref}}^{(w,r)}) - (e_\theta^{(l,r)} - e_{\text{ref}}^{(l,r)})$，按区域数平均防止 $\beta_{\text{eff}} = |\mathbf{R}|\beta$ 随 ROI 数目隐式放大：

$$\mathcal{L}_{\text{LocalDPO}} = -\mathbb{E}\left[\log\sigma\left(-\beta \cdot \frac{1}{|\mathbf{R}|}\sum_{r \in \mathbf{R}} \Delta^{(r)}\right)\right]$$

2. **双轨腐蚀样本构造器（`synapse.training.local_dpo`）**：
   - `degradation_mode="model_inpaint"`（GPU 生产）：随机生成 1–3 个时空 ROI（默认空间块不超帧尺寸，参考 `512×512` 瓦片、8–16 帧窗），构造 `VCUPayload(task_mode=VaceTaskMode.MASKED_VIDEO_TO_VIDEO)` 交由冻结 `VaceAdapter` 修复加噪 ROI，生成逼真神经伪影作为 `rejected`，并用 [`ScalpelStitcher`](../python/synapse/refine/stitcher.py#L68) 与 [`border_ring_lab_match`](../python/synapse/composite/blend.py) 校准边界色差。
   - `degradation_mode="procedural_artifact"`（CPU/CI 确定性双轨）：在 ROI 内注入可控几何接缝撕裂、高频条纹模糊或法线扰动（严格禁用静默回退：若显式要求 `model_inpaint` 但后端不可用，抛出 `BackendUnavailableError(30)`）。

### 2.4 DenseDPO：部分加噪对齐与运动偏置对冲 (`RV-RL08`)

在 `synapse.training.dense_dpo` 落地针对 `motion` LoRA 的完整实现：
1. **共享宏观结构对齐（`t: 0→1` 约定）**：对真值视频潜变量 $x_1$ 选取部分加噪对齐点 $t_{\text{align}} \in [0.3, 0.6]$，注入共享噪声 $x_0 \sim \mathcal{N}(0, I)$ 构造 $x_{t_{\text{align}}} = (1 - t_{\text{align}}) x_0 + t_{\text{align}} x_1$，从同一起点以不同种子/采样扰动完成后续 $[t_{\text{align}}, 1]$ 去噪，获得宏观运镜完全对齐但局部动态细节有差异的 `(cand_a, cand_b)`。
2. **Wan `4k+1` 分段极性打分**：按时间维切成等长或对齐 `4k+1` 的子片段 $\{s_1, \dots, s_S\}$，每段独立计算复合运动奖励 $r_s$。仅当 $|r_s(a) - r_s(b)| \ge \delta$（默认 $\delta=0.03$）时标记偏序极性 $y_s \in \{+1, -1\}$，忽略噪声平局段（$y_s=0$），逐有效段计算时间掩码 DPO 损失。
3. **运动偏置对冲（R7）**：利用 FGPP `MotionVector.XY` 计算样本光流运动能量 $\bar{v}_{\text{flow}}$，对候选池按低/中/高运动能量分桶重加权；若某生成样本 $\bar{v}_{\text{flow}} < 0.25 \cdot \bar{v}_{\text{flow}}^{\text{GT}}$（僵直偷懒），在偏好/奖励分中施加显式静态退化惩罚。

### 2.5 成对特征分片扩展 (`FeatureStoreBuilder`)

在 [`feature_store.py`](../python/synapse/training/feature_store.py) 扩展向后兼容的成对 WebDataset 分片格式：保留现有 `.latent.npy`/`.prompt.npy`/`.fgpp_cond.npy`/`.meta.json`（用于 SFT），新增可选成对条目：
- `.chosen_latent.npy`、`.rejected_latent.npy`（同形状 `[C_latent, τ, H//8, W//8]`）
- `.defect_mask.npy`（M-DPO 二值/软权重掩码）或 `.region_masks.npy`（LocalDPO `[K, τ, H//8, W//8]`）
- `.segment_polarities.json`（DenseDPO 各时间段极性与掩码区间）

---

## 3. Track 2: 在线强化学习 (`Flow-GRPO + Self-Paced Curriculum`)

### 3.1 锁定 `synapse` `t: 0→1` 约定的 Flow-GRPO 数学闭式推导 (`RV-RL02`)

[`StatelessLoRATrainer._sft_step`](../python/synapse/training/trainer.py#L984) 严格定义为：

$$x_t = (1 - t) x_0 + t x_1, \quad t \in [0, 1], \quad x_0 \sim \mathcal{N}(0, I), \quad v_{\theta}(x_t, t) \approx x_1 - x_0$$

对应从 $t=0$（纯噪）演进到 $t=1$（干净潜变量）的概率流 ODE 为 $dx_t = v_\theta(x_t, t)\,dt$。由 Fokker-Planck 边际分布守恒定理，与该 ODE 保持完全相同边际密度 $p_t(x_t)$ 的前向探索 SDE 为：

$$dx_t = \mu_\theta(x_t, t)\,dt + \sigma_t\,dW_t, \quad \mu_\theta(x_t, t) = v_\theta(x_t, t) + \frac{\sigma_t^2}{2}\nabla_{x_t}\log p_t(x_t)$$

对于高斯线性路径 $x_t = (1-t)x_0 + t x_1$，结合 $\mathbb{E}[x_0 \mid x_t] = x_t - t v_\theta(x_t, t)$ 与高斯得分恒等式 $\nabla_{x_t}\log p_t(x_t) = -\frac{\mathbb{E}[x_0 \mid x_t]}{1-t}$，得到精确闭式得分与前向 SDE 漂移：

$$\nabla_{x_t}\log p_t(x_t) = \frac{t\,v_\theta(x_t, t) - x_t}{1 - t}$$

$$\mu_\theta(x_t, t) = v_\theta(x_t, t) + \frac{\sigma_t^2}{2(1 - t)}\Big(t\,v_\theta(x_t, t) - x_t\Big)$$

**边界安全噪声调度（消除 $t\to 0$ 与 $t\to 1$ 奇点）**：

$$\sigma_t = a_t \sqrt{\frac{1 - t}{\max(t, t_{\min})}}, \quad t_{\min} = 0.02, \quad \frac{\sigma_t^2}{2(1-t)} = \frac{a_t^2}{2\max(t, t_{\min})}$$

其中噪声尺度 $a_t$ 默认取 `sde_noise_scale`（并在 R5 多样性坍塌时按 $[a_{\min}, a_{\max}]$ 动态上调）；首步 $t_0 = 0$ 或最终精修步可选择纯 ODE 步（$\sigma=0$）或以 $t_{\min}$ 平滑过渡，分母 $\frac{\sigma_t^2}{1-t}$ 在 $t \to 1$ 处解析消去 $(1-t)$，彻底杜绝 `NaN/Inf`。

**Euler-Maruyama 转移分布、维归一化对数比与解析 KL**：
在步长 $\Delta t_k = t_{k+1} - t_k > 0$ 下，转移分布为各向同性高斯 $p_\theta(x_{t_{k+1}} \mid x_{t_k}) = \mathcal{N}\big(\bar{\mu}_\theta(x_{t_k}, t_k),\; \sigma_{t_k}^2 \Delta t_k \, I\big)$，其中 $\bar{\mu}_\theta = x_{t_k} + \mu_\theta(x_{t_k}, t_k)\Delta t_k$。对于视频潜张量，总维度 $D = C \cdot \tau \cdot H_z \cdot W_z$ 常达 $10^5 \sim 10^6$，直接求和构造策略比 $\exp(\log p_\theta - \log p_{\theta_{\text{old}}})$ 必然数值上溢/下溢；因此定义**按自由度均值归一化的对数似然比**（等价于潜空间每体素平均对数概率）：

$$\bar{\ell}_\theta(x_{t_{k+1}} \mid x_{t_k}) = -\frac{\|x_{t_{k+1}} - \bar{\mu}_\theta(x_{t_k}, t_k)\|_2^2}{2\,D\,\sigma_{t_k}^2\,\Delta t_k}, \quad r_{i,k}(\theta) = \exp\!\Big(\text{clamp}\big(\bar{\ell}_\theta - \bar{\ell}_{\theta_{\text{old}}},\; -10, 10\big)\Big)$$

并利用同方差特性通过 `_disable_lora_adapters(module)` 得到精确闭式 KL 正则（每体素均值，与维度规模无关）：

$$\bar{D}_{\text{KL}}\big(p_\theta(\cdot \mid x_{t_k}) \,\|\, p_{\text{ref}}(\cdot \mid x_{t_k})\big) = \frac{\|\bar{\mu}_\theta(x_{t_k}, t_k) - \bar{\mu}_{\text{ref}}(x_{t_k}, t_k)\|_2^2}{2\,D\,\sigma_{t_k}^2\,\Delta t_k}$$

**组内优势估计与退化组防护**：
对于同一 Prompt 生成 $N \in [4, 8]$ 个候选的奖励 $\{R_1, \dots, R_N\}$：
- 若**全部候选被 Layer 0 严格否决**（`all(r.verdict == "REJECT")`），抛出 `EmptyAdvantageGroupError`（确定性退出码 `61`），上层记录归因并退出，禁止以全负虚高梯度更新；
- 若全部候选合法但分数方差 $\sigma_R < 10^{-6}$（例如全优达标），本步跳过策略更新并记录 `skipped_zero_variance=1.0`，安全返回退出码 `0`；
- 正常组内归一化：$A_i = \text{clamp}\big((R_i - \mu_R) / \max(\sigma_R, 10^{-6}), -5.0, 5.0\big)$。

### 3.2 三阶段内存安全训练执行器与去噪裁剪 (`Denoising Reduction`)

为防止 $N$ 路 rollout 反向传播击穿 A100/L4 显存，强制采用**三阶段分离执行**：
1. **Denoising Reduction 时间步子集**：`DenoisingReductionSchedule` 从完整推理步数 $K_{\text{infer}}=50$ 中按分层重要度抽样活跃策略步子集 $S_{\text{active}}$（$|S_{\text{active}}| = K_{\text{train}} = 20$，默认聚焦高信息熵中前段 $t \in [0.1, 0.85]$）；非活跃步以确定性 ODE 无梯度步进。
2. **Phase A (No-Grad SDE Rollout)**：在 `torch.no_grad()` 下推进 $N$ 条轨迹，仅在 $k \in S_{\text{active}}$ 将 `(x_{t_k}, x_{t_{k+1}}, t_k, old_log_prob_k)` 卸载到 CPU/pinned 内存（支持可选 4-bit NF4 QLoRA 基座）。
3. **Phase B (Reward & Advantage)**：逐候选渲染/提取资产后交由 `CompositeRewardModel` 批量打分，运行 `RewardHackingDetector`（若触发则立即抛 `RewardHackingError(60)`），计算组内 $A_i$。
4. **Phase C (Micro-Batched PPO-Clip + KL Backprop)**：逐 `(候选 i, 活跃步 k)` 分微批重新前向计算 LoRA 漂移与闭式 KL，执行梯度累积更新：

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\mathbb{E}_{i, k \in S_{\text{active}}}\left[\min\!\Big(r_{i,k}(\theta) A_i,\; \text{clip}\big(r_{i,k}(\theta), 1-\varepsilon, 1+\varepsilon\big) A_i\Big)\right] + \beta_{\text{KL}}\,\mathbb{E}_{i,k}\left[\bar{D}_{\text{KL}}(p_\theta \| p_{\text{ref}})\right]$$

同时完整实现 `save_state_dict` / `load_state_dict`（涵盖策略 LoRA、优化器、`SelfPacedRewardScheduler` 阶段与 EMA 状态、`RewardHackingDetector` 历史窗口），保证 Colab 抢占 `SIGTERM` 与 `JobBundle` 断点续跑无损恢复。

### 3.3 Self-Paced Progressive Curriculum（统一 4 轴权重 + 迟滞冷却）

解决 `RV-RL06` 键名不一致问题，统一规范调度权重字典为 `{"geom", "texture", "physics", "neural"}`（每阶段严格和为 `1.0`），并加入步数与连续达标迟滞冷却，防止边界震荡：

| 阶段 | 核心关注 | `geom` | `texture` | `physics` | `neural` | 升阶硬条件（需维持 `min_phase_steps=20` 且达标） |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 1: 粗结构** | 流形/水密/剪影/深度几何 | `0.55` | `0.15` | `0.20` | `0.10` | `EMA(geom) >= 0.85` 连续 `patience=5` 步 |
| **Phase 2: 细节纹理** | 材质保真/多视角感知/色差 | `0.25` | `0.40` | `0.15` | `0.20` | `EMA(geom) >= 0.80` 且 `EMA(texture) >= 0.80` 连续 `5` 步 |
| **Phase 3: 物理功能** | ZMP 平衡/零滑步/动力学/VLM | `0.20` | `0.20` | `0.45` | `0.15` | 稳态自适应微调（含降级保护：若 `EMA(geom) < 0.70` 退回 Phase 1） |

---

## 4. Track 3: 四层复合奖励模型 (`CompositeRewardModel` & `PhyMotion`)

### 4.1 `CandidateAsset` 与 `RewardResult` 核心契约

在 `synapse.rl.schemas` 定义强类型 Pydantic 模型：
- **`CandidateAsset`**：统一承载 3D 资产（`vertices`, `faces`, `normals`, `uvs`, `mesh_uri`, `reference_vertices`, `reference_faces`, `skeleton_joints`, `foot_contacts`）与视频/FGPP 序列（`video_frames_u8`, `fgpp_frames`, `reference_frames_u8`, `style_profile`, `rendered_views_u8`, `image_uris`, `prompt`, `asset_id`），通过 `@model_validator` 确保至少包含有效几何或视频输入之一。
- **`RewardBreakdown` / `RewardResult`**：结构化返回 `score: float`、`verdict: Literal["SCORED", "REJECT", "PENALIZED"]`、`layer0_passed: bool`、`layer0_violations: list[str]`、`axis_scores: dict[str, float]`（含 `geom`, `texture`, `physics`, `neural`）、`metric_values: dict[str, float]`、`weights_used: dict[str, float]`。

### 4.2 四层结构、Profile 归一化与词典序硬屏障 (`RV-RL06`)

```mermaid
flowchart TD
    IN["CandidateAsset + Reference/Prompt"] --> L0["Layer 0: 确定性验证器<br/>topology / intersections / whitebox_floor / non_degenerate"]
    L0 -->|"Fail + mode=hard_veto"| REJ["score = -1.0, verdict = REJECT"]
    L0 -->|"Fail + mode=grpo_shaped"| PEN["score = -1.0 + 0.5*(1 - severity) ∈ [-1.0, -0.5], verdict = PENALIZED"]
    L0 -->|"PASS"| L13["并行评估 Layer 1–3 并按 profiles.py 归一化到 [0, 1]"]
    L13 --> L1["Layer 1 (geom): Chamfer, F-Score@1mm, Hausdorff, Normal MAE, Silhouette IoU, Depth RMSE"]
    L13 --> L2["Layer 2 (physics): Analytical ZMP / BVH 穿透 / 骨长 / 滑步 或 Optional MuJoCo"]
    L13 --> L3["Layer 3 (texture & neural): EnsembleJevCritic(Hi3DEval) + DINOv2 + LPIPS + Identity + ΔE00"]
    L1 & L2 & L3 --> AGG["SelfPacedRewardScheduler 动态权重加权 ∈ [0.0, 1.0]"]
```

- **指标归一化公式（锚定 `synapse.metrics.profiles`）**：
  - 对「越低越好」指标（如 `chamfer_mm` 阈值 $\tau = 4.0$）：$s = \exp(-\ln(2) \cdot (v / \tau))$，在阈值边界处 $s(\tau)=0.5$、$v=0 \implies s=1.0$、超出阈值平滑衰减至 $0$；
  - 对「越高越好」指标（如 `silhouette_iou` 阈值 $\tau = 0.90$）：$s = \text{clip}((v - \tau_{\min}) / (1 - \tau_{\min}), 0, 1)$ 或分段线性映射；
  - **词典序硬隔离不变量**：任意通过 Layer 0 的样本得分恒在 $[0.0, 1.0]$，而未通过 Layer 0 的样本在 `hard_veto` 下恒为 `-1.0`、在 `grpo_shaped` 下恒在 `[-1.0, -0.5]`，保证 $\sup R_{\text{invalid}} \le -0.5 < 0.0 \le \inf R_{\text{valid}}$，策略永远不可能通过牺牲拓扑合法性来骗取更高奖励。

### 4.3 `synapse.physics` (Tier 2): 零依赖解析 Oracle + 可选 MuJoCo (`RV-RL11`)

1. **`SkeletonRecoveryProtocol` (`physics/skeleton_recovery.py`)**：
   - 默认内建 Apache-2.0 `Humanoid53SkeletonFitter`（基于 `synapse.render_core.procedural` 1991 顶点 / 14 骨骼段程序化人形几何与 PCA 关节回归提取），零外部授权负担；
   - 可选 `ExternalSMPLXRecoveryAdapter`：仅当用户配置 `SYNAPSE_SMPLX_MODEL_DIR` 指向其自有合规 SMPL-X 权重时才激活，严禁在代码库内打包或分发 SMPL-X 权重。
2. **`AnalyticalPhysicsEvaluator` (`physics/analytical_evaluator.py`, 默认必装 Zero-Dep Oracle)**：
   - **运动学合理性（Kinematic Plausibility）**：逐关节角速度/加速度三阶导（Jerk）与解剖学铰链角上下限惩罚；
   - **接触与平衡一致性（Y-Up ZMP 支撑多边形裕度）**：利用全身质量分布计算质心 $\mathbf{c} = (c_x, c_y, c_z)$ 与加速度 $\ddot{\mathbf{c}}$，在 Synapse Y-Up 坐标系（重力 $\mathbf{g} = (0, -g, 0)$）下计算零力矩点投影 $(p_x, p_z)$：
     $$p_x = c_x - \frac{c_y}{g + \ddot{c}_y}\ddot{c}_x, \quad p_z = c_z - \frac{c_y}{g + \ddot{c}_y}\ddot{c}_z$$
     结合 `foot_sliding_cm` 校验支撑相（Stance）下 $(p_x, p_z)$ 到双足凸包（Convex Hull）的有符号边距与足部水平滑移；
   - **连续穿透深度（Continuous BVH Penetration）**：复用 `aether_geo.kd_tree_closest_points` 计算交叉面或人体自穿插的最大/均方根穿透深度（替代原始二值布尔判定，提供连续物理梯度的软分数）。
3. **`MuJoCoPhysicsEvaluator` (`physics/mujoco_evaluator.py`, 可选 `[physics]` Extra)**：
   - 函数内懒加载 `import mujoco`；当指定 `backend="mujoco"` 但缺失包时抛出 `BackendUnavailableError(30)`；仿真发散（NaN 状态/剧烈爆炸）或超出单资产墙钟时间上限时立即终止并抛出 `PhysicsSimulationError(62)`；
   - 预留 `FulgurJoltPhysicsEvaluator` 接口槽位待未来 `fulgur::dynamics` 导出 Python C-ABI 后无缝接入。
4. **`DualVerifierEngine` 升级**：在 [`rsi/dual_verifier.py`](../python/synapse/rsi/dual_verifier.py) 以**可选**字段接入 `zmp_margin_m`、`penetration_depth_mm`、`kinematic_plausibility`，保证不破坏既有测试向后兼容性。

### 4.4 `VisualJevCritic` 平滑奖励、Hi3DEval 与 `EnsembleJevCritic` (`RV-RL16`)

1. **平滑标量奖励 (`compute_reward_score`)**：针对 `VisualJevCritic` 原有 `1.0 - max_sev` 在中等缺陷区梯度饱和问题，增加基于 6 类缺陷加权 log-odds 与软极大值的平滑奖励映射 $\in [0, 1]$，既对最严重缺陷敏感又保留次要缺陷改善梯度。
2. **Hi3DEval 三级评估体系**：在 `DEFECT_PROBES` 外扩展可选 `eval_hierarchy` 模式，覆盖 `object_level`（整体形状/比例合理性）、`part_level`（手/脸/关节结构完整性）与 `material_level`（PBR 材质与非塑料感着色）。
3. **`EnsembleJevCritic`**：接收多个异构 `JevTransportProtocol`（VLM A / VLM B），返回聚合质量分 `mean_score` 以及各评审间概率分歧方差 `disagreement_var`，直接供给 `ActiveLearningSelector` 与 `RewardHackingDetector`。
4. **身份一致性指标 (`identity_embedding_sim`)**：在 [`metrics/perceptual.py`](../python/synapse/metrics/perceptual.py) 模仿 `dino_cosine_sim` 双轨风格新增 `identity_embedding_sim(img_a, img_b, backend="auto"|"oracle"|"onnx_arcface")`，默认零重型依赖使用面部/主体裁剪局部 HOG+色度正交特征，可选加载用户本地 ONNX 人脸识别模型。

---

## 5. 训练数据收集与外部 3D 语料复用框架

### 5.1 修正后的 `MultiSeedVariationMiner` (`synapse.rl.data_mining`)

```python
# 核心契约 (解决 RV-RL07):
# 1. 每组 N 个候选经 CompositeRewardModel (mode="hard_veto") 评估；
# 2. 强制要求 chosen 的 layer0_passed == True（禁止两个非法网格互相构造正样本）；
# 3. 过滤 score_chosen - score_rejected < min_margin（默认 0.15）的噪声平局对；
# 4. 完整填充 PreferencePair(pair_id, prompt, chosen_uri, rejected_uri, condition_key, category, source="self")；
# 5. 统一注入 PreferenceDatasetBuilder，强制混采 >= 20% 人类 L0 黄金锚点对 (红线 R2)。
```

### 5.2 基于真实不确定性的 `ActiveLearningSelector` (`RV-RL07`)

废除 v1.0 中“重复调用确定性奖励函数 5 次求标准差”的无效代码，定义 4 因子复合采集函数（Acquisition Score）：

$$a(x) = w_1\,\sigma_{\text{ensemble}}^2(x) + w_2\,\big|R_{\text{det}}(x) - R_{\text{neural}}(x)\big| + w_3\,\sigma_{\text{seed}}(p) + w_4\,\bar{H}_{\text{Jev}}(x)$$

- $\sigma_{\text{ensemble}}^2$：`EnsembleJevCritic` 多 VLM 评审间的方差（真实认识不确定性）；
- $|R_{\text{det}} - R_{\text{neural}}|$：Layer 0–2 物理几何分与 Layer 3 神经分之间的背离度（精准定位潜在 Goodhart/幻觉样本）；
- $\sigma_{\text{seed}}(p)$：同一 Prompt 下 $N$ 颗种子生成结果的奖励标准差（定位模型不稳定的困难场景）；
- $\bar{H}_{\text{Jev}}$：VLM 校准概率的归一化 Shannon 熵。

### 5.3 外部 3D 语料训练接入（复用 `bench.registry`, 禁建 `synapse/datasets/`）

1. 在 [`bench/scenario.py`](../python/synapse/bench/scenario.py#L34) 补充 `AssetSource.TANKS_AND_TEMPLES = "tanks_and_temples"`，并在 [`bench/registry.py`](../python/synapse/bench/registry.py) 提供批量本地目录扫描与清单构建函数；
2. 在 **`synapse.training.dataset_ingestion`**（Tier 3）提供统一流式训练语料适配器，覆盖 **GSO、Objaverse-XL、ABO、OmniObject3D、Thingi10K、Tanks & Temples**，严格复用 `ExternalDatasetSpec`、`validate_external_license`（拒绝未授权数据集）、`normalize_external_mesh`（Z-up→Y-up 归一化）与 `filter_stage0_quality`；
3. 离线/CI 环境遵循 `RK-39`：配置 `fallback_procedural` 且不触发外网拉取，高耗资源测试统一标记 `@pytest.mark.external_data`。

---

## 6. 模块目录布局与 Traceboard 可观测性

### 6.1 权威模块树

```text
python/synapse/
├── errors.py                        # 扩展 ExitCode 60/61/62 及 3 个结构化异常子类
├── physics/                         # [新增 · Tier 2] 双轨物理验证与运动学合理性
│   ├── __init__.py
│   ├── schemas.py                   # PhysicsEvalResult, SkeletonSequence, ZMPResult
│   ├── skeleton_recovery.py         # SkeletonRecoveryProtocol + Humanoid53 + 可选 SMPL-X
│   ├── kinematic_validator.py       # 关节限位 / Jerk / Y-up ZMP 裕度 / BVH 连续穿透深度
│   ├── analytical_evaluator.py      # 零依赖纯 NumPy/aether_geo 默认物理评估器
│   └── mujoco_evaluator.py          # 可选 [physics] 懒加载 MuJoCo 模拟器封装
├── rl/                              # [新增 · Tier 3] 三轨 RL 引擎与闭环编排
│   ├── __init__.py
│   ├── schemas.py                   # CandidateAsset, RewardResult, GRPOConfig, HackingReport
│   ├── reward_model.py              # 四层 CompositeRewardModel + Profile 归一化 + 词典序屏障
│   ├── reward_scheduler.py          # SelfPacedRewardScheduler (4轴 + 迟滞冷却 + 序列化)
│   ├── hacking_detector.py          # 4信号 RewardHackingDetector + R5 自适应噪声响应
│   ├── sde_explorer.py              # t: 0->1 前向 SDE 转换 + 维归一化对数似然 + 解析 KL
│   ├── denoising_reduction.py       # 去噪时间步重要度裁剪调度
│   ├── flow_grpo.py                 # 3阶段内存安全 FlowGRPOTrainer (支持 QLoRA & 断点续跑)
│   ├── data_mining.py               # MultiSeedVariationMiner + 4信号 ActiveLearningSelector
│   └── orchestrator.py              # 50场景无状态自演进闭环编排器
├── training/
│   ├── losses.py                    # 扩展 DiffusionDPOLoss (M-DPO/LocalDPO/DenseDPO + parity)
│   ├── local_dpo.py                 # [新增] 双轨 VaceAdapter MV2V / 程序化局部腐蚀构造
│   ├── dense_dpo.py                 # [新增] 部分加噪对齐 + 4k+1 分段极性 + 光流分层
│   ├── dataset_ingestion.py         # [新增] 复用 AssetRegistry 的 6 大外部 3D 数据集流式加载
│   ├── feature_store.py             # 扩展成对分片 (.chosen_latent/.rejected_latent/masks)
│   ├── trainer.py                   # 接通 mdpo/local_dpo/dense_dpo 与 R8 覆盖率守护
│   └── backbone.py                  # 扩展成对分片训练循环
├── adapters/lora/manifest.py        # 对齐 motion 类别 Diffusers blocks.*.attn1.* 白名单
├── inspect/jev_critic.py            # 新增 compute_reward_score + Hi3DEval + EnsembleJevCritic
├── metrics/
│   ├── roundtrip.py                 # 新增 hausdorff_mm
│   └── perceptual.py                # 新增 identity_embedding_sim
├── recon/geometry/metrics.py        # 新增 compute_boundary_edge_ratio & extract_defect_face_mask
├── bench/scenario.py & registry.py  # 新增 TANKS_AND_TEMPLES 与批量清单扫描
├── cli/_rl.py & _lora.py & _app.py  # [Tier 4] synapse rl ... 与 lora train --mode ...
└── pipeline/stages/rl.py            # [Tier 4] RFC 0039 JobBundleWorker 4 个无状态 Stage
```

### 6.2 Traceboard 低基数可观测性埋点

所有新增核心类通过 [`synapse.observability.get_probe()`](../python/synapse/observability.py) 发射低基数标量与表格（严禁将 `prompt` 或动态 UUID 放入标签名）：
- `rl/grpo/*`：`reward_mean`, `reward_std`, `advantage_abs_mean`, `kl_div`, `policy_loss`, `clip_fraction`, `sde_noise_scale`, `rejected_ratio`, `curriculum_phase`
- `rl/reward/*`：`layer0_pass_rate`, `geom_score`, `texture_score`, `physics_score`, `neural_score`
- `rl/hacking/*`：`spike_z_score`, `det_neural_corr`, `diversity_lpips`, `hacking_triggered`
- `physics/*`：`zmp_margin_m`, `penetration_depth_mm`, `kinematic_plausibility`, `sim_time_ms`

---

## 7. 质量保障、防坍塌红线 (`R1–R8`) 与四信号检测器

### 7.1 Anti-Collapse 红线全集 (`R1–R8`)

| 编号 | 红线名称 | 强制执行点与阈值 | 违规动作 |
| :---: | :--- | :--- | :--- |
| **R1** | 禁止纯神经回声室 | `CompositeRewardModel` Layer 0 词典序最高优先级 | `hard_veto=-1.0` / `grpo_shaped<=-0.5` |
| **R2** | $\ge 20\%$ 历史黄金锚点 | `MultiSeedVariationMiner` 结果必须经过 `PreferenceDatasetBuilder` | 不足直接抛 `ContractValidationError(10)` |
| **R3** | 正交 LoRA 50 场景单调晋升 | `evaluate_monotonic_promotion(min_scenarios=50)` + `record_quarantine` | 未达标抛 `QualityGateError(40)` 并隔离 |
| **R4** | 诚实度量门禁 | `profiles.py` 阈值单向锁定，禁止忽略 NaN/空分数 | `evaluate_gate` 缺键即判 FAIL |
| **R5** | Reward-Aware 自适应噪声 | 组内成对 LPIPS/DINOv2 均值 $< \tau_{\text{div}}$ 时自动放大 SDE $a_t$ | 持续坍塌交由 R6 紧急熔断 |
| **R6** | 四信号 Reward Hacking 熔断 | 见 §7.2 `RewardHackingDetector` | 抛 `RewardHackingError(60)` 并冻结权重 |
| **R7** | 运动偏置 (Motion Bias) 对冲 | `DenseDPO` 光流能量分层 + 低运动能量样本惩罚 | 防止模型学会静止偷懒 |
| **R8** | 局部过拟合防护 | `M-DPO`/`LocalDPO` 掩码覆盖率必须落入 `[0.01, 0.65]`；单区域连续步数 $\le \text{max\_region\_steps}$ | 越界混入全局背景正则或拒收坏样本 |

### 7.2 四信号 `RewardHackingDetector` 算法规范 (`RV-RL12`)

`RewardHackingDetector.evaluate(reward_history, component_history, kl_history, diversity_history, current_phase)` 在跳过 `warmup_steps=20` 与升阶后 `cooldown_steps=10` 后评估以下四路信号，任一主信号触发或两路辅助信号协同触发即判定 `is_hacking=True`（返回 `HackingReport` 与明确归因）：
1. **MAD 鲁棒尖峰检测**：计算滑动窗口内历史奖励中位数 $m$ 与中位数绝对偏差 $\text{MAD}$，当最新分满足 $(R_t - m) / \max(1.4826 \cdot \text{MAD}, 10^{-4}) > 4.0$ 时置位 `spike_alert`；
2. **Goodhart 确定性/神经背离检测**：计算近期窗口内 `neural` 分数斜率为正且与确定性物理几何分（`geom + physics`）的 Spearman/Pearson 相关系数 $< -0.3$ 时置位 `goodhart_divergence`（典型表现：视觉 VLM 分飙升但网格出现穿插/破洞或几何漂移）；
3. **KL 散度失控检测**：`EMA(kl_div) > max_kl_threshold`（默认 `0.15`）连续持续 `patience >= 3` 步时置位 `kl_runaway`；
4. **多样性坍塌检测**：组内 $N$ 候选两两平均感知距离（`lpips` / `dino_cosine_sim` 补数）低于下限（如 `< 0.05`）时先触发 **R5 降噪抑制信号**（`recommend_boost_noise=True`），若放大噪声后连续 `3` 步仍无恢复则置位 `diversity_collapse`。

---

## 8. CLI、RFC 0039 `JobBundleWorker`、退出码与 Colab `E7`

### 8.1 CLI 子命令契约（向后兼容 + `--mode` 优先级）

```bash
# 新增 RL 主命令树 (cli/_rl.py)
synapse rl train-grpo       --config <json_or_path> --prompts <file> [--base-model <dir> | --mock-backbone] [--use-qlora] [--resume <ckpt>] --output <dir> [--json]
synapse rl mine-pairs       --prompts <file> --golden-file <jsonl> --output <jsonl> [--num-candidates 8] [--min-margin 0.15] [--mock-backbone] [--json]
synapse rl construct-local  --input <dir> --output <dir> [--mode procedural_artifact|model_inpaint] [--json]
synapse rl eval-reward      --input <manifest_or_dir> [--phase 1|2|3] [--physics-backend analytical|mujoco] [--json]
synapse rl schedule         [--state <json>] [--geom 0.86 --texture 0.72 --physics 0.75] [--json]

# 增强现有 LoRA 训练命令 (cli/_lora.py)
# 优先级规则: 当显式传递 --mode 时覆盖 --config JSON 中的 loss_mode；未传 --mode 时读取 config["loss_mode"]（默认 "sft"）。
synapse lora train --mode={sft,dpo,mdpo,local-dpo,dense-dpo,grpo} --config '{"category":"control"}' ...
```

### 8.2 RFC 0039 `JobBundleWorker` Stages 与退出码 (`60 / 61 / 62`)

在 `synapse.pipeline.stages.rl` 注册 4 个标准无状态 Stage：`rl_mine_pairs`、`rl_construct_local`、`rl_eval_reward`、`rl_train_grpo`，供 Go `render-farm` 调度器通过 `JobBundle` 单步唤起。新增确定性退出码及 `render-farm` 恢复策略：

| 退出码 | 枚举名 (`ExitCode`) | 异常类 (`synapse.errors`) | `agent_fix_hint` 与上游恢复策略 |
| :---: | :--- | :--- | :--- |
| **`60`** | `RL_REWARD_HACKING` | `RewardHackingError` | 立即冻结并回滚至上一通过 Promotion Gate 的 LoRA checkpoint，收紧 KL 惩罚系数 `kl_penalty` 或下调 `sde_noise_scale` |
| **`61`** | `RL_ALL_REJECTED` | `EmptyAdvantageGroupError` | 当前组内所有生成候选均未通过 Layer-0 确定性物理/拓扑门禁；切换 `grpo_shaped` 词典序惩罚或补充冷启动 SFT/M-DPO 轮次 |
| **`62`** | `PHYSICS_SIM_FAILURE` | `PhysicsSimulationError` | 物理仿真器（如 MuJoCo）触发数值爆炸或超时；自动回退至 `analytical` 解析 Oracle 或丢弃损坏骨架轨迹 |

### 8.3 Colab 硬件显存预算与 `E7` 断点续跑规范 (`RV-RL17`)

遵循 [`AGENTS.md §2`](../AGENTS.md#L56-L70) 及 Google Colab SSOT V2.0 铁律（数据落盘 `/content/drive/MyDrive/dervgen/work/{user}/synapse/{date}/{job_id}/`，禁止污染 MyDrive 根目录，计算与存储分离至 `/content/` NVMe，`SIGTERM` 捕获保存 `state.json`，结尾必调 `runtime.unassign()`）：

| GPU 节点 | 显存 | 支持模型规模 | 强制优化组合 | `num_candidates` ($N$) | `training_steps` |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **T4** | 16 GB | 仅 `1.3B` 轻量验证 / CPU Mock | `4-bit NF4 QLoRA` + `grad_ckpt` + `bf16/fp16` + 逐候选微批 | `2~4` | `10` |
| **L4** | 24 GB | `Wan 2.1 1.3B` 在线 GRPO | `4-bit NF4 QLoRA` + `Denoising Reduction (20/50)` + 参考权重禁用态复用 | `4` | `16~20` |
| **A100** | 40 / 80 GB | `Wan 2.1 1.3B / 14B` 全闭环 (`E7`) | `14B` 需开启 `NF4 QLoRA + CPU Optimizer Offload`；`1.3B` 全速原生 `bf16` | `4~8` | `20` |

**`E7` 双阶段闭环实验验收**：
- `scripts/run_cpu_verification.py --exp E7`：在无 GPU 环境下验证 M-DPO → LocalDPO → DenseDPO → CompositeReward → Flow-GRPO (Mock DiT) → `RewardHackingDetector` → `DualVerifier` + `PromotionGate` 全链闭环且 `Var(loss)` / 权重梯度真实发生非零更新。
- `scripts/colab_runner.py --exp E7`：在 Colab GPU 执行真实 `Wan2.1-1.3B` QLoRA 在线 GRPO 烟测，验证 Drive 断点恢复与主动资源释放。

# SYN-RFC-0070: RL-Augmented 3D Model LoRA Training & Data Collection Framework

> **Status**: Draft v1.0 — 2026-11-30
> **Operated by**: `[opus4.6]`
> **Supersedes / Extends**: `DESIGN_LORA_PIPELINE.md` (v1.1) · `DESIGN_RSI_FLYWHEEL.md` (v1.0) · `PLAN-ALGO-TRAINING-DATA-PIPELINE.md` (v2.0)
> **Dependencies**: SYN-RFC-0060 (Inverse Rendering) · SYN-RFC-0061 (Local Refinement) · SYN-RFC-0062 (Closed Loop) · SYN-RFC-0063 (Testing)

---

## 0. 动机与目标

现有 RSI 飞轮（`DESIGN_RSI_FLYWHEEL.md`）采用 **DPO-only** 离线偏好对齐路径：收集 preference pair → 离线训练 DiffusionDPOLoss (β=500) → promotion gate。这一路径存在三个结构性瓶颈：

| 瓶颈 | 根因 | 影响 |
|---|---|---|
| **质量天花板受限于数据集质量** | DPO 是纯离线算法，策略改进被锁死在已有 preference pair 的分布内 | 无法发现 preference 数据集之外的高质量生成路径 |
| **运动偏置 (Motion Bias)** | 标注者天然偏好低运动量视频（低运动 = 少伪影），DPO 惩罚动态运动 | 生成视频趋于静态、丧失物理真实感 |
| **全局 vs 局部粒度失配** | 现有 DPO 在 **全帧/全模型** 层面计算 loss，无法精准定位局部缺陷 | 对 face-level 拓扑缺陷、局部纹理伪影的修复效率低下 |

本 RFC 提出 **三轨并行 RL 框架**，将现有 DPO 升级为完整的强化学习闭环：

```mermaid
flowchart LR
    subgraph "Track 1: Offline RL"
        DPO["DPO/FlowDPO<br>(现有)"]
        MDPO["M-DPO<br>(Face-Level)"]
        LDPO["LocalDPO<br>(Region-Aware)"]
    end
    subgraph "Track 2: Online RL"
        GRPO["Flow-GRPO<br>(在线探索)"]
        SP["Self-Paced<br>Curriculum"]
    end
    subgraph "Track 3: Reward Model"
        GR["Geometric<br>Verifier"]
        PR["Physics<br>Simulator"]
        VLM["VLM Critic<br>(Jev)"]
        CR["Composite<br>Reward"]
    end
    DPO --> CR
    MDPO --> CR
    LDPO --> CR
    GRPO --> CR
    GR --> CR
    PR --> CR
    VLM --> CR
```

---

## 1. 架构总览：三轨 RL + 五类 LoRA 正交训练矩阵

### 1.1 三轨 RL 训练体系

| 轨道 | 算法 | 适用阶段 | 计算开销 | 质量上限 |
|---|---|---|---|---|
| **Track 1: 离线偏好 (Offline)** | DPO → M-DPO → LocalDPO | 冷启动 + 初始对齐 | 低 (无需 rollout) | 受限于数据集 |
| **Track 2: 在线探索 (Online)** | Flow-GRPO + Self-Paced Curriculum | 质量推高阶段 | 高 (需 rollout + reward eval) | **无上限** (在线学习) |
| **Track 3: 复合奖励模型 (Reward)** | 编程化验证器 + 物理模拟 + VLM | 贯穿全程 | 中 (按需评估) | 多目标帕累托前沿 |

### 1.2 五类正交 LoRA × 三轨 RL 训练矩阵

| LoRA 类别 | Track 1 (离线) | Track 2 (在线) | 主要 Reward 信号 |
|---|---|---|---|
| `style` | DPO (ACEScg graded pairs) | GRPO (CIEDE2000 reward) | `border_ring_ciede2000`, `light_dir_error_deg` |
| `identity` | DPO (turntable render pairs) | GRPO (ArcFace + DINOv2) | `dino_cosine_sim`, ArcFace embedding distance |
| `control` | **M-DPO** (face-level topology) | GRPO (FGPP fidelity) | `depth_rmse`, `normal_angular_error`, `silhouette_iou` |
| `whitebox` | **LocalDPO** (region-aware) | GRPO (Chamfer + multi-view) | `chamfer_mm`, `f_score_1mm`, multi-view PSNR |
| `motion` | DenseDPO (segment-level) | GRPO (PhyMotion reward) | `foot_sliding_cm`, `temporal_warp_error`, kinematic plausibility |

---

## 2. Track 1: 离线偏好对齐（DPO → M-DPO → LocalDPO）

### 2.1 现有 DPO 保留为基线

现有 `DiffusionDPOLoss` (β=500) + `PreferenceDatasetBuilder` (20% golden anchor) **保持不变**，作为 Track 1 的基线路径。所有升级在其上层叠加。

### 2.2 M-DPO: Face-Level Masked DPO (新增)

> **参考**: Mesh-RFT (NeurIPS 2025 Spotlight, HKUST/Tencent Hunyuan)

**核心创新**：DPO loss 仅作用于质量感知 face mask 标注的局部缺陷区域，而非全模型。

**数据流**：

```mermaid
flowchart TD
    A["候选 3D Mesh"] --> B["拓扑感知评分<br>BER + Topology Score + Hausdorff"]
    B --> C{"缺陷检测"}
    C -->|"Non-manifold edges"| D["Face Mask 生成"]
    C -->|"Self-intersections"| D
    C -->|"Jagged faces"| D
    D --> E["Masked DPO Loss<br>(仅 mask 区域参与梯度)"]
    E --> F["LoRA:control 更新"]
```

**Loss 公式**：

$$\mathcal{L}_{\text{M-DPO}} = -\mathbb{E}\left[\log\sigma\left(-\beta \cdot \mathbf{M} \odot \left(\Delta L_w - \Delta L_l\right)\right)\right]$$

其中 $\mathbf{M}$ 是由拓扑评分系统生成的 per-face quality mask。

**与现有代码的对接点**：
- `synapse.recon.geometry.topology` → 提供 manifold/watertight/Euler 检测 → 生成 $\mathbf{M}$
- `synapse.recon.geometry.intersections` → 提供 self-intersection face list → 注入 mask
- `synapse.training.losses.DiffusionDPOLoss` → 扩展支持 `mask` 参数

**拓扑感知客观评分体系** (Verifiable Rewards)：

| 指标 | 计算方式 | 现有模块 |
|---|---|---|
| Boundary Edge Ratio (BER) | 开放边界 / 总边 | `topology.py::check_boundary_edges()` |
| Topology Score | Euler 特征 + 亏格验证 | `topology.py::euler_characteristic()` |
| Hausdorff Distance | 最大偏差距离 | `metrics.py::hausdorff_distance()` |
| Non-Manifold Edge Count | 非二面边计数 | `topology.py::non_manifold_edges()` |
| Self-Intersection Volume | BVH + Möller-Trumbore | `intersections.py::detect_self_intersections()` |

### 2.3 LocalDPO: Region-Aware Spatio-Temporal DPO (新增)

> **参考**: LocalDPO (CVPR 2026)

**核心思路**：通过向真实视频注入可控的 spatio-temporal mask 腐蚀，构造定位化的负样本。

**合成负样本构造流水线**：

```python
# 伪代码: LocalDPO 负样本自动构造
def construct_local_negative(ground_truth_video: Tensor, base_model: nn.Module) -> Tuple[Tensor, Tensor]:
    """构造定位化的 (chosen, rejected) 偏好对。
    
    chosen = ground_truth_video (原始真实视频)
    rejected = 局部腐蚀后由冻结模型修复的结果 (包含真实局部伪影)
    """
    # 1. 随机生成 spatio-temporal mask (512x512 ROI, 8-16 帧时间窗)
    mask = generate_spatiotemporal_mask(
        spatial_size=(512, 512),
        temporal_window=(8, 16),
        num_regions=random.randint(1, 3),
    )
    
    # 2. 在 mask 区域注入噪声
    corrupted = ground_truth_video.clone()
    corrupted[mask] = torch.randn_like(corrupted[mask])
    
    # 3. 冻结基座模型仅修复 mask 区域 → 产生真实局部伪影
    with torch.no_grad():
        restored = base_model.inpaint(corrupted, mask)
    
    return ground_truth_video, restored, mask  # chosen, rejected, region_mask
```

**Region-Aware DPO Loss**：

$$\mathcal{L}_{\text{LocalDPO}} = -\mathbb{E}_{t, \mathbf{R}}\left[\log\sigma\left(\beta\cdot\sum_{r \in \mathbf{R}} \left(\|\epsilon - \epsilon_{\text{ref}}(x^{(r)}_{L,t})\|^2 - \|\epsilon - \epsilon_\theta(x^{(r)}_{W,t})\|^2\right)\right)\right]$$

其中 $\mathbf{R}$ 是腐蚀 region 集合，loss 仅在腐蚀区域内计算。

**与 RFC-0061 的对接**：LocalDPO 的 512×512 ROI tiled bypass 架构与 RFC-0061 的「缺陷 ROI 局部旁路」完全一致，可共用 `synapse.composite.scalpel` 的 16px 缝合与 ACEScg 光学增量混合。

### 2.4 DenseDPO: Segment-Level Temporal DPO (新增)

> **参考**: DenseDPO (NeurIPS 2025 Spotlight)

**解决 motion bias 问题**：

1. **对齐视频对构造**：通过向 ground-truth 视频加噪 + 去噪构造共享宏观运动结构但细节不同的 pair
2. **时间分段粒度**：在 temporal sub-clip 级别（非全视频）评估偏好

适用于 `motion` 类别 LoRA，确保训练不会惩罚动态运动。

---

## 3. Track 2: 在线强化学习（Flow-GRPO）

### 3.1 为什么选择 GRPO 而非 PPO

| 维度 | PPO | GRPO (推荐) |
|---|---|---|
| Critic 网络 | 需要额外的 value network | **不需要** (组内优势估计) |
| 显存占用 | 高 (policy + value + ref) | 低 (policy + ref) |
| 训练稳定性 | 需精细调参 | 更稳定 |
| 视觉生成验证 | 有限 | 2025-2026 视频后训练 SOTA |
| Flow Matching 兼容性 | 需要额外适配 | ODE→SDE 原生兼容 |

### 3.2 Flow-GRPO 架构

**ODE → SDE 转换**：将确定性 flow ODE 转换为等价 SDE，保持各时间步边际分布不变，同时注入可控随机性用于 RL 探索。

```mermaid
sequenceDiagram
    participant P as Flow Policy (LoRA)
    participant E as SDE Explorer
    participant R as Composite Reward
    participant G as GRPO Updater
    
    loop Online RL Iteration
        P->>E: ODE→SDE 转换, 生成 N 个候选
        E->>E: 在 SDE 路径上注入 Wiener 过程探索
        E->>R: 渲染 + 评估 N 个候选
        R->>G: 返回 N 个 reward 标量
        G->>G: 组内优势估计 A_i
        G->>P: PPO-Clip 策略更新 (LoRA 权重)
    end
```

**GRPO 组内优势估计** (无需 Critic)：

$$A_i = \frac{R(x_0^i) - \text{mean}(\{R(x_0^1), \dots, R(x_0^N)\})}{\text{std}(\{R(x_0^1), \dots, R(x_0^N)\})}$$

每组生成 $N$ 个候选（推荐 $N=4\sim8$），组内归一化消除 reward scale 差异。

**去噪步骤裁剪 (Denoising Reduction)**：训练时仅活跃部分去噪步骤，推理时保持完整步骤 → **2-3× 计算量降低**，质量无损。

### 3.3 Self-Paced Progressive Curriculum

> **参考**: Self-Paced GRPO (Late 2025)

**三阶段渐进式 Reward 课程**：

| 阶段 | Reward 焦点 | 权重调度 | 对应现有模块 |
|---|---|---|---|
| **Phase 1: 粗结构** | 拓扑合法 + 水密 + 几何一致性 | `w_geom=0.6, w_tex=0.2, w_phys=0.2` | `recon.geometry.topology` |
| **Phase 2: 细节纹理** | 多视角一致性 + 感知质量 | `w_geom=0.3, w_tex=0.5, w_phys=0.2` | `metrics.perceptual`, `metrics.image_quality` |
| **Phase 3: 物理功能** | 物理合规 + 交互验证 | `w_geom=0.2, w_tex=0.3, w_phys=0.5` | `rsi.dual_verifier`, PhyMotion |

**自适应难度升级**：Reward 难度随生成器能力水平自动缩放（通过运行性能统计量衡量），防止早期饱和和 reward hacking。

```python
class SelfPacedRewardScheduler:
    """根据生成器当前能力动态调整 reward 权重。"""
    
    def __init__(self, ema_window: int = 100):
        self._phase = 1
        self._scores_ema: dict[str, float] = {}
        self._ema_window = ema_window
    
    def update_and_get_weights(
        self,
        geom_score: float,
        texture_score: float,
        physics_score: float,
    ) -> dict[str, float]:
        """更新 EMA 并根据阈值自动升阶。"""
        self._update_ema("geom", geom_score)
        self._update_ema("texture", texture_score)
        self._update_ema("physics", physics_score)
        
        # 自动升阶条件
        if self._phase == 1 and self._scores_ema.get("geom", 0) > 0.85:
            self._phase = 2
        elif self._phase == 2 and self._scores_ema.get("texture", 0) > 0.80:
            self._phase = 3
        
        return _PHASE_WEIGHTS[self._phase]
```

---

## 4. Track 3: 复合奖励模型 (Composite Reward Model)

### 4.1 四层奖励架构

```mermaid
flowchart TD
    subgraph "Layer 0: 编程化验证器 (Verifiable, 确定性)"
        V1["Manifold/Watertight<br>topology.py"]
        V2["Self-Intersection<br>intersections.py"]
        V3["BER + Euler<br>topology.py"]
        V4["Bone Length Drift<br>roundtrip.py"]
    end
    subgraph "Layer 1: 几何度量 (Differentiable)"
        M1["Chamfer Distance"]
        M2["Normal Consistency"]
        M3["Silhouette IoU"]
        M4["Depth RMSE"]
        M5["F-Score@1mm"]
    end
    subgraph "Layer 2: 物理模拟器 (Non-Differentiable)"
        P1["Kinematic<br>Plausibility"]
        P2["Contact &<br>Balance (ZMP)"]
        P3["Dynamic<br>Feasibility"]
        P4["Stability Under<br>Gravity"]
    end
    subgraph "Layer 3: 神经评估 (Learned)"
        N1["VisualJevCritic<br>(VLM Logprob)"]
        N2["DINOv2<br>Cosine Sim"]
        N3["LPIPS"]
        N4["ArcFace<br>Identity"]
    end
    
    V1 & V2 & V3 & V4 --> AGG["动态权重聚合器<br>CompositeRewardModel"]
    M1 & M2 & M3 & M4 & M5 --> AGG
    P1 & P2 & P3 & P4 --> AGG
    N1 & N2 & N3 & N4 --> AGG
    AGG --> R["标量 Reward R(x)"]
```

### 4.2 层级优先与硬约束

**关键设计原则**：编程化验证器 (Layer 0) 拥有**一票否决权**。

```python
class CompositeRewardModel:
    """四层复合奖励模型，Layer 0 硬约束 + Layer 1-3 软信号。"""
    
    def compute_reward(self, candidate: CandidateAsset) -> RewardResult:
        # Layer 0: 编程化硬约束 (一票否决)
        verifier_result = self.verifiable_check(candidate)
        if not verifier_result.passed:
            return RewardResult(
                score=-1.0,  # 硬惩罚
                verdict="REJECT",
                details=verifier_result,
            )
        
        # Layer 1-3: 加权聚合 (权重由 SelfPacedRewardScheduler 动态调整)
        geom_reward = self.geometric_metrics(candidate)
        phys_reward = self.physics_simulation(candidate)
        neural_reward = self.neural_evaluation(candidate)
        
        weights = self.scheduler.get_current_weights()
        composite = (
            weights["geom"] * geom_reward
            + weights["physics"] * phys_reward
            + weights["neural"] * neural_reward
        )
        
        return RewardResult(score=composite, verdict="SCORED")
```

### 4.3 物理模拟器奖励 (PhyMotion-style, 新增)

> **参考**: PhyMotion (2025)

**三轴连续物理奖励**：

| 奖励轴 | 公式 / 判据 | 现有基础设施 |
|---|---|---|
| **运动学合理性** | 关节不超过生物学极限 + 低加速度抖动 | `fulgur::dynamics` (Jolt/PhysX) |
| **接触与平衡一致性** | ZMP 约束：COM 投影在支撑多边形内 + stance 时脚速度→0 | `metrics.roundtrip::foot_sliding_cm` |
| **动力学可行性** | 力/速度/加速度匹配真实肌肉/执行器能力 | 需新增 MuJoCo/Isaac Gym 接口 |

**与现有 `synapse.rsi.dual_verifier` 的集成**：

现有 `DualVerifierEngine` 执行的 `foot_sliding_cm`、`interpenetration_volume_ratio` 等检测可直接作为 PhyMotion Layer 2 的子集。需新增：

1. **SMPL-X 体模型恢复**：从生成的 3D mesh 中恢复 SMPL 参数 → 重定向到物理仿真器
2. **MuJoCo 仿真接口**：`synapse.physics.mujoco_evaluator` 模块
3. **连续穿透深度度量**：替代现有的二值 `is_manifold_watertight` 为连续软约束距离场

### 4.4 VLM 评审奖励 (现有升级)

现有 `VisualJevCritic` (22.3KB, `inspect/jev_critic.py`) 已提供 VLM Logprob 6 类缺陷校准概率检测。在 RL 框架中升级为：

1. **标量 reward 输出**：将 6 类缺陷概率聚合为 $[0, 1]$ 标量
2. **Hi3DEval 层级评估** (NeurIPS 2025)：Object-Level + Part-Level + Material-Subject 三级评估
3. **多 Agent VLM 评分**：ensemble 多个 VLM 评审消除单模型偏见

---

## 5. 训练数据收集框架升级

### 5.1 数据收集策略矩阵

| 策略 | 适用轨道 | 数据量级 | 人力依赖 | 现有基础 |
|---|---|---|---|---|
| **Multi-Seed Variation Mining** | Track 1 (DPO) | 高 (N×prompt) | 零 | 需新增 |
| **Targeted Degradation** | Track 1 (LocalDPO) | 高 (自动构造) | 零 | 需新增 |
| **DenseDPO Aligned Pairs** | Track 1 (DenseDPO) | 中 | 零 | 需新增 |
| **Online Rollout Sampling** | Track 2 (GRPO) | 实时 | 零 | 需新增 |
| **HITL Expert Annotation** | Track 1 (golden 20%) | 低 | 高 | `pair_builder.py` ✅ |
| **RSI Self-Play** | Track 1+2 | 中 | 零 | `curriculum.py` ✅ |
| **外部数据集集成** | Track 1 | 高 | 低 | 枚举已有，代码待补 |

### 5.2 Multi-Seed Variation Mining (新增)

```python
class MultiSeedVariationMiner:
    """从同一 prompt 生成多个候选，自动构造 preference pair。
    
    核心优势：零人力标注 + 大规模 + 可编程验证评分。
    """
    
    def mine_pairs(
        self,
        prompt: str,
        num_candidates: int = 8,
        reward_model: CompositeRewardModel = ...,
    ) -> list[PreferencePair]:
        """为每个 prompt 生成 N 个候选，按 reward 排序构造 pair。"""
        
        # 1. 多种子生成
        candidates = []
        for seed in range(num_candidates):
            asset = self.generator.generate(prompt, seed=seed)
            reward = reward_model.compute_reward(asset)
            candidates.append((asset, reward))
        
        # 2. 按 composite reward 排序
        candidates.sort(key=lambda x: x[1].score, reverse=True)
        
        # 3. 构造 preference pair (best vs worst, best vs median, etc.)
        pairs = []
        # Hard pair: best vs worst
        pairs.append(PreferencePair(
            chosen_uri=candidates[0][0].uri,
            rejected_uri=candidates[-1][0].uri,
            source="self",
        ))
        # Medium pair: best vs median
        mid = len(candidates) // 2
        pairs.append(PreferencePair(
            chosen_uri=candidates[0][0].uri,
            rejected_uri=candidates[mid][0].uri,
            source="self",
        ))
        
        return pairs
```

### 5.3 Active Learning: 不确定性 & 质量差距采样 (新增)

```python
class ActiveLearningSelector:
    """基于模型不确定性和 reward 差距的主动学习采样。
    
    优先标注模型最不确定或性能波动最大的场景。
    """
    
    def select_for_annotation(
        self,
        candidate_pool: list[CandidateAsset],
        budget: int = 50,
    ) -> list[CandidateAsset]:
        """选择 budget 个最有价值的候选进行人工标注。"""
        
        scored = []
        for c in candidate_pool:
            # 多次评估获取不确定性
            rewards = [self.reward_model.compute_reward(c) for _ in range(5)]
            mean_r = np.mean([r.score for r in rewards])
            std_r = np.std([r.score for r in rewards])
            
            # 预测熵 + 分数差距 → 获取函数值
            acquisition = std_r + self._quality_gap_penalty(mean_r)
            scored.append((c, acquisition))
        
        # 按 acquisition value 降序选取 top-budget
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:budget]]
```

### 5.4 外部 3D 数据集集成计划

| 数据集 | 优先级 | 资产数量 | 用途 | 集成状态 |
|---|---|---|---|---|
| **Google Scanned Objects (GSO)** | P0 | ~1,000 | 高质量扫描参考 → golden anchor | 枚举有，代码待补 |
| **Objaverse-XL** | P0 | ~10M | 海量多样性 → multi-seed 变体挖掘 | 枚举有，代码待补 |
| **ABO (Amazon Berkeley Objects)** | P1 | ~8,000 | 电商产品 → texture/material LoRA | 计划中 |
| **OmniObject3D** | P1 | ~6,000 | 190 类别实扫 → identity LoRA | 计划中 |
| **Thingi10K** | P1 | ~10,000 | 拓扑多样性 → control LoRA | 计划中 |
| **Tanks & Temples** | P2 | ~21 场景 | 大场景重建基准 → whitebox LoRA | 计划中 |

---

## 6. 新增模块设计

### 6.1 模块目录结构

```
python/synapse/
├── rl/                              # 新增: RL 训练框架
│   ├── __init__.py
│   ├── flow_grpo.py                 # Flow-GRPO 在线 RL 训练器
│   ├── reward_model.py              # 复合奖励模型
│   ├── reward_scheduler.py          # Self-Paced 渐进式 Reward 调度
│   ├── sde_explorer.py              # ODE→SDE 转换 + Wiener 探索
│   ├── denoising_reduction.py       # 去噪步骤裁剪优化
│   └── data_mining.py               # Multi-Seed + LocalDPO + DenseDPO 数据构造
├── physics/                         # 新增: 物理模拟器接口
│   ├── __init__.py
│   ├── smpl_recovery.py             # SMPL-X 体模型恢复
│   ├── mujoco_evaluator.py          # MuJoCo 物理奖励评估
│   └── kinematic_validator.py       # 运动学链验证
├── training/
│   ├── losses.py                    # 现有 → 扩展 M-DPO mask 支持
│   ├── ...
│   └── local_dpo.py                 # 新增: LocalDPO region-aware loss
├── rsi/
│   ├── dual_verifier.py             # 现有 → 集成 PhyMotion 三轴
│   ├── pair_builder.py              # 现有 → 对接 multi-seed mining
│   ├── curriculum.py                # 现有 → 升级 self-paced
│   └── ...
└── datasets/                        # 新增: 外部数据集加载器
    ├── __init__.py
    ├── gso.py                       # Google Scanned Objects
    ├── objaverse.py                 # Objaverse-XL
    └── registry.py                  # 统一数据集注册表
```

### 6.2 `synapse.rl.flow_grpo` 核心类

```python
@dataclass
class FlowGRPOConfig:
    """Flow-GRPO 训练配置。"""
    
    # 生成
    num_candidates_per_group: int = 4       # N: 每组候选数
    max_denoising_steps: int = 50           # 推理时完整步数
    training_denoising_steps: int = 20      # 训练时裁剪步数 (2.5× 加速)
    
    # SDE 探索
    sde_noise_scale: float = 0.1            # Wiener 过程噪声尺度
    
    # GRPO
    clip_ratio: float = 0.2                 # PPO-clip ε
    kl_penalty: float = 0.01               # KL 散度正则
    
    # Reward
    reward_model: str = "composite"         # composite | geometric_only | neural_only
    
    # LoRA
    lora_category: str = "control"          # 目标 LoRA 类别
    lora_rank: int = 32
    lora_alpha: int = 32
    
    # Curriculum
    enable_self_paced: bool = True
    phase_transition_threshold: float = 0.85


class FlowGRPOTrainer:
    """Flow-GRPO 在线 RL 训练器。
    
    将 Rectified Flow ODE 转换为等价 SDE 进行策略梯度计算。
    使用组内优势估计 (GRPO) 替代 Critic 网络。
    """
    
    def __init__(self, config: FlowGRPOConfig, ...): ...
    
    def train_step(self, prompts: list[str]) -> dict[str, float]:
        """单步在线 RL 训练。
        
        1. ODE→SDE 探索: 生成 N 个候选
        2. 渲染 + Composite Reward 评估
        3. GRPO 组内优势估计
        4. PPO-Clip 更新 LoRA 权重
        """
        ...
    
    def ode_to_sde(self, velocity_field: Callable, x_T: Tensor) -> list[Tensor]:
        """将确定性 ODE 流转换为 SDE 路径，注入 Wiener 探索。"""
        ...
```

### 6.3 `DiffusionDPOLoss` 扩展: Mask-Aware M-DPO

对现有 `training/losses.py` 中的 `DiffusionDPOLoss` 进行向后兼容扩展：

```python
class DiffusionDPOLoss:
    """扩展: 支持 face-level mask 和 region-aware loss。"""
    
    def __init__(self, beta: float = 500.0) -> None:
        self.beta = beta
    
    def __call__(
        self,
        v_theta_w, v_theta_l, v_ref_w, v_ref_l,
        target_w, target_l,
        mask: Tensor | None = None,          # 新增: M-DPO face mask
        region_masks: list[Tensor] | None = None,  # 新增: LocalDPO region masks
        step: int | None = None,
    ) -> Tensor:
        """
        当 mask=None 且 region_masks=None 时，行为与现有完全一致 (全局 DPO)。
        当 mask 提供时，执行 M-DPO (face-level)。
        当 region_masks 提供时，执行 LocalDPO (region-aware)。
        """
        ...
```

---

## 7. 训练闭环流水线

### 7.1 完整 RL-Augmented RSI 流水线

```mermaid
flowchart TD
    START["场景配置<br>(30 baseline + DR)"] --> GEN["多种子候选生成<br>(N=4~8 per prompt)"]
    GEN --> RENDER["FGPP 多通道渲染<br>(fulgur headless)"]
    RENDER --> REWARD["复合奖励评估<br>L0 Verifier → L1 Geometric<br>→ L2 Physics → L3 Neural"]
    
    REWARD --> BRANCH{"选择训练轨道"}
    
    BRANCH -->|"冷启动/数据足够"| T1["Track 1: 离线偏好<br>DPO / M-DPO / LocalDPO"]
    BRANCH -->|"质量推高阶段"| T2["Track 2: 在线 GRPO<br>Flow-GRPO + Self-Paced"]
    
    T1 --> LORA["LoRA 权重更新<br>(5 类正交)"]
    T2 --> LORA
    
    LORA --> GATE["Promotion Gate<br>4 条件合取 + Quarantine"]
    
    GATE -->|"PASS"| DEPLOY["部署新 LoRA checkpoint"]
    GATE -->|"FAIL"| QUARANTINE["隔离 + 失败归因<br>→ 定向数据补充"]
    
    QUARANTINE --> GEN
    DEPLOY --> EVAL["Synapse-Bench 30 场景<br>零回归验证"]
    EVAL -->|"全绿"| MERGE["合入 MultiLoRAManager"]
    EVAL -->|"回归"| ROLLBACK["正交 LoRA 回滚"]
```

### 7.2 分阶段落地路线

| 阶段 | 时间线 | 交付物 | 前置条件 |
|---|---|---|---|
| **Phase 0: M-DPO 扩展** | M64 (2 周) | `DiffusionDPOLoss` mask 参数 + face mask 生成器 | 现有代码即可 |
| **Phase 1: LocalDPO** | M65 (2 周) | `local_dpo.py` + 自动负样本构造 | Phase 0 |
| **Phase 2: Composite Reward** | M66 (3 周) | `rl/reward_model.py` + `reward_scheduler.py` | 现有 metrics 模块 |
| **Phase 3: Flow-GRPO** | M67-68 (4 周) | `rl/flow_grpo.py` + `sde_explorer.py` | Phase 2 + GPU (A100) |
| **Phase 4: PhyMotion** | M69 (3 周) | `physics/mujoco_evaluator.py` + SMPL recovery | MuJoCo 依赖 |
| **Phase 5: 外部数据集** | M70 (2 周) | `datasets/gso.py` + `objaverse.py` | 存储 + 下载带宽 |
| **Phase 6: Self-Paced Curriculum** | M71 (2 周) | 升级 `rsi/curriculum.py` | Phase 2+3 实跑数据 |

---

## 8. 质量保障与防坍塌机制

### 8.1 Anti-Collapse 红线 (从 RSI Flywheel 继承 + 扩展)

| 编号 | 红线 | 执行机制 | 新增/继承 |
|---|---|---|---|
| R1 | **禁止纯神经回声室** | Layer 0 编程化验证器一票否决 | 继承 |
| R2 | **≥20% 历史 golden anchor** | `PreferenceDatasetBuilder` 强制检查 | 继承 |
| R3 | **正交 LoRA checkpoint 回滚** | promotion gate 4 条件合取失败 → 隔离 | 继承 |
| R4 | **诚实度量门禁** | 阈值只升不降 | 继承 |
| R5 | **Reward-Aware 噪声采样** | GRPO 中注入 reward-aware 噪声防止 mode collapse | **新增** |
| R6 | **Reward Hacking 检测** | 监控 reward 异常飙升 + composite 各维度相关性 | **新增** |
| R7 | **Motion Bias 对冲** | DenseDPO 对齐对构造 + 时间分段粒度 | **新增** |
| R8 | **局部过拟合防护** | M-DPO/LocalDPO mask 覆盖率监控，单 region 训练步数上限 | **新增** |

### 8.2 Reward Hacking 检测器

```python
class RewardHackingDetector:
    """监控 reward 异常行为，防止策略找到 reward 漏洞。"""
    
    def check(self, reward_history: list[float], component_history: dict[str, list[float]]) -> bool:
        """返回 True 表示检测到 reward hacking。"""
        
        # 1. Reward 异常飙升检测
        if self._detect_spike(reward_history, threshold=3.0):
            return True
        
        # 2. 单维度暴涨 + 其他维度停滞
        for name, hist in component_history.items():
            others = {k: v for k, v in component_history.items() if k != name}
            if self._detect_spike(hist) and all(self._is_stagnant(v) for v in others.values()):
                return True
        
        # 3. Diversity collapse (生成输出趋同)
        # ... (监控生成样本的 pairwise LPIPS 均值)
        
        return False
```

---

## 9. CLI 扩展

```bash
# 新增 CLI 子命令
synapse rl train-grpo          # 在线 Flow-GRPO 训练
synapse rl mine-pairs          # Multi-Seed Variation Mining
synapse rl construct-local     # LocalDPO 负样本自动构造
synapse rl eval-reward         # 复合奖励模型评估
synapse rl schedule            # Self-Paced Curriculum 状态查询

# 现有命令增强
synapse lora train --mode=dpo          # (现有) 离线 DPO
synapse lora train --mode=mdpo         # (新增) Face-Level M-DPO
synapse lora train --mode=local-dpo    # (新增) Region-Aware LocalDPO
synapse lora train --mode=dense-dpo    # (新增) Segment-Level DenseDPO
synapse lora train --mode=grpo         # (新增) 在线 Flow-GRPO

# 确定性退出码 (新增)
# 60: RL reward hacking 检测触发紧急停止
# 61: GRPO 组内候选全部被 Layer 0 否决 (无有效 advantage)
# 62: 物理模拟器超时或崩溃
```

---

## 10. 与上下游 RFC 的交叉依赖

| RFC | 交互点 | 本 RFC 新增需求 |
|---|---|---|
| **RFC-0060 (Inverse Rendering)** | 逆向重建 3D 资产 → 生成 paired training data | 重建质量门禁输出 → Reward Layer 1 |
| **RFC-0061 (Local Refinement)** | 512×512 ROI tiled bypass → LocalDPO region mask | 共用 `scalpel` 缝合 + ACEScg 混合 |
| **RFC-0062 (Closed Loop)** | 3D guide → video gen → inverse rendering 闭环 | 闭环产出 material-aligned 资产 → 训练数据增强 |
| **RFC-0063 (Testing)** | Tier-0 wire contracts → Verifiable Reward Layer 0 | RL 训练测试扩展至 Tier-2 循环 |
| **RFC-0044 (Whitebox)** | 白模顶点数 ≥1500 + 铰接四肢 | SMPL-X 恢复前置验证 |

---

## 11. 关键设计决策总结

| 决策 | 推荐方案 | 理由 |
|---|---|---|
| **RL 算法** | GRPO (非 PPO) | 无需独立 Critic；显存高效；2025-2026 视觉生成 SOTA |
| **奖励模型** | 四层复合 (验证器 + 几何 + 物理 + VLM) | 多目标覆盖 + 编程化验证一票否决 |
| **偏好数据** | 合成 (multi-seed + degradation) + 选择性人工标注 | 可规模化；人工数据仅用于校准 |
| **Flow 集成** | ODE→SDE 转换 (Flow-GRPO 范式) | 与 rectified flow backbone 原生兼容 |
| **局部 vs 全局** | Face-level (M-DPO) + Region-level (LocalDPO) | 避免全局 loss 忽略局部缺陷 |
| **课程学习** | Self-Paced Progressive (几何→纹理→物理) | 防止 reward hacking + mode collapse |
| **多样性保护** | Reward-aware 噪声采样 (DreamReward++ 范式) | 维持生成多样性 |

---

> [!IMPORTANT]
> **下一步行动**：本 RFC 需要团队评审后确认 Phase 0-6 的落地优先级。建议从 Phase 0 (M-DPO mask 扩展) 开始，因为它是对现有 `DiffusionDPOLoss` 的最小增量修改，可以立即在 CPU mock 环境中验证。

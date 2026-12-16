---
type: Design
title: "Synapse 3D 建模智能质检、多尺度对齐与精修数据飞轮设计规范 (3D Quality Inspection, Multi-scale Alignment & Refinement Flywheel Specification)"
description: "定义 Visual Jev 强类型质检、Tier 0 @aether//geo 双轨拓扑门禁、DINOv2/6DoF 位姿对齐、虚拟微距反投定界与 RFC 0020/0021 RL 数据飞轮导出规范。"
tags: [synapse, design, inspect, geometry]
status: active
last_revised: "2026-12-08"
stale_after: 2027-11-19T00:00:00Z
---
# Synapse 3D 建模智能质检、多尺度对齐与精修数据飞轮设计规范 (3D Quality Inspection, Multi-scale Alignment & Refinement Flywheel Specification)

- **文档状态**: `Approved Technical Spec v1.2`
- **关联仓库**: `synapse`（执行核心、CLI 与评测 SDK）、`fulgur`（C++20 AAA 渲染引擎与离屏 FGPP 提取器）、`aether`（底层类型、数学库与 FGPP SSOT）、`forgekit` / `tecton`（3D 编辑器交互、TimeWarp 与数据采集）、`foundary`（GPU 训练与容器调度）
- **关联生态规约**:
  - **RFC 0019**: `CommandIR` 序列化操作协议与离线同步机制
  - **RFC 0020**: 人机协同操作时间轴与模型训练数据闭环 (`IntentGroup`, `OperatorIdentity`)
  - **RFC 0021**: 模型训练数据采集完整性与跨系统对齐 (`MultiAxisRating`, `StepAnnotation`, `ReasoningTrace`)
  - **RFC 0039**: 资产解耦与自洽作业闭包 (`JobBundle`)
  - **RFC 0044**: 神经-物理混合工业流水线、FGPP 与人机协同 (HITL 15 分钟熔断与白模粗糙度下限)
- **目标受众**: 神经几何算法工程师、3D 引擎技术美术 (TA/TD)、自动化质检与训练 Agent

---

## 1. 动机与核心定位

### 1.1 背景与行业痛点

在 3D 内容生产（生成式 3D 重建、神经视频反投、数字资产入库）中，资产质量控制（QA）一直面临三大结构性矛盾：

1. **几何硬规则与语义/美学缺陷的断层**：
   - 传统的几何检查脚本（如 `trimesh`、`libigl`）只能检测非流形（Non-manifold）、简并面（Degenerate faces）和孤立点等纯拓扑问题；
   - 无法识别“面部凹陷塌陷”、“解剖学肢体畸形”、“布料褶皱严重失真”、“UV 拉伸破损”或“浮动几何碎片”等高层语义和美术视觉缺陷。
2. **通用漫谈式大模型（Chat VLM）的高成本与低可靠性**：
   - 使用通用多模态大语言模型（如 GPT-4o、Claude 3.5 Sonnet）做质检，依赖漫长的自回归文本生成，单次推理耗时数秒甚至数十秒；
   - 输出格式易碎（JSON 解析偶发失败），且缺乏校准的数值置信度，难以作为自动化流水线的硬性门禁。
3. **全局视角对微观高频瑕疵的遮蔽**：
   - 在全景渲染视口（如 1024×1024 或 2K）中，微小的顶点自穿模、局部法线反转、贴图缝合露白往往只占几个像素，全局评估极易漏检；
   - 美术在人工审查时通常会“拉近镜头看特写”，而现有的自动化质检管线缺乏动态调动微距相机（Macro Virtual Camera）的能力。
4. **质检与修复数据的孤岛化**：
   - 现有的质检仅作为“通过/驳回”的被动过滤器，人工或算法在精修过程中产生的“缺陷定位 $\to$ 修复动作 $\to$ 修复后状态”高质量演进数据未被系统化回收，无法反哺模型进化。

### 1.2 核心解法：Visual Jev 判别决策 + 多尺度对齐 + RL 数据飞轮

本规范定义了一套**自动化、强类型、端到端的 3D 资产质检与修复数据飞轮**：
* **单图逆向位姿对齐（Pose Inversion & Alignment）**：通过 DINOv2 球面粗检索与 6DoF 姿态估计（FoundationPose / 可微光栅化），自动计算参考图片到 3D 模型的对应相机机位；
* **同位多通道解耦（Isotopic Multi-Channel GBuffer）**：利用 `fulgur` 渲染核同时输出 RGB、世界法线（World Normal）、米制线性深度（Linear Depth）和线框拓扑（Wireframe），实现几何与材质的物理级解耦；
* **Visual Jev 强类型决策（System 1 Decision Engine）**：基于共享视觉上下文（Shared Visual Context）技术，在百毫秒内对批量质检提问直接从 Logits 读取校准概率，输出零幻觉的结构化判决；
* **视锥动态微距放大（Macro Zoom-in & 3D Grounding）**：基于全局残差热力图定位潜在瑕疵，自适应调度虚拟微距相机拉近拍摄高倍局部切片（Patch Crop），并将 2D 缺陷反投回 3D 顶点空间；
* **强化学习闭环反哺（RL & Flywheel Integration）**：全面接入 RFC 0020 / RFC 0021 规范，将“检测-微距-修复”轨迹记录为 `IntentGroup` 五元组与细粒度 `StepAnnotation`，持续反哺训练 Process Reward Models (PRM)、DPO 偏好对与 3D 精修 Agent。

---

## 2. 自包含双轨几何算子体系与端到端六阶质检架构

### 2.1 架构设计原则：双轨互验与 `@aether//geo` 统一收敛 (Dual-Track Architecture)

为彻底解耦外部退役仓库 `vg-core` 并复用生态 Layer 0 原生几何能力，`synapse` 采取**`@aether//geo` 原生算子 + Python Oracle 双轨互验**架构：
* **Track B: Layer 0 C++ Native Kernels (`@aether//geo`, `aether_geo` via `synapse.bridge.aether_bridge`)**：作为生产级高性能执行核心（历史原型曾位于 `csrc/geometry/`，自 `v4.0.0` 起已统一迁入 Layer 0 `@aether//geo`）。以现代 C++20 编写，包含轻量 AABB/BVH 空间树、无分支简并面与连通并查集，确保十万面级网格检查在 50ms 内完成；
* **Track A: Python Oracle (`synapse.recon.geometry`)**：作为算法正确性验证的标准基准（Ground Truth Oracle）。代码数学公式透明、零编译黑盒，便于开发期快速推导与单步调试；
* **Parity 跨语言黄金测试 (`tests/test_geometry_oracle_parity.py`)**：在自动化 CI 中，随机生成及人工构造破损 Mesh，严格断言 Python 与 C++ 算子输出的异常面索引、穿插对与拓扑状态 100% 吻合。

```
                            [3D 资产输入 (Mesh / 点云)]
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
       【Track A: Python Oracle】                     【Track B: @aether//geo】
    synapse.recon.geometry (NumPy)                 aether_geo (Layer 0 C++20)
  ┌──────────────────────────────┐              ┌──────────────────────────────┐
  │ • 数学定义清晰，便于调试与推导 │              │ • SIMD / 多线程 / AABB 树加速  │
  │ • 零编译依赖，作为 CI 正确性真值│              │ • 毫秒级处理百万级三角面      │
  │ • 充当单测 Oracle (Ground Truth)│              │ • 生产环境默认高性能后端      │
  └──────────────┬───────────────┘              └──────────────┬───────────────┘
                 │                                             │
                 └──────────────────────┬──────────────────────┘
                                        ▼
                      【Parity Gate 跨语言黄金一致性测试】
                tests/test_geometry_oracle_parity.py (100% 吻合)
                                        │
                                        ▼
                   【Tier 0: 几何硬防线门禁 (Pass / Reject)】
```

### 2.2 端到端六阶质检管线

整个流水线划分为 6 个串行阶段（包含 Tier 0 前置硬防线），每个阶段均包含严格的输入契约、处理算子与输出量化门禁。

```
 [输入: 3D Mesh / 点云 + 参考图]
       │
       ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 0: 几何拓扑硬防线门禁 (Tier 0 Deterministic Geometric Gates)    │
│ - 引擎: @aether//geo (`aether_geo`) 原生算子 (Python Oracle 作验证基准) │
│ - 检查: 2-Manifold 流形、AABB+MT 自穿插检测、退化面/针状面、浮空废渣   │
│ - 耗时: 纯 CPU < 50ms (十万面网格)                                     │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ [Gate 0]: 100% 流形且零退化面/自穿插 (不达标直接熔断)
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 1: 姿态解算与视锥逆向对齐 (Camera Inversion & Alignment)         │
│ - 算子: DINOv2 球面粗检索 (32~64 视角) + FoundationPose / Nvdiffrast 微调  │
│ - 产出: 相机外参 [R | t]、内参 (FOV/焦距)                               │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ [Gate 1]: Silhouette IoU >= 0.88
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 2: 同位多通道与微距离屏渲染 (Isotopic Multi-Channel Rendering)    │
│ - 引擎: fulgur C++20 无头服务器 / 软光栅化器                           │
│ - 产出: RGB 图、FGPP 几何通道 (WorldNormal, LinearDepth, Wireframe, AO)  │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 3: 多级视觉残差解耦比对 (Multi-level Residual & Decoupling)       │
│ - 比对: 几何剪影 XOR、DINOv2 Patch 距离、法线角偏差、CIEDE2000 色差    │
│ - 产出: 全局相似度分值 + 2D 异常残差热力图 (Heatmap)                    │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ [Gate 2]: 全局得分临界判定 (若存在异常热区)
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 4: 动态微距视锥放大与 Visual Jev 强类型裁决 (Macro Jev QA)       │
│ - 动作: 虚拟微距相机推近聚焦 (Zoom-in), 抓取 512x512 高倍局部 Patch    │
│ - 判决: Visual Jev 批量执行强类型问答, 输出 Calibrated Confidence       │
│ - 投影: 结合深度图 Unproject 回溯三维空间, 生成 3D BoundingBox / Mask   │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 5: 缺陷分流、精修编排与数据导出 (Refinement & Data Flywheel)     │
│ - 自动修复: Trellis-Refine / Inpainting 局部网格与贴图生成              │
│ - 人工回退: 超过阈值触发 RFC 0044 15 分钟熔断, 导出 CommandIR 质检报告 │
│ - 数据回收: 沉淀为 RFC 0020 IntentGroup 五元组与 RFC 0021 PRM 训练样本  │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 分阶段评价机制与量化指标库 (Quantitative Metrics Suite)

> [!IMPORTANT]
> **跨文档指标全景对齐声明**：本节定义的所有指标均已纳入 [DESIGN_3D_MODEL_ENHANCEMENT_AND_DATA_SPEC.md §6](DESIGN_3D_MODEL_ENHANCEMENT_AND_DATA_SPEC.md) 的全景评估矩阵。包括实现状态、四层递进门禁阈值、场景指标名称映射表及外部数据集接入规范。新增指标时必须同步更新两份文档。
- 完整交付清单与实施验证（归档）: [archive/REVIEW_3D_EVAL_DELIVERY.md](archive/REVIEW_3D_EVAL_DELIVERY.md)
流水线的每一个流转节点均受量化指标约束，禁止通过模糊经验放行。

### 3.0 Stage 0：几何拓扑硬门禁指标（Tier 0 零容忍物理红线）

在任何高开销渲染与神经网络介入之前，必须在 Stage 0 毫秒级拦截底层几何破损：

| 指标字段 (Key) | 数学定义 / 算法 | 目标及格阈值 | 物理与业务意义 |
|:---|:---|:---:|:---|
| `is_2manifold` | 严格 2-流形：每条边至多被 2 面共享；每个顶点邻接面单连通 | `= True` (强制) | 破坏流形将导致法线无法定义、阴影粉碎、物理引擎崩溃 |
| `is_watertight` | 严格水密：有向边对偶闭合，零边界游离边（针对实心资产） | `= True` (角色/封闭道具) | 保证体积计算有效，防止 3D 打印或次表面散射漏光 |
| `degenerate_faces_count` | 简并面数量：面积 $< 10^{-8}$ 或最大外接高宽比 $> 100:1$ | `= 0` | 消除细长针状面（Needle triangles），防止光栅化浮点溢出与 BVH 树退化 |
| `self_intersecting_pairs` | 自穿插相交面片对数：AABB 空间粗筛 + Möller-Trumbore 判定 | `= 0` | 杜绝模型内部自己与自己穿模导致的自发遮挡与阴影暗斑 |
| `floating_islands_ratio` | 孤立非连通碎片体积占主连通体体积比例 | $< 0.005$ | 剥离重建点云中常见的“浮空废渣云”，保持资产干净 |

### 3.1 Stage 1：姿态对齐度指标（评价机位是否严密对齐）

在比对 3D 模型与参考图之前，必须确保虚拟相机外参与内参已收敛到参考机位，否则像素比对将产生假阳性误报。

| 指标字段 (Key) | 数学定义 / 算法 | 目标及格阈值 | 物理与业务意义 |
|:---|:---|:---:|:---|
| `silhouette_iou` | $\frac{\|M_{\text{ref}} \cap M_{\text{render}}\|}{\|M_{\text{ref}} \cup M_{\text{render}}\|}$ | $\ge 0.88$ | **核心自监督对齐门禁**。通过二值化前景 Mask 的交并比检验轮廓重合度，无需先验 3D 位姿真值。 |
| `add_s_norm` | $\frac{1}{m} \sum_{x \in \mathcal{M}} \min_{y \in \mathcal{M}} \|(Rx+t) - (R_{\text{gt}}y+t_{\text{gt}})\|$ | $\le 0.05 \cdot d_{\text{obj}}$ | 归一化平均点距离（带对称性）。位姿偏差在模型外接球直径的 5% 以内。 |
| `reprojection_error_px` | $\sqrt{\frac{1}{K}\sum_{k=1}^K \|p_k^{\text{ref}} - \pi(P_k, K, [R\|t])\|^2}$ | $\le 4.0\text{ px}$ (1K) | 2D 骨骼关节/特征关键点的重投影均方根像素漂移。 |

### 3.2 Stage 2 & 3：全局跨模态比对指标（评价几何轮廓与材质解耦）

在相同位姿渲染后，系统对多通道信息进行分层解耦比对：

| 指标分类 | 指标字段 (Key) | 算法与定义 | 目标及格阈值 | 作用与质检维度 |
|:---|:---|:---|:---:|:---|
| **语义与轮廓** | `dino_cosine_sim` | $\frac{\phi(\mathbf{I}_{\text{ref}}) \cdot \phi(\mathbf{I}_{\text{render}})}{\|\phi(\mathbf{I}_{\text{ref}})\| \|\phi(\mathbf{I}_{\text{render}}\|}$ (DINOv2 ViT-L/14) | $\ge 0.85$ | 衡量资产的高层语义、部件拓扑与风格一致性，对光照与阴影变化天然鲁棒。 |
| **感知保真度** | `lpips_vgg` | 深层感知特征距离加权和 | $\le 0.15$ | 评估视觉失真度，较 PSNR/SSIM 更符合人类视觉审美容差。 |
| **表面曲面法线** | `normal_angular_error_deg` | $\frac{1}{N}\sum_{p=1}^N \arccos(\mathbf{n}_{\text{ref}}(p) \cdot \mathbf{n}_{\text{render}}(p))$ | $\le 15.0^\circ$ | **物理表面朝向门禁**。若法线夹角过大，表明存在面法线反转、平滑组缺失或几何凹陷。 |
| **固有色与材质** | `albedo_delta_e00` | CIEDE2000 色差公式计算解耦后的 BaseColor | $\le 2.5$ | 剥离直接光照影响，直接度量漫反射反照率贴图的真实色差。 |

### 3.3 Stage 4：局部微距高频与 Jev 强类型决策指标

当全局指标落入临界区间（Marginal Zone），系统自动调用虚拟微距相机推近放大，触发局部精检：

| 指标字段 (Key) | 计算方式 | 门禁阈值 | 捕获的典型 3D 质量问题 |
|:---|:---|:---:|:---|
| `patch_lpips` | 在 $512\times512$ 局部特写切片上单独计算的 LPIPS | $\le 0.12$ | 局部纹理过度模糊（Over-smoothing）、高频噪点伪影。 |
| `seam_discontinuity_deg` | 沿 UV 接缝或网格拓扑缝合线两侧法线的夹角跳跃均值 | $\le 5.0^\circ$ | 贴图拼缝露底露白、法线贴图接缝断层（Seam Discontinuity）。 |
| `surface_roughness_var` | 局部微表面离散曲率的方差梯度 $\text{Var}(\kappa_{\text{mean}})$ | $\le 0.08$ | 异常几何起伏、未平滑的阶梯网格、点云噪波凹坑。 |
| `jev_confidence_clean` | Visual Jev 直接从 Logits 读取的“无缺陷”校准概率 | $\ge 0.85$ | 解剖学粘连（多指/粘肢）、非自然生物穿模、浮动几何碎块。 |

### 3.4 Stage 5：精修前后往返保真度指标（评价修复质量增益）

精修模块介入后，必须进行往返差异对比，确保在修补缺陷的同时没有破坏资产整体基底：

| 指标字段 (Key) | 数学公式 / 算法 | 门禁约束 | 质检意义 |
|:---|:---|:---:|:---|
| `delta_fscore_1mm` | $\text{F-Score@1mm}_{\text{after}} - \text{F-Score@1mm}_{\text{before}}$ | $> 0$ | 几何精度净增益。模型表面距离参考目标 $1\text{mm}$ 内的双向点云覆盖率必须提升。 |
| `volume_breathing_pct` | $\frac{\|V_{\text{after}} - V_{\text{before}}\|}{V_{\text{before}}} \times 100\%$ | $\le 3.0\%$ | **体积呼吸率红线**。防止精修模型在局部修补时导致资产全身膨胀或坍缩。 |
| `non_manifold_edges` | 拓扑半边数据结构中共享面不等于 2 的边总数 | $\equiv 0$ | **物理硬门禁**。精修后产物必须严格满足 2-流形网格标准。 |

---

## 4. 强化学习与训练数据采集闭环 (RL Data Flywheel)

系统将每一次质检发现缺陷、调度微距相机、执行精修的过程，转化为标准化强化学习训练样本。

### 4.1 MDP 强化学习形式化映射

| 强化学习要素 | 3D 质检与精修管线中的物理实体 | 对应的系统数据结构 |
|:---|:---|:---|
| **状态 ($S_t$)** | 当前 3D 网格、FGPP 15 通道多视点渲染图、局部微距特写 Patch、Jev 缺陷预测向量 | `InspectionState { meshSnapshot, fgppBuffers, macroPatches, defectReports }` |
| **动作 ($A_t$)** | 精修操作序列：修复工具选取、修复 Mask 锚定、生成式 Inpainting 参数 | `CommandIR[]` (如 `mesh_relax`, `texture_inpaint`, `quad_remesh`) |
| **转移 ($P(S_{t+1}\|S_t, A_t)$)**| 几何算子变形与重新离屏渲染生成的新状态 | 执行 `CommandIR` $\to$ 更新 Mesh $\to$ `fulgur` 重新渲染 |
| **奖励 ($R_t$)** | 多源稠密复合奖励：几何指标增益 + Jev 判定增益 + 人工采纳/撤销信号 | $R_t = \Delta \text{Metric} + \Delta P_{\text{jev}} + R_{\text{human}}$ |

### 4.2 对接 RFC 0020 & RFC 0021 数据协议

#### 1. 采集为 `IntentGroup` 事务五元组 (RFC 0020)
在 3D 编辑器或无状态 Worker 中，一次自动/半自动精修被打包为一个不可变的 `IntentGroup`：

```json
{
  "intent_group_id": "ig_3d_repair_20261111_0042",
  "workspace_id": "ws_char_hero_v3",
  "source": "agent_auto_repair",
  "prompt": "修复左前臂贴图拉伸与局部网格褶皱",
  "operator": {
    "kind": "agent",
    "id": "agent_mesh_refiner_01",
    "model_ref": {
      "urn": "internal/trellis-refine:v2.1",
      "provider": "synapse",
      "model_id": "trellis-refine",
      "tier": "custom"
    }
  },
  "scene_before": {
    "mesh_hash": "sha256:4a8b7c9e...",
    "defect_anchor_3d": [0.35, 1.12, -0.05],
    "macro_camera_pose": { "eye": [0.45, 1.20, 0.15], "target": [0.35, 1.12, -0.05], "fov": 30.0 }
  },
  "command_ids": ["cmd_001_mask_select", "cmd_002_quad_remesh", "cmd_003_tex_inpaint"],
  "scene_after": {
    "mesh_hash": "sha256:9f2c1d3e...",
    "volume_delta_pct": 0.42
  },
  "multi_axis_rating": {
    "overall": 5,
    "spatial_accuracy": 5,
    "aesthetic_quality": 4,
    "efficiency": 5
  }
}
```

#### 2. 细粒度 `StepAnnotation` 支持 PRM (RFC 0021 §决议 5)
对于由多步 `CommandIR` 组成的复杂修复，系统对每一步记录原子标注：
* `cmd_001 (mask_select)`: `correctness = "+"`
* `cmd_002 (quad_remesh)`: `correctness = "+"`
* `cmd_003 (tex_inpaint)`: `correctness = "+"`
直接导出为 **过程奖励模型（Process Reward Model, PRM）** 的 step-by-step 训练数据。

#### 3. 隐式负反馈自动构建 DPO 偏好对 (RFC 0021 §决议 7)
* 若算法模型执行自动修复后，美术在编辑器中按下了 `Ctrl+Z`（Undo），或人工手动重新捏塑：
* 系统自动捕获 `ImplicitFeedback.undo_triggered`，将模型修复的产物标记为 `rejected`，将人工最终修改的产物标记为 `chosen`，零人工标注成本沉淀为高质量 **DPO 训练对**。

---

## 5. 核心数据模型契约 (Pydantic / TypeScript Schemas)

所有接口与序列化格式严格使用类型安全模型定义。

### 5.1 缺陷检测与几何验证数据契约 (`schemas.py` SSOT)

> 与 [`python/synapse/inspect/schemas.py`](../python/synapse/inspect/schemas.py) 100% 对齐：

```python
from typing import Literal
from pydantic import BaseModel, Field

class CameraPose(BaseModel):
    position: list[float] = Field(..., min_length=3, max_length=3, description="世界空间相机位置 [x, y, z]")
    rotation: list[float] = Field(..., min_length=4, max_length=9, description="列主序 3x3 旋转矩阵(9)或四元数 [x, y, z, w]（4 元组）")
    fov_deg: float = Field(..., gt=0.0, le=180.0)
    resolution: tuple[int, int] = (512, 512)

class DefectAnnotation3D(BaseModel):
    defect_id: str
    category: Literal[
        "mesh_crumple",
        "texture_stretch",
        "seam_tearing",
        "floating_debris",
        "anatomical_distortion",
        "plastic_shading",
    ]
    severity: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    center_3d: list[float] = Field(..., min_length=3, max_length=3)
    bounding_radius_m: float = Field(..., ge=0.0)
    affected_vertices_count: int = Field(..., ge=0)
    macro_camera: CameraPose | None = None
    macro_crop_uri: str | None = None
    suggested_action: Literal[
        "auto_remesh", "auto_inpaint_texture", "manual_hitl", "accept"
    ] = "accept"

class InspectionReport(BaseModel):
    schema_version: str = "2.0.0"
    asset_id: str
    asset_name: str
    inspection_timestamp: str
    overall_quality_score: float = Field(..., ge=0.0, le=1.0)
    defects: list[DefectAnnotation3D] = Field(default_factory=list)
    requires_hitl: bool = False
    camera_poses_evaluated: list[CameraPose] = Field(default_factory=list)
    metrics_summary: dict[str, float] = Field(default_factory=dict)

class GeometricValidationResult(BaseModel):
    is_manifold: bool
    is_watertight: bool
    num_vertices: int = Field(..., ge=0)
    num_faces: int = Field(..., ge=0)
    degenerate_face_indices: list[int] = Field(default_factory=list)
    self_intersecting_pairs: list[tuple[int, int]] = Field(default_factory=list)
    num_connected_components: int = Field(default=1, ge=0)
    floating_island_face_indices: list[int] = Field(default_factory=list)
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)
```

---

## 6. CLI 命令行与容器执行规范 (Stateless CLI Specification)

遵循 `synapse` 无服务端铁律，质检与修复作为无状态 CLI 命令运行在容器内，参数树由 [`python/synapse/cli/_app.py`](../python/synapse/cli/_app.py) 与 [`python/synapse/cli/_inspect.py`](../python/synapse/cli/_inspect.py) 分发。

### 6.1 常用命令清单

```bash
# 0. Tier 0 确定性几何拓扑硬门禁检查（支持 auto / native C++20 / python Oracle 后端）
synapse inspect mesh assets/model.obj \
  --backend auto \
  --require-watertight \
  --report run/geometry_validation.json \
  --json

# 1. 批量 3D 模型多维评估与自包含 HTML 雷达图报告生成
synapse inspect evaluate \
  --input-dir assets/models/ \
  --output-dir run/eval_output/ \
  --reference-dir assets/reference_models/ \
  --profile TRACK_A_ASSET \
  --resolution 256 \
  --num-views 8 \
  --json

# 2. 单图相机位姿对齐与视锥反求（注：standalone CLI 当前显式触发 ExitCode 50；Python API 见 synapse.inspect.align）
synapse inspect align \
  --mesh assets/model.glb \
  --image assets/concept_art.png \
  --json

# 3. Visual Jev 共享视觉上下文判别评估
synapse inspect eval \
  --asset-id hero_001 \
  --asset-name "Armored Knight" \
  --json

# 4. 根据质检报告执行目标精修路由（若存在需自动修复缺陷但未注册后端，严格退码 50）
synapse inspect refine \
  --report run/inspection_report.json \
  --json

# 5. 从历史编辑器操作日志导出强化学习 (DPO/PRM) 训练数据集
synapse inspect export-rl-data \
  --log-dir /data/journals/ \
  --output train_dpo_pairs.jsonl \
  --format dpo \
  --json
```

> **当前 CLI 实现诚实边界 (`_inspect.py`)**：
> - `synapse inspect mesh`、`eval`、`evaluate`（以及 `synapse recon eval-e2e`）、`export-rl-data` 已全量打通；
> - `synapse inspect align` 的独立 CLI 入口当前按 Fail-Closed 抛出 `NotImplementedStageError`（退出码 `50`），调用方可在 Python 中直接调用 `synapse.inspect.align`（`generate_fibonacci_sphere_cameras` / `compute_silhouette_iou`）；
> - `synapse inspect refine` 会真实解析 `--report` 并调用 `run_targeted_refinement`，当报告中存在 `unfixed_auto_count > 0`（独立 CLI 暂无自动网格/贴图修补后端）时同样显式返回退出码 `50`；完整解剖局部修补请使用 `synapse refine anatomical`。

### 6.2 确定性退出状态码 (Exit Codes)

| 退出码 | 状态含义 | 触发场景 | `agent_fix_hint` 处理指引 |
|:---:|:---|:---|:---|
| **`0`** | 执行成功 | 质检通过，或缺陷已由精修模块成功自动修复并通过往返验证 | 无需干预，直接流入下游资产库 |
| **`10`** | 契约/参数校验失败 | 输入的 Mesh 格式损坏、非法 `--profile` 档位或参数缺失 | 检查 glTF/OBJ 文件完整性与 CLI 参数格式 |
| **`20`** | 输入文件缺失 | 参考图/网格路径不存在，或 VFS 资产哈希校验失败 | 确认输入资产已挂载并在 VFS 中建立索引 |
| **`30`** | GPU 算力故障 | 姿态估计显存不足 (OOM)，或 Jev 推理后端离线 | 降低批量视角切片尺寸，或检查 vLLM 实例健康度 |
| **`40`** | 质检门禁未达标 / HITL 熔断 | Tier 0 拓扑/穿插硬门禁未通过、存在重度结构缺陷，或人工精修超 15 分钟 | 执行拓扑清洗自愈，或唤起 3D 编辑器微距机位卡片手工精修 |
| **`50`** | 阶段/子命令未实现 | `inspect align` 独立 CLI 或 `inspect refine` 缺少自动修补后端时禁止假冒 `0` 退出 | 改调 Python `synapse.inspect.align` API 或切换 `synapse refine anatomical` / HITL 人工精修 |

---

## 7. 自包含双轨几何核与外部工具链边界澄清 (Phase M6: `PR-20` ~ `PR-23`)

> [!IMPORTANT]
> **与 §2.1 双轨几何架构、`vg-core` 及 `RFC 0053`（Agentic 3D Repair Harness）的精确边界（已消除历史文档脑裂）**：
> - **Tier 0 几何拓扑硬门禁全仓自包含**：2-流形（含顶点扇单伞连通性）、水密性、退化/针状面、AABB 树 + 共面 2D SAT + Möller–Trumbore 自穿插检测、连通域并查集与浮空碎块识别，已收敛至 **`@aether//geo`（`aether_geo` C++20 原生算子，`synapse.bridge.aether_bridge`）+ `synapse.recon.geometry`（Python Oracle）**，通过 `tests/test_geometry_oracle_parity.py` 锁死 100% 一致，脱离对外部 `vg-core` 的编译依赖；
> - **重型网格重拓扑与骨骼逆运动学算子**：高算力四边面重拓扑（QuadWild）、关节刚体骨长 IK 求解与 Graph-Cut 多视角去光照缝合，在生产容器内通过 `synapse.bridge.vg_bridge` 调度 C++20/CUDA 重型算子执行；
> - **交互式 MCP 修复沙箱**：`RepairSandbox` 与 8 机位摄影棚交互评测归属 `forgekit` / `grand-studio`（`workshop-asset`，RFC 0053，已按 RFC 0152 整合原 `asset-forge`）；`synapse.inspect` 聚焦于 **Tier 0 自包含几何门禁、多维模型评估报告（`model_evaluator` / `eval_report`）、DINOv2 姿态反求、微距视锥规划、Visual Jev 校准 Logits 裁决以及 RFC 0020/0021 DPO/PRM 训练数据导出**。
> - 详细工程拆解见 [docs/plans/PLAN-M6-M7-INSPECTION-AND-RSI-FLYWHEEL.md](archive/plans/PLAN-M6-M7-INSPECTION-AND-RSI-FLYWHEEL.md)。

| 原子 PR | 交付模块 | 核心成果 | 依赖项 | 预估工时 |
|:---:|:---|:---|:---|:---:|
| **`PR-20`** | `synapse.inspect.schemas` & `align` | `InspectionReport` v2.0 契约 + Fibonacci 球面 DINOv2 检索 + `vg.recon` 6DoF 精配准 | `PR-12`, `PR-13` | 1.5 天 |
| **`PR-21`** | `synapse.inspect.macro` | 同位多通道残差热力图计算 + 虚拟微距相机视锥规划与 2D→3D 包围球反投 | `PR-20` | 1.5 天 |
| **`PR-22`** | `synapse.inspect.jev_critic` | `Visual Jev` 共享视觉上下文客户端（校准 Logits 提取）+ `asset_inspect_3d` Worker 模式 | `PR-21`, `PR-14b` | 1.5 天 |
| **`PR-23`** | `synapse.inspect.flywheel_exporter`| `Trellis-Refine` 往返编排 + RFC 0020/0021 `IntentGroup` / `StepAnnotation` / Undo-DPO JSONL 导出 | `PR-12`, `PR-22` | 1.5 天 |

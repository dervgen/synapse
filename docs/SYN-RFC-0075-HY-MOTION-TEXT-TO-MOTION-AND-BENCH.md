---
type: RFC
rfc_id: "SYN-RFC-0075"
title: "SYN-RFC-0075: 面向文本驱动 3D 人体动作生成、纯 NumPy 201 维动捕编译与合规隔离评测的互操作规范 (HY-Motion1.0-Interop)"
description: "遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则与 DervGen 开源合规红线，定义在 synapse 内接入 Tencent HY-Motion 1.0 (1.0B / 0.46B-Lite) 的纯 NumPy 201 维 o6dp 编解码契约、WXYZ→XYZW 四元数与零滑步 Two-Bone IK 桥接、dervgen_serving 无状态 GPU 侧车适配、地域/MAU 与零蒸馏防火墙 (NEG-HM01) 及 SSAE 语义对齐评测规范。"
tags: [synapse, rfc, hy_motion, motion_generation, text_to_motion, smplh, smpl22, kinematics, ssae, license, benchmark]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: "2028-12-09T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, foundary, all-overview]
---
# SYN-RFC-0075: 面向文本驱动 3D 人体动作生成、纯 NumPy 201 维动捕编译与合规隔离评测的互操作规范 (`HY-Motion1.0-Interop`)

- **RFC 编号**: `SYN-RFC-0075`（仓内设计规范）
- **状态**: `Proposed (v1.0 — 方案与实施计划已立项，待实施)`
- **发起方**: DervGen 数字人与动作合成架构组 (`[gemini4-hydrogen]`)
- **关联实施计划 (Layer C)**: [PLAN-HY-MOTION-INTEGRATION.md](PLAN-HY-MOTION-INTEGRATION.md)（`PR-HM01 ~ PR-HM04`）
- **关联规范与已有底座**: [SYN-RFC-0060](SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md) · [SYN-RFC-0063](SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md) · [SYN-RFC-0072 §10 (GNM Head)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md#gnm-v3-addendum) · [PLAN-M88-M91](plan-pipeline-eval-and-dataset-closure.md) · [kinematics.py](../python/synapse/recon/kinematics.py) · [motion_extract.py](../python/synapse/recon/motion_extract.py) · [motion_bench.py](../python/synapse/bench/motion_bench.py) · [profiles.py](../python/synapse/models/profiles.py) · [provider_router.py](../python/synapse/orchestration/provider_router.py)

---

## §1 动机、生态定位与治理边界

### 1.1 问题背景与能力互补

当前 `synapse` 在动作管线已有两条成熟能力：
1. **视频逆向动捕提取 (`Video -> SMPL22`)**：`synapse.recon.motion_extract` 对接 `gvhmr` / `prompthmr` / `wham` / `sam3d_body`，并经 `kinematics.py` 零滑步 Heel-Ball-Toe Two-Bone IK 落地；
2. **多维度动作保真评估 (`MotionBench-v1.1`)**：覆盖世界轨迹（`WA-MPJPE`/`RTE%`）、$SO(3)/SE(3)$ 局部/全局测地误差、足底滑步与重投影指标。

但目前生态缺少**高语义遵从度的原生 Text-to-3D Human Motion 生成前端**，导致 `Synapse-Bench` 人形场景与多视角可控视频生成（FGPP 骨骼/深度前置驱动）仍高度依赖少量预设动作脚本或经典 BVH 库。

**Tencent HY-Motion 1.0**（`Tencent-Hunyuan/HY-Motion-1.0`）首次将 Diffusion Transformer + Flow Matching 文本生动作扩至十亿参数级（`1.0B` 标准版与 `0.46B` Lite 版），输出标准化 201 维连续全身骨骼表现（`30 fps`，最长 `12 s / 360` 帧），并配套了 **SSAE**（VLM 结构化语义对齐评测）及无非商用 SMPL `.pkl` 依赖的木偶网格 **WoodenMesh**（52 关节 SMPL-H 层级）。

### 1.2 与 `M88–M91` 及 `GNM Head` 的协同分工

- **与 `PLAN-M88-M91` 的严格正交性**：`M88-02` / `M90-03` 聚焦**既有**视频动捕侧车去替身与 `MotionBench` 非 Mock 基线重建（`gvhmr` / `wham_comm`）；本 RFC（`PR-HM01 ~ PR-HM04`）聚焦**新增** `Text-to-Motion` 规范编解码器、受控 GPU 侧车、SSAE 语义指标与许可证隔离防火墙，互不阻断。
- **与 `SYN-RFC-0072 §10 (GNM Head)` 的骨骼与表情融合**：在 `ComposableHuman` `.glb` 导出中，`HY-Motion 1.0` 提供躯干/四肢与颈首姿态（SMPL-22），`GNM Head` 提供头部高精度表情与 `ARKit52 / 15-Viseme`（`head/neck` 上半区混合权重与零滑步下半身解耦）。

---

## §2 开源许可证合规分析与隔离防火墙 (`License.txt` 绑定)

经核验 upstream `Tencent-Hunyuan/HY-Motion-1.0/License.txt`（*Tencent HY-MOTION 1.0 Community License Agreement*, Release Date `2025-12-30`），其包含四项刚性法律约束：

| 条款 | 许可证原文核心限制 | `synapse` 架构落位与系统强制门禁 |
|---|---|---|
| **地域排他 (`§1(l), §5(c)`)** | Territory 明示**排除欧盟（EU）、英国（UK）与韩国（KR）**；域外任何使用/生成结果均无授权 | 在 `ProviderRouter` 增加受控社区许可策略：全球默认商用开关 `commercial_only=True` 一律阻断；仅在非 `{EU, UK, KR}` 显式 `allow_restricted_community=True` 时放行 |
| **月活上限 (`§4`)** | 发布时产品月活 **> 1M MAU** 须向 `hunyuan3d@tencent.com` 单独申请书面商业授权 | 沿用 `STUDIO_MODEL_PROFILES["hunyuan3d"]` 规范，设 `commercial_allowed=False`、`license_id="Tencent-HY-Motion-1.0-Community"`，默认不进入公共 SaaS 多租户池 |
| **禁止跨模型蒸馏/训他模 (`§5(b)`)** | *“You must not use the Tencent HY-Motion 1.0 Works or any Output ... to improve any other AI model (other than Tencent HY-MOTION 1.0 or Model Derivatives thereof).”* | **`NEG-HM01` 硬红线**：严禁将 `HY-Motion` 权重或生成动作（`.npz`/`.glb`）注入 `synapse.training.*`（`Wan2.1` LoRA / `LocalDPO` / `FlowGRPO` / `JevCritic`）以训练或改进非 HY-Motion 系 AI 模型 |
| **产物归属与非 ML 使用 (`§6(d)`)** | *“Tencent claims no rights in Outputs You generate.”*（但受 `§5(b)` 禁跨模型训练与 `§5(c)` 地域限制约束） | 允许（在合法地域与 MAU 内）直接用于 3D 场景预演、`fulgur`/`caelum` 动画渲染、推理期 FGPP 条件引导及 `MotionBench` / `SSAE` 评测对照 |
| **配套仓库与工具隔离** | 代码含 `fbxsdkpy==2020.1.post2`（Autodesk 专有 SDK）；内部演示用 MIT 样式 `dump_wooden` 二进制网格 | **`synapse` 主线拒绝引入 `fbxsdkpy`**，统一以纯 NumPy + `@aether//io` 导出 `.npz` / `ComposableHuman .glb` / `.bvh`；SSAE 指标算子遵循 `all-overview/architecture/open-source-license-standards.md` 红线 #3 **Clean-Room 自研重写** |

> [!CAUTION]
> **`NEG-HM01`（零蒸馏与地域合规红线）**：`FeatureStoreBuilder`、RL Rollout 构造器与 LoRA 清单校验器若检测到来源溯源标记 `provenance in {"hy_motion_1_0", "hy_motion_1_0_lite"}` 且目标模型族并非 `"hy_motion_derivative"` 时，必须立即抛出 `ContractValidationError(ExitCode 10)`。

---

## §3 `o6dp` 201 维数学契约与骨骼映射 (`Pure NumPy`)

严格遵循 `R-PY-01`，[`pyproject.toml`](../pyproject.toml) 核心依赖保持 `[numpy, pydantic]`。所有几何编解码、平滑与 IK 对齐均在 `synapse` 内以纯 NumPy 实现，已按 `HY-Motion-1.0/hymotion/pipeline/motion_diffusion.py` 与 `geometry.py` 实核以下精确字段：

### 3.1 `201` 维连续动作向量布局 (`o6dp`, Right-Handed Y-Up 米制)

| 切片索引 | 维度 | 物理含义 | 数学表示与实核陷阱防御 |
|---|---:|---|---|
| `[0:3]` | `3` | 全局骨盆根位移 `transl` | 单位**米**，右手系 Y-Up、`+Z` 前向、`+X` 角色左侧；与 `Mean.npy`/`Std.npy` (`shape (201,)`) 配对反标准化（`std < 1e-3` 置零） |
| `[3:9]` | `6` | 骨盆全局朝向 `root_rot6d` | Zhou 连续 6D 旋转，取 $3 \times 3$ 旋转矩阵的**前两行 `[R[0,:], R[1,:]]`**（`matrix_to_rotation_6d`）；解算时按行做 Gram-Schmidt 正交化并取叉积得第三行 `b3 = cross(b1, b2)`（**严禁误按列主序重构**） |
| `[9:135]` | `126` | `21` 个局部关节旋转 `body_rot6d` | `21 × 6`，顺序与 [`SMPL22_JOINT_NAMES`](../python/synapse/recon/motion_extract.py#L39-L87) (`joints 1..21`) **1:1 完全一致**（`L_Hip..R_Wrist`），父子拓扑与 `kintree.bin` (`[-1, 0, 0, 0, ...]`) 零偏差 |
| `[135:201]` | `66` | 骨盆局部 3D 关节位置 | `22 × 3` 辅助位置回归头；实核 `stats/Std.npy` 中索引 `[135, 136, 137] < 1e-3`（根关节相对自身为零）。解算规范动作以 `rot6d` 经前向运动学（FK）输出保骨长关节坐标 |

### 3.2 时域滤波、四元数序转换与零滑步落地

1. **四元数序强制转换（`WXYZ` ↔ `XYZW` 防呆）**：上游 `hymotion/utils/geometry.py::matrix_to_quaternion` 返回 **`(w, x, y, z)`**，而 [`MocapKinematics.joint_rotations_xyzw`](../python/synapse/recon/types.py#L147) 与 [`motion_fidelity.py`](../python/synapse/metrics/motion_fidelity.py) 强制要求 **`(x, y, z, w)`**。`synapse` 纯 NumPy 编解码器统一采用 **`XYZW`** 并完成连续性符号修正与高斯 Markley 四元数均值平滑（`sigma=1.0`）及 SavGol 根轨迹平滑（`window=11, poly=5`）。
2. **地面接触对齐与零滑步 IK 闭环**：
   - `HY-Motion` 以 `dump_wooden` 最低顶点 `min_y` 贴地（消除了木偶rest盆骨原点 `y = 0` 下足底在 `-1.161 m` 的偏移）；
   - 导入 `synapse` 后必须调用 [`solve_zero_slip_ik_with_rotations`](../python/synapse/recon/kinematics.py) 执行 Heel-Ball-Toe 双相接触检测与 Two-Bone 腿部 IK，满足门禁 `foot_sliding_cm <= 0.5 cm` 与 `max_bone_length_drift_mm <= 0.02 mm`。
3. **帧率与时长契约**：标准输出为 `30 fps`（`output_mesh_fps=30`, 最大单段 `360 frames = 12.0 s`, 最短 `20 frames ≈ 0.67 s`）；若超出 12 s 需基于终止姿态锚定做段间连续拼接（规划在后续扩展验证，不在此 PR 强制）。

---

## §4 推理侧车、模型档位与失败封闭 (`NEG-HM02`)

| Model ID | 参数量 | 文本编码与条件维度 | 实测最低显存 (`min_vram_gb`) | 推荐运行节点 |
|---|---:|---|---|---|
| `hy_motion_1_0` | `1.0B` | `Qwen3-8B` (`ctxt 4096D`) + `CLIP-L` (`vtxt 768D`), Euler Flow ODE 50 步 | `26.0 GB` | `foundary` A100 40/80GB |
| `hy_motion_1_0_lite` | `0.46B` | `Qwen3-8B` (`ctxt 4096D`) + `CLIP-L` (`vtxt 768D`), Euler Flow ODE 50 步 | `24.0 GB`（或开启 offload/禁用 LLM 改写降至 `< 16 GB`） | Colab L4 (24GB) / A100 |

- **`dervgen_serving` 无状态适配**：新增 `HYMotion1Adapter`，受控于 `VRAMBudgetManager` LRU；支持 `USE_HF_MODELS=0` 纯离线本地权重（`HY-Motion-1.0` / `Qwen3-8B` / `clip-vit-large-patch14`）及 `disable_prompt_engineering=True`（跳过外部 `Text2MotionPrompter` vLLM 调用）。
- **Fail-Closed (`NEG-HM02`)**：未配置权重/显存不足/无可用 CUDA 时，`strict` 与生产路径必须明确抛出 `BackendUnavailableError(ExitCode 30)`，严禁返回正弦噪声或空骨骼占位帧；仅 `--mock` / 单测路径允许注入确定性合成 `o6dp` 夹具。

---

## §5 `SSAE` 语义对齐评测与 `MotionBench` 对接

1. **Clean-Room `SSAE` 语义对齐指标 (`synapse.metrics.motion_ssae`)**：
   - 参考 `HY-Motion` SSAE 思路将动作提示词拆解为原子化 `Yes/No` 检查项（覆盖 `daily` / `fitness` / `game` / `locomotion` / `social` / `sports` 六大动作类，兼顾左右侧性 `left/right`、顺序与步态方向）；
   - 基于 [`fulgur` / `caelum`](../scripts/render_motion_demo.py) 本地离屏渲染 MP4 直接送入现有 `ProviderRouter` 闭源视觉模型（如 `gemini-4-hydrogen` / `gemini-4-pro`），**消除原脚本对 GCS (`gs://`) 上传的强绑定**；缺失视觉 API 凭证时 Fail-Closed (`ExitCode 30`)。
2. **`MotionBench-v1.1` 双端交叉闭环与 `FlowHMR` 预研路线**：
   - 将文本提示生成的物理自洽 `SMPL22` 动画在 `fulgur` 渲染为合成视频后送入 `MotionBench`（`gvhmr` / `wham_comm` 等 V2M 模型反向重建），以**结构语义得分 + 物理滑步 + 闭环自洽误差**协同评测；
   - 预留腾讯生态后续工作 [`FlowHMR`](https://github.com/flowhmr/flowhmr)（基于 `HY-Motion-1.0` 先验的 12GB+ 单卡 Video2Motion）的基准对比槽位，共用同一 `o6dp <-> MocapKinematics` 编解码底座。

---

## §6 量化验收门禁与防作弊红线 (`G-HM01 ~ G-HM05` & `NEG-HM01 ~ NEG-HM04`)

### 6.1 正向验收门禁

| Gate ID | 验证项 | 通过标准 |
|---|---|---|
| **`G-HM01`** | `o6dp` 201 维纯 NumPy 编解码等价性 | `encode -> decode` 往返与官方 `HY-Motion` `rotation_6d_to_matrix` / FK / `Mean+Std` 数值最大误差 `<= 1e-5`（`WXYZ`↔`XYZW` 零反相） |
| **`G-HM02`** | 零滑步与骨骼不变性 | 经 `kinematics.py` Two-Bone IK 落地后 `foot_sliding_cm <= 0.5 cm`、`max_bone_length_drift_mm <= 0.02 mm`、首帧贴地 `min_y == 0 ± 1e-3 m` |
| **`G-HM03`** | `ComposableHuman` `.glb` 导出与融合 | 无 `fbxsdkpy` 依赖成功导出合法 `.glb` 骨骼动画（`22/52/65` 骨完整且可与 `GNM Head` `ARKit52` 并存，无骨骼穿插） |
| **`G-HM04`** | Clean-Room `SSAE` 与 `MotionBench` 集成 | 结构化 `Yes/No` 语义对齐解析器与 `daily..sports` 测试全绿；`MotionBench` 报告正确展示 `SSAE` 分数并在缺失时标 `N/A`（禁伪造 `85.0`） |
| **`G-HM05`** | 全仓静态与 DAG 门禁 | `ruff`、`mypy --strict`、`tools/import_dag_guard.py --check`、`tools/wire_guard.py --check`、`scripts/check_doc_links.py` 全部 0 错误 |

### 6.2 负向防作弊红线 (`NEG-HM01 ~ NEG-HM04`)

- **`NEG-HM01`（地域/MAU 与反蒸馏防火墙）**：`commercial_only=True`、`territory in {"EU", "UK", "GB", "KR"}` 或训练器传入 `hy_motion_*` 溯源样本时，必须在构造与路由期抛出 `ContractValidationError(ExitCode 10)`。
- **`NEG-HM02`（无权重 Fail-Closed）**：GPU 侧车与 CLI 在缺少本地/HF 模型权重或无可用 GPU 时必须退码 `30`，严禁静默输出全零姿势或正弦波假动作。
- **`NEG-HM03`（核心包零 Torch 膨胀与无网单测）**：`import synapse` 与纯 CPU 单测严禁触发 `import torch`、HuggingFace 网络拉取或 `fbxsdkpy` 导入。
- **`NEG-HM04`（禁用非商用 SMPL `.pkl` 硬依赖）**：默认皮肤可视化与骨骼定义基于纯 NumPy `SMPL22` / `ComposableHuman` 或 MIT-style `dump_wooden` 二进制模板，不得把 `SMPL-NC` `.pkl` 列为强前置依赖。

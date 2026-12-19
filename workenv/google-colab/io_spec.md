---
type: Standard
title: "Synapse Google Colab 各环节输入与输出规范字典 (I/O Specification)"
description: "Google Colab GPU 节点执行 Synapse 微调、推理与 E1–E7 全部实验阶段的数据线格式、张量维度、断点续跑状态与全量退出状态码（0/10/20/30/40/42/43/50/60/61/62）字典。"
tags: [synapse, colab, io_spec, standard]
status: active
last_revised: "2026-12-10"
stale_after: 2027-11-19T00:00:00Z
---
# Synapse Google Colab 各环节输入与输出规范字典 (I/O Specification)

> 本文档详细定义在 Google Colab GPU 节点上执行 Synapse 算法微调、推理与实验阶段（**E1–E7**）的数据线格式、张量维度、元数据 Schema、检查点结构及异常退出码契约。

---

## 一、通用契约与坐标系基准 (SSOT)

| 物理量 / 通道 | 规范要求 | 校验断言 |
| :--- | :--- | :--- |
| **空间分辨率** | 标准评测分辨率 $832 \times 480$（16:9，必须为 16 的整数倍） | `H % 16 == 0 and W % 16 == 0` |
| **时序帧率** | 默认 24.0 fps，因果窗口步长 $W=97$ 帧（约 4 秒） | `fps == 24.0` |
| **相机矩阵主序** | **列主序（Column-Major）**，且 $\det(\mathbf{R}) = +1$（右手系无镜像） | `abs(det(world_from_camera[:3, :3]) - 1.0) < 1e-4` |
| **线性深度** | 绝对米制正值 $z \in (0, +\infty)$，非投影空间深度 | `np.all(linear_depth > 0.0)` |
| **世界空间法线** | 单位模长向量 $\|\mathbf{n}\| = 1.0$，空背景默认填 `(0, 0, 1)`（与 `synapse.fgpp.schema` 及 `WIRE_CONTRACTS.md` 对齐） | `abs(norm(n) - 1.0) < 1e-3` (前景像素) |
| **实体 ID** | `Cryptomatte.ID` 必须为原生无符号 32 位整型（`UINT32`），**严禁双线性插值** | `dtype == np.uint32` |

---

## 二、各环节详细输入与输出定义

### 1. 数据准备与打包环节 (`scripts/prepare_datasets.py`)

#### 输入 (Inputs)
- `fulgur` 二进制：`bazel-bin/course/102-pbr-direct`（Linux / Vulkan 无头渲染）
- `caelum-core` 渲染资产：`cornell_spheres_17f`（离线路径追踪真值对）
- 命令行参数：`--fulgur-repo <path>`, `--output-root <path>` (alias `--output-dir`), `--manifest-out <path>`, `--bundle-out <path>`

#### 输出 (Outputs)
- **Track-B 实时序列**：`${SYNAPSE_DATASET_ROOT}/track_b_fulgur/course_102_pbr_17f/`
  - `frame_000000.exr` .. `frame_000016.exr`：15 标量通道 OpenEXR (`34 B/px`, HALF/UINT32)
  - `metadata.json`：符合 `fgpp.v1.0` Schema，包含相机外参/内参、近远裁切面、渲染轨迹标签
- **Track-B 97 帧长时序序列**：`${SYNAPSE_DATASET_ROOT}/track_b_fulgur/course_102_pbr_97f/`
  - 包含 0..63 帧平滑运镜、第 64 帧切镜突变点，以及 t=0, 48, 96 处的物理重锚定关键帧
- **Track-A 离线真值对**：`${SYNAPSE_DATASET_ROOT}/track_a_caelum/cornell_spheres_17f/`
  - `frame_XXXXXX.exr` (15 通道 FGPP) + `beauty_XXXXXX.exr` (离线路径追踪 Ground Truth)
- **校验清单**：`data/manifests/golden_dataset_manifest.json`（各文件 SHA256 与字节大小）
- **Colab 独立数据包**：`synapse_colab_bundle_v1.tar.gz`（解压即用，大小约 300–450 MB）

---

### 2. E1 阶段：7 通道空间条件控制与消融 (`WanAdapter`)

#### 输入 (Inputs)
- `seq`: `FGPPSequence`（包含 $T$ 帧 15 通道 OpenEXR 与相机元数据）
- `cfg`: `VideoGenerationConfig(width=832, height=480, num_frames=T, fps=24.0)`

#### 输出 (Outputs)
- `payload`: `PreparedConditionPayload`
  - `control_tensor`: 形状为 **`[7, T, H, W]`** 的 `float32` 张量：
    - `ch 0`: 对数归一化线性深度 $d_{\log} \in [0.0, 1.0]$（源自 `CameraLinearDepth.Z`）
    - `ch 1..3`: 相机空间单位法线 $(n_x, n_y, n_z) \in [-1.0, 1.0]$（由 `WorldNormal.XYZ` 经当前帧 `view_matrix[:3, :3]` 旋转得到，背景无几何区为 `[0, 0, 1]`）
    - `ch 4..6`: ACEScg 软拐点逆色调映射直接光照 $L_{\text{dir}} \in [0.0, 1.0]$（源自 `DirectRadiance.RGB` 经 `soft_knee_inverse_tonemap` 归一化）
  - `camera_embedding`: Plücker 光线几何嵌入张量 `[6, T, H, W]`（**设计规划字段，当前 `PreparedConditionPayload` 未实现**）
  - `text_prompt`: 结构化提示词（可选）
- **消融子档输出**：
  - `E1-A_rgb_only`: 仅 RGB，控制通道全 0（L2 范数 = 0）
  - `E1-B_rgb_depth`: 激活通道 `[0]`
  - `E1-C_rgb_depth_normal`: 激活通道 `[0, 1, 2, 3]`
  - `E1-D_full_7ch`: 全通道激活 `[0, 1, 2, 3, 4, 5, 6]`

---

### 3. E2 阶段：ACEScg 内蕴风格提取与 16px 手术刀合成 (`synapse.style` & `synapse.composite`)

#### 输入 (Inputs)
- 原始场景 sRGB 帧张量：`[T, H, W, 3]` (`uint8`)
- 配对 `FGPPSequence`（提供直接光照、反照率及 `Cryptomatte.ID`）
- 瑕疵精修补丁图像：`patch_rgb` `[H, W, 3]` (`float32`, [0, 1])

#### 输出 (Outputs)
- **风格配置文件**：`StyleProfile` 字典（符合 `style_profile.v2.1.0` Schema，`ambient_ratio=0.2`）
  - `schema_version`: `"style_profile.v2.1.0"`
  - `shading_config`: `key_light_direction`, `key_light_color`, `ambient_ratio`
  - `post_process_config`: `color_temp_kelvin`, `tint`, `exposure_ev`, `contrast`, `saturation`, `vignette_strength`
- **手术刀掩码**：`alpha_mask` `[H, W]` (`float32`, [0.0, 1.0])
  - 膨胀核 $r_{\text{base}} = 6\text{ px}$，羽化边缘 $w_{\text{feather}} = 4.0\text{ px}$
- **色彩对齐补丁**：`matched_patch`（经 16px 边界环 CIE LAB 均值/方差仿射修正）
- **最终合成帧**：`blended_rgb` `[H, W, 3]` (`float32`, [0.0, 1.0])
  - 4 层拉普拉斯金字塔跨频段保锐融合，边界接缝色差 $\Delta E_{00} < 1.5$

---

### 4. E3 阶段：97 帧长时序因果滑窗与切镜重锚定 (`synapse.adapters.scheduler`)

> **说明**：E3 支持在 `ubuntu24`（通过 `scripts/run_cpu_verification.py`）以及 Google Colab（通过 `scripts/colab_runner.py --exp all` 或 `--exp e3`）上执行 97 帧滑窗调度与切镜重锚定验证。

#### 输入 (Inputs)
- 97 帧长时序序列：`course_102_pbr_97f`（$T=97$ 或扩展至 $T=161$）
- 调度规划器配置：`CausalWindowPlan(window_frames=97, stride_frames=64, overlap_frames=33)`

#### 输出 (Outputs)
- **因果窗口切片列表**：`list[WindowSchedule]`
  - `Window 0`: `frames [0..97)`
  - `Window 1`: `frames [64..161)`（携带前序 3 帧 `[61..63]` 作为 3D VAE 潜空间因果热启动前缀）
- **潜空间重叠融合张量**：`fused_latents` `[9, 16, H/8, W/8]`
  - 在重叠潜步 $\tau_{\text{overlap}}=9$ 上使用保方差 Sigmoid 加权融合，潜变量能量衰减 $< 0.5\%$
- **切镜重锚定事件列表**：`list[ReanchorRequest]`
  - 当不连续指标 $\kappa(t) > 0.65$ 时自动触发，重置时序累积并在切镜点强行插入物理关键帧

---

### 5. E4 阶段：WebDataset 特征分片与 Multi-LoRA 训练 (`synapse.training` & `synapse.adapters.lora`)

#### 输入 (Inputs)
- 预编码潜变量生成器：`LinearProjectionEncoder` (16 通道) + `LinearProjectionTextEncoder`
- 多实体分割序列：包含物体 `Cryptomatte.ID` 的 FGPP 序列
- 训练超参数：`lora_rank=16/32`, `lr=1e-4`, `batch_size=1`, `max_steps=500`

#### 输出 (Outputs)
- **WebDataset 潜变量分片**：`shard_000000.tar`
  - 每个样本包含：`__key__.json` (元数据与 5 段式 Caption), `__key__.latent.npy` (`[16, 25, 60, 104]`), `__key__.control.npy` (`[7, 97, 480, 832]`)
- **LoRA 权重文件**：`adapter_model.safetensors`
  - 仅包含注意力投影权重增量，如 `lora_A` 与 `lora_B`
- **安全清单**：`manifest.json` 符合 `synapse.lora.v1.0` Schema：
  - 强制包含权重文件的 SHA256 校验和、基础模型兼容标识与模块白名单
- **空域多实体门控评估**：
  - 实体间注意力掩码非正交泄露率断言：$\text{leakage} < 3.0\%$

---

### 6. E5 阶段：50 个场景评测基准 (`Synapse-Bench`)

> **说明**：E5 同时支持在 `ubuntu24`（`scripts/run_cpu_verification.py`）与 Colab GPU（`scripts/colab_runner.py --exp e5` / `--exp all`）上运行；`--mode real-gpu` 启用 `strict_neural_features=True`（真 DINOv2 / LPIPS VGG / R3D-18，零代理回退）。

#### 输入 (Inputs)
- 场景定义：`python/synapse/bench/scenarios/*.json`（T1–T5 共 50 个标准场景）
- 角色白模代理：顶点数 $\ge 1500$ 且具备铰接四肢的 Humanoid-53 Mesh

#### 输出 (Outputs)
- **渲染真值与评测报告 JSON**：`synapse_bench_results.json`（覆盖 Tier 1–5，含 PSNR、SSIM、CIEDE2000、DINOv2、LPIPS、时序重投影漂移误差 $\text{E}_{\text{warp}}$）
- **HTML 综合诊断报告**：零 CDN 离线可视化卡片

---

### 7. E6 阶段：真实多视角视频逆向 3D 数字孪生与 3DGS (`SYN-RFC-0060`)

#### 输入 (Inputs)
- `--video` 真实多视角/环绕视频（`.mp4`）与 FGPP 相机轨迹
- 原生 `@aether//geo` 扩展（`--mode real-gpu` 下缺失则 Fail-Closed Exit `30`）

#### 输出 (Outputs)
- `canonical_mesh.glb` / `character_asset.usda`（经 Tier-0 几何硬门禁与 L1 自愈修线）
- `compressed.s3dgs`（球谐/Smallest-Three 3DGS 压缩资产）与双轨 Chamfer / 流形校验报告 JSON

---

### 8. E7 阶段：Flow-GRPO 在线探索与物理 Oracle 闭环 (`SYN-RFC-0070`)

#### 输入 (Inputs)
- 5D Wan DiT 主干权重（`--mode real-gpu` 禁 mock backbone）与 4 层词典序复合奖励器 (`CompositeRewardModel`)
- `Humanoid-53` 骨骼动作与物理仿真器（`AnalyticalPhysicsEvaluator` / `[physics]` MuJoCo）

#### 输出 (Outputs)
- `flow_grpo_report.json`：记录 Rollout 组有效样本数（全空/零方差退 `61`）、`RewardHackingDetector` 告警（违例退 `60`）、物理求解器收敛状态（发散退 `62`）与单调晋级裁决
- `adapter_model.safetensors` + `manifest.json`（`synapse.lora.v1.0`）

---

## 三、Google Drive 断点续跑状态持久化契约

在 Colab 运行时中，实验进度定期持久化至 Google Drive（`colab_experiment_state.json`）：

```json
{
  "gpu_profile": {
    "cuda_available": true,
    "device_name": "NVIDIA A100-SXM4-40GB",
    "vram_gb": 40.0,
    "recommended_wan_model": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    "enable_model_cpu_offload": false,
    "dtype": "bfloat16",
    "lora_rank": 32
  },
  "completed": {
    "e1": {
      "status": "PASS",
      "track_b_tensor_shape": [7, 17, 480, 832],
      "depth_channel_range": [0.0, 1.0],
      "elapsed_sec": 4.12
    },
    "e2": {
      "status": "PASS",
      "style_profile_version": "2.1.0",
      "mask_foreground_ratio": 0.28,
      "mean_abs_diff_after": 0.012,
      "elapsed_sec": 3.85
    },
    "e4": {
      "status": "PASS",
      "latent_shard_keys": 1,
      "lora_attention_leakage_ratio": 0.015,
      "elapsed_sec": 5.43
    }
  }
}
```

---

## 四、CLI 确定性退出状态码字典

当通过 CLI 或脚本执行时，进程严格遵守以下退出状态码：

| 状态码 | 异常类名 | 触发条件 | `agent_fix_hint` 举例 |
| :---: | :--- | :--- | :--- |
| **0** | `Success` | 实验或推理正常结束，断言全绿 | 无 |
| **10** | `ContractValidationError` | FGPP 通道名不匹配、矩阵行列式 $\neq +1$、非 16 整数倍分辨率 | 检查 OpenEXR 通道是否遗漏或相机外参行列式是否为负 |
| **20** | `AssetNotFoundError` | `synapse_colab_bundle_v1.tar.gz` 缺失或 SHA256 校验和失效 | 重新在 `ubuntu24` 运行 `prepare_datasets.py` 导出数据包 |
| **30** | `BackendUnavailableError` | CUDA OOM 显存耗尽或 Diffusers 后端加载超时 | 启用 `--enable_model_cpu_offload`，或将模型从 14B 降级至 1.3B |
| **40** | `CircuitBreakerError` / `QualityGateError` | 白模顶点数 $<1500$、合成色差 $>3.0$ 或精修超时 15 分钟 | 触发工程熔断降级，回退至上一版稳定几何资产 |
| **42** | `AntiDistillationError` | 防蒸馏红线触发（NB3 传入 `training_allowed=True`，或同级 `.meta.json` 侧车声明 `training_allowed=False` / `gemini-nano-banana-3`） | 剔除受保护合成样本或改用已授权开源/自采素材入库 |
| **43** | `UnanchoredMovingCameraEditError` | 运动镜头请求无 3D 逆投射的逐帧 2D `hard_mask_recomposite_2d` 修图，或缺失有效 16 浮点 `camera_view_proj` 矩阵 | 切换为 `camera_reproject_decal_3d` / `uv_bake_patch_3d` 并提供有效相机投影矩阵 |
| **50** | `NotImplementedStageError` | 命令、阶段或后端特性尚未实现（严禁桩代码以 0 静默退出） | 检查特性路线图或切换为已支持的后端与参数 |
| **60** | `RewardHackingError` | `RewardHackingDetector` 检出 Goodhart/NaN/退化或连续违例熔断 | 启用 R5 增权 L0+L2，检查奖励曲线与 KL 散度 |
| **61** | `EmptyAdvantageGroupError` | `Flow-GRPO` Rollout 组全空或全零方差退化组无法更新 | 扩大采样多样度、`group_size` 或检查硬门禁 |
| **62** | `PhysicsSolverError` | 物理仿真器（Y-Up ZMP / MuJoCo）发散或步长超限 | 缩小仿真步长 `dt` 或检查骨骼初始姿态穿模 |

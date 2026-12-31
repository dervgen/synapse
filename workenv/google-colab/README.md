---
type: Guide
title: "Synapse Google Colab 实验与微调运行环境指南 (SSOT V2.0)"
description: "Google Colab T4/L4/A100 云端节点运行 Synapse 全量单测、Wan 2.1 推理、ACEScg/SAM2 风格合成、97f/201f 因果滑窗调度、LoRA/WebDataset 微调、Synapse-Bench GPU 套件、原生 3D 数字孪生与 Flow-GRPO 在线闭环（E1–E7）的操作指南。"
tags: [synapse, colab, testing, experiments]
status: active
last_revised: "2026-12-28"
stale_after: 2027-11-19T00:00:00Z
---
# Synapse Google Colab 实验与微调运行环境指南 (SSOT V2.0)

> 本目录（`workenv/google-colab/`）为 **Synapse Layer 2.5** 算法在 Google Colab GPU 算力节点（T4 / L4 / A100）与 High-RAM CPU 上进行全量自动化测试（334+ 个测试文件 / 3,200+ 项单测）、视频生成适配器推理、长时序滑窗调度、ACEScg 风格合成与 LoRA/RL 微调实验的完整环境规范与自动化部署套件。遵循 DervGen 全生态统一规范（详见 [synapse-colab-testing](../../.agents/skills/synapse-colab-testing/SKILL.md) 与 [google-colab-environment](../../.agents/skills/google-colab-environment/SKILL.md)）。

---

## 🌟 核心原则与四大铁律 (Always-On Rules)

1. **恰当选型，精准用量 (Right Runtime, Right Job)**：
   - 单元测试回归（`pytest tests/`）：推荐 **T4 GPU**（16GB，低成本且激活真实 CUDA 检测分支）或常驻标准 CPU 节点。
   - C++ 原生扩展编译（`@aether//python:aether_geo`、`@aether//python:aether_metrics`）：推荐 **High-RAM CPU**（51GB RAM，防 OOM）。
   - 轻量推理与 3D 反演：推荐 **L4 GPU**（24GB，Wan 2.1 1.3B 全显存驻留）。
   - 旗舰底模推理与全量微调：推荐 **A100 GPU**（40GB/80GB，Wan 2.1 14B 全显存常驻）。
2. **主动释放，杜绝浪费 (Stop The Meter!)**：
   - Colab 算力单元按实例开机时长实时扣费。**任务完成或异常退出后，必须立即主动销毁实例以停止计费**（执行 `runtime.unassign()`），严禁机器闲置空挂。
3. **根目录零污染 (Zero Clutter in MyDrive)**：
   - Google Drive 根目录唯一允许入口为 `/content/drive/MyDrive/dervgen/`。**严禁在 MyDrive 根目录下散落任何临时文件或独立目录**。
4. **计算与存储严格分离 (Compute vs Storage)**：
   - 代码克隆、临时缓存与虚拟环境全部置于本地 NVMe 磁盘（`/content/` 或 `/tmp/`）；Google Drive 仅用于只读数据集加载与最终产物（`job.json`, `README.md`, checkpoints）持久化。

---

## 1. 整体架构与协同拓扑

Synapse 采用 **「本地/云端编译打包 (`ubuntu24`) $\to$ Colab GPU 运算 $\to$ Google Drive 持久化回写」** 的高效协同模式：

```mermaid
flowchart LR
    subgraph S1["Ubuntu 24 云端主力机 (CPU/CI)"]
        direction TB
        Fulgur["fulgur Vulkan C++<br/>(//course:102-pbr-direct)"] --> Pack["scripts/prepare_datasets.py"]
        Caelum["caelum-core 离线光追<br/>(cornell_spheres_17f)"] --> Pack
        Pack --> Tar["synapse_colab_bundle_v1.tar.gz<br/>(~300-450 MB)"]
        Pack --> Verify["scripts/run_cpu_verification.py<br/>(E1-E7 无卡基线报告)"]
    end

    subgraph S2["Google Drive (持久化存取)"]
        GD_Tar["synapse_colab_bundle_v1.tar.gz"]
        GD_State["colab_experiment_state.json<br/>(断点续跑状态)"]
        GD_Weights["LoRA 权重 (.safetensors)<br/>+ manifest.json"]
    end

    subgraph S3["Google Colab GPU 节点 (T4 / L4 / A100)"]
        direction TB
        Setup["Ubuntu24 /content/venv312 预构建包 + uv sync --frozen"] --> Detect["colab_runner.py --check-env<br/>(显存探测/模型选型)"]
        Detect --> Run["colab_runner.py --mode real-gpu --exp all"]
        Run --> E1["E1: Wan 2.1 A/B/C/D 四档 7 通道消融"]
        Run --> E2["E2: ACEScg 风格锁 + 真 SAM2 16px 手术刀合成"]
        Run --> E3["E3: 97f/201f 因果滑窗与切镜重锚定"]
        Run --> E4["E4: 真 Wan DiT + PR-M88-07 分片 >=10 步 LoRA"]
        Run --> E5["E5: Synapse-Bench GPU 套件 (strict_neural_features)"]
        Run --> E6["E6: 真实多视角视频 + @aether//geo 3DGS 孪生"]
        Run --> E7["E7: 真 5D Wan DiT + 物理 Oracle Flow-GRPO"]
    end

    Tar -.上传.-> GD_Tar
    GD_Tar --> Setup
    Run --> GD_State
    Run --> GD_Weights
```

---

## 2. 所需模型清单 (Models)

详细模型配置见 [`models.json`](models.json)（`v2.0.0`，按 `commercial` 与 `track_r_non_commercial` 双轨登记 `26` 项核心推理与特征权重：涵盖 `Wan2.1-T2V-1.3B/14B`、`Wan2.2-TI2V-5B/T2V-A14B`、`LingBot-World`、`UMT5-XXL`、`SAM 2.1 Hiera-Large`、`Google GNM Head v3.0`、`DINOv2 Base ViT-B/14`、`MediaPipe FaceLandmarker v2`、`TRELLIS.2-4B`、`Direct3D-V3`、`NVIDIA Kimodo`、`AllTracker`、`Qwen4-35B-A3B-FP8`、`Qwen3-VL-8B/30B-A3B`、`DeepSeek-V4.1-Flash-1017`、`Z-Image-Turbo`、`FLUX.1-schnell`、`BiRefNet-v2` 及 `Track-R` 隔离项 `HY-Motion-1.0` / `MiniMax-M3.1-Flash` / `MiniMax-H3` / `MiniMax-H3-Image`；跨仓升级与 Drive 同步规划见 [`../../docs/plan-pipeline-model-refresh-and-gdrive-sync.md`](../../docs/plan-pipeline-model-refresh-and-gdrive-sync.md)）。根据 Colab 实例分配的 GPU 显存，脚本自动采用分档策略：

| 角色 | 模型名称 | HuggingFace 仓库 | 权重大小 | 推荐 GPU 实例 | 精度与 Offload 策略 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **轻量视频底模** | Wan2.1-T2V-1.3B | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | 3.2 GB | Colab T4 (16 GB) / L4 (24 GB) | `float16` / `bfloat16`，T4 默认开启 CPU Offload |
| **旗舰视频底模** | Wan2.1-T2V-14B | `Wan-AI/Wan2.1-T2V-14B-Diffusers` | 28.0 GB | Colab A100 (40 GB / 80 GB) | `bfloat16`，VRAM $\ge 35\text{ GB}$ 全显存常驻 |
| **3D 潜变量 VAE** | Wan2.1 Causal VAE | 包含于上述底模 `vae/` 子目录 | 0.8 GB | 通用 | 16 通道因果时空压缩 ($1/4$ 时间, $1/8$ 空间) |
| **文本编码器** | UMT5-XXL | `google/umt5-xxl` | 11.0 GB | L4 / A100 | 用于 5 段式结构化 Caption 向量化 |
| **2D 分割精修** | SAM 2.1 Hiera-Large | `facebook/sam2.1-hiera-large` | 0.9 GB | T4 / L4 / A100 | 用于与 Cryptomatte.ID 结合的手术刀掩码生成 |

---

## 3. 所需数据规范 (Datasets)

Colab 环境无需编译 C++ 引擎，直接加载标准化 **FGPP v1.0 黄金数据集**（打包于 `synapse_colab_bundle_v1.tar.gz`）：

1. **Track-B Fulgur 实时光栅导出**：
   - `track_b_fulgur/course_102_pbr_17f`：17 帧，分辨率 $832 \times 480$，含直接光照辐射、反照率、线性深度、世界法线、运动向量及非零 `Cryptomatte.ID`。
   - `track_b_fulgur/course_102_pbr_97f`：97 帧长时序序列，含 $0..63$ 帧平滑相机运镜、第 64 帧切镜突变点，以及 $t=0, 48, 96$ 物理锚点。
2. **Track-A Caelum 离线光追导出**：
   - `track_a_caelum/cornell_spheres_17f`：17 帧，包含 15 通道 FGPP OpenEXR 与配对的离线路径追踪 Ground Truth（`beauty_XXXXXX.exr`）。
3. **元数据与完整性清单**：
   - `metadata.json`：符合 `fgpp.v1.0` Schema，相机矩阵强制为**列主序**且行列式为 $+1.0$。
   - `golden_dataset_manifest.json`：全文件 SHA256 校验和。
4. **RFC 0063 行业权威基准评测数据集 (Benchmarks)**：
   - 详细清单见 [`benchmarks.json`](benchmarks.json)，涵盖 Google Scanned Objects (GSO)、Objaverse-LVIS、VBench 16 维 Prompts 与 Mixamo 骨骼动力学资产；
   - 包含 Starter (~250 MB)、Standard (~2.5 GB) 与 Full (~35 GB) 三级分档，可通过 `python3 scripts/prepare_benchmark_assets.py --tier starter` 一键自动装配。

---

## 4. 所需系统二进制与 Python 依赖环境 (Binaries & Environment)

Colab 容器基于 Ubuntu 22.04 LTS，需安装底层图像与多媒体 C/C++ 共享库：

### 核心系统二进制
- `libopenexr-dev` & `openexr`：C++ OpenEXR 库，支撑多通道 HALF/UINT32 图像解析；
- `libgl1-mesa-glx` & `libglib2.0-0`：Headless OpenCV 运行依赖；
- `ffmpeg`：视频编码与帧序列转换；
- `tar` & `gzip`：数据包解压。

### Python 核心依赖 Extra
安装 Synapse 官方完整支持套件 `uv sync --extra image --extra metrics --extra gpu --extra mesh`（或 `pip install -e ".[image,metrics,gpu,mesh]"`）：
- **核心计算**：`numpy>=1.26.0`, `pydantic>=2.0.0`, `pyyaml>=6.0`
- **图像与 EXR**：`openexr>=3.2.0`, `opencv-python-headless>=4.8.0`, `pillow>=10.0.0`
- **模型与推理**：`torch>=2.1.0`, `diffusers>=0.30.0`, `accelerate>=0.33.0`, `safetensors>=0.4.0`
- **几何与评测指标**：`scipy>=1.11.0`, `trimesh>=4.0.0`（分片打包采用 Python 标准库 `tarfile` + `synapse.training` 原生实现，无需外部 `webdataset`/`scikit-image`）

---

## 5. 一键部署与执行步骤

### 数据包上传方式

在执行实验前，需将 `ubuntu24` 打包的 `synapse_colab_bundle_v1.tar.gz` 传入 Colab 环境：

1. **Google Drive 上传（推荐）**：通过浏览器将数据包上传至 Google Drive 的 `/dervgen/work/{user}/synapse/{date}/input` 目录 (SSOT V2.0)，Notebook 会自动从 Drive 拷贝至本地 `/content/`。
2. **直接上传至 Colab**：在 Notebook 中使用 `from google.colab import files; files.upload()` 或左侧文件面板拖拽上传。
3. **共享链接下载**：若数据包在共享存储上，可使用 `!gdown <shared-link>` 或 `!wget <url>` 直接下载至 `/content/`。

### 方式 A：在 Google Colab Notebook 中一键运行（推荐）

直接在 Colab 中打开 [`synapse_colab_workflow.ipynb`](synapse_colab_workflow.ipynb)，依次执行单元格：
1. **挂载 Google Drive 与安全凭据**：连接个人云端硬盘 `/content/drive/MyDrive/dervgen/` (SSOT V2.0)，从 Secrets 读取 `GITHUB_TOKEN` / `HF_TOKEN`。
2. **初始化环境**：按 [synapse-colab-testing](../../.agents/skills/synapse-colab-testing/SKILL.md) 解压 `ubuntu24` 打包的 `/content/venv312` 扩展与锁定轮子包（或执行 `!uv sync --frozen --extra image --extra metrics --extra gpu --extra mesh`；历史 `setup_colab.sh` 已退役）。
3. **启动看门狗与硬件自检**：启动 `start_timeout_watchdog(max_hours=1.5)` 并执行 `python scripts/colab_runner.py --check-env`。
4. **运行全量单测套件**：执行 `!pytest tests/ -v --durations=10`（334+ 个测试文件全量回归）。
5. **挂载数据并执行闭环实验**：运行 `python scripts/colab_runner.py --exp all --mode auto`。
6. **主动释放实例**：执行 `runtime.unassign()` 停止算力计费。

### 方式 B：终端 / 脚本命令行运行

```bash
# 1. 激活 Ubuntu24 预构建 /content/venv312 或运行 uv 锁定安装（setup_colab.sh 已退役）
uv sync --frozen --extra image --extra metrics --extra gpu --extra mesh

# 2. 检查 GPU / VRAM Profile
python scripts/colab_runner.py --check-env

# 3. 运行全量单测回归 (334+ 个测试文件)
pytest tests/ -v --durations=10

# 4. 指定 Google Drive 目录以严格 real-gpu 模式运行全部 7 组实验 (E1-E7 断点续跑)
python scripts/colab_runner.py \
  --bundle /content/synapse_colab_bundle_v1.tar.gz \
  --dataset-dir /content/datasets/synapse \
  --wan-model-path /content/models/wan21 \
  --video /content/datasets/orbit_real.mp4 \
  --job-dir /content/drive/MyDrive/dervgen/work/${COLAB_USER:-agent}/synapse/$(date +%F)/exp01-real-gpu-e1-e7 \
  --mode real-gpu \
  --exp all \
  --auto-release

# 5. GPU 黄金 FGPP 真实权重冒烟检查 (--fgpp-dir + --strict-real)
python scripts/run_gpu_smoke.py \
  --wan-model-path /content/models/wan21 \
  --fgpp-dir /content/datasets/synapse/track_b_fulgur/course_102_pbr_17f \
  --strict-real \
  --json \
  --auto-release

# 6. 强制停机检查点 (Stop The Meter!)：无论任务成功或异常退出，务必主动销毁实例停止计费
python3 -c "from google.colab import runtime; runtime.unassign()"
# 或在主控端通过 google-colab-cli 停机并核验实例数归零：
# colab stop && colab status
```

> **说明**：`--exp all` 依次全量执行 **E1–E7** 全部 7 组实验，并在每个阶段完成后向 Google Drive 实时原子写入 Checkpoint。
> - **`--mode real-gpu` 严格 Fail-Closed 语义（`PR-M91-02`）**：
>   - **零 Mock 回退门禁**：最终报告 JSON 强制包含机器可审计字段 `"mock_fallbacks_used": []`；若任何阶段发生 mock 回退导致列表非空，终审门禁严格退出 **`40`**（`QUALITY_GATE_OR_TIMEOUT_BREACH`）；
>   - **缺算力/权重/依赖硬拦截**：缺失 CUDA、缺失本地 `Wan2.1` / `SAM2` 权重、缺失原生 `@aether//geo` 扩展或 `torchvision` 时，严格退出 **`30`**（`BACKEND_UNAVAILABLE`），严禁静默降级至 CPU/Mock；
>   - **未知阶段零静默 PASS**：传入未实现或未知 `--exp` 阶段时抛出 `NotImplementedStageError` 并严格退出 **`50`**（`NOT_IMPLEMENTED`）；
>   - **强制释放检查点**：推荐始终附带 `--auto-release`，且任务结束后务必在 Notebook 执行 `runtime.unassign()` 或在本地主控机执行 `colab stop` 核验停机。

---

## 🔒 快速配置 Headscale Mesh VPN（本地终端直连 Colab GPU）

> 全生态统一基线（Ubuntu24 预构建打包至 Colab `/content/venv312`、双账号两次登录 `colab --auth=adc` + `rclone authorize drive` 与 Headscale OIDC Device Flow）见 [`all-overview/architecture/toolchains-and-environments-overview.md`](https://github.com/dervgen/all-overview/blob/main/architecture/toolchains-and-environments-overview.md)。

如果您希望从本地 macOS 终端使用原生 OpenSSH / Antigravity 直连 Colab GPU 实例，优先使用自建 **Headscale (`https://headscale.dervgen.com`) + Device Flow 零密钥入网**：

1. **首选方式（零硬编码密钥 Device Flow）**：
   ```bash
   python3 /content/dervgen/all-overview/workenv/google-colab/join_tailnet_device.py --hostname=synapse-colab-gpu
   ```
   浏览器打开输出短链 `https://passport.dervgen.com/device` 授权即可接入内网 (`100.64.0.0/10`)。
2. **降级方式（Pre-Auth Key）**：
   仅在 OIDC 维护离线时，在 Colab 左侧 🔑 **Secrets** 添加临时 `HEADSCALE_AUTHKEY`，执行 `bash workenv/google-colab/tailscale.sh`（默认连接 `https://headscale.dervgen.com`）。
3. **本地直连**：
   ```bash
   ssh root@synapse-colab-gpu
   # 或查看 Tailscale 状态获取 IP 直连
   ```

---

## 6. 各环节主要脚本地图

| 脚本路径 | 运行环境 | 职责与主要功能 |
| :--- | :--- | :--- |
| [`scripts/prepare_datasets.py`](../../scripts/prepare_datasets.py) | `ubuntu24` | 驱动 `fulgur` 与 `caelum-core` 无头导出 15 通道 FGPP 数据集，计算 SHA256 并生成 `synapse_colab_bundle_v1.tar.gz` |
| [`scripts/run_cpu_verification.py`](../../scripts/run_cpu_verification.py) | `ubuntu24` / 本地 | 在无 GPU 环境下预先校验 E1–E7 全流程（张量形状、色差收敛、97 帧滑窗切镜检测、特征分片、原生几何与 RL 闭环） |
| [`scripts/colab_runner.py`](../../scripts/colab_runner.py) | Google Colab | Colab 主控运行器：GPU 显存侦测、数据包解压、E1–E7 严格 `real-gpu` 无 Mock 闭环、Drive Checkpoint 与 `--auto-release` |
| [`scripts/run_gpu_smoke.py`](../../scripts/run_gpu_smoke.py) | Google Colab / `win-dev` | 自动化 GPU 真实推理烟测闭环（支持 `--fgpp-dir` 真实黄金 FGPP 帧与 `--strict-real` 零 Mock 门禁，输出 `execution_tier: real_weights|mock` + `runtime.unassign`） |
| ``workenv/google-colab/setup_colab.sh`` (retired) | Google Colab | 自动化安装系统库、Python 扩展、验证 OpenEXR 及 CUDA 环境 |
| [`workenv/google-colab/synapse_colab_workflow.ipynb`](synapse_colab_workflow.ipynb) | Google Colab | 交互式标准 Jupyter Notebook 工作流 |

---

## 7. 输入与输出规范速查

详细格式与断言见 [`io_spec.md`](io_spec.md)。

| 环节 | 主要输入 (Inputs) | 主要输出 (Outputs) | 关键断言 / 成功准则 |
| :--- | :--- | :--- | :--- |
| **E1** | `FGPPSequence` (15 通道 OpenEXR + 相机外参) | A（无条件）/ B（深度）/ C（深度+法线）/ D（全 7 通道）真实 `Wan2.1` 推理帧与 `e1_ablation_table.json` | 实算 `depth_rmse_m`、`normal_angular_error_deg`、`silhouette_iou`、`psnr_db` 对照表并写出帧图产物 |
| **E2** | 真实 GPU 推理视频 + `Cryptomatte.ID` + 真实 `SAM2` (`--sam2-url` 或本地权重) | `StyleProfile v2.1.0` + `SAM2` 融合 16px 边界环 LAB 对齐与拉普拉斯金字塔合成图像 | 禁止回退 CPU/Mock；边界环像素全有限，记录 `sam2_cryptomatte_iou` 与色差变化 |
| **E3** | 97 帧时序序列 + 201 帧长视界扩展 + 第 64 帧切镜点 | 97f/201f 因果滑窗计划 + 切镜重锚定 vs 朴素跨切镜真实 GPU 推理定量对比 | 检出 frame 64 切镜并清空跨切镜 warmup，输出重叠潜变量能量漂移与切镜后 L1 对比 |
| **E4** | 真实 `Wan2.1` DiT + `PR-M88-07` 真实编码 WebDataset 分片 (`WanCausalVAEEncoder` + `UMT5TextEncoder`) | `wan21_scene_lora.safetensors` + `LoRAManifest` SHA256 | 零调用 `build_mock_dit_backbone`，执行 $\ge 10$ 步真实 LoRA 训练，断言末段平均 Loss 严格低于初段且 `.safetensors` 完整可重载 |
| **E5** | `Synapse-Bench` 50 场景目录（覆盖 T1–T5 代表性子集） | `synapse_bench_gpu_results.json`（真实 `Wan2.1` + `strict_neural_features=True`） | 实卡执行真 VGG/DINOv2/R3D-18 神经特征指标，缺特征权重退码 `30` |
| **E6** | 真实多视角/轨道视频 (`--video` / `SYNAPSE_E6_VIDEO_PATH`，$\ge 4$ 帧且 $\ge 64\times 64$) | RFC 0058 OpenUSD (`*.usda`) + Fulgur 3DGS 二进制包 + `e6_metrics.json` | 严禁 48×48 正弦与 `SPHERE` 替代；强制 `geometry_backend="native"` (`@aether//geo`) 运行真实 `ReconPipeline` 与 3DGS 量化/打包 |
| **E7** | 真实 5D `Wan2.1` DiT + 物理 `AnalyticalPhysicsEvaluator` Reward Oracle | 在线 `FlowGRPOTrainer` 闭环日志 + 导出 GRPO `.safetensors` 权重 | 零调用 `build_mock_dit_backbone`，强制 `allow_proxy_candidate=False` 与 `RewardHackingDetector` 守护，权重完整可重载 |

---

## 8. 会话保护与容错机制 (Fault Tolerance)

1. **Google Drive 断点续跑 (`colab_experiment_state.json`)**：
   每次单项实验（E1–E7）完成，立即原子写入 Google Drive。若 Colab 90 分钟闲置断开或 GPU 抢占，重连后再次执行命令会自动检测已完成阶段并输出 `[SKIP]`，仅执行未完成部分。
2. **显存 OOM 防御与自动降级**：
   - 显存 $< 35\text{ GB}$（如 T4/L4）：强制使用 `Wan2.1-1.3B` 并启用 CPU Offload，LoRA Rank 设为 16（T4）或 32（L4，VRAM $\ge 22\text{ GB}$）；
   - 显存 $\ge 35\text{ GB}$（如 A100）：切换至 `Wan2.1-14B`，LoRA Rank 设为 32。
3. **确定性退出状态码**：
   - `0`：全部请求阶段通过（`real-gpu` 模式下同时保证 `"mock_fallbacks_used": []`）；
   - `20`：缺少必需真实资产/输入视频（如 E6 缺少 `--video`）；
   - `30`：缺少 CUDA、真实模型权重（`Wan2.1` / `SAM2`）、原生 `@aether//geo` 或必需 GPU 依赖；
   - `40`：质量门禁不达标（如 E4 Loss 未下降）或 `real-gpu` 报告检出非空 `mock_fallbacks_used`；
   - `50`：未知或未实现的实验阶段（禁止静默 `"PASS"`）；
   - CLI 报错时均携带明确的 `"agent_fix_hint"`，便于开发 Agent 或使用者快速定位修复。
4. **强制停机与防空转检查点 (`runtime.unassign()` / `colab stop`)**：
   - 运行结束后无论成功或失败（含 `--auto-release` 的 `finally` 块），都应立即执行 `from google.colab import runtime; runtime.unassign()` 或 `colab stop`，严禁 GPU 实例空挂计费。

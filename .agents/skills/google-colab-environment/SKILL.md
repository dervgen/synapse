---
name: google-colab-environment
description: >-
  使用 google-colab-cli (`colab`) 操作 Google Colab 云端环境的权威操作与环境配置指南。涵盖：(1) `colab` CLI 鉴权与双账号两次登录工作流（第 1 次 Colab 算力账号 `--auth=adc` + 第 2 次特定 Google Drive 模型账号 `rclone authorize drive` 按需拉取）、Runtime 选型与配额降级链 (`A100/L4 → T4 --high-mem → T4`)、T4 `float16` 性能注意与 CUDA 12.6/13.0/OptiX 基线；(2) `ubuntu24` 编译后打包拷贝到 Colab `/content/venv312`（解决宿主机 Python 3.13 与 `cp312` `.so` ABI 对齐问题）及单文件 `.safetensors` 转 Diffusers 目录；(3) `headscale.dervgen.com` OIDC 入网；(4) `foundary-agent` 客户端部署；(5) GitHub / GitLab 访问配置与防空转清理。
---

# Google Colab 环境设置与操作指南 (`colab-cli` + 双账号分离登录 + Ubuntu 预构建分发)

> 本技能规范使用 **`google-colab-cli` (`colab`)** 完成 **算力账号（登录 1）与模型资产 Drive 账号（登录 2）分离鉴权**、选型与降级 **Runtime**、将 **`ubuntu24` 编译好的 `.so`/wheel/数据集拷贝到 Colab Python 3.12 (`cp312`) 环境运行**、按需从 Drive 拉取模型权重、接入 **Headscale OIDC** 与 **Foundary**，以及严格停机释放防扣费的完整工作流。

---

## 核心铁律 (Always-On Rules)

1. **用完即停，严防空转扣费**：Colab 按开机时长计费。长驻会话结束必须执行 `colab stop -s <name>` 并核验 `colab sessions` 返回 `No active sessions found`、`Active assignments: 0`（不要仅依赖内核 `runtime.unassign()`）；单次任务优先使用 `colab run`；停机前先清理远端 `/content/.rclone_drive.conf`、`~/.git-credentials` 与 agent/tailscale 节点。
2. **计算在本地 NVMe，存储在 Drive（严禁整库拉取）**：代码、`.venv312`、预编译 `.so` 与拉取后的模型权重放在 Colab 本地 `/content/`；Drive `/dervgen/data/models/` 全库超过 `300 GB`（100+ 模型），必须先查 `INDEX.json` 再按实验需求用 `rclone copyto` 选择性拉取。
3. **严禁在 Colab 机器上 build：Ubuntu 编译 → Copy 到 Colab（对齐 `cp312` ABI）**：一律先在 `ubuntu24` 编好二进制、`.so` 扩展或 wheel 并检查 `ldd`，再打包通过 `colab upload`（或 Headscale `scp`）拷到 Colab `/content/` 运行。**注意**：Colab 默认 Jupyter Kernel 已升级至 Python `3.13`，而 `@aether` Bazel 编译输出绑定 **CPython 3.12 (`cp312`) ABI**，在 Colab 侧必须用 `uv venv --python 3.12 /content/venv312` 安装与执行。
4. **双账号两次登录必须顺序执行、凭据隔离**：Colab 原生 `drive.mount` 绑定算力所属账号（用户 1），无法挂载未共享的另一账号（用户 2）私人 Drive。两次浏览器授权须一前一后依次完成（先完成第 1 次 `gcloud` ADC，再执行第 2 次 `rclone authorize drive`），避免多个 Chrome 授权页并发回调引发 `mismatching_state`。
5. **凭据零硬编码**：CLI OAuth2 / ADC 与 `rclone` 凭据统一保存在本机用户配置目录或隔离 scratch 区，绝不入库；在 `colab exec` 脚本中禁止直接把 token 打印到 stdout。

---

## 1. Colab 环境设置、`colab-cli` 与 Runtime 基线

### 1.1 安装、`colab` CLI 鉴权与双账号两次登录规范
官方包名为 `google-colab-cli`（命令 `colab`，官方支持 Linux/macOS；Windows 实测 `0.8.0` 可直接运行 `colab --auth=adc`）：
```bash
uv tool install google-colab-cli   # 推荐
# 或 pip install google-colab-cli

colab version
colab update
```
- **交互式 OAuth2（默认 `--auth=oauth2`）**：要求本地存在 `--client-oauth-config`（默认 `~/.colab-cli-oauth...json`）且 Keyring 仅能托管单个 Token；未配置 OAuth Client JSON 时直接用下方 `--auth=adc`。
- **推荐：无头 / 多账号隔离 ADC 模式（`--auth=adc`，第 1 次登录：Colab 算力账号）**：
  通过 `CLOUDSDK_CONFIG` 与 `GOOGLE_APPLICATION_CREDENTIALS` 将付费 Colab 算力账号的凭据隔离存放，不覆盖本机默认 `%APPDATA%\gcloud` / `~/.config/gcloud`：
  ```bash
  # Linux / macOS:
  export CLOUDSDK_CONFIG="$HOME/.config/gcloud-colab-paid"
  gcloud auth application-default login
  export GOOGLE_APPLICATION_CREDENTIALS="$CLOUDSDK_CONFIG/application_default_credentials.json"
  colab --auth=adc usage
  colab --auth=adc sessions
  ```
  ```powershell
  # Windows PowerShell:
  $env:CLOUDSDK_CONFIG = "$env:USERPROFILE\.config\gcloud-colab-paid"
  if (Test-Path "$env:CLOUDSDK_CONFIG\application_default_credentials.json") {
      Remove-Item -Force "$env:CLOUDSDK_CONFIG\application_default_credentials.json"  # 避免 [Y/n] 交互卡死
  }
  cmd /c "set CLOUDSDK_CONFIG=$env:CLOUDSDK_CONFIG&& gcloud auth application-default login 2>&1"
  $env:GOOGLE_APPLICATION_CREDENTIALS = "$env:CLOUDSDK_CONFIG\application_default_credentials.json"
  colab --auth=adc usage
  ```
  > **Google 授权页面三大实测避坑**：
  > 1. **必须勾选全部权限复选框（含 `cloud-platform`）**：Google OAuth 同意页若漏勾权限，回调会失败并报 `https://www.googleapis.com/auth/cloud-platform scope is required but not consented`。
  > 2. **重登前关闭旧授权标签页**：多次触发 `gcloud auth application-default login` 均监听本地 `localhost:8085`；点错旧标签页会触发 `(mismatching_state) CSRF Warning` 并立即退出进程。
  > 3. **双账号顺序登录**：先完成第 1 次登录（Colab 算力账号），验证 `colab --auth=adc usage` 后再发起第 2 次登录（`rclone authorize drive` 监听 `127.0.0.1:53682` 授权模型资产 Drive 账号，见 §1.5）。
- **排障**：用 `GOOGLE_APPLICATION_CREDENTIALS=...` 调 `https://www.googleapis.com/oauth2/v3/userinfo` 核实当前 ADC 账号邮箱与余额。**注意**：`colab auth -s <name>` 是向远端 VM 内核注入凭据，不能解决本地 CLI 401/403。

### 1.2 Runtime 类型选型、配额降级与实测特征

`colab new` / `colab run` 通过 `--gpu` / `--tpu` / `--high-mem` 选择硬件形态（省略加速卡参数时默认分配标准 **CPU**）：

| CLI 参数 | 实测硬件规格 | 显存 / 内存 / 磁盘 | `--high-mem` 行为 | 成本 & 适用 DervGen 任务 |
|---|---|---|---|---|
| *(默认不传)* | **标准 CPU** | 2 vCPU, ~12 GB RAM | 加 `--high-mem` 升至 ~50 GB | 免费/最低 CU；CLI 连通性冒烟、Headscale/Git 联调、轻量脚本 |
| `--high-mem` | **High-RAM CPU** | 8 vCPU, ~50 GB RAM | 显式启用 | 低 CU；大体积 WebDataset 打包、纯 CPU 大内存评测 |
| `--gpu T4` | **NVIDIA T4** (`sm_75`) | 16 GB VRAM (PyTorch 14.56 GB), Standard 2c/12 GiB RAM / 113 GiB Disk | 支持 (`--high-mem` 升至 **8 vCPU / 50 GiB RAM / 236 GiB Disk**) | 免费版/低 CU；注意：免费 `0.00 CU` 标准 T4 易在 **~14 分钟内被服务端抢占回收 (`404/401`)**；跑 `umt5-xxl` 等大模型务必用 `--gpu T4 --high-mem` |
| `--gpu L4` | **NVIDIA L4** (`sm_89`) | 24 GB GDDR6, BF16/FP8 | **单一 High-RAM 规格**（传 `--high-mem` 会被忽略） | 中等 CU；`TRELLIS`/`Hunyuan3D` 几何逆向、`Wan2.1-1.3B` 全显存、`unveil-ai` 轻量训练（高峰期可能临时报 `Service Unavailable`） |
| `--gpu G4` | **NVIDIA G4** | 大显存图形/推理 GPU | 视账号套餐支持 | Pro/Pro+ 配额；图形推理与高并发渲染验证 |
| `--gpu A100` | **NVIDIA A100** (`sm_80`) | 40 GB / 80 GB VRAM, BF16 | 支持（80 GB 档位） | 较高 CU（Pro/Pro+）；`Wan2.1-14B` 全显存、`unveil-ai` FLUX LoRA (≤64GB)、`caelum-core` 高 SPP 光追与 Cycles 对标 |
| `--gpu H100` | **NVIDIA H100** (`sm_90`) | 80 GB HBM3, FP8/BF16 | 支持 | 最高 CU（Pro+/按量）；旗舰训练与高吞吐基准评测 |
| `--tpu v5e1` / `v6e1` | **Cloud TPU** | TPU HBM | **单一 High-RAM 规格**（传 `--high-mem` 会被忽略） | 仅适用于 JAX / PyTorch XLA；**不支持 CUDA / OptiX / Vulkan** |

**选型与容错规则**：
1. **配额与库存降级链**：若 `colab new` 返回 HTTP `400`（账号无该 GPU 权限）或 `Service Unavailable`（L4/A100 临时无库存），按 **`L4 / A100 → T4 --high-mem → T4 → CPU`** 顺序回退（回退时先 `colab stop -s <name>` 清理残留占位）；`google-colab-cli` 会严格校验上述枚举名，拼错 `--gpu` 值会直接报错退出。
2. **Turing T4 精度关键坑点 (`float16` vs `bfloat16`)**：T4 (`sm_75`) **没有原生 BF16 Tensor Core**，在 T4 上跑 `bfloat16` 扩散模型会退化为极慢的仿真路径（实测 `Wan2.1-1.3B` 达 `~34.2s/step`，50 步耗时近 30 分钟）；在 T4 上务必使用 **`float16`**，仅 L4 (`sm_89`) / A100 (`sm_80`) 使用 `bfloat16`。
3. **显存与系统内存自适应门槛**：
   - `VRAM < 22 GB`（如 T4 16GB）：强制 `float16` + `gradient_checkpointing=True` / `enable_model_cpu_offload=True`（`Wan2.1-1.3B`, `batch_size=1`）。若需加载 `Wan2.1` 全管线（含 ~22.7 GB `umt5-xxl` `text_encoder`），不要使用只有 12 GiB 内存的标准 T4，需申请 `--gpu T4 --high-mem`（50 GiB RAM）或 L4/A100。
   - `22 GB ≤ VRAM < 35 GB`（如 L4 24GB）：`bfloat16` + `batch_size=2` + `lora_rank=32`。
   - `VRAM ≥ 35 GB`（A100 40/80G, H100）：`bfloat16` + 全显存常驻（`Wan2.1-14B`）。

### 1.3 Colab 运行时必备软件基线（CUDA 12.6 + OptiX + `caelum-core` / `fulgur`）

虽然编译在 `ubuntu24` 完成，但**在 Colab 运行预编译产物之前**，必须确保以下运行时库与驱动组件就绪（依据 `caelum-core`、`fluxus-core` 与 `fulgur` 仓库实际依赖扫描）：

| 组件类别 | 最低/锁定要求 | 适用仓库 | 检查与补齐要点 |
|---|---|---|---|
| **CUDA Runtime / Toolkit** | **CUDA 12.6**（`libcudart.so.12`, `libcublas`, `libcusparse`, Compute Cap ≥ 7.0） | `caelum-core` / `fluxus-core` / PyTorch | Colab 运行时与 `ubuntu24` 打包产物需对齐 **CUDA 12.6** ABI（注意：若 `ubuntu24` 默认 `/usr/local/cuda` 为 `13.0` 而 Colab 为 `12.6`，交叉编出的动态 CUDA 扩展会因找不到 `libcudart.so.13` 报错，须在编译侧指定 CUDA 12.6 工具链，并在 Colab 确保 `/usr/local/cuda-12.6` 或 `cuda-cudart-12-6` 就位）；`--cuda_archs=sm_75,sm_80,sm_89,sm_90` |
| **NVIDIA OptiX 运行时 & SDK** | 驱动 **`libnvoptix.so.1`**（运行时 `dlopen`）<br>`nvidia/optix-dev` header（`OPTIX_VERSION >= 70700`） | `caelum-core` (`--define=optix=true`) | `caelum-core` 在 `ubuntu24` 编译期嵌入 OptiX IR，在 Colab 运行期由驱动加载 `libnvoptix.so.1`；若容器缺少 `optix.h` 或 `libnvoptix.so.1`，需补齐驱动用户态库（`libnvidia-gl` / NVIDIA 驱动对应版本）并可从 Drive `tools/optix-dev` 同步头文件 |
| **Intel OIDN (降噪器)** | **`libOpenImageDenoise.so.2`**（或 `.so.1`） | `caelum-core` | `oidn_denoiser.cc` 通过 `dlopen` 动态加载（PyPI 无 `oidn` wheel）；可通过 `/usr/local/lib/` 部署或设置 `CAELUM_OIDN_LIBRARY` 指向 Drive `tools/` 中的预编译 `.so` |
| **OpenMP 与 C++ 标准库** | `libomp5` / `libomp-dev`、`libstdc++6` | `caelum-core` / `fulgur` | `caelum-core` 并行 BVH 构建与 CPU 路径追踪依赖 OpenMP 运行时 |
| **Python 科学/图像栈** | **Python ≥ 3.12**：`numpy>=2.0`, `Pillow>=10.0`, `PyYAML>=6.0`, `OpenEXR>=3.2`, `imageio>=2.34` | `caelum-core` | Native-Only 架构，**零 CuPy / Numba 依赖**；可选 `usd-core>=24.8`、`PyOpenColorIO>=2.3`、`aether-traceboard>=0.7.2`；若需 Blender Cycles 对标，额外需 `libxrender1 libxi6 libxxf86vm1 libxfixes3 libgl1 libxkbcommon0 libsm6 libice6` |
| **Vulkan 1.3+ Loader & ICD** | **`libvulkan1`** + NVIDIA ICD（GPU）或 `mesa-vulkan-drivers`（Lavapipe 软件） | `fulgur` | 默认 Vulkan 后端需要 `libvulkan.so.1` 及 `/usr/share/vulkan/icd.d/nvidia_icd.json`（用 `vulkaninfo --summary` 校验）；容器无 NVIDIA Vulkan ICD 时改用 `mesa-vulkan-drivers` 或 SwiftShader 并设置 `VK_ICD_FILENAMES`，或用 `--rhi=null` |
| **Fulgur 着色器运行时 `.so`** | **`libslang-compiler.so`** (`2026.22`)、`libdxcompiler.so` | `fulgur` (`engine/shader`) | 由 `slang_compiler.cc` / `compiler.cc` 在运行期 `dlopen` 加载；随 `ubuntu24` 构建产物（runfiles）或从 `https://files.dervgen.com/downloads/toolchains/linux-x86_64/slang-2026.22-linux-x86_64.tar.gz` 拉取装入 `/usr/local/lib/` 并运行 `ldconfig` |
| **SDL3 / 无头显示依赖** | `libx11-6`, `libxext6`, `libgl1`, `xvfb` | `fulgur` (`//engine/pal:pal_native`) | 链接 `@aether//pal:sdl3`；无 X 桌面的 Colab 建议安装 `xvfb` 或设置 `SDL_VIDEODRIVER=dummy` + `--headless` |

**Colab 一键运行时体检与依赖补齐脚本**（在 Colab 执行）：
```bash
colab ssh -s gpu-dev -- bash <<'EOF'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# 1. GPU 与 CUDA 12.6 检查（若缺失 cuda-cudart-12-6 / libcublas-12-6 按需补齐）
nvidia-smi
ls -la /usr/local/cuda* || true
ldconfig -p | grep -E "libcudart\.so\.12|libnvoptix\.so\.1|libvulkan\.so\.1" || true

# 2. 若容器内尚未安装 CUDA 12.6 toolkit/runtime（视基础镜像版本而定）
if [ ! -d /usr/local/cuda-12.6 ] && ! ldconfig -p | grep -q "libcudart\.so\.12"; then
  apt-get update -qq
  apt-get install -y -qq cuda-toolkit-12-6 || apt-get install -y -qq cuda-cudart-12-6 libcublas-12-6 libcusparse-12-6
fi

# 3. OptiX 驱动用户态库检查（libnvoptix.so.1）与头文件同步
if ! ldconfig -p | grep -q "libnvoptix.so.1"; then
  echo "[WARN] libnvoptix.so.1 missing — 检查容器 NVIDIA 驱动挂载或安装匹配版本的 libnvidia-gl"
fi
if [ ! -f /usr/local/include/optix.h ] && [ -d "${DERVGEN_DRIVE_ROOT:-/content/drive/MyDrive/dervgen}/tools/optix-dev/include" ]; then
  cp -r "${DERVGEN_DRIVE_ROOT:-/content/drive/MyDrive/dervgen}/tools/optix-dev/include/"* /usr/local/include/
fi

# 4. caelum-core & fulgur 运行时共享库（非编译工具）
apt-get update -qq
apt-get install -y -qq \
  libomp5 libvulkan1 vulkan-tools mesa-vulkan-drivers \
  libx11-6 libxext6 libgl1 libxrender1 libxi6 libxxf86vm1 libxfixes3 libxkbcommon0 libsm6 libice6 xvfb

# 5. Python 3.12 运行时包（caelum-core Native-Only）
pip install -q "numpy>=2.0" "Pillow>=10.0" "PyYAML>=6.0" "OpenEXR>=3.2" "imageio>=2.34"

# 6. 验证 Vulkan ICD、CUDA 12.6、OptiX 就绪状态
vulkaninfo --summary 2>/dev/null | head -n 15 || echo "[WARN] GPU Vulkan ICD unavailable; use VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json or --rhi=null"
ldconfig
EOF
```

### 1.4 会话管理、执行与文件操作
- **查看余额与活跃会话**：
  ```bash
  colab usage
  colab sessions
  ```
- **创建、查看与附着浏览器（务必显式传 `-s <name>`）**：
  ```bash
  colab new -s gpu-dev --gpu T4
  colab status -s gpu-dev
  colab url -s gpu-dev --open        # 如需在浏览器打开同一个 CLI 会话（例如手动挂载 Drive）
  ```
- **执行代码（Kernel 状态持久化与日志回传铁律）**：同一 session 下多次 `colab exec` 共享同一个 Jupyter Kernel（默认工作目录 `/content`），变量与环境保持存活；仅 `colab restart-kernel` 或 `colab stop` 会重置。
  ```bash
  colab exec -s gpu-dev --timeout 600 -f setup_and_test.py
  colab exec -s gpu-dev -f notebook.ipynb                  # 输出写入 notebook_output.ipynb
  colab exec -s gpu-dev --env GITLAB_TOKEN=xxx -f setup.py # 安全注入环境变量
  ```
  > **实测避坑**：
  > 1. 优先用 **`-f script.py`** 传脚本文件，禁止在 Windows PowerShell 中用多行 `python -c "..."` 传复杂引号或 f-string（PowerShell 会剥离双引号导致语法报错）。
  > 2. 在 `-f script.py` 内调用 `subprocess`（如 `pytest` / `rclone`）时，**必须捕获或流式转发 `stdout=PIPE, stderr=STDOUT` 并 `print(..., flush=True)`**，否则子进程输出直接写往容器底层 fd 1，不会被 Jupyter Kernel 捕获回传到本机 CLI；同时设定 `--timeout 600` 并持续刷新 stdout 以防长耗时测试断连。
- **单次 Shell 命令与文件传输**（若本机无 `~/.ssh/id_ed25519` 或遇 `429`，统一改用 `colab upload` + `colab exec -f <script.py>`，全流程无需 SSH Key 也不依赖 `tailscale`）：
  ```bash
  colab upload -s gpu-dev ./local.tar.gz /content/local.tar.gz
  colab download -s gpu-dev /content/out.json ./out.json
  colab ls -s gpu-dev /content
  ```
  > **Agent 禁区**：严禁无 `-- CMD` 交互运行 `colab ssh`、`colab repl`、`colab auth`、`colab drivemount`（会因等待 TTY 卡死）。
- **一次性作业与停机销毁**：
  ```bash
  colab run --gpu T4 train.py --epochs 10   # 自动 new -> exec -> stop（加 --keep 保留实例）
  colab stop -s gpu-dev                     # 释放 VM 停止计费
  colab sessions && colab usage             # 确认 Active assignments: 0
  ```

### 1.5 存储路径（SSOT V2.1）与多账号 Google Drive 配置
- **标准环境变量**：`COLAB_USER=<user>`、`DERVGEN_DRIVE_ROOT=/content/drive/MyDrive/dervgen`、`HF_HOME=/content/drive/MyDrive/dervgen/cache/huggingface`。
- **本地 NVMe 工作区**：`/content/workspaces/<user>/`（或 `/content/dervgen/<repo>`）；模型直接拉到 `/content/models/`。
- **Drive 目录结构**：
  - `data/models/{3d_recon,actor_dynamics,audio_foley,denoise_upscale,foundation,texture_gen,video_gen}/`（含根目录 `INDEX.json` / `INDEX.md`，全库 100+ 模型约 **304 GB**）以及 `data/{common,llm,video,cg,3d,anim,audio}/`；
  - `tools/`、`cache/{huggingface,pip,native}/`；
  - `work/{user}/{repo}/{date}/{job_id}/`（必备 `README.md`、`job.json`、`input/`、`output/`、`checkpoints/`、`logs/`）。

#### 多账号 Google Drive（第 2 次登录）与选择性模型拉取
> **核心限制须知**：Colab 内置 `from google.colab import drive; drive.mount('/content/drive')` 及 `colab drivemount` **仅能挂载第 1 个算力账号自己的 Drive**。当模型统一存放在**另一个特定用户的 Google Drive** 且未共享时，采用 **方案 A（`rclone` 独立授权 + 按需拉取）**：

1. **方案 A（最推荐 · 本机第 2 次浏览器登录 + Colab 高速拉取）**：
   - 先在本机安装 `rclone`（Windows 可用 `winget install --id Rclone.Rclone -e --source winget`），运行 `rclone authorize "drive"` 唤起浏览器登录**存放模型的特定 Google 账号（用户 2）**。
   - **安全捕获配置**：从 `rclone` 输出提取 token JSON（不要把 refresh_token 明文打印到日志），写入隔离配置文件 `rclone_drive.conf`：
     ```ini
     [gdrive]
     type = drive
     scope = drive
     token = {"access_token":...}
     ```
   - **先在本机探查再上卡拉取（省 GPU 配额）**：开机 Colab 前先在本机过滤需要的文件与大小，禁止整库同步 `304 GB` 模型：
     ```bash
     rclone --config ./rclone_drive.conf cat gdrive:dervgen/data/models/INDEX.json > drive_models_index.json
     rclone --config ./rclone_drive.conf ls gdrive:dervgen/data/models/video_gen/wan2_1
     ```
   - **上传配置到 Colab 并按需高速同步到 NVMe**（GCP 机房内网直拉 Google Drive，`5~8 GB` 权重约 1~2 分钟）：
     ```bash
     colab upload -s gpu-dev ./rclone_drive.conf /content/.rclone_drive.conf
     ```
     在 Colab `colab exec` 脚本中执行：
     ```bash
     chmod 600 /content/.rclone_drive.conf
     command -v rclone >/dev/null || (apt-get update -qq && apt-get install -y -qq rclone)
     rclone --config /content/.rclone_drive.conf copyto --drive-chunk-size 64M --stats 0 \
       gdrive:dervgen/data/models/video_gen/wan2_1/wan2_1_t2v_1_3b.safetensors \
       /content/models/video_gen/wan2_1/wan2_1_t2v_1_3b.safetensors
     ```
   - 若需要 FUSE 挂载（例如复用 `DERVGEN_DRIVE_ROOT` 落盘）：
     ```bash
     mkdir -p /content/drive_work
     nohup setsid rclone --config /content/.rclone_drive.conf mount gdrive: /content/drive_work \
       --vfs-cache-mode writes --daemon-timeout 10m >/tmp/rclone_mount.log 2>&1 </dev/null &
     export DERVGEN_DRIVE_ROOT=/content/drive_work/dervgen
     ```

2. **方案 B（零额外凭据 · 共享云端硬盘 / 共享文件夹）**：
   - 在资源账号 B 的 Google Drive 将 `/dervgen/data`（或指定目录）共享给 Colab 运行账号 A（查看/编辑权限）。
   - 账号 A 在网页端点击「**添加到云端硬盘 (Add shortcut to Drive)**」放到 `/MyDrive/dervgen/data/`，之后在 Colab 里正常 `drive.mount('/content/drive')` 即可像本地账号一样透明读写。

3. **方案 C（无头自动化 · GCP Service Account JSON）**：
   - 为自动化任务创建 Service Account 并下载 JSON 密钥（不要入库），把目标账号的 Shared Drive 或共享文件夹授权给该 Service Account 邮箱；在 Colab 中注入 `/tmp/drive-sa.json`（`chmod 600`）并配合 `rclone --drive-service-account-file /tmp/drive-sa.json` 或 `GOOGLE_APPLICATION_CREDENTIALS=/tmp/drive-sa.json` 免浏览器交互访问。

4. **方案 D（切换 `colab-cli` 本机使用的 Google 账号 / CU 配额）**：
   - **默认 OAuth2**：`colab whoami` 查看当前账号；切换前先清理旧 Keyring 条目并用不同浏览器 Profile / 无痕窗口重新登录：
     ```bash
     python3 -c "import keyring; keyring.delete_password('google-colab-cli', 'oauth_token')"
     colab --config ~/.config/colab-cli/sessions_work.json sessions
     ```
   - **推荐 ADC 多账号隔离**：通过 `CLOUDSDK_CONFIG` 分目录保存不同账号的 `gcloud` 凭据（需带 `colaboratory` 与 `drive.file` 权限，可用 `--auth=adc` 秒切免重登）：
     ```bash
     export CLOUDSDK_CONFIG=~/.config/gcloud-account-b
     gcloud auth application-default login \
       --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory,https://www.googleapis.com/auth/drive.file
     colab --auth=adc --config ~/.config/colab-cli/sessions-b.json sessions
     ```

---

## 2. 环境初始化、Headscale 接入与内网链接

### 2.1 实例基础初始化与既有工作流复用
先核验硬件、磁盘与基础工具：
```bash
colab ssh -s gpu-dev -- bash <<'EOF'
set -euo pipefail
mkdir -p /content/workspaces/${COLAB_USER:-dev} && cd /content/workspaces/${COLAB_USER:-dev}
nvidia-smi || true
df -h /content
if ! command -v git >/dev/null || ! command -v curl >/dev/null || ! command -v ssh >/dev/null; then
  apt-get update -qq && apt-get install -y -qq git curl openssh-client
fi
EOF
```

**生态既有 Colab 用法复用与迁徙纠偏**：
- **已有工具仓与 Runner**：
  - 通用数据/模型/Drive 初始化：`sautille-stroke/colab-workenv`（`drive_manager.py`、`stage_all_for_experiments.py`、`init_models.py`、`init_datasets.py`）
  - 仓库专属 Runner：`synapse/scripts/colab_runner.py`（断点续跑 `checkpoints/state.json` + `SIGTERM` 捕获）、`unveil-ai/workenv/google-colab/scripts/colab_runner.py`、`caelum-core/workenv/google-colab/scripts/`（`pack_workspace` 多仓打包与 `cache/native/{compute_cap}_{git_commit}` 原生扩展缓存）
- **从旧用法迁移的 4 项强制纠偏**：
  1. 旧 `tailscale.sh` 直连 Tailscale 官方 SaaS（海外 DERP ~800ms）➔ **首选 Device Flow 脚本 `workenv/google-colab/join_tailnet_device.sh`（零密钥自动接入 `headscale.dervgen.com` + `--state=mem:`）**。
  2. 旧 `colab_bootstrap.ipynb` / `git_sync.sh` 把 Token 拼入 remote URL ➔ **改用 `http.extraheader` 或 `0600` `~/.git-credentials`**。
  3. 旧文档在 Colab 跑 `bazel build` / 原生扩展编译并把 `--disk_cache` 指向 Drive FUSE ➔ **禁止在 Colab 上 build，统一在 `ubuntu24` 编译后打包 copy 到 Colab（见 §2.5）；Colab 本地仅保留 `/content/` 运行态**。
  4. 旧脚本依赖单元格末尾 `runtime.unassign()` ➔ **改用外部 `colab stop` / `colab run` 确保兜底释放**。

### 2.2 安装 Tailscale 并以 Ephemeral userspace 模式启动
Colab 容器通常无内核 `/dev/net/tun` 权限，使用 `setsid` + `nohup` + `</dev/null` 启动 **`userspace-networking` + `--state=mem:`**（在 Headscale 注册为临时节点，断连 30 分钟自动清理）：
```bash
colab ssh -s gpu-dev -- bash <<'EOF'
set -euo pipefail
if ! command -v tailscale >/dev/null 2>&1; then
  curl -fsSL --proto '=https' --tlsv1.2 https://tailscale.com/install.sh | sh
fi
mkdir -p /var/run/tailscale /var/lib/tailscale
if ! pgrep -x tailscaled >/dev/null 2>&1; then
  rm -f /var/run/tailscale/tailscaled.sock
  nohup setsid tailscaled \
    --tun=userspace-networking \
    --state=mem: \
    --socks5-server=127.0.0.1:1055 \
    --outbound-http-proxy-listen=127.0.0.1:1056 \
    --socket=/var/run/tailscale/tailscaled.sock \
    >/tmp/tailscaled.log 2>&1 </dev/null &
  for i in $(seq 1 15); do
    pgrep -x tailscaled >/dev/null && [ -S /var/run/tailscale/tailscaled.sock ] && break
    sleep 1
  done
fi
pgrep -x tailscaled >/dev/null && [ -S /var/run/tailscale/tailscaled.sock ] && echo "tailscaled ready"
EOF
```

### 2.3 Headscale OIDC 交互登录（`headscale.dervgen.com` → `passport.dervgen.com`）
> **关键坑点**：`tailscale up` 不带 `--authkey` 时会阻塞等待用户在浏览器完成 OIDC 授权。若直接在 `colab exec` 前台运行，默认 `30s` 超时会中断！**务必后台启动并读取授权 URL**：

```bash
colab ssh -s gpu-dev -- bash <<'EOF'
HOST_TAG="colab-${COLAB_USER:-gpu}-$(hostname -s)"
nohup setsid tailscale --socket=/var/run/tailscale/tailscaled.sock up \
  --login-server=https://headscale.dervgen.com \
  --hostname="${HOST_TAG}" \
  --accept-dns=false \
  --accept-routes \
  --ssh \
  --reset \
  >/tmp/tailscale_up.log 2>&1 </dev/null &
sleep 3
cat /tmp/tailscale_up.log
EOF
```
1. 将日志输出的 `https://headscale.dervgen.com/register/...` 链接发给用户在浏览器打开，跳转 `https://passport.dervgen.com` 完成登录授权（需 `@dervgen.com` 域及 `infra-admin`/`developer`/`gpu-user` 权限）。
2. **`--accept-dns=false` 原因**：Colab 容器无 `systemd-resolved`，保留容器原生 DNS 避免外网解析失效；内网地址通过下方代理或 `tailscale nc` 访问。
3. 授权完成后验证入网状态与分配到的 `100.64.x.x` IP：
   ```bash
   colab ssh -s gpu-dev -- "tailscale --socket=/var/run/tailscale/tailscaled.sock status && tailscale --socket=/var/run/tailscale/tailscaled.sock ip -4"
   ```

### 2.4 内网链接与服务访问（MagicDNS & `userspace-networking`）
生态核心节点（详见 `RFC 0084`）：
| 节点 MagicDNS | Tailnet IP | 主要服务与端口 |
|---|---|---|
| `ali-ecs.dervgen.internal` | `100.64.0.1` | 网关/Nginx (`22, 80, 443`) |
| `ubuntu-serv1.dervgen.internal` | `100.64.0.5` | 生产微服务 / Loki (`3100`) / Promtail (`9080`) / GitHub CI (`22`) |
| `ubuntu-serv2.dervgen.internal` | `100.64.0.6` | 生产 MinIO (`9000`, `9001`, 20GiB 限额) / Promtail (`9080`) / Docker / NativeLink CAS (`9092`) |
| `ubuntu-dev1.dervgen.internal` | `100.64.0.7` | 16 核 C++ 主力机 (`22`) |

在 `userspace-networking` 模式下（无内核 `tailscale0` 网卡），使用以下两种方式连接内网：

1. **SSH / 任意 TCP 服务（`tailscale nc` 代理）**：
```bash
# 直接单次 SSH
ssh -o ProxyCommand="tailscale --socket=/var/run/tailscale/tailscaled.sock nc %h %p" root@ubuntu-serv2.dervgen.internal

# 或写入 Colab ~/.ssh/config 持久化
cat >> ~/.ssh/config <<'EOF'
Host *.dervgen.internal 100.64.*
  ProxyCommand tailscale --socket=/var/run/tailscale/tailscaled.sock nc %h %p
  StrictHostKeyChecking accept-new
EOF
```

2. **HTTP / HTTPS / Git 客户端走 SOCKS5h（远端解析 `*.dervgen.internal`）**：
```bash
export ALL_PROXY=socks5h://127.0.0.1:1055
# 或使用 HTTP 出站代理
export HTTP_PROXY=http://127.0.0.1:1056 HTTPS_PROXY=http://127.0.0.1:1056
curl -s http://ubuntu-serv1.dervgen.internal:8081/healthz
curl -s http://ubuntu-serv2.dervgen.internal:9000/minio/health/live
```

### 2.5 标准构建分发流：Ubuntu24 Build 后 Copy 到 Colab（严禁在 Colab 编译）
1. **在 `ubuntu24` 隔离工作区编译并校验自包含产出**：
   - 使用 `init_user_workspace.sh` 初始化隔离工作区（严禁直接在 `/root/work/dervgen/*` 编译修改），在 `ubuntu24` 上完成 Bazel 扩展（`--output_user_root=/var/cache/bazel`）、`uv build --wheel` 与黄金数据集准备；
   - CUDA 产物对齐 Colab 运行时 CUDA ABI 与目标架构 (`sm_75,sm_80,sm_89,sm_90`)；
   - **检查动态库自包含性**：打包前在 `ubuntu24` 运行 `ldd *.so`，确认仅依赖 Ubuntu 24.04 基础系统库（`libc.so.6` / `libm.so.6` / `libgcc_s.so.1`），不带本地构建绝对路径或中间缓存；
   - **精简打包**：将 `wheels/*.whl` + `native/*.so`（及纯 Python 包装模块）+ `git archive HEAD` 纯净仓库快照 + 数据集包（如 `synapse_colab_bundle_v1.tar.gz`）合打为单个 payload 归档（典型 ~28 MiB）：
   ```bash
   # 在 ubuntu24 独立工作区编译（示例：aether pybind11 扩展 + synapse wheel）
   bazel --output_user_root=/var/cache/bazel build \
     //python:aether_geo //python:aether_metrics //python:aether_compress //python/aether_py:aether_py
   ldd bazel-bin/python/aether_geo.so
   uv build --wheel --out-dir /tmp/stage/wheels /path/to/synapse
   git -C /path/to/synapse archive --format=tar HEAD | tar -x -C /tmp/stage/repo
   tar -czf /tmp/colab_payload.tar.gz -C /tmp/stage wheels native repo synapse_colab_bundle_v1.tar.gz
   ```
2. **拷贝产物到 Colab `/content/`（按场景二选一）**：
   - **无需 Headscale（通用首选，`colab upload` 直传）**：
     ```bash
     scp -o ClearAllForwardings=yes ubuntu24:/tmp/colab_payload.tar.gz ./colab_payload.tar.gz
     colab --auth=adc upload -s gpu-dev ./colab_payload.tar.gz /content/colab_payload.tar.gz
     ```
   - **已接入 Headscale 内网（走 Mesh 拉取超大文件）**：
     ```bash
     colab ssh -s gpu-dev -- "scp -o ProxyCommand='tailscale --socket=/var/run/tailscale/tailscaled.sock nc %h %p' root@ubuntu-dev1.dervgen.internal:/tmp/colab_payload.tar.gz /content/"
     ```
3. **Colab 侧创建 Python 3.12 环境 (`cp312` ABI 对齐) 并纯解包运行（Zero Build）**：
   - **关键陷阱**：Colab 宿主机 Kernel 默认是 **Python 3.13**，而 Ubuntu Bazel（`@aether` `rules_python` 锁定 `python_version = "3.12"`）编出的 `.so` 为 `cp312` ABI；直接放到宿主机 Python 3.13 中会失败。
   - **标准落地步骤**（放在 `colab exec -f setup.py` 内）：
     1. 用 Colab 预装 `uv` 创建 Python 3.12 虚拟环境：`uv venv --python 3.12 /content/venv312`；
     2. `uv pip install --python /content/venv312/bin/python torch torchvision diffusers transformers peft openexr ... /content/stage/wheels/*.whl`；
     3. 将 `native/*.so` 与封装目录拷入 `/content/venv312/lib/python3.12/site-packages/` 并赋可执行权限 `chmod 755`；
     4. 后续全部测试与脚本统一显式使用 `/content/venv312/bin/python` 运行。
4. **Drive 单文件模型权重 vs Diffusers 目录组装**：
   - Drive 中如 `video_gen/wan2_1/wan2_1_t2v_1_3b.safetensors`（5.3 GB）为单文件原始 DiT 权重，直接传给 `WanPipeline.from_pretrained(...)` 会报缺失 `model_index.json`（退出码 `30`）；
   - **实测标准做法**：先用 `WanTransformer3DModel.from_single_file(ckpt, config=...)` 转存至 `/content/models/wan2_1_diffusers/transformer/`，再用 `huggingface_hub.snapshot_download("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", local_dir=..., ignore_patterns=["transformer/*", "assets/*", "examples/*", "*.png", "*.jpg"])` 补齐 `model_index.json` / `vae/` / `text_encoder/` / `tokenizer/` / `scheduler/`，即可完整运行 `WanPipeline` 与 `StatelessLoRATrainer`（推荐 `--gpu T4 --high-mem` 或 L4/A100）。

### 2.6 部署 Foundary 客户端 (`foundary-agent`) 对接阿里云 ECS 生产服务

阿里云 ECS（`8.138.167.168`）生产调度与控制台服务域名：

| 服务域名 | 角色与用途 |
|---|---|
| `https://foundary.dervgen.com` | **Foundary** 算力调度：`/` 内嵌 SPA 管理控制台，`/api/v1/` API（兼容旧域名 `foundry.dervgen.com`，`foundary-console.dervgen.com` 已废弃） |
| `https://render-farm.dervgen.com` | **Render Farm** 统一入口：`/` Dashboard SPA + BFF，`/api/v1/` 核心 API（Go 服务端，兼容旧域名 `farm.dervgen.com`） |

将 Colab GPU 实例接入 `foundary.dervgen.com` 作为临时算力节点（同样遵守 **Ubuntu Build → Copy 到 Colab**）：

1. **在 `ubuntu24` 独立工作区静态交叉编译 `foundary-agent`**（Windows/Linux 混合仓存在 `..\cloudbase\go` `go.work`，在 Linux 编译须设 `GOWORK=off`）：
   ```bash
   cd /root/work/workspaces/${USER}/foundary
   GOWORK=off GOPRIVATE=github.com/dervgen/* CGO_ENABLED=0 GOOS=linux GOARCH=amd64 \
     go build -trimpath -ldflags="-s -w" -o /tmp/foundary-agent ./cmd/agent
   ```
2. **拷贝二进制到 Colab `/content/bin/foundary-agent` 并注入 `AGENT_SECRET`**：
   ```bash
   # 本地经 colab upload 上传（或已接入 Headscale 直接 scp ubuntu-dev1.dervgen.internal:/tmp/foundary-agent）
   scp ubuntu24:/tmp/foundary-agent ./foundary-agent
   colab upload -s gpu-dev ./foundary-agent /content/bin/foundary-agent
   ```
3. **在 Colab 启动 `foundary-agent` 后台守护**：
   > **关键参数约束（已核对 `foundary/cmd/agent/main.go` 与 `pkg/api/types.go`）**：
   > - `--source` 仅允许 `bare-metal | autodl | k8s | vast-ai`（传 `colab` 会被校验拦截报 400）；Colab 节点请传 `--source=bare-metal` 并用 `--labels='{"env":"colab","cuda":"12.6"}'` 标记。
   > - 必须加 **`--allow-host-exec`**（Colab 容器无 Docker Daemon，允许宿主机子进程执行）。
   > - 必须加 **`--enable-mesh=false`**（Colab 无内核 WireGuard `/dev/net/tun`；内网连接复用 §2.2–§2.3 Headscale userspace）。
   > - 必须通过环境变量文件注入 **`AGENT_SECRET`**（`chmod 600`），禁止命令行 `--secret` 传参暴露在 `ps` 列表。
   > - 设置 **`--alive-file=/tmp/foundary-alive`** 避免 `/var/run/foundry` 权限问题。

   ```bash
   # 先把 AGENT_SECRET 写入临时环境文件后启动（勿入库）
   colab exec -s gpu-dev --env AGENT_SECRET="${AGENT_SECRET}" <<'PY'
   import os, pathlib, stat
   p = pathlib.Path("/tmp/foundary-agent.env")
   p.write_text(f"AGENT_SECRET={os.environ['AGENT_SECRET']}\n")
   p.chmod(0o600)
   PY

   colab ssh -s gpu-dev -- bash <<'EOF'
   set -euo pipefail
   chmod +x /content/bin/foundary-agent
   set -a; source /tmp/foundary-agent.env; set +a
   GPU_MODEL=$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader 2>/dev/null | head -n1 | xargs || echo "unknown")
   NODE_NAME="colab-${COLAB_USER:-gpu}-$(hostname -s)"

   nohup setsid /content/bin/foundary-agent \
     --server=https://foundary.dervgen.com \
     --name="${NODE_NAME}" \
     --source=bare-metal \
     --provider=agent \
     --allow-host-exec \
     --enable-mesh=false \
     --alive-file=/tmp/foundary-alive \
     --labels="{\"env\":\"colab\",\"cuda\":\"12.6\",\"gpu\":\"${GPU_MODEL}\"}" \
     >/tmp/foundary-agent.log 2>&1 </dev/null &
   sleep 3
   tail -n 20 /tmp/foundary-agent.log
   EOF
   ```
4. 启动后可在 `https://foundary-console.dervgen.com` 查看节点在线状态与 GPU 心跳；若需把 Colab 节点挂接进渲染链路，可按需在同一节点运行对接 `https://render-farm.dervgen.com` 的 worker（遵守 `fulgur` 与 `caelum-core` 分进程隔离）。

---

## 3. Git 访问方式配置（GitHub 与 GitLab）

### 3.1 GitHub 访问方式（海外骨干直连，免 SSH Key）
Colab 位于海外 Google 骨干网络，直连 GitHub HTTPS 畅通，**无需在 Colab 配置 SSH Key**（遵循 `google-colab-and-drive-standards.md` §5.3）。严禁将 Token 硬编码进 `.git/config` URL：

- **方式 A：单次无痕克隆（推荐，沿用 `synapse/setup_colab.sh` `http.extraheader` 模式）**：
  ```bash
  # 在 Colab 内通过环境变量 GITHUB_TOKEN（或 userdata.get('GITHUB_TOKEN')）克隆私有仓
  AUTH_B64="$(printf 'x-access-token:%s' "${GITHUB_TOKEN}" | base64 | tr -d '\n')"
  git -c "http.extraheader=Authorization: Basic ${AUTH_B64}" \
    clone --depth 1 https://github.com/dervgen/<repo>.git /content/<repo>
  ```
- **方式 B：持久化拉取/推送（`~/.git-credentials` + `gh` CLI）**：
  通过 `colab exec --env GITHUB_TOKEN=...` 注入后写入 `0600` `~/.git-credentials`（`https://x-access-token:${GITHUB_TOKEN}@github.com`）配合 `git config --global credential.helper store`，或直接用 `GITHUB_TOKEN=... gh repo clone dervgen/<repo>` / `gh pr create`。

### 3.2 GitLab 访问方式（`gitlab.com` 或自建内网 GitLab）
- **方式 A：HTTPS + Personal Access Token / Deploy Token（推荐）**：
  ```python
  # 本地保存为 configure_git_creds.py，执行：
  # colab exec -s gpu-dev --env GIT_HOST=gitlab.com --env GIT_USER=oauth2 --env GIT_TOKEN=<pat> -f configure_git_creds.py
  import os
  import subprocess

  host = os.environ["GIT_HOST"]
  token = os.environ["GIT_TOKEN"]
  user = os.environ.get("GIT_USER", "oauth2")  # GitLab PAT 用 oauth2；Deploy Token 用对应用户名；GitHub 用 x-access-token

  cred_file = os.path.expanduser("~/.git-credentials")
  line = f"https://{user}:{token}@{host}\n"
  existing = open(cred_file, encoding="utf-8").read() if os.path.exists(cred_file) else ""
  if line not in existing:
      with open(cred_file, "a", encoding="utf-8") as f:
          f.write(line)
  os.chmod(cred_file, 0o600)
  subprocess.run(["git", "config", "--global", "credential.helper", "store"], check=True)
  ```
  - **内网自建 GitLab（经 Headscale 访问）**：在 `userspace-networking` 模式下仅针对 GitLab 域名启用 SOCKS5h 代理，不影响公网：
    ```bash
    GIT_HOST="gitlab.dervgen.internal"   # 替换为实际 GitLab 域名
    git config --global "http.https://${GIT_HOST}/.proxy" "socks5h://127.0.0.1:1055"
    # 若使用私有 CA 证书（严禁全局关闭 sslVerify）：
    # git config --global "http.https://${GIT_HOST}/.sslCAInfo" "/content/ca.crt"
    ```
  - 拉取仓库：`git clone "https://${GIT_HOST:-gitlab.com}/<group>/<repo>.git" "/content/<repo>"`

- **方式 B：SSH Key 访问（适合读写推送与子模块）**：
  1. 上传受限 Deploy Key：`colab upload -s gpu-dev ./id_ed25519_gitlab /root/.ssh/id_ed25519_gitlab`
  2. 配置 `~/.ssh/config` 并测试连通性：
```bash
colab ssh -s gpu-dev -- bash <<'EOF'
set -euo pipefail
GITLAB_HOST="gitlab.com"     # 自建内网 GitLab 可改为内网域名或 100.64.x.x
GITLAB_PORT="22"
mkdir -p ~/.ssh && chmod 700 ~/.ssh
chmod 600 ~/.ssh/id_ed25519_gitlab

cat >> ~/.ssh/config <<CFG
Host ${GITLAB_HOST}
  HostName ${GITLAB_HOST}
  Port ${GITLAB_PORT}
  User git
  IdentityFile ~/.ssh/id_ed25519_gitlab
  IdentitiesOnly yes
  StrictHostKeyChecking accept-new
CFG
# 若目标为 Headscale 内网 GitLab（userspace-networking 模式），在该 Host 块下追加：
#   ProxyCommand tailscale --socket=/var/run/tailscale/tailscaled.sock nc %h %p

ssh-keyscan -p "${GITLAB_PORT}" "${GITLAB_HOST}" >> ~/.ssh/known_hosts 2>/dev/null || true
ssh -T "git@${GITLAB_HOST}" || true
EOF
```

---

## 4. 会话收尾清理（防扣费、防凭据与节点残留）

任务结束后按顺序清理远端敏感配置、停止后台进程、注销 Headscale 节点、销毁 Colab VM 并核验账单状态：
```bash
# 1. 在 Colab 会话内删除临时 Drive OAuth / Git 凭据并退出 agent/tailscale
colab --auth=adc exec -s gpu-dev -f cleanup_vm.py   # unlink /content/.rclone_drive.conf 等
# 若使用 SSH / Headscale：
# colab ssh -s gpu-dev -- "pkill -f foundary-agent || true; fusermount -u /content/drive_work 2>/dev/null || true; rm -f ~/.git-credentials ~/.ssh/id_ed25519_gitlab /tmp/foundary-agent.env /tmp/rclone.conf /content/.rclone_drive.conf /tmp/drive-sa.json; tailscale --socket=/var/run/tailscale/tailscaled.sock logout || true"

# 2. 停机销毁 Colab VM 并验证零残留计费会话
colab --auth=adc stop -s gpu-dev
colab --auth=adc sessions   # 确认: [colab] No active sessions found on server.
colab --auth=adc usage      # 确认: Active assignments: 0 且 Usage rate: 0.00/hr
```
同时记得清理 `ubuntu24` 上的临时工作区（`rm -rf /tmp/*_stage* /root/work/workspaces/<user>/<task>`）以免撑爆 `ubuntu24` 根分区。

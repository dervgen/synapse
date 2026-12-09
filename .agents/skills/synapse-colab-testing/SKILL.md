---
name: synapse-colab-testing
description: >-
  Synapse 在 Google Colab 云端 GPU 节点（T4 / T4 High-RAM / L4 / A100）上进行全量测试、真实 Wan 2.1 GPU 冒烟、E1–E7 实卡去 Mock 实验（`colab_runner.py --mode real-gpu`）与离线-vs-HTTP Serving 实卡 Parity/CUDA VRAM LRU 压测（`run_serving_parity_suite.py`）的权威操作与排障指南。
  采用「Ubuntu 编译打包（aether_*.so cp312 + wheels + datasets）→ colab upload 到 Colab /content/venv312（Python 3.12 ABI 对齐）→ 双账号两次登录（colab --auth=adc 算力账号 + rclone authorize drive 特定模型库账号按需拉取）→ pytest 分段与 run_gpu_smoke.py 实测 → colab stop 停机核验」标准闭环工作流。
  当需要在 Google Colab 云端实例上验证 synapse 全量单测、GPU 推理与 LoRA 微调时使用。
---

# Synapse Google Colab 云端全量测试与真卡验证指南

> 本技能为 DervGen 生态 **Layer 2.5 算法中枢 `synapse`** 在 **Google Colab 云端 GPU 节点**上执行全量测试、真实模型 GPU 冒烟 (`run_gpu_smoke.py --fgpp-dir --strict-real`)、E1–E7 实卡去 Mock 闭环 (`colab_runner.py --mode real-gpu --exp all`, 要求 `mock_fallbacks_used == []`) 与离线-vs-HTTP Serving 实卡 Parity/CUDA VRAM LRU 压测 (`run_serving_parity_suite.py --mode real-gpu --json`) 的标准操作规程。通用 `colab-cli` 与双账号认证规程请参阅 [google-colab-environment](../google-colab-environment/SKILL.md)。

---

## 一、核心架构与铁律（Ubuntu Build → Copy → Drive Pull → Colab Run）

1. **严禁在 Colab 编译 C++ / Bazel**：所有 `@aether//python:*` C++20 扩展（`aether_geo.so`、`aether_metrics.so`、`aether_compress.so` 等 9 个 `.so`）和 Python wheel（`synapse`、`aether-traceboard`）一律在 **`ubuntu24` 隔离工作区**编好并验证 `ldd`，再随仓库快照与 Golden 数据集打包上传 Colab。
2. **Python 3.12 (`cp312`) ABI 强制对齐**：Colab 宿主机 Kernel 默认为 Python **3.13**，而 `aether` Bazel 编译输出绑定 **CPython 3.12 ABI**。Colab 侧必须先建 `/content/venv312`（`uv venv --python 3.12 /content/venv312`）并将 Ubuntu `.so` 拷入其 `site-packages`，所有测试通过 `/content/venv312/bin/python` 运行。
3. **双账号两次登录严格分离**：
   - **第 1 次登录（Colab 算力账号）**：用隔离 `CLOUDSDK_CONFIG` 完成 `gcloud auth application-default login`（需全选含 `cloud-platform` 权限），并通过 `colab --auth=adc` 启停 VM；
   - **第 2 次登录（Google Drive 模型库账号）**：本地运行 `rclone authorize drive` 独立授权持有 `/dervgen/data/models/`（全库 100 模型 / ~304 GB）的账号，仅上传 `/content/.rclone_drive.conf` (`chmod 600`) 并在 Colab 按需 `rclone copyto` 所需模型到 `/content/models/`。
4. **停机与敏感配置清理铁律**：结束前删除 `/content/.rclone_drive.conf`，外部执行 `colab --auth=adc stop -s <name>` 并检查 `colab sessions` 返回 `No active sessions found`、`Active assignments: 0`。

---

## 二、Synapse 任务 Runtime 选型与避坑

| 任务类型 | 推荐 Runtime | 实测资源 / 注意事项 |
| :--- | :--- | :--- |
| **快速单测 + 基础 GPU 冒烟** | `T4`（建议付费账号） | 16 GB VRAM / 12 GiB RAM；注意 `0.00 CU` 免费 T4 约 ~14 分钟可能被抢占回收 (`404/401`)。 |
| **全量 `-m slow` + 真实 Wan2.1 1.3B 全管线** | **`T4 --high-mem`** 或 **`L4` / `A100`** | `T4 --high-mem` 实测为 **8 vCPU / 50 GiB RAM / 236 GiB 磁盘**，可稳定容纳 ~22.7 GB `umt5-xxl` `text_encoder`（标准 12 GiB T4 会 OOM）；若 `L4`/`A100` 返回 `Service Unavailable`，自动降级至 `T4 --high-mem`。 |
| **Turing T4 精度选择** | `float16`（避开 `bfloat16`） | T4 无原生 BF16 Tensor Core，`bfloat16` 走慢速回退（Wan2.1 约 ~34.2s/step）；50 步推荐在 L4/A100 上跑，T4 用 `run_gpu_smoke.py`（2 步）约 ~38s 完成。 |

---

## 三、端到端标准操作流程 (SOP)

### 3.1 阶段 1：在 `ubuntu24` 编译与打包（Zero Build on Colab）

```bash
# 1. 初始化隔离工作区（同级平铺 synapse + aether，严禁直改公共基线）
bash /root/work/dervgen/all-overview/workenv/ubuntu24/init_user_workspace.sh \
  --user=<user> --task=colab-build --repo=synapse --deps=aether

# 2. 编译 aether Python 3.12 扩展（注意直接指定顶层 .so 目标以从远程缓存取回文件；默认继承 /etc/bazel.bazelrc 的 /root/work/cache/bazel）
cd /root/work/workspaces/<user>/colab-build/aether
source ../activate.sh
bazel build \
  //python:aether_geo //python:aether_metrics //python:aether_spectra \
  //python:aether_animation //python:aether_compress //python:aether_scene \
  //python:aether_ecs //python:aether_profile //python:aether_pal //python:aether_asset_ir \
  //python/aether_py:aether_py
ldd bazel-bin/python/aether_geo.so   # 确认仅依赖 libc / libm / libgcc_s

# 3. 打包 synapse / traceboard wheels + git archive + 数据集（约 ~28 MiB）
mkdir -p /tmp/stage/{wheels,native,repo}
cd /root/work/workspaces/<user>/colab-build/synapse
uv build --wheel --out-dir /tmp/stage/wheels .
uv build --wheel --out-dir /tmp/stage/wheels ../aether/traceboard/python
cp ../aether/bazel-bin/python/*.so /tmp/stage/native/
cp -r ../aether/python/aether_py /tmp/stage/native/
git archive --format=tar HEAD | tar -x -C /tmp/stage/repo
cp /root/work/datasets/synapse/synapse_colab_bundle_v1.tar.gz /tmp/stage/
tar -czf /tmp/synapse_colab_payload.tar.gz -C /tmp/stage wheels native repo synapse_colab_bundle_v1.tar.gz

# 4. Ubuntu CPU 基线快速核验后回传本地，然后清理 ubuntu24 临时盘
```

### 3.2 阶段 2：完成两次独立登录（按顺序执行）

1. **第 1 次登录（Colab 算力账号）**：
   ```powershell
   $env:CLOUDSDK_CONFIG = "$env:USERPROFILE\.config\gcloud-colab-paid"
   cmd /c "set CLOUDSDK_CONFIG=$env:CLOUDSDK_CONFIG&& gcloud auth application-default login 2>&1"
   $env:GOOGLE_APPLICATION_CREDENTIALS = "$env:CLOUDSDK_CONFIG\application_default_credentials.json"
   colab --auth=adc usage
   ```
2. **第 2 次登录（特定 Google Drive 模型账号）**：
   ```powershell
   rclone authorize "drive"
   # 将捕获到的 JSON token 保存为 ./scratch/rclone_drive.conf ([gdrive] type=drive scope=drive token=...)
   # 先在本地查 INDEX.json / 目标目录大小，避免误拉全库 304 GB
   rclone --config ./scratch/rclone_drive.conf ls gdrive:dervgen/data/models/video_gen/wan2_1
   ```

### 3.3 阶段 3：创建 Colab 实例、上传产物并拉取所需模型

```powershell
# 1. 创建 GPU 会话（带 L4/A100 -> T4 --high-mem -> T4 降级）并上传 payload 与凭据
colab --auth=adc new -s synapse-gpu --gpu T4 --high-mem
colab --auth=adc upload -s synapse-gpu .\rclone_drive.conf /content/.rclone_drive.conf
colab --auth=adc upload -s synapse-gpu .\synapse_colab_payload.tar.gz /content/synapse_colab_payload.tar.gz

# 2. 通过 colab exec -f setup_and_pull.py 在 Colab 执行：
#    - 解压 payload -> /content/synapse_stage 与 /content/datasets/synapse
#    - uv venv --python 3.12 /content/venv312 并安装依赖 + Ubuntu wheels + *.so
#    - apt-get install -y rclone && chmod 600 /content/.rclone_drive.conf
#    - rclone copyto --drive-chunk-size 64M 选择性拉取核心模型：
#      * video_gen/wan2_1/wan2_1_t2v_1_3b.safetensors (5.3G)
#      * 3d_recon/trellis/trellis_image_large.safetensors (1.2G)
#      * foundation/sam2/sam2_hiera_base_plus.pt (309M)
#      * foundation/dinov2/dinov2_vits14_pretrain.pth (85M)
```

### 3.4 阶段 4：单文件 Wan2.1 Diffusers 组装与全量测试执行

Google Drive 的 `wan2_1_t2v_1_3b.safetensors` 为单文件权重（825 个原生键，不含 `model_index.json` / `vae` / `text_encoder`）。若要跑真实 `WanPipeline`：

```python
from pathlib import Path
import diffusers, torch
from huggingface_hub import hf_hub_download, snapshot_download

ckpt = Path("/content/models/video_gen/wan2_1/wan2_1_t2v_1_3b.safetensors")
wan_dir = Path("/content/models/wan2_1_diffusers")
tr_dir = wan_dir / "transformer"
tr_dir.mkdir(parents=True, exist_ok=True)
hf_hub_download("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", filename="transformer/config.json", local_dir=str(wan_dir))

backbone = diffusers.WanTransformer3DModel.from_single_file(
    str(ckpt), config=str(tr_dir / "config.json"), torch_dtype=torch.bfloat16
)
backbone.save_pretrained(str(tr_dir))

snapshot_download(
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    local_dir=str(wan_dir),
    ignore_patterns=["transformer/*", "assets/*", "examples/*", "*.png", "*.jpg", "*.JPG"],
)
```

随后在 `/content/venv312/bin/python` 下运行以下验证（`-f test_script.py` 并流式转发子进程 stdout）：
1. **GPU 与适配器核心回归**：`pytest tests/test_gpu_smoke.py tests/test_colab_runner.py tests/test_wan_adapter.py tests/test_wan_lora_wiring.py -v`（58 项）。
2. **全量 pytest 分段回归（232+ 个测试文件 / 2,422+ 项收集用例）**：
   - 快速集：`pytest tests -m "not slow" -q --timeout=120 --tb=short`（约 ~28s）
   - 慢速集：`pytest tests -m slow -q --timeout=180 --tb=short`（8 核 High-RAM 上约 ~136s）
3. **E1–E7 Golden FGPP 验证**：`python scripts/run_cpu_verification.py --dataset-root /content/datasets/synapse --report-out /content/reports/cpu_verify.json`。
4. **4 阶段真实 Wan2.1 + LoRA GPU 冒烟**：`python scripts/run_gpu_smoke.py --wan-model-path /content/models/wan2_1_diffusers --fgpp-dir /content/datasets/synapse/track_b_fulgur/course_102_pbr_17f --strict-real --timeout-sec 360 --output-json /content/reports/gpu_smoke_real_wan.json --json`（T4 High-RAM 上约 `~38s` 完成，峰值显存 `~13.73 GB`）。

### 3.5 阶段 5：清理与停机释放

```powershell
# 1. VM 内清理 /content/.rclone_drive.conf
# 2. 外部彻底停机并核验零活跃实例
colab --auth=adc stop -s synapse-gpu
colab --auth=adc sessions   # -> [colab] No active sessions found on server.
colab --auth=adc usage      # -> Active assignments: 0
```

### 3.6 `ReconBench-v1` 3D 重建实测与两代 8 模型校准（NVIDIA L4 / A100 / T4 High-RAM）

完整 24 资产 6 梯度 × 两代 8 模型（Gen-1: **Microsoft TRELLIS v1** / **Hunyuan3D-2mini-Turbo** / **TripoSG 1.5B** / **VisualHull-SDF**；Gen-2 SOTA: **Hunyuan3D-2mv 4-View** / **ByteDance Hi3DGen** / **MS TRELLIS.2-4B** / **Meta VGGT-1B**）× 4 配方 = **384 组评测 + 25 张对比/误差热力图 + 7 段 360° MP4 转盘视频**的详细操作规程与依赖避坑已独立沉淀至 **[synapse-recon-bench](../synapse-recon-bench/SKILL.md)**、**[benchmarks/recon_bench/README.md](../../../benchmarks/recon_bench/README.md)**（排行榜 SSOT）与 **[docs/recon-bench-testing-guide.md](../../../docs/recon-bench-testing-guide.md)**。要点速查：
- **推荐 Runtime**：Gen-1 推荐 `--gpu L4`（24 GB VRAM，全量 384 组约耗时 30 分钟 / **`2.41 CU`**），Gen-2 SOTA（如 `TRELLIS.2-4B + FlexGEMM + CuMesh`）推荐 `--gpu A100`；降级至 `T4 --high-mem` 时全线使用 `float16`。
- **统一 SSOT 评测脚本**：仅在 Colab 输出原始 `.npz/.obj` 预测，统一交由 `scripts/run_recon_bench_from_predictions.py` 走前置 3 资产健康门禁与 M87 同口径计算。
- **单测双模式验证**：Colab `/content/venv312` 加载 Ubuntu 原生 `aether_geo.so` 后，执行 `pytest -n auto -q tests/test_recon_bench_*.py ...` 14 套 `ReconBench-v1` 单测达 **49/49**（含 `test_recon_hardening_m87.py` 共 **54/54**；全部 22 个 `tests/test_recon_*.py` 共 **162/162**）。

---

## 四、常见踩坑点与已知边界清单

| 异常现象 | 根因定位 | 标准化对策 / 现状说明 |
| :--- | :--- | :--- |
| **`aether_*.so` 导入报 ABI/符号错或未命中** | Colab 宿主机 Kernel 为 Python 3.13，而 Ubuntu Bazel 编出的是 `cp312` 扩展 | 必须新建 `/content/venv312`（`uv venv --python 3.12`）并将 `.so` 放进 3.12 `site-packages` |
| **`run_gpu_smoke.py` 对 `.safetensors` 报 `exit 30`** | `WanPipeline.from_pretrained` 要求 Diffusers 目录（含 `model_index.json`、`vae/`、`text_encoder/`） | 按 §3.4 用 `from_single_file` + `snapshot_download(..., ignore_patterns=["transformer/*"])` 组装目录 |
| **标准 12 GiB T4 加载 `WanPipeline` OOM** | `umt5-xxl` `text_encoder` 占 ~22.7 GB 权重 | 使用 `--gpu T4 --high-mem`（50 GiB RAM）或 `L4`/`A100` |
| **`colab_runner.py` 在 T4 上单步 `34.2s/it`** | T4 无原生 BF16 Tensor Core，且 `colab_runner` 默认 `bfloat16` + 50 步 | T4 快验改用 `scripts/run_gpu_smoke.py`（2 步 ~38s），或代码显式在 T4 切 `float16` |
| **`0.00 CU` 免费 T4 ~14 分钟报 `404/401`** | 免费层临时算力被服务端回收 | 切换有算力余额的 Colab 账号，关键实验及时落盘检查点 |
| **`Cannot find patch_embed on transformer`** | Diffusers `WanTransformer3DModel` 属性名为 `patch_embedding` 而非 `patch_embed` | 在 `wan_diffusers.py` 兼容探测 `patch_embedding` 后即可消除警告 |
| **`test_benchmark_assets.py` / `test_gradscaler_created_for_fp16` / `test_pr200_3dgs` 失败** | 上游存在 HF 401 未豁免回退、`GradScaler` 用例未将模型 `.cuda()`、`aether_compress` Draco ΔPSNR≈0.908 | 属于真实代码/阈值待修项，跑测报告中应如实单列，不得放宽断言掩盖 |
| **Microsoft `TRELLIS` 报缺 `flexicubes` / `kaolin` / `mslk`** | `flexicubes` 为 git 子模块；稀疏注意力需 `xformers` + `cu132` `mslk`；`flexicubes.py` 仅引用 `kaolin.utils.testing.check_tensor` | 执行 `git submodule update --init --recursive`，装 `mslk --index-url https://download.pytorch.org/whl/cu132`，稠密设 `ATTN_BACKEND=sdpa`、稀疏走 `xformers`，注入 3 行 `kaolin` shim（详见 `synapse-recon-bench`） |
| **`TripoSG` 启用 `flash_extract_geometry` 产出全 `NaN` 网格** | 稀疏八叉树未访问体素被置为 `NaN`，直接送入 `skimage.marching_cubes` 会扩散 NaN | 推理时显式传 `use_flash_decoder=False, dense_octree_depth=7, hierarchical_octree_depth=7`，稳定产出 100% 有限网格 |
| **`colab exec` 偶发 `RuntimeError: Connection was lost.`** | WebSocket 握手瞬断或长时间无 stdout 刷新 | 将长任务拆分为多阶段并按资产写 `.npz` 检查点断点续跑，同时在子进程流式 `print(..., flush=True)` 保活 |

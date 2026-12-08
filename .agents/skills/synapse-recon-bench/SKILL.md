---
name: synapse-recon-bench
description: >-
  ReconBench-v1（SYN-RFC-0071）3D 模型重建全量评测基准与前后处理消融测试实战指南。涵盖 24 资产 6 梯度白模多视角构建、
  ubuntu24 双模式单测（原生 aether_geo.so + 纯 Python 回退 49/49）、Google Colab NVIDIA A100/L4/T4 两代共 8 模型
  （Gen-2 SOTA: MS TRELLIS.2-4B、Tencent Hunyuan3D-2mv 4-View、ByteDance Hi3DGen、Meta VGGT-1B；
  Gen-1: TRELLIS v1、Hunyuan3D-2mini-Turbo、TripoSG 1.5B、VisualHull-SDF）
  384 组全量实卡推理 SOP、各模型专属依赖与前处理边距避坑、以及带高清对比图/3D 误差热力图/360° H.264 转盘视频的
  HTML 报告生成与 NEG-RB01~07 防作弊门禁。在运行 3D 重建模型对比、前后处理消融或维护 ReconBench-v1 时使用。
---

# ReconBench-v1 3D 模型重建评测与消融测试技能 (`SYN-RFC-0071`)

> 本技能规范 **`ReconBench-v1`**（对标 `MotionBench-v1`）在 `ubuntu24`（CPU/双轨单测与快速门禁）及 **Google Colab GPU（NVIDIA L4 / A100 / T4 High-RAM）** 上的全流程测试、四模型实卡评测、前后处理消融与图文/视频报告生成操作。通用 Colab CLI 与双账号鉴权参阅 [google-colab-environment](../google-colab-environment/SKILL.md) 与 [synapse-colab-testing](../synapse-colab-testing/SKILL.md)。

---

## 一、核心模块与资产地图

| 类别 | 路径 | 职责说明 |
| :--- | :--- | :--- |
| **清单与门禁契约** | `python/synapse/bench/recon_bench.py` | 6-Tier 资产清单、SPDX 商用白名单 (`NEG-RB01`)、`SimHash64` 防撞 (`NEG-RB02`)、硬门禁 (`NEG-RB06`)、`ReconBenchScorecard` 与基线 Delta (`0`/`40`) |
| **白模多视角渲染器** | `python/synapse/bench/whitebox_rig.py` | 7 套 Y-up 相机阵（`distance_multiplier=3.2` + 视场角包围球零裁边兜底）、`rig_eval_novel_12v` ($\ge 20^\circ$ 隔离 `NEG-RB03`)、自动拓扑焊接程序化 GT 网格（`aether_geo.so` 一致性）、D65 三点白模/法线软光栅 |
| **3D 精确配准** | `python/synapse/inspect/mesh_align_3d.py` | 24 轴八面体 + PCA 粗配准 + 多起点裁剪 Umeyama `SE(3)`/`Sim(3)` ICP + 精确点到三角形面精配（`G-RB03 <= 0.5 mm`） |
| **双轴指标与五维评分** | `python/synapse/metrics/recon_fidelity.py` | Axis-1 精确点到面 GT 对比（Chamfer/HD95/F@1%/F@2%/Normal/IoU）、隔离新视角视觉指标、Tier-E 人体解剖 ROI/对称性/比例/RFC-0044 底线、Axis-2 独立网格拓扑与 `Visual-JEV`（`OQ-RB-02` 粘土过滤、`NEG-RB05` Tier-0 不可覆盖）、五维 0–100 综合评分 |
| **可插拔前处理** | `python/synapse/recon/preprocess.py` | `ReconStageContext`、7 个经典 CV 阶段（含精确同步更新针孔内参的 `alpha_crop_center`）+ 5 个 fail-closed 神经去光/超分阶段（无 GPU 侧车退 `30`） |
| **多模型适配器** | `python/synapse/recon/bench_adapters.py` | 对齐 `STUDIO_MODEL_PROFILES` 的统一适配器注册表（`trellis`, `trellis2`, `hunyuan3d`, `triposg`, `instantmesh`, `visual_hull_sdf`, `replay`），支持 `commercial_only` 拦截 (`NEG-RB01`) 与 `transport` 回调注入 |
| **可插拔后处理与配方** | `python/synapse/recon/postprocess_pipeline.py`<br>`benchmarks/recon_bench/recipes_v1.yaml` | `@aether//geo` `MeshOpt-Pipe`（40° 二面角特征边锚定 Taubin 平滑、多部件碎片阈值防误删人体四肢、QEM 简化）、Judge-Solver Hybrid H1/H3、6 套标准配方 |
| **评测引擎、报告与调度** | `python/synapse/bench/recon_runner.py`<br>`python/synapse/bench/recon_report.py`<br>`scripts/run_recon_bench.py`<br>`scripts/run_recon_bench_nightly_gpu.py` | 统一多模型×多配方执行引擎、零 CDN HTML 消融仪表盘（五维 SVG 雷达/Delta 矩阵/趋势图）、Traceboard `.tbevt` 导出、`synapse bench recon` CLI、`recon_bench_eval` Pipeline Stage 与 Colab 无状态调度器 (`NEG-RB07`) |
| **黄金目录与基线** | `benchmarks/recon_bench/{gt_asset_catalog,manifest_v1,fast_replay_fixtures,baseline_v1}.json` | `v1.1.0` 24 个真实高精度全商用 SPDX 资产（12 Khronos + 7 Blender Studio CC0 人体/头/手/骨骼 + 871K Dragon / 346K Armadillo / 69K Bunny / Teapot，Drive `gt_hires_v2/` 归档，CI 支持 `--procedural-only` 回退） |

---

## 二、分层测试矩阵与执行命令

### 2.1 `ubuntu24` Tier-1 双模式单测与静态门禁（每次修改必跑）

> **铁律**：必须同时在「加载原生 `aether_geo.so`」与「纯 Python 回退」两种模式下验证全部 14 套共 **49 项** `ReconBench-v1` 核心单测（连同 `tests/test_recon_hardening_m87.py` 共 **54 项**；全部 22 个 `tests/test_recon_*.py` 共 **162 项**）全绿，杜绝原生与 Python 拓扑计数漂移。

```bash
# 隔离工作区（严禁修改 /root/work/dervgen/*）
cd /root/work/workspaces/<user>/<task>/synapse
VENV=/root/venv-synapse/bin

RECON_TESTS=(
  tests/test_recon_bench_schema.py
  tests/test_recon_align_and_metrics.py
  tests/test_recon_intrinsic_and_pillars.py
  tests/test_recon_bench_catalog.py
  tests/test_recon_whitebox_renderer.py
  tests/test_recon_parity_and_replay.py
  tests/test_recon_preprocess_stages.py
  tests/test_recon_bench_adapters.py
  tests/test_recon_postprocess_ablation.py
  tests/test_recon_bench_runner.py
  tests/test_recon_bench_report.py
  tests/test_recon_bench_cli.py
  tests/test_recon_bench_nightly_gpu.py
  tests/test_recon_bench_anticheat.py
)

# 1. Lint / Format / Mypy strict / Import DAG / Doc links
"$VENV/ruff" check python/synapse/bench/recon_*.py python/synapse/bench/whitebox_rig.py \
  python/synapse/inspect/mesh_align_3d.py python/synapse/metrics/recon_fidelity.py \
  python/synapse/recon/preprocess.py python/synapse/recon/bench_adapters.py \
  python/synapse/recon/postprocess_pipeline.py scripts/*recon_bench*.py "${RECON_TESTS[@]}"
"$VENV/mypy" --strict --follow-imports=silent python/synapse/bench/recon_*.py \
  python/synapse/bench/whitebox_rig.py python/synapse/inspect/mesh_align_3d.py \
  python/synapse/metrics/recon_fidelity.py python/synapse/recon/preprocess.py \
  python/synapse/recon/bench_adapters.py python/synapse/recon/postprocess_pipeline.py \
  scripts/*recon_bench*.py "${RECON_TESTS[@]}"
"$VENV/python" tools/import_dag_guard.py --check
"$VENV/python" scripts/check_doc_links.py

# 2. 原生 aether_geo.so 模式 (49/49; 含 M87 5 项共 54/54)
PYTHONPATH=python:../aether/bazel-bin/python "$VENV/pytest" -n auto -q "${RECON_TESTS[@]}" tests/test_recon_hardening_m87.py

# 3. 纯 Python 回退模式 (49/49; 含 M87 5 项共 54/54)
PYTHONPATH=python "$VENV/pytest" -n auto -q "${RECON_TESTS[@]}" tests/test_recon_hardening_m87.py
```

### 2.2 日常与定时调度入口

| 层级 | 命令 | 覆盖范围 | 退出码 |
| :--- | :--- | :--- | :--- |
| **PR 极速门禁 (`<30s`)** | `just recon-bench-fast` | Tier A 4 资产 × 2 配方 + HTML 报告 | `0` / `40` |
| **每日 CPU 确定性回放** | `just recon-bench-replay` | 全量 24 资产 × 回放/经典多视角基线 | `0` / `20` / `40` / `60` |
| **CLI JSON 契约** | `synapse bench recon --mode fast --renderer fulgur --json` | 单步无状态 CLI，纯 JSON stdout | `0` / `10` / `20` / `30` / `40` / `60` |
| **Colab GPU 调度预览/执行** | `python scripts/run_recon_bench_nightly_gpu.py --suite nightly-6 --dry-run --json` | `nightly-6` (6 核心资产) / `weekly-all` (24 资产) | `0` / `20` / `30` / `40` / `60` |

---

## 三、Colab GPU 四模型全量实测 SOP（NVIDIA L4 / T4 High-RAM）

推荐优先申请 **`--gpu L4`（24 GB VRAM，单次全量 384 组评测 + 25 图 + 7 视频仅耗 ~`2.41 CU`）**，按 `L4 → A100 → T4 --high-mem` 降级；严格遵守 **Ubuntu 编好 `aether_*.so` (`cp312`) + wheels 打包上传 → Colab `/content/venv312` 零编译运行**。

### 3.1 四大模型专属环境与实测避坑清单

| 模型 | 权重来源与体积 | L4 单次耗时 / 峰值显存 | 必配运行时依赖与关键避坑 |
| :--- | :--- | :--- | :--- |
| **Microsoft `TRELLIS-image-large` (MIT)** | HF `microsoft/TRELLIS-image-large`（仅拉 `pipeline.json`, `ckpts/ss_*`, `ckpts/slat_flow_img_*`, `ckpts/slat_dec_mesh_*`，`2.6 GB`） | `~6.0s` / `10.5 GB` | 1. 克隆后须 `git submodule update --init --recursive` 拉取 `flexicubes`；<br>2. 装预编译 `spconv-cu126`、`open3d`、`xformers` 与匹配的 `mslk --index-url https://download.pytorch.org/whl/cu132`；<br>3. 设 `ATTN_BACKEND=sdpa`、`SPCONV_ALGO=native`，并将 `trellis/modules/sparse/__init__.py` 保持 `ATTN = 'xformers'`；<br>4. 注入 3 行 `kaolin.utils.testing.check_tensor` shim（免编译 Kaolin），从本地 `pipeline.json` 裁剪未用的 `gs`/`rf` 解码器，传 `formats=["mesh"]`；<br>5. 输入须为 **黑底 Alpha 乘积 RGB (`518×518`)**；输出为 Z-up，由 `align_mesh_to_gt` 24 轴八面体自动对齐 Y-up。 |
| **Tencent `Hunyuan3D-2mini-Turbo`** | Drive `gdrive:dervgen/data/models/3d_recon/hunyuan3d_2mini`（仅 `--include` `*-turbo/*.fp16.safetensors` + `config.yaml`，`4.0 GB`） | `~4.6s` / `4.48 GB` | 1. 装预编译 `pymeshlab`；<br>2. 显式 `dtype=torch.float16`（尤其在 T4 上严禁 `bfloat16`）；<br>3. `num_inference_steps=6`, `octree_resolution=128`, `num_chunks=12000`；<br>4. 输入为 **白底 RGB (`512×512`)**；原始网格 ~5–20 万面，评测前可用 C++ `pymeshlab` QEM 压至 `12,000` 面（亚毫米误差）。 |
| **VAST AI `TripoSG 1.5B` (MIT)** | Drive `gdrive:dervgen/data/models/3d_recon/triposg`（`7.5 GB`） | `~7.9s` / `5.14 GB` | 1. 装 `typeguard`；<br>2. 推理务必传 **`use_flash_decoder=False`, `dense_octree_depth=7`, `hierarchical_octree_depth=7`**（规避 `flash_extract_geometry` 稀疏空体素 `NaN` 导致 `marching_cubes` 顶点全 NaN）；<br>3. `torch_dtype=torch.float16`，输入为 **白底 RGB (`512×512`)**；<br>4. **关键边距特征**：TripoSG 训练时假设宽留白，**严禁对高瘦人体做紧凑 `alpha_crop_center`**（会导致截腿幻觉，应使用原始宽边距或 `pad_ratio >= 0.25`）。 |
| **Classical `VisualHull-SDF` (Apache-2.0)** | 内建纯 CPU 向量化 | `~0.15s` / CPU | 8 核并行 `reconstruct_visual_hull_cpu(..., grid_res=42)`；叠加 `full_classical` 后流形率由 `54.2% → 100.0%`。 |

### 3.1B Next-Gen SOTA 四模型专属环境与实测避坑（A100-40GB / CUDA 13.0）

| 模型 | 权重来源与体积 | A100 均速 / 显存 | 必配运行时依赖与关键避坑 |
| :--- | :--- | :--- | :--- |
| **Tencent `Hunyuan3D-2mv-Turbo` (真 4 视角)** | Drive `gdrive:dervgen/data/models/3d_recon/hunyuan3d_2mv` (`tencent/Hunyuan3D-2mv`, `hunyuan3d-dit-v2-mv-turbo`) | `6.0s` / `5.4 GB` | 1. 输入字典 `{"front", "left", "back", "right"}` 4 张白底正交图，`octree_resolution=256`, `num_inference_steps=6`；<br>2. 在 `transformers >= 5.x` 下需修补 `hy3dgen/shapegen/pipelines.py` 将 DINOv2-SwiGLU 旧权重键（`.attention.attention.{query,key,value}` / `.mlp.weights_in`）重映射到新版 `q/k/v_proj` 与 `gate_proj/up_proj`；<br>3. 综合 **76.71**、人体 **91.12**、100% 流形（`post_meshopt_game`），全场 #1。 |
| **ByteDance `Hi3DGen` (MIT 单视角冠军)** | HF `Stable-X/trellis-normal-v0-1` + `Stable-X/yoso-normal-v1-8-1` | `4.8s` / `14.1 GB` | 1. 需对新版 `diffusers` 注入模块别名 `sys.modules["diffusers.models.controlnet"] = diffusers.models.controlnets.controlnet`；<br>2. 建软链 `yoso-normal-v1-8-1 -> yoso_normal`；白模 RGBA 经精确白底 Alpha 合成后传 `data_type="indoor"` 调 `StableNormal_turbo`（避开 `BiRefNet` fp16 报错）；<br>3. 配合 `post_meshopt_game` 达 **73.94**（`+4.60`）、100% 流形，MIT 协议最优。 |
| **Meta / Oxford `VGGT-1B` (12 视角前馈)** | Drive `gdrive:dervgen/data/models/3d_recon/vggt_1b` (`facebook/VGGT-1B`) | `6.8s` / `9.6 GB` | 1. 8–12 张多视角白模图前馈预测稠密点云 + 前景 Alpha 掩码过滤 + Open3D Screened Poisson (`depth=8`)；<br>2. 原始 Poisson 仅 4.2% 流形，**必接 `post_meshopt_game`**（流形提至 95.8%、Tier-C 高亏格 **73.92** #1）；<br>3. 纯无纹理对称基础几何（`R01`/`R02`）存在对应点退化，真实复杂资产零背面幻觉。 |
| **Microsoft `TRELLIS.2-4B` (MIT 4B O-Voxel)** | Drive `trellis2_4b` + HF `Comfy-Org/TRELLIS.2` 公开 `dino_v3_vit_l.safetensors`（免 gated 审批） | `9.1s` / `2.77 GB` | 1. **严禁使用 `SPARSE_CONV_BACKEND=spconv`**（会静默崩坏 `shape_dec_next_dc` 仅输出残片、得分 47.22）；必须在匹配宿主机 `nvcc` 版本（如 `cu130`）下以 `-std=c++20` 编译官方 **`o-voxel` + `FlexGEMM` + `CuMesh`** 三件套；<br>2. **必锁 `transformers==4.57.6`**（原生 `DINOv3ViTModel` 保留 `rope_embeddings`，加载 `missing=0/unexpected=0`，彻底根治 `5.x` 下的 `R08/R13` 扁平画框坍缩）；<br>3. **`CuMesh` 清理链（简化前后均跑 `repair_non_manifold_edges + unify_face_orientations`）** 可将表面粗糙度降 **19 倍**（`0.580 → 0.031`）、同口径分跃升 **`68.54 → 74.77`（`+6.23`）**，`pre_classical` 达 **`CD 8.71 mm / F@1%=0.744 / 2D-IoU=0.798`**（仅 `2.77 GB` 显存）。 |

### 3.2 SSOT 统一评测入口与 3 资产前置冒烟门禁 (`PLAN-M87`)

> **严禁在 Colab 侧重写评测循环或 HTML 模板**（否则易引发配方漂移、漏跑 Pillar 2 新视角或指标列错位）。标准流程为：
1. **Colab 仅做薄推理 + 前置冒烟**：每模型先跑 3 个代表资产（`R08`、`R14`、`R15`）落盘至 `<pred_dir>/<model_id>/<asset_id>_raw.npz`，立即运行：
   ```bash
   python scripts/run_recon_bench_from_predictions.py \
     --predictions-dir /content/recon_sota/raw_preds \
     --models hunyuan3d_2mv,hi3dgen,vggt_1b,trellis2 \
     --preflight-only --json
   ```
   若捕获 `surface_roughness_var > 0.35`（如 `TRELLIS.2` 缺 `CuMesh` 或误走 `spconv`）或 `bbox_flatness < 0.03`（扁平画框坍缩），门禁立即以退出码 `40` 拦停，避免浪费 A100 算力。
2. **放量推理 + 仓内 SSOT 全量评测**：通过前置冒烟后跑完 24 资产，调用 `scripts/run_recon_bench_from_predictions.py`（去掉 `--preflight-only`），由仓内 `run_recon_bench` 严格按 `recipes_v1.yaml` 执行前后处理、对称双向 `Sim(3)` 配准、必选 Pillar 2 隔离新视角评测、Median/P90 统计与多模型叠加雷达 HTML 仪表盘。

### 3.2B 分阶段断点续跑与防断连规范

为防止 `colab exec` 长耗时或偶发 websocket 瞬断导致重跑，全量 24 资产测试必须拆为 3 个可断点续跑的阶段（每资产推理完成即写 `.npz` 落盘，并持续 `print(..., flush=True)` 保活）：
1. **Stage 1**：并行构建 24 资产白模多视角与 `≥20°` 隔离新视角（验证 `border_clipped == 0/24`）→ 跑完 `TRELLIS`（48 次）与 `Hunyuan3D-2mini`（48 次）；
2. **Stage 2**：跑完 `TripoSG`（48 次）与 `VisualHull-SDF`（48 次）→ 8 核并行完成全部 **384 组** `Sim(3)` ICP + 双轴评测并写 `scorecards_v1.json` 与 16 份 Traceboard `.tbevt`；
3. **Stage 3**：8 核并行渲染 **24 张六栏多模型对比 PNG** + **前后处理 3D 表面误差热力图 PNG** + **6 段分梯度五栏 360° H.264 `yuv420p` MP4 转盘视频** + **汇总展示 MP4** → 生成零 CDN 交互式 `recon_bench_report.html` → `rclone copy` 归档至 `gdrive:dervgen/work/recon_bench_runs/<run_id>/` → `colab download` 回传本地。

### 3.3 强制清理与零计费核验 (`NEG-RB07`)

无论测试成功或中断，收尾必须依次执行：
1. 删除远端 `/content/.rclone_drive.conf` 与本机临时 `rclone_drive.conf`；
2. 外部执行 `colab --auth=adc stop -s <session>`；
3. 核验 `colab --auth=adc sessions` 返回 `No active sessions found` 且 `colab --auth=adc usage` 返回 `Active assignments: 0`、`Usage rate: 0.00/hr`。

---

## 四、七大防作弊硬门禁速查 (`NEG-RB01 ~ NEG-RB07`)

| 编号 | 规则 | 触发行为 |
| :--- | :--- | :--- |
| **`NEG-RB01`** | 数据集 SPDX 商业白名单 + `--commercial-only` 拦截非商用模型（如 `hunyuan3d`） | 退出码 `10` |
| **`NEG-RB02`** | `SimHash64` 几何防撞（最小汉明距离门禁），防训练集泄漏 | 退出码 `60` |
| **`NEG-RB03`** | 隔离评测视角 `rig_eval_novel_12v` 与全部 6 套输入相机阵最小夹角 `>= 15°`（实测 `20.2°`） | 退出码 `10` |
| **`NEG-RB04`** | GPU 神经模型 / 神经前处理阶段缺失侧车或 `transport` 时严格 Fail-Closed，严禁静默降级假绿 | 退出码 `30` |
| **`NEG-RB05`** | `Visual-JEV` 视觉洁净度绝不可覆盖 Tier-0 非流形/损坏拓扑失败 | 硬门禁拦截 (`40`) |
| **`NEG-RB06`** | 开放曲面资产（`topology_policy="open_surface_allowed"`，如 `R09`/`R11`）豁免水密强制并保留真实边界 | 校验 `open_boundary_preserved` |
| **`NEG-RB07`** | Colab GPU 作业无论成功失败均在 `try...finally` 内清除 `rclone` 凭据、执行 `colab stop` 并审计 `usage` | `test_recon_bench_nightly_gpu.py` 锁死 |

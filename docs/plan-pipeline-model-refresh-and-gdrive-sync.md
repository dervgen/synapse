---
type: Implementation
plan_id: "PLAN-0236-SYNAPSE"
ecosystem_plan: "PLAN-0236"
title: "Synapse 全链路候选模型升级、许可边界纠偏与 Google Drive 资产同步实施计划"
description: "基于 2026-12-12 主干与 Google Drive 实盘盘点，对齐 Qwen 4（Qwen4-35B-A3B Apache-2.0 / Qwen4-Max）、MiniMax（M4 / M3.1-Flash / M3 / H3）、DeepSeek（V4.1-Flash-1017 / V4-Flash-Vision-Exp / V4-Pro-0813 MIT）、Wan 2.2 与 Direct3D-V3/Kimodo/AllTracker 等候选模型，关闭 synapse 与 foundary 之间的 HF 401 幻觉仓库与许可漂移，并规划 Google Drive 模型池与 INDEX v2.0.0 收口。"
tags: [synapse, plan, models, gdrive, foundary, qwen4, minimax, deepseek, wan2_2, license, colab, benchmark]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-28"
stale_after: 2027-06-12T00:00:00Z
related_repos: [synapse, foundary, all-overview]
sources:
  - resource: "../ARCHITECTURE.md"
    title: "Synapse 系统架构与跨文档对齐总纲 (SSOT)"
  - resource: "IMPLEMENTATION_PLAN.md"
    title: "Synapse 全景可落地工程实施总计划"
  - resource: "INDUSTRY_TRACKING_AND_TRENDS.md"
    title: "Synapse 行业前沿追踪、趋势演进与架构启示录"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
---
# Synapse 全链路候选模型升级、许可边界纠偏与 Google Drive 资产同步实施计划 (`PLAN-0236`)

> **跨仓主档关联**：生态级多仓编排与 PR 队列主档见 `all-overview/docs/tasks/plan-0236-pipeline-model-refresh-and-gdrive-sync.md`（`PLAN-0236` · `status: active`，遵守跨仓 `WIP <= 5` 限额）；云端实盘清册见 `all-overview/docs/assets/google-drive-live-inventory.md` 与 `all-overview/workenv/google-colab/manifests/drive_models_index.json`。
>
> **基线对齐日期**：`2026-12-28`（对齐 `synapse v9.1` 收口基线：`43` 注册 Stage、`46` Serving 服务、`10` Schema；`PR-236-02` [`#707`] 与 `PR-236-03` [`foundary#332`] 已彻底清零残余 HTTP-401 仓并恢复 `wham`/`multi_hmr`/`buddi` 的 `Track-R` 隔离，`PR-236-04` 已完成 `Qwen 4`、`Qwen3-VL`、`DeepSeek-V4.1`、`MiniMax-M4/M3/H3`、`Wan 2.2`、`Kimodo`、`Direct3D-V3`、`AllTracker`、`Z-Image-Turbo` 代码注册与 `workenv/google-colab/models.json v2.0.0` 双轨刷新；Stage 2 纯 CPU Colab 云盘拉取与实卡 `Tier-G` 评测保持 `UNVERIFIED` 待执行）。

---

## 1. 背景与截至 `2026-12-12` 已完成项 vs 现存硬缺口

自 `2026-12-09` 发起管线模型盘点以来，生态代码与云盘侧已落地大量收敛动作，但**模型元数据、许可边界与最新基座接入仍存在三类未闭环硬缺口**：

### 1.1 已完成前置收敛（不再重复派单）
1. **Serving 收敛与死模型清理 (`foundary#252/#267/#271` & `synapse v8.1.3`)**：`foundary` 已对齐 `43/43` 项 `SERVING_SERVICES`、`--service` 传参、移除 `dust3r`/`metric3d-v2`/`cotracker3`/`intrinsic-image` 并封堵 `decloth`，Go 侧已将 HY-Motion 仓库修正为 `tencent/HY-Motion-1.0`。
2. **Google Drive 先期大规模入库（`2026-12-10` · `gcp-build-01`）**：`gdrive:dervgen/data/models/` 由 `528` 文件 / `521.94 GiB` 跃升至 **`951` 文件 / `647.71 GiB` / `135` 个模型子目录**，一次补齐 `google/gnm-v3`、`mediapipe/face_landmarker.task`、`hy_motion_1_0`（清理 `.cache`）、`kimodo`、`sam2_1`、`dinov2`/`dinov2_base`、`clip_vit_base_patch32`/`large_patch14`、`qwen3_8b`、`umt5_xxl`、`birefnet_v2`、`map_anything_apache`、`hi3dgen`、`trellis`、`trellis2_4b`、`metric3d`、`da3_small`、`alltracker`、`triposf`、`meshanything_v2`、`direct3d_v3`、`step1x_3d`、`mv_adapter`、`marigold_iid` 与 `pbrfusion4`（全部 `0` `.part`）。

### 1.2 当前仍阻塞与漂移的实锤缺口
1. **HF `HTTP 401` 无效仓库与代码漂移残余**：
   - `synapse` 侧：`python/synapse/models/profiles.py`（`:504,:522` 仍写 `Tencent-Hunyuan/HY-Motion-1.0`，`:127` 与 [quadforge_tracks.py](../python/synapse/training/quadforge_tracks.py) `:115` 仍写 `microsoft/TRELLIS.2-large`）；[profiles.py](../python/synapse/models/profiles.py)（`:211` `Wan-AI/Wan4-Open`、`:225` `nvidia/DiffusionRenderer`、`:1014` `nvidia/DiffusionRenderer-Cosmos-7B`、`:1028` `buaacyw/MeshAnythingV2`）均返回 `HTTP 401`；[python/synapse/bridge/_foundary_models.py](../python/synapse/bridge/_foundary_models.py) `:292` 仍保留已退役 `cotracker3` 引用；[orchestrator.py](../python/synapse/recon/domains/orchestrator.py) `:232,:510` 与 `tests/test_couture_e2e_bench.py:77` 仍引用无对应 Serving 服务的 `"hair_strand_comm"`。
   - `foundary` 侧：`foundary/internal/service/serving_recipes.go` 仍残留 `Wan-AI/Wan4-Open`、`microsoft/TRELLIS.2-large`、`nvidia/DiffusionRenderer` 与 **`deepseek-ai/DeepSeek-V4`**（实为 `HTTP 401`，真实官方开源系列为 `DeepSeek-V4.1-Flash` / `V4-Flash` / `V4-Pro`），且 `DriveModelSubpath` 仍包含旧 `data/3d/...` 路径而非 `gdrive:dervgen/data/models/` 实盘路径。
2. **双边许可审计漂移（商用风险）**：
   - `foundary#252` 将 `wham` / `multi_hmr` / `buddi` 统一上调为 `CommercialAllowed=true`（见 `foundary/internal/service/serving_recipes_test.go:551-555`），与非商用源码/模型权重约束及 `synapse` 严格双轨隔离要求冲突；`foundary` 仍将 `qwen2.5-vl-72b` 标为 `Apache-2.0`/`CommercialAllowed=true`；Drive 新入库的 `birefnet_v2` 虽为 `MIT` 权重，但其上游数据集 `DIS5K-TR` 含非商用溯源条文，微调入库前须隔离标注。
3. **Google Drive 清单版本冻结与候选新模型缺口**：
   - 云盘根目录 `INDEX.json` 仍停留在 **`v1.5.0`**（`100` 条，`2026-11-12`）；`all-overview` 的 `drive_models_index.json`（`v1.7.0` `126/126`）遗漏了已实盘落地的 `actor_dynamics/kimodo`，并将 `minimax_h3_image` / `tencent_hunyuan_image` 错指向 `texture_gen/...`（实盘位于 `data/3d/textures/{minimax,hunyuan_image}/`）。
   - 视频与世界模型生成目录（`video_gen/`）仍缺少 **Wan 2.2**（`Wan2.2-TI2V-5B` / `T2V-A14B` / `I2V-A14B` / `S2V-14B` / `Animate-2-14B` / `Wan-Dancer-14B`）与 **`Robbyant/lingbot-world`**；多模态与推理大底座目录缺少 **`Qwen/Qwen4-35B-A3B[-FP8]`**、`Qwen3-VL-*`、`DeepSeek-V4.1-Flash-1017` / `DeepSeek-V4-Pro-0813`、`Z-Image-Turbo` / `FLUX.1-schnell`。
4. **推理镜像兼容性**：`foundary/internal/service/serving_recipes.go` 当前 `vllm/vllm-openai` 容器镜像版本（`v0.8.5`）早于 **Qwen 4**（`2026-12-08`，Gated DeltaNet + MoE PLE 架构）与 `DeepSeek-V4.1`，引入前需在 Colab/Serving 侧同步验证推理容器版本。

---

## 2. 最新开源与商用闭源大模型实盘核验矩阵 (`2026-12-12`)

所有 HuggingFace 模型与许可标签均于 **`2026-12-12`** 实盘调用官方 API 核验，严禁混同闭源博客权重与公开许可证仓：

### 2.1 阿里千问 Qwen 4（`千问4`）与通义视觉/视频/图像生态（`Apache-2.0` 主力商用）

| 模型标识 / 系列 | 发布/更新日期 | 参数与核心架构 | 官方许可 | 拟接入 Pipeline 环节与角色 | 自托管 / 同步策略 |
|---|---|---|---|---|---|
| **`Qwen/Qwen4-35B-A3B`** & **`-FP8`** | `2026-12-08` | ~35B 总参 / ~3.8B 激活 MoE + PLE + **Gated DeltaNet / Sparse Attention**，**1M 上下文**，**原生文本+图像+视频多模态** | **`Apache-2.0`**（商用✅ / 训练✅） | **P0 多模态总控导演 & 3D/视频统一 VLM Critic**：升级 `Visual-JEV` / `FaceJevCritic`、长视频分镜质检、WGP-Geo 反推指令与 `SceneIR` 规划（与 `Qwen3-VL` 并行实测） | **纳入 Drive `foundation/qwen4_35b_a3b_fp8/`**；同步升级 Serving `vllm`/`transformers` 容器基线 |
| **`Qwen4-Max`**（API） | `2026-11-16` | ~2.4T 总参 / 71B 激活 MoE，1M 上下文，原生多模态 | **闭源 API**（商用`cloud_http`✅ / 禁反哺训练❌） | **P1 云端高难度分镜规划 & 重难点 Critique**：仅注册 `CLOUD_CLOSED_PROVIDERS`（`gpu_slots_allocated=0`） | 严禁写入本地 Drive 权重表与 LoRA/RSI 训练集 |
| **`Qwen3-VL-{8B,30B-A3B,32B}-Instruct`** | `2025–2026` | 多尺度视觉语言基础模型 | **`Apache-2.0`**（商用✅） | **现有 T4/L4/A100 轻量可落盘 VLM**：补位单卡 T4/L4（16–24GB）无法直载 35B PLE 场景下的本地视觉评分 | 分档拉取 `8B` / `30B-A3B` 至 Drive `foundation/` |
| **`Wan-AI/Wan2.2-{TI2V-5B,T2V-A14B,I2V-A14B,S2V-14B,Animate-2-14B,Wan-Dancer-14B}`** | `2025-08`–`2026-08` | 5B 轻量 + 14B MoE (`A14B`) + 音频驱动 (`S2V`) + 角色动驱 (`Animate-2`, `Wan-Dancer`) | **`Apache-2.0`**（商用✅） | **视频生成与世界重建主干演进**：替换/并列 `Wan 2.1`，重点评估 `TI2V-5B`（L4 友好）与 `Animate-2-14B-Distilled`（人物动作对齐） | 纳入 Drive `video_gen/` P0/P1 拉取队列 |
| **`Robbyant/lingbot-world`** | `2026` | 开放世界连续交互视频模型 | **`Apache-2.0`**（商用✅） | **长程交互镜头探索**：`Spatia` 空间记忆长视界对照基线 | 列入 Track-B 扩展评测队列 |
| **`Tongyi-MAI/Z-Image-Turbo`** & **`Qwen/Qwen-Image-{2512,Edit-2509}`** | `2025–2026-01` | 高速生图与精准指令编辑 | **`Apache-2.0`**（商用✅） | **开源 4K/2K 纹理修复 & `GenTex-Bench` 对照**：配合 `FLUX.1-schnell` 构建全商用 PBR 盲区补全基线，对标闭源 `Nano Banana 3` | 拉取 `Z-Image-Turbo` 至 Drive `texture_gen/` |

### 2.2 MiniMax 最新模型家族（`M4` / `M3.1-Flash` / `M3` / `H3` / `Music3`）与合规隔离

| 模型标识 / 系列 | 发布/HF 状态 | 核心定位与能力 | 官方许可（实盘核验） | 拟接入环节与严格边界 |
|---|---|---|---|---|
| **`MiniMax-M4`** | `2026-12` 发布；**HF 无 `MiniMaxAI/MiniMax-M4` 官方开放权重**（仅第三方蒸馏实验项） | 2.74T 总参 / 66B 激活，1M 上下文，MSA2，Forge V2.0 | **闭源商用 API / 未开源权重** | 仅作 `cloud_http` 推理候选（`CLOUD_CLOSED_PROVIDERS`，`gpu_slots_allocated=0`，`training_allowed=False`），严禁虚构本地权重或接入 RL 蒸馏 |
| **`MiniMaxAI/MiniMax-M3`** / **`M3-MXFP8`** / **`MiniMaxAI/MiniMax-M3.1-Flash`** | `2026-10`–`11`（HF `MiniMaxAI/` 已发布） | 旗舰 Agent/代码推理 MoE 与高速 Flash 变体 | `license:other`（`minimax-community` 非标准开源协议） | **Track-R（隔离研究/待法务签核）**：暂不进入 `commercial_allowed=True` 默认生产路线；待社区协议商用条款人工签核后再决定是否晋升 |
| **`MiniMaxAI/MiniMax-H3`** & **`MiniMax-H3-Image[-PE]`** | `2026-11-10`–`24`（HF 已发布） | 新一代视频生成 (`H3`) 与图像/质感生成 (`H3-Image`) | `license:other`（`minimax-h3-community-license-agreement`） | **Drive `data/3d/textures/minimax/` 现有权重对齐 + Track-R 对照**：保留在 Track-R 与 `Eval-Parity` 对标；严禁未经授权流入商用产品导出链 |
| **`MiniMaxAI/MiniMax-Music3`** / **`MiniMax-M1-{40k,80k}`** | `2026-10` (`Music3`) / `2025-07` (`M1`) | 音频配乐 (`Music3`)；上代开源长文本推理 (`M1`: `Apache-2.0`) | `Music3` 无标准 SPDX 标签；`M1` 为 `Apache-2.0` | `Music3` 作评估参考（与 `SYN-RFC-0083` 非语言生理音频隔离）；商用音频主干维持 `Stable Audio Open` / 自研管线 |

### 2.3 DeepSeek 最新模型家族（`V4.1-Flash` / `V4-Flash-Vision-Exp` / `V4-Pro` / `OCR-2` · 全系 `MIT` / `Apache-2.0`）

> **事实澄清（`2026-12-12` HF 官方号直查）**：`deepseek-ai` 官方库中**不存在 `DeepSeek-R2`**，且旧配置所写的 `deepseek-ai/DeepSeek-V4` 返回 **`HTTP 401`**。真实已发布的最新官方可商用权重如下：

| 模型标识 / 系列 | HF 更新日期 | 核心特性 | 官方许可 | 拟接入 Pipeline 环节与角色 |
|---|---|---|---|---|
| **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** & **`DeepSeek-V4.1-Flash`** | `2026-10-16` / `2026-11-10` | V4 系列最新高速主力分支（兼顾长链路规划与工具调用吞吐） | **`MIT`**（商用✅ / 训练✅） | **P0 替换无效 `DeepSeek-V4`**：作为纯文本/结构化 JSON 规划、`WGP-Geo` 脚本合成与多卡/云端 Serving 高吞吐基座 |
| **`deepseek-ai/DeepSeek-V4-Flash-Vision-Exp`** | `2026-09-01` | Flash 视觉多模态实验分支 | **`MIT`**（商用✅） | **VLM 备选实验轨**：用于对照 `Qwen4-35B-A3B` 与 `Qwen3-VL` 在视觉质检/反投拆解中的性价比 |
| **`deepseek-ai/DeepSeek-V4-Pro-0813`** & **`DeepSeek-V4-Pro`** | `2026-06-22` / `2026-08-13` | V4 高精度旗舰推理 | **`MIT`**（商用✅） | 复杂物理诊断、大规模 `CommandIR` 归因与高质量 synthetic rubric 生成（API 或多卡节点） |
| **`eagle3_*` / `dflash_*` / `dspark_*`** & **`DeepSeek-OCR-2`** | `2026-06-28` / `2026-02-03` | 投机解码加速头（`Qwen3`/`Gemma4` 兼容）；技术图纸 OCR (`Apache-2.0`) | `OCR-2`: **`Apache-2.0`**；投机权重待逐仓补全协议字段 | `DeepSeek-OCR-2` 辅助 `SYN-RFC-0077` 工程蓝图尺寸/标注重建；`dflash`/`eagle3` 作为推理加速可选项 |

---

## 3. Pipeline 分环节候选模型终态路由表

| Pipeline 环节 | 生产商用主轨 (`Track-A/B · Commercial=True`) | 实验 / 非商用对照轨 (`Track-R · Restricted/API`) | Google Drive 实盘与待补状态 (`2026-12-12`) |
|---|---|---|---|
| **① 分镜规划 / VLM Critic / Blueprint 解析** | `Qwen/Qwen4-35B-A3B-FP8` (`Apache-2.0`) · `Qwen3-VL-{8B,30B-A3B}` (`Apache-2.0`) · `DeepSeek-V4.1-Flash-1017` (`MIT`) · `DeepSeek-OCR-2` (`Apache-2.0`) · `Qwen3-8B` | `Qwen4-Max` (`cloud_http`) · `MiniMax-M4` (`cloud_http`) · `MiniMax-M3/M3.1-Flash` (`minimax-community`) · `DeepSeek-V4-Flash-Vision-Exp` (`MIT`, 实验晋升评估中) · `Gemini / NB3` | `qwen3_8b` ✅；待补 **`Qwen4-35B-A3B-FP8`、`Qwen3-VL`、`DeepSeek-V4.1-Flash-1017`** |
| **② FGPP 引导视频 & 世界模型** | `Wan2.1-T2V-{1.3B,14B}` · **`Wan2.2-{TI2V-5B,T2V-A14B,I2V-A14B,Animate-2-14B,S2V-14B}`** · `Robbyant/lingbot-world` · `Wan-Dancer-14B`（均 `Apache-2.0`） | `MiniMax-H3` (`license:other`) · `Seedance / Kling / Sora 2 / Veo` (`cloud_http`) | `Wan2.1` 部分分片 ✅；缺 **`Wan 2.2` 全家桶、`VACE/FLF2V`、`lingbot-world`** |
| **③ 前馈/生成式 3D 重建 (`ReconBench`)** | **`tencent/HY-3D` / `Hunyuan3D-2mini-Turbo`** · **`microsoft/TRELLIS.2-4B`** (`MIT`) · **`Hi3DGen`** · **`Direct3D-V3`** (`MIT`, `shape_transformers_{512,1024,1536}`) · `TripoSG` / `TripoSF` · `Step1X-3D` (`Apache-2.0`) | `MeshAnythingV2`（修正自 `buaacyw`→`VAST-AI`）· 非商用 `VGGT` 对比权重 | **`direct3d_v3` / `trellis2_4b` / `hi3dgen` / `triposf` / `step1x_3d` / `meshanything_v2` 全✅** |
| **④ 深度 / 相机位姿 / 点追踪 / 抠像** | `MapAnything-Apache` (`Apache-2.0`) · **`AllTracker`**（替换 `cotracker3`）· `SAM 2.1` (`Apache-2.0`) · `DINOv2` (`Apache-2.0`) | `Metric3D` / `DA3-Small`（NC/研究核验）· `BiRefNet-V2`（`MIT` 权重，`DIS5K-TR` 溯源标记） | **`map_anything_apache` / `alltracker` / `sam2_1` / `metric3d` / `da3_small` / `birefnet_v2` 全✅** |
| **⑤ PBR 贴图 / 4K 盲区 / 人脸 (`FaceTex`)** | `Google GNM-v3` (`Apache-2.0`) · `MediaPipe FaceLandmarker` (`Apache-2.0`) · **`Z-Image-Turbo`** (`Apache-2.0`) · **`FLUX.1-schnell`** (`Apache-2.0`) · `Qwen-Image-2512/Edit-2509` · `Marigold-IID` (`Apache-2.0`) | `Nano Banana 3` (`cloud_http`, 商用推理可/禁训练) · `FLUX.1-dev` (NC) · `MiniMax-H3-Image[-PE]` (`license:other`) · `MV-Adapter` / `PBRFusion4` | `gnm-v3` / `mediapipe` / `face_parsing` / `mv_adapter` / `marigold_iid` / `pbrfusion4` / `flux1-dev` ✅；待补 **`Z-Image-Turbo` / `FLUX.1-schnell`** |
| **⑥ 动作生成 (`MotionBench` / `HY-Motion`)** | **`NVIDIA Kimodo (SOMA-30/77)`**（`NVIDIA Open Model License`, 商业可用✅）· `tencent/HY-Motion-1.0`（`Tencent Community License` + 地域限制护栏） | `WHAM` / `Multi-HMR` / `BUDDI`（**修正恢复为非商 `CommercialAllowed=False`**） | **`kimodo` (`1.06 GiB`) ✅ · `hy_motion_1_0` (`5.63 GiB`) ✅** |

---

## 4. 实施工作包拆解（对接生态 `PLAN-0236` · `8` 张严格单仓原子卡）

本仓实施与上游 `all-overview` / `foundary` 协同推进，严格执行 `1 PR = 1 Repo`（具体排期与门槛见 `all-overview/docs/tasks/plan-0236-pipeline-model-refresh-and-gdrive-sync.md`）：

1. **`synapse` 主干纠偏与候选登记 (`PR-236-02` + `PR-236-04`)**：
   - 修复 [profiles.py](../python/synapse/models/profiles.py)（`Tencent-Hunyuan` → `tencent`、`TRELLIS.2-large` → `TRELLIS.2-4B`、`buaacyw` → `VAST-AI`、`Wan4-Open` / `nvidia/DiffusionRenderer*` 清理与替换）、[quadforge_tracks.py](../python/synapse/training/quadforge_tracks.py)、[_foundary_models.py](../python/synapse/bridge/_foundary_models.py)（删除死 `cotracker3`）及 [orchestrator.py](../python/synapse/recon/domains/orchestrator.py) / 测试中残留 `"hair_strand_comm"`。
   - 在 [provider_router.py](../python/synapse/orchestration/provider_router.py) / [profiles.py](../python/synapse/models/profiles.py) 中同步登记 **`Qwen/Qwen4-35B-A3B[-FP8]`**（`Apache-2.0`, `commercial_allowed=True`）、**`Qwen4-Max` / `MiniMax-M4`**（`cloud_http`, `gpu_slots_allocated=0`, `training_allowed=False`）、**`MiniMax-M3`/`M3.1-Flash`/`H3`/`H3-Image`**（`minimax-community` Track-R 隔离）、**`DeepSeek-V4.1-Flash-1017`/`V4-Flash-Vision-Exp`/`V4-Pro-0813`/`OCR-2`**（`MIT`/`Apache-2.0`）、**`Wan 2.2` / `Kimodo` / `Direct3D-V3` / `AllTracker` / `Z-Image-Turbo`**，并恢复 `wham`/`multi_hmr`/`buddi` 非商用拦截。
   - 同步更新 [`workenv/google-colab/models.json`](../workenv/google-colab/models.json)（从 `v1.1.0` 仅覆盖 `Wan 2.1 + GNM + DINOv2 + MediaPipe` 演进至双档 `Wan 2.2 TI2V-5B / A14B` + `Qwen3-VL / Qwen4-35B-A3B-FP8` 可选表）与 Colab 手册。
2. **`foundary` Recipes 对齐与容器基线升级 (`PR-236-03` + `PR-236-06`)**：
   - 清除 `foundary/internal/service/serving_recipes.go` 全部 `HTTP 401` 仓（含 `deepseek-ai/DeepSeek-V4` → `DeepSeek-V4.1-Flash-1017`、`Wan-AI/Wan4-Open` → `Wan2.2`、`TRELLIS.2-large` → `TRELLIS.2-4B`、`nvidia/DiffusionRenderer`），修复 `wham`/`multi_hmr`/`buddi`/`qwen2.5-vl-72b` 商用误标与单测 `serving_recipes_test.go`，对齐 `DriveModelSubpath` 至 `gdrive` 实盘并升级支持 Qwen 4 Gated DeltaNet 的 `vllm` 镜像版本。
3. **`all-overview` 清单校准与纯 CPU Colab 补齐 (`PR-236-05` + `PR-236-07` + `PR-236-08`)**：
   - 将 `2026-12-10` 26 目录实盘错贴的 `"PLAN-0206"` 标签统一更正为 `PLAN-0236`；修正 `kimodo`、`minimax_h3_image`、`tencent_hunyuan_image` 清单路径与 `birefnet_v2` 数据集溯源说明。
   - 经纯 CPU Colab 拉取 **Qwen4-35B-A3B-FP8**、**Qwen3-VL**、**DeepSeek-V4.1-Flash-1017**、**Wan 2.2** 系列、**lingbot-world**、**Z-Image-Turbo**、**FLUX.1-schnell** 至 Google Drive，生成全库 **`INDEX.json v2.0.0`** 与 `drive_models_index.json v1.8.0` 并执行全量静态与 Colab 验证签收。

---

## 5. 防作弊与合规验收红线 (`NEG-0236-01..05`)

1. **`NEG-0236-01`（Zero `401`/Phantom Repo）**：CI/单测必须联网或对照离线 HF 校验锁定字典，严禁任何指向 `HTTP 401`/`404` 幻觉仓库的 ID 留存在 `profiles.py`、`serving_recipes.go` 或 `drive_models_index.json`。
2. **`NEG-0236-02`（License & Provenance Guard）**：`MiniMax-M3/M3.1-Flash/H3/H3-Image`（`license:other`）、`wham`/`multi_hmr`/`buddi` 严禁进入 `CommercialAllowed=true` 列表；`Qwen4-Max`/`MiniMax-M4`/`Nano Banana 3` 等 `cloud_http` 输出无条件锁定 `training_allowed=False`；`BiRefNet-V2` 标注 `DIS5K-TR` 溯源边界。
3. **`NEG-0236-03`（Disk/Index 1:1 Truth）**：Drive 清单更新必须先经 `rclone` 核验 `0` `.part`/`.tmp` 文件并同步写入根目录 `INDEX.json v2.0.0`，严禁仅改表不写盘或保留遗漏条目（如 `kimodo`）。
4. **`NEG-0236-04`（Container ABI / Attention Guard）**：启用 `Qwen4-35B-A3B` 等新架构（Gated DeltaNet / PLE / MXFP8）的 Serving Recipe 必须标注实测通过的 `vllm`/`transformers` 最低镜像 tag，禁止用旧容器启动新架构导致运行时崩溃。
5. **`NEG-0236-05`（Tier-G Real Inference Honesty）**：所有 `L3` 榜单升级须在 Colab/GPU 实卡上以真权重跑完代表子集且 `"mock_fallbacks_used": []`，否则仅标记 `L2 / draft` 计划态，严禁假绿签收。

---
type: Guide
title: "Synapse (神经突触)"
description: "AI-Based 3D Asset Pipeline Core (3D Reconstruction, AI Mocap/Auto-Rig, LLM/VLM Direct 3D Modeling, Neural PBR & 3D Eval) for Film & Games."
tags: [synapse]
status: active
last_revised: 2026-12-13
stale_after: 2027-11-19T00:00:00Z
---
# Synapse (神经突触)

> **面向电影与游戏生产的 AI 原生 3D 资产构建流水线算法核（Python 算法 SDK、无状态推理容器 Worker 与 3D 资产评测基准）**  
> AI-Based 3D Asset Construction Pipeline Core, Stateless GPU Worker Runtime & Evaluation Suite for Film and Games.

---

## 1. 核心定位与生态边界

**`synapse`** 位于 DervGen 生态 **Layer 2.5**，核心目标是**面向电影、游戏等工业生产，构建基于前沿 AI 进展的 3D 资产构建流水线算法核心**（详见 [v9.0 目标架构设计](docs/design-synapse-v9-ai-3d-asset-core.md) 与 [PLAN-0239 改造计划](docs/plan-synapse-ai-3d-asset-core-rearchitecture.md)）：

- **AI 3D 资产流水线算法核心（`synapse` 主责）**：聚焦 AI 3D 模型重建与原生/部件级生成（`TRELLIS.2-4B` / `Direct3D-V3` / `Hi3DGen` / `MapAnything` / `MeshAnythingV2`）、AI 运动捕捉/动作生成与自动绑骨（`AllTracker` / `Kimodo` / `HY-Motion` / `UniRig`）、LLM/VLM 大模型直接 3D 建模（`WGP-Geo` + `Qwen4` / `DeepSeek-V4.1`）、写实数字人神经去光照与 OpenPBR 贴图（`Google GNM-v3` / `Marigold-IID`），以及 `Visual-JEV` AI 3D 质检、Best-of-N 与 3D RLVR 后训练；
- **综合调用下层经典确定性核（不重复造传统算法轮子）**：传统经典的几何修复/精确布尔/重拓扑/UV/LOD/烘焙、骨骼 IK/Motion Matching、物理仿真（Jolt/VBD-XPBD）、ACEScg 色彩与实时/离线渲染核统一归属 Layer 0–2 的 **`aether` / `fulgur` / `caelum-core`**，`synapse` 在流水线中按需编排调用；
- **消费统一语义中间语言（`wgp`）**：描述**场景、空间定位、镜头、世界设定与情节**的中间语言库由 Layer 0.5 **`wgp`** 统一承载，`synapse` 大模型直接建模与场景资产构建消费其规范；
- **工具外置与无状态编排**：全部交互式 3D 编辑工具、视口、审阅面板、MCP 会话控制与 HITL 审批统一归属 **`forgekit` 及其上层工坊宿主**（`grand-studio` [已依 RFC 0152 整合原 `asset-forge` / `scene-forge` / `avatar-stage` / `film-studio` / `loreforge` 为 `packages/workshop-*`] / `kalpa`）；`synapse` 仅作为无状态 Python SDK / 单步 `JobBundleWorker` CLI 与受控于 Go `foundary` 的单卡推理侧车（`dervgen_serving`）运行，**绝不自建常驻 Python 业务服务**。

---

## 2. AI + 经典混合 3D 资产构建流水线全景（4 条核心流水线）

```mermaid
flowchart LR
    A["① 多模态输入与语义意图\n单图/多视角/视频/文本/wgp 中间语言"] --> B["② AI 核心 3D 资产构建\nA: AI 3D 重建与原生生成\nB: AI 动捕/自动绑骨/数字人 PBR\nC: LLM/VLM 大模型直接建模"]
    B --> C["③ 经典确定性算法融合\n@aether//geo 重拓扑/UV/LOD/烘焙\n@aether//animation 零滑步 IK\nfulgur/caelum-core PBR 双轨渲染"]
    C --> D["④ AI 3D 质检与后训练飞轮\nTier-0 硬门禁 + Visual-JEV + Best-of-N\n3D RLVR / CommandIR 偏好回流"]
    D --> E["⑤ 工坊精修与工业交付\nforgekit / grand-studio (workshop-asset) 精修\nasset-vault OpenUSD/GLB 资产入库"]

    style A fill:#e3f2fd,stroke:#1565c0
    style B fill:#fff3e0,stroke:#e65100
    style C fill:#e8f5e9,stroke:#2e7d32
    style D fill:#fce4ec,stroke:#c2185b
    style E fill:#f3e5f5,stroke:#6a1b9a
```

1. **流水线 A（AI 3D 重建与原生生成）**：以 `SAM 2.1`/`BiRefNet`、多视角重建（`MapAnything`）、生成式/部件级 3D（`TRELLIS.2-4B`/`Direct3D-V3`/`Hi3DGen`/`Part3D`）及神经去光照 PBR（`Marigold-IID`）为核心，委托 `@aether//geo` 完成流形修复、重拓扑、UV、LOD、CoACD 碰撞体与 Cage 烘焙。
2. **流水线 B（AI 动捕、自动绑骨与数字人）**：以 `AllTracker`/`Kimodo`/`HY-Motion`/`UniRig`/`Google GNM-v3` 为核心，结合 `@aether//animation` 零滑步 IK（$<0.3\text{ cm/s}$）与 `fulgur::dynamics` 物理碰撞校验，交付面向电影与游戏的绑骨动画与 7-UDIM 人脸 PBR 资产。
3. **流水线 C（LLM/VLM 大模型直接 3D 建模）**：以 `Qwen4`/`DeepSeek-V4.1`/`Gemini` 输出基于 `wgp` 中间语言的声明式结构程序（`WGP-Geo`），经 `@aether//geo` 精确几何编译与 `fulgur` 多视角渲染闭环反馈迭代精修。
4. **流水线 D（AI 3D 质检、Test-Time Scaling 与 3D 飞轮）**：以 `@aether//geo` Tier-0 几何硬门禁 + 真实 `Visual-JEV` 多模态判官 + `Best-of-N` 选优守门，结合 `forgekit`/`grand-studio`（`workshop-asset`）人工精修轨迹与 `wgp_geo_reward` RLVR 持续提升模型质量（历史 `v8.1` CG↔视频互操作模块在 `PLAN-0239` 中逐步隔离为可选 `video_legacy` 域）。

---

## 3. 模块架构与诚实就绪度矩阵 (`L0–L3`)

> 全系统权威架构设计见 [ARCHITECTURE.md](ARCHITECTURE.md)，北极星设计目标见 [docs/DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md](docs/DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md)，跨语言线格式与协议规约见 [docs/WIRE_CONTRACTS.md](docs/WIRE_CONTRACTS.md)，历史阶段归档见 [docs/archive/](docs/archive/README.md)，全景实施总计划见 [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)。
>
> 在 **`v9.0.2`**（自 **`Release v8.1.0`** → `v9.0.0`/`v9.0.1` AI 3D 资产核重构与 Wave R 真联调收口演进，`dervgen-serving v1.1.2`）上，已完成 **`PLAN-0239`（Wave W0–W5 + Wave R）**、**`PLAN-M92-M96`（30/30 PRs）**、**`PLAN-M97-M101`（5 Waves · 24/24 PRs）**、**`RFC 0145`（写实音画/动物/组合场景 3 项新增服务）** 与 **`RFC 0146 / PLAN-0241`（3D 场景层 NB3 桥接与 4 管线防蒸馏硬锁）**：覆盖 **4 条标准 AI-3D 混合主线（`Pipeline A/B/C/D1`）**、**40 个已注册 Stage**、**46 项 Serving 服务**（含 `clip_embed`、`nonverbal_audio_synth`、RFC 0145 `audio_to_viseme` / `fauna_pose_recon` / `compositional_scene_recon` 与 4 项诚实标注 `experimental_proxy` 服务）、**8 份 JSON Schema**、**7 大基准 124 条 `DecontamLock` 指纹**与 **11/11 实仓跨仓契约验证**；全仓核心静态、类型与跨仓真实原生扩展联调门禁 100% 全绿（`ruff` + `import_dag_guard` 0 文件级循环 + `architecture_hygiene_guard` 0 违规 + `wire_guard` 12/12 + `sync_ruff_ssot` + `mypy --strict` 0 错误 + `uv lock --check`）。`v8.1.0` 历史基线诚实签收报告见 [v8_1_signoff_report.json](data/baselines/v8_1_signoff_report.json)（`VS-1..VS-4` 见 [v8_l3_signoff_report.json](data/manifests/v8_l3_signoff_report.json)），云端 Colab L4/A100 实卡 `Tier-G` / `L3` 状态诚实登记于 [gpu_tier_g_execution_status.json](data/manifests/gpu_tier_g_execution_status.json)。
>
> **诚实就绪度分级（`R-GOV-03`）**：**`L2`（CPU 闭环 + 11/11 跨仓契约验证）** · **`L1`（实验/原型轨，默认 Fail-Closed）** · **`L3`（待 Colab L4/A100 GPU OAuth / 生产库实跑签收）** · **`🗄️ 已退役归档`**。

| 模块路径 | 核心职责 | 就绪度 (`v9.0.2` · AI 3D 资产算法核) | 交付与收口里程碑 |
| :--- | :--- | :---: | :---: |
| `python/dervgen_serving/` | 受控于 Go `foundary` 的单卡 GPU 推理侧车（`v1.1.2`，`RFC 0093/0099/0100/0116/0145`，**46 项 Serving 服务**含 `clip_embed`、`nonverbal_audio_synth` 与 `audio_to_viseme` / `fauna_pose_recon` / `compositional_scene_recon`）：非回环 Fail-Closed Bearer 鉴权/CORS 端口白名单、服务端权威 `strict_real_3d=True`、`VRAMBudgetManager` 真卸载钩子、14 档 Studio 档案、TRELLIS.2/Couture 隔离 Worker 与 CLIP/DINOv2 目录嵌入（原 `morph_http` 已迁入 `forgekit@0.29.1`） | ✅ `L2` (待 L4/A100 `L3`) | `RFC-0093..0145`, `PLAN-0239` |
| `python/synapse/bridge/` | Layer 0 `@aether//geo`/`@aether//metrics`/`@aether//color` C++20 原生扩展桥接（含 `aether_bridge.py`）、`foundary` 双平面传输、`wire_codec`、`http_security`（SSRF 防护）、HITL 15m 熔断账本与 `CommandIRRecord` | ✅ `L2` | `RFC-0071`, `M92–M95` |
| `python/synapse/io/` | Tier-1 统一 I/O 基础层（GLB/OBJ/SHA-256 公共解析与写出 SSOT） | ✅ `L2` | `PR-M95-01` |
| `python/synapse/render_core/` | 无状态底层纯 CPU 软光栅化、相机投影模型与基础几何生成原语 | ✅ `L2` | `M93–M95` |
| `python/synapse/audio_physio/` | Tier-2 `48 kHz` AudioSampleClock 锁相副语言声学-生理反演与 `Viseme52`/齿弓 SDF 校验 | ✅ `L2` | `SYN-RFC-0083` |
| `python/synapse/mocap/` | Tier-2 动捕提取、HY-Motion 201D `o6dp` 编解码、足底零滑步 IK（$<0.3\text{ cm/s}$）、重定向与 GLB 动画注入 | ✅ `L2` (待 GPU `L3`) | `SYN-RFC-0075`, `PR-M95-02` |
| `python/synapse/recon/` | Video-to-3D 几何逆向重建、蓝图 512 层生长组装 (`blueprint/`)、WGP-Geo 确定性几何编译器与轮廓残差逆向闭环 (`wgp_geo/`)、可换装数字人拆解 (`_human_*`)、多品类重建插件 (`domains/`)、人脸 OpenPBR 贴图 (`face_tex/`, 4K 高频残差) 与 Mitsuba 3 可微闭环 | ✅ `L2` (待 GPU `L3`) | `SYN-RFC-0060..0078`, `M94–M95` |
| `python/synapse/couture/` | 部件感知高定服饰、鞋履与微距珠宝英雄资产合成管线与多部件 `.glb` 真实导出（`SYN-RFC-0073` / `RFC 0120`） | ✅ `L2` (待 GPU `L3`) | `SYN-RFC-0073`, `RFC 0120`, `M94` |
| `python/synapse/morph/` | OmniMorph-Forge 多模态参考形态迁移、双椭圆透视标定、5 维归因、五路由控制器与 46 用例基准（`RFC 0124`） | ✅ `L2` | `RFC 0124`, `M92`, `M95` |
| `python/synapse/orchestration/` | 云端 HTTP（含 `GoogleGenAITransport` 长异步轮询）与 `foundary` GPU 商业合规路由编排（`RFC 0116`） | ✅ `L2` | `RFC 0116`, `M93` |
| `python/synapse/refine/` | 局部解剖智能修正与多模型融合（RFC 0061）：全帧 Tier-2 门禁、严格 Fail-Closed Exit `30` 与 512×512 瓦片缝合 | ✅ `L2` (待 GPU `L3`) | `SYN-RFC-0061`, `PR-M94-05` |
| `python/synapse/physics/` | Apache-2.0 `Humanoid-53` 骨骼恢复、质量加权解析式 Y-Up ZMP 与启用肢体自碰撞的 `[physics]` MuJoCo 仿真评估 | ✅ `L2` | `SYN-RFC-0070`, `PR-M94-05` |
| `python/synapse/rl/` | 4 层词典序复合奖励、自步进课程、防破解、`fp16`/`bf16` + 真 VAE 解码 `Flow-GRPO` 与闭环编排器 | ✅ `L2` (待 GPU `L3`) | `SYN-RFC-0070`, `PR-M94-02/03` |
| `python/synapse/bench/` | 5 大标准域基准（`video`/`recon`/`face`/`motion`/`quality`）、`BlueprintBench-v1`、`WGP-RoundTrip-Bench v1` (24 例三门禁)、`WGP-Calib-v1` (10 件套四重独立裁判)、`Tier-S/C/G` 诚实分级、`DecontamLock` 与零 CDN HTML 报告 | ✅ `L2` (待 GPU `L3`) | `SYN-RFC-0076..0078`, `M92`, `M95` |
| `python/synapse/fgpp/` | 对齐 `@aether//fgpp` 的 15 标量通道 (`34B/px`) OpenEXR 读写、消毒器与张量桥接 | ✅ `L2` | `M92–M96` |
| `python/synapse/cli/` | 双入口统一 CLI（`synapse` / `synapse-bench`，含 `bench <video|recon|face|motion|quality>` 与确定性退出码 `0/10/20/30/40/42/43/50/60/61/62`，含 `42` `ANTI_DISTILLATION_VIOLATION` 与 `43` `UNANCHORED_MOVING_CAMERA_EDIT`） | ✅ `L2` | `M92`, `PR-M95-04`, `RFC 0146` |
| `python/synapse/adapters/` | 双轨视频适配器（白盒 `Wan 2.1` 潜空间暖启动 + `VACE` 7ch + 黑盒 API）、97f 因果滑窗、Multi-LoRA 与 RFC 0146 `SceneLayerNb3Bridge`（`scene_layer_nb3_bridge.py`：3D 场景层 ↔ NB3 双向桥接、`camera_reproject_decal_3d`/`uv_bake_patch_3d`、运动镜头缺 `camera_view_proj` 触发 `ExitCode 43`、`> 127` 掩膜阈值、对称 EXIF、Lanczos 4K、标准宽高比量化与强制 `.meta.json` 防蒸馏侧车） | ✅ `L2` (待 GPU `L3`) | `PR-M94-01`, `RFC 0146` (`v8.3.1`) |
| `python/synapse/style/` | 严格 `[0, 1)` 有界 $C^1$ 有理双射软肩 ACEScg 色调映射、球谐主光提取与 `@aether//style` `StyleProfile v2.1.0` 双向对齐 | ✅ `L2` | `PR-M93-02`, `PLAN-0239` |
| `python/synapse/composite/` | 穿模/闪烁检测、`3D ∪ SAM2` 膨胀掩膜、16px 环带 LAB 与光学增量拉普拉斯金字塔融合 | ✅ `L2` | `PR-M95-01` |
| `python/synapse/metrics/` | 四维 16+ 项指标、真实 DINOv2/VGG/R3D-18 缓存校验、反代理门禁与三级质量门禁档位 | ✅ `L2` | `PR-M92-04` |
| `python/synapse/models/` | 资产加载、单一权威商用防火墙与防蒸馏守卫 `spdx.py`（含同级 `.meta.json` 自动发现与 `ExitCode 42` 闭源 API 硬锁）及 Studio / ARKit-52 / Wearable 共享配置档案 SSOT (`profiles.py`) | ✅ `L2` | `PR-M92-02`, `RFC 0146` (`v8.3.1`) |
| `python/synapse/pipeline/` | 无状态 `JobBundleWorker` 容器执行核（对接 `render-farm` `SynapseWorkerExecutor`）与 **40 个已注册 Stage** | ✅ `L2` | `PR-M92-05`, `PR-M93-06`, `M97`, `M103`, `RFC-0079..0083` |
| `python/synapse/training/` | 流式 `FrameBucketSampler`、Flow-Matching `v = eps - x_0`、真实 `PreferencePair` JSONL 入库、SFT/DPO/GRPO 训练器，以及 `v8.3.1` 4 管线 `.meta.json` 防蒸馏侧车硬锁（`ExitCode 42`，覆盖 `dataset_ingestion.py`、`jev_defect_factory.py`、`quad_corpus_ingestor.py`、`quadforge_tracks.py`；3D/VLM 未实装轨显式标记 `L1` Fail-Closed Exit `50`） | ✅ `L2` / `L1` (实验轨) | `PR-M94-02/03`, `RFC 0146` (`v8.3.1`) |
| `python/synapse/inspect/` | Tier 0 几何硬门禁、L1 网格自愈修复、`Sim(3)` 精确配准、Visual Jev 判别与 QuadJev 飞轮样本导出 | ✅ `L2` | `PR-M94-03`, `PR-M96-04` |
| `python/synapse/rsi/` | 课程域随机化、物理+PRM 双重验算、20% L0 锚点回放与严格有限值单调晋级门禁 | ✅ `L2` | `PR-M94-03` |
| `python/synapse/video_legacy/` | Tier-3 `PLAN-0239` 遗留视频生成管线隔离开关与严格生产模式 Fail-Closed 门禁 | ✅ `L2` | `PLAN-0239` |
| `python/synapse/viewer/` | 静态自包含零 CDN HTML 比较报告导出器（零常驻服务进程） | ✅ `L2` | `PR-M95-01` |
| `tools/data-inspector/` *(已移除)* | 原 Electron 33 + `@aether//pal:shm` Native C++ 检查器（已由 `grand-studio` 与零 CDN HTML 仪表盘替代并彻底移除目录） | 🗄️ 已退役归档 ([说明](docs/archive/RETIREMENT-DATA-INSPECTOR.md)) | `PR-M96-01` |

---

## 4. 文档导航

- **[AGENTS.md](AGENTS.md)**：AI Agent 与开发者行为铁律、测试机器分工与编码规范
- **[ARCHITECTURE.md](ARCHITECTURE.md)**：**全系统权威架构设计总纲（SSOT）**（Layer 2.5 分层拓扑、模块目录树、统一 CLI 语法树、40 个 Stage、46 项 Serving 服务、8 份 JSON Schema 与三级门禁阈值表）
- **[docs/WIRE_CONTRACTS.md](docs/WIRE_CONTRACTS.md)**：**跨语言线格式与协议规约（SSOT）**（FGPP 15ch EXR 34B/px、JobBundle 退出码 `0..62` 含 `42/43`、ACEScg C1 二次双射软肩、RFC 0146 `SceneLayerNb3Bridge` 与 `.meta.json` 防蒸馏侧车、SHM Seqlock）
- **[docs/index.md](docs/index.md)** & **[docs/plans-and-audits-index.md](docs/plans-and-audits-index.md)**：全仓文档总索引与 Plan/Audit/RFC 清单
- **[docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)**：**全景实施总计划 (`v9.0.2`)** · **[v9.0 AI 3D 资产算法核目标设计](docs/design-synapse-v9-ai-3d-asset-core.md)** · **[AI 3D 资产核转型改造计划 (`PLAN-0239`)](docs/plan-synapse-ai-3d-asset-core-rearchitecture.md)** · **[全链路候选模型升级与 Google Drive 同步计划 (`PLAN-0236` · Draft)](docs/plan-pipeline-model-refresh-and-gdrive-sync.md)** · **[行业前沿追踪 (`2026-12`)](docs/INDUSTRY_TRACKING_AND_TRENDS.md)**
- **[SYN-RFC-0060](docs/SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md)**..**[0063](docs/SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md)** · **[SYN-RFC-0070](docs/SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md)**..**[0078](docs/SYN-RFC-0078-WGP-GEO-DETERMINISTIC-MODELING-AND-ROUNDTRIP-BENCH.md)**：视频逆向数字孪生、局部修正、可微闭环、横向基准、RL-LoRA、ReconBench-v1、FaceTexRecon-v1、CoutureHeroSynth-v1、HairGroomPack-v1、HY-Motion 1.0、EvalExpand-v1、BlueprintAssembly-v1（[使用手册](docs/SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md)）与 WgpGeoRoundTrip-v1 / `WGP-Calib-v1`（[使用手册](docs/SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md)）
- **[3D 建模全景流水线设计](docs/DESIGN_3D_MODELING_PIPELINE_PANORAMA.md)** · **[Nano Banana 3 Web 评估数据制造手册与计划](docs/guide-nano-banana3-web-eval-data-and-plan.md)** · **[评估扩展详细设计 (`DESIGN-SYN-0076`)](docs/DESIGN_EVAL_CAPABILITY_EXPANSION.md)** · **[评估能力扩展实施计划 (`v2.0` · 13 PRs)](docs/archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md)** · **[多品类 3D 重建架构](docs/DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md)** · **[OmniMorph 多模态形态迁移 (`RFC 0124`)](docs/DESIGN_OMNIMORPH_ASSET_MORPHING.md)** · **[人脸贴图评测体系 (`FaceTexBench-v2`)](docs/DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md)** · **[ReconBench 测试指南](docs/recon-bench-testing-guide.md)** · **[FaceTexBench 测试指南](docs/face-tex-bench-testing-guide.md)**
- **[docs/archive/](docs/archive/README.md)**：**历史计划与审计归档总索引**（包含 `M1–M87` 已封板子计划与历次基线审查）

---

## 5. 快速上手

```bash
# 1. 使用 uv 安装锁定的开发环境 (Python 3.12 + uv SSOT，含图像、指标与网格扩展)
uv sync --extra dev --extra image --extra metrics --extra mesh
# 或可编辑安装: uv pip install -e ".[dev,image,metrics,mesh]"

# 2. 编译原生几何核 (委托 @aether//geo)
just build-native          # 等价于 python3 scripts/build_native.py --backend=auto

# 3. 运行静态检查、类型检查与极速单测套件
just py-lint               # ruff check/format + import_dag_guard + architecture_hygiene_guard + wire_guard + sync_ruff_ssot
just py-typecheck          # mypy --strict python/synapse python/dervgen_serving tools/ (0 errors)
just py-test tests/ -m "not slow" -q

# 4. 执行跨引擎基线校验
uv run python scripts/run_cpu_verification.py
```

---

## Toolchain & Dev Environment (SSOT)

- **[DervGen 工具链与环境全景总览](https://github.com/dervgen/all-overview/blob/main/architecture/toolchains-and-environments-overview.md) (`../all-overview/architecture/toolchains-and-environments-overview.md`)** — Python 3.12 + `uv` / Bazel 9.3.1 / Hermetic LLVM 19.1.7 / Ubuntu24→Colab `/content/venv312` / Headscale Mesh 统一基线
- **[rules_dervgen_env](https://github.com/dervgen/rules_dervgen_env/blob/main/README.md)** — 本地 `configure.py` / `env_doctor.py` 配置生成器与诊断工具

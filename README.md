---
type: Guide
title: "Synapse (神经突触)"
description: "Interoperability SDK, Stateless GPU Worker Runtime & Benchmark Suite between 3D CG Rendering and Generative Video Models."
tags: [synapse]
status: active
last_revised: 2026-12-10
stale_after: 2027-11-19T00:00:00Z
---
# Synapse (神经突触)

> **3D CG 渲染与神经视频生成互操作算法 SDK、无状态推理容器 Worker 与跨模态评测基准 (`Synapse-Bench`)**  
> Interoperability SDK, Stateless GPU Worker Runtime & Benchmark Suite between 3D CG Rendering and Generative Video Models.

---

## 1. 核心定位与生态边界

当前 3D 物理渲染（确定性时空几何与辐射度量）与生成式视频扩散模型（潜空间时序分布）存在根本性的表示鸿沟。  
**`synapse`** 位于 DervGen 生态 **Layer 2.5**，扮演连接两者的“神经突触”算法与评测层（落实 **RFC 0044** 神经-物理混合工业流水线）：

- **向上承接编排**：作为无状态单步 GPU Worker（消费 **RFC 0039 `JobBundle`**），由 Go 分布式农场 `render-farm` 在 `foundary` 推理容器中按需拉起执行（配合上层 `film-studio` / `grand-studio`），**绝不自建常驻 Python 服务端**；
- **向下严守契约**：Python 端 `synapse.fgpp` 严格镜像 Layer 0 **`@aether//fgpp`** C++20 线格式 SSOT，与 `fulgur`（Track B 毫秒级光栅）和 `caelum-core`（Track A 物理光追）实现多通道 OpenEXR 2.0 零歧义互通；
- **横向原生闭环**：风格描述符对齐 **`@aether//style` (`RFC 0043`)** 与 **ACEScg (`RFC 0058`)**；4D 点追踪、6-DoF 运镜解算、流形闭合校验与 Quad 重拓扑、Humanoid-53 足底防滑锁定 IK（$<0.3\text{ cm/s}$）以及球谐/Retinex 混合去光照全面由原生算法模块 **`synapse.recon`** 提供，实现零外部 C++ 强依赖开箱即用，并统一注册至 `synapse.bridge.backend` 抽象。

---

## 2. 混合渲染管线协同全景（5 阶段）

```mermaid
flowchart LR
    A["① 分镜布景\n(scene-forge + film-studio + wgp)"] --> B["② 白模引导视频生成\n(fulgur/caelum FGPP → synapse.adapters)"]
    B --> C["③ 精细 3D 资产反哺\n(foundary Gen3D + synapse.recon + asset-forge)"]
    C --> D["④ 局部重渲染与风格对齐\n(synapse.style + synapse.composite)"]
    D --> E["⑤ 终审光学合成与成片\n(caelum-core 增量 + render-farm / film-studio)"]

    style A fill:#e3f2fd,stroke:#1565c0
    style B fill:#fff3e0,stroke:#e65100
    style C fill:#e8f5e9,stroke:#2e7d32
    style D fill:#fce4ec,stroke:#c2185b
    style E fill:#f3e5f5,stroke:#6a1b9a
```

1. **分镜布景**：在 `grand-studio` 宿主内通过 `scene-forge`、`film-studio` 与 `wgp` 完成 3D 代理白模（角色满足 $\ge 1500$ 顶点粗糙度下限）与运镜轨迹规划。
2. **白模引导生成**：`fulgur` / `caelum-core` 导出 15 标量通道 **FGPP** OpenEXR 序列，`synapse.adapters` 驱动白盒主力（`Wan 2.1 14B` + ControlNeXt + 3D Causal VAE 软光流偏置）或黑盒商业 API（`Seedance 2.5` / `Kling 1.5` / `Veo`）生成时空受控视频。
3. **精细 3D 资产反哺**：经 `foundary` 正交关键帧 3D 重建（`TRELLIS`/`Hunyuan3D`）破解白模反投悖论，由自包含逆向重建模块 `synapse.recon` 与 `@aether//geo` 原生几何加速桥（`synapse.bridge.aether_bridge`）完成流形门禁、去光照、Quad 重拓扑与足底防滑 IK，并由 L2 美术在 `asset-forge` 限时精修（15 分钟硬熔断）。
4. **局部手术刀重渲染与风格对齐**：`synapse.style` 提取视频色温、曝光与球谐主光映射为 `StyleProfile` 驱动 3D 局部重渲；`synapse.composite` 构建 `3D ∪ SAM2` 运动膨胀掩膜，在 CIE LAB 与线性 ACEScg 空间完成无缝融合。
5. **终审合成与评测闭环**：叠加高阶物理接触阴影/焦散，全流程由 `Synapse-Bench` 四维 16 项指标量化守门。

---

## 3. 模块架构与诚实就绪度矩阵 (`L0–L3`)

> 全系统权威架构设计见 [ARCHITECTURE.md](ARCHITECTURE.md)，北极星设计目标见 [docs/DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md](docs/DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md)，跨语言线格式与协议规约见 [docs/WIRE_CONTRACTS.md](docs/WIRE_CONTRACTS.md)，历史阶段归档见 [docs/archive/](docs/archive/README.md)，全景实施总计划见 [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)。
>
> 在 **`Release v8.1.0`**（`dervgen-serving v1.1.0`）基线上，已完成 **`PLAN-M92-M96`（30/30 PRs）** 以及 **`PLAN-M97-M101`（5 Waves · 24/24 PRs）** 全面整顿与跨仓合龙：覆盖 **40 个已注册 Stage**、**43 项 Serving 服务**（含 `clip_embed`、`nonverbal_audio_synth` 与 4 项诚实标注 `experimental_proxy` 服务）、**8 份 JSON Schema**、**7 大基准 124 条 `DecontamLock` 指纹**与 **11/11 实仓跨仓契约验证**；全仓核心静态与类型门禁 100% 全绿（`ruff` + `import_dag_guard` 0 文件级循环 + `architecture_hygiene_guard` 0 违规 + `wire_guard` 12/12 + `sync_ruff_ssot` + `mypy --strict` 0 错误 + `uv lock --check`）。`v8.1.0` 诚实签收报告见 [v8_1_signoff_report.json](data/baselines/v8_1_signoff_report.json)（`VS-1..VS-4` 见 [v8_l3_signoff_report.json](data/manifests/v8_l3_signoff_report.json)），云端 Colab L4/A100 实卡 `Tier-G` / `L3` 状态诚实登记于 [gpu_tier_g_execution_status.json](data/manifests/gpu_tier_g_execution_status.json)。
>
> **诚实就绪度分级（`R-GOV-03`）**：**`L2`（CPU 闭环 + 11/11 跨仓契约验证）** · **`L1`（实验/原型轨，默认 Fail-Closed）** · **`L3`（待 Colab L4/A100 GPU OAuth / 生产库实跑签收）** · **`🗄️ 已退役归档`**。

| 模块路径 | 核心职责 | 就绪度 (`Release v8.1.0`) | 交付与收口里程碑 |
| :--- | :--- | :---: | :---: |
| `python/dervgen_serving/` | 受控于 Go `foundary` 的单卡 GPU 推理侧车（`v1.1.0`，`RFC 0093/0099/0100/0116`，**43 项注册服务**含 `clip_embed` & `nonverbal_audio_synth`）：非回环 Fail-Closed Bearer 鉴权/CORS 端口白名单、服务端权威 `strict_real_3d=True`、`VRAMBudgetManager` 真卸载钩子、14 档 Studio 档案、CLIP/DINOv2 目录嵌入与 `morph_http` 路由 | ✅ `L2` (待 L4/A100 `L3`) | `RFC-0093..0116`, `M92–M101` |
| `python/synapse/bridge/aether_bridge.py` | Layer 0 `@aether//geo`、`@aether//metrics`、`@aether//color` C++20 原生扩展统一桥接（线程安全 + 纯 Python Oracle 回退） | ✅ `L2` | `RFC-0071`, `M93`, `M95` |
| `python/synapse/io/` | Tier-1 统一 I/O 基础层（GLB/OBJ/SHA-256 公共解析与写出 SSOT） | ✅ `L2` | `PR-M95-01` |
| `python/synapse/render_core/` | 无状态底层纯 CPU 软光栅化、相机投影模型与基础几何生成原语 | ✅ `L2` | `M93–M95` |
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
| `python/synapse/cli/` | 双入口统一 CLI（`synapse` / `synapse-bench`，含 `bench <video|recon|face|motion|quality>` 与确定性退出码 `0/10/20/30/40/50/60/61/62`） | ✅ `L2` | `M92`, `PR-M95-04` |
| `python/synapse/adapters/` | 双轨视频适配器（白盒 `Wan 2.1` 潜空间暖启动 + `VACE` 7ch + 黑盒 API）、97f 因果滑窗与 Multi-LoRA | ✅ `L2` (待 GPU `L3`) | `PR-M94-01` |
| `python/synapse/style/` | 解析可逆 $C^1$ 二次双射软肩 ACEScg 色调映射、球谐主光提取与 `@aether//style` `StyleProfile v2.1.0` 双向对齐 | ✅ `L2` | `PR-M93-02` |
| `python/synapse/composite/` | 穿模/闪烁检测、`3D ∪ SAM2` 膨胀掩膜、16px 环带 LAB 与光学增量拉普拉斯金字塔融合 | ✅ `L2` | `PR-M95-01` |
| `python/synapse/bridge/` | `foundary` 客户端、`wire_codec`（带上限 ndarray 编解码）、`http_security`（SSRF 防护）、HITL 15m 熔断账本与 `CommandIRRecord` | ✅ `L2` | `M92`, `M93`, `M95` |
| `python/synapse/metrics/` | 四维 16+ 项指标、真实 DINOv2/VGG/R3D-18 缓存校验、反代理门禁与三级质量门禁档位 | ✅ `L2` | `PR-M92-04` |
| `python/synapse/models/` | 资产加载、单一权威商用防火墙 `spdx.py` 与 Studio / ARKit-52 / Wearable 共享配置档案 SSOT (`profiles.py`) | ✅ `L2` | `PR-M92-02` |
| `python/synapse/pipeline/` | 无状态 `JobBundleWorker` 容器执行核（对接 `render-farm` `SynapseWorkerExecutor`）与 **40 个已注册 Stage** | ✅ `L2` | `PR-M92-05`, `PR-M93-06`, `M97`, `M103`, `RFC-0079..0083` |
| `python/synapse/training/` | 流式 `FrameBucketSampler`、Flow-Matching `v = eps - x_0`、真实 `PreferencePair` JSONL 入库与 SFT/DPO/GRPO 训练器（3D/VLM 未实装轨显式标记 `L1` Fail-Closed Exit `50`） | ✅ `L2` / `L1` (实验轨) | `PR-M94-02/03` |
| `python/synapse/inspect/` | Tier 0 几何硬门禁、L1 网格自愈修复、`Sim(3)` 精确配准、Visual Jev 判别与 QuadJev 飞轮样本导出 | ✅ `L2` | `PR-M94-03`, `PR-M96-04` |
| `python/synapse/rsi/` | 课程域随机化、物理+PRM 双重验算、20% L0 锚点回放与严格有限值单调晋级门禁 | ✅ `L2` | `PR-M94-03` |
| `python/synapse/viewer/` | 静态自包含零 CDN HTML 比较报告导出器（零常驻服务进程） | ✅ `L2` | `PR-M95-01` |
| `tools/data-inspector/` | Electron 33 + `@aether//pal:shm` Native C++ 检查器（已由 `asset-forge`/`grand-studio` 与零 CDN HTML 仪表盘替代） | 🗄️ 已退役归档 ([说明](docs/archive/RETIREMENT-DATA-INSPECTOR.md)) | `PR-M96-01` |

---

## 4. 文档导航

- **[AGENTS.md](AGENTS.md)**：AI Agent 与开发者行为铁律、测试机器分工与编码规范
- **[ARCHITECTURE.md](ARCHITECTURE.md)**：**全系统权威架构设计总纲（SSOT）**（Layer 2.5 分层拓扑、模块目录树、统一 CLI 语法树、40 个 Stage、43 项 Serving 服务、8 份 JSON Schema 与三级门禁阈值表）
- **[docs/WIRE_CONTRACTS.md](docs/WIRE_CONTRACTS.md)**：**跨语言线格式与协议规约（SSOT）**（FGPP 15ch EXR 34B/px、JobBundle 退出码、ACEScg C1 二次双射软肩、SHM Seqlock）
- **[docs/index.md](docs/index.md)** & **[docs/plans-and-audits-index.md](docs/plans-and-audits-index.md)**：全仓文档总索引与 Plan/Audit/RFC 清单
- **[docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)**：**全景实施总计划 (`Release v8.1.0`)**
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

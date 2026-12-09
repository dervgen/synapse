---
type: Guide
title: "Synapse (神经突触)"
description: "Interoperability SDK, Stateless GPU Worker Runtime & Benchmark Suite between 3D CG Rendering and Generative Video Models."
tags: [synapse]
status: active
last_revised: 2026-12-09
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
- **横向原生闭环**：风格描述符对齐 **`@aether//style` (`RFC 0043`)** 与 **ACEScg (`RFC 0058`)**；4D 点追踪、6-DoF 运镜解算、流形闭合校验与 Quad 重拓扑、Humanoid-53 足底防滑锁定 IK（$<0.3\text{ cm/s}$）以及球谐/Retinex 混合去光照全面由原生算法模块 **`synapse.recon`** 提供，实现零外部 C++ 强依赖开箱即用，并向下兼容 `synapse.bridge.vg_bridge` 抽象。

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

## 3. 模块架构与当前就绪状态

> 全系统权威架构设计见 [ARCHITECTURE.md](ARCHITECTURE.md)，跨语言线格式与协议规约见 [docs/WIRE_CONTRACTS.md](docs/WIRE_CONTRACTS.md)，历史阶段审计见 [docs/archive/](docs/archive/README.md)，全景实施总计划见 [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)。在 **`Release v7.2.0`** 基线上，基于 `v6.1.0`（Horizon 14 9 大前沿能力 / **50** 套 `Synapse-Bench` 场景 + Horizon 15 Layer-0 `@aether` C++20 加速桥、`caelum-core` `FGPPBatchSession` 与 `fulgur` 双轨闭环）与 `v7.0.0`（Horizon 16 / `SYN-RFC-0070`），进一步交付了 **`RFC 0116` (`video-to-asset`)**、**`SYN-RFC-0073` / `RFC 0120` (`couture-synth`)**、**`SYN-RFC-0074` + 多品类 3D 重建 (`recon/domains/`)** 与 **`RFC 0124` (`synapse.morph` OmniMorph-Forge)**，并随后合入 `PR #409`（live HTTP `video-to-asset`、`wan4_open`/`vdm_upscaler_8k`、fail-closed `dinov2_torch`）与 `PR #410`（fail-closed `couture-synth`、WAV RMS 视素与 `trellis2_4b`/`hunyuan3d_part` serving 适配），`import_dag_guard`、`wire_guard`、`check_doc_links` 与 `test_profiles_doc_sync` 全部静态门禁全绿。

| 模块路径 | 核心职责 | 当前状态 (`Release v7.2.0`) | 交付与收口里程碑 |
| :--- | :--- | :---: | :---: |
| `python/dervgen_serving/` | 受控于 Go `foundary` 的单卡 GPU 推理侧车（`v0.2.1`，`RFC 0093/0099/0100/0116`）：`VRAMBudgetManager` LRU、14 档 Studio 档案、默认 `strict_real_3d=True` Fail-Closed 与安全输入沙箱 | ✅ 全面就绪 | `RFC-0093/0099/0100/0116`, `PLAN-M74` |
| `python/synapse/bridge/aether_bridge.py` | Layer 0 `@aether//geo`、`@aether//metrics`、`@aether//color` C++20 原生扩展统一桥接（支持 `scripts/build_native.py` 自动编译与纯 Python Oracle 零依赖回退） | ✅ 全面就绪 | `RFC-0071`, `PR-153..192`, `PR-RU03..RU13` |
| `python/synapse/render_core/` | 无状态底层纯 CPU 软光栅化、相机投影模型与基础几何生成原语 | ✅ 全面就绪 | `PR-48..114`, `PR-138`, `PR-RU02`, `PR-RU13` |
| `python/synapse/recon/` | Video-to-3D 几何逆向重建、可换装数字人拆解 (`_human_*`)、多品类重建插件 (`domains/`)、人脸 PBR 贴图重建 (`face_tex/`)、非因果时空零滑步 IK (`PLAN-0165`)、H1–H3 判官-求解器混合手术 (`RFC 0105`) 与可微闭环 | ✅ 全面就绪 | `SYN-RFC-0060/0062/0072/0074`, `RFC 0093/0105`, `PLAN-0165`, `PLAN-M74..M86` |
| `python/synapse/couture/` | 部件感知高定服饰、鞋履与微距珠宝英雄资产合成管线与 Fail-Closed 门禁校验（`SYN-RFC-0073` / `RFC 0120`） | ✅ 全面就绪 | `SYN-RFC-0073`, `RFC 0120`, `PR #402, #410` |
| `python/synapse/morph/` | OmniMorph-Forge 多模态参考形态迁移、双椭圆透视标定、5 维归因、五路由控制器、Slice-0 先导切片与 46 用例基准（`RFC 0124`） | ✅ 全面就绪 | `RFC 0124`, `PLAN-0192`, `PR #405, #407` |
| `python/synapse/orchestration/` | 云端 HTTP 与 `foundary` GPU 商业合规路由编排（`provider_router.py`，`RFC 0116`） | ✅ 全面就绪 | `RFC 0116`, `PLAN-0196`, `PR #400, #409` |
| `python/synapse/refine/` | 局部解剖智能修正与多模型融合（RFC 0061）：MANO/Face、多模型融合、512×512 瓦片与手术刀缝合 | ✅ 全面就绪 | `SYN-RFC-0061`, `PR-143`, `PR-148`, `M55` |
| `python/synapse/physics/` | Apache-2.0 `Humanoid-53` 骨骼恢复、解析式 Y-Up ZMP / BVH 穿透检测与可选 `[physics]` MuJoCo 刚体仿真评估 | ✅ 全面就绪 | `SYN-RFC-0070`, `M68` (`PR-RL11..12`) |
| `python/synapse/rl/` | 4 层词典序复合奖励、自步进课程调度、4 信号防破解、在线 3 阶段 `Flow-GRPO` 与 50 场景 `RLRSIClosedLoopOrchestrator` | ✅ 全面就绪 | `SYN-RFC-0070`, `M66..M70` (`PR-RL05..16`) |
| `python/synapse/bench/` | `Synapse-Bench` 50 场景、`ReconBench-v1`（24 资产两代 8 模型消融）、`FaceTexBench-v2`、`MotionBench`、4 轨道横向对比与 InspectionBundle 导出器 | ✅ 全面就绪 | `PR-01..215`, `M77..M87` |
| `python/synapse/fgpp/` | 对齐 `@aether//fgpp` 的 15 标量通道 (`34B/px`) OpenEXR 读写、消毒器与张量桥接 | ✅ 全面就绪 | `PR-02..113`, `PR-134`, `PR-148` |
| `python/synapse/cli/` | 双入口统一 CLI（`synapse` / `synapse-bench`，含 `rl` / `video-to-asset` / `couture-synth` / `morph`、确定性退出码 `0/10/20/30/40/50/60/61/62`） | ✅ 全面就绪 | `PR-04..115`, `M70`, `RFC 0116/0120/0124` |
| `python/synapse/adapters/` | 双轨视频适配器（`Mock` / 白盒 `Wan 2.1` / 黑盒 API）、97f 因果滑窗与 Multi-LoRA 空间隔离 | ✅ 全面就绪 | `PR-05..116`, `PR-139`, `PR-148` |
| `python/synapse/style/` | 解析可逆 $C^1$ 二次双射软肩 ACEScg 色调映射、球谐主光提取与 `StyleProfile v2.0` 映射 | ✅ 全面就绪 | `PR-09..114`, `PR-137`, `PR-148` |
| `python/synapse/composite/` | 穿模/闪烁检测、`3D ∪ SAM2` 膨胀掩膜、16px 环带 LAB 与光学增量拉普拉斯金字塔融合 | ✅ 全面就绪 | `PR-10..114`, `PR-137`, `PR-148` |
| `python/synapse/bridge/` | `foundary` 客户端、HITL 15m 熔断账本与 `vg_bridge` | ✅ 全面就绪 | `PR-12..116`, `PR-139`, `PR-143` |
| `python/synapse/metrics/` | 四维 16+ 项指标、Hausdorff / Identity 相似度与三级质量门禁档位（`track_b` / `track_a` / `rsi_promotion`） | ✅ 全面就绪 | `PR-13..120`, `PR-144`, `PR-148`, `M65..66` |
| `python/synapse/models/` | 资产加载、网格解析与 Studio / ARKit-52 / Wearable 共享配置档案 SSOT（`asset.py`, `loader.py`, `profiles.py`） | ✅ 全面就绪 | `RFC-0093`, `PLAN-M74` |
| `python/synapse/pipeline/` | 无状态 `JobBundleWorker` 容器执行核、`BenchPipelineRunner` 与 31 个已注册 Stage 适配器（含 `recon`/`rl_*`/`domain_recon_*` Stage） | ✅ 全面就绪 | `PR-14a..124`, `M70..M87` |
| `python/synapse/training/` | 3D VAE / FGPP 离线潜空间 `WebDataset` 缓存、6 大外部语料接入与 SFT/DPO/M-DPO/Local-DPO/Dense-DPO/GRPO 训练器 | ✅ 全面就绪 | `PR-17..117`, `PR-140`, `M65`, `M69..70` |
| `python/synapse/inspect/` | Tier 0 几何硬门禁、配准、微距反投、Visual Jev (含 Hi3DEval Ensemble) 与 3D 模型评估报告 | ✅ 全面就绪 | `PR-20..124`, `PR-145`, `PR-150`, `M66` |
| `python/synapse/rsi/` | 课程域随机化、物理+PRM 双重验算、20% L0 锚点回放与单调递增晋级门禁 | ✅ 全面就绪 | `PR-24..124`, `PR-135`, `PR-145`, `M68..69` |
| `python/synapse/viewer/` | 静态 HTML 比较报告导出器（移除常驻 Daemon 遵守 Zero-Python 红线 #1） | ✅ 全面就绪 | `PR-01..97`, `PR-137` |
| `tools/data-inspector/` | Electron 33 + `@aether//pal:shm` Native C++ 检查器（已由 `asset-forge`/`grand-studio` 与零 CDN HTML 仪表盘替代） | 🗄️ 已退役归档 ([说明](docs/archive/RETIREMENT-DATA-INSPECTOR.md)) | `PR-M96-01` |

---

## 4. 文档导航

- **[AGENTS.md](AGENTS.md)**：AI Agent 与开发者行为铁律、测试机器分工与编码规范
- **[ARCHITECTURE.md](ARCHITECTURE.md)**：**全系统权威架构设计总纲（SSOT）**（Layer 2.5 分层拓扑、模块目录树、统一 CLI 语法树、31 个 Stage 与三级门禁阈值表）
- **[docs/WIRE_CONTRACTS.md](docs/WIRE_CONTRACTS.md)**：**跨语言线格式与协议规约（SSOT）**（FGPP 15ch EXR 34B/px、JobBundle 退出码、ACEScg C1 二次双射软肩、SHM Seqlock）
- **[docs/index.md](docs/index.md)** & **[docs/plans-and-audits-index.md](docs/plans-and-audits-index.md)**：全仓文档总索引与 Plan/Audit/RFC 清单
- **[docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)**：**全景实施总计划 (`Release v7.2.0`)**
- **[SYN-RFC-0060](docs/SYN-RFC-0060-REAL-VIDEO-TO-3D-DIGITAL-TWIN.md)**..**[0063](docs/SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md)** · **[SYN-RFC-0070](docs/SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md)**..**[0076](docs/SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md)**：视频逆向数字孪生、局部修正、可微闭环、横向基准、RL-LoRA、ReconBench-v1、FaceTexRecon-v1、CoutureHeroSynth-v1、HairGroomPack-v1、HY-Motion 1.0 与 EvalExpand-v1 领域规约
- **[3D 建模全景流水线设计](docs/DESIGN_3D_MODELING_PIPELINE_PANORAMA.md)** · **[Nano Banana 3 Web 评估数据制造手册与计划](docs/guide-nano-banana3-web-eval-data-and-plan.md)** · **[评估扩展详细设计 (`DESIGN-SYN-0076`)](docs/DESIGN_EVAL_CAPABILITY_EXPANSION.md)** · **[评估能力扩展实施计划 (`v2.0` · 13 PRs)](docs/PLAN-EVAL-CAPABILITY-EXPANSION.md)** · **[多品类 3D 重建架构](docs/DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md)** · **[OmniMorph 多模态形态迁移 (`RFC 0124`)](docs/DESIGN_OMNIMORPH_ASSET_MORPHING.md)** · **[人脸贴图评测体系 (`FaceTexBench-v2`)](docs/DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md)** · **[ReconBench 测试指南](docs/recon-bench-testing-guide.md)** · **[FaceTexBench 测试指南](docs/face-tex-bench-testing-guide.md)**
- **[docs/archive/](docs/archive/README.md)**：**历史计划与审计归档总索引**（包含 `M1–M87` 已封板子计划与历次基线审查）

---

## 5. 快速上手

```bash
# 1. 使用 uv 安装锁定的开发环境 (Python 3.12 + uv SSOT，含图像、指标与网格扩展)
uv sync --extra dev --extra image --extra metrics --extra mesh
# 或可编辑安装: uv pip install -e ".[dev,image,metrics,mesh]"

# 2. 编译原生几何核 (委托 @aether//geo)
just build-native          # 等价于 python3 scripts/build_native.py --backend=auto

# 3. 运行静态检查与极速单测套件
just py-lint               # ruff check + ruff format --check
just py-test tests/ -m "not slow" -q

# 4. 执行跨引擎基线校验
uv run python scripts/run_cpu_verification.py
```

---

## Toolchain & Dev Environment (SSOT)

- **[DervGen 工具链与环境全景总览](https://github.com/dervgen/all-overview/blob/main/architecture/toolchains-and-environments-overview.md) (`../all-overview/architecture/toolchains-and-environments-overview.md`)** — Python 3.12 + `uv` / Bazel 9.3.1 / Hermetic LLVM 19.1.7 / Ubuntu24→Colab `/content/venv312` / Headscale Mesh 统一基线
- **[rules_dervgen_env](https://github.com/dervgen/rules_dervgen_env/blob/main/README.md)** — 本地 `configure.py` / `env_doctor.py` 配置生成器与诊断工具

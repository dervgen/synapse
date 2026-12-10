---
type: Audit
title: "Synapse 全仓设计目标、各环节实现与差距深度审查报告 (Holistic Audit 2026-12)"
description: "基于 HEAD 628dddc (v7.2.0 + PR #410–#492，全仓 342k LOC 与跨 12 仓源码实核) 对 synapse 设计目标、12 大工程环节、40 个 Serving 适配器、15 套评测基准与全部基线 JSON 的穿透式审计报告，输出四级能力就绪雷达 (L0–L3) 与完整 P0/P1/P2 差距台账。"
tags: [synapse, audit, architecture, gap_analysis, cross_repo, security, evaluation, serving]
status: superseded
created_date: "2026-12-09"
last_revised: "2026-12-09"
author: "Agent (gemini4-neon)"
stale_after: "2027-06-09T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, foundary, render-farm, asset-vault, forgekit, asset-forge, grand-studio, tecton, all-overview]
sources:
  - resource: "../ARCHITECTURE.md"
    title: "Synapse 系统架构与跨文档对齐总纲 (SSOT)"
  - resource: "WIRE_CONTRACTS.md"
    title: "Synapse Wire Contracts & Interop Specifications (SSOT)"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91 (v2.0): 全链路工程闭环与评估数据集计划"
  - resource: "PLAN-EVAL-CAPABILITY-EXPANSION.md"
    title: "PLAN-EVAL-CAPABILITY-EXPANSION (v2.0): SYN-RFC-0076 评估扩展计划"
---
# Synapse 全仓设计目标、各环节实现与差距深度审查报告 (`Holistic Audit · 2026-12`)

- **审查基线**: `dervgen/synapse` @ `main` (`628dddc`, `PR #492`, `synapse==7.2.0`, `dervgen-serving==0.2.1`)
- **审查日期**: `2026-12-09`
- **操作模型标识**: `[gemini4-neon]`
- **审查范围**:
  - **仓内全量代码与数据（~342k LOC / 870+ 文件）**: `python/synapse/`（368 文件 / 161,599 LOC）、`python/dervgen_serving/`（12 文件 / 10,769 LOC）、`tools/`（40 文件 / 10,623 LOC，含 `data-inspector` 8,388 LOC）、`scripts/`（57 文件 / 29,262 LOC）、`benchmarks/`（38 文件 / 10,632 LOC）、`schemas/`（9 文件 / 1,132 LOC）、`tests/`（255 文件 / 91,023 LOC）、`docs/`（97 文件 / 26,674 LOC）与 `data/`；
  - **跨仓契约只读实核（11 个关联仓库）**: `aether`、`fulgur`、`caelum-core`、`foundary`、`render-farm`、`asset-vault`、`forgekit`、`asset-forge`、`grand-studio`、`tecton`、`all-overview`。
- **关联后续产出**:
  - **改进后设计目标 (`v8.0` 北极星)**: [DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md](../../DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md)
  - **可落地工程实施计划 (`M92–M96` · 30 原子 PR)**: [PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md](../plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md)

---

## 1. 执行摘要与客观健康度总评 (`Executive Summary`)

### 1.1 一句话总评

`synapse` 已建成一套**体量庞大、纯 NumPy/C++20 数学底座扎实、单仓静态门禁全绿（`wire_guard` / `import_dag_guard` / `check_doc_links` / `verify_decontam_lock` 全通过）**的算法原型平台，但在经历了 M1–M91 与 RFC 0116/0120/0124/0127/0128 的高速横向扩张后，已出现严重的**“设计目标膨胀失焦、横铺 Mock 掩盖纵深断点、跨仓真接线断裂、评测基线混真掺假、以及 Serving 安全边界失守”**五大系统性病灶。

[README.md](../../../README.md) 第 3 节将全部 **24 个核心模块** 统一标为 `✅ 全面就绪`，但以 **防静默失败四问核对法（存在问 · 内聚问 · 接线问 · 真执行问）** 逐行穿透源码与跨仓调用链后，真实成熟度分布如下：

| 维度 | 客观评分 | 核心实证结论 |
| :--- | :---: | :--- |
| **数学/原生算子底座** (`fgpp` / `@aether//geo` / `gnm_model` / `hymotion_codec` / `aces_color` / `mesh_align_3d`) | **86 / 100** | 纯 NumPy + `@aether//geo` 算法质量高，GNM-v3（CPU+CUDA）与 HY-Motion 1.0-Lite（Colab L4）已完成真权重实证。 |
| **安全与许可防火墙** (`dervgen_serving` / `http_security` / `_license_guard`) | **38 / 100** | 存在 **P0 RCE**（`/api/v1/morph/run` 接受 `forgekit_mcp_cmd`）、请求级绕过 `allow_mock`/`strict_real_3d`、分片训练剥离许可证绕过反蒸馏、无上限 `zlib.decompress`、5 处 SSRF 绕过与 7 套漂移 SPDX 白名单。 |
| **跨仓真实接线** (`aether` / `foundary` / `render-farm` / `asset-vault` / `tecton`) | **41 / 100** | `foundary` 4 个 RFC-0116 配方用 `--model` 启动必崩（exit 2）；`render-farm` 从未调用 `synapse worker run`（0/32 阶段匹配）；`asset-vault` SQL 硬编码 `clip-vit-base-patch32` 致 `synapse` 写入的 `clip-vit-b-32` 100% 不可见；`@aether//style` 已升 `2.1.0` 而 `synapse` 仍称“规划中”。 |
| **GPU 端到端算法真闭环** (`Wan` / `VACE` / `Training` / `Flow-GRPO` / `RSI` / `Couture` / `Refine` / `Mitsuba`) | **44 / 100** | 真实 Wan 2.1 L4 跑 `4/50` 场景 **0% 通过（4.9 dB）**（ControlNeXt 无训权、潜空间暖启动死代码、Flow-Matching `t` 量纲与符号反演）；`Flow-GRPO` fp16 必崩且无真实解码 Oracle；`RSI` 为闭环仿真；`couture-synth` 是 3 个 JSON 模板壳；`refine` 默认原图直通；`Mitsuba` 未调用 `mi.render()`。 |
| **评测基准与反作弊诚信度** (`metrics` / `bench` / `baselines` / `datasets`) | **48 / 100** | `wan21_1_3b_l4_suite.json` 含伪造 Track-1 数值与非标 `NaN`；`leaderboard.json` 跨子系统拼分并给 `0/4` 通过模型颁 `passed=true`；5 份基线实为合成夹具却标 `is_mock=false`；Track-B 黄金 EXR 实为 `SoftwareRasterizer`；`face_tex/pipeline.py:122` 自对比 `albedo`；`morph/http_service.py` 伪造全通过指标。 |
| **架构内聚与文档熵控** (模块边界 / 文件规模 / 脚本 / Inspector / 文档) | **52 / 100** | 90 个 Python 文件 `>700 LOC`（最高 3,269L）；6 套 GLB 解析器；`scripts/` 达 29.3k LOC；15 套割裂评测套件；`data-inspector` 落后主干 136 PR；9 份活计划与 `SYN-RFC-0076`/`PANORAMA`/`CHANGELOG` 自相矛盾。 |
| **综合工程健康度** | **51 / 100** | **底座扎实、外壳丰富、纵深未穿、跨仓失配、安全与评测存在 P0 红线缺口，亟需从“横向扩边”转向“纵深止血与垂直切片收口”。** |

### 1.2 四级能力就绪阶梯真态雷达 (`L0–L3 Reality Matrix`)

为取代 `README.md` 的单一 `✅` 标记，本审计采用四级客观标尺：
- **`L0 · 契约/Mock/合成桩`**: 仅通过单元测试、硬编码夹具或合成代理，未跑真实模型或外部输入；
- **`L1 · 纯 CPU/原生数学可用`**: 真实经典几何/信号处理/C++20 算子可靠工作，但神经/GPU/外部服务路径缺失或断链；
- **`L2 · 单机真实权重 GPU 实证`**: 已在真实 CUDA 硬件加载真实上游权重并产出可复现指标，但跨仓编排或闭环未通；
- **`L3 · 跨仓生产级端到端闭环`**: 与 `aether`/`fulgur`/`caelum-core`/`foundary`/`render-farm`/`asset-vault`/`grand-studio` 实测打通，安全、合规与真基线门禁全绿。

| # | 核心能力链路 | `README.md` 宣称 | 实核就绪等级 | 关键实证依据与最大断点 |
| :---: | :--- | :---: | :---: | :--- |
| 1 | FGPP 15ch EXR 协议 & `@aether//geo` 原生桥 | `✅ 全面就绪` | **`L2`** | EXR 读写与 `aether_geo` 双轨可靠；但 `fgpp.v1.0.schema.json` 缺 `save_metadata()` 字段，Track-B 黄金集实为软光栅，`fulgur_bridge` 仓内 0 非测调用方。 |
| 2 | `GNM-v3` 商用人头拟合 & `FaceTexRecon-v1` | `✅ 全面就绪` | **`L2`** | 唯一接近 `L3` 的明星切片（`ubuntu24` + `win-dev` GTX 1070 真权重实测 + `RFC 0127` 跨仓推进）；但 `face_tex/pipeline.py:122` `NEG-FT03` 自对比、`ingest.py:321` HTTP 断链、Track B 0/8 真人实拍。 |
| 3 | `HY-Motion 1.0` T2M & 零滑步 IK (`o6dp`) | `✅ 全面就绪` | **`L2`** | Colab L4 `0.46B-Lite` 6 类实测闭环；但 `foundary` 无对应配方、`hymotion_client.py:198` 绕过 `safe_urlopen`、非商用社区许可限制广。 |
| 4 | RFC 0128 CLIP / DINOv2 目录嵌入服务 | *(未录入)* | **`L1→L2`** | PyTorch 权重加载与 `SHA256SUMS` 扎实；但 `clip-vit-b-32` vs `asset-vault` SQL `clip-vit-base-patch32` 致 **100% 检索不可见**，且绕过 `VRAMBudgetManager`。 |
| 5 | `Visual Jev` 3D 质检与 `mesh_align_3d` | `✅ 全面就绪` | **`L1→L2`** | `HttpJevTransport`（真实 vLLM `top_logprobs`）与 7-DoF `Sim(3)` 配准扎实；但 `model_evaluator` 永远走 HOG/Sobel 代理、`auto_fix` 伪报 `fscore_delta`、`jev_eval_bench` 实为离线合成表。 |
| 6 | ACEScg 风格提取 & 16px 手术刀合成 | `✅ 全面就绪` | **`L1`** | 数学与拉普拉斯/LAB 融合扎实；但 `@aether//style` 已升 `2.1.0` 出现四方漂移、`sam2_transport` 丢多点/标签/掩码且膨胀偏移、`composite/detector.py` 150L 死代码。 |
| 7 | 3D 逆向重建 (`ReconPipeline`) & 多品类 (`domains`) | `✅ 全面就绪` | **`L1`** | 经典 Harris+LK/TSDF/MC 与 `FoundaryTrellis2Backend` 真实；但 `delight.py` 恒等式自证、`_FoundaryGen3DAdapter` 退化 UV 球、`domains/orchestrator.py` 不发像素、`bench_adapters` POST 404 `/v1/infer`、`Mitsuba` 不调 `mi.render()`。 |
| 8 | 神经视频生成 (`Wan` / `VACE` / `Cloud` / `Scheduler`) | `✅ 全面就绪` | **`L0→L1`** | L4 真实 `Wan2.1-1.3B` 跑 `4/50` 场景 **0% 通过（4.9 dB）**；ControlNeXt 无训权、潜空间暖启动死代码、世界/相机法线混叠、光流偏置未读、`VACE` 丢 FGPP、`GoogleGenAITransport` 必崩。 |
| 9 | LoRA / Flow-GRPO 训练 & 物理驱动 RSI 飞轮 | `✅ 全面就绪` | **`L0→L1`** | Wan SFT 机械可跑但 `t` 量纲与速度符号反演、`fgpp_cond` 被丢弃、分片绕过许可防火墙；`Flow-GRPO` fp16 必崩且无真实解码 Oracle；`QuadForge` 6 轨全 MSE 桩；`RSI` 为纯仿真死胡同。 |
| 10 | `dervgen_serving` GPU 侧车（40 适配器） | `✅ 全面就绪` | **`L0→L1`** | 仅 **6** 适配器真载权 + **10** 实包/Worker 派发；**18** 适配器为虚构模块或合成测试网；**4** 个 `foundary` 配方启动即崩；存在 RCE/无鉴权/请求覆盖 `allow_mock` 等 P0 漏洞。 |
| 11 | 高定合成 (`couture`) / 形态迁移 (`morph`) / 解剖精修 (`refine`) | `✅ 全面就绪` | **`L0→L1`** | `couture-synth` 仅写 3 个 JSON（无 `.glb`）；`morph` 有真实 MCP stdio 接线但 `http_service.py` 与 `mcp_executor.py` 伪造全绿指标且暴露 RCE；`refine` CLI 默认原图直通。 |
| 12 | `JobBundleWorker` 跨仓调度 & `Data Inspector` | `✅ 全面就绪` | **`L0`** | `render-farm` 从未调用 `synapse worker run`（0/32 阶段匹配）；`video_to_asset.py` 直连 `asset-vault`/`render-farm` 破 `NG-4`；`data-inspector` 停滞 136 PR 且动画/视频/UV/指标均失效。 |

---

## 2. 对现有设计目标的元审查（为什么设计目标本身需要改进）

本轮审查发现，诸多工程缺陷并非孤立的编码失误，而是源于 **当前顶层设计目标自身存在 6 大结构性缺陷**：

1. **目标边界无限膨胀（Scope Creep 击穿 Layer 2.5 定位）**：
   原 RFC 0044 确立 `synapse` 为精悍的 **3D↔神经视频互操作 SDK 与无状态 Worker**；但随后持续叠加了 12.5k LOC 动捕与 73k 动捕库、40 适配器 HTTP 侧车（含内存任务队列与 Webhook 回调）、13k LOC `OmniMorph` 编排器（含 `--serve` 守护进程与自带渲染/GLB 栈）、直连 `asset-vault`/`render-farm` 的 `video-to-asset` 编排、6 轨 3D/VLM 训练器、15 套评测基准与 8.4k LOC Electron 桌面检查器，演变为 **34.2 万行巨石仓库**，导致 `NG-1`（无状态零服务端）与 `NG-4`（资产/算力解耦）多处失守。
2. **“全覆盖广度目标”取代了“端到端垂直打穿”**：
   规划长期以“把所有 RFC 阶段、适配器、训练模式、评测套件先铺全（靠 CPU Mock 跑绿）”为导向，结果导致横向铺开 32 个 Stage、40 个 Serving 路由与 15 套基准，却连最核心的 **ControlNeXt FGPP 引导视频生成** 仍处于 `0% pass / 4.9 dB` 未训权状态，**核心价值主张（3D 精准控制神经视频）尚未真正闭环**。
3. **评测设计目标混用“契约测试”与“真实模型基线”**：
   大量基准（`GenTex-Bench`、`Couture-E2E`、`Dynamic4D-Bench`、`Jev-Eval-Bench`、`RSI-Flywheel-Eval`）本质是纯 CPU 合成契约单测，却被归入统一基线 JSON 并标注 `is_mock: false`；`4track.v2` 榜单更强行将不同子系统的指标拼成单一“视频模型冠军”，制造了“反作弊规则越写越多，真实基线却失真”的治理悖论。
4. **安全与合规目标缺少“纵深防御与唯一事实源”约束**：
   合规防火墙按需求零散补丁式堆叠，导致全仓长出 **7 份互相漂移的 SPDX 白名单**、请求参数可覆写服务端 `allow_mock`/`strict_real_3d`、分片训练丢弃许可证元数据、以及 HTTP 侧车零鉴权与任意命令执行漏洞。
5. **“Tier Q1 单仓隔离”演变为“跨仓真接线长期失联”**：
   仓内 2,650 个单测在 Mock/隔离环境下全绿，却对外部消费方的真实启动参数（`foundary --model`）、SQL 查询字面量（`asset-vault clip-vit-base-patch32`）、DAG 阶段名（`render-farm` 0/32 匹配）与上游演化（`@aether//style 2.1.0`）完全失明。
6. **缺乏代码规模、脚本边界与文档生命周期的硬预算（熵增失控）**：
   `M71–M73` 曾将单文件压至 `<= 722 LOC`，但缺乏持续守护门禁，仅 200 个 PR 后又反弹至 **90 个 `>700 LOC` 文件**（最高 `3,269 LOC`）；`scripts/` 堆积 **29.3k LOC** 重业务逻辑；9 份活计划与 97 篇文档并存，Agent 与工程师已无法在不翻阅 git 历史的前提下分辨真实待办。

---

## 3. 全链路 12 大环节实现穿透审计（源码逐行实证）

### 环节 1：跨语言线格式、原生桥接与守护门禁 (`fgpp/`, `bridge/`, `schemas/`, `tools/`)

- **扎实之处**:
  - `python/synapse/fgpp/{schema,frame,io,torch_bridge}.py` 实现完整的 15 标量通道（`34 B/px`）OpenEXR 读写、SO(3) 行列式校验、Vulkan/OpenGL 深度解析与 DLPack 零拷贝桥接。
  - `bridge/aether_bridge.py` 与 `bridge/aether_geo_worker_client.py` 真实对接 `@aether//{geo,metrics,color,animation,compress,asset_ir}`；`bridge/hitl.py` 实现文件锁 + 原子替换的 900s 熔断账本；`bridge/http_security.py` 实现带 IP 钉扎与 TLS SNI 保持的 SSRF 防护。
- **关键缺口与缺陷**:
  1. **`schemas/fgpp.v1.0.schema.json` 漂移被 `wire_guard.py` 掩盖**: `fgpp/frame.py:543-569` `save_metadata()` 输出的 `schema`、`coordinate_system`、`matrix_layout`、`channels`、`focal_length_mm` 等字段均不在 `schemas/fgpp.v1.0.schema.json:8-122` 中；`tools/wire_guard.py:404-417` 改与硬编码集合比对从而假绿。
  2. **`schemas/asset_recon_spec.v1.schema.json` 未注册校验**: `schemas/` 有 9 份 Schema，`wire_guard.py:320-401` 仅注册 8 份。
  3. **`wire_guard.py`（1,314 LOC）多重盲区**: `L214-215` 忽略额外字段；`L286-299` 用子串 `compact in scan_lower` 校验 C++ 头文件（`"tint"` 命中 `"int"` 恒真！）且不检版本与范围；`L1067-1071` 解析的 `--check` 标志在 `main()` 中从未引用；仅验证到 `SYN-RFC-0072`。
  4. **`import_dag_guard.py` & `sync_ruff_ssot.py` 盲区**: `import_dag_guard.py` 仅扫 `python/synapse/` 未纳管 `python/dervgen_serving/`（放过了 `morph/cli.py:499 → dervgen_serving.server` 反向环！），`L447` 静默跳过 `UnicodeDecodeError`；`sync_ruff_ssot.py:150-170` 不校验 `lint.ignore` 与 `per-file-ignores`。
  5. **`FoundaryClient` 目录严重分裂 + Zip-Bomb 安全漏洞**: `bridge/foundary_client.py:26-90` 缺失 **20** 个真实 `dervgen_serving` 服务（如 `wan4_open`、`open_delight`、`face_gnm_fit`、`trellis2`），却保留 10 个已不存在的旧服务；`L718` `zlib.decompress` 无解压字节上限（Zip-Bomb 风险）；`L178-186` 基类 `poll_job()` 静默返回 `succeeded`；`submit_job`/`poll_job`/`submit` 漏传 `Authorization` 与 `TraceContext`。
  6. **`http_security.py:290-307` 重定向鉴权泄露**: `SafeRedirectHandler` 继承标准 `HTTPRedirectHandler`，跨源重定向时未剥离 `Authorization` 头。
  7. **`fulgur_bridge` / `caelum_bridge` / `vg_bridge`**: `fulgur_bridge.py` 在 `python/synapse/` 内 **0 非测试调用方**；`caelum_bridge.py` 未封装 `FGPPBatchSession` 且静默吞异常（`L40-179`）；`vg_bridge.py` + `render_core/backend.py`（8L 存根）残留已退役 `vg-core` 遗产；`fgpp/io.py:509,604-631` 重复解析 `metadata.json` 并复制代码。

### 环节 2：色彩主链、风格对齐、手术刀合成与基础渲染 (`style/`, `composite/`, `render_core/`, `viewer/`)

- **扎实之处**: `style/aces_color.py` 的 $C^1$ 二次双射软肩与 `composite/blend.py` 的 16px LAB 环带 + 拉普拉斯金字塔 + EDT 融合实现严谨；`render_core/{camera_math,morphology,pyramid,mesh}.py` 质量良好。
- **关键缺口与缺陷**:
  1. **`@aether//style` 四方契约漂移**: `../aether/style/include/aether/style/style_types.h` 已真实落地且升至 `kCurrentSchemaVersion = "2.1.0"`（`ambient_ratio = 0.2f`，4 层结构含 `CategoryMaterialOverride` 与 7D `OntologyBinding`），而 `synapse` 文档仍称“规划中”；同时 `schemas/style_profile.v2.0.0.schema.json`（`ambient_ratio=0.3`, `tint ∈ [-1,1]`）、`style/descriptor.py:41-57`（`ambient_ratio=0.2`, `tint ∈ [-100,100]`, `contrast ∈ [0,10]`）与 `style/profile_mapper.py:17-46`（输出不兼容任何一方的 `"style_profile.v2.0.0"` 嵌套字典）四方互不兼容。
  2. **`aces_color.py` 与 `extractor.py` 瑕疵**: `ciede2000_delta_e`（`L503`）从未委托 `aether_bridge.native_compute_ciede2000`；`extractor.py:126,143` 将 `contrast`/`saturation` 截断到 `5.0`（超出 JSON Schema 上限 `2.0`）。
  3. **`sam2_transport.py` 与 `composite/` 缺陷**: `FoundarySAM2Backend.segment_video`（`sam2_transport.py:339-348`）丢弃多点点击、点正负标签 `point_labels` 与 `mask` 提示；`_box_dilate`（`L464-484`）cumsum 索引偏移产生非对称错位；`composite/mask.py:269-280` 未防御 `f_res.combined_mask is None` 崩溃；`composite/detector.py:164-318` 存在 ~150 LOC 未使用死复制代码；`render_core/rasterizer.py:157` 跨层直导 `caelum._native`；`models/loader.py:164` 声称组合茶壶实为压扁球体；`viewer/server.py:184` 漏检输出路径祖先 symlink。

### 环节 3：神经视频生成适配、因果滑窗与路由编排 (`adapters/`, `orchestration/`)

- **扎实之处**: `DiffusersWanBackend` 真实加载 `WanPipeline`（已在 L4 跑出 5 帧）；`ConditionScheduler` 的 $W=97/S=64/\Delta=33$ 规划与 `LoRAManifest` SHA-256 + Gram-Schmidt 正交化实现完整。
- **关键缺口与缺陷**:
  1. **ControlNeXt 无训练权重 & 实卡 0% 通过**: `wan_diffusers.py:26-76,294-443` 是自定义单层 `Conv3d(7, hidden_dim)`，无上游预训练权重；L4 实跑 `wan21_1_3b_l4_suite.json` 仅得 `PSNR 4.9 dB / SSIM 0.049 / IoU 0.168`（`0/4` 通过）。
  2. **潜空间暖启动与光流偏置均为死路径**: `wan_diffusers.py:542-611` 仅在 `payload.extra["intermediate_window"]==True` 时走潜空间融合，但 `WanAdapter.generate()` 从未设置该键且仅用像素级交叉淡入（`wan.py:1068`），即使设置也未注入去噪过程；`wan.py:807-842` 计算的 `flow_meta["occlusion_mask"]` 在全仓 **无任何消费者**。
  3. **坐标系混叠 Bug (`scheduler.py:702-718`)**: `SpatialMemory.render_reference()` 输出 **世界系**法线，而 `WanAdapter` `control_tensor[1:4]` 存 **相机系**法线，`inject_spatial_memory_control()` 未乘 `view_matrix[:3,:3]` 直接混入，相机旋转时法线完全错乱；`compute_latent_flow_operator`（`L940`）把 `>5 px/frame` 的正常运动判为遮挡且未除 `spatial_block=8`。
  4. **`VaceAdapter` 断链与 `FoundaryHttpTransport` 崩溃**: `DiffusersVaceBackend.submit()`（`vace.py:805-826`）完全丢弃 7ch `fgpp_control_tensor`；`FoundaryVaceBackend`（`L396`）默认打不存在的 `/v1/vace`；`wan.py:190` 对含 `np.ndarray` 的 `payload.extra` 调 `json.dumps` 必崩；`telemetry.py:220` 仅识别小写 `14b`/`1.3b` 两种模型名。
  5. **`CloudAdapters` 零调用方且真实 SDK 必崩**: `Seedance`/`Kling`/`Veo`/`GeminiOmni` 在 `python/synapse` 中 **0 生产调用方**；`GoogleGenAITransport.submit_segment()`（`cloud.py:952-974`）同步读取长异步操作 `op.frames`（真实 `google-genai` 必抛 `CommercialPolicyRefusalError`），且丢弃锚点图与运镜参数。
  6. **`ProviderRouter` 语义错替与目录分裂 (`orchestration/provider_router.py`)**: 将 29 份档案拆在 `models/profiles.py` 之外，且把 `hamer`（手部网格）错替为 `wham_comm`（全身动捕）、把 `hairstep_strand_v1`（发丝曲线）错替为 `trellis2_4b`（静态网格）而无视同文件 `L478` 已定义的 `classical_orientation_strand_solver`；与 `adapters/cloud.py` 环境变量体系完全割裂。

### 环节 4：Video-to-3D 重建、动捕与可微闭环 (`recon/`, `recon/geometry/`, `recon/loop/`)

- **扎实之处**: `recon/geometry/`（双轨 `@aether//geo`）、`kinematics.py`（Schmitt 触地 + 两骨 IK）、`hymotion_codec.py`（纯 NumPy 201D `o6dp` + L4 真权重实证）、`donor_probe_router.py`（真 ViT-B/14 加载）、`trellis2.py`（真编码传输关键帧）、`FulgurSlangADRendererAdapter` 与 `AnalyticUVInverseOptimizer` 质量扎实。
- **关键缺口与缺陷**:
  1. **82 文件 43.6k LOC 单体膨胀**: 把视频 SfM/TSDF、12.5k LOC 动捕/BVH/73k 动捕库/HY-Motion、ComposableHuman、3DGS/USD、可微反演 7 个不相关域混装在平坦目录 `recon/` 中，15 个文件 `>800 LOC`。
  2. **四大 R-GOV-03 假绿/自证缺陷**:
     - `recon/delight.py:200-215`: `albedo = rad / shading` 后算 `relit = albedo * shading`（恒等于 `rad`），令 `specular_map ≈ 0`、`delta_e_residual ≈ 0`。
     - `recon/multiview.py:1413-1426`: `_FoundaryGen3DAdapter` 仅发 `{"num_views": N}` 不传图像，并静默回退到硬编码 1500+ 顶点 UV 球绕过白模下限。
     - `recon/pipeline.py:495-503,623-627,678-680`: 硬编码 15 帧交替左右脚触地；`depths is None` 时深度自对比（RMSE=0）；`jev_critic=None` 时伪造 `jev_score = 1.0 if is_manifold else 0.5`。
     - `recon/judge_solver_hybrid.py:186`: `DeterministicQuadSolverProtocol` 全仓 **0 实装实现**，`pipeline.py:720-728` 传入硬编码常量。
  3. **可微闭环与 HTTP 接线断点**: `loop/mitsuba_optimizer.py:450-550` 从未构建 Mitsuba 场景或调用 `mi.render()`（仅 DrJit `albedo*NdotL + 0.04*NdotL^4`）；`bench_adapters.py:306` POST 不存在的 `/v1/infer`（404）且绕过 `safe_urlopen`；`tracking.py:930-935` 调用 `megasam` 仅传 `num_frames` 不传视频帧；`hymotion_client.py:198` 绕过 `safe_urlopen`。

### 环节 5：多品类重建、写实人脸 PBR 与高定资产 (`recon/domains/`, `recon/face_tex/`, `couture/`)

- **扎实之处**: `recon/face_tex/` 是全仓数学质量最高的子系统（`gnm_model.py` 无 pickle 安全加载 + 4 关节 LBS + 7-UDIM、`gnm_rig_bridge.py` 5 块零串扰标定、`GnmNumpyBaFitter`、`StaticUVRasterCache`、`delight_pbr.py` Huber SH2 与虹膜去高光）；`recon/domains/` 结构清晰且全部 `< 630 LOC`。
- **关键缺口与缺陷**:
  1. **`face_tex/pipeline.py:115-124` P0 自对比作弊**: `NEG-FT03` 可见区保护调用 `compute_light_flip_invariance(pack.albedo, pack.albedo, high_vis)`（自身比自身恒 `0.0`）并用 `min(1.5, ...)` 封顶；`ingest.py:283-324` `ServingFaceParser` 忽略 `serving_url` 直接抛 `30`；`fitting.py:902` 跳过 SHA-256 校验；`delight_pbr.py:324,424` 经典微法线与皱纹为正弦波合成。
  2. **`couture/` 实为 JSON 模板壳且与 `recon/domains/` 重叠**: `couture/synth.py:768-798` 与 `dervgen_serving/adapters.py:2120-2234` 形成循环调用——丢弃任何 3D 网格/贴图，仅传 2D 粗糙度网格并盖章 `_PART_TEMPLATES` 与 XOR 合成噪声，仅写出 3 个 JSON 文件（**零 `.glb`/贴图产物**）却标 `live_inference, weights_loaded=True`；`couture/bench.py:589-602,770-774,839,889` 用粗糙度 `.npy` 充当切线法线高频能量、缺 `TANGENT` 时伪造正交切线通过、向上钳位 `hf_energy`，且 `G-CHS-03` 只检标量 `baseColorFactor`。
  3. **`recon/domains/` 缺口与 L1 刷分**: `AssetDomain.face_pbr` 已声明（`base.py:33`）但从未注册；`orchestrator.py:271-287` HTTP 调远程模型仅发 `num_views` 不传像素/方向图；`geometry_ops.py:177` 凹腔 SDF 符号判定失效；`evaluate_pbr_delight_purity(None)` 与缺失代理默认自动通过多个硬门禁；L1 修复向平坦粗糙度注入 `sin*cos` 伪噪声（`L353`）或直接克隆整网冒充宝石/水晶分件（`jewelry.py:378`, `footwear.py:411`）。

### 环节 6：多模态形态迁移与局部解剖精修 (`morph/`, `refine/`)

- **扎实之处**: `morph/revolve_calibrator.py`（加权 RANSAC + 双椭圆透视求解）、`morph/mcp_executor.py` 真实 JSON-RPC 2.0 stdio 对接 `forgekit-mcp`；`refine/{fusion,stitcher,tiled_executor,gates}.py` 具备工业级拉普拉斯/泊松/LAB/光流 EMA 缝合信号处理能力。
- **关键缺口与缺陷**:
  1. **`morph/http_service.py:132-254` & `morph/mcp_executor.py:1266,1324-1388` P0 伪造指标与 RCE**:
     - `http_service.py` 伪造 `ssim = sil_iou * 0.96`、`lpips = (1 - ssim) * 0.65` 与全部 5 域通过指标（如 `faceJevCriticScore = max(0.85, ssim)`），直接喂给 `grand-studio` `evaluateDomainMorphOracle`；
     - `mcp_executor.py` 即使在 Live MCP 下仍硬编码 `microsurface_b256_passed=True`、`jev_cleanliness_score`、`ba_px`、`target_au_err=0.04`，且 DINOv2（`L1324-1334`）拿**两张目标参考图互相比较**而非比对变形渲染图；
     - `http_service.py:335-361` 接受外部 HTTP `forgekit_mcp_cmd` 执行任意 shell 命令且读写任意路径；`morph/perception.py:88` 与 `ai_planner.py:217` 绕过 `safe_urlopen`。
  2. **`refine/` CLI/Stage 路径退化为原图直通**: `LocalRefinementPipeline.run()`（`pipeline.py:228-413`）根本不接收 `depth_maps`/`normal_maps`/`gallery`，导致 `HandRefiner`（无深度时返回未改动副本）与 `FaceRefiner`（无图库时返回未改动副本，有图库时仅用 512D 均值改 ±5% 亮度）实为空操作；传 `foundary_client` 时（`L425`）不发图像像素；`FOOT`/`HAIR`/`FULL_BODY` 为空操作；零 MANO 3D 拟合与零 ArcFace Cross-Attention。

### 环节 7：训练、Flow-GRPO RL、RSI 飞轮与物理评估 (`training/`, `rl/`, `rsi/`, `physics/`)

- **扎实之处**: `feature_store.py` 真加载 `AutoencoderKLWan` + `UMT5`；`trainer.py` + `backbone.py` 可对真实 `WanTransformer3DModel` 执行 PyTorch LoRA 更新并导出 `.safetensors`；`sde_explorer.py` + `flow_grpo.py` 实现了完整三阶段解耦 Flow-GRPO 数学与 4 信号 `RewardHackingDetector`；`physics/analytical_evaluator.py` 实现了真实 2D 凸包 ZMP 与 `cKDTree` 穿透；`mujoco_evaluator.py` 真实编译并步进 MJCF。
- **关键缺口与缺陷**:
  1. **Wan 2.1 真实微调数学与条件注入断裂**: `_lora_losses.py:18-30,67-71,188-192` 传入 `[0, 1]` 时间步与反向速度目标 `x_1 - x_0`（而 Diffusers Wan 用 `[0, 1000]` 与 `eps - x_0`）；`_lora_losses.py:90-93` 导致 `fgpp_cond` 被 Diffusers `WanTransformer3DModel` 静默丢弃；`backbone.py:390-404` 将全部分片预加载进 RAM 且锁死 `B=1`（`FrameBucketSampler` 0 调用方）；`losses.py:548-575` LocalDPO 分支在 `B > 1` 时发生批次坍缩；`qlora.py:186` 8-bit 错走 NF4 且每步重分配 codebook。
  2. **许可证防火墙全仓多点穿透**: `backbone.py:317-376` `prepare_lora_training_batch` 丢弃 `license_spdx`/`source_model_id` 使分片训练完全绕过 `_license_guard.py`；`rl/*`、`packager.py`、`jev_trainer.py` 只检反蒸馏不检商用 SPDX；`quad_corpus_ingestor.py`、`quadforge_tracks.py`、`jev_defect_factory.py`、`dataset_ingestion.py` 使用分裂的本地白名单或 0 反蒸馏校验；`require_license_metadata=False` 默认放行无标签样本。
  3. **`Flow-GRPO` 实卡必崩 & 伪奖励 Oracle**: `sde_explorer.py:183-211` 硬编码 `float32` 零 `autocast`，在真实 fp16/bf16 Wan DiT 上 dtype 崩溃；CLI 无真解码 `candidate_builder`，连 Colab E7（`_colab_real_gpu.py:1383-1417`）都不调 VAE 解码而是用 `tanh(mean(lat))` 捏造 16 节点火柴人与硬编码 0 缺陷；`CompositeRewardModel` 默认永远跑 HOG/Sobel 代理且缺失层默认给 `0.75–1.0` 放行分。
  4. **3D/VLM 训练与 RSI 飞轮完全未闭环**: `QuadForgeTrackTrainer` 6 轨全跑 `mse_loss` 且 0 调用方（`cli/_lora.py:448` 静默忽略 `--track a1|a2|b|r|u`）；`JevTwoStageTrainer.train()` 为纯 Python 线性逻辑回归（`train_qlora_module` 0 调用方且断签）；`RLRSIClosedLoopOrchestrator` 对非 GRPO 模式 0 训练、丢弃挖掘样本（`L269`）、仅改字符串 `active_weights_id`；`inspect/flywheel_exporter` 导出的 `PreferencePair` JSONL 在全仓 **无任何训练消费方**，`cli/_rl.py:221` 混写两种不兼容 Schema。
  5. **`physics/` 伪装外部模型桩与仿真失效**: `fit_external_smplx`（`L242`）与 `recover_hand_towel_grasp_pins`（`L289`）仅检查目录存在改标签，实际零模型加载、以恒等式制造 `0.0 mm` 滑移；`analytical_evaluator.py:203,239` 用无加权均值当 CoM 且把腾空脚投影为有效支撑面；`mujoco_evaluator.py:84,112` 仅跑 40ms 第 0 帧被动布娃娃且 `contype=1/conaffinity=2` **彻底关闭了身体自碰撞**（0 生产调用方）。

### 环节 8：3D 智能质检与 Visual Jev (`inspect/`)

- **扎实之处**: `geometry_gate.py`（双轨 `@aether//geo`）、`mesh_align_3d.py`（真 6/7-DoF ICP）、`jev_critic.py`（真 vLLM `top_logprobs` Fail-Closed + 7B→72B 级联 + 异构集成）与 `eval_report.py` 工程严谨。
- **关键缺口与缺陷**:
  1. `model_evaluator.py:536-543` 调 `dino_cosine_sim`/`lpips_vgg` 默认 `backend="auto"`，永远静默输出 HOG/Sobel 代理分；
  2. `auto_fix.py:491,496,582` 的 `"auto_remesh"` 不做重拓扑、`"auto_inpaint_texture"` 不做贴图补全，且 `_manifold_check_fn` 伪造 `fscore_delta`；
  3. `flywheel_exporter.py:279` 遗漏 3 项 QuadJev 动作直接 `skipped`；
  4. `face_jev_critic.py:402` 直调 `urllib.request.urlopen` 绕过 `safe_urlopen`；
  5. `align.py`（仅 3-DoF 球面轨道，非 6-DoF）与 `macro.py`（用线性对手 RGB 冒充 CIE ΔE）均 0 CLI/Stage 接线。

### 环节 9：无状态容器执行核与双入口 CLI (`pipeline/`, `cli/`)

- **实际阶段盘点**: 已注册 **32 个阶段名 / 31 个处理函数**（`video_to_3d_invert`/`inverse_reconstruct` 互为别名，`text_to_motion` 漏写于 `ARCHITECTURE.md`）。
- **关键缺口与缺陷**:
  1. **`inspect_refine` 产物损坏 Bug (`stages/inspect.py:166-170`)**: 直接向 `manifest.outputs["refined_mesh"]`（即 `.glb` 路径）写入 JSON 字符串！
  2. **`video_to_asset.py` 架构红线与逻辑漏洞**: `L1026` 直调 `asset-vault` REST、`L1583` 直调 `render-farm` REST（违背 `NG-4`）；`L1701` 无条件跑 Stage 1；`L921-936` 丢弃 Stage 1 推理张量。
  3. **多处 Stage 简陋/契约漂移**: `stages/core.py:26` `fgpp_validate` 仅检 `metadata.json` 不读 EXR；`stages/_core_io.py:99` 残留 `np.tanh` 色调映射；`stages/core.py:125` 缺参时静默回退 `"mock"`；`stages/recon.py:215` `kinematic_distill` 静默合成触地；`stages/rl.py:115` `rl_flow_grpo_train` 需内存 Python 对象，无法从 JSON `JobBundle` 执行；`stages/workflow.py:189,255` `morph_run` 越出沙箱且允许执行 `forgekit_mcp_cmd`；`schemas/job_bundle.v1.0.schema.json` 缺失 3 个新 `closure_type` 且 `write_capability` 类型不匹配。
  4. **CLI 退出码与语法分裂**: `morph/cli.py:10-18` 用 `20` 表质量失败（应为 `40`）、用 `50` 表异常（全局 `50` 为 `NOT_IMPLEMENTED`）且 `--serve` 违背单次退出红线；`cli/_couture.py:115` 异常逃逸 JSON 封装；`cli/_recon.py:1819` `face-texture` 质量失败仍退 `0`；`cli/_app.py:137` 漏判连字符子命令 `video-to-asset`；12+ 评测基准滞留 `scripts/run_*.py` 未收归 `synapse-bench`（其中 `run_jev_eval_bench.py` 连 `--json` 都缺失）。

### 环节 10：GPU 推理侧车 (`python/dervgen_serving/`, 40 适配器 + 6 嵌入路由)

- **40 适配器真实分层审计**:
  - **真载权重实跑 (6 + 6 嵌入路由)**: `dinov2_embed`, `arcface_r100`, `face_gnm_fit`, `sam2`, `face_landmark_ba`, `flux` + RFC 0128 CLIP/DINOv2 6 路由；
  - **已接真实上游包或仓内隔离 Worker (10)**: `gvhmr`, `gvhmr_motion`, `motion_extract`, `hy_motion_1_0`, `hy_motion_1_0_lite`（4 个 `scripts/workers/*.py`）+ `face_parsing`, `face_delight_iclight`, `face_uv_inpaint`, `dust3r_sam2`, `instantmesh`；
  - **泛型包装存在上游签名失配且无 Worker 脚本 (6)**: `trellis`, `trellis2`, `hunyuan3d`, `triposg`, `mv_adapter_iclight`, `couture_synth`（泛型调 `.from_pretrained().run(inputs=..., params=...)` 不匹配真实上游 API）；
  - **虚构模块 / 必崩 API / `neural_models.py` 合成测试网 (18)**: `face_flame_fit`（调 `FaceLandmarker.from_pretrained` 必崩）、`composable_human` / `face_pbr_decompose` / `wan4_open` / `vdm_upscaler_8k` / `diffusion_renderer` / `delight_open` / `open_delight` / `wham_comm`（虚构包路径 + NumPy 启发式）+ 9 个纯 `neural_models.py` 测试网（`human_parsing`, `wham`, `unirig`, `hamer`, `smirk`, `multi_hmr`, `buddi`, `mv_adapter`, `decloth`）。
- **P0 安全、资源与边界缺陷**:
  1. `POST /api/v1/morph/run` 任意命令执行 RCE + 任意文件读写 + SSRF；
  2. 任意 HTTP 请求可通过 `params: {"allow_mock": true, "strict_real_3d": false}` 覆写服务端 Fail-Closed 策略；
  3. 8/13 个非商用适配器默认 `enforce_commercial_firewall=False`；
  4. 零 HTTP 鉴权 + `Access-Control-Allow-Origin: *` + `UnirigAdapter`/`CoutureSynthAdapter`/`GvhmrAdapter` 任意文件路径读写 + `GvhmrMotionAdapter` 在多线程服务器内修改全局 `os.environ`；
  5. `VRAMBudgetManager` 未接 `allocated_vram_probe`（碎片看门狗永久失效）、不管理 `Base3DModelAdapter`、被嵌入与 Morph 路由完全绕过；
  6. 侧车膨胀越界 `NG-1`（内置 `_jobs` 异步队列、Morph 多步工作流编排、Asset-Vault Webhook 推送），且 `synapse/morph/cli.py:499` 反向导入 `dervgen_serving.server` 破坏单向依赖。

### 环节 11：评测基准、指标、数据集、基线与 `scripts/` (`metrics/`, `bench/`, `benchmarks/`, `data/`, `scripts/`)

- **15 套评测基准与全部基线 JSON 核实结论**:
  - **真 GPU 实测证据仅限局部**: `gpu_smoke_real_wan_l4.json`（L4 5f 烟测，但用 `synthetic_fallback` FGPP 与未训权 ControlNeXt）、`motion_bench/baseline_v1.json` 仅 `A01` 1 条 T4 GVHMR、以及 `face_tex_bench/baseline_v2.json` 的 `cpu_gnm` 真权重 CPU（+ 文档记载的 `HY-Motion-1.0-Lite` L4 实测）。
  - **严重失真/掺假基线**:
    1. `wan21_1_3b_l4_suite.json`: 仅跑 `4/50` 场景（`128×128×5f`，**`0/4` 通过**），3 个外部场景回退圆柱/立方体，场景 4 用 `MockDiffusionRendererBackend`，**Track-1 数值 (`4.25/0.78/0.92/1.08`) 在所引 `recon_bench/baseline_v1.json` 中完全不存在**，且含非法 JSON `NaN`；
    2. `leaderboard.json`: 将 `0/4` 通过的拼装结果标为 `"passed": true` 与总冠军，且 `mock_clean` 的 `hardware`/`git_sha`/`fvd_is_proxy` 与 `mock_clean.json` 矛盾；
    3. `couture_bench/baseline_v1.json`、`dynamic_4d_bench/baseline_v1.json`、`jev_eval_bench/baseline{,_face}_v1.json`、`face_tex_bench/baseline_v2.json#gentex_r6`、`motion_bench/manifest_probes_v1.json` 均为 **100% 合成硬编码或离线线性合成表**（含字面量 `dual_renderer_delta_e00 = 0.85/0.75`、`AUROC = 1.0`），却标 `is_mock: false`；
    4. `M90-06`、`M91-02`（Colab E1–E7 真跑）与 `M91-03`（Serving 实卡 Parity & CUDA VRAM LRU）在仓库内仍 **0 真实 GPU 报告落盘**，且 `_colab_real_gpu.py` 中 E1 用亮度伪深度、E7 用火柴人伪 Oracle。
  - **指标库与数据集关键缺陷**:
    - `compare.py:32,310` 将完美 `uv_stretch=1.0` 错惩为 `0.50`；`profiles.py:435` 不拦截 `dino_is_proxy`/`lpips_vgg_is_proxy`；`perceptual.py` `backend="auto"` 永不选神经模型且 DINOv2 每次从盘重载+纯 CPU；`temporal.py` 用 2 帧切片算秩 `<= 3` 的 512×512 协方差并标 `fvd_is_proxy=false`，默认 `l1` 绕过 `@aether//metrics`；`face_texture.py` 零 ArcFace 加载并重复手写 FLIP 代理；
    - Track-B 黄金 EXR（17f 与 97f `frame_000000_sha256` 相同）实为 `SoftwareRasterizer`；`*_suite_ext_v1.json`（16 条商用域资产）完全孤立 0 调用方；NB3 Web 0 实样入库；Track B 0/8 真人实拍；`scripts/` 达 **29,262 LOC**（3 套重复 Nightly 包装器中 `run_face_tex_bench_nightly_gpu.py` 在新 Colab 必崩；`setup_colab.sh` 违规在 Colab 编译 Bazel）。

### 环节 12：跨 12 仓真实契约、`Data Inspector` 与文档治理

- **跨仓 4 大 P0 真实断点**:
  1. **`foundary` → `dervgen_serving`**: `foundary/internal/service/serving_recipes.go:189-288` 用 `--model`（缺 `--host 0.0.0.0`）启动 `wan4_open`/`diffusion_renderer`/`gvhmr_motion`/`vdm_upscaler_8k`，而 `dervgen_serving/server.py:919` 仅认 `--service`，启动即 `argparse` 退出 `2`；目录缺 12+ 适配器、多 4 个幽灵服务、6 项 VRAM 漂移。
  2. **`render-farm` → `synapse`**: `render-farm/internal/worker/executor/default_registry.go:48-98` **零 `SynapseWorkerExecutor`**，全仓从未调用 `synapse worker run`；`VideoToAssetExecutor` 持 `StageRunner: nil` 写空桩；`AIInferenceExecutor` 仅映 9/40 服务且将 `MeshClean`/`QuadRetopo`/`TurntableThumb` 静默派给 `/v1/human_parsing`；37 个 `DAGStageType` 与 `synapse` 32 个 Stage **0 项精确匹配**。
  3. **`synapse` → `asset-vault` (RFC 0128)**: `clip_embedding.py:38-39` 写入 `"clip-vit-b-32"` / `"dinov2-vit-b-14"`，而 `asset-vault/internal/handler/visual_search.go:319` 与 `hybrid_search_filters.go:304` SQL 硬编码 `WHERE e.model_name = 'clip-vit-base-patch32'`（及 `'dinov2-vitb14'`），**导致 100% 写入的 CLIP 向量检索不可见**。
  4. **`synapse` → `grand-studio` / `asset-forge` (RFC 0124) & `tecton` (RFC 0020)**: `morph/http_service.py` 喂假指标且端口 `8090` vs `8080` 分裂；`forgekit/packages/mcp-server/dist/cli.js` 停留在 `Dec 2`；`hitl.py` `CommandIRRecord` 与 `@dervgen/tecton-types` `CommandIR` 线格式不兼容。
- **`tools/data-inspector/` (8,388 LOC) 现状**: 落后主干 136 PR（`aether@0.13.1` vs `0.17.6`）；实际为纯 HTML/JS + 4 Tab（非 React/非 5 Tab）+ CPU 软件光栅器（`--rhi` 为空壳）；动画/帧跳转为 no-op、UV 调试用面序号假色、不播 MP4、EXR 仅读第 1 帧、Metrics 面板永远显示无数据、不支持 FaceTex/ReconBench/MotionBench/Couture/Morph/Inspection v2 任何现代格式。
- **文档治理矛盾**: `SYN-RFC-0076 §9` 全标 `🔲 未开始` 与头部 `Pilot Sealed` 自相矛盾；`PLAN-EVAL-CAPABILITY-EXPANSION` `0/33` 勾选；`PLAN-GNM` `0/14` 勾选且未反映 `RFC 0127` 跨仓晋升；`DESIGN_3D_MODELING_PIPELINE_PANORAMA §7.1` 仍写 `PR-HM04..07` 未完；`ARCHITECTURE.md` 漏列 `text_to_motion`（写 31 实 32）；`CHANGELOG.md` 落后 82 PR 且有重复 `## [Unreleased]` 标题。

---

## 4. 全仓优先级差距与缺陷总台账 (`Gap & Defect Ledger`)

> 以下全部 **48 项核心差距（`16×P0` + `18×P1` + `14×P2`）** 一一映射至改进设计目标（[DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md](../../DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md)）与可落地实施计划（[PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md](../plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md)）。

### 4.1 P0 阻断级差距（安全漏洞、跨仓中断、R-GOV-03 假绿与合规穿透 — 16 项）

| ID | 类别 | 精确位置 (`file:line`) | 差距与危害描述 | 目标计划 PR |
| :--- | :--- | :--- | :--- | :---: |
| **`GAP-SEC-01`** | 安全/边界 | `dervgen_serving/server.py:828-841`, `synapse/morph/http_service.py:335-361`, `synapse/morph/cli.py:499` | 无鉴权 `/api/v1/morph/run` 接受任意 `forgekit_mcp_cmd` 执行 shell（**RCE**）及任意读写路径/SSRF；`synapse morph --serve` 反向导入 `dervgen_serving` 违背 `NG-1` | `PR-M92-01` |
| **`GAP-SEC-02`** | 安全/Fail-Closed | `dervgen_serving/{adapters.py:213,444, studio_adapters.py:1130,1590,2433, server.py:645-659}` | HTTP 请求体 `params` 可覆写服务端 `allow_mock`/`strict_real_3d`；零鉴权 + `*` CORS；3 适配器允许请求指定任意路径；`GvhmrMotionAdapter` 多线程改 `os.environ` | `PR-M92-01` |
| **`GAP-SEC-03`** | 安全/网络 | `bridge/foundary_client.py:718`, `bridge/http_security.py:290-307`, 5 处 `urllib.request.urlopen` | 无上限 `zlib.decompress`（Zip-Bomb）；跨源重定向泄露 `Authorization`；5 处绕过 `safe_urlopen`（`bench_adapters`, `hymotion_client`, `face_jev_critic`, `morph/{perception,ai_planner}`） | `PR-M92-01` |
| **`GAP-SEC-04`** | 商业/反蒸馏合规 | `training/backbone.py:317-376`, `dervgen_serving/{adapters,studio_adapters}.py`, 7 处 SPDX 列表 | 分片训练剥离 `license_spdx`/`source_model_id` 绕过反蒸馏与商用校验；8/13 非商 Serving 适配器默认关防火墙；RL/Packager/QuadForge/Jev 缺商用/反蒸馏门禁；7 份 SPDX 清单漂移 | `PR-M92-02` |
| **`GAP-XREPO-01`** | 跨仓中断 | `foundary/internal/service/serving_recipes.go:189-288` vs `dervgen_serving/server.py:919` | `foundary` 4 个 RFC-0116 配方以 `--model` 启动 `dervgen_serving`（仅认 `--service`）且缺 `--host 0.0.0.0`，容器启动立即崩溃（exit 2）；服务目录与 VRAM 严重失配 | `PR-M93-02`, `PR-M93-05` |
| **`GAP-XREPO-02`** | 跨仓中断 | `render-farm/internal/worker/executor/{default_registry,pipeline_dag_executor,ai_inference_executor}.go` | `render-farm` 零 `SynapseWorkerExecutor`（0/32 Stage 匹配）；`VideoToAssetExecutor` 空 `StageRunner`；`AIInferenceExecutor` 将 3 个 3D Stage 静默派给 `/v1/human_parsing` | `PR-M93-06` |
| **`GAP-XREPO-03`** | 跨仓中断 | `dervgen_serving/clip_embedding.py:38-39` vs `asset-vault/internal/handler/visual_search.go:319` | `synapse` 写 `clip-vit-b-32`/`dinov2-vit-b-14`，`asset-vault` SQL 硬查 `clip-vit-base-patch32`/`dinov2-vitb14`，**100% 写入向量检索不可见** | `PR-M93-01` |
| **`GAP-XREPO-04`** | 跨仓/SSOT | `../aether/style/include/aether/style/style_types.h:21` vs `synapse/style/*`, `tools/wire_guard.py:286` | `@aether//style` 已落地且升 `2.1.0`，`synapse` 仍称规划中并输出四方漂移的 `2.0.0` 字典；`wire_guard` 子串匹配 `"tint" in "int"` 漏检 | `PR-M92-06`, `PR-M93-03` |
| **`GAP-FAKE-01`** | R-GOV-03 假绿 | `recon/face_tex/pipeline.py:115-124` | `NEG-FT03` 可见区保护自对比 `pack.albedo` vs `pack.albedo`（恒 `0.0`）并 `min(1.5, ...)` 封顶 | `PR-M92-03` |
| **`GAP-FAKE-02`** | R-GOV-03 假绿 | `morph/http_service.py:132-254`, `morph/mcp_executor.py:1266,1324-1388` | 向 `grand-studio` 喂伪造 `ssim`/`lpips` 与 5 域全通过指标；Live MCP 伪造微表面/Jev/AU 指标且 DINOv2 对比两张目标图自身 | `PR-M92-03` |
| **`GAP-FAKE-03`** | R-GOV-03 假绿 | `recon/delight.py:200-215`, `recon/multiview.py:1413-1426`, `recon/pipeline.py:495,623,678`, `physics/skeleton_recovery.py:242,289` | `delight` 恒等式 `relit==rad`；`_FoundaryGen3DAdapter` 丢图像退化 1500v UV 球；`pipeline` 自对比深度与假 Jev 分；`physics` 伪装 SMPL-X 与恒零滑移桩 | `PR-M92-03` |
| **`GAP-FAKE-04`** | R-GOV-03 假绿 | `couture/synth.py:768-798`, `couture/bench.py:589,770,839,889`, `recon/domains/{geometry_ops,jewelry,footwear}.py` | `couture-synth` 丢网格写 3 JSON 却标 `live_inference`；`couture/bench` 用粗糙度充法线并向上钳位；`domains` 缺纹理自动过关且 L1 注入伪噪声/克隆假分件 | `PR-M92-03`, `PR-M94-04` |
| **`GAP-EVAL-01`** | 评测失真 | `data/baselines/synapse_bench_4track/{wan21_1_3b_l4_suite,leaderboard}.json`, `bench/compare.py:32,298,361`, `metrics/profiles.py:435` | `wan21` 基线含伪造 Track-1 数值与非标 `NaN`；`leaderboard` 给 `0/4` 通过模型颁 `passed=true` 且 mock provenance 错乱；`uv_stretch=1.0` 误惩为 `0.50`；`profiles.py` 放行 proxy DINO/LPIPS | `PR-M92-04` |
| **`GAP-PIPE-01`** | 运行时 Bug | `pipeline/stages/inspect.py:166-170`, `pipeline/video_to_asset.py:921,1026,1583,1701` | `inspect_refine` 把 JSON 写入 `.glb` 损坏网格；`video_to_asset` 直连 `asset-vault`/`render-farm` 破 `NG-4` 且 Stage 1 不可跳过、输出被丢弃 | `PR-M92-05` |
| **`GAP-TRAIN-01`** | GPU 训推断裂 | `training/_lora_losses.py:18,90`, `rl/sde_explorer.py:183-211`, `scripts/_colab_real_gpu.py:1383` | Wan Flow-Matching `t` 量纲 `[0,1]` vs `[0,1000]` 与符号反演、`fgpp_cond` 被静默丢弃；`Flow-GRPO` fp16 必崩且全仓零真实 latent→video/3D 解码 Oracle | `PR-M94-02` |
| **`GAP-PIPE-02`** | 跨服务断链 | `recon/bench_adapters.py:306`, `recon/domains/orchestrator.py:271`, `refine/pipeline.py:425`, `recon/tracking.py:930`, `face_tex/ingest.py:321`, `bridge/sam2_transport.py:339,464` | 5 处远程推理端点 404 或完全不传图像/视频帧（只传 `num_views`/`shape`）；`ServingFaceParser` 必抛 `30`；`FoundarySAM2Backend` 丢多点/正负标签/掩码且膨胀偏移 | `PR-M93-03` |

### 4.2 P1 重要功能与真实闭环差距（18 项）

| ID | 类别 | 精确位置 (`file:line`) | 差距与危害描述 | 目标计划 PR |
| :--- | :--- | :--- | :--- | :---: |
| **`GAP-VIDEO-01`** | 视频可控性 | `adapters/wan_diffusers.py:26-76,542-611`, `adapters/wan.py:807-842,1068` | ControlNeXt 无训练权重（L4 `4.9 dB / 0% pass`）；潜空间暖启动为死路径；光流偏置未消费；`FoundaryHttpTransport` 遇 `np.ndarray` 崩溃 | `PR-M94-01`, `PR-M94-06` |
| **`GAP-VIDEO-02`** | 视频/空间一致 | `adapters/scheduler.py:702-718,940`, `adapters/vace.py:396,805`, `adapters/cloud.py:952` | 世界系/相机系法线直接混叠；光流算子丢弃 `>5 px` 运动；`VACE` 丢 FGPP 且打不存在的 `/v1/vace`；`GoogleGenAITransport` 真实 SDK 必崩 | `PR-M93-04`, `PR-M94-01` |
| **`GAP-SERV-01`** | Serving 真实性 | `dervgen_serving/studio_adapters.py:806,1841,2345-3262`, `server.py:198,220,720` | 18 适配器为虚构模块/测试网、`face_flame_fit` 必崩、6 适配器泛型签名错配；`VRAMBudgetManager` 看门狗失效且遗漏嵌入/Morph/Base3D 适配器 | `PR-M93-02`, `PR-M94-04` |
| **`GAP-SERV-02`** | Serving 目录 | `bridge/foundary_client.py:26-90`, `orchestration/provider_router.py:510-534`, `python/pyproject.toml:20` | `FoundaryClient` 漏 20 个真实服务；`ProviderRouter` 语义错替（`hamer→wham_comm`, `hairstep→trellis2_4b`）；`dervgen-serving` 缺 6 项真实运行依赖 | `PR-M93-01`, `PR-M93-02`, `PR-M93-04` |
| **`GAP-TRAIN-02`** | 飞轮断链 | `rl/orchestrator.py:179,269,301`, `rsi/`, `inspect/flywheel_exporter.py:279`, `cli/_rl.py:221` | `RSI` 偏好对 JSONL 全仓无训练消费方；`Orchestrator` 非 GRPO 模式 0 训练且丢挖掘对；`cli/_rl.py` 混写双 Schema；`flywheel_exporter` 跳过 3 项 QuadJev 动作 | `PR-M94-03` |
| **`GAP-TRAIN-03`** | 3D/VLM 诚实化 | `training/quadforge_tracks.py:338`, `training/jev_trainer.py:327,445`, `training/backbone.py:390`, `training/losses.py:548` | `QuadForge` 6 轨全 MSE 桩 0 调用方；`JevTwoStageTrainer` 为纯 Python 逻辑回归；`run_lora_shard_training` 全载 RAM 且 `B=1`；LocalDPO 批次坍缩；T4 默认 bf16 错配 | `PR-M94-02`, `PR-M94-03` |
| **`GAP-RECON-01`** | 逆向/精修/物理 | `recon/loop/mitsuba_optimizer.py:450`, `refine/pipeline.py:228`, `refine/{hand,face}.py`, `physics/{analytical,mujoco}_evaluator.py` | `Mitsuba` 未调 `mi.render()`；`refine` CLI 默认原图直通且无 MANO/ArcFace；`MuJoCo` 40ms 被动布娃娃且关自碰撞；`analytical` 无权 CoM 与腾空支撑 Bug | `PR-M94-05` |
| **`GAP-RECON-02`** | 质检/自愈 | `inspect/model_evaluator.py:536`, `inspect/auto_fix.py:491,582`, `metrics/perceptual.py:183,198` | `model_evaluator`/`reward_model` 恒走 HOG/Sobel 代理；DINOv2 每次从盘重载+CPU-only；`auto_fix` 不重拓扑/不修贴图且伪报 `fscore_delta` | `PR-M92-04`, `PR-M94-03` |
| **`GAP-EVAL-02`** | 真卡基线空白 | `PLAN-M90#M90-06`, `PLAN-M91#M91-02/03`, `benchmarks/{recon,motion,face_tex,couture,jev_eval,dynamic_4d}_bench/baseline*.json` | 6 大真卡排行榜、Colab E1–E7 真跑与 Serving 离线-HTTP Parity/CUDA VRAM LRU 均 0 真实 GPU 报告；5 份基线实为合成夹具冒充 `is_mock=false` | `PR-M94-06` |
| **`GAP-EVAL-03`** | 黄金数据真值 | `data/manifests/golden_dataset_manifest.json`, `benchmarks/recon_bench/domains/*_suite_ext_v1.json`, `benchmarks/motion_bench/manifest_probes_v1.json` | Track-B 黄金 EXR 实为软光栅；10 外部场景回退圆柱/立方体；16 条商用 Domain 扩展资产 0 调用方；`manifest_probes_v1` 为离线正弦波；NB3 与 Track B 实拍为 0 | `PR-M94-06`, `PR-M95-04`, `PR-M95-06` |
| **`GAP-EVAL-04`** | 指标数学精度 | `metrics/temporal.py:239,485`, `pipeline/_bench_bundle_io.py:81`, `metrics/face_texture.py:76,404`, `scripts/run_4track_baseline.py:463` | 2 帧切片伪算 `fvd_is_proxy=false`；默认 `l1` 绕过 `@aether//metrics`；`face_texture` 零 ArcFace 且重复手写 FLIP；骨长漂移换算假设骨长恒 1m | `PR-M92-04` |
| **`GAP-CLI-01`** | CLI/Stage 契约 | `morph/cli.py:10-18`, `cli/_couture.py:115`, `cli/_recon.py:1819`, `cli/_lora.py:448,1031`, `cli/_app.py:137`, `stages/core.py:26,125` | `morph/cli` 退出码违背全局 SSOT；`couture` 异常逃逸 JSON；`face-texture` 质量失败退 `0`；`--track a1..u` 静默丢弃；`fgpp_validate` 不读 EXR；`neural_video` 默退 mock | `PR-M92-05` |
| **`GAP-SCHEMA-01`** | 契约 Schema | `schemas/{fgpp.v1.0,job_bundle.v1.0,asset_recon_spec.v1,style_profile.v2.0.0}.schema.json` | 4 份 JSON Schema 与 Python 运行时/C++ 头文件失步，且 `wire_guard.py` 漏检 | `PR-M92-05`, `PR-M92-06`, `PR-M93-03` |
| **`GAP-XREPO-05`** | 跨仓 CommandIR | `bridge/hitl.py:48-89` vs `tecton/packages/types/src/command-ir.ts:24-130` | `synapse` HITL 账本与生态唯一 `CommandIR` 线格式不兼容；`forgekit/packages/mcp-server/dist/cli.js` 过期 | `PR-M93-03`, `PR-M93-06` |
| **`GAP-XREPO-06`** | 跨仓版本下限 | `pyproject.toml:66,72`, `python/pyproject.toml:25`, `tools/data-inspector/native/MODULE.bazel:15` | `aether` 已到 `0.17.6`，`synapse` 仍锁 `aether-py>=0.9.1` / `aether-traceboard>=0.8.1` / `aether@0.13.1` | `PR-M93-02`, `PR-M96-01` |
| **`GAP-COLAB-01`** | Colab 工具链 | `scripts/run_face_tex_bench_nightly_gpu.py:50-105`, `workenv/google-colab/setup_colab.sh:37-157` | FaceTex Nightly 在新 Colab 必崩（不传代码/不建 venv/不归档）；`setup_colab.sh` 违规在 Colab 编译 Bazel 且漏 E5–E7 | `PR-M95-05` |
| **`GAP-DOC-01`** | 文档自相矛盾 | `SYN-RFC-0076 §9`, `SYN-RFC-0072`, `PLAN-{EVAL,GNM,HY-MOTION,M88,M89}`, `DESIGN_3D_MODELING_PIPELINE_PANORAMA §7.1`, `ARCHITECTURE.md`, `CHANGELOG.md` | 4 份已完结计划滞留 `active`；`SYN-RFC-0076 §9` 全标未开始；`PANORAMA` 称 HY-Motion 未做；`ARCHITECTURE.md` 漏 `text_to_motion`；`CHANGELOG` 缺 82 PR 且重复 `[Unreleased]` | `PR-M92-06` |
| **`GAP-GUARD-01`** | 跨仓自动化守护 | `tools/{wire_guard,import_dag_guard,sync_ruff_ssot}.py` | 缺少跨 `aether/foundary/render-farm/asset-vault/tecton` 自动契约核验脚本与文件 LOC / `safe_urlopen` / 基线分级守卫 | `PR-M92-06`, `PR-M96-02`, `PR-M96-03` |

### 4.3 P2 架构熵增、代码重复与可维护性差距（14 项）

| ID | 类别 | 精确位置 / 量化指标 | 差距描述 | 目标计划 PR |
| :--- | :--- | :--- | :--- | :---: |
| **`GAP-ARCH-01`** | 单体膨胀 | `python/synapse/recon/` (82 文件 / 43,579 LOC) | 7 个不相关域混装，其中 ~12.5k LOC 动捕/运动学/HY-Motion 应独立拆出为 `synapse.mocap` | `PR-M95-02` |
| **`GAP-ARCH-02`** | 巨石文件反弹 | 全仓 **90 个** Python 文件 `>700 LOC`（Top 3: `studio_adapters.py` 3,269L, `adapters.py` 2,947L, `morph/benchmarks.py` 2,325L） | 超出 `<= 800 LOC` 可维护红线，审计与并发 PR 冲突剧增 | `PR-M95-03` |
| **`GAP-ARCH-03`** | GLB/IO 重复 | 6 套独立 GLB 解析/写出器 + 4 套 `.obj` 解析器 + 8 份 `_sha256_file` | 存取器与坐标系约定各自漂移，维护成本成倍放大 | `PR-M95-01` |
| **`GAP-ARCH-04`** | 传输/追踪重复 | 3 套 zlib+b64 `__ndarray__` 编解码 + 3 套 `traceparent` 生成器 + 2 套 Foundary HTTP 传输 + 2 套 CUDA dtype 选择器 | 其中 1 套漏 Zip-Bomb 防护（直接引发 `GAP-SEC-03`） | `PR-M95-01` |
| **`GAP-ARCH-05`** | 领域重叠 | `couture/` vs `recon/domains/{apparel,footwear,jewelry}`; `morph/` vs `refine/` | 重复定义品类 OpenPBR、门禁与 `DomainGateReport` 同名类冲突 | `PR-M94-04`, `PR-M95-03` |
| **`GAP-ARCH-06`** | 死代码与遗留 | `composite/detector.py:164-318` (150L 死复制), `bridge/vg_bridge.py`, `render_core/backend.py`, `cli/_generate.py:93-255` | 历史退役模块与未用函数增加认知负担 | `PR-M95-01` |
| **`GAP-EVAL-05`** | 评测入口割裂 | 15 套评测套件仅 3 套接入 `synapse bench`，12 套散落 `scripts/run_*.py` | 报告 Schema 不统一、退出码不统一、新手/Agent 难以检索 | `PR-M95-04` |
| **`GAP-EVAL-06`** | 脚本层过重 | `scripts/` 57 文件 **29,262 LOC**（`run_serving_parity_suite` 2,098L, `run_cpu_verification` 1,865L 等） | 核心评测与数据工程代码被困在非安装脚本目录，难以复用与单测 | `PR-M95-05` |
| **`GAP-EVAL-07`** | Nightly 脚本重复 | 3 套重复 Colab Nightly 包装器（1,034 LOC）+ 废弃 `run_roundtrip_verification.py` (501L) | 同步维护失效导致 FaceTex Nightly 彻底坏死 | `PR-M95-05` |
| **`GAP-TOOL-01`** | 检查器僵化 | `tools/data-inspector/` (8,388 LOC, 停滞 136 PR, 4 Tab/CPU 软光栅/动画与指标失效) | 与 `ARCHITECTURE.md` 描述严重不符且零覆盖近半年全部新格式，需做明确退役或升级抉择 | `PR-M96-01` |
| **`GAP-PERF-01`** | 性能/内存债 | `perceptual.py` DINOv2 无缓存 CPU 运行；`caelum_bridge.py` 每帧重建 `OcioProcessor`；`interaction_solver.py` $O(N\times M)$ `cdist` | 真实高分辨率网格与多帧评测下耗时与显存暴涨 | `PR-M92-04`, `PR-M94-05` |
| **`GAP-CLEAN-01`** | 桥接封装不一致 | `aether_bridge.py` 新旧异常吞吐不一致且无锁改 `sys.path`；`render_core/rasterizer.py` 直导 `caelum._native` | 跨仓故障排查困难、并发测试偶发竞态 | `PR-M93-04` |
| **`GAP-DOC-02`** | 规划与 RFC 碎片 | 11 份 `SYN-RFC`（仅 3 份有 `rfc_status`）+ 20 份 `DESIGN` + 9 份 `PLAN` + `IMPLEMENTATION_PLAN.md` (1,023L) | 缺乏单一北极星目标与单一活待办清单，文档治理成本失控 | `PR-M92-06`, `PR-M96-06` |
| **`GAP-DOC-03`** | 细节文档失准 | `WIRE_CONTRACTS.md:20` FGPP 英文全称笔误；`models/loader.py:164` 茶壶注释失实；`telemetry.py` 仅支持 2 型号；`viewer/static_html.py` 相对路径与空位置崩溃 | 误导下游消费方与开发 Agent | `PR-M92-06`, `PR-M95-01` |

---

## 5. 结论：从“横向扩张”转向“纵深打穿”

`synapse` 最危险的错觉不是“功能不够多”，而是**“34 万行代码与 2,650 个单测全绿掩盖了核心链路未闭环与跨仓断链”**。当前最正确的工程战略是 **暂停新增平行领域 RFC，立即执行设计目标聚焦与 5 阶段纵深收口（`M92–M96`）**：
1. 先用 **2 周纯 CPU 闭环 (`M92`)** 彻底止血 P0 安全漏洞、许可穿透、R-GOV-03 假绿与文档失真；
2. 紧接 **跨仓契约合龙 (`M93`)** 打通 `aether//style`、`foundary`、`render-farm`、`asset-vault` 真实闭环；
3. 集中 GPU 与算法火力打穿 **4 条 P0 黄金垂直切片 (`M94`)** 并补齐真实 `Tier-G` GPU 基线；
4. 最后完成 **架构去重瘦身 (`M95`)** 与 **`v8.0.0` 自动化跨仓守护封板 (`M96`)**。

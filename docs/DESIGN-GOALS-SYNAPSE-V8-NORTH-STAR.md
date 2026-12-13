---
type: Architecture
title: "Synapse v8.0 改进设计目标、演进边界与架构北极星 (Refined Design Goals & North Star)"
description: "针对 2026-12 全仓深度审查揭示的六大目标失焦问题，重塑 synapse (Layer 2.5) 的六大核心设计目标 (DG-1..DG-6)、四级能力就绪阶梯 (L0–L3)、四条 P0 黄金垂直切片 (VS-1..VS-4)、严格有界上下文与六条硬化红线 (NG-1..NG-6)、三级诚实评测溯源 (Tier-S/C/G) 与量化北极星 KPI。"
tags: [synapse, architecture, design_goals, north_star, v8, bounded_contexts, evaluation, security]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
author: "Agent (gemini4-neon)"
stale_after: "2027-12-09T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, foundary, render-farm, asset-vault, forgekit, grand-studio, tecton, all-overview]
sources:
  - resource: "AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md"
    title: "Synapse 全仓设计目标、各环节实现与差距深度审查报告 (2026-12)"
  - resource: "../ARCHITECTURE.md"
    title: "Synapse 系统架构与跨文档对齐总纲 (SSOT)"
  - resource: "WIRE_CONTRACTS.md"
    title: "Synapse Wire Contracts & Interop Specifications (SSOT)"
  - resource: "PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md"
    title: "PLAN-M92-M96: Synapse v8.0 纵深止血、跨仓合龙与架构收敛实施计划"
---
# Synapse `v8.0` 改进设计目标、演进边界与架构北极星 (`Refined Design Goals & North Star`)

- **文档定位**: 面向 `v7.2.0 → v8.0.0` 演进周期的**历史顶层设计目标纲领**（已完成 `PLAN-M92-M96` 与 `PLAN-M97-M101` `L2` 封板；面向电影/游戏 **AI 原生 3D 资产构建流水线算法核** 的新一轮 `v9.0` 目标设计与五方边界重塑请直接参阅 **[design-synapse-v9-ai-3d-asset-core.md](design-synapse-v9-ai-3d-asset-core.md)** 与 **[plan-synapse-ai-3d-asset-core-rearchitecture.md](plan-synapse-ai-3d-asset-core-rearchitecture.md)** (`PLAN-0239`)）
- **实证依据**: [AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md](archive/audits/AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md)（`HEAD = 628dddc`，全仓 342k LOC + 跨 12 仓源码穿透审计）
- **配套执行计划**: [PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md](archive/plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md)（5 里程碑 · 10 波次 · 30 原子 PR）

---

## 1. 使命重申与定位纠偏 (`Sharpened Mission Statement`)

> **Synapse v8.0 唯一使命**：作为 DervGen 生态 **Layer 2.5 的“物理-神经互操作算法核、受控单卡 GPU 推理运行时与可信跨模态评测平台”**，以**最小可维护面积**打通确定性 3D 渲染（`aether` / `fulgur` / `caelum-core`）与神经生成/理解模型之间的**真实生产级双向闭环**。

### 核心定位纠偏（从 `v7.2.0` 到 `v8.0.0` 的范式切换）

| 维度 | `v7.2.0` 旧目标隐性偏差 | **`v8.0.0` 改进设计目标** |
| :--- | :--- | :--- |
| **能力边界** | 无限横向接纳新领域（工作流编排、任务队列、Webhook 推送、电子桌面器、6 轨桩训）→ 342k LOC 巨石 | **严格有界上下文（`DG-1`）**：核心互操作算法核 + 受控无状态推理原语 + 统一评测平台；一切调度/队列/资产平台直连/桌面 UI 剥离或归档 |
| **就绪定义** | CPU Mock 单测跑绿即标 `✅ 全面就绪`（24/24 全绿掩盖真卡与跨仓断裂） | **四级就绪阶梯 `L0–L3` + 垂直切片优先（`DG-2`）**：4 条 P0 黄金垂直切片（`VS-1..VS-4`）达 `L3` 前，**冻结新增平行领域 RFC** |
| **评测哲学** | 15 套割裂套件，合成夹具/离线表混标 `is_mock=false`，跨子系统拼分出榜 | **三级诚实溯源 `Tier-S / Tier-C / Tier-G` + 5 大标准域套件（`DG-3`）**：严禁拼装榜单、严禁 `0%` 通过获胜、严禁未标定代理过门禁 |
| **安全与合规** | 客户端可覆写 `allow_mock`/`strict_real_3d`、7 套漂移 SPDX 表、分片训练绕过防火墙、HTTP 侧车零鉴权 | **服务端权威 + 单源 SPDX/反蒸馏防火墙 + 纵深沙箱（`DG-4`）**：零任意命令执行、零未授权写盘、零无上限解压、100% 入口强制拦截 |
| **跨仓协同** | 单仓隔离自测全绿，但 `foundary`/`render-farm`/`asset-vault`/`aether//style` 真接线 4 处中断 | **可执行跨仓契约门禁（`DG-5`）**：跨 `aether`/`foundary`/`render-farm`/`asset-vault`/`tecton` 的 CLI 参数、SQL 模型名、Stage 名与结构体字段自动化锁步校验 |
| **复杂度控制** | 90 个 `>700 LOC` 文件、29.3k LOC 困于 `scripts/`、9 份重叠活计划 | **硬熵增预算（`DG-6`）**：独立 `synapse.mocap`/`synapse.io`、单文件 `<= 800 LOC`、脚本薄壳 `<= 300 LOC`、单一活规划入口 |

---

## 2. 六大改进设计目标详解 (`DG-1 ~ DG-6`)

### `DG-1`：有界上下文重构与硬化六条负向红线 (`Bounded Contexts & NG-1..NG-6`)

将 `synapse` 内部能力清晰划分为三类受控区域，禁止“研究原型直接伪装成生产能力”：

1. **核心生产域 (`Production Core` — 要求达到 `L2–L3`)**：
   - **互操作契约与桥接**: `fgpp/`、`style/`（对齐 `@aether//style 2.1.0`）、`composite/`、`bridge/`（统一 `aether`/`fulgur`/`caelum`/`foundary`/`tecton` 薄桥与安全编码）；
   - **共享基础 IO 与合规**: `io/`（唯一 GLB/OBJ/SHA-256 读写）、`models/`（唯一 `profiles` + `spdx` + `decontam` SSOT）、`render_core/`（仅作无头软光栅 Oracle 与相机/金字塔原语）；
   - **四大领域算法引擎**: `recon/`（静态/动态 3D 重建 + 统一多品类 `domains/` + `face_tex/` GNM-v3）、`mocap/`（从 `recon/` 拆出的动捕/IK/重定向/HY-Motion）、`adapters/`（Wan/VACE/LoRA 与真实云端异步协议）、`inspect/`（Tier-0 几何门禁 + `Sim(3)` 配准 + 真 Visual Jev）；
   - **无状态执行与评测核**: `pipeline/`（严格可 JSON 序列化的单次退出 `JobBundleWorker`）、`metrics/`、`bench/`（5 大标准套件）、`cli/`；
   - **纯推理侧车 (`python/dervgen_serving/`)**：仅承载已真实接线或显式隔离 Worker 的模型推理端点（**禁止**内置业务编排工作流、禁止反向被 `synapse` 导入）。
2. **受控实验沙箱 (`Experimental Sandbox` — 允许 `L0–L1`，强制显式标记 `experimental=True`)**：
   - 尚未具备真实生产权重或完整物理闭环的前沿能力（如 `QuadForge` 6 轨 3D/VLM 微调、神经发丝 `HairStep` 研究轨、`Mitsuba` 全路径可微反演、自动 `RSI` 多轮闭环）必须显式标记为实验态，缺失真实运行时严格退码 `50`（`NotImplementedStageError`）或 `30`，**严禁**以 MSE 桩或合成正弦波静默返回成功。
3. **剥离/退役决策域 (`Retire or Decouple`)**：
   - `tools/data-inspector/`（8.4k LOC 僵尸检查器）：在 `M96` 执行二选一硬决策（**强烈推荐方案 A：正式退役归档**，由 `asset-forge`/`grand-studio` 原生视口与自包含 HTML 报告全面替代；仅在明确业务刚需下走方案 B 升级）；
   - `bridge/vg_bridge.py` & `render_core/backend.py`：彻底清除历史 `vg-core` 遗产；
   - `couture/` 独立顶层包：并入统一 `recon/domains/` 品类框架（或仅保留薄门面），消除与 `domains/{apparel,footwear,jewelry}` 的双套标准。

#### 硬化后的六条绝对负向红线 (`NG-1 ~ NG-6`)

在继承既有 `NG-1..NG-5` 基础上，**收紧执行细则并新增 `NG-6`**：
- **`NG-1`（收紧）**：`synapse` 主包 **零常驻服务、零子进程拉起 HTTP 守护（移除 `synapse morph --serve`）、零反向导入 `dervgen_serving`**；`dervgen_serving` 严禁承载多步业务编排（剥离 `/api/v1/morph/run` 进程调度）、严禁承载持久化队列或数据库。
- **`NG-2`（扩展）**：`fgpp` 严格锁定 `@aether//fgpp`；**`style` 同步锁定已落地的 `@aether//style 2.1.0`**；`CommandIR` 锁定 `@dervgen/tecton-types`，严禁双头演进。
- **`NG-3`（维持）**：核心几何/拓扑/色彩/度规收敛至 `@aether//{geo,metrics,color}`，Python 仅留确定性 Reference Oracle。
- **`NG-4`（收紧）**：`synapse` 与 `pipeline/video_to_asset.py` **严禁直连 `asset-vault` 或 `render-farm` 业务 REST API**；所有资产访问与多阶段 DAG 编排由 Go 上游通过 `JobBundle` / Presigned URL / 中立连接器注入。
- **`NG-5`（维持）**：桌面端严禁内嵌 PyTorch；`dervgen_serving` 不向桌面端暴露无鉴权 `*` CORS 接口。
- **`NG-6`（新增 · 反自证与反静默降级铁律）**：**任何生产/评测路径严禁自对比（如 `x` 比 `x`）、严禁凭单一指标代数捏造另一指标（如由 `sil_iou` 乘常数造 `ssim`/`lpips`）、严禁跨不同子系统拼凑单一模型排行榜、严禁以未授权客户端参数关闭服务端安全或 Fail-Closed 开关。**

---

### `DG-2`：垂直切片优先战略 —— 四条 P0 黄金切片 (`VS-1 ~ VS-4`)

`v8.0.0` 的全部工程与 GPU 算力优先聚焦打穿以下 **4 条端到端黄金垂直切片**，每条切片必须达成 **`L3` 跨仓实机签收** 后，才允许启动下一批新特性 RFC：

```mermaid
flowchart LR
    subgraph VS1["VS-1: 静态资产 & 人脸 PBR 生产闭环"]
        V1A["多视角 / 单图输入"] --> V1B["Recon / TRELLIS.2 / GNM-v3\n(dervgen_serving + @aether//geo)"]
        V1B --> V1C["非自对比去光照 & OpenPBR\n+ 7-UDIM GLB"]
        V1C --> V1D["fulgur & caelum-core 双渲染器校验\n+ asset-vault 入库"]
    end

    subgraph VS2["VS-2: 动捕 / T2M & 可换装数字人闭环"]
        V2A["实拍视频 / 动作文本"] --> V2B["GVHMR / WHAM-Comm / HY-Motion\n(隔离 Worker + 地域/反蒸馏防火墙)"]
        V2B --> V2C["零滑步 IK + 真碰撞 MuJoCo 校验\n+ 65骨/GNM 单权 GLB 融合"]
        V2C --> V2D["render-farm JobBundle 调度\n+ MotionBench 真卡验收"]
    end

    subgraph VS3["VS-3: 商业检索嵌入 & Visual Jev 质检闭环"]
        V3A["3D 资产多视角 / 材质图"] --> V3B["CLIP (clip-vit-base-patch32)\n& DINOv2 (dinov2-vitb14)"]
        V3B --> V3C["asset-vault pgvector\n100% 可检索闭环"]
        V3A --> V3D["Tier-0 几何门禁 + 真 vLLM Jev\n+ L1 真实重拓扑自愈 + CommandIR 回流"]
    end

    subgraph VS4["VS-4: FGPP 物理可控视频生成 & LoRA 闭环"]
        V4A["真 fulgur Vulkan 15ch FGPP"] --> V4B["已训权 ControlNeXt + Wan 2.1\n(真潜空间暖启动 + 相机系空间记忆)"]
        V4B --> V4C["对齐 Flow-Matching LoRA/GRPO\n(真 VAE 解码物理奖励 Oracle)"]
        V4C --> V4D["Synapse-Bench 50 场景\n真实 GPU 非零通过率基线"]
    end
```

| 黄金切片 | 目标等级 | 关键实测达标线 (`v8.0` Exit Gate) |
| :--- | :---: | :--- |
| **`VS-1` 资产重建与人脸 PBR** | **`L3`** | `GNM-v3` + `Recon`（`TRELLIS.2` / `TripoSG` 真上游签名）+ `Couture` 产出真实分件 `.glb`/贴图；`NEG-FT03` 非自对比 `visible_protect_delta_e00 <= 1.5`；`win-dev` `fulgur` vs `caelum-core` 双渲染器实测归档。 |
| **`VS-2` 动作重建/生成与数字人** | **`L3`** | `foundary` + `render-farm` 真实调起 `synapse worker run`（`text_to_motion` / `kinematic_distill` / `composable_human_export`）；`MuJoCo` 开启自碰撞与 PD 跟踪；22 片段 `MotionBench` 真实 GPU 锚定。 |
| **`VS-3` 目录检索与 3D 质检飞轮** | **`L3`** | `synapse` 写入的 CLIP/DINOv2 向量在 `asset-vault` `visual_search` 与 `hybrid_search` 命中率 `100%`；真实 vLLM `Jev-Eval-Bench` 盲测基线归档；`CommandIR` 双向转换与 `PreferencePair` 真消费闭环打通。 |
| **`VS-4` FGPP 可控视频与 LoRA** | **`L3`** | 真 `fulgur` Track-B 黄金 EXR 替换软光栅；首版训练后 ControlNeXt 权重合入，真实 `Wan 2.1` 脱离 `4.9 dB / 0% pass`；Flow-Matching `t`/符号修正与 fp16 `Flow-GRPO` 真 VAE 解码奖励闭环在 Colab L4 跑通 `E1–E7` 零 Mock 回退。 |

---

### `DG-3`：三级诚实评测溯源与 5 大标准域套件 (`Honest 3-Tier Provenance & 5 Canonical Suites`)

1. **所有基线 JSON 与榜单强制声明 `provenance_tier`（三者物理分表、严禁互混）**：
   - **`Tier-S` (`synthetic_contract_probe`)**：纯 CPU 确定性夹具、正弦波、人工注入退化探针（如 `GenTex` 排序验证、`Dynamic4D` 合同冒烟、`RSI` 门禁逻辑测试）。**永远不得进入行业排行榜或宣称为真实模型基线**。
   - **`Tier-C` (`cpu_analytic_replay`)**：纯 CPU / `@aether//geo` 经典数学算法在真实资产或真权重（如 `cpu_gnm`、`VisualHull-SDF`）上的实测基线。
   - **`Tier-G` (`real_gpu_production`)**：真实 CUDA GPU 加载真实神经权重、真实物理渲染器（`fulgur`/`caelum-core`）与真实外部/实拍资产（`strict_neural_features=True`, `fallback_used=false`, `fvd_is_proxy=false`, `dino_is_proxy=false`, `lpips_vgg_is_proxy=false`, `gate_pass_rate > 0`）产出的唯一可参与行业排行的真基线。
2. **彻底终结“跨子系统拼接榜”与代理漏洞**：
   - 每个赛道独立排名，禁止将 ReconBench 网格分 + MotionBench 动捕分 + Wan 视频分拼成单一 `wan21_1_3b_l4_suite`；
   - `gate_pass_rate == 0` 或任意 `*_is_proxy == True` 严禁获评 `passed=True` 或 `winner`；
   - 废除 2 帧切片伪 FVD（真实 FVD 要求最小帧窗与多样本分布，单短视频统一采用 `temporal_warp_error` + `flicker_score` + `r3d18_feature_cosine`）。
3. **15 套割裂基准收敛为 5 大标准域套件（统一收口至 `synapse bench <suite> --json`）**：
   - `synapse bench video`（原 Synapse-Bench 4-Track 视频与逆渲染）；
   - `synapse bench recon`（统一 ReconBench-v1 + DomainRecon 含 `*_suite_ext_v1` + Couture + E2E-ReconRig）；
   - `synapse bench face`（统一 FaceTexBench-v2 + GenTex-Bench，退役 v1）；
   - `synapse bench motion`（统一 MotionBench-v1.1 + HY-Motion + Dynamic4D）；
   - `synapse bench quality`（统一 Jev-Eval-Bench + OmniMorph + RSI-Flywheel-Eval）。

---

### `DG-4`：纵深安全防御与单源合规防火墙 (`Defense-in-Depth Security & Single-SSOT License`)

1. **服务端策略绝对权威**：`allow_mock`、`strict_real_3d`、`commercial_only` 与允许执行的 Worker 白名单仅由进程启动参数/环境变量决定，**HTTP 请求体严禁降级或覆写**。
2. **零任意命令执行与严格路径/网络沙箱**：移除 HTTP 传入的 `forgekit_mcp_cmd`；`dervgen_serving` 启用可选/默认本地令牌鉴权与显式 Origin CORS 白名单；全仓 100% 出站请求强制走 `safe_urlopen`（带跨源重定向 `Authorization` 剥离）；全仓 `zlib.decompress` 强制最大解压字节上限；`VRAMBudgetManager` 接管全部 GPU 端点并绑定真实 `torch.cuda.memory_allocated` 探针。
3. **唯一 SPDX & 反蒸馏 SSOT (`synapse.models.spdx` + `synapse.models.profiles`)**：
   - 合并全仓 7 份漂移白名单与 2 份分裂模型目录；
   - 全部 13 个非商 Serving 适配器默认 `enforce_commercial_firewall=True`；
   - `prepare_lora_training_batch` 强透传元数据、`commercial_only=True` 下缺元数据即 Fail-Closed 退码 `10`；全仓训练/RL/打包/入库入口统一过审。

---

### `DG-5`：可执行跨仓契约对账 (`Executable Cross-Repo Contract Parity`)

不再依赖手工阅读文档或弱正则子串：建立自动化跨仓契约验证套件（`scripts/verify_cross_repo_contracts.py` + 加固 `tools/wire_guard.py`），在 `ubuntu24` 自动读取同级仓库真实源码并执行 5 项硬断言：
1. **`aether` 契约锁步**：`@aether//fgpp` 15 通道 + **`@aether//style 2.1.0`** 字段/默认值/范围精确匹配（消灭 `"tint" in "int"` 伪检）+ 全 9 份 `schemas/*.json` 对齐 Python 实输出；
2. **`foundary` 配方锁步**：核验 `foundary/internal/service/serving_recipes.go` 启动参数（`--service`、`--host`）、服务名集合与 `min_vram_gb` 同 `dervgen_serving` 100% 对齐；
3. **`render-farm` 调度锁步**：核验 `render-farm` `SynapseWorkerExecutor` / `ClosureType` / `DAGStageType` 与 `synapse` `JobBundleWorker` 注册表双向一致；
4. **`asset-vault` 嵌入锁步**：核验 `clip_embedding.py` 输出的 `model_name`（`clip-vit-base-patch32`、`dinov2-vitb14`）与 `asset-vault` SQL 查询字面量逐字节一致；
5. **`tecton` CommandIR 锁步**：核验 `hitl.py` 导出/导入双向转换与 `@dervgen/tecton-types` 字段兼容。

---

### `DG-6`：架构熵增预算与文档治理收敛 (`Complexity & Governance Budget`)

1. **模块拆分与公共基础收口**：
   - 将 ~12.5k LOC 动捕/运动学/HY-Motion 从 `synapse.recon` 拆为独立 Tier-2 包 `synapse.mocap`；
   - 建立 Tier-1 `synapse.io.glb`（合并 6 套 GLB 解析器）、`synapse.bridge.wire_codec`（合并 3 套带上限 `__ndarray__` 编解码与 `traceparent`）、`synapse.models.spdx`（合并 7 套白名单）。
2. **硬规模红线（由 CI 静态门禁守护）**：
   - 新增或实质性修改的 Python 文件严格 `<= 800 LOC`（`M95` 将现有 90 个超长文件 Top 20 优先拆解）；
   - `scripts/` 回归薄 CLI 包装层（单脚本目标 `<= 300 LOC`，将重型验证/Parity/数据集逻辑下沉入 `python/synapse/` 与 `python/dervgen_serving/`）；
   - `import_dag_guard.py` 同时覆盖 `python/synapse/` 与 `python/dervgen_serving/`，彻底锁死单向依赖。
3. **单一活规划与诚实文档台账**：
   - 全仓同时仅保留 **1 份主控活实施计划**（当前为 `PLAN-M92-M96`，承接未完成的 `M90-06`/`M91-02/03` GPU 窗口并归档所有已结项子计划）；
   - 全部 11 份 `SYN-RFC-*` 统一填写合法 OKF `rfc_status`（`Draft` / `Implementing` / `Implemented` / `Superseded`），严禁 `§9` 追踪表与页眉状态脱节。

---

## 3. 目标系统架构拓扑 (`Synapse v8.0 Target Topology`)

```mermaid
flowchart TB
    subgraph L4_L3["上游编排与消费仓 (Go / TS — 零反向穿透)"]
        RF["render-farm (Go)\nSynapseWorkerExecutor -> synapse worker run"]
        FD["foundary (Go)\nserving_recipes (--service) -> dervgen_serving"]
        AV["asset-vault (Go)\npgvector (clip-vit-base-patch32 / dinov2-vitb14)"]
        GS["grand-studio / asset-forge / forgekit\nCommandIR & Live MCP (无伪造指标)"]
    end

    subgraph L25_SYN["Layer 2.5: synapse v8.0 (严格 5-Tier DAG · 零常驻服务)"]
        T0["Tier 0: errors · telemetry · fgpp · render_core(Oracle) · bridge(safe_urlopen/wire_codec/aether/fulgur/caelum/tecton)"]
        T1["Tier 1: io(唯一GLB/OBJ) · models(profiles/spdx/decontam唯一SSOT) · style(@aether//style 2.1.0) · metrics(真神经缓存+无代理漏网)"]
        T2["Tier 2: recon(静态+多品类+FaceTex/GNM) · mocap(动捕/IK/HY-Motion独立包) · adapters(Wan/VACE/Cloud) · composite · inspect · physics · refine"]
        T3["Tier 3: bench(5大标准套件 · Tier-S/C/G分表) · training(对齐Flow-Matching+全入口许可) · rl(fp16+真解码Oracle) · rsi(真偏好对闭环) · morph(纯算法核)"]
        T4["Tier 4: pipeline(纯JSON可跑JobBundleWorker · 零NG-4直连) · cli(统一synapse / synapse-bench · 统一退出码)"]
        T0 --> T1 --> T2 --> T3 --> T4
    end

    subgraph L25_SRV["同仓独立包: dervgen_serving v1.0 (受控单卡推理侧车 · 单向依赖 synapse)"]
        SRV["Authenticated HTTP + 真实 VRAMBudgetManager\n实权重/隔离Worker适配器 + RFC 0128 嵌入\n(零业务编排 · 零请求覆写策略 · 零 RCE)"]
    end

    subgraph L0_L2["底层底座与物理渲染仓"]
        AE["@aether (0.17.6+)\nfgpp · style 2.1.0 · geo · metrics · color · animation"]
        ENG["fulgur (真 Track-B Vulkan FGPP)\ncaelum-core (Track-A PathTracing)"]
    end

    RF -->|"JobBundle"| T4
    FD -->|"--service"| SRV
    AV <-->|"精确 model_name"| SRV
    GS <-->|"JobBundle / MCP / CommandIR"| T4
    SRV -->|"单向依赖"| T2
    T0 --> AE
    T0 --> ENG
```

---

## 4. `v7.2.0` 现状 vs `v8.0.0` 目标量化北极星 KPI

| 北极星指标 | `v7.2.0` 审计实态 (`628dddc`) | `v8.0.0` 目标门禁 (`M96` 封板) | 归属目标 |
| :--- | :---: | :---: | :---: |
| P0 安全漏洞（RCE / 策略覆写 / Zip-Bomb / SSRF 绕过） | **8 处高危** | **`0`**（AST + 渗透自检门禁） | `DG-4` |
| 全仓 SPDX 白名单副本数 / 分片训练绕过数 | **7 份漂移 / 1 处全绕过** | **`1` 份唯一 SSOT / `0` 绕过** | `DG-4` |
| 跨仓 P0 契约断点数（`foundary`/`render-farm`/`asset-vault`/`aether//style`） | **4 大跨仓中断** | **`0`**（跨仓自动门禁全绿） | `DG-5` |
| R-GOV-03 自对比 / 硬编码伪造指标缺陷数 | **7 处核心假绿** | **`0`**（缺失即 `None` / Fail-Closed） | `DG-3` / `NG-6` |
| 四条 P0 黄金垂直切片（`VS-1..VS-4`）达 `L3` 数量 | **`0 / 4`**（3 条在 `L1–L2`，1 条在 `L0–L1`） | **`4 / 4` 全部实机签收 `L3`** | `DG-2` |
| 真实 `Wan 2.1` GPU `Synapse-Bench` 通过率 | **`0%` (`0/4`, `4.9 dB`)** | **真实 ControlNeXt 训权后 `>= 60%`（50 场景实测锚定）** | `DG-2` |
| 真实 `Tier-G` GPU 基线覆蓋（含 `M90-06`/`M91-02`/`M91-03`） | **`1/6`（仅烟测+1条T4）** | **`6/6` 真卡基线 + Serving Parity & CUDA VRAM LRU 归档** | `DG-3` |
| 评测入口套数 / `scripts/` 总行数 | **15 套割裂 / 29,262 LOC** | **`5` 大标准域 CLI 套件 / `< 6,000 LOC` 薄脚本** | `DG-3` / `DG-6` |
| 超长 Python 文件（`>800 LOC`）/ GLB 解析器副本数 | **66+ 文件（Top 3,269L） / 6 套** | **核心域 Top 20 全拆至 `<= 800 LOC` / `1` 套 `synapse.io.glb`** | `DG-6` |
| 活跃重叠计划数 / RFC-Design-Plan 状态矛盾数 | **9 份活计划 / 6 处自相矛盾** | **`1` 份主控活计划 / `0` 处状态矛盾** | `DG-6` |

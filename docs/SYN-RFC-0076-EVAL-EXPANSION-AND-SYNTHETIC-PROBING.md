---
type: RFC
rfc_id: "SYN-RFC-0076"
rfc_status: Implementing
title: "SYN-RFC-0076: 全链路评估能力扩展、Nano Banana 3 协同造数、可控缺陷注入与 4D/RSI 闭环评测规范 (EvalExpand-v1)"
description: "遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则与全作用域 5-Tier Import DAG 架构，吸收 REVIEW-PR469 全部 18 项源码审计决议，定义 Synapse EvalExpand-v1 评估扩展规范：以真根因探针补齐 Synapse-Bench 4 轨道 14/14 全指标覆盖（消除 0.642857 覆盖断层）、新增 3 个模块化 Tier-1 纯 NumPy 精细指标包与不污染基础档位的专域门禁、下沉 Tier-1 双空间 DecontamLock (dist < 6) 消除 bench↔training 循环、建设四大自动化与 Nano Banana 3 Web 协同评估数据工厂（含纯 stdlib PNG/假棋盘格检测与 ToS 反蒸馏拦截）、接入 GenTex-Bench / Couture S1→S6 E2E + HairGroom 曲线 / Dynamic4D-Bench / Jev NB3 人脸桥接 / RSI-Flywheel-Eval，并强制实施 G-EV01..08 与 NEG-EV01..05 / NEG-WEB01..05 防作弊与商业隔离红线。"
tags: [synapse, rfc, evaluation, benchmark, dataset, metrics, nano_banana_3, defect_synth, gentex_bench, dynamic_4d, rsi_flywheel, anticheat]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
author: "DervGen 评测架构与数字人算法组"
stale_after: "2028-12-09T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, foundary, all-overview]
sources:
  - resource: "DESIGN_EVAL_CAPABILITY_EXPANSION.md"
    title: "DESIGN-SYN-0076-EVALEXPAND: 全链路评估能力扩展详细工程设计"
  - resource: "REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md"
    title: "REVIEW-PR469: PR #469 深度拆解、源码核验与架构改进评审"
  - resource: "PLAN-EVAL-CAPABILITY-EXPANSION.md"
    title: "PLAN-EVAL-CAPABILITY-EXPANSION (v2.0): 4-Wave 13-PR 原子实施计划"
  - resource: "guide-nano-banana3-web-eval-data-and-plan.md"
    title: "Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
  - resource: "SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md"
    title: "SYN-RFC-0063: 质量保障、测试验证机制与行业横向评测基准规范"
---
# SYN-RFC-0076: 全链路评估能力扩展、Nano Banana 3 协同造数、可控缺陷注入与 4D/RSI 闭环评测规范 (`EvalExpand-v1`)

> **Namespace Alias**: `SYN-RFC-0076` (repo-local design RFC). Not to be confused with ecosystem-canonical `all-overview/rfcs/0076` (`0076-top-tier-go-open-source-practices-adoption.md`).

- **RFC 编号**: `SYN-RFC-0076`（仓内设计规范 · **`v1.1`**，已吸收 [REVIEW-PR469](archive/audits/REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md) 全部 18 项源码审计与架构改进）
- **标题**: 全链路评估能力扩展、Nano Banana 3 协同造数、可控缺陷注入与 4D/RSI 闭环评测规范 (`EvalExpand-v1`)
- **状态**: `Implementing (Pilot Sealed)`（已完成 Wave E1–E3 全部 12 张单仓原子 PR 与 Wave E4 Colab NVIDIA L4 实卡先导封板：`4track.v2` 达 `14/14` 覆盖且 `fvd_is_proxy=false`，`ubuntu24` 全门禁绿灯；剩余 `win-dev` 物理 GPU `fulgur`/`caelum-core` 跨渲染器抽样与全量 50 场景训练后 ControlNeXt 跑批待补）
- **创建日期**: `2026-12-09`
- **最后修订**: `2026-12-09 (v1.1 — 吸收 REVIEW-PR469 18 项评审决议，补齐 Layer-B 设计与 13-PR 原子计划)`
- **发起方**: DervGen 评测架构与数字人算法组
- **三层治理导航**:
  - **Layer B (详细工程设计)**: [DESIGN_EVAL_CAPABILITY_EXPANSION.md (`DESIGN-SYN-0076-EVALEXPAND`)](DESIGN_EVAL_CAPABILITY_EXPANSION.md)
  - **Layer C (可落地实施计划)**: [PLAN-EVAL-CAPABILITY-EXPANSION.md (`v2.0` · Waves `E1–E4` · 13 原子 PR)](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md)
  - **前序源码评审**: [REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md](archive/audits/REVIEW-PR469-EVAL-CAPABILITY-EXPANSION.md)
- **关联操作指南与前置规范**:
  - [Nano Banana 3 网页版评估数据制造手册 (`PR-NB01..04` / `NEG-WEB01..05`)](guide-nano-banana3-web-eval-data-and-plan.md)
  - [3D 建模全景流水线设计](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md) · [PLAN-M88-M91 (`v2.0`)](archive/plans/plan-pipeline-eval-and-dataset-closure.md)
  - [SYN-RFC-0063 (质量保障与 4 轨道横向评测)](SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md) · [SYN-RFC-0071 (`ReconBench-v1`)](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · [SYN-RFC-0072 (`FaceTexRecon-v1` / `FaceTexBench-v2`)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [SYN-RFC-0073 (`CoutureHeroSynth-v1`)](SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md) · [SYN-RFC-0074 (`HairGroomPack-v1`)](SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md) · [SYN-RFC-0075 (`HY-Motion1.0-Interop`)](SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md)
- **关联仓库**: `synapse`（唯一改动实现仓），只读协同消费 `aether`、`fulgur`、`caelum-core`、`foundary`、`all-overview`

---

## §1 摘要与生态定位

`synapse` 当前已建立 `Synapse-Bench`（50 场景）、`ReconBench-v1`（24 资产）、`FaceTexBench-v2`（28 例）、`MotionBench-v1.1`（22 片段）、`Couture-Bench`（7 品类）与 `Jev-Eval-Bench`（58 盲测样本）等评测框架，但经源码与基线实证核查仍存在四类结构性评测盲区：

1. **指标覆盖断层**：[4 轨道基线榜单](../data/baselines/synapse_bench_4track/leaderboard.json)（`4track.v2`）当前仅实测 `9/14` 项指标（`coverage_ratio = 0.642857`，`incomplete = true`），缺失 `uv_stretch`、`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct` 与 `depth_rmse_m`（实核真根因位于 [`run_4track_baseline.py`](../scripts/run_4track_baseline.py) 探针供给与默认 `strict_coverage=False`，而非 `_bench_bundle_metrics.py`）；同时缺少面向 **4K 生成式皮肤细节增强**、**高定光学折射色散** 与 **4D 动态耦合交互** 的 Tier-1 精细量化指标。
2. **数据真值与商用授权缺口**：[ReconBench 清单](../benchmarks/recon_bench/manifest_v1.json) `24/24` 缺 `orbit_video_sha256`；[MotionBench 清单](../benchmarks/motion_bench/manifest_v1.json) `22/22` 缺 `video_sha256` 且 `0/22` 商用（[`google_flow_prompts.yaml`](../benchmarks/motion_bench/google_flow_prompts.yaml) 中 `G01–G04` 探针待建侧清单）；[FaceTexBench-v2 清单](../benchmarks/face_tex_bench/manifest_v2.json) 中 `track_b_real_capture` `8/8` 均 `commercial_allowed = false` 且 `0/8` 填充实拍哈希；缺少成对可控缺陷标注集与 4K 贴图增强对照集。
3. **盲区端到端评测与基线空白**：`CoutureHeroSynth` 仅测导出 `.glb` 的 `G-CHS-01..06`，缺 S1→S6 全链端到端归因；`HairGroomPack` 在 [`orchestrator.py`](../python/synapse/recon/domains/orchestrator.py) 的 Serving 路由误退化为 `/v1/trellis` 网格端点且缺曲线反序列化；缺 4D 人体-服饰-表情-毛发联合耦合套件；缺对 **Nano Banana 3 / FLUX / ControlNet-UV** 等 4K 贴图增强方法的三路消融评测（`GenTex-Bench`）；缺 `Jev-Eval-Bench` 对人脸 PNG 困难负例的成对 `FaceJevCritic` 桥接；缺 `RSI` 飞轮闭环实测器与 `benchmarks/couture_bench/baseline_v1.json`、`benchmarks/jev_eval_bench/baseline_v1.json` 锚定基线。
4. **生成式评估样本的防作弊与 ToS 风险**：引入 **Nano Banana 3 Web** 与开源扩散模型扩增评估样本时，存在“同源 VLM 自评作弊”、“假透明棋盘格混入”、“AI 合成图冒充真实相机拍摄 Track B”、“3D/2D `SimHash64` 哈希空间混比导致撞库失灵”以及“Web 平台产出违规回流训练集触发 ToS 反蒸馏风险”五重风险。

**`SYN-RFC-0076` (`EvalExpand-v1`)** 确立统一架构：在不突破 `GOVERNANCE.md §10` Tier Q1 单仓隔离红线与全作用域 `5-Tier Import DAG` 的前提下，通过 **4-Track 真根因探针补齐 + 3 个模块化 Tier-1 指标包 + Tier-1 双空间 `DecontamLock` + 不可变基线侧清单数据工厂 + 四套盲区端到端评测器 + 机械化防作弊/ToS 防火墙 (`G-EV01..08` / `NEG-EV01..05` / `NEG-WEB01..05`)**，将 `synapse` 评测体系升级为可自给自足、不可自证作弊、零回归破坏的全链路真值评测平台。

### §1.1 关联仓库就绪状态矩阵 (`GOVERNANCE.md §8`)

> [!IMPORTANT]
> 本 RFC 严格遵守 `all-overview/rfcs/GOVERNANCE.md §10` **Tier Q1 单仓隔离准则**：全部代码与脚本交付均收敛在 **`synapse`** 仓库内完成，不向 `aether` / `fulgur` / `caelum-core` / `foundary` 合入未验证 Schema 或跨仓枚举；其余仓库仅以现有已发布接口或离屏渲染命令参与跨渲染器与原生几何算子调用。

| 仓库 | 存在 | 代码成熟度 | 无头模式 | 在本 RFC 中的角色与就绪评估 |
| :--- | :---: | :---: | :---: | :--- |
| **`synapse`** | ✅ | 🟢 生产级 | ✅ | **唯一改动与交付仓**：承载全量 Tier-1 指标与 `decontam` 契约、Tier-3 数据工厂与评测器、CLI/脚本、`.gitignore`、`justfile` 与真基线 JSON |
| **`aether`** | ✅ | 🟢 生产级 | ✅ | **只读消费**：通过 `synapse.bridge.aether_bridge` 复用现有 `@aether//geo` 流形/拓扑与 `@aether//metrics`（`FLIP`/PSNR）门禁，零改动 |
| **`fulgur`** | ✅ | 🟢 生产级 | ✅ | **只读消费**：通过现有无头渲染协议与 `fulgur_bridge` 作为实时光栅 Track B 重渲基准与跨渲染器对照端，零改动 |
| **`caelum-core`** | ✅ | 🟢 生产级 | ✅ | **只读消费**：通过现有离线路径追踪接口作为 Track A（含 Random-Walk SSS 与折射色散）物理真值重渲与双渲染器交叉校验端，零改动 |
| **`foundary`** | ✅ | 🟢 生产级 | ✅ | **只读消费**：通过现有 HTTP 推理与 `ProviderRouter` 接口在 Colab/Foundary GPU 窗口提供受控多模型推理，零改动 |
| **`all-overview`** | ✅ | 🟢 生产级 | — | **治理参照**：遵循 `GOVERNANCE.md`、`00-global-core` 与 `okf-knowledge-format`，Tier Q1 期间零跨仓扩散 |

### §1.2 与现行计划的正交分工边界

- **与 `PLAN-M88-M91`（`PR-M90-06`, `PR-M91-02/03`）正交**：`M88–M91` 聚焦既有主干接线、已有 6 大基准在 Colab GPU 上的实卡固化及 Serving Parity 压测；本 RFC 聚焦**新增指标覆盖修复、自动化缺陷/合成数据工厂、Nano Banana 3 Web 数据入库契约与 4 套新型盲区评测器**，并在 Wave E4（`PR-EV10`）与 `M90-06` 顺次衔接 Colab GPU 实卡窗口。所有扩展样本遵循**不可变原有清单 + 增量侧清单**策略，确保既有 `M89`/`M90`/`TD04` 单测零回归。
- **与 `SYN-RFC-0075` (`HY-Motion 1.0`, 已 `Implemented`) 协同**：`Dynamic4D-Bench` 与 4-Track 合成运动学探针直接复用已合入的 `HY-Motion 1.0` `o6dp` 动作与 `GNM-v3` 单权融合 GLB 产物；`HY-Motion` 衍生产物继续无条件受 `NEG-HM01` 地域/MAU/反蒸馏红线约束。
- **与 [Nano Banana 3 Web 评估数据制造手册](guide-nano-banana3-web-eval-data-and-plan.md) 统一收口**：操作手册中的 `PR-NB01 ~ PR-NB04` 与本 RFC 的 `PR-EV01 ~ PR-EV10`（13 张原子 PR）建立精确 1:1 映射（见 §6.1），且已清除 `couture/e2e_eval.py` 与 `training_allowed` 两处历史冲突。

---

## §2 目标与非目标 (`Goals & Non-Goals`)

### §2.1 核心目标 (`Goals`)
1. **4 轨道 100% 指标覆盖**：补齐 `uv_stretch`、`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct` 与 `depth_rmse_m` 在 `run_4track_baseline.py` 与 4-Track 逆渲染/探针链路中的实算输出（保持 `_bench_bundle_eval.py <= 550 LOC`），使 `leaderboard.json` 达到 `coverage_ratio == 1.0`（`14/14`）、`missing_metrics == []` 且默认开启 `strict_coverage=True`。
2. **Tier-1 跨模态精细指标扩充**：在不引入重型依赖、不污染基础 4 档必填键的前提下，拆分为 3 个模块化纯 NumPy 文件补齐 10 项指标，并登记至 [`metrics/profiles.py`](../python/synapse/metrics/profiles.py) `_METRIC_DIRECTIONS` 与独立专域阈值表。
3. **双空间 `SimHash64` 与四大自动化/Web 协同数据工厂**：将 `DecontamLock` 下沉至 Tier-1 `synapse.models.decontam`（支持 `geometry_3d` 与 `image_perceptual_2d` 隔离比对、统一 `dist < 6` 拦截），构建 `defect_synth`（复用 `recon/geometry/defects.py`）、双渲染器重渲视频补齐器、`GNM-v3`（`Apache-2.0`）24 例全商用人脸侧清单 `Track A-Plus`，以及 **API 生成式压力集 + Nano Banana 3 Web 纯 stdlib PNG/假 Alpha 棋盘格入库体检器**（补齐 `.gitignore` 与 `training_allowed=False` ToS 反蒸馏拦截）。
4. **四大盲区端到端评测器与缺失基线固化**：落地 `GenTex-Bench`（独立 `gen_tex_bench.py` + `R6a/R6b/R6c` 三路消融）、`Couture S1→S6 E2E` + `HairGroom` 神经曲线协议修复、`Dynamic4D-Bench`、`Jev-Eval-Bench` 成对人脸 NB3 桥接与 `RSI-Flywheel-Eval`，并固化全套非 Mock 真实基线 JSON。
5. **不可绕过防作弊红线**：全面强制 `G-EV01..08`、`NEG-EV01..05` 与 `NEG-WEB01..05`，机械化执行 `MODEL_FAMILY_MAP` 跨族评委阻断、双空间 `SimHash64` 查重与 ToS 训练防火墙。

### §2.2 非目标 (`Non-Goals`)
- **严禁突破 Tier Q1 跨仓红线**：本 RFC 不修改 `aether`、`fulgur`、`caelum-core`、`foundary` 的源码、Bazel 接口或跨仓 protobuf/header 契约。
- **严禁违反 `pyproject.toml` 轻量化红线 (`R-PY-01`)**：`synapse` 核心包保持 `[numpy, pydantic]`，所有新增评测器与 PNG 校验器在纯 CPU `ubuntu24` 环境下通过 `fast` 确定性夹具可在 `< 30s` 内全绿运行。
- **严禁在 Git 仓提交大体积二进制图像/视频数据集**：`PR-EV06A` 立即将 `data/benchmarks_staging/` 与 `outputs/` 纳入 [`.gitignore`](../.gitignore)；Web 下载的 2K/4K PNG 与渲染 `.mp4` 校验后归档至 Google Drive / Tier-Mirror，Git 内仅保留轻量化 JSON 清单、SHA-256、SimHash64 锁与 `< 15 MiB` 测试夹具。

---

## §3 系统架构与全作用域 5-Tier Import DAG 拓扑

### §3.1 总体数据流与验证闭环

```mermaid
flowchart TB
    subgraph FACTORIES["1. 四大评估数据供给层 (Data Factories + Side-Manifests)"]
        F_DEF["defect_synth (可控缺陷工厂)\n复用 recon/geometry/defects.py + 3档单调退化"]
        F_REN["双渲染器重渲补全\nReconBench 24x60f / Domain扩展 / Motion商用侧清单"]
        F_GNM["GNM-v3 Track A-Plus (独立侧清单)\n24例 Apache-2.0 Fitzpatrick I-VI + Holdout>=20deg"]
        F_GEN["混合生成压力源\nWan4_open/FLUX API + NB3 Web 纯stdlib PNG/真Alpha入库"]
    end

    subgraph GUARD["2. Tier-1 双空间防污染与 ToS 防火墙 (models/decontam.py + _license_guard.py)"]
        ING["1. PNG魔数 & 零误报假Alpha棋盘格检测 (NEG-WEB03)\n2. 双空间 SimHash64 dist < 6 查重 (geometry_3d | image_perceptual_2d)\n3. training_allowed=False 反蒸馏 & Track B 隔离 (NEG-EV03/WEB01)\n4. MODEL_FAMILY_MAP 跨族评委 & 双渲染器物理锚定 (NEG-EV01)"]
    end

    subgraph METRICS["3. Tier-1 指标与专域阈值 (synapse.metrics)"]
        M_4T["4-Track 14/14 探针补齐\n(run_4track_baseline + _four_track_probes -> coverage=1.0)"]
        M_NEW["3个模块化纯NumPy文件 (10项精细指标)\nface_detail_4k / couture_optics / dynamic_4d (专域阈值隔离)"]
    end

    subgraph EVALS["4. Tier-3 盲区端到端评测套件 (synapse.bench / scripts)"]
        E_GEN["GenTex-Bench (gen_tex_bench.py R6a/b/c)\n+ Jev NB3 成对 FaceJevCritic 桥接"]
        E_COU["Couture S1->S6 E2E (couture_e2e_bench.py)\n+ HairGroom 神经曲线协议与商用隔离"]
        E_4D["Dynamic4D-Bench (dynamic_4d_bench.py)\nHY-Motion + 服饰 + GNM皱纹 + 毛发双渲染器一致度"]
        E_RSI["RSI-Flywheel-Eval (scripts/run_rsi_flywheel_eval.py)\ndefect_synth -> L1 -> Flow-GRPO -> promotion_gate"]
    end

    F_DEF & F_REN & F_GNM & F_GEN --> ING --> METRICS --> EVALS
```

### §3.2 全作用域 5-Tier Import DAG 合规落位表（防越层与防环铁律 · `RV-469-02`）

严格遵守 [`tools/import_dag_guard.py:608-610`](../tools/import_dag_guard.py#L608-L610) 的**全作用域（模块顶层 + 函数内懒导入）**强制门禁：`tier[src] >= tier[dst]` 且 Tarjan SCC 全为单节点。鉴于主干已存在 `training → bench` 与 `rsi → bench` 边，**`synapse.bench` 严禁以任何方式导入 `synapse.training` / `synapse.rsi` / `synapse.rl` / `synapse.morph`**；共享防污染与跨族评委契约统一下沉至 Tier 1 `synapse.models.decontam`。

| 层级 | 包域 (`synapse.<pkg>`) | 本 RFC 新增 / 扩展模块（未建文件以反引号标示） | 全作用域 DAG 约束说明 |
| :---: | :--- | :--- | :--- |
| **Tier 0** | `errors`, `render_core`, `fgpp`, `bridge` | 复用现有 `ContractValidationError(10)`、`AssetNotFoundError(20)`、`BackendUnavailableError(30)`、`QualityGateError(40)`、`RewardHackingError(60)`、`aether_bridge` | 零新增 Tier 0 文件；严禁导入 Tier 1–4 |
| **Tier 1** | `metrics`, `models`, `orchestration`, `style` | 新增 `python/synapse/models/decontam.py`（双空间 `DecontamLock` + `MODEL_FAMILY_MAP`）；新增 `python/synapse/metrics/face_detail_4k.py`、`python/synapse/metrics/couture_optics.py`、`python/synapse/metrics/dynamic_4d.py`；薄扩展 [face_texture.py](../python/synapse/metrics/face_texture.py)、[motion_fidelity.py](../python/synapse/metrics/motion_fidelity.py)、[metrics/profiles.py](../python/synapse/metrics/profiles.py) | **纯 NumPy / stdlib**；全作用域零 `torch` / `scipy` / `recon` / `couture` / `bench` / `training` 导入 |
| **Tier 2** | `couture`, `recon`, `inspect`, `adapters`, `physics` | 扩展 [couture/bench.py](../python/synapse/couture/bench.py) 复用 Tier-1 `couture_optics`；修复 [recon/domains/orchestrator.py](../python/synapse/recon/domains/orchestrator.py) 发丝曲线协议；只读复用 [recon/geometry/defects.py](../python/synapse/recon/geometry/defects.py) 与 [inspect/face_jev_critic.py](../python/synapse/inspect/face_jev_critic.py) | 仅可导入 Tier 0–2；**全作用域严禁导入 `synapse.bench` (Tier 3)** |
| **Tier 3** | `bench`, `rsi`, `training`, `rl`, `morph` | 新增 `bench/_four_track_probes.py`、`bench/defect_synth.py`、`bench/web_data_ingest.py`、`bench/couture_e2e_bench.py`、`bench/gen_tex_bench.py`、`bench/dynamic_4d_bench.py`；扩展 [jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py)、[domain_recon_bench.py](../python/synapse/bench/domain_recon_bench.py)、[quad_corpus_ingestor.py](../python/synapse/training/quad_corpus_ingestor.py)（薄再导出 Tier-1 `DecontamLock`）、[_license_guard.py](../python/synapse/models/spdx.py)（拦截 `ai_generated_web`） | **`bench` 严禁导入 `training`/`rsi`/`rl`/`morph`**（避 `training→bench` & `rsi→bench` 环）；`RSI` 闭环编排统一置于顶层 `scripts/run_rsi_flywheel_eval.py` |
| **Tier 4 & Scripts** | `pipeline`, `cli`, `scripts/` | 扩展 [run_4track_baseline.py](../scripts/run_4track_baseline.py)、[verify_decontam_lock.py](../scripts/verify_decontam_lock.py)、[build_recon_bench_dataset.py](../scripts/build_recon_bench_dataset.py)、[build_motion_bench_dataset.py](../scripts/build_motion_bench_dataset.py)、[build_face_tex_bench_dataset.py](../scripts/build_face_tex_bench_dataset.py)；新增 6 个 `--json` CLI 评测/入库脚本 | 保持 [`_bench_bundle_eval.py`](../python/synapse/pipeline/_bench_bundle_eval.py) `<= 550 LOC` 与 [`bench_runner.py`](../python/synapse/pipeline/bench_runner.py) `<= 700 LOC` |

---

## §4 核心技术规约

> **详细规约已下沉**: §4（核心技术规约与接口协议） 完整参数矩阵与细表已无损迁至 [SYN-RFC-0076-TECHNICAL-SPEC-AND-MATRIX.md](SYN-RFC-0076-TECHNICAL-SPEC-AND-MATRIX.md)，以保持本 RFC 主文档 `<= 30 KB`。

## §5 量化门禁与防作弊合规红线 (`G-EV01..08` & `NEG-EV01..05` / `NEG-WEB01..05`)

### §5.1 正向验收门禁摘要（细项见 [DESIGN §7](DESIGN_EVAL_CAPABILITY_EXPANSION.md#7-量化验收门禁矩阵-g-ev01--g-ev08)）

- **`G-EV01`**：4-Track `14/14` 全覆盖（`coverage_ratio == 1.0`, `missing_metrics == []`）；
- **`G-EV02`**：10 项 Tier-1 纯 NumPy 指标单调退化全绿、专域阈值不污染基础档位、`test_profiles_doc_sync.py` 全绿；
- **`G-EV03`**：`defect_synth` 同种子复现、4 域 × 3 档严格单调且写入 `"defect-synth-v1"` 锁域；
- **`G-EV04`**：NB3 纯 stdlib PNG/假棋盘格（纯色棚底 0 误报）/2D `SimHash64` (`dist < 6`) / `.gitignore` / ToS 反蒸馏全绿；
- **`G-EV05`**：Recon 24×60f 视频、Motion 商用侧清单、GNM-v3 Track A-Plus 24 例商用（`Holdout >= 20°`）与 `G01–G04` 探针侧清单校验全绿，零破坏既有 `M89` 单测；
- **`G-EV06`**：`Couture S1→S6` + `HairGroom`、`GenTex-Bench` + `Jev` 人脸配对桥接、`Dynamic4D-Bench`、`RSI-Flywheel-Eval` 均可在 `ubuntu24` CPU `fast` 模式 `< 30s` 全绿；
- **`G-EV07`**：`just py-lint`、`mypy --strict`、`import_dag_guard.py --check`（0 越层/0 环）、`wire_guard.py --check`、`check_doc_links.py`、`test_td04_module_splits.py`、`test_commercial_firewall_e2e.py` 全绿；
- **`G-EV08`**：`PR-EV10` 真卡基线 JSON 封板且 Colab 核验 `Active assignments: 0`。

### §5.2 负向防作弊与合规隔离红线 (`NEG-EV01 ~ NEG-EV05` & `NEG-WEB01..05`)

| 红线 ID | 映射 Web 红线 | 强制约束与机械检查点 | 确定性退出码 |
|---|---|---| :---: |
| **`NEG-EV01`** | `NEG-WEB02` | **严禁同源模型自评作弊**：通过 Tier-1 `MODEL_FAMILY_MAP` + `assert_no_same_family_judge()` 机械拦截同族生图/VLM 自评（如 `nano_banana_3_web` vs `gemini-*`、`wan*` vs `qwen*-vl`）；生成样本必须经 `Holdout-CV >= 15°`、`Sim(3)` 几何 GT、跨光源 `light_flip_albedo_delta_e00`、`@aether//geo` 或 `fulgur` vs `caelum-core` 双渲染器物理重渲染验证 | **`40`** (`QualityGateError`) |
| **`NEG-EV02`** | — | **严格全覆盖门禁**：未显式传入 `--allow-partial` 时，4 轨道或域评测缺失任意必填指标立即判失败，禁止分母缩小假通过 | **`40`** (`QualityGateError`) |
| **`NEG-EV03`** | `NEG-WEB01` | **商用、实拍与 ToS 物理隔离**：非商用 Track B、`HY-Motion`、`hairstep_strand_v1` 或 Web 平台产出（`ai_generated_web` / `nano_banana_3_web`，强制 `training_allowed=False`）严禁冒充真实相机拍摄写入 `Track B`，亦严禁混入任何 LoRA/DPO/GRPO/Jev 训练集（`_license_guard.py` 拦截） | **`10`** (`ContractValidationError`) |
| **`NEG-EV04`** | `NEG-WEB04` | **双空间 `SimHash64` 防污染全局锁**：按 `hash_space ∈ {"geometry_3d", "image_perceptual_2d"}` 同空间比对 [`decontam_simhash.lock.json`](../data/manifests/decontam_simhash.lock.json)，统一锁定 **`dist < 6`**（即要求 `>= 6` 位分离，与 `NEG-105-06`/`NEG-106-03` 一致）；撞库泄露触发防作弊退码 `60`，格式/校验违规退码 `10` | **`60`** (`RewardHackingError`) / **`10`** (格式错) |
| **`NEG-EV05`** | `NEG-WEB03/05` | **真假分区与无损格式溯源不可越界**：榜单与 `baseline_*.json` 强制标注 `is_synthetic_probe` / `is_synthetic_web` / `is_mock` / `source_provenance` / `generator_model` / `hardware` / `git_sha`；Web 入库强制纯 stdlib 无损 PNG 魔数、分辨率门槛与零误报真 Alpha 校验 | **`10`** (`ContractValidationError`) / **`20`** (缺文件/哈希错) |

---

## §6 分阶段实施路线图与 `PR-NB` / `PR-EV` 对齐表

完整原子拆解、依赖拓扑图、锁步单测清单、逐 PR `ubuntu24` 命令与 Done Definition 见 **[PLAN-EVAL-CAPABILITY-EXPANSION.md (`v2.0`)](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md)**（**4 个 Wave · 13 张单仓原子 PR · 每张 `300–520` 行**）。

### §6.1 与 `guide-nano-banana3-web-eval-data-and-plan.md` (`PR-NB01..04`) 映射关系

| 原指南编号 | 对应 `EvalExpand-v1 v2.0` 原子 PR | 统一收敛说明 |
|---|---|---|
| **`PR-NB01`** | **`PR-EV06A`** (`Wave E1`) | `.gitignore` 补丁 + `web_data_ingest.py` + `ingest_web_eval_assets.py`（纯 stdlib PNG/真 Alpha/零误报棋盘格/`image_perceptual_2d` `SimHash64`/ToS `training_allowed=False`）独立首波落地 |
| **`PR-NB02`** | **`PR-EV01` + `PR-EV02`** (`Wave E1`) | 4 轨道 `14/14` 真根因探针补齐 + 3 个模块化 Tier-1 文件（10 项精细指标 + 专域阈值表） |
| **`PR-NB03`** | **`PR-EV07` + `PR-EV08A` + `PR-EV08B`** (`Wave E3`) | Tier-3 `Couture S1→S6 E2E` + `HairGroom` 曲线、`GenTex-Bench` (`R6a/b/c`) + `Jev` NB3 成对人脸桥接、`Dynamic4D-Bench` |
| **`PR-NB04`** | **`PR-EV09` + `PR-EV10`** (`Wave E3/E4`) | `RSI-Flywheel-Eval` + `MODEL_FAMILY_MAP` / `NEG-EV01..05` + `justfile` 统一扩展 + 多机实卡真实基线 JSON 固化 |

---

## §7 替代方案对比 (`Alternatives Considered`)

| 替代方案 | 优点 | 否决原因 |
|---|---|---|
| **方案 A：仅保留 `PR-NB01..04` 独立文档，不整合为 `SYN-RFC-0076`** | 文档改动最小 | 与 `EvalExpand` 在 4-Track、`face_detail_4k`、`GenTex-Bench`、`Couture E2E` 高度重叠，分头推进导致路径冲突（如旧 `couture/e2e_eval.py` 违背 DAG） |
| **方案 B：直接修改原 `manifest_v1/v2` 与 `TRACK_B_VIDEO`，并将 `DecontamLock` 留在 `synapse.training`** | 表面改动文件略少 | 实核直接击毁 `10+` 处既有 `M89`/`M90`/`FaceTex` 锁步单测、击穿 `evaluate_bundle(strict_coverage=True)` 并在 `import_dag_guard.py` 触发 `bench ↔ training` 致命 SCC 环 |
| **方案 C（采用）：单仓 Tier Q1 + Tier-1 `decontam` 下沉 + 不可变主清单侧清单扩展 (`EvalExpand-v1 v1.1`)** | 100% 遵循全作用域 `5-Tier DAG` 与 `GOVERNANCE.md §10`；零回归破坏既有锁步测试；CPU `fast < 30s`、GPU 实卡可复现、Web 与自动工厂统一防作弊与 ToS 合规 | —（**选定方案**） |

---

## §8 开放决策点 (`Open Questions / Decisions`)

1. **`OQ-EV-01`（`Batch 1` 人工 Web 样本接入时机）**：Wave E1–E3 全部纯代码与合成夹具可在 `ubuntu24` 无外部样本下率先合入并跑通 `fast` 门禁；真实 `batch_nb3_pilot_v1`（12–16 张 Nano Banana 3 PNG）在 `PR-EV06A` 合入后即可通过 `ingest_web_eval_assets.py` 注入 `PR-EV10` 固化真实基线。
2. **`OQ-EV-02`（`PR-EV10` 与 `M90-06` Colab GPU 窗口协同）**：优先复用同一批 Colab L4/A100 窗口依次完成 `M90-06` 与 `PR-EV10` 基线跑批，严格在 `try...finally` 内清理并核验 `Active assignments: 0`。
3. **`OQ-EV-03`（`HairGroomPack` 外部神经权重许可边界）**：商用默认轨使用 Apache-2.0 方向场引导曲线合成 + `hair_cards`；研究轨启用 `hairstep_strand_v1` 时必须显式设 `commercial_only=False` 且输出基线标 `commercial_allowed = false`、`training_allowed = false`。

---

## §9 实施追踪矩阵 (`Tracking Matrix · 13 Atomic PRs`)

> **详细规约已下沉**: §9（13 张原子 PR 实施追踪矩阵） 完整参数矩阵与细表已无损迁至 [SYN-RFC-0076-TECHNICAL-SPEC-AND-MATRIX.md](SYN-RFC-0076-TECHNICAL-SPEC-AND-MATRIX.md)，以保持本 RFC 主文档 `<= 30 KB`。


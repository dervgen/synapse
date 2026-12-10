---
type: RFC
rfc_id: "SYN-RFC-0076"
rfc_status: Implemented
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
- **状态**: `Pilot Sealed`（已完成 Wave E1–E3 全部 12 张单仓原子 PR 与 Wave E4 Colab NVIDIA L4 实卡先导封板：`4track.v2` 达 `14/14` 覆盖且 `fvd_is_proxy=false`，`ubuntu24` 全门禁绿灯；剩余 `win-dev` 物理 GPU `fulgur`/`caelum-core` 跨渲染器抽样与全量 50 场景训练后 ControlNeXt 跑批待补）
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
| **Tier 3** | `bench`, `rsi`, `training`, `rl`, `morph` | 新增 `bench/_four_track_probes.py`、`bench/defect_synth.py`、`bench/web_data_ingest.py`、`bench/couture_e2e_bench.py`、`bench/gen_tex_bench.py`、`bench/dynamic_4d_bench.py`；扩展 [jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py)、[domain_recon_bench.py](../python/synapse/bench/domain_recon_bench.py)、[quad_corpus_ingestor.py](../python/synapse/training/quad_corpus_ingestor.py)（薄再导出 Tier-1 `DecontamLock`）、[_license_guard.py](../python/synapse/training/_license_guard.py)（拦截 `ai_generated_web`） | **`bench` 严禁导入 `training`/`rsi`/`rl`/`morph`**（避 `training→bench` & `rsi→bench` 环）；`RSI` 闭环编排统一置于顶层 `scripts/run_rsi_flywheel_eval.py` |
| **Tier 4 & Scripts** | `pipeline`, `cli`, `scripts/` | 扩展 [run_4track_baseline.py](../scripts/run_4track_baseline.py)、[verify_decontam_lock.py](../scripts/verify_decontam_lock.py)、[build_recon_bench_dataset.py](../scripts/build_recon_bench_dataset.py)、[build_motion_bench_dataset.py](../scripts/build_motion_bench_dataset.py)、[build_face_tex_bench_dataset.py](../scripts/build_face_tex_bench_dataset.py)；新增 6 个 `--json` CLI 评测/入库脚本 | 保持 [`_bench_bundle_eval.py`](../python/synapse/pipeline/_bench_bundle_eval.py) `<= 550 LOC` 与 [`bench_runner.py`](../python/synapse/pipeline/bench_runner.py) `<= 700 LOC` |

---

## §4 核心技术规约

> 全部数据结构、精确数学公式、纯 stdlib PNG/棋盘格算法、侧清单路径与防作弊代码契约详见 Layer-B **[DESIGN_EVAL_CAPABILITY_EXPANSION.md](DESIGN_EVAL_CAPABILITY_EXPANSION.md)**。

### §4.1 `Synapse-Bench` 4 轨道 `14/14` 全指标修复 (`PR-EV01`)

1. **真根因修复**：保留已完备实现全部 5 项的 [`_bench_bundle_metrics.py`](../python/synapse/pipeline/_bench_bundle_metrics.py) 与 `_bench_bundle_eval.py`（`<= 550 LOC`）；通过新增 `python/synapse/bench/_four_track_probes.py` 在 [`run_4track_baseline.py`](../scripts/run_4track_baseline.py) 中补齐 Track-1 `uv_stretch`、Track-2/3 运动学与体积稳定性（`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct`）及 Track-4 `depth_rmse_m`（Mock 参照显式标 `probe_mode="synthetic_self_probe"` / `"monocular_photometric_probe"` 且注入真实退化扰动，严禁抄写 GT；真实模型走逆渲染/深度/动捕反演通道）。
2. **默认严格全覆盖 (`NEG-EV02`)**：[`run_4track_baseline.py`](../scripts/run_4track_baseline.py) 默认开启 `--strict-coverage`（透传 `compare_runs(..., strict_coverage=True)`），缺失任意 14 项之一立即以 `QualityGateError (ExitCode 40)` 失败；仅在显式传入 `--allow-partial` 时允许输出不完整榜单。

### §4.2 Tier-1 跨模态精细评测指标包（10 项新增指标 · `PR-EV02`）

按领域拆分为 `metrics/face_detail_4k.py`（4 项）、`metrics/couture_optics.py`（2 项）、`metrics/dynamic_4d.py`（4 项），纯 NumPy 零重依赖实现，登记方向至 [`metrics/profiles.py`](../python/synapse/metrics/profiles.py) `_METRIC_DIRECTIONS`，并在独立专域字典 `FACE_GEN_4K_THRESHOLDS` / `COUTURE_OPTICS_THRESHOLDS` / `DYNAMIC_4D_THRESHOLDS` 固化门禁（**不污染基础 `TRACK_B_VIDEO` / `TRACK_A_ASSET` / `RSI_PROMOTION` 必填键集合**，确保 `evaluate_bundle(strict_coverage=True)` 与 [`test_profiles_doc_sync.py`](../tests/test_profiles_doc_sync.py) 100% 绿灯）：

| 分组（独立 Tier-1 模块） | 指标 ID | 方向 | 专域默认阈值 | 核心物理/数学语义（详式见 [DESIGN §3](DESIGN_EVAL_CAPABILITY_EXPANSION.md#3-tier-1-十项精细评测指标数学规约与专域门禁-pr-ev02)） |
|---|---|---:|---|---|
| **人脸 4K 细节 (`face_detail_4k.py`)** | `identity_drift_core_vs_blind` | $\downarrow$ | `<= 0.15` | 五官核心区与盲区 Sobel 梯度余弦失配 + 归一化 $\Delta E_{00}$ 复合漂移，专防生图“换脸” |
| **人脸 4K 细节 (`face_detail_4k.py`)** | `hf_micro_detail_snr` | $\uparrow$ | `>= 6.0 dB` | 2D Hann-FFT 皮肤毛孔带通 $[4, 24]\text{ cyc/cm}$ 相对高频噪声底信噪比（dB） |
| **人脸 4K 细节 (`face_detail_4k.py`)** | `albedo_hf_leak_ratio` | $\downarrow$ | `<= 0.20` | 高频残差注入后 Albedo 与 Micro-Normal 高通能量增量比，拦截“毛孔阴影误烤进漫反射” |
| **人脸 4K 细节 (`face_detail_4k.py`)** | `uv_seam_sss_chromatic_err` | $\downarrow$ | `<= 2.5` | 皮肤三通道高斯 SSS 卷积核下跨 UV 接缝 4px 环带 $\Delta E_{00}$ P95 误差 |
| **高定光学 (`couture_optics.py`)** | `transmission_dispersion_energy_err` | $\downarrow$ | `<= 0.18` | Fresnel 反射+透射总通量与 R-B 通道色散梯度偏差（拦截“水晶/欧根纱烤成恒灰漫反射”） |
| **高定光学 (`couture_optics.py`)** | `anisotropy_direction_consistency` | $\uparrow$ | `>= 0.85` | 双倍角复数场 $(\cos 2\theta, \sin 2\theta)$ 4 邻域方向连续性均值 $\in [0, 1]$ |
| **4D 动态耦合 (`dynamic_4d.py`)** | `dynamic_cloth_penetration_mm` | $\downarrow$ | `<= 2.0 mm` | 开放壳服饰网格穿入人体代理 SDF 深度 `P95`（mm） |
| **4D 动态耦合 (`dynamic_4d.py`)** | `hair_temporal_flicker_score` | $\downarrow$ | `<= 0.06` | 发丝/发片区域二阶时间差分相对一阶运动的归一化闪烁能量 |
| **4D 动态耦合 (`dynamic_4d.py`)** | `multi_subject_clearance_err_mm` | $\downarrow$ | `<= 5.0 mm` | 多主体或手部-道具交互最小净空与期望接触距离平均误差（mm） |
| **4D 动态耦合 (`dynamic_4d.py`)** | `viseme_jaw_consistency` | $\uparrow$ | `>= 0.75` | `15-Viseme` 开口音素激活轨与下颌角/唇裂距时序 Pearson 相关系数 |

### §4.3 四大自动化与 Web 协同评估数据工厂（不可变主清单 + 增量侧清单）

1. **可控缺陷注入数据工厂 (`synapse.bench.defect_synth` · `PR-EV03`)**：
   - 复用 Tier-2 [`recon/geometry/defects.py`](../python/synapse/recon/geometry/defects.py) 自动标注 `DefectAnnotation3D`，覆盖 4 大缺陷域 × 3 档严格单调严重度（`mild < medium < severe`）；
   - 记录 `parent_task_id` 并登记至独立锁域 `"defect-synth-v1"`（不自杀父 GT，但反向拦截任何训练集与缺陷副本碰撞 `dist < 6`）。
2. **双渲染器重渲视频与商用侧清单补齐 (`PR-EV04A` & `PR-EV04B`)**：
   - `PR-EV04A`：补全 `ReconBench` `24/24` `60f` 环绕视频并回填 [`benchmarks/recon_bench/manifest_v1.json`](../benchmarks/recon_bench/manifest_v1.json) `orbit_video_sha256`；在 `benchmarks/recon_bench/domains/*_suite_ext_v1.json` 扩充四品类商用夹具（保持原 `8` 资产 `*_suite_v1.json` 兼容）；
   - `PR-EV04B`：新增 `CC0`/`Apache-2.0` 全商用 `MotionBench` 侧清单 `benchmarks/motion_bench/manifest_commercial_v1.json` 并补齐 `video_sha256`（保持原 22 片段 `manifest_v1.json` 与 `test_m89_01` 兼容）。
3. **`GNM-v3` (`Apache-2.0`) 全商用人脸扩增工厂 (`Track A-Plus` · `PR-EV05`)**：
   - 基于 `Apache-2.0` `Google GNM-v3` 与 `CC0` `MPFB2` 由 `caelum-core` + `fulgur` 生成 **24 例全商用 `Track A-Plus`**，写入独立侧清单 `benchmarks/face_tex_bench/manifest_track_a_plus_v1.json`（锁域 `"face-tex-track-a-plus-v1"`，强保 `views_eval/` 夹角 `>= 20° > 15°`，原 28 例 `manifest_v2.json` 零破坏）。
4. **混合生成式压力集与 Nano Banana 3 Web 协同入库 (`PR-EV06A` & `PR-EV06B`)**：
   - **Web 入库体检 (`PR-EV06A`)**：先将 `data/benchmarks_staging/` 与 `outputs/` 写入 [`.gitignore`](../.gitignore)；提供纯 stdlib PNG 解码、分辨率门禁（`2K >= 1536` / `4K >= 3072`）、零误报假 Alpha 棋盘格检测、纯 NumPy 2D 感知 `SimHash64`（`hash_space="image_perceptual_2d"`, `dist < 6` 退码 `60`）；强制 `is_synthetic_web=True`、`eval_allowed=True`、`training_allowed=False` 并在 [`_license_guard.py`](../python/synapse/training/_license_guard.py) 无条件阻断 `ai_generated_web` / `nano_banana_3_web` 流入任何训练集；
   - **API 压力生成器 (`PR-EV06B`)**：读取 [`google_flow_prompts.yaml`](../benchmarks/motion_bench/google_flow_prompts.yaml) 经 `ProviderRouter` 调用已注册商用模型（`wan4_open` / `wan21` + `flux`），产出 `benchmarks/motion_bench/manifest_probes_v1.json`（$T=4k+1$、`Holdout-CV >= 15°`、`is_synthetic_probe=True`）。

### §4.4 四套盲区端到端评测器与基线锚定 (`PR-EV07` ~ `PR-EV10`)

1. **`Couture S1→S6 E2E` 与 `HairGroom` 曲线协议 (`PR-EV07`)**：新建 Tier-3 `bench/couture_e2e_bench.py` 与 `scripts/run_couture_e2e_bench.py`；修复 [`recon/domains/orchestrator.py`](../python/synapse/recon/domains/orchestrator.py) 对 `hairstep` / 发丝曲线端点的路由与 `StrandCurveBundle` 反序列化，并强制 `commercial_only=True` 拦截 `hairstep_strand_v1`。
2. **`GenTex-Bench` & `Jev` NB3 成对人脸桥接 (`PR-EV08A`)**：新建独立 `bench/gen_tex_bench.py` + `benchmarks/face_tex_bench/gentex_recipes_v1.yaml` 实现 `R6a/R6b/R6c` 三路消融（保持 1,989L `face_tex_ablation.py` 改动 `<= 30` 行）；新增 `build_face_jev_eval_bundle_from_web_samples()` 成对注入 `(clean_ref=0, defect=1)` 经 `FaceJevCritic` 评分（杜绝 `compute_binary_auroc` 单类崩溃并强制 `NEG-EV01` 非同族评委校验）。
3. **`Dynamic4D-Bench` (`PR-EV08B`)**：新建 `bench/dynamic_4d_bench.py` + `scripts/run_dynamic_4d_bench.py` 耦合人体动作 + 服饰开放壳 + `GNM-v3` 15-Viseme/皱纹 + 毛发并验证 `fulgur` vs `caelum-core` 双渲染器一致度。
4. **`RSI-Flywheel-Eval`、`NEG-EV` 门禁合流与真卡基线封板 (`PR-EV09` & `PR-EV10`)**：顶层脚本 `scripts/run_rsi_flywheel_eval.py` 串联完整自演进闭环；`PR-EV09` 固化 `NEG-EV01..05` 负向集与 `justfile` 快捷命令；`PR-EV10` 在 Colab L4/A100 + `win-dev` + `ubuntu24` 固化全套真实非 Mock 基线 JSON 并锁步更新 [`test_m90_anticheat_gates.py`](../tests/test_m90_anticheat_gates.py)。

---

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

| 里程碑 / PR | Wave | 状态 | 关联 PR | 关联计划章节 | 备注 |
|---|:---:|:---:|---|---|---|
| `PR-EV01`: 4 轨道 `14/14` 真根因探针与严格覆盖 | E1 | ✅ 已合入 | `#471` | [PLAN PR-EV01](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev01) | `_four_track_probes.py` + `run_4track_baseline.py` (`coverage=1.0`) |
| `PR-EV02`: Tier-1 10 项精细指标（3 模块）与专域阈值 | E1 | ✅ 已合入 | `#472` | [PLAN PR-EV02](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev02) | 不污染基础 4 档，对齐 `test_profiles_doc_sync.py` |
| `PR-EV03`: Tier-1 双空间 `DecontamLock` + `defect_synth` | E1 | ✅ 已合入 | `#473` | [PLAN PR-EV03](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev03) | 消 `bench↔training` 环；复用 `recon/geometry/defects.py` |
| `PR-EV06A`: `NB3` Web 入库体检 + `.gitignore` + ToS 守卫 (`=PR-NB01`) | E1 | ✅ 已合入 | `#474` | [PLAN PR-EV06A](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev06a) | 纯 stdlib PNG/零误报棋盘格/2D `SimHash64` (`dist < 6`) |
| `PR-EV04A`: `ReconBench` 24×60f 视频 + `Domain` 商用扩展侧清单 | E2 | ✅ 已合入 | `#475` | [PLAN PR-EV04A](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev04a) | 清零 `24/24` 空哈希，保持 `*_suite_v1.json` 兼容 |
| `PR-EV04B`: `MotionBench` `CC0/Apache-2.0` 商用侧清单与视频哈希 | E2 | ✅ 已合入 | `#476` | [PLAN PR-EV04B](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev04b) | 保持原 22 片段 `manifest_v1.json` 兼容 + `--extra-manifest` |
| `PR-EV05`: `GNM-v3` `Track A-Plus` 24 例商用人脸侧清单 | E2 | ✅ 已合入 | `#477` | [PLAN PR-EV05](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev05) | `manifest_track_a_plus_v1.json` (`Holdout >= 20°`) |
| `PR-EV06B`: API 压力探针生成器 (`G01–G04` + 光照对) | E2 | ✅ 已合入 | `#478` | [PLAN PR-EV06B](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev06b) | 经 `ProviderRouter` 路由 `wan4_open`/`flux`，产出 `manifest_probes_v1.json` |
| `PR-EV07`: Tier-3 `Couture S1→S6 E2E` & `HairGroom` 曲线协议 | E3 | ✅ 已合入 | `#479` | [PLAN PR-EV07](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev07) | 修复 `orchestrator.py` 发丝路由，零 DAG 违规 |
| `PR-EV08A`: `GenTex-Bench` (`R6a/b/c`) & `Jev` NB3 成对人脸桥接 | E3 | ✅ 已合入 | `#480` | [PLAN PR-EV08A](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev08a) | 独立 `gen_tex_bench.py`；防 `compute_binary_auroc` 单类崩溃 |
| `PR-EV08B`: `Dynamic4D-Bench` 多子系统 4D 联合耦合评测器 | E3 | ✅ 已合入 | `#481` | [PLAN PR-EV08B](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev08b) | 人体 + 服饰 + GNM 皱纹 + 毛发双渲染器一致度 |
| `PR-EV09`: `RSI-Flywheel-Eval` + `MODEL_FAMILY_MAP`/`NEG-EV` + `justfile` | E3 | ✅ 已合入 | `#482` | [PLAN PR-EV09](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev09) | 防作弊全矩阵与统一 `--json` 快捷入口 |
| `PR-EV10`: 多机实卡标定、缺失基线固化与锁步更新 (`=PR-NB04`) | E4 | 🟡 Pilot Sealed | `#489` / 待 `PR-M94-06` | [PLAN PR-EV10](archive/plans/PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev10) | 先导 L4 已合入；`Tier-G` 真实多卡/双渲染器终验并入 `PR-M94-06` |

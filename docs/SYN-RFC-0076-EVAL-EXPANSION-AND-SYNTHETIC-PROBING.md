---
type: RFC
rfc_id: "SYN-RFC-0076"
rfc_status: Draft
title: "SYN-RFC-0076: 全链路评估能力扩展、Nano Banana 3 协同造数、可控缺陷注入与 4D/RSI 闭环评测规范 (EvalExpand-v1)"
description: "遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则与 5-Tier Import DAG 架构，定义 Synapse EvalExpand-v1 评估扩展规范：补齐 Synapse-Bench 4 轨道 14/14 全指标覆盖（消除 0.642857 覆盖断层）、新增人脸 4K 细节/高定光学能量/4D 动态耦合 Tier-1 指标包、建设四大自动化与 Nano Banana 3 Web 协同评估数据工厂（defect_synth / 双渲染器重渲 / GNM-v3 Track A-Plus / 生成式压力集）、接入 GenTex-Bench / Couture S1→S6 E2E / Dynamic4D-Bench / RSI-Flywheel-Eval 四套盲区评测器，并强制实施 NEG-EV01..05 与 NEG-WEB01..05 防作弊与商业隔离红线。"
tags: [synapse, rfc, evaluation, benchmark, dataset, metrics, nano_banana_3, defect_synth, gentex_bench, dynamic_4d, rsi_flywheel, anticheat]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
author: "DervGen 评测架构与数字人算法组"
stale_after: "2028-12-09T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, foundary, all-overview]
sources:
  - resource: "PLAN-EVAL-CAPABILITY-EXPANSION.md"
    title: "PLAN-EVAL-CAPABILITY-EXPANSION (v1.0): PR-EV01 ~ PR-EV10 原子实施计划"
  - resource: "guide-nano-banana3-web-eval-data-and-plan.md"
    title: "Nano Banana 3 网页版评估数据制造手册与 Synapse 评估增强协同计划"
  - resource: "DESIGN_3D_MODELING_PIPELINE_PANORAMA.md"
    title: "Synapse 3D 建模与重建全景流水线架构设计"
  - resource: "SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md"
    title: "SYN-RFC-0063: 质量保障、测试验证机制与行业横向评测基准规范"
---
# SYN-RFC-0076: 全链路评估能力扩展、Nano Banana 3 协同造数、可控缺陷注入与 4D/RSI 闭环评测规范 (`EvalExpand-v1`)

> **Namespace Alias**: `SYN-RFC-0076` (repo-local design RFC). Not to be confused with ecosystem-canonical `all-overview/rfcs/0076` (`0076-top-tier-go-open-source-practices-adoption.md`).

- **RFC 编号**: `SYN-RFC-0076`（仓内设计规范 · `v1.0`）
- **标题**: 全链路评估能力扩展、Nano Banana 3 协同造数、可控缺陷注入与 4D/RSI 闭环评测规范 (`EvalExpand-v1`)
- **状态**: `Draft`（已完成现有代码/基线/清单实核；待按 `PLAN-EVAL-CAPABILITY-EXPANSION` 推进 Wave E1–E4 单仓原子 PR 落地）
- **创建日期**: `2026-12-09`
- **最后修订**: `2026-12-09 (v1.0 — 初稿立项，统一收敛 EvalExpand-v1 与 NB3 Web 造数协同体系)`
- **发起方**: DervGen 评测架构与数字人算法组
- **关联实施计划 (Layer C)**: [PLAN-EVAL-CAPABILITY-EXPANSION.md (`v1.0` · Waves `E1–E4` · 11 原子 PR)](PLAN-EVAL-CAPABILITY-EXPANSION.md)
- **关联操作指南与前置规范**:
  - [Nano Banana 3 网页版评估数据制造手册 (`PR-NB01..04` / `NEG-WEB01..05`)](guide-nano-banana3-web-eval-data-and-plan.md)
  - [3D 建模全景流水线设计](DESIGN_3D_MODELING_PIPELINE_PANORAMA.md) · [PLAN-M88-M91 (`v2.0`)](plan-pipeline-eval-and-dataset-closure.md)
  - [SYN-RFC-0063 (质量保障与 4 轨道横向评测)](SYN-RFC-0063-TESTING-CORRECTNESS-AND-BENCHMARKS.md) · [SYN-RFC-0071 (`ReconBench-v1`)](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · [SYN-RFC-0072 (`FaceTexRecon-v1` / `FaceTexBench-v2`)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [SYN-RFC-0073 (`CoutureHeroSynth-v1`)](SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md) · [SYN-RFC-0074 (`HairGroomPack-v1`)](SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md) · [SYN-RFC-0075 (`HY-Motion1.0-Interop`)](SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md)
- **关联仓库**: `synapse`（唯一改动实现仓），协同消费 `aether`、`fulgur`、`caelum-core`、`foundary`、`all-overview`

---

## §1 摘要与生态定位

`synapse` 当前已建立 `Synapse-Bench`（50 场景）、`ReconBench-v1`（24 资产）、`FaceTexBench-v2`（28 例）、`MotionBench-v1.1`（22 片段）、`Couture-Bench`（7 品类）与 `Jev-Eval-Bench`（58 盲测样本）等评测框架，但经实证核查仍存在四类结构性评测盲区：

1. **指标覆盖断层**：[4 轨道基线榜单](../data/baselines/synapse_bench_4track/leaderboard.json)（`4track.v2`）当前仅实测 `9/14` 项指标（`coverage_ratio = 0.642857`，`incomplete = true`），缺失 `uv_stretch`、`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct` 与 `depth_rmse_m`；同时缺少面向 **4K 生成式皮肤细节增强**、**高定光学折射色散** 与 **4D 刚柔耦合交互** 的 Tier-1 精细量化指标。
2. **数据真值与商用授权缺口**：[ReconBench 清单](../benchmarks/recon_bench/manifest_v1.json) `24/24` 缺 `orbit_video_sha256`；[MotionBench 清单](../benchmarks/motion_bench/manifest_v1.json) `22/22` 缺 `video_sha256` 且 `0/22` 商用（`G01–G04` 外部槽位待填）；[FaceTexBench-v2 清单](../benchmarks/face_tex_bench/manifest_v2.json) 中 `track_b_real_capture` `8/8` 均 `commercial_allowed = false` 且 `0/8` 填充实拍哈希；缺少成对可控缺陷标注集与 4K 贴图增强对照集。
3. **盲区端到端评测与基线空白**：`CoutureHeroSynth` 仅测导出 `.glb` 的 `G-CHS-01..06`，缺 S1→S6 全链端到端归因；`HairGroomPack` 缺真实神经发丝曲线端到端评测接线；缺 4D 人体-服饰-表情-毛发联合耦合套件；缺对 **Nano Banana 3 / FLUX / ControlNet-UV** 等 4K 贴图增强方法的三路消融评测（`GenTex-Bench`）；缺 `RSI` 飞轮闭环实测器与 `benchmarks/couture_bench/baseline_v1.json`、`benchmarks/jev_eval_bench/baseline_v1.json` 锚定基线。
4. **生成式评估样本的防作弊风险**：当引入 **Nano Banana 3 Web** 与开源扩散模型扩增评估样本时，存在“同源 VLM 自评作弊”、“假透明棋盘格混入”、“AI 合成图冒充真实相机拍摄 Track B”及“训练集泄漏”四重风险。

**`SYN-RFC-0076` (`EvalExpand-v1`)** 确立统一架构：在不突破 `GOVERNANCE.md §10` Tier Q1 单仓隔离红线与 `5-Tier Import DAG` 的前提下，通过 **指标全覆盖补齐 + 四大自动化/Web 协同数据工厂 + 四套盲区端到端评测器 + 严格物理校验防作弊门禁 (`NEG-EV01..05` / `NEG-WEB01..05`)**，将 `synapse` 评测体系升级为可自给自足、不可自证作弊的全链路真值评测平台。

### §1.1 关联仓库就绪状态矩阵 (`GOVERNANCE.md §8`)

> [!IMPORTANT]
> 本 RFC 严格遵守 `all-overview/rfcs/GOVERNANCE.md §10` **Tier Q1 单仓隔离准则**：全部代码与脚本交付均收敛在 **`synapse`** 仓库内完成，不向 `aether` / `fulgur` / `caelum-core` / `foundary` 合入未验证 Schema 或跨仓枚举；其余仓库仅以现有已发布接口或离屏渲染命令参与跨渲染器与原生几何算子调用。

| 仓库 | 存在 | 代码成熟度 | 无头模式 | 在本 RFC 中的角色与就绪评估 |
| :--- | :---: | :---: | :---: | :--- |
| **`synapse`** | ✅ | 🟢 生产级 | ✅ | **唯一改动与交付仓**：承载全量 Tier-1 指标、Tier-3 数据工厂与评测器、CLI/脚本、`justfile` 与真基线 JSON |
| **`aether`** | ✅ | 🟢 生产级 | ✅ | **只读消费**：通过 `synapse.bridge.aether_bridge` 复用现有 `@aether//geo` 流形/拓扑与 `@aether//metrics`（`FLIP`/PSNR）门禁，零改动 |
| **`fulgur`** | ✅ | 🟢 生产级 | ✅ | **只读消费**：通过现有无头渲染协议与 `fulgur_bridge` 作为实时光栅 Track B 重渲基准与跨渲染器对照端，零改动 |
| **`caelum-core`** | ✅ | 🟢 生产级 | ✅ | **只读消费**：通过现有离线路径追踪接口作为 Track A（含 Random-Walk SSS 与折射色散）物理真值重渲与双渲染器交叉校验端，零改动 |
| **`foundary`** | ✅ | 🟢 生产级 | ✅ | **只读消费**：通过现有 HTTP 推理与 `ProviderRouter` 接口在 Colab/Foundary GPU 窗口提供受控多模型推理，零改动 |
| **`all-overview`** | ✅ | 🟢 生产级 | — | **治理参照**：遵循 `GOVERNANCE.md`、`00-global-core` 与 `okf-knowledge-format`，Tier Q1 期间零跨仓扩散 |

### §1.2 与现行计划的正交分工边界

- **与 `PLAN-M88-M91`（`PR-M90-06`, `PR-M91-02/03`）正交**：`M88–M91` 聚焦既有主干接线、已有 6 大基准在 Colab GPU 上的实卡固化及 Serving Parity 压测；本 RFC 聚焦**新增指标覆盖修复、自动化缺陷/合成数据工厂、Nano Banana 3 Web 数据入库契约与 4 套新型盲区评测器**，并在 Wave E4（`PR-EV10`）与 `M90-06` 共用或顺次衔接 Colab GPU 实卡窗口。
- **与 `SYN-RFC-0075` (`HY-Motion 1.0`) 协同**：`Dynamic4D-Bench` 直接复用已合入的 `HY-Motion 1.0` `o6dp` 动作与 `GNM-v3` 单权融合 GLB 产物；`HY-Motion` 衍生产物在评测与训练分片中继续无条件受 `NEG-HM01` 地域/MAU/反蒸馏红线约束。
- **与 [Nano Banana 3 Web 评估数据制造手册](guide-nano-banana3-web-eval-data-and-plan.md) 统一收口**：操作手册中的 `PR-NB01 ~ PR-NB04` 与本 RFC 的 `PR-EV01 ~ PR-EV10` 建立精确 1:1 映射（见 §6.1），消除双轨计划冲突。

---

## §2 目标与非目标 (`Goals & Non-Goals`)

### §2.1 核心目标 (`Goals`)
1. **4 轨道 100% 指标覆盖**：补齐 `uv_stretch`、`foot_sliding_cm`、`bone_length_drift_pct`、`volume_breathing_pct` 与 `depth_rmse_m` 在默认 `InspectionBundle` 评测主路径的实算输出，使 `leaderboard.json` 达到 `coverage_ratio == 1.0`（`14/14`）、`missing_metrics == []`。
2. **Tier-1 跨模态精细指标扩充**：在不引入重型第三方依赖前提下，补齐 **人脸 4K 细节与分区身份防漂移**、**高定折射色散与各向异性方向场**、**4D 动态布料穿模与多主体交互净空** 共 3 组 10 项纯 NumPy 指标，并纳入 `profiles.py` SSOT。
3. **四大自动化与 Web 协同数据工厂**：构建 `defect_synth` 可控缺陷注入工厂、双渲染器重渲视频补齐器、`GNM-v3`（`Apache-2.0`）全商用人脸扩增工厂（`Track A-Plus`），以及 **API 生成式压力集 + Nano Banana 3 Web 离线造数入库校验器**（自动识别假 Alpha 棋盘格与分辨率不足）。
4. **四大盲区端到端评测器与缺失基线固化**：落地 `GenTex-Bench`（`R6_generative_4k_hf` 三路消融）、`Couture S1→S6 E2E` + `HairGroom` 神经曲线评测、`Dynamic4D-Bench` 与 `RSI-Flywheel-Eval`，并固化 `couture_bench` / `jev_eval_bench` / `GenTex-Bench` / `Dynamic4D` 的非 Mock 真实基线 JSON。
5. **不可绕过防作弊红线**：全面强制 `NEG-EV01..05` 与 `NEG-WEB01..05`，严禁同源模型自评、严禁 AI 合成图冒充 Track B 实拍、严禁非商用样本流入商用池、严禁 `SimHash64` 撞库。

### §2.2 非目标 (`Non-Goals`)
- **严禁突破 Tier Q1 跨仓红线**：本 RFC 不修改 `aether`、`fulgur`、`caelum-core`、`foundary` 的源码、Bazel 接口或跨仓 protobuf/header 契约。
- **严禁违反 `pyproject.toml` 轻量化红线 (`R-PY-01`)**：`synapse` 核心包保持 `[numpy, pydantic]`，所有新增评测器在纯 CPU `ubuntu24` 环境下通过 `fast` 确定性夹具可在 `< 30s` 内全绿运行；重型 GPU 推理严格依赖懒加载或通过 `ProviderRouter` / `dervgen_serving` 调用。
- **严禁在 Git 仓提交大体积二进制图像/视频数据集**：Web 下载的 2K/4K PNG 与渲染 `.mp4` 统一落盘 `data/benchmarks_staging/web_nb3/`（`.gitignore` 隔离）并经校验后归档至 Google Drive / Tier-Mirror，Git 内仅保留轻量化 JSON 清单、SHA-256、SimHash64 锁与 `< 15 MiB` 测试夹具。

---

## §3 系统架构与 5-Tier Import DAG 拓扑

### §3.1 总体数据流与验证闭环

```mermaid
flowchart TB
    subgraph FACTORIES["1. 四大评估数据供给层 (Data Factories)"]
        F_DEF["defect_synth (可控缺陷工厂)\n6大类 x 3档严重度成对生成"]
        F_REN["双渲染器重渲补全\nReconBench 24x60f / Domain / Motion商用子集"]
        F_GNM["GNM-v3 Track A-Plus\nFitzpatrick I-VI + 遮挡 + 20度隔离"]
        F_GEN["混合生成压力源\nWan 2.1/2.2 API + Nano Banana 3 Web入库体检"]
    end

    subgraph GUARD["2. 入库门禁与防污染层 (Ingestion & Anti-Cheat)"]
        ING["web_data_ingest.py / _license_guard.py\n1. PNG魔数 & 真Alpha检测 (NEG-WEB03)\n2. SimHash64 d<=6 查重锁 (NEG-EV04)\n3. 商业SPDX & Track隔离 (NEG-EV03/WEB01)\n4. Holdout-CV>=15deg & 双渲染器校验 (NEG-EV01)"]
    end

    subgraph METRICS["3. Tier-1 指标与 SSOT 门禁 (synapse.metrics)"]
        M_4T["4-Track 14/14 全覆盖修复\n(补齐5项缺失指标 -> coverage_ratio=1.0)"]
        M_NEW["新增10项精细指标\n人脸4K详情/高定折射色散/4D穿模与发丝闪烁"]
    end

    subgraph EVALS["4. Tier-3 盲区端到端评测套件 (synapse.bench / scripts)"]
        E_GEN["GenTex-Bench (R6_generative_4k_hf)\n整图 vs 盲区Inpaint vs 4K HF残差"]
        E_COU["Couture S1->S6 E2E & HairGroom\ncouture_e2e_bench.py + domain_recon_bench"]
        E_4D["Dynamic4D-Bench\nHY-Motion + 服饰 + GNM皱纹 + 毛发"]
        E_RSI["RSI-Flywheel-Eval\ndefect_synth -> L1 -> Flow-GRPO -> promotion_gate"]
    end

    F_DEF & F_REN & F_GNM & F_GEN --> ING --> METRICS --> EVALS
```

### §3.2 5-Tier Import DAG 合规落位表（防越层铁律）

严格遵守 [`tools/import_dag_guard.py`](../tools/import_dag_guard.py) 定义的 `TIER_MAP`（仅允许模块顶层 `tier[src] >= tier[dst]` 且全图零 SCC 循环）：

| 层级 | 包域 (`synapse.<pkg>`) | 本 RFC 新增 / 扩展模块（未建文件以反引号标示） | DAG 约束说明 |
| :---: | :--- | :--- | :--- |
| **Tier 0** | `errors`, `render_core`, `fgpp`, `bridge` | 复用现有 `ContractValidationError(10)`、`QualityGateError(40)`、`RewardHackingError(60)`、`aether_bridge` | 零新增 Tier 0 文件；严禁导入 Tier 1–4 |
| **Tier 1** | `metrics`, `models`, `orchestration`, `style` | 扩展 [face_texture.py](../python/synapse/metrics/face_texture.py)、[motion_fidelity.py](../python/synapse/metrics/motion_fidelity.py)、[profiles.py](../python/synapse/metrics/profiles.py)；高定纯数组光学指标置于 `metrics`（如 `python/synapse/metrics/couture_optics.py`） | **纯 NumPy 向量化**；零 `torch` / `recon` / `couture` / `bench` 顶层导入 |
| **Tier 2** | `couture`, `recon`, `inspect`, `adapters`, `physics` | 扩展 [couture/bench.py](../python/synapse/couture/bench.py) 复用 Tier-1 光学指标；扩展 `recon/domains/` 神经发丝曲线适配接口 | 可导入 Tier 0–2；**严禁导入 `synapse.bench` (Tier 3)** |
| **Tier 3** | `bench`, `rsi`, `training`, `rl`, `morph` | 新增 `python/synapse/bench/defect_synth.py`、`python/synapse/bench/web_data_ingest.py`、`python/synapse/bench/couture_e2e_bench.py`、`python/synapse/bench/dynamic_4d_bench.py`；扩展 [face_tex_ablation.py](../python/synapse/bench/face_tex_ablation.py)、[compare.py](../python/synapse/bench/compare.py)、[domain_recon_bench.py](../python/synapse/bench/domain_recon_bench.py) | `bench` 与 `rsi` 同属 Tier 3，**严禁形成 `bench ↔ rsi` 双向依赖**；`RSI` 飞轮闭环总编排置于脚本 `scripts/run_rsi_flywheel_eval.py` 或单向调用 |
| **Tier 4** | `pipeline`, `cli`, `viewer` | 修复 [_bench_bundle_metrics.py](../python/synapse/pipeline/_bench_bundle_metrics.py) & [_bench_bundle_eval.py](../python/synapse/pipeline/_bench_bundle_eval.py) 5 项缺失指标计算 | 顶层编排；CLI 新增子入口或脚本统一支持 `--json` 与确定性退出码 |

---

## §4 核心技术规约

### §4.1 `Synapse-Bench` 4 轨道 `14/14` 全指标修复

当前 [`leaderboard.json`](../data/baselines/synapse_bench_4track/leaderboard.json) 存在 5 项未计算指标（`coverage_ratio = 0.642857`）：
- `track1_3d_assets`: `uv_stretch`
- `track2_video_continuity`: `foot_sliding_cm`
- `track3_kinematics_mocap`: `bone_length_drift_pct`, `volume_breathing_pct`
- `track4_inverse_rendering`: `depth_rmse_m`

**规范要求**：
1. 在 [`_bench_bundle_metrics.py`](../python/synapse/pipeline/_bench_bundle_metrics.py) 与 `_bench_bundle_eval.py` 的默认 `InspectionBundle` 路径中，补全上述 5 项实算逻辑（对无真值场景按结构化字段或物理推导计算，缺失必需输入字段时按门禁规则显式报错，严禁填伪零或静默跳过）。
2. 在 [`run_4track_baseline.py`](../scripts/run_4track_baseline.py) 与 [`compare.py`](../python/synapse/bench/compare.py) 增加严格覆盖度校验开关（默认校验 `coverage_ratio == 1.0` 且 `missing_metrics == []`），并同步更新 `strict_coverage = true` 下的榜单基线。

### §4.2 Tier-1 跨模态精细评测指标包（10 项新增指标）

所有新增指标均以 **纯 NumPy + 零网络/零 PyTorch** 实现于 `synapse.metrics`，并在 [`profiles.py`](../python/synapse/metrics/profiles.py) 登记方向（`_METRIC_DIRECTIONS`）及门槛（通过 [`test_profiles_doc_sync.py`](../tests/test_profiles_doc_sync.py) 校验）：

| 分组 | 指标 ID | 方向 | 物理/数学定义与核心门禁语义 |
|---|---|---:|---|
| **人脸 4K 生成与细节** | `identity_drift_core_vs_blind` | $\downarrow$ | 比较可见核心五官区（内眼角/鼻翼/唇廓加权 Mask）与 UV 盲区补全区的局部梯度/色度身份漂移比，专防生图模型“换脸” |
| **人脸 4K 生成与细节** | `hf_micro_detail_snr` | $\uparrow$ | 计算 `micro_normal` / `displacement` 高频频段（皮肤毛孔带通 $[4, 24]\text{ cyc/cm}$）相对平滑基底噪声的信噪比（dB） |
| **人脸 4K 生成与细节** | `albedo_hf_leak_ratio` | $\downarrow$ | 度量高频残差注入后 `albedo` 通道高频能量增量与 `micro_normal` 高频增量比值，拦截“把毛孔阴影误烤进漫反射 Albedo” |
| **人脸 4K 生成与细节** | `uv_seam_sss_chromatic_err` | $\downarrow$ | 在标准化次表面散射（SSS）高斯卷积核下，跨 UV 岛接缝边界 4px 环带的 $\Delta E_{00}$ 放大误差 |
| **高定光学与各向异性** | `transmission_dispersion_energy_err` | $\downarrow$ | 对比高定水晶/钻石/欧根纱部件重渲染亮度直方图与理论透射/折射能量守恒区间偏差，拦截“透明材质烤成灰白漫反射” |
| **高定光学与各向异性** | `anisotropy_direction_consistency` | $\uparrow$ | 评估丝绸/拉丝金属切线方向场局部梯度连续性（相邻 texel 方向向量点积均值 $\in [0, 1]$） |
| **4D 动态与多主体耦合** | `dynamic_cloth_penetration_mm` | $\downarrow$ | 逐帧统计开放壳服饰网格穿入人体 Proxy SDF 的深度分布（`p95` 与 `max`，单位 mm） |
| **4D 动态与多主体耦合** | `hair_temporal_flicker_score` | $\downarrow$ | 运动序列下发丝束/发片区域二阶时间差分与高频时域能量波动率，专抓发片闪烁 |
| **4D 动态与多主体耦合** | `multi_subject_clearance_err_mm` | $\downarrow$ | 双主体或手部-手持道具交互中最小安全净空与期望接触距离的误差（mm） |
| **4D 动态与多主体耦合** | `viseme_jaw_consistency` | $\uparrow$ | `15-Viseme` 音频/音素激活轨与下颌骨开合角/唇部地标位移序列的时序 Pearson 相关系数 |

### §4.3 四大自动化与 Web 协同评估数据工厂

1. **可控缺陷注入数据工厂 (`synapse.bench.defect_synth`)**：
   - 输入干净 3D 资产（`.glb`/`.obj`）、标准 PBR 贴图包或骨骼动作序列，按确定性种子注入 **3 档严重度 (`mild` / `medium` / `severe`) × 4 大缺陷域**：
     - 几何拓扑缺陷：非流形撕裂、碎岛、共面自穿插偏移、高频尖刺噪声；
     - UV 与 PBR 缺陷：向纯净 `albedo` 强行叠加单向阴影与油光高光（去光照逆向真值）、UV 接缝色差断层、常数化平坦粗糙度；
     - 人脸与生成式贴图伪影：五官微偏移、肤色漂白/偏黄、蜡像涂抹糊化、耳颈接缝色差；
     - 动态 4D 缺陷：足底滑动漂移、服饰穿入躯干代理、发根浮空、手部几何畸变。
   - 产出 `(DegradedInput, GroundTruth, DefectAnnotation3D)` 并强制登记 `SimHash64` 至 [`decontam_simhash.lock.json`](../data/manifests/decontam_simhash.lock.json)。
2. **双渲染器重渲视频补齐**：
   - 对 `ReconBench-v1` 补全 `24/24` `60f` 环绕视频并回填 `orbit_video_sha256`；扩展 `Domain` 四套件高精开源夹具；从 `CC0`/`Apache-2.0` 开源动捕库生成全商用授权且 `video_sha256` 完备的 `MotionBench` 商用子集。
3. **`GNM-v3` (`Apache-2.0`) 全商用人脸扩增工厂 (`Track A-Plus`)**：
   - 基于 `Apache-2.0` `Google GNM-v3`（17,821 顶点、383 表情、7-UDIM）与 `CC0` `MPFB2`，覆盖 Fitzpatrick `I–VI`、雀斑/胡茬/皱纹/油光及眼镜/帽子/刘海遮挡，由 `caelum-core`（Random-Walk SSS）与 `fulgur` 双渲染器产出 **24 例商用全授权 `Track A-Plus` 样本**，严格隔离 `views_eval/`（夹角 `>= 20° > 15°`），破解当前 Track B `0/8` 商用限制。
4. **混合生成式压力集与 Nano Banana 3 Web 协同入库**：
   - **API 压力生成器（`scripts/generate_eval_probes.py`）**：调用开源商用 `Wan 2.1` / `Wan 2.2`（配合 FGPP 骨骼/深度控制，满足 $T = 4k+1$）填补 `MotionBench` `G01–G04` 槽位；调用合规生图接口构建可控外观/光照压力对。
   - **Nano Banana 3 Web 协同入库（`synapse.bench.web_data_ingest` + `scripts/ingest_web_eval_assets.py`）**：严格落实 [Nano Banana 3 Web 手册](guide-nano-banana3-web-eval-data-and-plan.md) §4–§5 落盘与 `web_synth_sample.v1` Sidecar 契约，提供：
     - PNG 魔数/位深校验与分辨率门槛（2K `>= 1536px`、4K `>= 3072px`）；
     - **假 Alpha 棋盘格自动识别**（拦截 Alpha 全 `255` 且边缘存在黑白棋盘格色块的无效抠像，退码 `10`）；
     - 图像/几何感知 `SimHash64` 查重（Hamming 距离 `d <= 6` 拦截，退码 `60`）；
     - 强制写入 `source_provenance="ai_generated_web"`、`generator_model="nano_banana_3_web"` 与 SHA-256 清单。

### §4.4 四套盲区端到端评测器与基线锚定

1. **`GenTex-Bench`（扩展 [`face_tex_ablation.py`](../python/synapse/bench/face_tex_ablation.py) 与 [`recipes_v2.yaml`](../benchmarks/face_tex_bench/recipes_v2.yaml)）**：
   - 在既有 `R0..R5` 之后新增 **`R6_generative_4k_hf`**，对 Nano Banana 3 / FLUX / ControlNet-UV 三种用法执行对照消融：
     1. 整图重绘（验证 `identity_drift_core_vs_blind` 与烘焙阴影惩罚）；
     2. 盲区 Hard-Mask Inpaint + 可见区硬锁（验证 `visible_protect_delta_e00 <= 1.5` 与侧脸补全增益）；
     3. 4K 高频光度残差注入 `micro_normal` / `displacement`（验证 `hf_micro_detail_snr` 净增益且 `albedo_hf_leak_ratio` 零污染）。
2. **`Couture S1→S6 E2E`（`synapse.bench.couture_e2e_bench`）与 `HairGroom` 神经曲线评估**：
   - 串联 S1 参考图构图 → S2 抠像边缘残留（支持 Nano Banana 3 Native Alpha 对比）→ S3 部件分离完整度 → S4 去光照能量与 `transmission_dispersion_energy_err` → S5 人体槽位穿模深度 (`<= 1.0 mm`) → S6 `caelum-core` 光追重渲染分；
   - 在 [`domain_recon_bench.py`](../python/synapse/bench/domain_recon_bench.py) 接通 `HairGroomPack` 神经曲线与烘焙 `hair_cards` 双输出门禁。
3. **`Dynamic4D-Bench`（`synapse.bench.dynamic_4d_bench`）**：
   - 联合耦合 **人体动作（`HY-Motion 1.0` / `GVHMR`） + 服饰开放壳 + `GNM-v3` 表情皱纹 + 毛发** 时序场景，在 `fulgur` 与 `caelum-core` 双渲染器下联合计算 `dynamic_cloth_penetration_mm`、`foot_sliding_cm`、`viseme_jaw_consistency` 与跨渲染器一致度。
4. **`RSI-Flywheel-Eval`（`scripts/run_rsi_flywheel_eval.py`）与缺失基线固化**：
   - 串联 `defect_synth` → L1 确定性修复 → `Flow-GRPO` → `promotion_gate`，量化验证多轮自演进单调提升曲线及 `>= 20%` L0 黄金锚点抗遗忘/防崩溃机制；
   - 接入 Nano Banana 3 Web 困难负样本至 `Jev-Eval-Bench`，并固化缺失的 `benchmarks/couture_bench/baseline_v1.json`、`benchmarks/jev_eval_bench/baseline_v1.json`、`GenTex-Bench`、`Dynamic4D` 与 `leaderboard.json` 真值行。

---

## §5 防作弊与合规隔离红线 (`NEG-EV01 ~ NEG-EV05` & `NEG-WEB01..05`)

| 红线 ID | 映射 Web 红线 | 强制约束与检查点 | 触发退出码 |
|---|---|---| :---: |
| **`NEG-EV01`** | `NEG-WEB02` | **严禁同源模型自评作弊**：由扩散/生图模型（Nano Banana 3 / Wan / FLUX）生成的样本，**严禁**使用同族多模态大模型直接给出最终画质通过分；必须通过 `Holdout-CV`（视角夹角 `>= 15°`）、`Sim(3)` 3D 几何 GT、跨光源 `light_flip_albedo_delta_e00`、`@aether//geo` 拓扑门禁或 `fulgur` vs `caelum-core` 双渲染器物理重渲染验证 | `40` |
| **`NEG-EV02`** | — | **严格全覆盖门禁**：在未显式传入 `--allow-partial` 时，4 轨道或域评测缺失任意必填指标立即判失败，禁止分母缩小假通过 | `40` |
| **`NEG-EV03`** | `NEG-WEB01` | **商用与授权物理隔离**：非商用 `Track B`、`HY-Motion` 或受限社区/平台 ToS 生成的压力样本，严禁冒充真实相机拍摄写入 `Track B`，亦严禁混入 `commercial_only=True` 训练/微调分片（`_license_guard.py` 拦截） | `10` |
| **`NEG-EV04`** | `NEG-WEB04` | **`SimHash64` 防污染全局锁**：所有新建合成样本、Web 入库样本与缺陷注入样本必须写入 `decontam_simhash.lock.json`，并与训练/验证集执行汉明距离校验（`d <= 6` 拦截） | `10` / `60` |
| **`NEG-EV05`** | `NEG-WEB03/05` | **真假分区与格式溯源不可越界**：榜单与 `baseline_*.json` 强制标注 `is_synthetic_probe` / `is_synthetic_web` / `is_mock` / `source_provenance` / `generator_model` / `hardware` / `git_sha`；Web 入库强制验证无损 PNG 与真 Alpha 通道 | `10` |

---

## §6 分阶段实施路线图与 `PR-NB` / `PR-EV` 对齐表

完整原子拆解、依赖拓扑图与逐 PR 文件清单见 **[PLAN-EVAL-CAPABILITY-EXPANSION.md](PLAN-EVAL-CAPABILITY-EXPANSION.md)**（4 个 Wave · 11 张单仓原子 PR · 每张 `300–520` 行）。

### §6.1 与 `guide-nano-banana3-web-eval-data-and-plan.md` (`PR-NB01..04`) 映射关系

| 原指南编号 | 对应 `EvalExpand-v1` 原子 PR | 统一收敛说明 |
|---|---|---|
| **`PR-NB01`** | **`PR-EV06A`** (`Wave E1/E2`) | `web_data_ingest.py` + `ingest_web_eval_assets.py`（PNG/真 Alpha/棋盘格识别/`SimHash64`/商业隔离）独立提前拆卡，不阻塞 `generate_eval_probes.py` |
| **`PR-NB02`** | **`PR-EV01` + `PR-EV02`** (`Wave E1`) | 4 轨道 `14/14` 全覆盖修复 + 人脸 4K/高定色散/4D 精细指标一次性落入 Tier-1/Tier-4 |
| **`PR-NB03`** | **`PR-EV07` + `PR-EV08`** (`Wave E3`) | `GenTex-Bench` (`R6_generative_4k_hf`) + `Couture S1→S6 E2E` + `Jev` 困难负样本加载 + `Dynamic4D-Bench` |
| **`PR-NB04`** | **`PR-EV09` + `PR-EV10`** (`Wave E3/E4`) | `justfile` 扩展、`NEG-EV01..05` 门禁合流与 Colab/ubuntu24/`win-dev` 全套真实基线 JSON 固化 |

---

## §7 替代方案对比 (`Alternatives Considered`)

| 替代方案 | 优点 | 否决原因 |
|---|---|---|
| **方案 A：仅保留 `PR-NB01..04` 独立文档，不整合为 `SYN-RFC-0076`** | 文档改动最小 | 与 `PLAN-EV01..10` 存在大量文件与指标重叠（如 `_bench_bundle_metrics.py`、`face_texture.py`、`GenTex-Bench`、`couture`），分头推进必然导致接口分裂与冲突合入 |
| **方案 B：使用多模态大模型（VLM）直接给生成贴图打综合分，跳过 3D 重渲染** | 实现最快、无需 3D 光栅与 Holdout 相机 | 违背 `NEG-EV01` 与 `SYN-RFC-0063`：生图大模型与 VLM 存在同源偏好幻觉（Goodhart/蜡像皮/改脸），无法替代物理能量守恒与跨视角几何验证 |
| **方案 C（采用）：单仓 Tier Q1 收口 + 物理锚定双轨工厂 (`EvalExpand-v1`)** | 100% 遵循 `5-Tier DAG` 与 `GOVERNANCE.md §10`；CPU `fast` 门禁 `<30s`、GPU 实卡可复现、Web 人工造数与自动工厂统一防作弊 | —（**选定方案**） |

---

## §8 开放决策点 (`Open Questions / Decisions`)

1. **`OQ-EV-01`（`Batch 1` 人工 Web 样本接入时机）**：Wave E1–E3 全部纯代码与合成夹具可在 `ubuntu24` 无外部样本下率先合入并跑通 `fast` 门禁；真实 `batch_nb3_pilot_v1`（12–16 张 Nano Banana 3 PNG）可在 `PR-EV06A` 合入后随时通过 `ingest_web_eval_assets.py` 注入 `PR-EV10` 固化真实基线。
2. **`OQ-EV-02`（`PR-EV10` 与 `M90-06` Colab GPU 窗口协同）**：优先复用同一批 Colab L4/A100 窗口依次完成 `M90-06` 与 `PR-EV10` 基线跑批，严格在 `try...finally` 内清理并停机（`Active assignments: 0`）。
3. **`OQ-EV-03`（`HairGroomPack` 外部神经权重许可边界）**：若使用 `HairStep` 等研究许可权重跑 `HairGroom` 实测，输出基线必须显式标记 `commercial_allowed = false`，商用默认轨保留程序化/Apache-2.0 几何先验。

---

## §9 实施追踪矩阵 (`Tracking Matrix`)

| 里程碑 / PR | 状态 | 关联 PR | 关联计划章节 | 备注 |
|---|:---:|---|---|---|
| `PR-EV01`: 4 轨道 `14/14` 指标覆盖修复 | 🔲 未开始 | — | [PLAN Wave E1](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev01) | 消除 `coverage_ratio=0.642857` |
| `PR-EV02`: Tier-1 10 项精细指标包 | 🔲 未开始 | — | [PLAN Wave E1](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev02) | 对齐 `profiles.py` & `test_profiles_doc_sync.py` |
| `PR-EV03`: `defect_synth` 可控缺陷工厂 | 🔲 未开始 | — | [PLAN Wave E1](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev03) | 6 大类缺陷 + `SimHash64` 锁 |
| `PR-EV04`: `ReconBench` / `Domain` / `Motion` 视频补齐 | 🔲 未开始 | — | [PLAN Wave E2](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev04) | 清零 `24/24` & `22/22` 空哈希 + 商用子集 |
| `PR-EV05`: `GNM-v3` `Track A-Plus` 扩增工厂 | 🔲 未开始 | — | [PLAN Wave E2](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev05) | 24 例商用全授权人脸扩增 |
| `PR-EV06A`: `NB3` Web 数据入库体检 (`=PR-NB01`) | 🔲 未开始 | — | [PLAN Wave E2](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev06a) | PNG/真 Alpha/棋盘格/`SimHash64` |
| `PR-EV06B`: API 视频 & 外观压力集生成 | 🔲 未开始 | — | [PLAN Wave E2](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev06b) | 填补 `MotionBench` `G01–G04` 槽位 |
| `PR-EV07`: `Couture S1→S6 E2E` & `HairGroom` 接线 | 🔲 未开始 | — | [PLAN Wave E3](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev07) | Tier-3 `couture_e2e_bench.py`（零 DAG 违规） |
| `PR-EV08`: `GenTex-Bench` & `Dynamic4D-Bench` | 🔲 未开始 | — | [PLAN Wave E3](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev08) | `R6_generative_4k_hf` + 4D 耦合 + Jev 负例 |
| `PR-EV09`: `RSI-Flywheel-Eval` + `NEG-EV01..05` + `justfile` | 🔲 未开始 | — | [PLAN Wave E3](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev09) | 防作弊门禁与快捷命令统一 |
| `PR-EV10`: 多机实卡标定与缺失基线固化 (`=PR-NB04`) | 🔲 未开始 | — | [PLAN Wave E4](PLAN-EVAL-CAPABILITY-EXPANSION.md#pr-ev10) | 固化 `couture`/`jev`/`GenTex`/`Dynamic4D` 基线 |

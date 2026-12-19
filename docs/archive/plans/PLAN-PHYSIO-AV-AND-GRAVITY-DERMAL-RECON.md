---
type: Implementation
title: "PLAN-PHYSIO-AV-AND-GRAVITY-DERMAL-RECON: SYN-RFC-0083 副语言发声、Audio-to-Physio、无重力静止态反解与妆容解耦实施计划"
description: "SYN-RFC-0083 (PhysioAV-GravRecon-v1) 的 4 阶段 4 原子 PR 实施计划（synapse Tier Q1 单仓闭环 PR-AV00..04），涵盖 48 kHz AudioSampleClock 锁相声学-生理反演器、11 区四面体固定点逆向无重力静止态求解器（含 Exit 62 发散熔断）、三层妆容-裸肤频谱色度解耦器（Fitzpatrick I-VI 公平性）、可选第 43 项 dervgen_serving 服务 nonverbal_audio_synth（SPDX 商用防火墙 + 无权重 Exit 30 fail-closed）、CLI/Stage #40 与 PhysioAV-GravBench-v1 12 例零 CDN 评测看板。"
tags: [synapse, plan, rfc0083, audio_physio, nonverbal_audio, respiration, gravity_inversion, rest_pose, makeup_decoupling, serving, benchmark]
status: completed
created_date: "2026-12-11"
last_revised: "2026-12-11"
stale_after: "2027-06-11T00:00:00Z"
related_repos: [synapse, aether, fulgur, anima, caelum-core, foundary, asset-forge]
sources:
  - "SYN-RFC-0083-NONVERBAL-AUDIO-TO-PHYSIO-AND-GRAVITY-FREE-DERMAL-RECON.md"
  - "SYN-RFC-0081-INVERSE-MUSCLE-SOFT-TISSUE-AND-SUBDERMAL-DETAIL-RECON.md"
  - "SYN-RFC-0082-ORAL-AURICULAR-AND-3D-FACIAL-BODY-HAIR-RECON.md"
  - "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
---

# PLAN-PHYSIO-AV-AND-GRAVITY-DERMAL-RECON: `SYN-RFC-0083` 副语言声画锁相、无重力反解与妆容解耦实施计划 (`PR-AV00 ~ PR-AV04`)

- **关联规范**: [SYN-RFC-0083 (PhysioAV-GravRecon-v1)](../../SYN-RFC-0083-NONVERBAL-AUDIO-TO-PHYSIO-AND-GRAVITY-FREE-DERMAL-RECON.md)
- **前置已封板基线**: [SYN-RFC-0080](../../SYN-RFC-0080-EXTREMITY-FOOT-ANKLE-NAIL-AND-MULTI-FINGER-SKIN-RECON.md) · [SYN-RFC-0081](../../SYN-RFC-0081-INVERSE-MUSCLE-SOFT-TISSUE-AND-SUBDERMAL-DETAIL-RECON.md) · [SYN-RFC-0082](../../SYN-RFC-0082-ORAL-AURICULAR-AND-3D-FACIAL-BODY-HAIR-RECON.md) · [SYN-RFC-0072](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md)
- **下游跨仓衔接**: 生态 `all-overview/rfcs/0134-autonomic-neuromuscular-respiratory-and-nonverbal-av-coupling.md`、`0135-mutual-soft-tissue-gravity-redistribution-and-dermal-memory.md` 与 `0141` 底座（本计划严守 Tier Q1 单仓闭环，**零修改** `aether`/`fulgur`/`anima`/`caelum-core`/`foundary` 生产代码）
- **治理红线**: `1 PR = 1 Repo` · 总计 **4 个实现/文档 PR**（`<= 12` PRs）· 单文件严格 `<= 800 LOC` · `mypy --strict` 零告警 · 5-Tier Import DAG 零环零越层 · `NEG-AV83-01 ~ NEG-AV83-06` 全量自动化门禁

> **写作说明**：本计划中尚未新建的未来代码/测试/基准路径采用反引号标示，仅对仓内已存在文件使用相对 Markdown 链接，确保 `scripts/check_doc_links.py` 始终保持 `0 broken`。

---

## 1. 实仓基线与复用锚点 (`origin/main @ 33d6b10`)

| 模块域 | 已核实真实文件 | 本计划复用与增量策略 |
|---|---|---|
| 错误与退出码 | [`python/synapse/errors.py`](../../../python/synapse/errors.py) | 直接复用 `ExitCode`（`0/10/20/30/40/62`）、`ContractValidationError (10)`、`AssetNotFoundError (20)`、`BackendUnavailableError (30)`、`QualityGateError (40)`、`PhysicsSolverError (62)` |
| 11 区软组织契约 | [`python/synapse/recon/muscle_detail/contracts.py`](../../../python/synapse/recon/muscle_detail/contracts.py) · [`templates.py`](../../../python/synapse/recon/muscle_detail/templates.py) | 复用 11 区 `TissueZoneId` 与 `build_canonical_tissue_zones()` 参数（刚度/密度/泊松比），在 `recon/gravity_dermal/` 构建四面体逆向静力平衡求解器 |
| 5-Tier DAG 与架构卫士 | [`tools/import_dag_guard.py`](../../../tools/import_dag_guard.py) · [`tools/architecture_hygiene_guard.py`](../../../tools/architecture_hygiene_guard.py) · [`tools/wire_guard.py`](../../../tools/wire_guard.py) | 在 `TIER_MAP` 注册 `"audio_physio": 2`；新增 `_check_syn_rfc_0083_physio_av_contracts()` 校验契约、Stage #40、Serving #43 与 12 例基准清单 |
| CLI / Stage / Schema | [`python/synapse/cli/_app.py`](../../../python/synapse/cli/_app.py) · [`_recon_parsers.py`](../../../python/synapse/cli/_recon_parsers.py) · [`_recon_dispatch.py`](../../../python/synapse/cli/_recon_dispatch.py) · [`python/synapse/pipeline/stages/human_detail.py`](../../../python/synapse/pipeline/stages/human_detail.py) · [`schemas/job_bundle.v1.0.schema.json`](../../../schemas/job_bundle.v1.0.schema.json) | 新增独立 CLI 子树 `synapse audio-physio extract|synth` 与 `synapse recon invert-gravity|decouple-makeup`；在 `stages/human_detail.py` 注册第 **40** 个 Stage `physio_av_gravity_dermal` |
| `dervgen_serving` 侧车 | [`python/dervgen_serving/schemas.py`](../../../python/dervgen_serving/schemas.py) · [`_adapters/embed_registry.py`](../../../python/dervgen_serving/_adapters/embed_registry.py) · [`python/synapse/bridge/_foundary_models.py`](../../../python/synapse/bridge/_foundary_models.py) · [`python/synapse/models/profiles.py`](../../../python/synapse/models/profiles.py) | 增量注册第 **43** 项服务 `nonverbal_audio_synth`（SPDX `Apache-2.0` 商用净室 + 缺权重严格 `Exit 30` / HTTP `503` fail-closed，严禁输出伪正弦波），通过辅助模块避免触碰 `profiles.py` legacy LOC 棘轮 |
| 零 CDN 评测看板 | [`python/synapse/io/report_kit.py`](../../../python/synapse/io/report_kit.py) | 统一输出 `PhysioAV-GravBench-v1` 的 `summary.json` 与零 CDN HTML 报告 |

---

## 2. 原子 PR 拓扑与推进波次 (`PR-AV00 ~ PR-AV04`)

```mermaid
flowchart LR
    AV00["PR-AV00 (docs)\n本实施计划 + docs/index.md 注册"] --> AV01["PR-AV01 (Tier 2 Core)\nsynapse.audio_physio (DSP 锁相反演)\n+ synapse.recon.gravity_dermal (无重力反解 + 妆容解耦)\n+ NEG-AV83-01..05 单测"]
    AV01 --> AV02["PR-AV02 (Tier 3/4 + Serving)\ndervgen_serving #43 nonverbal_audio_synth\n+ CLI + Stage #40 + wire_guard\n+ PhysioAV-GravBench-v1 (12 例) + justfile"]
    AV02 --> AV03["PR-AV03 (docs seal)\nSYN-RFC-0083 -> Implemented\n+ 40 Stage / 43 Serving / 56 Recipe SSOT 同步"]
```

---

## 3. 分阶段 PR 详细清单

### `PR-AV00`：`docs(plan)` 实施计划与索引注册
- **交付**：本计划文档 `docs/PLAN-PHYSIO-AV-AND-GRAVITY-DERMAL-RECON.md`，同步登记至 [`docs/index.md`](../../index.md) 与 [`docs/plans-and-audits-index.md`](../../plans-and-audits-index.md)。
- **门禁**：`python3 scripts/check_doc_links.py` 0 broken。

### `PR-AV01`：`feat(physio-av)` Tier 2 核心算法与 `NEG-AV83-01..05` 单测
- **子模块 A：`python/synapse/audio_physio/`**（Tier 2，注册 `"audio_physio": 2` 于 `tools/import_dag_guard.py`）：
  - `contracts.py`（`<= 400 LOC`）：`AudioClockSpec`、`NonverbalTagEvent`、`AutonomicPhysioFrame`、`AutonomicPhysioTrack`（含 `sample_rate_hz=48000`、`clock_locked`、`sync_drift_ms`、JSON/NPZ 无 pickle 序列化与 `RFC 0134` wire dict 导出）及 `NonverbalAudioSynthSpec`。
  - `extractor.py`（`<= 600 LOC`）：纯确定性 NumPy DSP（零网络依赖、零重量级强制依赖）：
    - 48 kHz 抗混叠重采样与 `RationalTime` 锁相校验（`clock_locked=False` 触发 `QualityGateError (40)`）；
    - `2–8 kHz` 高频气动噪声能量 + 谱平坦度 + 低频气流包络过零追踪 → `respiration_rate_hz`、`inhale_duty_ratio`、`breath_depth`、`thoracic_sternum_lift_m`、`abdominal_diaphragm_expand`；
    - 自相关/YIN `F0` 基频 + HNR 谐波噪声比 → 严格区分纯气声喘息 vs 带声带振动叹息/呻吟（`vocal_effort`、`larynx_vertical_shift_mm`、`scm_neck_tension`、`jaw_breath_aperture`）；
    - F0 jitter + 振幅 shimmer → 面部/唇部微颤 `tremor_intensity`；
    - `verify_audio_physio_track()` 与 `evaluate_breath_and_voicing_separability()` 强校验 `NEG-AV83-01`（过零误差 `<= 12 ms`）与 `NEG-AV83-02`（气声 vs 声带 AUC `>= 0.92`）。
- **子模块 B：`python/synapse/recon/gravity_dermal/`**（Tier 2）：
  - `contracts.py`（`<= 380 LOC`）：`TetraSoftBodyMesh`、`GravityInversionConfig`、`PostureForwardCheck`、`GravityFreeRestPosePack`、`MakeupDecoupleConfig`、`MakeupDecouplePack`（含三层 RGBA、裸肤毛孔法线/血红蛋白层、转移/溶解系数与皮肤印记种子掩码）。
  - `gravity_inversion.py`（`<= 550 LOC`）：
    - 基于 11 区 `TissueZoneId` 刚度/泊松比的向量化 Neo-Hookean / Corotational 四面体静力平衡前向求解器 $\mathcal{F}(\mathbf{X}_0, \mathbf{g})$（纯 NumPy 稀疏共轭梯度/阻尼牛顿步，含固定锚点与体素体积守恒）；
    - 固定点逆向反解迭代 $\mathbf{X}_0^{(k+1)} = \mathbf{X}_0^{(k)} + \omega (\mathbf{X}_{\text{scan}} - \mathcal{F}(\mathbf{X}_0^{(k)}, \mathbf{g}_{\text{stand}}))$，严格校验 $\det(\mathbf{D}_m) > 0$，发生发散、非有限值或四面体反转时立即抛出 `PhysicsSolverError`（**退出码 `62`**，`NEG-AV83-03`）；
    - 自动运行站立 `(0, -9.81, 0)`、仰卧 `(0, 0, -9.81)`、侧卧 `(+9.81, 0, 0)` 三体位前向校验，强制检查站姿闭环 `RMSE <= 0.6 mm`、仰卧/侧卧质心沿重力轴单调偏移与体积漂移 `< 3%`（`NEG-AV83-04`）。
  - `makeup_decouple.py`（`<= 520 LOC`）：
    - 消费面部观测 RGB + 语义区域掩码（唇、眼周、底妆区、无妆参照区），按肤色色度流形与高频毛孔能量先验将观测图分解为裸肤层 + `lipstick_rgba` + `eye_makeup_rgba` + `foundation_rgba` + 裸肤毛孔高频法线 + 初始皮肤印记种子掩码；
    - 强制验证物理 Alpha 合成重建 `PSNR >= 34 dB` 与 Fitzpatrick I–VI 6 阶素颜样本误检覆盖率 `< 3%`（`NEG-AV83-05`）。
- **测试**：`tests/test_audio_physio_extractor.py`、`tests/test_gravity_inversion.py`、`tests/test_makeup_decouple.py`（覆盖 `NEG-AV83-01..05` 正例与负例拦截）。
- **门禁（`ubuntu24`）**：`just py-lint && just py-typecheck && just py-test tests/test_audio_physio_extractor.py tests/test_gravity_inversion.py tests/test_makeup_decouple.py -q`。

### `PR-AV02`：`feat(physio-av)` Serving #43、CLI、Stage #40、`wire_guard` 与 `PhysioAV-GravBench-v1`
- **第 43 项 `dervgen_serving` 适配（`NEG-AV83-06`）**：
  - 新增 `python/dervgen_serving/_adapters/audio_physio.py`（`NonverbalAudioSynthAdapter`，`service_name="nonverbal_audio_synth"`, `license_id="Apache-2.0"`, `commercial_allowed=True`，校验副语言标签、强制商用防火墙、无真实权重严禁合成正弦波直接抛出 `ServiceWeightsUnavailableError` / `Exit 30`）；
  - 在 `synapse/models/_rfc0129_profiles.py` 增量提供 `build_nonverbal_audio_synth_profile()` 并注册至 `profiles.py`、`bridge/_foundary_models.py`、`dervgen_serving/schemas.py`、`embed_registry.py`，同步更新 `test_foundary_client_hardening.py` 与 `test_v8_rfc0128_and_foundary_catalog.py`（`42 -> 43`）。
- **Tier 4 CLI & Stage #40**：
  - 新增 `python/synapse/cli/_audio_physio.py`（`synapse audio-physio extract|synth --json`）与 `python/synapse/cli/_recon_gravity_dermal.py`（`synapse recon invert-gravity|decouple-makeup --json`），挂载至 `_app.py` / `_recon_parsers.py` / `_recon_dispatch.py`；
  - 在 `python/synapse/pipeline/stages/human_detail.py` 注册第 **40** 个 Stage `physio_av_gravity_dermal`，同步 `stages/__init__.py` 与 `schemas/job_bundle.v1.0.schema.json`。
- **Tier 3 基准与 `wire_guard`**：
  - 新增 `python/synapse/bench/physio_av_grav_bench.py` 与 `benchmarks/physio_av_grav_bench/{manifest.json, evaluate.py, README.md}`（12 例：4 组副语言波形 + 4 组软组织站/卧体模 + 4 组跨 Fitzpatrick I–VI 有妆/素颜用例，输出 `summary.json` + 零 CDN HTML 看板）；
  - 在 `justfile` 新增 `physio-av-grav-bench-fast` 与 `physio-av-grav-bench-replay`；
  - 在 `tools/_wire_guard_horizons.py` / `tools/wire_guard.py` 新增 `_check_syn_rfc_0083_physio_av_contracts()`；
  - 新增 `tests/test_physio_av_cli_serving_and_stage.py` 与 `tests/test_physio_av_grav_bench.py`。
- **门禁（`ubuntu24`）**：`just py-lint && just py-typecheck && just physio-av-grav-bench-fast && just py-test tests/test_audio_physio_extractor.py tests/test_gravity_inversion.py tests/test_makeup_decouple.py tests/test_physio_av_*.py tests/test_commercial_firewall_e2e.py tests/test_foundary_client_hardening.py tests/test_v8_rfc0128_and_foundary_catalog.py -q`。

### `PR-AV03`：`docs(rfc)` 封板 `SYN-RFC-0083` 与 SSOT 计数同步
- 将 `SYN-RFC-0083` 晋升为 `Implemented`、封板本计划台账，同步 live 计数（`40` Stage / `43` Serving 服务 / `56` `justfile` 配方）至 `AGENTS.md`、`ARCHITECTURE.md`、`README.md`、`docs/IMPLEMENTATION_PLAN.md`、`docs/index.md`、`docs/plans-and-audits-index.md`、`.agents/skills/synapse-serving/SKILL.md`。

---

## 4. 追踪台账

| PR | 状态 | 范围 | 验收证据 |
|---|:---:|---|---|
| `PR-AV00` | ✅ 已合入 (`#605`) | 实施计划与索引注册 | `check_doc_links.py` 152 files 0 broken |
| `PR-AV01` | ✅ 已合入 (`#606`) | `synapse.audio_physio` + `synapse.recon.gravity_dermal` + `NEG-AV83-01..05` | `ubuntu-dev2` `py-lint` / `mypy --strict` / 22/22 PASS |
| `PR-AV02` | ✅ 已合入 (`#607`) | Serving #43 + CLI + Stage #40 + `wire_guard` + `PhysioAV-GravBench-v1` (12/12) | `ubuntu-dev2` `py-lint` / `mypy --strict` (537 files) / `physio-av-grav-bench-fast` 12/12 / 70/70 PASS |
| `PR-AV03` | ✅ 已封板 | `SYN-RFC-0083 -> Implemented` & 40 Stage / 43 Serving / 56 Recipe SSOT 同步 | `check_doc_links.py` + `py-lint` |

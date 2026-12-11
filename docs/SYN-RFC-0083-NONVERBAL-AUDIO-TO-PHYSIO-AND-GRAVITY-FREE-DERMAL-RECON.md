---
type: RFC
rfc_id: "SYN-RFC-0083"
rfc_status: Implemented
title: "SYN-RFC-0083: 副语言非语言发声合成、Audio-to-Physio 生理曲线反推与无重力静止态/妆容解耦重建规范 (PhysioAV-GravRecon-v1)"
description: "在 synapse Tier Q1 仓内建立面向生态 RFC 0134 与 RFC 0135 的离线 AI 合成、逆向反演与评测规范：包含可控副语言音频（喘息/叹息/倒吸气/呻吟/吞咽）合成与 Audio-to-Physio 48 kHz 锁相生理驱动曲线提取、基于逆向 XPBD/FEM 从站姿扫描反解无重力静止态四面体参考构型（消除卧姿双倍重力穿帮）、裸肤与妆容（口红/睫毛膏/底妆）分层解耦贴图重建，以及 PhysioAV-GravBench-v1 自动化评测门禁。"
tags: [synapse, rfc, audio_physio, nonverbal_audio, paralinguistic, respiration, spasm, gravity_inversion, rest_pose, makeup_decoupling, dermal_memory, benchmark]
status: active
created_date: "2026-12-11"
last_revised: "2026-12-11"
author: "DervGen Digital Human Reconstruction & Audio-Visual Team ([gemini4-neon])"
stale_after: "2028-12-11T00:00:00Z"
related_repos: [synapse, aether, fulgur, anima, caelum-core, foundary, asset-forge]
sources:
  - "SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md"
  - "SYN-RFC-0081-INVERSE-MUSCLE-SOFT-TISSUE-AND-SUBDERMAL-DETAIL-RECON.md"
  - "SYN-RFC-0082-ORAL-AURICULAR-AND-3D-FACIAL-BODY-HAIR-RECON.md"
---

# SYN-RFC-0083: 副语言非语言发声合成、Audio-to-Physio 生理曲线反推与无重力静止态/妆容解耦重建规范 (`PhysioAV-GravRecon-v1`)

- **RFC 编号**: `SYN-RFC-0083`（仓内算法与评测规范，对接生态跨仓标准 `all-overview/rfcs/0134-autonomic-neuromuscular-respiratory-and-nonverbal-av-coupling.md` 与 `0135-mutual-soft-tissue-gravity-redistribution-and-dermal-memory.md`）
- **状态**: `Implemented`（Tier Q1 单仓闭环已封板：`#596` / `#605` / `#606` / `#607`）
- **创建日期**: `2026-12-11`
- **最后修订**: `2026-12-11 (v1.1 — 全部 4 阶段实装、Stage #40、Serving #43 与 PhysioAV-GravBench-v1 12/12 全绿封板)`
- **发起方**: DervGen 数字人重建与视听算法组 (`[gemini4-neon]`)
- **前置协同规范**: [SYN-RFC-0072 (人脸 PBR 贴图与 GNM-v3)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [SYN-RFC-0081 (逆向肌群与软组织重建)](SYN-RFC-0081-INVERSE-MUSCLE-SOFT-TISSUE-AND-SUBDERMAL-DETAIL-RECON.md) · [SYN-RFC-0082 (口腔/耳廓与微毛发重建)](SYN-RFC-0082-ORAL-AURICULAR-AND-3D-FACIAL-BODY-HAIR-RECON.md)
- **关联仓库**: `synapse`（Tier Q1 单仓主施工仓，含 `dervgen_serving` 无状态侧车可选推理路由）；下游消费 `aether`、`fulgur`、`anima`、`caelum-core`、`asset-forge`（通过 `RFC 0134 / 0135` 衔接）

---

## §0. 仓内就绪状态与实核缺口 (`As-Built Reality · 2026-12-11`)

经 `synapse`（`35ce91f`）源码实核，仓内已有 42 项视觉/3D/动捕 `dervgen_serving` 服务、人脸去光照与肌群软组织重建规划（`SYN-RFC-0072 / 0080 / 0081 / 0082`），但对接 `RFC 0134` 与 `RFC 0135` 的离线算法侧存在 **3 大明确缺口**：

| 能力域 | 当前实装 (`As-Built`) | 实核核心缺口 (`Gap`) |
|---|---|---|
| **1. 副语言发声与 `Audio-to-Physio`** | `dervgen_serving` 42 项服务全为视觉/几何/动捕模型；`RFC 0120` 侧重口语台词 `Whisper` 15-Viseme | **零非语言发声（喘息/叹息/倒吸气/呻吟/吞咽）合成适配**；缺少从任意 `48 kHz` 真人录音或合成音频中反推连续生理曲线（呼吸相位、气息噪声比、基频 `F0`、喉结位移、鼻翼/唇颌微张、颈部肌张力与面部微颤）的确定性提取器 |
| **2. 无重力静止态反解 (`Gravity-Free Rest Pose`)** | 人体与人脸网格重建均直接导出 1g 站姿扫描构型 | 缺乏逆向软体静力平衡求解器：将站姿扫描直接喂给 `fulgur` `SoftTissueXPBDPass` 会出现站立“双倍下垂”与仰卧/侧卧软组织重力方向失真 |
| **3. 裸肤与妆容解耦及压痕先验** | `face_tex/delight_pbr.py` 输出单一合并 `albedo` / `roughness` | 将口红、眼线/睫毛膏与粉底烘死在表皮反照率中，导致运行时无法执行泪水花妆、口红转印或出汗显露底妆下真实毛孔与潮红 |

---

## §1. 摘要与端到端架构 (Summary & Architecture)

本 RFC 严格遵循 `synapse` 5-Tier Import DAG 与 Tier Q1 仓内隔离原则（不提前修改 `aether` / `fulgur` / `anima`，全部输出均采用规范 JSON/NPZ/EXR 契约并在纯 CPU + Colab GPU 独立可测），设立三大正交子管线：

```mermaid
flowchart TB
    subgraph SUB_A["子管线 A: 副语言发声与 Audio-to-Physio (Tier 2: synapse.audio_physio)"]
        WAV["48 kHz 真人录音 / 副语言时序脚本\n([breath_in] [pant] [gasp] [sigh] [groan] [swallow])"]
        TTS["可选 dervgen_serving 侧车: nonverbal_audio_synth\n(SPDX 商用防火墙 + 缺权重 Exit 30 Fail-Closed)"]
        DSP["确定性声学-生理反演器 (NumPy / SciPy 懒加载)\nF0 基频 + HNR 气息噪声比 + 气流包络 + 节拍过零"]
        OUT_A["AutonomicPhysioTrack (.json / .npz)\n48 kHz AudioSampleClock 锁相 -> 60/120 Hz 生理曲线"]
    end

    subgraph SUB_B["子管线 B: 无重力静止态反解 (Tier 2: synapse.recon.gravity_dermal)"]
        SCAN["站姿 1g 人体扫描网格 + 11 区 TissueZoneSpec"]
        INV["逆向 XPBD/FEM 不动点迭代反解器\nX_rest = argmin ||Sim_1g(X_rest) - X_scan||"]
        OUT_B["GravityFreeRestPosePack (.npz / .json)\n含站姿 1g 回放校验 RMSE <= 0.6 mm + 仰卧前向预测"]
    end

    subgraph SUB_C["子管线 C: 妆容-裸肤解耦重建 (Tier 2: synapse.recon.gravity_dermal)"]
        FACE["FacialPBRPack / 肖像多视角 + 面部语义掩码"]
        SEP["分层色度-频谱解耦器\n裸肤 OpenPBR (毛孔/血红蛋白) vs 口红/眼妆/底妆 RGBA 层"]
        OUT_C["MakeupDecouplePack (.exr / .png)\n含溶解度/转印系数 + 初始皮肤印记种子掩码"]
    end

    subgraph BENCH["Tier 3 评测: PhysioAV-GravBench-v1 (NEG-AV83-01..06)"]
        EV["纯 CPU 快检 (< 25 s) + Colab GPU 实权验算\nCLI 纯 --json 输出 + 确定性退出码 (0/10/20/30/40/62)"]
    end

    WAV --> DSP
    WAV -. "可选文本/标签合成" .-> TTS --> DSP
    DSP --> OUT_A --> EV
    SCAN --> INV --> OUT_B --> EV
    FACE --> SEP --> OUT_C --> EV
```

### 仓内模块边界与代码纪律
- **Tier 2 核心算法**：`python/synapse/audio_physio/`（声学特征反演、非对称呼吸相位追踪、声画锁相导出）与 `python/synapse/recon/gravity_dermal/`（无重力静止态逆向求解器、妆容-裸肤解耦器）；
- **Tier 3 评测基准**：`python/synapse/bench/physio_av_grav_bench.py`；
- **Tier 4 CLI & Stage**：`synapse audio-physio extract|synth`、`synapse recon invert-gravity`、`synapse recon decouple-makeup`（全支持 `--json` 纯 stdout 与确定性退出码 `0 / 10 / 20 / 30 / 40 / 62`）；
- **可选无状态推理侧车**：`python/dervgen_serving/` 仅按需新增第 43 项服务 `nonverbal_audio_synth`，受 Go `foundary` 调度与 `VRAMBudgetManager` LRU 管控，无权重直接 `Exit 30` fail-closed（严禁合成伪音频假绿）。

---

## §2. 核心技术规约 (Core Specifications)

### 2.1 副语言发声合成与 `Audio-to-Physio` 锁相曲线反推 (`synapse.audio_physio`)

1. **输入契约与时间基锁相**：
   - 强制校验采样率（标准 `48000 Hz`，其他采样率经多相抗混叠重采样并记录 `RationalTime` 映射），输出帧与 `AudioSampleClock` 精确绑定（含 `sample_index`、`sample_rate_hz`、`clock_locked` 与实测 `sync_drift_ms`）；
   - 当启用可选 `nonverbal_audio_synth` 神经推理时，仅允许通过 SPDX 商用白名单（`Apache-2.0 / MIT / BSD`）且支持副语言控制标签（`[breath_in]`、`[breath_out]`、`[pant]`、`[gasp]`、`[sigh]`、`[groan]`、`[swallow]`）的开源模型权重；`--commercial-only` 下自动阻断非商用音频权重（`Exit 10`）。
2. **多维度生理通道反演（纯确定性 DSP，零网络依赖，CPU 即可运行）**：
   - **呼吸与气流通道**：通过高频气动噪声谱（`2–8 kHz` 短时能量与谱平坦度）配合低频包络过零检测，自动切分吸气/呼气/倒吸气段并反推连续 `respiration_rate_hz`（`0.15–2.5 Hz`）、`inhale_duty_ratio`、`breath_depth`、`thoracic_sternum_lift_m` 与 `abdominal_diaphragm_expand`；
   - **声带与咽喉通道**：结合自相关/YIN `F0` 基频估计与谐波噪声比（HNR），区分纯气声喘息（低 HNR）与带声带振动呻吟/叹息（高 HNR），输出 `vocal_effort`、`larynx_vertical_shift_mm`（高音/吞咽上提、低沉叹息下沉）、`scm_neck_tension`（胸锁乳突肌绷紧）与 `jaw_breath_aperture`；
   - **微颤与自主状态估计**：通过基频微扰（jitter）与振幅微扰（shimmer）估计声带紧张与面部/唇部微颤 `tremor_intensity`，驱动 `RFC 0134` `AutonomicPhysioState` 与 `FacialRigLogic`。

### 2.2 站姿扫描反解无重力静止态 (`invert_gravity_rest_pose`)

1. **物理数学公式**：
   - 已知 1g 站姿观测四面体节点位置 $\mathbf{X}_{\text{scan}}$、质量矩阵 $\mathbf{M}$ 与 11 区 `TissueZoneSpec` 刚度/泊松比参数，求无重力静止参考构型 $\mathbf{X}_0$ 使得在 1g 重力 $\mathbf{g}_{\text{stand}} = (0, -9.81, 0)\text{ m/s}^2$ 下前向静力平衡解 $\mathcal{F}(\mathbf{X}_0, \mathbf{g}_{\text{stand}}) = \mathbf{X}_{\text{scan}}$；
   - 采用固定点迭代（Fixed-Point Inverse Equilibrium）：
     $$\mathbf{X}_0^{(k+1)} = \mathbf{X}_0^{(k)} + \omega \big(\mathbf{X}_{\text{scan}} - \mathcal{F}(\mathbf{X}_0^{(k)}, \mathbf{g}_{\text{stand}})\big), \quad \omega \in (0.4, 0.8]$$
   - 配合体素四面体正定雅可比投影（$\det(\mathbf{D}_m) > 0$，复用 `@aether//geo` 算子或纯 NumPy 稀疏求解回退），通常 `8–15` 步收敛至残差 `RMSE <= 0.3 mm`。
2. **多体位物理自洽验证**：
   - 导出 `gravity_free_rest_positions` 后，同一网格分别施加站立 `g=(0,-9.81,0)`、仰卧 `g=(0,0,-9.81)` 与侧卧 `g=(±9.81,0,0)` 进行前向稳态校验：站立必须精准还原原扫描（杜绝双倍下垂），仰卧/侧卧须呈现自然的面颊/胸腹/臀部摊平与重力方向体积守恒（$\Delta V/V_0 < 3\%$）；求解器若发散按 `AGENTS.md` 返回确定性退出码 **`62`**。

### 2.3 妆容-裸肤分层解耦与皮肤印记种子提取 (`decouple_makeup_layers`)

1. **三层独立分解（对齐 `RFC 0135 §3.3` `MakeupTransferLayerIR`）**：
   - 消费 `FaceTex` 面部语义掩码（眼周/睫毛根部、上下唇、面颊底妆区）与去光照贴图，基于肤色色度流形与高频毛孔能量先验将观测图分解为：
     - **裸肤基底层**：恢复被粉底平滑掩盖的微毛孔高频法线与基础血红蛋白分布（与无妆区域统计对齐）；
     - **唇妆层 (`lipstick_rgba`)**：提取高饱和口红色度与 alpha 覆盖度，附带默认油脂转移系数 `transfer_coeff`；
     - **眼妆层 (`eye_makeup_rgba`)**：分离眼线/眼影/睫毛膏暗色素层，附带水溶/油溶扩散系数；
     - **底妆遮瑕层 (`foundation_rgba`)**：分离均匀粉底遮盖率，保证运行时出汗溶蚀后能露出真实裸皮。
2. **持久印记兼容**：严格遵循 Fitzpatrick I–VI 肤色公平性约束，避免将深肤色或自然痣/雀斑/红血丝误判为妆容剥离。

---

## §3. 负面不变量与独立评测基准 (`PhysioAV-GravBench-v1` · `NEG-AV83-01 ~ NEG-AV83-06`)

| 编号 | 名称 | 强制不变量 | 违例退出码 |
|---|---|---|---|
| `NEG-AV83-01` | **高频喘息相位与锁相精度** | 在 `0.25 -> 2.5 Hz` 合成及真人喘息测试音频上，提取的呼吸节拍过零误差 `<= 12 ms`（`< 1 frame @ 60fps`），`clock_locked` 为 `false` 时强制拒收 | `40` |
| `NEG-AV83-02` | **气声 vs 声带发声可分性** | 纯气声喘息与带声带振动叹息/呻吟的 `vocal_effort` / `HNR` 分离 AUC `>= 0.92`，严禁常量输出或仅靠音量阈值冒充 | `40` |
| `NEG-AV83-03` | **无重力反解闭环精度与发散熔断** | 反解构型施加站立 `1g` 回放与原扫描顶点 `RMSE <= 0.6 mm`，全四面体 `det(D_m) > 0`；迭代发散或反转四面体必须立即中止并返回退出码 `62` | `62` |
| `NEG-AV83-04` | **仰卧/侧卧重力再分布单调性** | 施加仰卧重力后软组织质心沿重力轴偏移方向 100% 物理正确且总体积漂移 `< 3%` | `40` |
| `NEG-AV83-05` | **妆容解耦重建守恒与肤色公平** | 裸肤层 + 妆容层按 Alpha 物理合成后还原原观测图 `PSNR >= 34 dB`；无妆素颜样本在 Fitzpatrick I–VI 6 阶肤色下误检妆容覆盖率均 `< 3%` | `40` |
| `NEG-AV83-06` | **商用净室与无权重 Fail-Closed** | `--commercial-only` 下禁止加载非商用音频/视觉权重（`Exit 10`）；`nonverbal_audio_synth` 缺真实权重严禁输出合成正弦波假绿（必退 `30`） | `10 / 30` |

`PhysioAV-GravBench-v1` 首批构建 12 组确定性基准用例（4 组多速率呼吸/喘息/叹息/吞咽波形、4 组标准软组织体模站姿-仰卧-侧卧真值对、4 组跨 Fitzpatrick 肤色有妆/素颜合成与真值对），纯 CPU 快检 `< 25 s`（`ubuntu24`），并支持 Colab GPU 实权扩展。

---

## §4. 分阶段实施路线图与独立性说明

> 本 RFC **可完全独立于生态 `RFC 0134 / 0135` 并行开展**（与 `SYN-RFC-0080..0082` 同属 Tier Q1 单仓闭环，互不阻塞）：

- **Phase 1（`Audio-to-Physio` 纯 DSP 反演器）**：落地 `python/synapse/audio_physio/`（`F0`/HNR/气流包络/呼吸相位/喉结/微颤提取 + `AudioSampleClock` 导出）与 `NEG-AV83-01, 02`。
- **Phase 2（无重力静止态逆向求解器）**：落地 `python/synapse/recon/gravity_dermal/gravity_inversion.py`（固定点逆向 XPBD/FEM + 正定雅可比校验 + `Exit 62` 熔断）与 `NEG-AV83-03, 04`。
- **Phase 3（妆容-裸肤分层解耦器）**：落地 `python/synapse/recon/gravity_dermal/makeup_decouple.py`（三层色度-毛孔频谱分离 + Fitzpatrick 公平性校验）与 `NEG-AV83-05`。
- **Phase 4（可选副语言合成侧车与 `PhysioAV-GravBench-v1`）**：落地 `nonverbal_audio_synth` 无状态 `dervgen_serving` 适配（`Exit 30` fail-closed）、CLI 子命令与 12 例全量评测报告。

---

## §5. 追踪矩阵

| 阶段 | 状态 | 核心产出 | 验证门禁 |
|---|:---:|---|---|
| `AV83-P0` | ✅ 已合入 (`#596`, `#605`) | `SYN-RFC-0083` 规范与 4-PR 实施计划定案 | `check_doc_links.py` 0 broken |
| `AV83-P1` | ✅ 已合入 (`#606`) | `synapse.audio_physio` 48 kHz 锁相声学-生理反演器 | `NEG-AV83-01, 02` 全绿 |
| `AV83-P2` | ✅ 已合入 (`#606`) | `synapse.recon.gravity_dermal` 无重力静止态逆向 FEM 求解器 (`Exit 62`) | `NEG-AV83-03, 04` 全绿 |
| `AV83-P3` | ✅ 已合入 (`#606`, `#607`) | 妆容-裸肤解耦器 + Serving #43 `nonverbal_audio_synth` + CLI + Stage #40 + `PhysioAV-GravBench-v1` (12/12) | `NEG-AV83-05, 06` & 70/70 全绿 |

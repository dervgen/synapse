---
type: Design
design_id: "SYN-0075-HYMOTION"
title: "DESIGN: Tencent HY-Motion 1.0 Text-to-Motion 编解码、合规防火墙、无状态 GPU 侧车、GNM 躯首融合与 Clean-Room SSAE 详细设计"
description: "承接 SYN-RFC-0075 (v1.1) 与 REVIEW-PR416 改进决议，定义 Tencent HY-Motion 1.0 (1.0B / 0.46B-Lite) 在 synapse 内的完整工程架构：EU-27/UK/KR 与无条件反蒸馏防火墙 (NEG-HM01)、纯 NumPy 201 维 o6dp 编解码与零滑步 IK、dervgen_serving 两阶段顺序卸载侧车 (NEG-HM02/05)、ComposableHuman + GNM Head 单权颈首 GLB 融合及 5-Tier DAG 合规的 Clean-Room SSAE / MotionBench-v1.1 评测闭环。"
tags: [synapse, design, hy_motion, motion_generation, text_to_motion, smpl22, kinematics, glb, gnm, ssae, license, serving, benchmark]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2028-12-09T00:00:00Z
related_repos: [synapse]
sources:
  - resource: "SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md"
    title: "SYN-RFC-0075 (v1.1): HY-Motion 1.0 Text-to-Motion 互操作规范"
  - resource: "REVIEW-PR416-HY-MOTION-INTEGRATION.md"
    title: "REVIEW-PR416: PR #416 深度拆解与架构评审报告"
  - resource: "DESIGN_GNM_HEAD_INTEGRATION.md"
    title: "DESIGN-SYN-0072-GNM: Google GNM-v3 人头接入详细工程设计"
---
# DESIGN-SYN-0075-HYMOTION: Tencent HY-Motion 1.0 接入详细工程设计

- **所属架构规约 (Layer A)**: [SYN-RFC-0075 (`v1.1`)](SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md)
- **前序评审依据**: [REVIEW-PR416-HY-MOTION-INTEGRATION.md](archive/audits/REVIEW-PR416-HY-MOTION-INTEGRATION.md)（修复全部 16 项发现 `RV-416-01 ~ RV-416-16`）
- **落地实施计划 (Layer C)**: [PLAN-HY-MOTION-INTEGRATION.md (`v2.0` · `PR-HM01 ~ PR-HM07`)](archive/plans/PLAN-HY-MOTION-INTEGRATION.md)
- **治理边界**: 严格遵守 `all-overview/rfcs/GOVERNANCE.md §10` **Tier Q1 单仓隔离红线**——全部代码与测试 100% 收敛于 `synapse` 仓库（零修改 `aether` / `fulgur` / `caelum-core` / `foundary` / `asset-forge`，不改 `ClosureType` 跨仓枚举）。

---

## §0 现状对齐看板 (`As-Built vs RFC Target & Active PLAN`)

> 严格遵循 `GOVERNANCE.md §9.3` 现状↔理想对齐铁律，记录 `PR-HM01 ~ PR-HM07` 全量合入及 **2026-12-09 Google Colab NVIDIA L4 (`22.03 GB`) 真权重实测** 实证结果。

| 子系统 / 能力维度 | 当前真实状态 (`As-Built`) | 真实文件映射 | 落地 PR 与实测证据 |
|---|:---:|---|---|
| **商业与反蒸馏防火墙 (`EU-27/UK/KR` + `MAU` + 溯源)** | ✅ 已实测合入 | [profiles.py](../python/synapse/models/profiles.py) · [provider_router.py](../python/synapse/orchestration/provider_router.py) · [_license_guard.py](../python/synapse/training/_license_guard.py) · [types.py](../python/synapse/recon/types.py) · [test_hymotion_license_firewall.py](../tests/test_hymotion_license_firewall.py) | `PR-HM01` (`#451`) 全栈落地并锁步通过 `test_commercial_firewall_e2e.py` |
| **纯 NumPy `o6dp` 201D 编解码与零滑步 IK** | ✅ 已实测合入 | [hymotion_codec.py](../python/synapse/recon/hymotion_codec.py) · [kinematics.py](../python/synapse/recon/kinematics.py) · [test_hymotion_o6dp_codec.py](../tests/test_hymotion_o6dp_codec.py) | `PR-HM02` (`#453`) 落地；Colab L4 真权重 `G-HM01` 对齐误差 `transl <= 2.0e-7 m`, `rot_mat <= 3.8e-6`；`foot_sliding = 0.044 cm/s`, `bone_drift = 0.0002 mm`；预留 `FlowHMR` V2M 数组编解码复用槽位 |
| **`dervgen_serving` 双路由 GPU 侧车与顺序卸载** | ✅ 已实测合入 | [schemas.py](../python/dervgen_serving/schemas.py) · [hymotion_adapter.py](../python/dervgen_serving/hymotion_adapter.py) · [studio_adapters.py](../python/dervgen_serving/studio_adapters.py) · [hymotion_worker.py](../scripts/workers/hymotion_worker.py) · [test_hymotion_serving.py](../tests/test_hymotion_serving.py) | `PR-HM03` (`#455`) 落地；Colab L4 真权重两阶段顺序卸载实测峰值 **`15.897 GB → 0.010 GB → 1.846 GB`**（远低于 L4 `22.5 GB` 预算） |
| **客户端、CLI、JobBundle Stage 与 CAS 校验** | ✅ 已实测合入 | [hymotion_client.py](../python/synapse/recon/hymotion_client.py) · [cli/_recon.py](../python/synapse/cli/_recon.py) · [stages/recon.py](../python/synapse/pipeline/stages/recon.py) · [fetch_hymotion_assets.py](../scripts/fetch_hymotion_assets.py) · [test_hymotion_cli_and_stage.py](../tests/test_hymotion_cli_and_stage.py) | `PR-HM04` (`#458`) 落地；`fetch_hymotion_assets.py --verify` 真权重 CAS 校验通过（`Mean.npy` SHA256 `a4bbe5f6...`, `Std.npy` SHA256 `6cc86d1c...`, `zero_std_dims=3`） |
| **65 骨重定向、`weights` 表情轨道与 GNM 融合** | ✅ 已实测合入 | [glb_anim_injector.py](../python/synapse/recon/glb_anim_injector.py) · [human_motion_fusion.py](../python/synapse/recon/human_motion_fusion.py) · [composable_human.py](../python/synapse/recon/composable_human.py) · [test_hymotion_composable_fusion.py](../tests/test_hymotion_composable_fusion.py) | `PR-HM05` (`#460`) 落地；6 类真权重动作全部无 `fbxsdkpy`/无 `dump_wooden` 导出 65 骨 `.glb`（`151,284 B`/clip） |
| **Clean-Room `SSAE` 与 `MotionBench-v1.1` 闭环** | ✅ 已实测合入 | [motion_ssae.py](../python/synapse/metrics/motion_ssae.py) · [motion_ssae_eval.py](../python/synapse/bench/motion_ssae_eval.py) · [motion_bench.py](../python/synapse/bench/motion_bench.py) · [motion_report.py](../python/synapse/bench/motion_report.py) · [test_hymotion_ssae_and_bench.py](../tests/test_hymotion_ssae_and_bench.py) | `PR-HM06` (`#462`) 落地；`import_dag_guard.py --check` 0 越层（`#467` 清理全仓 DAG），6 类真权重联系表 PNG 与 HTML 报告已归档 Drive（未配 VLM Key 时诚实标 `N/A`） |
| **Colab L4 真权重实测、`justfile` 门禁与 Tier Q1 裁决** | ✅ 已实测合入 | [run_hymotion_eval.py](../scripts/run_hymotion_eval.py) · [justfile](../justfile) · [test_hymotion_eval_script.py](../tests/test_hymotion_eval_script.py) | `PR-HM07` (`#463`) + 真权重 L4 实测归档至 `gdrive:dervgen/data/models/actor_dynamics/hy_motion_1_0/` 与 `gdrive:dervgen/work/yanglei/synapse/2026-12-09/hymotion-colab-l4-real/`；**Tier Q1 裁决**：全部代码维持 `synapse` 单仓隔离，暂不跨仓提升 |

### §0.1 Google Colab NVIDIA L4 真权重实测基线 (`2026-12-09`)

| 指标项 | 实测结果 (`NVIDIA L4 22.03 GB`, `PyTorch 2.14.1+cu130`) | 门禁要求 | 状态 |
|---|---|---|:---:|
| **Phase 1 文本编码峰值显存 (`Qwen3-8B bf16` + `CLIP-L`)** | **`15.897 GB`**（6 类共 `18.92s`） | `<= 22.0 GB` | ✅ |
| **顺序卸载后残余显存 (`NEG-HM05`)** | **`0.010 GB`**（释放 `99.94%`） | `< 0.10 GB` | ✅ |
| **Phase 2 DiT 峰值显存 (`HY-Motion-1.0-Lite 0.46B`, 50 步 Euler ODE)** | **`1.846 GB`**（加载 `10.21s`，单段 90f 耗时 `4.19s–4.47s`） | `<= 22.0 GB` | ✅ |
| **`G-HM01` 纯 NumPy vs 上游 PyTorch 真权重数值对齐** | `max_transl_err = 2.0e-7 m` · `max_rot_mat_err = 3.8e-6` | `<= 1e-5` | ✅ |
| **`G-HM02` 6 类均值足底滑速 / 骨长漂移** | `0.044 cm/s`（最大 `0.129 cm/s`） / `0.0002 mm`（最大 `0.00036 mm`） | `< 0.3 cm/s` / `<= 0.02 mm` | ✅ |
| **`G-HM03` 65 骨 `ComposableHuman` `.glb` 导出（零 `fbxsdkpy`/零 `dump_wooden`）** | 6/6 全部导出（`151,284 B`/clip，65 动画骨骼） | 合法 `.glb` | ✅ |

---

## §1 总体分层架构与 5-Tier Import DAG 合规边界

所有新增与改造模块严格遵守 [tools/import_dag_guard.py](../tools/import_dag_guard.py)（零新增顶级包、`tier[src] >= tier[dst]`、`synapse` 严禁依赖 `dervgen_serving`、非允许文件禁动态 `importlib.import_module(var)`）：

```mermaid
flowchart TB
    subgraph T0["Tier 0 — Foundation"]
        ERR["synapse.errors<br/>ContractValidationError(10) / AssetNotFoundError(20)<br/>BackendUnavailableError(30) / QualityGateError(40)"]
    end

    subgraph T1["Tier 1 — Shared Services (零网络 / 零 recon 导入)"]
        PROF["synapse.models.profiles<br/>ModelProfileV1 (territory/max_mau/no_distill)<br/>EU_27_ISO_CODES / HY_MOTION_EXCLUDED_TERRITORIES<br/>STUDIO_MODEL_PROFILES['hy_motion_1_0', 'hy_motion_1_0_lite']"]
        ROUT["synapse.orchestration.provider_router<br/>ProviderRouter.resolve(territory, mau_estimate, allow_restricted_community)"]
        SSAE["synapse.metrics.motion_ssae (NEW)<br/>纯函数 6 类原子 Yes/No 探针 · 严格解析器 · N/A 计分"]
    end

    subgraph T2["Tier 2 — Domain Algorithms (synapse.recon)"]
        TYP["recon/types.py<br/>MocapKinematics (+provenance, +license_id, .npz 持久化)"]
        COD["recon/hymotion_codec.py (NEW)<br/>纯NumPy o6dp 201D · 行主序6D · WXYZ->XYZW<br/>纯NumPy SavGol(11,5) + Markley · HY-Motion 规范骨长 · IK 桥"]
        CLI_C["recon/hymotion_client.py (NEW)<br/>Serving HTTP Client + 隔离 Worker 协议 + Fail-Closed 30"]
        RET["recon/retargeting.py + glb_anim_injector.py<br/>SMPL22->Humanoid65 + 新增 weights(ARKit52) 动画通道"]
        FUS["recon/human_motion_fusion.py (NEW)<br/>ComposableHuman 65骨 + GNM 7-UDIM Head 单权颈首融合"]
    end

    subgraph T3["Tier 3 — Evaluation & Training Firewall"]
        TRG["training/_license_guard.py + rl/* + packager.py + jev_trainer.py<br/>无条件反蒸馏守卫 (NEG-HM01, 即使 commercial_only=False 仍拦截)"]
        BCH["bench/motion_ssae_eval.py (NEW) + motion_bench.py + motion_report.py<br/>离屏关键帧拼图 + ProviderRouter 解析多模态 HTTP 评审 (零 GCS)"]
    end

    subgraph T4["Tier 4 — Entrypoints & Downstream Sidecar"]
        CLI["cli/_recon.py & pipeline/stages/recon.py<br/>synapse recon text-to-motion --json & text_to_motion Stage"]
        SERV["dervgen_serving (独立下游子包)<br/>hymotion_adapter.py (/v1/hy_motion_1_0, /v1/hy_motion_1_0_lite)<br/>两阶段顺序卸载 (L4 22.5GB 兼容) + postprocess.py bypass_t2m"]
    end

    ERR --> PROF & ROUT & SSAE & COD & CLI_C & TRG
    PROF --> ROUT & TRG & CLI_C
    TYP --> COD --> CLI_C & RET & FUS
    RET --> FUS
    SSAE & ROUT & COD & FUS --> BCH
    COD & CLI_C & FUS --> CLI
    PROF & COD -. "单向被消费" .-> SERV
```

---

## §2 法律与合规防火墙详细设计 (`NEG-HM01` · 根治 `RV-416-01`, `RV-416-05`)

### 2.1 Tier-1 地域、MAU 与社区许可 SSOT (`synapse/models/profiles.py`)

为杜绝 `"DE"`/`"FR"` 等真实国家码绕过 `"EU"` 检查，在 `synapse.models.profiles` 固化唯一常量与校验函数（供 `ProviderRouter`、`hymotion_client`、`dervgen_serving` 共享）：

```python
EU_27_ISO_CODES: frozenset[str] = frozenset({
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR",
    "DE", "GR", "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL",
    "PL", "PT", "RO", "SK", "SI", "ES", "SE",
})
HY_MOTION_EXCLUDED_TERRITORIES: frozenset[str] = frozenset(
    {"EU", "EEA", "UK", "GB", "KR"} | EU_27_ISO_CODES
)
```

`ModelProfileV1` 新增 4 个向后兼容默认字段（不破坏既有 14 Studio + 11 FaceTex 构造）：
- `excluded_territories: tuple[str, ...] = ()`
- `max_mau: int | None = None`
- `forbid_cross_model_training: bool = False`
- `requires_restricted_community_opt_in: bool = False`

注册以下 2 项至 `STUDIO_MODEL_PROFILES`（并同步在 `dervgen_serving/postprocess.py` `STUDIO_MESH_OPT_RECIPES` 登记 `route="bypass_t2m"`，保持 1:1 锁步）：

| `model_id` | `model_repo` | `nvme_gb` | `min_vram_gb` | `supports_offload` | `license_id` | `commercial_allowed` | `max_mau` | `forbid_cross_model_training` |
|---|---|---:|---:|:---:|---|:---:|---:|:---:|
| `hy_motion_1_0` | `tencent/HY-Motion-1.0` | `20.5` | `26.0` | `True` | `Tencent-HY-Motion-1.0-Community` | `False` | `1_000_000` | `True` |
| `hy_motion_1_0_lite` | `tencent/HY-Motion-1.0` | `18.5` | `20.5` | `True` | `Tencent-HY-Motion-1.0-Community` | `False` | `1_000_000` | `True` |

新增共享校验原语 `assert_restricted_community_policy(profile, *, commercial_only, territory, mau_estimate, allow_restricted_community)`，按以下确定性优先级 Fail-Closed 抛出 `ContractValidationError (ExitCode 10)`：
1. 若 `commercial_only=True` 且 `not profile.commercial_allowed` → **阻断**；
2. 若 `profile.requires_restricted_community_opt_in` 且 `not allow_restricted_community` → **阻断**（防止仅关闭 `commercial_only` 就意外启用受地域约束的社区模型）；
3. 若 `profile.excluded_territories` 非空：
   - `territory` 为空/未声明 → **阻断**（必须显式声明合法运营地域，如 `"US"`/`"SG"`/`"CN"`/`"JP"`，Fail-Closed 防地域盲区）；
   - `territory.strip().upper() in excluded_territories` → **阻断**（覆盖 EU-27 全成员国 + `EU`/`EEA`/`UK`/`GB`/`KR`）；
4. 若 `profile.max_mau is not None` 且 `mau_estimate is not None` 且 `mau_estimate > profile.max_mau` → **阻断**（提示联系 `hunyuan3d@tencent.com` 申请书面授权）。

### 2.2 无条件反蒸馏守卫 (`_license_guard.py` · 覆盖全仓 8 处训练/RL 入口)

依据 *Tencent HY-Motion 1.0 Community License §5(b)*，禁止将 HY-Motion 权重或产出用于改进任何非 HY-Motion 系 AI 模型——**该禁令不因 `commercial_only=False`（内部科研模式）而失效**。

1. 在 `python/synapse/training/_license_guard.py` 新增：
   - `NO_CROSS_MODEL_TRAINING_MODELS: frozenset[str]`：`{"hy_motion_1_0", "hy_motion_1_0_lite", "hy_motion", "hymotion", "tencent_hy_motion"}`（经 `_normalize_model_id_candidates` 自动匹配 `hy-motion-1.0` / `tencent/HY-Motion-1.0` 等变体）；
   - `NO_CROSS_MODEL_TRAINING_LICENSES: tuple[str, ...]`：`("tencent-hy-motion",)`；
   - `assert_anti_distillation_policy(license_spdx, source_model_id, *, target_model_family: str | None = None, context: str = "training") -> None`：若来源命中上述集合且 `target_model_family != "hy_motion_derivative"`，**无条件**抛出 `ContractValidationError(ExitCode 10)`（含 `agent_fix_hint`）；
   - 在 `assert_commercial_training_license()` **最顶部（`if not commercial_only: return` 之前）** 强制调用 `assert_anti_distillation_policy()`！
2. **全仓 8 处训练/RL/打包入口统一接线**：
   - 既有已接 `_license_guard` 的 4 处自动升级生效：`feature_store.py`、`local_dpo.py`、`trainer.py`、`ui_causal_distillation.py`；
   - 补齐此前零校验的 4 处：`synapse/training/packager.py`（`package_and_gate_lora_bundle` 校验 manifest `source_model_id`/`provenance`/`license_spdx`）、`synapse/training/jev_trainer.py`、`synapse/rl/flow_grpo.py`（`FlowGRPOTrainer` 校验 rollout/dataset `provenance`）与 `synapse/rl/data_mining.py` / `orchestrator.py`。
3. **`MocapKinematics` 溯源持久化 (`recon/types.py`)**：
   - 新增可选字段 `provenance: str | None = None` 与 `license_id: str | None = None`；
   - `to_npz()` 写入 `meta_json["provenance"]` / `meta_json["license_id"]`，`from_npz()` 无损回读（旧 `.npz` 缺键时平滑默认 `None`），确保任何 `.npz` 资产在离线流水线传递后仍可被反蒸馏防火墙精准识别。

---

## §3 纯 NumPy `o6dp` 201 维编解码与零滑步 IK 规约 (`hymotion_codec.py`)

严格遵守 `R-PY-01`，[`pyproject.toml`](../pyproject.toml) 核心依赖保持 `[numpy, pydantic]`（**零 `torch`、零 `scipy`、零 `fbxsdkpy`**）。

### 3.1 201 维 `o6dp` 切片与输入边界契约 (`RV-416-08`, `RV-416-15`)

设单段动作张量 $X \in \mathbb{R}^{T \times 201}$（`float32`/`float64`，帧率固定 `fps = 30.0`）：
- **帧长强约束 (`NEG-HM06`)**：强制 $20 \le T \le 360$（对应 `0.67 s ~ 12.0 s`）且全部元素 `np.isfinite(X).all()`；越界或非有限值必须立即抛出 `ContractValidationError (ExitCode 10)`，严禁静默截断或补零。
- **统计量加载 (`resolve_hymotion_stats_dir`)**：优先级 `explicit_stats_dir` → `SYNAPSE_HYMOTION_STATS_DIR` → `$DERVGEN_CAS_DIR/hy_motion_1_0/stats`。使用 `np.load(..., allow_pickle=False)` 读取 `Mean.npy` 与 `Std.npy`（均须 `shape == (201,)` 且全有限）；缺失或 SHA256 不匹配抛出 `AssetNotFoundError (ExitCode 20)`；格式非法抛出 `ContractValidationError (ExitCode 10)`。
- **安全标准化 / 反标准化**：
  - 有效掩码 $M = (\text{Std} \ge 10^{-3})$（实核 `Std[135:138] < 1e-3` 为骨盆相对自身零偏移）；
  - 反标准化：$x_{\text{raw}} = \text{Mean} + x_{\text{norm}} \odot \text{Std} \cdot \mathbb{1}_M$（非活跃维锁定为 `Mean` 或 `0`，杜绝除零与放噪）；
  - 标准化：$x_{\text{norm}} = \text{where}(M, (x_{\text{raw}} - \text{Mean}) / \max(\text{Std}, 10^{-3}), 0)$。
- **切片映射（Right-Handed Y-Up，`+Z` 前向，`+X` 角色左侧，单位米）**：
  - `transl = x[:, 0:3]`：骨盆全局平移 $(T, 3)$；
  - `root_rot6d = x[:, 3:9]`：骨盆全局 6D 旋转 $(T, 6)$；
  - `body_rot6d = x[:, 9:135].reshape(T, 21, 6)`：21 个局部关节 6D 旋转（顺序 1:1 对齐 `SMPL22_JOINT_NAMES[1:22]`）；
  - `aux_local_pos = x[:, 135:201].reshape(T, 22, 3)`：骨盆局部辅助 3D 关节位置（用于骨长校验与可选骨长标定，规范关节世界坐标统一由 `rot6d -> FK` 产出以保证骨长恒定）。

### 3.2 行主序 6D Gram-Schmidt、`WXYZ ↔ XYZW` 与纯 NumPy 时域滤波

1. **行主序 6D ↔ $SO(3)$ 旋转矩阵 (`rotation_6d_to_matrix_row_major` / `matrix_to_rotation_6d_row_major`)**：
   - `matrix_to_rotation_6d_row_major(R)` 取前两行拼接 `[R[..., 0, :], R[..., 1, :]]`（与 `HY-Motion` `geometry.py` 字节级等价，**严禁取列**）；
   - `rotation_6d_to_matrix_row_major(d6)`：
     $$a_1 = d6[\dots, 0:3],\quad a_2 = d6[\dots, 3:6]$$
     $$b_1 = \frac{a_1}{\|a_1\|_2},\quad u_2 = a_2 - \langle b_1, a_2 \rangle b_1,\quad b_2 = \frac{u_2}{\|u_2\|_2},\quad b_3 = b_1 \times b_2$$
     若 $\|a_1\| < 10^{-8}$ 或 $\|u_2\| < 10^{-8}$（退化/共线输入），安全回退至正交基并保证 $\det(R) = +1$；输出 $R = \text{stack}([b_1, b_2, b_3], \text{axis}=-2)$。
2. **`WXYZ ↔ XYZW` 显式转换与四元数连续性**：
   - 矩阵转四元数采用 Shepperd 数值稳定分支（避免迹近 `-1` 奇异），直接输出 `XYZW`（并显式提供 `quat_wxyz_to_xyzw` / `quat_xyzw_to_wxyz` 互操作原语用于与上游参考实现交叉对齐，误差 `<= 1e-6`）；
   - 时域符号连续性修正：逐帧检查 $\langle q_{t}, q_{t-1} \rangle < 0 \Rightarrow q_t \leftarrow -q_t$。
3. **100% 纯 NumPy 平滑（零 `scipy` 依赖）**：
   - **根轨迹 Savitzky-Golay (`window=11, poly=5`)**：对局部索引 $k \in \{-5, \dots, 5\}$ 构造 Vandermonde 矩阵 $V_{k,p} = k^p$ ($p=0..5$)，闭式计算中心平滑核 $c = (V^T V)^{-1} V^T e_0$，边缘采用对称镜像反射填充（`T < 11` 时自适应降窗为最大奇数 `>= 5`）；
   - **四元数高斯 Markley 均值 (`sigma=1.0`, 半窗 `radius=3`)**：在邻域权重 $w_i = \exp(-i^2 / (2\sigma^2))$ 下构造 $4 \times 4$ 对称矩阵 $M_t = \sum_i w_i q_{t+i} q_{t+i}^T$，取 `np.linalg.eigh(M_t)` 最大特征值对应单位特征向量并对齐相邻帧符号。

### 3.3 规范骨长对齐、地面高度校准与 `apply_zero_slip_ik_with_rotations` 闭环 (`RV-416-04`)

针对 `RV-416-04` 检出的 `SMPL22_REST_LOCAL_POSITIONS_M`（腿长 `0.92 m`）与 HY-Motion `dump_wooden`（`-1.161 m`）尺度错配及 `0.05 m` 踝关节触地阈值失效问题，解算管线严格执行 4 步：

1. **骨长一致的 `rest_local_positions` 构造**：
   - 在 `hymotion_codec.py` 定义 `HYMOTION_SMPL22_REST_LOCAL_POSITIONS_M`（精确匹配 HY-Motion 规范 SMPL-H 中性骨架）；
   - 当 `o6dp` 包含有效 `[135:201]` 辅助坐标时，按每根骨骼 $(p \to j)$ 在全序列中计算欧氏距离中位数 $L_j = \text{median}_t \|P^{\text{aux}}_{t,j} - P^{\text{aux}}_{t,p}\|_2$，将 `rest_local_positions[j]` 沿规范方向等比缩放至 $L_j$（若某骨中位长度异常 `< 1e-4` 则保留规范值），从而使 `transl` 与 FK 腿长 100% 尺度自洽，且全序列骨长漂移严格 `<= 0.02 mm`。
2. **前向运动学与足底贴地校准 (`min_y -> 0`)**：
   - 调用 [`forward_kinematics_positions`](../python/synapse/recon/motion_extract.py#L277) 计算世界关节坐标 $P^{\text{world}} \in \mathbb{R}^{T \times 22 \times 3}$；
   - 取双足末端（`left_foot=10`, `right_foot=11`）与踝部（`left_ankle=7`, `right_ankle=8` 减去 `ankle_sole_clearance_m = 0.055 m`）在第 `0..min(5, T)` 帧或全序列最低 5% 分位的地面高度 $y_{\text{ground}}$，将 `root_translations[:, 1]` 与 `joint_positions[:, :, 1]` 同步平移 $-y_{\text{ground}}$，保证首帧足底贴地 $y_{\min} = 0 \pm 10^{-3}\,\text{m}$。
3. **显式双相触地掩码推导 (`compute_hymotion_foot_contacts`)**：
   - 不依赖 `_extract_hysteresis_stance` 单一 `ankle_y <= 0.05 m` 默认阈值，显式基于 `foot_sole_y = min(foot_y, ankle_y - ankle_sole_clearance_m) <= 0.045 m` 且水平速度 `<= 0.12 m/s`（配合 3 帧形态学去噪）生成 `foot_contacts (T, 2)` 写入 `MocapKinematics`。
4. **零滑步 IK 闭环与双口径指标说明**：
   - 调用 [`apply_zero_slip_ik_with_rotations`](../python/synapse/recon/kinematics.py#L976)（**绝非**原案误写的 `solve_zero_slip_ik_with_rotations`），显式传入 `_infer_leg_joint_indices` 映射，回写更新后的髋/膝局部四元数、骨盆微调位移与重算 FK 坐标；
   - **指标口径厘清**：
     - `max_foot_slide_cm <= 0.5 cm`：`kinematics.py:90` `validate_foot_slide_gate` 与 `ARCHITECTURE.md §3.4` `TRACK_A/B` 峰值支撑滑动门禁；
     - `clamped_foot_slip_cm_s < 0.3 cm/s`：`MocapKinematics.to_telemetry():206` 支撑期平均滑速遥测；
     - `<= 0.2 cm`：仅作 `RSI_PROMOTION` 晋升理想标尺，不阻断初始 T2M 生成门禁。

---

## §4 无状态 GPU 侧车与两阶段顺序卸载 (`dervgen_serving` · 根治 `RV-416-02`, `RV-416-03`, `RV-416-09`)

### 4.1 双路由与线协议 Schema (`dervgen_serving/schemas.py`)

在 `SERVING_SERVICES` 新增 2 项并同步注册至 `STUDIO_ADAPTER_CLASSES`：
- `"hy_motion_1_0"`（`1.0B` 标准版，推荐 A100 40/80GB，开启 offload 可适配 24GB 级）
- `"hy_motion_1_0_lite"`（`0.46B` Lite 版，推荐 Colab L4 24GB / A100）

新增 Pydantic 参数契约 `HyMotionParamsV1`：
```python
class HyMotionParamsV1(BaseModel):
    prompt: str
    duration_sec: float = 4.0            # [0.67, 12.0] -> [20, 360] frames @ 30 fps
    fps: float = 30.0                    # 固定 30.0（非线性重采样须显式声明）
    seed: int = 42
    cfg_scale: float = 5.0               # [1.0, 12.0]
    num_steps: int = 50                  # Euler Flow ODE [10, 100]
    disable_prompt_engineering: bool = True
    apply_zero_slip_ik: bool = True
    return_format: Literal["o6dp", "kinematics"] = "kinematics"
    commercial_only: bool | None = None
    allow_restricted_community: bool = False
    territory: str | None = None
    mau_estimate: int | None = None
    strict_real_3d: bool | None = None
    allow_mock: bool = False
```

### 4.2 破解 L4 `22.5 GB` 预算上限的两阶段顺序卸载协议 (`NEG-HM05`)

针对 `RV-416-03`（`colab-l4` `safe_budget_gb = 22.5 GB` 拒载 `24.0 GB` 问题），`HyMotion1LiteAdapter` 与 `scripts/workers/hymotion_worker.py` 强制实现两阶段顺序显存管理：

```mermaid
sequenceDiagram
    participant C as synapse hymotion_client
    participant S as dervgen_serving /v1/hy_motion_1_0_lite
    participant V as VRAMBudgetManager (L4: 22.5 GB)
    participant W as scripts/workers/hymotion_worker.py

    C->>S: POST {prompt, duration_sec, territory="US", allow_restricted_community=True}
    S->>S: assert_commercial_policy(params) [EU-27/UK/KR/MAU/commercial_only -> 403]
    S->>V: acquire_model("hy_motion_1_0_lite", 20.5, allow_offload=True)
    V-->>S: LoadedModelSlot (offloaded=True if budget < 20.5 else False)
    S->>W: Spawn/IPC JSON request (USE_HF_MODELS=0, disable_prompt_engineering=True)
    Note over W: Phase 1: 加载 Qwen3-8B + CLIP-L -> 编码 ctxt(4096D), vtxt(768D)<br/>立即 .to("cpu") + del + torch.cuda.empty_cache() (峰值 <= 16.5 GB)
    Note over W: Phase 2: 加载 HY-Motion DiT (0.46B bf16 ~1.1 GB)<br/>Euler Flow ODE 50 步 -> o6dp (T, 201) float32 (峰值 <= 6.5 GB)
    W-->>S: {o6dp: ndarray(T,201), weights_sha256, peak_vram_gb, inference_backend}
    S-->>C: ServingResponse (encode_ndarray + provenance="hy_motion_1_0_lite" + license_id)
```

- **Fail-Closed (`NEG-HM02`)**：默认 `strict_real_3d=True`；未配置 `DERVGEN_RECON_WORKER_HY_MOTION` 且未注册 `ReconModelRunnerRegistry`、或本地 CAS 缺权重 / 无可用 CUDA 时，侧车返回 HTTP `503`（`ERR_REAL_3D_RUNTIME_UNAVAILABLE`），客户端与 CLI 精确映射为 `BackendUnavailableError (ExitCode 30)`；严禁返回全零姿态或正弦波假动作。
- **商业策略启动不变式**：两个适配器显式声明 `commercial_allowed = False` 并覆盖 `assert_commercial_policy(params)` 调用 Tier-1 `assert_restricted_community_policy()`（违规抛 `CommercialLicenseViolationError` → HTTP `403`），100% 满足 `server.py:60-97` 与 `test_commercial_firewall_e2e.py`。

---

## §5 跨拓扑重定向、GLB 表情轨道与 `ComposableHuman + GNM Head` 融合 (`RV-416-06`, `RV-416-11`)

1. **复用既有资产零重复造轮子**：
   - `SMPL22 -> Humanoid65 / Mixamo / Hero GLB` 重定向直接复接 [`retargeting.retarget_motion_to_rig()`](../python/synapse/recon/retargeting.py) 与 [`glb_anim_injector.inject_motion_into_glb()`](../python/synapse/recon/glb_anim_injector.py)；
   - 严禁在 `composable_human.py` 堆砌实现逻辑（保持其薄门面角色）。
2. **`glb_anim_injector.py` 扩展 `weights` 动画轨道**：
   - 新增可选参数 `morph_weights: np.ndarray | None = None`（`shape (T, M)`，`float32`，如 `M = 52` 对应 `ARKit52`）与 `morph_target_node_name: str | None = None`；
   - 按 glTF 2.0 规范将扁平化 `(T * M,)` `SCALAR` 访问器绑定到带 `mesh.primitives[].targets` 的节点，写入 `target.path = "weights"` 通道，并校验 `M` 与目标网格 `len(targets)` 精确一致（失配抛 `ContractValidationError(10)`）。
3. **`human_motion_fusion.py` 单权颈首融合协议 (`ComposableHuman` 65 骨 + `GNM Head` 7-UDIM)**：
   - **单权旋转分解（严禁双重旋转）**：给定 `HY-Motion` 躯干序列 `q_body_neck(t)`, `q_body_head(t)` 与可选 `GNM Head` 姿态 `q_gnm_neck(t)`, `q_gnm_head(t)` 及融合系数 $\alpha \in [0, 1]$（默认 $\alpha = 0.0$ 即完全由躯干驱动颈首，仅由 GNM 驱动 `ARKit52` 表情与眼球 `eye_l`/`eye_r`）：
     $$q^{\text{fused}}_{\text{neck}}(t) = \text{slerp}\big(q^{\text{body}}_{\text{neck}}(t),\, q^{\text{gnm}}_{\text{neck}}(t),\, \alpha\big),\quad q^{\text{fused}}_{\text{head}}(t) = \text{slerp}\big(q^{\text{body}}_{\text{head}}(t),\, q^{\text{gnm}}_{\text{head}}(t),\, \alpha\big)$$
     同时将挂载在 `Humanoid65` `head`（节点 5）之下的 GNM 7-Primitive 头部网格的局部 `neck`/`head` 关节归零为单位四元数（仅保留相对 `head` 节点的 `left_eye`/`right_eye` 眼球微动与 52 个 `ARKit` Morph Targets），确保颈首旋转权重之和恒为 `1.0`、零穿插、零翻倍，且下半身 Two-Bone IK（骨盆/髋/膝/踝/足）与头部融合 100% 解耦。
4. **`dump_wooden` 合规隔离 (`NEG-HM04`)**：
   - 不将 `dump_wooden` 文件纳入 `synapse` Git；提供独立的可选外部加载器 `load_external_wooden_template(dir_path)`，强制文件存在性与索引越界检查（零 pickle），输出元数据强标 `license_id="Tencent-HY-Motion-1.0-Community"`、`commercial_allowed=False`。

---

## §6 Clean-Room `SSAE` 与 `MotionBench-v1.1` 双端闭环 (`RV-416-07`, `RV-416-16`)

### 6.1 严守 5-Tier DAG 的两层拆分

1. **Tier 1：`python/synapse/metrics/motion_ssae.py`（零网络、零 `recon` 导入）**：
   - 定义 6 大动作类别 `SSAE_CATEGORIES = ("daily", "fitness", "game", "locomotion", "social", "sports")`；
   - 定义数据结构：`SsaeAtomicCheck(check_id, question, aspect: Literal["action", "chirality", "order", "gait_direction", "posture"], weight: float)`、`SsaePromptSpec(prompt_id, prompt_text, category, checks: tuple[SsaeAtomicCheck, ...])`、`SsaeScoreResult(prompt_id, category, score_0_100: float | None, passed_checks, total_checks, check_verdicts, judge_model, is_measured: bool)`；
   - 内置 Clean-Room 规则化原子拆解器（解析左右侧 `left/right`、顺序连接词 `then/after/before`、步态方向 `forward/backward/turn left/right`）与严格 JSON `Yes/No` 响应解析器（拒绝模糊/截断输出）；
   - 当未执行真实视觉评审时，强制 `score_0_100 = None`, `is_measured = False`（报告渲染为 `N/A`，严禁伪造固定分如 `85.0`）。
2. **Tier 3：`python/synapse/bench/motion_ssae_eval.py`（多模态视觉评审与 T2M 闭环）**：
   - **零 GCS 本地采样**：从离屏渲染视频（`fulgur`/`caelum` 或显式 `--allow-cpu-preview` 的骨骼/蒙皮帧）均匀采样 `8` 帧，合成带帧号时间戳与 `L / R` 角色侧性标注的 `2×4` PNG 拼图（Base64 内联）；
   - **通过 `ProviderRouter` 解析凭证与端点**：调用 `ProviderRouter().resolve(judge_model, require_gpu_slot=False)` 读取 `endpoint_hint`（`env:DERVGEN_GEMINI_ENDPOINT` 或兼容 OpenAI `/v1/chat/completions`），使用 stdlib `urllib.request` 发起请求；缺失环境变量或 API Key 时严格 Fail-Closed 抛出 `BackendUnavailableError (ExitCode 30)`；
   - **T2M ↔ V2M 双向闭环**：将 `HY-Motion` 生成并经零滑步 IK 后的 `SMPL22` 动画渲染为合成视频，再送入 `MotionBench`（`gvhmr` / `wham_comm`）反向提取，联合汇总 `SSAE` 语义分 + `foot_sliding_cm` + `max_bone_length_drift_mm` + 闭环 `pa_mpjpe_mm` / `wa_mpjpe_mm`。

### 6.2 `MotionBench-v1.1` 与 HTML 报告升级 + `FlowHMR` 预留

- [`motion_bench.py`](../python/synapse/bench/motion_bench.py)：
  - `MotionBenchTier` 增补 `"tier_h_t2m_roundtrip"`；`MotionBenchClip.source_type` 增补 `"text_to_motion"`；
  - `TRACKED_MOTION_METRICS` 增补 `"ssae_score": ("higher_is_better", 3.0)`；
  - 所有 HY-Motion 派生评测项强制 `license="Tencent-HY-Motion-1.0-Community"`、`commercial_allowed=False`，保证 `select_clips(commercial_only=True)` 自动过滤，与 `test_commercial_firewall_e2e.py` 100% 兼容。
- [`motion_report.py`](../python/synapse/bench/motion_report.py)：雷达图与明细表增补可选第 6 轴 `Semantic (SSAE)`，未实测时清晰显示 `N/A`（灰色），不拉低原有 5 轴综合分。
- **`FlowHMR` 共用底座预留**：`hymotion_codec.py` 保持纯数组原语 `decode_o6dp_array()` / `encode_o6dp_array()` 与外部推理协议解耦，后续接入 `FlowHMR` (V2M) 可零修改复用同一 201 维编解码与 IK 闭环。

---

## §7 离线三权重 CAS 分发与 Colab L4/A100 SOP (`RV-416-13`)

标准 CAS 目录布局（遵循 `MyDrive/dervgen/work/{user}/synapse/` 算存分离，权重绝不入 Git）：
```text
$DERVGEN_CAS_DIR/
├── hy_motion_1_0/
│   ├── stats/{Mean.npy, Std.npy, sha256.json}
│   ├── HY-Motion-1.0/          # 1.0B DiT (A100)
│   └── HY-Motion-1.0-Lite/     # 0.46B DiT (Colab L4 / A100)
├── qwen3_8b/                   # Qwen3-8B text encoder (4096D)
└── clip_vit_large_patch14/     # CLIP-ViT-L/14 text encoder (768D)
```

`scripts/fetch_hymotion_assets.py` 必须提供 `--verify` 只读校验模式（零网络、逐文件核对 SHA256 与存在性，缺失返回 `ExitCode 20`）以及 `--variant lite|full` 按需拉取模式；Colab 实卡脚本 `scripts/run_hymotion_eval.py` 遵循 `synapse-colab-testing` 规范并在 `finally` 提示/执行清理防空转。

---

## §8 量化验收门禁与反作弊矩阵 (`G-HM01 ~ G-HM06` & `NEG-HM01 ~ NEG-HM06`)

| 编号 | 类别 | 验证目标 | 自动化断言标准 |
| :---: | :---: |---|---|---|
| **`G-HM01`** | 正向 | 纯 NumPy `o6dp` 201 维等价性 | `encode -> decode` 往返误差 `<= 1e-5`；行主序 6D、Gram-Schmidt 退化回退、`WXYZ↔XYZW` 零反相、`Std[135:138] < 1e-3` 掩码无除零 |
| **`G-HM02`** | 正向 | 零滑步 IK 与骨长不变性 | 经 `apply_zero_slip_ik_with_rotations` 落地后 `max_foot_slide_cm <= 0.5 cm`、`clamped_foot_slip_cm_s < 0.3 cm/s`、`max_bone_length_drift_mm <= 0.02 mm`、首帧 `min_y == 0 ± 1e-3 m` |
| **`G-HM03`** | 正向 | `ComposableHuman + GNM Head` GLB 融合 | 无 `fbxsdkpy` 导出合法 `.glb`；含 65 骨动画 + 7-Primitive GNM Head + 52 `ARKit` `weights` 轨道；单权颈首无双重旋转且下半身 IK 零干扰 |
| **`G-HM04`** | 正向 | Clean-Room `SSAE` 与 `MotionBench-v1.1` | 6 类探针解析与 `N/A` 契约全绿；零 GCS 上传；`MotionBench` 报告正确展示 `SSAE` 并隔离 `commercial_allowed=False` 样本 |
| **`G-HM05`** | 正向 | 全仓静态门禁与锁步一致 | `ruff check/format`、`mypy --strict`、`import_dag_guard.py --check`、`wire_guard.py --check`、`check_doc_links.py` 全部 0 错误 |
| **`G-HM06`** | 正向 | 商业防火墙全栈零盲区 | `test_commercial_firewall_e2e.py`、`test_studio_models_and_weights.py`、`test_postprocess_recon_opt.py`、`test_rfc0116_video_to_asset.py` 全绿 |
| **`NEG-HM01`** | 负向 | 地域 (EU-27/UK/KR)、MAU 与**无条件**反蒸馏 | `commercial_only=True`、任一 EU-27 国家码（如 `DE`/`FR`）/`UK`/`GB`/`KR`、缺地域、`mau > 1M` 或**即使 `commercial_only=False`** 向训练/RL/打包注入 `hy_motion_*` 均抛 `ContractValidationError (10)`（侧车 HTTP `403`） |
| **`NEG-HM02`** | 负向 | 无权重/无 GPU 严格 Fail-Closed | `strict_real_3d=True` 下缺权重/缺 Worker/缺 CUDA 必退码 `30`（侧车 HTTP `503`），严禁静默输出零姿态或正弦假动作；缺本地 `Mean/Std` 或 SHA256 失配必退码 `20` |
| **`NEG-HM03`** | 负向 | 零 Torch/SciPy 膨胀与离线单测 | `import synapse` 与纯 CPU 单测严禁触发 `import torch` / `import scipy` / `import fbxsdkpy` / HF 网络访问 |
| **`NEG-HM04`** | 负向 | 零 `SMPL-NC` `.pkl` 与零 `dump_wooden` 入仓 | 默认链路零 `.pkl` 依赖且 `git ls-files` 不含 `dump_wooden` 二进制；所有 `.npy`/`.npz` 强制 `allow_pickle=False` |
| **`NEG-HM05`** | 负向 | L4 `22.5 GB` 预算与两阶段顺序卸载 | `VRAMBudgetManager.for_profile("colab-l4")` 成功接纳 `hy_motion_1_0_lite`（`allow_offload=True`），拒绝在 `offload=False` 下超额分配 |
| **`NEG-HM06`** | 负向 | 时长/提示词越界 Fail-Closed | `frames < 20`、`frames > 360`、空提示词或 `NaN/Inf` 输入一律抛 `ContractValidationError (10)`，严禁静默截断 |

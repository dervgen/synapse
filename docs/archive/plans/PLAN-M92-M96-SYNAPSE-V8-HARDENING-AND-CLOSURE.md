---
type: Implementation
title: "PLAN-M92-M96: Synapse v8.0 纵深止血、跨仓合龙、垂直切片闭环与架构收敛实施计划 (30 Atomic PRs)"
description: "承接 2026-12 全仓深度审查 (48 项差距) 与 Synapse v8.0 改进设计目标 (DG-1..DG-6)，拆解为 5 个里程碑 (M92–M96)、10 个并发波次 (Waves W77–W86) 共 30 张可独立落地的原子 PR（28 张 synapse 单仓 + 2 张跨仓协同，每张 300–600 LOC），配备精确依赖 DAG、文件清单、ubuntu24/Colab/win-dev 验收命令与 NEG-V8-01..08 负向反作弊门禁。"
tags: [synapse, plan, roadmap, v8, security, cross_repo, evaluation, refactoring, m92, m93, m94, m95, m96]
status: archived
created_date: "2026-12-09"
last_revised: "2026-12-10"
author: "Agent (gemini4-neon)"
stale_after: "2027-06-09T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, foundary, render-farm, asset-vault, forgekit, grand-studio, tecton, all-overview]
sources:
  - resource: "AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md"
    title: "Synapse 全仓设计目标、各环节实现与差距深度审查报告 (2026-12)"
  - resource: "DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md"
    title: "Synapse v8.0 改进设计目标、演进边界与架构北极星"
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91 (v2.0): 前序全链路闭环计划"
---
# PLAN-M92-M96: Synapse `v8.0` 纵深止血、跨仓合龙与架构收敛实施计划 (`30 Atomic PRs`)

- **计划版本**: `v1.0`（以 `dervgen/synapse` @ `628dddc` / `PR #492` 为起点，承接并统一收口 `M90-06`、`M91-02/03` 未闭合实卡项与 2026-12 深度审计全部 **48 项差距**）
- **设计目标依据**: [DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md](../../DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md)（`DG-1..DG-6` · `VS-1..VS-4` · `NG-1..NG-6`）
- **源码实证依据**: [AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md](../audits/AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md)（`16×P0 + 18×P1 + 14×P2` 差距台账）
- **交付规模**: **5 个里程碑（`M92–M96`）· 10 个并发波次（`Waves W77–W86`）· 30 张原子 PR**（`28` 张 `synapse` 单仓 + `2` 张跨仓协同；每张控量 `300–600 LOC`；预估并发推进周期 **6–8 周**）

> [!IMPORTANT]
> **强制工程执行铁律（对齐 `00-global-core` & [AGENTS.md](../../../AGENTS.md)）**：
> 1. **Worktree 隔离与 PR 限额 (`R-GIT-01` / `R-GIT-02`)**：严禁直推 `main`，每张 PR 在 `/tmp/synapse-wt-<branch>` 开发并走 Squash Merge；Commit 与 PR 标题格式 `<type>(<scope>): <desc> [<model-tag>]`，PR 正文首行写 ``> **Operated by**: `<model-tag>` ``；单日同一 PLAN `<= 12 PR`。
> 2. **Tier-1 自跑全绿 (`R-GIT-03`)**：忽略 GitHub Actions CI 状态，合入前于 `ubuntu24`（`/root/work/workspaces/{user}/{task}/synapse`）必跑 `just py-lint`、`mypy --strict`、`tools/import_dag_guard.py --check`、`tools/wire_guard.py --check --require-aether --require-style`、`scripts/check_doc_links.py` 与受影响单测。
> 3. **多机算力纪律 (`R-ENV-03` & `distributed-render-calibration`)**：24 张纯 CPU PR 在 `ubuntu24` 即时闭环不阻塞；GPU 实跑 PR（`PR-M94-06`、`PR-M96-05`）走 `ubuntu24` 预编译打包 → Google Drive 算存分离 → Colab L4/A100 并在 `finally` 内强制执行 `runtime.unassign()` 核验 `Active assignments: 0`；跨渲染器实机检验在 `win-dev` 物理 GPU 执行。
> 4. **文档链接卫生**：尚未创建的新模块路径与跨仓路径统一使用反引号标注，确保 `scripts/check_doc_links.py` 始终 `0 broken`。

---

## 1. 全局 5 里程碑 × 10 波次依赖拓扑 (`Global Dependency DAG`)

```mermaid
flowchart TD
    classDef m92 fill:#7f1d1d,stroke:#ef4444,color:#fef2f2
    classDef m93 fill:#7c2d12,stroke:#f97316,color:#fff7ed
    classDef m94 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef m95 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef m96 fill:#4c1d95,stroke:#8b5cf6,color:#f5f3ff

    W77["Wave W77 (M92 · CPU)\nPR-M92-01 安全止血/RCE\nPR-M92-02 SPDX单源防火墙\nPR-M92-03 反假绿/自对比清零"]:::m92
    W78["Wave W78 (M92 · CPU)\nPR-M92-04 评测反假绿与指标修复\nPR-M92-05 Stage/CLI/Schema纠偏\nPR-M92-06 文档止血与Guard加固"]:::m92

    W79["Wave W79 (M93 · CPU)\nPR-M93-01 RFC0128名对齐+Foundary目录\nPR-M93-02 Serving --model兼容+VRAM\nPR-M93-03 5处HTTP Bridge+@aether//style 2.1"]:::m93
    W80["Wave W80 (M93 · Cross-Repo)\nPR-M93-04 Router/Cloud/Caelum Bridge\nPR-M93-05 [foundary] 配方与VRAM对齐\nPR-M93-06 [render-farm/vault/forgekit] 联调"]:::m93

    W81["Wave W81 (M94 · CPU/GPU代码)\nPR-M94-01 Wan/VACE/Scheduler真链路\nPR-M94-02 Flow-Matching修正+fp16 GRPO\nPR-M94-03 RSI真闭环+3D/VLM诚实化"]:::m94
    W82["Wave W82 (M94 · 实卡打穿)\nPR-M94-04 Couture/Domains真3D+R6c\nPR-M94-05 Refine/Mitsuba/MuJoCo真实现\nPR-M94-06 [Colab+win-dev] ControlNeXt+M90/91真封板"]:::m94

    W83["Wave W83 (M95 · 架构瘦身)\nPR-M95-01 synapse.io.glb+wire_codec去重\nPR-M95-02 拆出独立 synapse.mocap\nPR-M95-03 拆解 Top 20 >1000L 巨石文件"]:::m95
    W84["Wave W84 (M95 · 套件与数据)\nPR-M95-04 15套件收敛为5大CLI域套件\nPR-M95-05 scripts/瘦身(<6kL)+Colab收敛\nPR-M95-06 10外资+NB3+TrackB实样镜像"]:::m95

    W85["Wave W85 (M96 · 持续守护)\nPR-M96-01 data-inspector 退役/升级执行\nPR-M96-02 跨仓契约自动验证门禁\nPR-M96-03 熵增/安全/基线分层AST守卫"]:::m96
    W86["Wave W86 (M96 · v8.0封板)\nPR-M96-04 发布前消毒+渗透+win-dev双渲\nPR-M96-05 四条黄金切片VS-1..4 L3签收\nPR-M96-06 Release v8.0.0 文档归档封板"]:::m96

    W77 --> W78 --> W79 --> W80
    W78 --> W81 --> W82
    W80 --> W82
    W79 --> W83 --> W84
    W82 & W84 --> W85 --> W86
```

> **并行加速窗口**：`M92` 止血封口后，**`M93`（跨仓契约合龙）**、**`M94 Wave W81`（核心算法真实现）** 与 **`M95 Wave W83`（公共 IO/Mocap 拆包）** 在规划好文件归属边界后可多 Worktree 并发推进；日均控制在 4–6 张 PR（严守 `<= 12 PR/day`）。

---

## 2. 里程碑全景总览表 (`M92 – M96` · 30 原子 PR)

| 里程碑 | 核心目标（映射 `DG-*`） | 波次 | PR 数 | 目标仓库与运行环境 | 覆盖审计差距 (`GAP-*`) |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **`M92`** | **P0 安全止血、反假绿清零、单源许可与文档纠偏** (`DG-3`/`DG-4`/`DG-6`) | `W77–W78` | 6 | `synapse` (`ubuntu24` CPU) | `GAP-SEC-01..04`, `GAP-FAKE-01..04`, `GAP-EVAL-01/04`, `GAP-PIPE-01`, `GAP-CLI-01`, `GAP-SCHEMA-01`, `GAP-DOC-01/03` |
| **`M93`** | **跨仓契约真合龙与 Serving/Bridge 断链修复** (`DG-4`/`DG-5`) | `W79–W80` | 6 | 4 `synapse` + 2 跨仓 (`foundary`/`render-farm`/`asset-vault`/`forgekit`) | `GAP-XREPO-01..06`, `GAP-PIPE-02`, `GAP-SERV-01/02`, `GAP-VIDEO-02`, `GAP-CLEAN-01` |
| **`M94`** | **四大黄金切片实算法打穿与全真 GPU 基线封板** (`DG-2`/`DG-3`) | `W81–W82` | 6 | `synapse` (`ubuntu24` + **Colab L4/A100** + **`win-dev`**) | `GAP-TRAIN-01..03`, `GAP-VIDEO-01/02`, `GAP-RECON-01/02`, `GAP-EVAL-02/03`, `GAP-FAKE-04`, `GAP-PERF-01` |
| **`M95`** | **架构去重、巨石拆解、5 大域评测与脚本瘦身** (`DG-1`/`DG-3`/`DG-6`) | `W83–W84` | 6 | `synapse` (`ubuntu24` CPU + Mirror/Drive) | `GAP-ARCH-01..06`, `GAP-EVAL-03/05/06/07`, `GAP-COLAB-01` |
| **`M96`** | **检查器决策、跨仓/熵增自动门禁与 `v8.0.0` 封板** (`DG-1`/`DG-5`/`DG-6`) | `W85–W86` | 6 | `synapse` (`ubuntu24` + `win-dev` + `Colab`) | `GAP-TOOL-01`, `GAP-GUARD-01`, `GAP-DOC-02`, `VS-1..VS-4` L3 签收 |

---

## 3. 逐里程碑与逐 PR 可落地实施蓝图 (`PR-M92-01 ~ PR-M96-06`)

### 里程碑 `M92`：P0 安全止血、反假绿清零与单源合规收口 (`Waves W77–W78` · 纯 `ubuntu24` CPU)

#### `PR-M92-01`: Serving & Morph 安全止血、RCE 消除与 `NG-1` 边界回收
- **分支**: `fix/m92-01-serving-security-and-boundary` · **波次**: `W77` · **预估规模**: ~480 行 · **关闭差距**: `GAP-SEC-01`, `GAP-SEC-02`, `GAP-SEC-03`
- **精确改动清单**:
  1. [python/dervgen_serving/morph_http.py](../../../python/dervgen_serving/morph_http.py)（`L335-361`）与 [python/dervgen_serving/server.py](../../../python/dervgen_serving/server.py)（`L828-841`）：移除从 HTTP 请求体读取 `forgekit_mcp_cmd` 执行外部 shell 的代码路径，所有 `output_glb`/`output_contact_sheet`/`base_asset_uri` 强制约束于服务端白名单根目录（`is_relative_to` + 祖先 symlink 检查），所有出站 URL 强制过 `validate_outbound_url`；
  2. [python/synapse/cli/_morph.py](../../../python/synapse/cli/_morph.py)（`L165, 483-513`）：移除 `synapse morph --serve` 启动阻塞 `dervgen_serving.server` 子进程与反向导入（恢复 `synapse` 零常驻服务与单向依赖）；
  3. [python/dervgen_serving/server.py](../../../python/dervgen_serving/server.py)（`L645-659`）、[python/dervgen_serving/adapters.py](../../../python/dervgen_serving/adapters.py)（`L213, 444, 1435, 2182, 1541`）与 [python/dervgen_serving/studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py)（`L1130, 1590, 2433, 3192`）：
     - 锁死服务端权威 `allow_mock` 与 `strict_real_3d`（忽略或以 HTTP `400` 拒绝请求体试图降级安全开关的参数）；
     - 新增可选/默认本地 Bearer Token 校验（`DERVGEN_SERVING_AUTH_TOKEN`）并将 `Access-Control-Allow-Origin` 收紧为显式允许源列表（默认禁止 `*`）；
     - 为 `UnirigAdapter`/`CoutureSynthAdapter`/`GvhmrAdapter`/`MotionExtractAdapter` 的路径参数加沙箱校验；修复 `GvhmrMotionAdapter` 并发写 `os.environ` 竞态（改为子进程局部 `env` 字典透传）；
  4. [python/synapse/bridge/foundary_client.py](../../../python/synapse/bridge/foundary_client.py)（`L708-726`）：为 `decode_foundary_ndarray` 的 `zlib.decompress` 强制施加 `max_length` 上限（防止 Zip-Bomb OOM）；
  5. [python/synapse/bridge/http_security.py](../../../python/synapse/bridge/http_security.py)（`L290-307`）：在 `SafeRedirectHandler.redirect_request` 跨源重定向时剥离 `Authorization`/`Cookie` 头；
  6. 将全部 5 处裸 `urllib.request.urlopen` 替换为 `safe_urlopen`：[recon/bench_adapters.py](../../../python/synapse/recon/bench_adapters.py)（`L312`）、[recon/hymotion_client.py](../../../python/synapse/mocap/hymotion_client.py)（`L198`）、[inspect/face_jev_critic.py](../../../python/synapse/inspect/face_jev_critic.py)（`L402`）、[morph/perception.py](../../../python/synapse/morph/perception.py)（`L88`）、[morph/ai_planner.py](../../../python/synapse/morph/ai_planner.py)（`L217`）；修复 [viewer/server.py](../../../python/synapse/viewer/server.py)（`L184-190`）输出祖先 symlink 检查。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint && uv run mypy --strict python/dervgen_serving python/synapse/morph python/synapse/bridge python/synapse/viewer
  uv run pytest tests/test_dervgen_serving.py tests/test_atlas_p0_p1_hardening.py tests/test_bridge_and_hitl.py -q
  ```
- **Done Definition (`NEG-V8-01`)**: 新增 `tests/test_v8_security_hardening.py` 断言：向 `/api/v1/morph/run` 传 `forgekit_mcp_cmd` 返回 HTTP `400/403`；向 `/v1/trellis` 传 `allow_mock=true`/`strict_real_3d=false` 无法绕过 `503`；构造高压缩比 Zip-Bomb 触发 `ContractValidationError(10)`；跨源重定向不携带 `Authorization`；全仓 `grep` 非安全 `urlopen` 清零。

#### `PR-M92-02`: 商业许可与反蒸馏全仓唯一 SSOT (`synapse.models.spdx` & 全入口封堵)
- **分支**: `fix/m92-02-single-ssot-spdx-and-firewall` · **波次**: `W77` · **预估规模**: ~460 行 · **关闭差距**: `GAP-SEC-04`, `GAP-SERV-02`（部分）
- **精确改动清单**:
  1. 新增 Tier-1 `` `python/synapse/models/spdx.py` ``：收敛全仓 7 份漂移白名单（`training/_license_guard.py`, `training/quad_corpus_ingestor.py`, `recon/domains/base.py`, `couture/bench.py`, `recon/donor_probe_router.py`, `recon/mocap_library.py`, `bench/scenario.py`）为唯一商用 SPDX 允许集合、非商/禁止蒸馏模型集合与统一校验函数；
  2. 将 [orchestration/provider_router.py](../../../python/synapse/orchestration/provider_router.py)（`L77-506`）中分散的 29 份模型档案并入 [models/profiles.py](../../../python/synapse/models/profiles.py)，使 `assert_commercial_compliance()` 覆盖全仓 100% 模型；
  3. [python/dervgen_serving/adapters.py](../../../python/dervgen_serving/adapters.py) 与 [studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py)：所有 `commercial_allowed=False` 的 13 个适配器统一强制 `enforce_commercial_firewall = True`（在 `ServingEngine.__init__` 增设启动不变式校验）；
  4. [python/synapse/training/backbone.py](../../../python/synapse/training/backbone.py)（`L317-376`）：`prepare_lora_training_batch` 强制透传 `sample["meta"]` 中的 `license_spdx` / `source_model_id` / `provenance` 至 `batch`，彻底封堵分片训练绕过；
  5. 为 `rl/{flow_grpo,data_mining,orchestrator}.py`、`training/{packager,jev_trainer,quad_corpus_ingestor,quadforge_tracks,jev_defect_factory,dataset_ingestion}.py` 统一补齐 `assert_commercial_training_license` + 无条件 `assert_anti_distillation_policy`，并在 `commercial_only=True` 时将 `require_license_metadata` 默认翻转为 `True`（缺元数据即退码 `10`）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint && PYTHONPATH=python python3 tools/import_dag_guard.py --check
  uv run pytest tests/test_commercial_firewall_e2e.py tests/test_hymotion_license_firewall.py tests/test_license_isolation.py -q
  ```
- **Done Definition (`NEG-V8-02`)**: 向 `.tar` 分片注入 `hy_motion_1_0` 或 `nano_banana_3_web` 或 `CC-BY-NC-4.0` 在 `run_lora_shard_training` 与 `FlowGRPOTrainer` 均 100% 退码 `10`；无标签样本在 `commercial_only=True` 退码 `10`；全仓仅存 1 份 SPDX 常量定义。

#### `PR-M92-03`: 根除核心算法 7 处 `R-GOV-03` 假绿、自对比与伪装桩
- **分支**: `fix/m92-03-purge-fake-green-and-self-comparisons` · **波次**: `W77` · **预估规模**: ~520 行 · **关闭差距**: `GAP-FAKE-01`, `GAP-FAKE-02`, `GAP-FAKE-03`, `GAP-FAKE-04`
- **精确改动清单**:
  1. [recon/face_tex/pipeline.py](../../../python/synapse/recon/face_tex/pipeline.py)（`L115-124`）：将 `compute_light_flip_invariance(pack.albedo, pack.albedo, high_vis)` 修复为比较补全前 `delit_albedo` vs 补全后 `pack.albedo`，并移除 `min(1.5, ...)` 封顶；
  2. [dervgen_serving/morph_http.py](../../../python/dervgen_serving/morph_http.py)（`L132-254`）与 [morph/mcp_executor.py](../../../python/synapse/morph/mcp_executor.py)（`L1266, 1324-1388, 1446-1452`）：彻底删除由 `sil_iou` 乘常数构造 `ssim`/`lpips` 以及全部硬编码通过字段（`faceJevCriticScore=max(0.85, ssim)`, `microsurface_b256_passed=True`, `digitCount=5` 等），未实测项一律输出 `None` 并显式标 `measured=False`；修复 `mcp_executor.py:1324-1334` DINOv2 改为比较“变形后渲染图 vs 目标参考图”；
  3. [recon/delight.py](../../../python/synapse/recon/delight.py)（`L200-215`）：用 SH 辐照度重建 `albedo * sh_shading` 计算真实 `specular_map` 与 `delta_e_residual`，消除 `(rad/shading)*shading == rad` 恒等式；
  4. [recon/multiview.py](../../../python/synapse/recon/multiview.py)（`L1413-1426`）：移除 `_FoundaryGen3DAdapter` 静默回退 1500+ 顶点 UV 球（缺真实服务显式抛 `BackendUnavailableError(30)` 并透传编码后关键帧）；修复 [recon/pipeline.py](../../../python/synapse/recon/pipeline.py)（`L623-627, 678-680`）禁止自对比深度与伪造 `jev_score`；
  5. [couture/bench.py](../../../python/synapse/couture/bench.py)（`L589-602, 770-774, 839-841, 889`）：移除用粗糙度 `.npy` 冒充法线 HF 能量、移除缺 `TANGENT` 伪造通过、移除向上钳位 `hf_energy`、升级 `G-CHS-03` 采样实际 Albedo 贴图；
  6. [physics/skeleton_recovery.py](../../../python/synapse/physics/skeleton_recovery.py)（`L242-365`）：`fit_external_smplx` 与 `recover_hand_towel_grasp_pins` 在真实模型未加载时显式抛 `BackendUnavailableError(30)` / `NotImplementedStageError(50)`，严禁冒充标签或输出恒等 `0.0 mm`；
  7. [recon/domains/](../../../python/synapse/recon/domains/__init__.py)（`geometry_ops.py:311,353`, `jewelry.py:378`, `footwear.py:411`, `hair_groom.py:160`, `apparel.py:235`）：缺失纹理/代理时标注 `unverified` 或判失败（不再静默通过），删除向平坦粗糙度注入 `sin*cos` 噪声与整网克隆伪宝石/水晶的作弊修复逻辑。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint && uv run pytest tests/test_face_tex_*.py tests/test_omnimorph_*.py tests/test_recon_*.py tests/test_rfc0120_*.py tests/test_physics_*.py -q
  ```
- **Done Definition (`NEG-V8-03`)**: 针对 7 处原漏洞构造专门回归负向测试（注入可见区漂移图、全黑/未渲染 Morph、无纹理高定资产、缺 SMPL-X 权重、空代理网格），全部精准拦截退出 `30/40/50`，零自对比假绿。

#### `PR-M92-04`: 评测反假绿、指标口径修正与三级基线溯源 (`Tier-S / Tier-C / Tier-G`)
- **分支**: `fix/m92-04-metrics-honesty-and-baseline-tiers` · **波次**: `W78` · **预估规模**: ~500 行 · **关闭差距**: `GAP-EVAL-01`, `GAP-EVAL-04`, `GAP-RECON-02`（部分）, `GAP-PERF-01`（部分）
- **精确改动清单**:
  1. [python/synapse/bench/compare.py](../../../python/synapse/bench/compare.py)（`L32, 298-314, 361-458`）：
     - 修复 `uv_stretch`（`[1.0, ∞)`）归一化为 `clamp(1.0 - (v - 1.0) / 1.0, 0, 1)`，使等距 UV `1.0` 得 `1.0`；
     - 禁止 `gate_pass_rate == 0.0`、`fvd_is_proxy == True` 或 `provenance_tier != "Tier-G"` 的运行结果获评 `passed=True` 或 `real_overall_winner`；
     - 修复 `_extract_flat_metrics` 禁止混池聚合顶层与逐场景重复键；
  2. [python/synapse/metrics/profiles.py](../../../python/synapse/metrics/profiles.py)（`L435-449`）：`evaluate_metrics_gate` 同步拦截 `dino_is_proxy > 0.5` 与 `lpips_vgg_is_proxy > 0.5`（与 `fvd_is_proxy` 同等待遇）；
  3. [python/synapse/metrics/perceptual.py](../../../python/synapse/metrics/perceptual.py)（`L183-340`）与 [image_quality.py](../../../python/synapse/metrics/image_quality.py)（`L42-59`）：修复 `backend="auto"` 真检测可用 PyTorch/Transformers/LPIPS（显式记录 `*_is_proxy`），为 DINOv2 增加全局模型缓存并迁移至 `cuda`（可用时）；
  4. [python/synapse/metrics/temporal.py](../../../python/synapse/metrics/temporal.py)（`L239, 485-502`）与 [pipeline/_bench_bundle_io.py](../../../python/synapse/pipeline/_bench_bundle_io.py)（`L81-98`）：缓存 `r3d_18` 模型并支持 CUDA；禁止对单条 `< 16f` 视频拆 2 帧切片伪算 `fvd_is_proxy=false`（样本不足显式标 `fvd_is_proxy=True` 或 `N/A`）；让默认 `metric="l1"` 走 `@aether//metrics` 原生加速；
  5. [python/synapse/metrics/face_texture.py](../../../python/synapse/metrics/face_texture.py)（`L404-458`）与 [scripts/run_4track_baseline.py](../../../scripts/run_4track_baseline.py)（`L463-472`）：将 `compute_relight_flip_proxy` 委托至 `image_quality.flip_error`（复用 `@aether//metrics`）；修正骨长漂移百分比除以真实骨段长度（非硬编码 `1000 mm`）；
  6. 清洗隔离失真基线 JSON：移除 `data/baselines/synapse_bench_4track/wan21_1_3b_l4_suite.json` 中伪造的 Track-1 数值与非法 `NaN`；重生成 `leaderboard.json` 对齐 `mock_clean.json` 溯源并将 `real_overall_winner` 诚实置 `null` 直至 `PR-M94-06` 真卡达标；为 `couture_bench`/`dynamic_4d_bench`/`jev_eval_bench`/`gentex_r6` 全部显式标注 `"provenance_tier": "Tier-S"`（`synthetic_contract_probe`）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint && uv run pytest tests/test_m90_anticheat_gates.py tests/test_eval_4track_coverage.py tests/test_metrics*.py tests/test_m51_governance.py -q
  ```
- **Done Definition (`NEG-V8-04`)**: `uv_stretch=1.0` 归一化得 `1.0`；`gate_pass_rate=0` 或 `dino_is_proxy=True` 必判 `passed=False`；全仓基线 JSON 通过 `json.loads(..., parse_constant=...)` 严格 RFC-8259 校验（零 `NaN`/`Infinity`）且 100% 携带合法 `provenance_tier`。

#### `PR-M92-05`: `JobBundleWorker` Stage、CLI 退出码与 `video_to_asset` 纠偏
- **分支**: `fix/m92-05-worker-stages-cli-and-schemas` · **波次**: `W78` · **预估规模**: ~480 行 · **关闭差距**: `GAP-PIPE-01`, `GAP-CLI-01`, `GAP-SCHEMA-01`
- **精确改动清单**:
  1. [pipeline/stages/inspect.py](../../../python/synapse/pipeline/stages/inspect.py)（`L166-170`）：修复 `inspect_refine` 禁止把 JSON 覆盖写入 `refined_mesh` `.glb` 路径（报告写入 `refine_report.json`，真实修复网格写入 `refined_mesh`）；
  2. [pipeline/video_to_asset.py](../../../python/synapse/pipeline/video_to_asset.py)（`L921-936, 1026, 1583, 1701`）：修复 `stage="stage2|3|4"` 仍无条件执行 Stage 1 的控制流 Bug，保留并传递 Stage 1 推理产物至 Stage 2/3；将直连 `asset-vault` / `render-farm` REST 调用抽离为可注入 `JobBundle`/connector 协议接口（默认走离线清单或显式注入连接器，回归 `NG-4`）；
  3. [pipeline/stages/core.py](../../../python/synapse/pipeline/stages/core.py)（`L26-63, 125`）、[stages/_core_io.py](../../../python/synapse/pipeline/stages/_core_io.py)（`L99`）与 [stages/recon.py](../../../python/synapse/pipeline/stages/recon.py)（`L215, 412`）：`fgpp_validate` 改为调用完整 `import_fgpp` + 15ch/NaN/矩阵校验；移除 `stages/_core_io.py:99` `np.tanh` 改用 `soft_knee_forward_tonemap`；`neural_video_generate` 未指定后端时默认 Fail-Closed（仅显式 `adapter="mock"` 走 Mock）；`kinematic_distill` 缺输入退码 `20`；消除 `delight_albedo` 重复跑 `ReconPipeline`；
  4. CLI 退出码与分发统一：[cli/_morph.py](../../../python/synapse/cli/_morph.py)（`L10-18, 526, 754`）对齐全局 `errors.py`（质量门禁失败退 `40`、未捕获异常退 `10`，并接入 `_run_with_json_mode` 统一日志静音）；修复 [cli/_couture.py](../../../python/synapse/cli/_couture.py)（`L115`）包入 JSON 包装器、[cli/_recon.py](../../../python/synapse/cli/_recon.py)（`L1819`）`face-texture` 质量失败退 `40`、[cli/_lora.py](../../../python/synapse/cli/_lora.py)（`L448`）非 `c_jev` 轨明确报 `NotImplementedStageError(50)` 禁止静默回落、[cli/_app.py](../../../python/synapse/cli/_app.py)（`L137`）修连字符 `cmd.replace("-", "_")` 分发；
  5. 同步补全 JSON Schema：[schemas/fgpp.v1.0.schema.json](../../../schemas/fgpp.v1.0.schema.json)（补齐 `save_metadata()` 输出键）、[schemas/job_bundle.v1.0.schema.json](../../../schemas/job_bundle.v1.0.schema.json)（补齐 3 个 `closure_type`、`write_capability` 联合类型与 `inputs`/`traceboard`）。
- **验收命令 (`ubuntu24`)**:
  ```bash
  just py-lint && uv run pytest tests/test_bundle_worker.py tests/test_cli*.py tests/test_rfc0116*.py tests/test_omnimorph_controller_and_benchmarks.py -q
  ```
- **Done Definition**: `inspect_refine` 输出合法网格 + 独立报告 JSON；全部 CLI 子命令（含 `morph`/`couture-synth`/`face-texture`）严格遵循 `0/10/20/30/40/50/60/61/62` 退出码；`FGPPSequence.save_metadata()` 100% 通过 `jsonschema.validate` 对 `schemas/fgpp.v1.0.schema.json` 校验。

#### `PR-M92-06`: 文档治理止血、`wire_guard`/`import_dag_guard`/`sync_ruff_ssot` 硬加固
- **分支**: `chore/m92-06-doc-governance-and-guard-hardening` · **波次**: `W78` · **预估规模**: ~450 行 · **关闭差距**: `GAP-DOC-01`, `GAP-DOC-03`, `GAP-XREPO-04`（检测层）, `GAP-GUARD-01`（仓内层）
- **精确改动清单**:
  1. 加固 [tools/wire_guard.py](../../../tools/wire_guard.py)：修复 `--check` 无效参数（`L1067`）；将 `schemas/asset_recon_spec.v1.schema.json` 纳入 9/9 全量校验；用真实 `FGPPSequence.save_metadata()` 样本验证 `fgpp.v1.0.schema.json`；重构 C++ `@aether//style` 校验器——用标识符边界正则提取结构体字段、默认值与 `kCurrentSchemaVersion`（消灭 `"tint" in "int"` 伪检），并增补 `SYN-RFC-0073..0076` 契约核验；
  2. 加固 [tools/import_dag_guard.py](../../../tools/import_dag_guard.py)：纳管 `python/dervgen_serving/` 验证单向依赖（禁止 `synapse` 导入 `dervgen_serving`）、对齐注释与全作用域实际行为、禁止 `UnicodeDecodeError` 静默跳过；加固 [tools/sync_ruff_ssot.py](../../../tools/sync_ruff_ssot.py) 同步校验 `lint.ignore` 与 `per-file-ignores`；
  3. 文档止血与归档：
     - 将已 100% 结项的 [PLAN-M88](PLAN-M88-PIPELINE-AND-SERVING-CLOSURE.md)、[PLAN-M89](PLAN-M89-DATASETS-ASSETS-AND-LICENSE-CLOSURE.md)、[PLAN-GNM-HEAD-INTEGRATION](PLAN-GNM-HEAD-INTEGRATION.md)（补全 `#435/#441` 与 `RFC 0127` 晋升指针）、[PLAN-HY-MOTION-INTEGRATION](PLAN-HY-MOTION-INTEGRATION.md) 归档至 `docs/archive/plans/` 并更新 `status: completed`；
     - 修正 [SYN-RFC-0076](../../SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md) §9（与页眉同步）、[SYN-RFC-0072](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md)（同步 `RFC 0127`、去 `avatar-stage`）、[DESIGN_3D_MODELING_PIPELINE_PANORAMA.md](../../DESIGN_3D_MODELING_PIPELINE_PANORAMA.md) §7.1（移除过期 HY-Motion 待办）、[WIRE_CONTRACTS.md](../../WIRE_CONTRACTS.md)（修正 FGPP 全称为 *Feature Guidance Package Protocol*）、[ARCHITECTURE.md](../../../ARCHITECTURE.md)（32 阶段补齐 `text_to_motion`、`@aether//style` 已落地、40 适配器与实测测试数）、[CHANGELOG.md](../../../CHANGELOG.md)（去重 `## [Unreleased]` 并补全 `#412–#492`）、并为其余 8 份 `SYN-RFC-*` 补全合法 OKF `rfc_status`。
- **验收命令 (`ubuntu24`)**:
  ```bash
  PYTHONPATH=python python3 tools/wire_guard.py --check --require-aether --require-style
  PYTHONPATH=python python3 tools/import_dag_guard.py --check
  python3 scripts/check_doc_links.py && uv run pytest tests/test_profiles_doc_sync.py -q
  ```
- **Done Definition**: `wire_guard` 实测检出 9/9 Schema 与真实 C++ 字段；`import_dag_guard` 覆盖 `synapse` + `dervgen_serving`；零文档自相矛盾与零断链。

---

### 里程碑 `M93`：跨仓契约真合龙与 Serving/Bridge 断链修复 (`Waves W79–W80` · 4 `synapse` + 2 跨仓协同)

#### `PR-M93-01`: RFC 0128 嵌入 `model_name` 对齐 `asset-vault` 与 `FoundaryClient` 服务目录单源化
- **分支**: `fix/m93-01-rfc0128-model-names-and-foundary-catalog` · **波次**: `W79` · **预估规模**: ~380 行 · **关闭差距**: `GAP-XREPO-03`, `GAP-SERV-02`
- **精确改动清单**:
  1. [python/dervgen_serving/clip_embedding.py](../../../python/dervgen_serving/clip_embedding.py)（`L38-39, 881`）：将规范模型标识对齐为 `"clip-vit-base-patch32"` 与 `"dinov2-vitb14"`（与 `asset-vault/internal/handler/visual_search.go:319`、`hybrid_search_filters.go:304`、`processing.go:247` 100% 字节对齐，并支持向后兼容 alias）；
  2. [python/synapse/bridge/foundary_client.py](../../../python/synapse/bridge/foundary_client.py)（`L26-90, 178-186, 534-640`）：`FOUNDARY_SERVICE_NAMES` 统一对齐全量 40 个 `SERVING_SERVICES`（补齐 20 项缺失服务，清理或标记废弃 10 项幽灵服务）；基类 `FoundaryTransport.poll_job()` 改为抛 `NotImplementedError` 消灭静默成功；`submit`/`submit_job`/`poll_job` 统一透传 `Authorization`、`TraceContext` 与 `Idempotency-Key`。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_rfc0128_clip_dinov2_serving.py tests/test_bridge_and_hitl.py -q`
- **Done Definition**: `clip_embedding` 回调载荷 `model_name` 精确为 `clip-vit-base-patch32` / `dinov2-vitb14`；`FoundaryClient.infer("wan4_open", ...)` 与 `"open_delight"`/`"face_gnm_fit"` 全部通过契约校验。

#### `PR-M93-02`: `dervgen_serving` `--model` 兼容、`VRAMBudgetManager` 真接管与适配分层清理
- **分支**: `fix/m93-02-serving-cli-vram-and-adapter-tiers` · **波次**: `W79` · **预估规模**: ~520 行 · **关闭差距**: `GAP-XREPO-01`（`synapse` 侧）, `GAP-SERV-01`, `GAP-XREPO-06`
- **精确改动清单**:
  1. [python/dervgen_serving/server.py](../../../python/dervgen_serving/server.py)（`L198, 220-224, 720-822, 913-970`）：
     - 为 `--service` 增加 `--model` 兼容别名（避免跨仓发版期间 `foundary` 启动崩溃）；
     - 实例化 `VRAMBudgetManager` 时接线真实 `allocated_vram_probe`（`torch.cuda.memory_allocated`）激活碎片看门狗；
     - 将 `CatalogEmbeddingService` 纳入 `VRAMBudgetManager` 显存预算核算，并让 `Base3DModelAdapter` 复用统一 `_model_handle` 驱逐钩子；
  2. [python/dervgen_serving/studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py)（`L1841` 及 18 个虚构/合成适配器）：修复 `face_flame_fit` 改调正确 `mediapipe.tasks.python.vision.FaceLandmarker.create_from_options`（消灭必崩 `from_pretrained`）；将 18 个无真实上游包/纯测试网适配器显式标注 `runtime_tier = "experimental_worker_only" | "synthetic_harness"`，在 `/v1/models` 透明披露状态，禁止伪装生产就绪；
  3. [python/pyproject.toml](../../../python/pyproject.toml)（`L20-28`）：补全 `[gpu]`/`[vision]` 可选依赖声明（`safetensors`, `transformers`, `diffusers`, `onnxruntime`, `mediapipe`, `open-clip-torch`），并标注 `aether-py` / `aether-traceboard` 升级锚点（配合 `aether 0.17.6` 发版）。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_dervgen_serving.py tests/test_vram_manager.py tests/test_m88_03_serving_adapters_deproxy.py -q`
- **Done Definition**: `python3 -m dervgen_serving.server --model wan4_open --check-weights` 零 `argparse` 错误；`VRAMBudgetManager` 真实触发碎片告警与嵌入服务核算；`/v1/models` 清晰输出每个适配器的 `runtime_tier` 与 `commercial_allowed`。

#### `PR-M93-03`: 修复 5 处空载荷/404 HTTP Bridge、对齐 `@aether//style 2.1.0` 与 `tecton` CommandIR
- **分支**: `fix/m93-03-http-bridges-aether-style21-and-commandir` · **波次**: `W79` · **预估规模**: ~540 行 · **关闭差距**: `GAP-PIPE-02`, `GAP-XREPO-04`, `GAP-XREPO-05`
- **精确改动清单**:
  1. 修复 5 处空载荷/404 跨服务断链：
     - [recon/bench_adapters.py](../../../python/synapse/recon/bench_adapters.py)（`L306`）：对齐 `POST /v1/{service}` 与 `{"outputs": ...}` 信封；
     - [recon/domains/orchestrator.py](../../../python/synapse/recon/domains/orchestrator.py)（`L271-287`）：编码并传输真实 `ctx.views_rgba`、`ctx.orientation_maps` 与 `ctx.camera_rig`；
     - [refine/pipeline.py](../../../python/synapse/refine/pipeline.py)（`L425-432`）：编码传输真实 `crop_acescg` 像素与 FGPP 先验；
     - [recon/tracking.py](../../../python/synapse/recon/tracking.py)（`L930-935`）：编码传输真实视频帧；
     - [recon/face_tex/ingest.py](../../../python/synapse/recon/face_tex/ingest.py)（`L283-324`）：实装 `ServingFaceParser` 通过 `safe_urlopen` 调用 `/v1/face_parsing`；
     - [bridge/sam2_transport.py](../../../python/synapse/bridge/sam2_transport.py)（`L339-348, 464-484`）：透传全部多点点击、`point_labels` 与 `mask`，删除带偏移 Bug 的 `_box_dilate` 改为复用 `render_core.morphology.binary_dilation`；修复 [composite/mask.py](../../../python/synapse/composite/mask.py)（`L269`）空 `combined_mask` 崩溃；
  2. 对齐已落地的 `@aether//style 2.1.0`：[style/descriptor.py](../../../python/synapse/style/descriptor.py)、[style/profile_mapper.py](../../../python/synapse/style/profile_mapper.py)、[style/extractor.py](../../../python/synapse/style/extractor.py)（`contrast`/`saturation` 限幅对齐）、[style/aces_color.py](../../../python/synapse/style/aces_color.py)（`ciede2000_delta_e` 委托 `aether_bridge.native_compute_ciede2000`，`_HAS_NATIVE` 接入缓存重置），新增 `` `schemas/style_profile.v2.1.0.schema.json` `` 与 `aether::style::StyleProfile` 4 层格式兼容映射；
  3. [bridge/hitl.py](../../../python/synapse/bridge/hitl.py)：新增 `to_tecton_command_group_ir()` / `from_tecton_command_group_ir()` 双向转换器，严格对齐 `tecton/packages/types/src/command-ir.ts` 字段。
- **验收命令 (`ubuntu24`)**: `just py-lint && PYTHONPATH=python python3 tools/wire_guard.py --check --require-aether --require-style && uv run pytest tests/test_style*.py tests/test_composite*.py tests/test_sam2*.py tests/test_bridge_and_hitl.py -q`
- **Done Definition**: 5 处远程调用单测使用本地 loopback HTTP 桩断言请求体含真实编码图像/视频张量（零空载荷）；`@aether//style 2.1.0` 字段/默认值/范围通过 `wire_guard` 校验；`CommandIR` 往返转换无字段丢失。

#### `PR-M93-04`: `ProviderRouter` 语义对齐、`CloudAdapters` 真异步轮询与 `Fulgur/Caelum` Bridge 封装
- **分支**: `fix/m93-04-router-cloud-and-engine-bridges` · **波次**: `W80` · **预估规模**: ~440 行 · **关闭差距**: `GAP-SERV-02`, `GAP-VIDEO-02`（云端部分）, `GAP-CLEAN-01`
- **精确改动清单**:
  1. [orchestration/provider_router.py](../../../python/synapse/orchestration/provider_router.py)（`L510-534`）：修正跨模态错配替换（`hairstep_strand_v1 → classical_orientation_strand_solver`；对无同模态商用替代的 `hamer`/`composable_human`/`dust3r_sam2` 默认 Fail-Closed 抛 `10` 而非错误替换为 `wham_comm`/`trellis2`），并纳入 `veo`/`kling1.5`/`seedance2.5`/`wan2.1`/`vace` 统一路由；
  2. [adapters/cloud.py](../../../python/synapse/adapters/cloud.py)（`L136, 952-974`）：重写 `GoogleGenAITransport.submit_segment()` 对接真实 `google-genai` `GenerateVideosOperation` 异步轮询与 MP4 下载并透传首尾锚点图；移除 `_encode_png_bytes` 静默输出非标 `SYNAPSE_RAW_IMG` 回退（改用纯 stdlib PNG 编码器）；
  3. [bridge/caelum_bridge.py](../../../python/synapse/bridge/caelum_bridge.py) & [bridge/aether_bridge.py](../../../python/synapse/bridge/aether_bridge.py) & [render_core/rasterizer.py](../../../python/synapse/render_core/rasterizer.py)（`L157`）：封装 `FGPPBatchSession` 与带缓存 `OcioProcessor` 入 `caelum_bridge.py`，移除 `rasterizer.py` 直导 `caelum._native`，为 `aether_bridge` 补齐线程锁与统一异常传播语义。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_cloud_adapters.py tests/test_rfc0116_video_to_asset.py tests/test_upstream_reuse_parity.py -q`
- **Done Definition**: `ProviderRouter` 禁止跨模态错替；`GoogleGenAITransport` 在模拟长异步 `GenerateVideosOperation` 轮询下通过闭环；`render_core` 零直导 `caelum._native`。

#### `PR-M93-05` `[Cross-Repo Companion: foundary]`: 修复 `foundary` RFC-0116/0120/0128 Serving 配方与 VRAM 同步
- **目标仓库**: `dervgen/foundary` · **分支**: `fix/m93-05-align-dervgen-serving-recipes` · **波次**: `W80` · **预估规模**: ~360 行 · **关闭差距**: `GAP-XREPO-01`
- **精确改动清单**:
  1. `foundary/internal/service/serving_recipes.go:189-288`：将 `wan4_open` / `diffusion_renderer` / `gvhmr_motion` / `vdm_upscaler_8k` 启动参数改为 `--service <id> --host 0.0.0.0 --port 8000` 并补齐 wheelhouse bootstrap；
  2. 清理 4 个幽灵服务（`dust3r`, `metric3d-v2`, `cotracker3`, `intrinsic-image`），补齐 `clip_embed`（RFC 0128）、`couture_synth`、`motion_extract`、`open_delight`、`wham_comm` 与 5 个 `face_*` 配方，并对齐 6 项 `min_vram_gb` 规格与 `dervgen_serving` 一致；
  3. 新增 Go 单元测试锁定全部 recipe CLI 参数仅含合法 `dervgen_serving` flags。
- **验收命令 (`ubuntu24`)**: `cd /root/work/workspaces/<user>/foundary && go test ./internal/service/... ./internal/handler/...`

#### `PR-M93-06` `[Cross-Repo Companion: render-farm + asset-vault + forgekit]`: 接通 `SynapseWorkerExecutor` 与跨仓联调
- **目标仓库**: `dervgen/render-farm`、`dervgen/asset-vault`、`dervgen/forgekit` · **波次**: `W80` · **预估规模**: ~480 行 · **关闭差距**: `GAP-XREPO-02`, `GAP-XREPO-03`, `GAP-XREPO-05`
- **精确改动清单**:
  1. `render-farm`: 在 `internal/worker/executor/default_registry.go` 注册 `SynapseWorkerExecutor`（实际通过 `synapse worker run --bundle <manifest> --json` 消费标准 `JobBundle`），为 `VideoToAssetExecutor` 注入真实 `StageRunner`，修复 `AIInferenceExecutor` 禁止对 `MeshClean`/`QuadRetopo`/`TurntableThumb` 静默回退 `/v1/human_parsing`，并扩展 `ClosureType` 覆盖 `couture_synth`/`morph_run`/`video_to_asset` 与阶段映射表；
  2. `asset-vault`: 新增集成测试覆盖 `dervgen_serving` 回调写入 `clip-vit-base-patch32` & `dinov2-vitb14` 后 `visual_search` 与 `hybrid_search` 100% 召回；
  3. `forgekit`: 重新构建并提交最新 `packages/mcp-server/dist/cli.js` 消除 Dec 2 过期构建漂移。
- **验收命令 (`ubuntu24`)**: `go test ./internal/worker/... ./internal/domain/...`（`render-farm`）+ `go test ./internal/handler/...`（`asset-vault`）+ `pnpm --filter @dervgen/forgekit-mcp-server test`（`forgekit`）。

---

### 里程碑 `M94`：四大黄金垂直切片实算法打穿与全真 GPU 基线封板 (`Waves W81–W82`)

#### `PR-M94-01`: Wan 2.1 / VACE / Scheduler 视频生成真实链路闭环 (`VS-4` 推理)
- **分支**: `feat/m94-01-wan-vace-scheduler-real-chain` · **波次**: `W81` · **预估规模**: ~520 行 · **关闭差距**: `GAP-VIDEO-01`, `GAP-VIDEO-02`
- **精确改动清单**:
  1. [adapters/scheduler.py](../../../python/synapse/adapters/scheduler.py)（`L702-718, 940-999`）：在 `inject_spatial_memory_control()` 中用 `view_matrix[:3, :3]` 将世界系 `spatial_ref_normal` 旋转至相机系再融合（修复坐标系混叠）；重构 `compute_latent_flow_operator()` 按实际光流一致性/深度遮挡判定掩膜（移除 `mag < 5.0` 误杀）、按 `spatial_block=8` 正确缩放位移并向量化池化；
  2. [adapters/wan.py](../../../python/synapse/adapters/wan.py)（`L190, 527, 807-842, 924-1086`）与 [adapters/wan_diffusers.py](../../../python/synapse/adapters/wan_diffusers.py)（`L542-611`）：真正打通非首窗口 `intermediate_window` 潜空间 `warm_start_latents` 注入与 `flow_meta` 注意力偏置消费；修复 `FoundaryHttpTransport` 编码 `np.ndarray` 防止 `json.dumps` 崩溃并统一底层走 `FoundaryClient`；修正 `_RADIANCE_NORM_MAX` 缩放与文档一致；
  3. [adapters/vace.py](../../../python/synapse/adapters/vace.py)（`L396, 805-826, 1102-1149`）：在 `DiffusersVaceBackend` 真正注入 7ch FGPP 深度/法线条件通道，并将 `FoundaryVaceBackend` 默认路由对齐至 `dervgen_serving` 已注册服务端点（补注册 `/v1/vace` 或统一至 `/v1/wan4_open` 变体参数）。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_wan_adapter.py tests/test_vace_adapter.py tests/test_scheduler.py tests/test_spatial_memory.py -q`
- **Done Definition**: 旋转相机下的空间记忆法线与相机系 GT 余弦相似度 `> 0.99`；多窗口推理实测调用潜空间 `fuse_overlapping_latents` 且 `flow_meta` 生效；`FoundaryHttpTransport` 传含 `np.ndarray` 的 `extra` 零崩溃。

#### `PR-M94-02`: Wan 2.1 LoRA Flow-Matching 数学修正与 fp16/真解码 `Flow-GRPO` (`VS-4` 训练)
- **分支**: `fix/m94-02-wan-flow-matching-and-real-grpo` · **波次**: `W81` · **预估规模**: ~540 行 · **关闭差距**: `GAP-TRAIN-01`, `GAP-TRAIN-03`（训练部分）
- **精确改动清单**:
  1. [training/_lora_losses.py](../../../python/synapse/training/_lora_losses.py)（`L18-30, 67-93, 188-192`）：对齐 Diffusers `WanPipeline` / `FlowMatchEulerDiscreteScheduler` 的 `t ∈ [0, 1000]` 缩放与速度目标 `v = eps - x_0`（同时支持旧测试兼容配置开关与显式契约断言）；为 Diffusers `WanTransformer3DModel` 挂载 `ControlNeXtPatchifyStem` 钩子使 `fgpp_cond` 真正参与前向与梯度反传；
  2. [training/backbone.py](../../../python/synapse/training/backbone.py)（`L390-404`）、[training/bucketing.py](../../../python/synapse/training/bucketing.py)（`L352`）、[training/losses.py](../../../python/synapse/training/losses.py)（`L548-575`）与 [training/qlora.py](../../../python/synapse/training/qlora.py)（`L149, 186, 286`）：`run_lora_shard_training` 改用流式 `FrameBucketSampler`（零全量 RAM 预载，支持 `B >= 1`）；修复 `LocalDPO` 在 `B > 1` 下的批次坍缩 Bug；按 GPU compute capability 自动选 `fp16`（T4 SM7.5）vs `bf16`（Ampere+）；修复 `QLoRA` 8-bit 分支、缓存 codebook 并补齐 `_BnbQLoRALinear.weight_numel`；
  3. [rl/sde_explorer.py](../../../python/synapse/rl/sde_explorer.py)（`L183-211`）与 [rl/flow_grpo.py](../../../python/synapse/rl/flow_grpo.py)（`L184-245, 643-655`）：为 `SDEExplorer` 与 `FlowGRPOTrainer` 补齐 `torch.autocast` + `GradScaler` 与 5D 潜变量默认形状支持真实 fp16/bf16 GPU；实现真实 `WanVaeDecodedCandidateBuilder`（调用 `AutoencoderKLWan.decode` 输出真实视频帧并计算真实物理/FGPP 奖励，替代 `latent_finiteness_proxy`）。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_lora_trainer.py tests/test_qlora.py tests/test_local_dpo.py tests/test_flow_grpo.py -q`
- **Done Definition**: `WanTransformer3DModel` 在 `fp16` 模拟下执行 Flow-Matching SFT、LocalDPO（`B=2`）与 `FlowGRPOTrainer`（含 `fgpp_cond` 梯度非零验证）全部通过，零 dtype 崩溃、零隐式 `fgpp_cond` 丢弃。

#### `PR-M94-03`: RSI 飞轮真实数据闭环、`auto_fix` 实装与 3D/VLM 训练轨诚实化 (`VS-3`/`VS-4`)
- **分支**: `feat/m94-03-real-rsi-loop-and-honest-tracks` · **波次**: `W81` · **预估规模**: ~500 行 · **关闭差距**: `GAP-TRAIN-02`, `GAP-TRAIN-03`（3D/VLM 部分）, `GAP-RECON-02`（自愈部分）
- **精确改动清单**:
  1. 打通 `PreferencePair` JSONL 真实消费链：修复 [cli/_rl.py](../../../python/synapse/cli/_rl.py)（`L221`）消除双 Schema 混写与错误 `golden_count` 统计；在 [training/feature_store.py](../../../python/synapse/training/feature_store.py) 新增 `ingest_preference_pairs_jsonl()` 解析 `chosen_uri`/`rejected_uri` 并写入成对 WebDataset 分片；在 [rl/orchestrator.py](../../../python/synapse/rl/orchestrator.py)（`L179-325`）实际调度 `dpo`/`mdpo`/`local_dpo`/`dense_dpo` 训练步骤、落盘挖掘偏好对并维护真实检查点路径回滚；
  2. [rsi/promotion_gate.py](../../../python/synapse/rsi/promotion_gate.py)（`L471-587`）：为 `evaluate_recon_rsi_promotion` 补齐 `math.isfinite` 校验与空 `per_task_scores` 拒收；
  3. [inspect/auto_fix.py](../../../python/synapse/inspect/auto_fix.py)（`L491-591`）与 [inspect/flywheel_exporter.py](../../../python/synapse/inspect/flywheel_exporter.py)（`L279`）：`auto_remesh` 真正委托 `@aether//geo` 重拓扑（不可用时退码 `30`/`50`）、`auto_inpaint_texture` 未配推理后端时显式退码 `30`、`fscore_delta` 改为真实点云 F-score 计算；`flywheel_exporter` 补齐 3 项 QuadJev 动作分流（不再静默 `skipped`）；
  4. 诚实化未实装实验轨：[training/quadforge_tracks.py](../../../python/synapse/training/quadforge_tracks.py) 与 [training/jev_trainer.py](../../../python/synapse/training/jev_trainer.py) 显式标记 `experimental=True`——默认模式对尚未接通的 3D/VLM 基座微调抛 `NotImplementedStageError(50)`（保留显式 `--experimental-linear-baseline` 供离线原型实验），杜绝以 `mse_loss` 桩伪充生产训练。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_rl_closed_loop_orchestrator.py tests/test_rsi_promotion_gate.py tests/test_inspect*.py tests/test_quadforge*.py -q`
- **Done Definition**: `flywheel_exporter → pair_builder → feature_store.ingest_preference_pairs_jsonl → orchestrator(mode="dpo")` 在 CPU 夹具上跑通真实偏好对入库与权重文件级晋级/回滚；QuadJev 3 动作不再 `skipped`。

#### `PR-M94-04`: 高定 (`Couture`) & 多品类重建真实 3D 产出与 4K 高频人脸接口 (`VS-1`)
- **分支**: `feat/m94-04-real-couture-domains-and-face-hf` · **波次**: `W82` · **预估规模**: ~540 行 · **关闭差距**: `GAP-FAKE-04`, `GAP-SERV-01`（6 个 3D 适配器）, `GAP-ARCH-05`（部分）
- **精确改动清单**:
  1. [python/dervgen_serving/studio_adapters.py](../../../python/dervgen_serving/studio_adapters.py)（`L806-813`）及新增隔离 Worker 模板：为 `trellis2`、`hunyuan3d`、`triposg`、`mv_adapter_iclight` 对齐真实上游 Python API 签名（PIL Image / `seed` / `mesh` 导出），消除必崩的泛型 `.run(inputs=..., params=...)`；
  2. [python/synapse/couture/synth.py](../../../python/synapse/couture/synth.py) 与 [dervgen_serving/adapters.py](../../../python/dervgen_serving/adapters.py)（`L2120-2234`）：斩断 `synth.py ↔ CoutureSynthAdapter` 循环元数据壳——真正消费上游生成网格、执行分件材质绑定并落盘真实 `.glb` + OpenPBR 贴图（缺失真服务时显式 Fail-Closed 退码 `30`，仅 `--dry-run-contract` 走契约检查），与 `recon/domains/{apparel,footwear,jewelry}` 共享同一套 OpenPBR 预设常量；
  3. [recon/domains/](../../../python/synapse/recon/domains/__init__.py)：修复 `geometry_ops.py:177` 凹腔 SDF 符号判定（改用广义绕数 / 符号射线奇偶检测）并注册 `FacePbrPack` 薄桥接至 `face_tex`（闭合 `AssetDomain.face_pbr` 声明）；
  4. [recon/face_tex/delight_pbr.py](../../../python/synapse/recon/face_tex/delight_pbr.py)：新增受 `NEG-FT03`（真非自对比 `visible_protect_delta_e00 <= 1.5`）护栏保护的 4K 高频微细节残差（`R6c` 高通写入 `micro_normal` / `displacement`）生产接口，并在 `face_tex/fitting.py:902` 强制开启 `verify_sha256=True`。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_rfc0120_couture_and_viseme.py tests/test_domain_recon_pipeline.py tests/test_face_tex_*.py -q`
- **Done Definition**: `couture-synth`（注入模拟真实网格 runner）写出可被 `inspect_glb_summary` 校验的多分件 `.glb` + 贴图；凹腔鞋楦 SDF 测试符号 100% 准确；`AssetDomain` 全部枚举均已注册。

#### `PR-M94-05`: 动态 4D、局部解剖精修与物理仿真真实现 (`VS-2`)
- **分支**: `feat/m94-05-refine-mitsuba-and-mujoco-real` · **波次**: `W82` · **预估规模**: ~480 行 · **关闭差距**: `GAP-RECON-01`, `GAP-PERF-01`（部分）
- **精确改动清单**:
  1. [refine/pipeline.py](../../../python/synapse/refine/pipeline.py)（`L228-455, 747-881`）与 [refine/hand.py](../../../python/synapse/refine/hand.py)、[refine/face.py](../../../python/synapse/refine/face.py)：为 `LocalRefinementPipeline.run()` 与 `run_anatomical_refine_job()` 接入 `depth_maps`、`normal_maps`、`gallery`、`foundary_client` 与 `strict` 模式；对全帧/全 ROI 执行 Tier-2 LPIPS 门禁（修复仅检首帧首 ROI Bug）；修复 `tiled_executor.py:113` 严禁以检测置信度替代解剖质量分；缺失真实 MANO/ArcFace 后端时在 `strict=True` 下 Fail-Closed 退码 `30`（非静默原图直通）；
  2. [recon/loop/mitsuba_optimizer.py](../../../python/synapse/recon/loop/mitsuba_optimizer.py)（`L450-550`）：接入真实 Mitsuba 3 `load_dict` (`principled` BSDF + `mi.render()`) 可微渲染路径与 `tv_weight` 正则（纯 DrJit 简化器更名为 `DrJitLambertianOptimizer` 明确边界）；
  3. [physics/mujoco_evaluator.py](../../../python/synapse/physics/mujoco_evaluator.py)（`L51-176, 263-314`）与 [physics/analytical_evaluator.py](../../../python/synapse/physics/analytical_evaluator.py)（`L203, 239`）：修复 MJCF `contype`/`conaffinity` **启用肢体自碰撞**并升级为多帧 PD 轨迹跟踪（不再仅跑 40ms 第 0 帧被动布娃娃）；将 `analytical_evaluator` 改为人体节段质量加权 CoM、腾空帧不把空中脚投影为支撑多边形；
  4. [recon/pipeline.py](../../../python/synapse/recon/pipeline.py)（`L495-503`）与 [recon/interaction_solver.py](../../../python/synapse/recon/interaction_solver.py)：用 `kinematics.detect_foot_contacts` 速度+离地高度真检测替换 15 帧交替硬编码；将 `interaction_solver` $O(N\times M)$ 稠密 `cdist` 替换为 BVH / `cKDTree` 近邻查询。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_refine*.py tests/test_closed_loop*.py tests/test_physics*.py tests/test_recon_pipeline*.py -q`
- **Done Definition**: `MuJoCo` 故意输入双臂穿胸序列可真实检出自碰撞穿透；`LocalRefinementPipeline(strict=True)` 缺真实后端退出 `30`；`ReconPipeline` 足底触地不再硬编码 15 帧周期。

#### `PR-M94-06` `[Colab L4/A100 GPU + win-dev 实机]`: 真 Fulgur FGPP、ControlNeXt 首版微调与 `M90-06`/`M91-02/03` 实卡真基线封板
- **分支**: `chore/m94-06-real-gpu-controlnext-and-tier-g-baselines` · **波次**: `W82` · **预估规模**: ~420 行 · **关闭差距**: `GAP-EVAL-02`, `GAP-EVAL-03`（FGPP 部分）, `GAP-VIDEO-01`（训权部分）
- **前置准备**: `PR-M92-01..06`、`PR-M93-01..04`、`PR-M94-01..05` 全部合入 `main`。
- **执行步骤（严格遵循 `distributed-render-calibration` 三阶段校准与 `runtime.unassign()` 铁律）**:
  1. **`win-dev` 物理 GPU**: 用真实 `fulgur` Vulkan 重新导出 `track_b_course_102_pbr_{17f,97f}` 黄金 EXR + Beauty GT（刷新 `golden_dataset_manifest.json` 消灭 `SoftwareRasterizer` 假冒），并完成 `fulgur` vs `caelum-core` 双渲染器抽样实测报告；
  2. **修复 `scripts/_colab_real_gpu.py`**: 删除 E1 亮度伪深度回退与 E7 16 节点火柴人伪 Oracle，改为接入真实 `WanVaeDecodedCandidateBuilder` 与物理指标；
  3. **Colab L4/A100 实卡执行**:
     - 基于真 `fulgur` FGPP + `PR-M94-02` 修正后的 Flow-Matching 训练首版 ControlNeXt 7ch 权重（归档至 Google Drive CAS），跑通 `Synapse-Bench` 50 场景实卡验证（目标脱离 `4.9 dB / 0% pass` 达真实非零通过率）；
     - 跑通 `colab_runner.py --mode real-gpu --exp all`（真 E1–E7，`mock_fallbacks_used: []`）并归档摘要 JSON；
     - 跑通 `run_serving_parity_suite.py --mode real-gpu --json`（离线库 vs HTTP Serving 数值 Parity + 单卡 L4/T4 连续 4+ 模型轮换真 CUDA VRAM LRU 压测，常驻漂移 `< 128 MiB`）；
     - 固化全部 6 份 `Tier-G` 真实 GPU 基线 JSON：`data/baselines/synapse_bench_4track/leaderboard.json`、`benchmarks/recon_bench/baseline_v1.json`（录入真实 4 模型 GPU 锚点）、`benchmarks/motion_bench/baseline_v1.json`（全 22 片段）、`benchmarks/face_tex_bench/baseline_v2.json`（GPU 商用轨）、`benchmarks/couture_bench/baseline_v1.json`（真 3D 产出）与 `benchmarks/jev_eval_bench/baseline_v1.json`（真 vLLM 盲测）；
  4. **强制停机核验**: `finally` 清除 `/content/.rclone_drive.conf`，执行 `colab stop` 并核验 `Active assignments: 0`。
- **Done Definition (`NEG-V8-05`)**: 全部 6 份 `Tier-G` 基线 JSON 满足 `provenance_tier == "Tier-G"`、`is_mock == false`、`is_synthetic_fixture == false`、`*_is_proxy == false`、`fallback_used == false`、`git_sha` 非空；Colab E1–E7 与 Serving Parity 报告双落盘。

---

### 里程碑 `M95`：架构去重、巨石拆解与评测/脚本整合 (`Waves W83–W84` · 纯 `ubuntu24` CPU)

#### `PR-M95-01`: 公共基础层收口（`synapse.io.glb`、`bridge.wire_codec` 与死代码清除）
- **分支**: `refactor/m95-01-shared-glb-wire-codec-and-cleanup` · **波次**: `W83` · **预估规模**: ~520 行 · **关闭差距**: `GAP-ARCH-03`, `GAP-ARCH-04`, `GAP-ARCH-06`, `GAP-DOC-03`
- **精确改动清单**:
  1. 新建 Tier-1 `` `python/synapse/io/glb.py` ``、`` `python/synapse/io/obj.py` `` 与 `` `python/synapse/io/hashing.py` ``：统一合并全仓 6 套 GLB 解析/写出器、4 套 `.obj` 解析器与 8 份 `_sha256_file`；
  2. 新建 Tier-0 `` `python/synapse/bridge/wire_codec.py` ``：统一合并 3 套带上限 `__ndarray__` zlib+b64 编解码、3 套 W3C `traceparent` 生成器与 2 套 CUDA dtype 选择器；
  3. 清除死代码与退役遗留：[composite/detector.py](../../../python/synapse/composite/detector.py)（删除 150 LOC 未使用重复函数）、退役 `bridge/vg_bridge.py` / `render_core/backend.py`（保留薄弃用提示或迁完所有调用方）、移除 `cli/_generate.py` 未注册入口、修复 `models/loader.py:164` 茶壶注释与 `viewer/static_html.py` 空位置/相对路径 Bug、`telemetry.py` 扩展多模型配置表。
- **验收命令 (`ubuntu24`)**: `just py-lint && PYTHONPATH=python python3 tools/import_dag_guard.py --check && uv run pytest tests/ -m "not slow" -n auto -q`

#### `PR-M95-02`: 拆分 43.6k LOC `synapse.recon` 单体 —— 独立 Tier-2 `synapse.mocap` 包
- **分支**: `refactor/m95-02-extract-synapse-mocap-package` · **波次**: `W83` · **预估规模**: ~480 行（以 `git mv` 与薄转发为主） · **关闭差距**: `GAP-ARCH-01`
- **精确改动清单**:
  1. 新建 Tier-2 包 `` `python/synapse/mocap/` ``，承接原 `recon/` 下 ~12.5k LOC 动捕与骨骼动画模块（`motion_extract`, `multi_person`, `kinematics`, `retargeting`, `bvh_loader`, `mocap_library`, `open_motion_datasets`, `hymotion_codec`, `hymotion_client`, `human_motion_fusion`, `combat_tracking`, `aquatic_mocap_distill`）；
  2. 在 `synapse.recon` 保留 1 个大版本兼容的轻量重导出垫片（带 `DeprecationWarning`）确保零破坏既有调用方；
  3. 同步更新 [tools/import_dag_guard.py](../../../tools/import_dag_guard.py) `TIER_MAP` 与 [ARCHITECTURE.md](../../../ARCHITECTURE.md) §3.1 模块目录树。
- **验收命令 (`ubuntu24`)**: `just py-lint && PYTHONPATH=python python3 tools/import_dag_guard.py --check && uv run pytest tests/test_profiles_doc_sync.py tests/test_hymotion_*.py tests/test_motion_*.py tests/test_kinematics*.py -q`

#### `PR-M95-03`: 拆解 Top 20 超长巨石文件（收敛至 `<= 800 LOC` 红线）
- **分支**: `refactor/m95-03-decompose-monolith-modules` · **波次**: `W83` · **预估规模**: ~550 行（结构拆分零行为变更） · **关闭差距**: `GAP-ARCH-02`, `GAP-ARCH-05`
- **精确改动清单**:
  1. 拆解 `python/dervgen_serving/studio_adapters.py`（3,269L）与 `adapters.py`（2,947L）按域拆分至 `` `python/dervgen_serving/adapters/{base,video,recon3d,face,motion,legacy_harness}.py` ``；
  2. 拆解 `morph/{benchmarks.py (2,325L), controller.py (1,729L), mcp_executor.py (1,495L)}` 并消除 `DomainGateReport` 与 `recon/domains/base.py:262` 同名冲突；
  3. 拆解 `cli/_recon.py`（2,111L）、`bench/face_tex_ablation.py`（1,989L）、`training/feature_store.py`（1,891L）、`pipeline/video_to_asset.py`（1,832L）、`metrics/motion_fidelity.py`（1,577L）、`tools/wire_guard.py`（1,314L）；确保全部拆出子模块 `<= 800 LOC` 且公共导出 100% 向后兼容。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run mypy --strict python/synapse python/dervgen_serving tools/ && uv run pytest tests/ -m "not slow" -n auto -q`

#### `PR-M95-04`: 15 套评测基准收敛为 5 大标准域 CLI 套件 (`synapse bench <video|recon|face|motion|quality>`)
- **分支**: `feat/m95-04-unify-five-canonical-bench-suites` · **波次**: `W84` · **预估规模**: ~520 行 · **关闭差距**: `GAP-EVAL-05`, `GAP-EVAL-03`（`*_suite_ext_v1` 孤立资产接线）
- **精确改动清单**:
  1. 扩展 [cli/_bench.py](../../../python/synapse/cli/_bench.py) 统一承载 5 大标准域子命令（全部强制 `--json`、统一 `ExitCode`、统一 `provenance_tier` 报告头）：
     - `synapse bench video`（4-Track）；
     - `synapse bench recon`（整合 ReconBench-v1 + DomainRecon 并**接通孤立的 4 份 `*_suite_ext_v1.json`** + Couture + E2E-ReconRig）；
     - `synapse bench face`（整合 FaceTexBench-v2 + GenTex-Bench，正式弃用 v1）；
     - `synapse bench motion`（整合 MotionBench-v1.1 + HY-Motion + Dynamic4D）；
     - `synapse bench quality`（整合 Jev-Eval-Bench 补齐 `--json` + OmniMorph + RSI-Flywheel-Eval）；
  2. 在 `gen_tex_bench.py` 真正读取解析 `gentex_recipes_v1.yaml`（修复“仅检查存在但从不读取”缺陷），在 `couture_e2e_bench.py` 与 `dynamic_4d_bench.py` 增加真实外部资产/轨迹注入入口（不再仅接受空参硬编码跑批）；
  3. 同步简化 [justfile](../../../justfile) 统一调用 `synapse bench <domain> ...`。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_cli_bench*.py tests/test_eval_*.py tests/test_domain_recon_bench_and_flywheel.py -q`

#### `PR-M95-05`: `scripts/` 深度瘦身（29.3k → `<6k` LOC）与 Colab 脚本收敛
- **分支**: `refactor/m95-05-slim-scripts-and-unify-colab-runners` · **波次**: `W84` · **预估规模**: ~480 行 · **关闭差距**: `GAP-EVAL-06`, `GAP-EVAL-07`, `GAP-COLAB-01`
- **精确改动清单**:
  1. 将 `scripts/run_serving_parity_suite.py`（2,098L）、`scripts/run_cpu_verification.py`（1,865L）、`scripts/prepare_benchmark_assets.py`（1,813L）、`scripts/build_mocap_library_gdrive.py`（1,812L）、`scripts/run_motion_bench.py`（943L）的核心逻辑下沉至 `python/dervgen_serving/parity.py`、`python/synapse/bench/verification.py`、`python/synapse/bench/dataset_staging.py`、`python/synapse/mocap/gdrive_builder.py`，原脚本保留 `< 250 LOC` 薄 CLI 包装器；
  2. 合并 3 套重复 Colab Nightly 包装器（`run_{recon,motion,face_tex}_bench_nightly_gpu.py`）为共享 `` `python/synapse/bench/colab_nightly.py` ``，一举修复 `run_face_tex_bench_nightly_gpu.py` 缺上传/缺 venv/缺归档的致命坏死 Bug；
  3. 退役重复脚本 `scripts/run_roundtrip_verification.py`（501L），更新 [workenv/google-colab/setup_colab.sh](../../../workenv/google-colab/setup_colab.sh) 移除违规的 Colab 端 Bazel 编译、对齐 `ubuntu24` 预编分发 SOP 并补齐 E5–E7。
- **验收命令 (`ubuntu24`)**: `just py-lint && uv run pytest tests/test_cpu_verification_e1_e7.py tests/test_colab_runner_contracts.py tests/test_serving_parity*.py -q`

#### `PR-M95-06`: 外部真实资产镜像补齐（10 外部场景 + NB3 首波 + 授权 Track B + API 探针）
- **分支**: `chore/m95-06-real-external-assets-and-web-ingest` · **波次**: `W84` · **预估规模**: ~380 行 · **关闭差距**: `GAP-EVAL-03`
- **精确改动清单**:
  1. 将 `Synapse-Bench` 10 个外部场景（GSO/ABO/OmniObject3D/Thingi10K）真实 `.glb` 推送至私有 `Tier-Mirror`/Drive，并修复 [bench/registry.py](../../../python/synapse/bench/registry.py) 搜索路径与校验（消除 L4 实跑回退圆柱/立方体）；
  2. 使用 `scripts/ingest_web_eval_assets.py` 正式入库首版 `batch_nb3_pilot_v1`（2K/4K 无损 PNG，通过假 Alpha 棋盘格与 `ToS training_allowed=False` 门禁），并将真实 2D 感知指纹写入 `data/manifests/decontam_simhash.lock.json` 的 `"image_perceptual_2d"` 空间；
  3. 录入带合规肖像授权证明的 `FaceTexBench-v2` Track B 实拍路径哈希（归档私有 `Tier-Drive`），并用真实商用 `wan4_open`/`flux` API 重新生成 `benchmarks/motion_bench/manifest_probes_v1.json`（替代 `dry_run_offline` 64×64 正弦波）；清理本地遗留 `data/sessions/` 并确认 `.gitignore` 覆盖。
- **验收命令 (`ubuntu24`)**: `PYTHONPATH=python python3 scripts/verify_decontam_lock.py --json && uv run pytest tests/test_web_data_ingest.py tests/test_m89_*.py -q`

---

### 里程碑 `M96`：桌面检查器决策、全栈自动化守护与 `v8.0.0` 封板 (`Waves W85–W86`)

#### `PR-M96-01`: `tools/data-inspector/` 架构决策收口（推荐方案 A：正式退役归档；备选方案 B：现代化升级）
- **分支**: `chore/m96-01-data-inspector-disposition` · **波次**: `W85` · **预估规模**: ~320 行（方案 A） · **关闭差距**: `GAP-TOOL-01`, `GAP-XREPO-06`（`aether@0.13.1`）
- **架构裁决**:
  - **方案 A（强烈推荐）**：正式退役并归档 `tools/data-inspector/`（8,388 LOC 停滞 136 PR、与 `asset-forge`/`grand-studio` 原生视口及自包含零 CDN HTML 仪表盘重复），在 `ARCHITECTURE.md` / `README.md` / `WIRE_CONTRACTS.md` 同步清理过期描述，释放 8.4k LOC 跨语言维护债；
  - **方案 B（仅当业务明确需要独立离线 SHM 工具时启用）**：拆 2 卡升级 `native/MODULE.bazel` 至 `aether@0.17.6`、修通多帧 EXR/UV/动画/Metric 面板、修复 Windows `clang-cl` 标志、纳管至 `justfile` 并接入 `InspectionReport v2` / `FaceTexBench-v2`。
- **验收命令 (`ubuntu24`)**: `python3 scripts/check_doc_links.py && uv run pytest tests/test_profiles_doc_sync.py -q`

#### `PR-M96-02`: 建立可执行跨仓契约自动回归门禁 (`scripts/verify_cross_repo_contracts.py`)
- **分支**: `feat/m96-02-cross-repo-contract-verifier` · **波次**: `W85` · **预估规模**: ~460 行 · **关闭差距**: `GAP-GUARD-01`（跨仓层）
- **精确改动清单**:
  1. 新增 `` `scripts/verify_cross_repo_contracts.py` ``（支持 `--json` 与确定性退出码 `0/10/20`，自动探测同级仓库，单仓 CI 下跳过外部仓或 `--require-siblings` 强制全检）：
     - 核验 `../aether/fgpp/include/aether/fgpp/fgpp_types.h` 与 `../aether/style/include/aether/style/style_types.h`（版本 `2.1.0` + 字段 + 范围）；
     - 核验 `../foundary/internal/service/serving_recipes.go`（CLI flags、服务名、VRAM）；
     - 核验 `../render-farm/internal/domain/{models,dag}.go` & `default_registry.go`（`SynapseWorkerExecutor`、`ClosureType` 映射）；
     - 核验 `../asset-vault/internal/handler/{processing,visual_search}.go`（`clip-vit-base-patch32`、`dinov2-vitb14`）；
     - 核验 `../tecton/packages/types/src/command-ir.ts`（`CommandIR` 字段映射）；
  2. 注册至 [justfile](../../../justfile) `just verify-cross-repo`。
- **验收命令 (`ubuntu24`)**: `PYTHONPATH=python python3 scripts/verify_cross_repo_contracts.py --require-siblings --json`

#### `PR-M96-03`: 全仓熵增、安全与基线诚信度自动化 AST 守卫门禁
- **分支**: `feat/m96-03-entropy-security-and-tier-guards` · **波次**: `W85` · **预估规模**: ~380 行 · **关闭差距**: `GAP-GUARD-01`（防回退层）
- **精确改动清单**:
  1. 新增 `` `tools/architecture_hygiene_guard.py` `` 并接入 `just py-lint`：
     - **安全 AST 守卫**：禁止非白名单模块调用 `urllib.request.urlopen`、无上限 `zlib.decompress`、`allow_pickle=True` 或未沙箱 `shlex.split` 外部命令；
     - **单源 SPDX 守卫**：禁止在 `synapse.models.spdx` 之外重新定义商用许可证白名单集合；
     - **文件熵增守卫**：锁死核心目录与新增文件 `<= 800 LOC`、`scripts/` 薄入口 `<= 300 LOC`（带存量逐项消减清单，禁止反弹）；
     - **基线诚信守卫**：扫描全部 `benchmarks/*/baseline*.json` 与 `data/baselines/**/*.json`，强制严格 RFC-8259（禁止 `NaN`）、强制 `provenance_tier ∈ {"Tier-S", "Tier-C", "Tier-G"}`、禁止 `is_synthetic_fixture: true` 进入 `Tier-G` 或排行榜总冠军。
- **验收命令 (`ubuntu24`)**: `PYTHONPATH=python python3 tools/architecture_hygiene_guard.py --check --json`

#### `PR-M96-04`: 发布前全仓消毒、安全自检与 `win-dev` 物理 GPU 双渲染器回归
- **分支**: `test/m96-04-pre-release-hardening-and-dual-renderer` · **波次**: `W86` · **预估规模**: ~360 行 · **关闭差距**: `DG-4` / `DG-5` 发布前验证
- **执行清单**:
  1. `ubuntu24`: 全仓 `pytest tests/`（含 `-m slow` 与 `hypothesis` 属性测试）、`mypy --strict` 全覆盖、`ruff check` 0 警告、`architecture_hygiene_guard` + `verify_cross_repo_contracts` 全绿；
  2. `dervgen_serving` 安全回归矩阵（鉴权拒绝、CORS 拒绝、请求无法覆盖 `allow_mock`/`strict_real_3d`、路径穿越/SSRF/Zip-Bomb 100% 拦截）；
  3. `win-dev` 物理 GPU：`fulgur`（Vulkan/D3D12）vs `caelum-core`（CUDA/OptiX）在 `ReconBench`、`FaceTexBench Track A-Plus` 与 `Dynamic4D` 上的真实跨渲染器一致度实测归档。

#### `PR-M96-05`: 四条 P0 黄金垂直切片 (`VS-1..VS-4`) `L3` 跨仓端到端实机签收
- **分支**: `chore/m96-05-vs1-to-vs4-l3-signoff` · **波次**: `W86` · **预估规模**: ~350 行 · **关闭差距**: `DG-2`（`0/4 → 4/4 L3`）
- **执行清单**:
  - 逐条在真实多仓联动环境下跑通并归档签收报告 `` `data/manifests/v8_l3_signoff_report.json` ``：
    - **`VS-1`**：多视角图 → `dervgen_serving` (`TRELLIS.2` / `GNM-v3`) → `@aether//geo` → 7-UDIM/OpenPBR `.glb` → `fulgur`/`caelum-core` 双渲 → `asset-vault` 入库；
    - **`VS-2`**：动作视频/文本 → `foundary` + `render-farm` `SynapseWorkerExecutor` → `synapse worker run` → 零滑步 IK + 自碰撞 MuJoCo + 65 骨/GNM GLB；
    - **`VS-3`**：多视角资产图 → `dervgen_serving` CLIP/DINOv2 → `asset-vault` pgvector 100% 召回 + 真 vLLM `Visual Jev` + `CommandIR` 往返；
    - **`VS-4`**：真 `fulgur` 15ch FGPP → 训练后 ControlNeXt + Wan 2.1（真潜空间暖启动）→ 修正后 Flow-Matching LoRA / fp16 GRPO → `Synapse-Bench` 50 场景达标。

#### `PR-M96-06`: `Release v8.0.0` 文档总纲升级、归档与正式封板
- **分支**: `chore/m96-06-release-v8-seal-and-archive` · **波次**: `W86` · **预估规模**: ~360 行 · **关闭差距**: `GAP-DOC-02`
- **精确改动清单**:
  1. 升级 [pyproject.toml](../../../pyproject.toml) 至 `8.0.0`、[python/pyproject.toml](../../../python/pyproject.toml) 至 `1.0.0`；
  2. 将 [DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md](../../DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md) 正式合入刷新 [ARCHITECTURE.md](../../../ARCHITECTURE.md) 与 [README.md](../../../README.md)（引入诚实 `L0–L3` 矩阵替代一刀切 `✅`）、更新 [CHANGELOG.md](../../../CHANGELOG.md) 与 `.agents/skills/*/SKILL.md`；
  3. 归档已封板的 `PLAN-M90`/`PLAN-M91`/`PLAN-EVAL-CAPABILITY-EXPANSION`/`PLAN-M92-M96` 至 `docs/archive/plans/`，保持 `docs/` 仅存在干净活文档与唯一主控规划索引。

---

## 4. `v8.0` 强制负向反作弊与防回退门禁矩阵 (`NEG-V8-01 ~ NEG-V8-08`)

| 门禁 ID | 负向测试攻击场景 | 强制预期结果 | 落地 PR |
| :---: | :--- | :--- | :---: |
| **`NEG-V8-01`** | 向 `POST /api/v1/morph/run` 传入 `forgekit_mcp_cmd="sh -c id"`；向 `/v1/trellis` 传 `params.allow_mock=true` / `strict_real_3d=false`；提交高压缩 Zip-Bomb | HTTP `400/403/503` 或 `ExitCode 10`；严禁执行外部命令或降级服务端策略 | `PR-M92-01` |
| **`NEG-V8-02`** | 向 `.tar` 分片注入 `hy_motion_1_0` / `nano_banana_3_web` / `CC-BY-NC-4.0` 或缺失 `license_spdx` 后启动 LoRA/GRPO 训练 | 100% 触发 `ContractValidationError (ExitCode 10)`，零绕过 | `PR-M92-02` |
| **`NEG-V8-03`** | 注入可见区严重漂移贴图测 `face_tex` `NEG-FT03`；传入空纹理高定资产测 `G-CHS`；传入零渲染结果测 `morph/http_service` | `face_tex` 实测漂移 `> 1.5` 判失败；高定缺纹理判失败；`morph` 缺失实测输出 `None`（绝不伪造 `0.85`） | `PR-M92-03` |
| **`NEG-V8-04`** | 向 4-Track 榜单注入 `gate_pass_rate=0.0`、`dino_is_proxy=True`、`is_synthetic_fixture=True` 或非法 `NaN` | `passed=False`、`real_overall_winner=None`、JSON 校验失败退码 `10` | `PR-M92-04` |
| **`NEG-V8-05`** | 故意将 `clip_embedding.py` `model_name` 改为非 `clip-vit-base-patch32`、或把 `foundary` recipe 改为 `--model`、或把 `@aether//style` 字段改错 | `verify_cross_repo_contracts.py` 与 `wire_guard.py` 100% 精准报错退出非零 | `PR-M92-06`, `PR-M93-01`, `PR-M96-02` |
| **`NEG-V8-06`** | 在 `fp16` Wan DiT 权重上启动 `FlowGRPOTrainer` 并检查 `fgpp_cond` 梯度；故意输入双臂穿胸序列测 `MuJoCo` | `fp16` 零 dtype 崩溃且 `fgpp_cond` 梯度范数 `> 0`；`MuJoCo` 检出非零自碰撞穿透 | `PR-M94-02`, `PR-M94-05` |
| **`NEG-V8-07`** | `colab_runner.py --mode real-gpu` 缺失真权重或检测到任意 `mock_fallbacks_used` / `fallback_used=True` | 严格退出 `30` 或 `40`，禁止回退软光栅/圆柱/火柴人并标记通过 | `PR-M94-06` |
| **`NEG-V8-08`** | 在 `synapse/` 新增反向导入 `dervgen_serving`、新增 `urllib.request.urlopen`、新增独立 SPDX 列表或新增 `>800 LOC` 文件 | `import_dag_guard.py` 与 `architecture_hygiene_guard.py` 直接拦截报错 | `PR-M92-06`, `PR-M96-03` |

---

## 5. `v8.0` 总验收完成定义 (`Overall DoD` · 2026-12-10 封板实录)

- [x] **`M92` 止血封口 (6/6 PR · `#493–#499`)**：8 处 P0 安全漏洞清零、7 份 SPDX 收归 `synapse.models.spdx` 且分片训练零绕过、7 处 `R-GOV-03` 自对比/伪造指标清零、失真基线清洗并强制 `Tier-S/C/G` 分表、Stage/CLI 退出码统一、文档自相矛盾清零。
- [x] **`M93` 跨仓合龙 (6/6 PR · `#500–#503`, `foundary#252`, `asset-vault#192`, `render-farm#243`)**：`asset-vault` 100% 对齐 `synapse` 写入的 `clip-vit-base-patch32`/`dinov2-vitb14` 向量、`foundary` 与 `dervgen_serving` 启动参数与目录对齐、`render-farm` 真实注册并调起 `SynapseWorkerExecutor` (`synapse worker run`)、5 处空载荷 HTTP Bridge 与 `@aether//style 2.1.0` / `tecton CommandIR` 全部接通（6/6 跨仓契约门禁实测通过）。
- [x] **`M94` 核心算法实装与反作弊封口 (6/6 PR · `#504–#508, #520`)**：Wan/VACE/Scheduler/Flow-Matching/fp16 GRPO/RSI/Couture/Refine/MuJoCo 全部完成真实现并清除 `scripts/_colab_real_gpu.py` 伪深度/火柴人回退（`NEG-V8-07` Fail-Closed Exit `30`/`40`）。*注：受限于当前控制机未安装交互式 `colab` CLI OAuth，`Tier-G` Colab L4/A100 实卡训练与 6 份 `Tier-G` GPU 基线按 `R-GOV-03` 诚实登记于 `data/manifests/gpu_tier_g_execution_status.json` (`pending_colab_gpu_session`)，绝不伪造。*
- [x] **`M95` 架构瘦身 (6/6 PR · `#510, #511, #515, #516, #518, #519`)**：`synapse.io.glb` + `synapse.mocap` 独立成包、Top 20 巨石文件全拆至 `<= 800 LOC`、15 套基准收敛为 5 大 CLI 域套件 (`synapse bench <video|recon|face|motion|quality>`)、`scripts/` 下沉瘦身且 Colab Nightly 三合一、NB3 首波 2K PNG 写入 `image_perceptual_2d` SimHash 锁。
- [x] **`M96` `v8.0.0` 封板 (6/6 PR · `#512–#514, #521, #522, PR-M96-06`)**：`tools/data-inspector/` 按方案 A 正式退役归档（`#512`）、`verify_cross_repo_contracts.py`（6/6）与 `architecture_hygiene_guard.py`（0 violations）常态化运行、全仓 `2,593 passed / 0 failed`（`ubuntu24`）、`VS-1..VS-4` 垂直切片全部达成 **`L2`**（CPU + 6/6 实仓契约签收，记录于 `data/manifests/v8_l3_signoff_report.json`，并诚实列出待云端 Colab GPU / 实库联调的 `L3` 前置项）并正式封板 `Release v8.0.0` (`dervgen-serving v1.0.0`)。

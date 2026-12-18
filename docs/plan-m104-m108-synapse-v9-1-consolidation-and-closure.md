---
type: Implementation
plan_id: "PLAN-M104-M108"
title: "PLAN-M104-M108: Synapse v9.1 门禁止血、无状态侧车收口、组件合龙与文档测试治理实施计划"
description: "基于 HEAD 8a8c7f8 (v9.0.2 + PR #635–#659) 五维全量深度审查报告（36 项 P0/P1/P2 缺陷台账 GAP-104-01..36），制定 5 里程碑 / 5 波次 / 22 个原子 PR 的系统性改造计划，恢复全量静态门禁、清退 dervgen_serving 进程内伪队列与路径逃逸、锁死原生 C++ 桥接与 Topic 04/08 防火墙、接通并拆瘦 reverse/terrain/NB3 巨石、对齐 OKF/RFC/Skill 文档并闭环测试覆盖与 Tier-G 签收。"
tags: [synapse, plan, roadmap, v9_1, architecture, security, refactoring, documentation, testing, m104, m105, m106, m107, m108]
status: draft
created_date: "2026-12-19"
last_revised: "2026-12-19"
author: "Agent (gemini4-carbon)"
stale_after: "2027-06-19T00:00:00Z"
related_repos: [synapse, aether, wgp, fulgur, caelum-core, forgekit, grand-studio, foundary, render-farm, asset-vault, all-overview]
sources:
  - resource: "../ARCHITECTURE.md"
    title: "Synapse 系统架构与跨文档对齐总纲 (SSOT)"
  - resource: "audit-synapse-v9-holistic-review-2026-12.md"
    title: "Synapse v9.0.2 封板后全维度深度审查报告 (GAP-104-01..36)"
  - resource: "design-synapse-v9-ai-3d-asset-core.md"
    title: "Synapse v9.0 目标架构设计 (v1.1 复审硬化版)"
  - resource: "plan-synapse-ai-3d-asset-core-rearchitecture.md"
    title: "PLAN-0239: Synapse AI 3D 资产构建算法核转型改造计划"
  - resource: "plan-pipeline-model-refresh-and-gdrive-sync.md"
    title: "PLAN-0236: 全链路候选模型升级与 Google Drive 资产同步计划"
---
# PLAN-M104-M108: Synapse `v9.1` 门禁止血、无状态侧车收口、组件合龙与文档测试治理实施计划

- **上游审计依据**: [Synapse `v9.0.2` 全维度深度审查报告（`8a8c7f8` · `GAP-104-01..36` 共 36 项缺陷台账）](audit-synapse-v9-holistic-review-2026-12.md)
- **协同在途计划**: 承接并收口 [`PLAN-0239`](plan-synapse-ai-3d-asset-core-rearchitecture.md) 残余未闭环项（`video_to_asset` 处置、`3D-VS1..3D-VS3` `Tier-G` 归档）及 [`PLAN-0236`](plan-pipeline-model-refresh-and-gdrive-sync.md) 模型注册表 `401`/退役 ID 清理。
- **计划规模与目标版本**: `M104–M108` · **5 Waves · 22 原子 PR** → 封板目标 **`synapse v9.1.0`** / **`dervgen-serving v1.2.0`**
- **三大执行铁律**:
  1. **冻结新特性扩张，先止血再合龙**：在 `M104`（Wave 1）全面恢复静态门禁与安全边界前，严禁合入任何新业务特性、新模型适配器或新评测集。
  2. **严格分支隔离与每日控量 (`R-GIT-01` / `R-GIT-02`)**：所有 PR 使用独立 `git worktree` 走 `分支 → PR → Squash Merge`，严守**单 PLAN 每日 `<= 12 PR`** 上限（分 3 个工作日推进：Day 1 `10 PRs`，Day 2 `9 PRs`，Day 3 `3 PRs` + Colab 实卡验证）。
  3. **`ubuntu24` 全门禁闭环 (`R-ENV-03` / `R-GIT-03` / `R-GOV-03`)**：自 `PR-M104-01` 起，每张 PR 合入前必须在 `ubuntu24` 隔离工作区全绿跑通 `just pre-pr`（串行覆盖 `--frozen` `ruff check/format`、`import_dag_guard`、`architecture_hygiene_guard` [含 `tools/`]、`wire_guard`、`sync_ruff_ssot`、`check_doc_links.py`、`verify_decontam_lock.py`、`mypy --strict` [含 `scripts/`] 与受影响域 `pytest`），零 `|| true`、零静默假绿。

---

## 1. 量化验收北极星指标（`8a8c7f8` 实测现状 → `v9.1.0` 封板目标）

| 度量指标 | `8a8c7f8` 实测现状 | `v9.1.0` 封板硬目标 | 负责波次 |
| :--- | :---: | :---: | :---: |
| Tier-1 核心静态门禁通过率 (`hygiene` / `ruff` / `mypy` / `doc_links` / `dag` / `wire`) | **2 / 6 PASS**（4 项红灯） | **6 / 6 PASS（含 `tools/` 与 `scripts/`，零豁免膨胀）** | Wave 1 |
| `architecture_hygiene_guard` 违规数（含 `tools/` 扩展扫描） | **13 项**（加 `tools/` 后 **15+ 项**） | **0 项**（拦截值传递 `urlopen` 与无界 `zlib`） | Wave 1 & 3 |
| `mypy --strict` 错误数（`python/` + `tools/` + `scripts/`） | **66 项**（45 + `scripts/` 21） | **0 项**（修复 `trellis2_worker` 崩溃导入） | Wave 1 |
| `dervgen_serving` 进程内假绿队列 / 逃逸 `--service` 的编外路由 | **2 套内存表** / **13 条未门控路由** | **0 套伪队列**（未实装退 `50` / `501`）/ **100% 受 `--service` 门控与沙箱锚定** | Wave 1 |
| 生产主线硬编码 `backend="python"` / `strict_native` 漏检 / IK 丢膝关节 | **2 处** / **4 处** / **1 处** | **0 处**（默认原生 C++ 核 Fail-Closed `ExitCode 30`） | Wave 2 |
| `Topic 04` 生产运行期导入 `{training, rl, rsi}` / 3D NB3 急切拉起视频栈 | **`JobBundleWorker` 启动即导入** | **0 导入**（`import_dag_guard` 全生产域机械锁死） | Wave 2 |
| 半接线/孤岛组件（`terrain` / `reverse` / `SceneLayerNb3Bridge`） | **3 个模块缺统一 CLI/Stage/Schema** | **100% 接入 `synapse` CLI + `JobBundleWorker` + `schemas/`** | Wave 3 |
| `> 800 LOC` Python 巨石数 / 重复编解码与光栅轮子 | **57 个**（9 个破顶）/ **3 套光栅 + 4 处重复 IO** | **破顶清零 + 拆解 Top-12 (>1,100L) 巨石并收紧棘轮** / **`synapse.io` 降 Tier-0 统一复用** | Wave 2 & 3 |
| OKF / RFC / PLAN 状态冲突 & SSOT 文档缺漏子系统 | **1 计划 + 7 RFC 冲突** / **6 项新模块未入档** | **YAML ≡ 正文 ≡ 索引 100% 一致，RFC `<= 30 KB`，12 份 Skill 零过期引用** | Wave 4 |
| 永久 `skip` 死测试 / 测试零触达模块 / `DecontamLock` 基准覆盖 | **9 个死测试** / **24 个零触达** / **5/14 基准** | **0 死测试** / **`reverse` 等核心域专属单测全覆盖** / **14/14 基准锁死 + `3D-VS1..3` `Tier-G` 归档** | Wave 5 |

---

## 2. 波次依赖拓扑与排期 (`Wave Execution DAG`)

```mermaid
flowchart TD
    W1["Wave 1 · M104 (6 PRs)<br/>P0 静态门禁全绿 / 安全与 SSRF 止血 / Serving 去伪队列与路径沙箱 / 锁序与双倍显存修复"]
    W2["Wave 2 · M105 (5 PRs)<br/>synapse.io 下沉 Tier-0 去重 / 原生核 Fail-Closed 与 IK 修膝 / Topic 04-08 与 video_legacy 真隔离"]
    W3["Wave 3 · M106 (4 PRs)<br/>reverse-terrain-NB3 CLI+Stage+Schema 合龙 / 巨石拆瘦 / tools 资产脚本修复 / 401 模型清理"]
    W4["Wave 4 · M107 (4 PRs)<br/>ARCHITECTURE-WIRE-README 补全 / PLAN-RFC 生命周期对齐与 <=30KB 瘦身 / OKF 双向索引与 12 Skills 刷新"]
    W5["Wave 5 · M108 (3 PRs)<br/>清理死 skip 测试 + reverse/terrain/tools 单测补齐 / 基线守卫与 14 套件 DecontamLock / Colab Tier-G v9.1.0 封板"]

    W1 --> W2
    W1 --> W3
    W2 --> W3
    W2 --> W4
    W3 --> W4
    W3 --> W5
    W4 --> W5
```

- **合规排期建议（单 PLAN 每日 `<= 12 PR`）**：
  - **Day 1（`10 PRs`）**：执行 **Wave 1 (`PR-M104-01 .. 06`)** 全面恢复主干门禁与侧车安全无状态基线，并行推进 **Wave 2 前 4 张卡 (`PR-M105-01 .. 04`)**；
  - **Day 2（`9 PRs`）**：完成 **Wave 2 收尾 (`PR-M105-05`)**、**Wave 3 (`PR-M106-01 .. 04`)** 组件合龙与巨石拆瘦、以及 **Wave 4 (`PR-M107-01 .. 04`)** 全仓文档与治理对齐；
  - **Day 3（`3 PRs`）**：执行 **Wave 5 (`PR-M108-01 .. 03`)** 测试覆盖收口、14 套件防污染锁与 Colab L4/A100 `3D-VS1..3D-VS3` `Tier-G` 实卡签收并发布 `v9.1.0`。

---

## 3. `GAP-104-01..36` → 原子 PR 全覆盖追溯矩阵

| GAP 编号 | 严重度 | 核心问题简称 | 承接原子 PR |
| :--- | :---: | :--- | :---: |
| `GAP-104-01` | **P0** | `dervgen_serving` 内存伪队列（`synapse_contract` / `reverse`）与同步 BFF Webhook | `PR-M104-04` |
| `GAP-104-02` | **P0** | 13 条编外 HTTP 路由绕过 `--service` 隔离与 `close()` 清理 | `PR-M104-04` |
| `GAP-104-03` | **P0** | `synapse_contract.py` 任意路径读写沙箱逃逸、缺锁与 `FileNotFoundError` 误标 `10` | `PR-M104-05` |
| `GAP-104-04` | **P1** | `VRAMBudgetManager` / `_gpu_exec_lock` 锁序倒置与 CLIP/DINOv2 双倍显存驻留 | `PR-M104-06` |
| `GAP-104-05` | **P1** | `Topic 04/08` 防火墙仅守单文件且被 `JobBundleWorker` 顶层 Stage 导入击穿 | `PR-M105-04` |
| `GAP-104-06` | **P1** | `video_legacy` 仅薄门面、3D NB3 急切拉起 9 个视频模块及孤儿 `generators/` | `PR-M105-05` |
| `GAP-104-07` | **P1** | `video_to_asset` 跨服务编排滞留与 `reverse/llm_backend` 绕过 L1 AI Egress / 调本地 CLI | `PR-M105-05`, `PR-M106-01` |
| `GAP-104-08` | **P1** | `terrain`、`reverse`、`SceneLayerNb3Bridge` 缺统一 CLI / `JobBundleWorker` Stage / Schema | `PR-M106-01`, `PR-M106-02` |
| `GAP-104-09` | **P1** | `hybrid_3d_pipelines` 硬编码 `backend="python"`、丢弃 IK 膝关节解与弱化 `Best-of-N` | `PR-M105-02` |
| `GAP-104-10` | **P1** | `WGP-Geo` 旋转/挤出/倒角 `strict_native` 漏检、`texture_extractor` 静默回退与全局钩子 | `PR-M105-03` |
| `GAP-104-11` | **P1** | `tools/{avatar,forge}_assets` `check_git_isolation` 恒空假绿、硬编码路径与重复 `trimesh`/GLB | `PR-M106-03` |
| `GAP-104-12` | **P1** | ACEScg 有界有理软肩 vs 无界二次软肩双实现分裂 | `PR-M105-03` |
| `GAP-104-13` | **P1** | `profiles.py` / `_foundary_models.py` / `orchestrator.py` 残留 `HTTP 401` 与退役模型 ID | `PR-M106-04` |
| `GAP-104-14` | **P2** | `synapse.io` 错置 Tier-1 致重复 IO、3 套软光栅并存与 57 个 >800 LOC 巨石 | `PR-M105-01`, `PR-M106-02` |
| `GAP-104-15` | **P0** | 主干 `architecture_hygiene_guard`（13 项）、`ruff`（1 项）、`mypy --strict`（45 项）红灯 | `PR-M104-01`, `PR-M104-02`, `PR-M104-03` |
| `GAP-104-16` | **P0** | `trellis2_worker.py:71` 导入不存在的 `dervgen_serving.protocol` 崩溃及 `scripts/` 漏入 `py-typecheck` | `PR-M104-02` |
| `GAP-104-17` | **P0** | `urlopen` 值传递绕过、`tools/` 漏扫、PNG `IDAT` 无界 `zlib.decompress` 与 DNS 重绑定隐患 | `PR-M104-01` |
| `GAP-104-18` | **P1** | 31 处静默 `except Exception: pass/continue` 吞错与非标异常退出码 | `PR-M105-03`, `PR-M106-01` |
| `GAP-104-19` | **P1** | 运行期 `jsonschema` 错放 `[dev]`、`full` 漏项、18 处 `S310` 豁免与非 `--frozen` `uv` 44s 卡顿 | `PR-M104-02`, `PR-M104-03` |
| `GAP-104-20` | **P2** | `just py-lint` 漏接 `check_doc_links.py` / `verify_decontam_lock.py` 且缺 `just pre-pr` | `PR-M104-03` |
| `GAP-104-21` | **P2** | 新模块 Agent CLI `agent_fix_hint` 与多模型分层 Prompt Profile 抽离 | `PR-M106-01` |
| `GAP-104-22` | **P0** | `check_doc_links.py` 在 `main` 失败（归档计划 2 处 `morph_http.py` 断链） | `PR-M104-03` |
| `GAP-104-23` | **P0** | `PLAN-0239` `draft` 状态矛盾及未收口项失账 | `PR-M107-02` |
| `GAP-104-24` | **P1** | `reverse` / `terrain` / `synapse_contract` / `GatewayNB3Provider` / `tools/*` 未写入 SSOT 文档 | `PR-M107-01` |
| `GAP-104-25` | **P1** | 软肩公式、`StyleProfile` 版本、统计数字与 12 份 `.agents/skills/*` 过期引用 | `PR-M107-01`, `PR-M107-04` |
| `GAP-104-26` | **P1** | 单测硬锁 `rfc_status: Implemented` 致 7 篇 RFC 冲突、`BlueprintBench` 0 金标与 3 篇 RFC 超 `30 KB` | `PR-M107-02`, `PR-M107-03` |
| `GAP-104-27` | **P1** | `tools/forge_assets/README.md` 缺 OKF、`docs/index.md` 单向校验与 5 篇完结 `PLAN` 未归档 | `PR-M107-03` |
| `GAP-104-28` | **P1** | `PLAN-0236` 基线停留在 `v8.1.3` / `43` 服务且 `models.json` 未同步 | `PR-M106-04`, `PR-M107-02` |
| `GAP-104-29` | **P2** | 27 篇活跃文档残留 107 处 `asset-forge` / `scene-forge` 旧目标引用 | `PR-M107-04` |
| `GAP-104-30` | **P0** | `test_omnimorph_live_e2e.py` 8 个永久 `skip` 掩盖已删 `/api/v1/morph/*` 死测试与失效配方 | `PR-M108-01` |
| `GAP-104-31` | **P1** | 24 个非 `__init__` 模块零测试触达、`10,978` LOC `synapse.reverse` 无专属单测 | `PR-M108-01` |
| `GAP-104-32` | **P1** | `_check_baselines` 漏检 `50/64` 份 JSON（含 `data/manifests/*` 与 8 个无基线基准） | `PR-M108-02` |
| `GAP-104-33` | **P1** | `0/14` `Tier-G` 实卡基线、`v9` 签收报告断代及 `colab_runner.py` 错误 CLI 参数示例 | `PR-M108-03` |
| `GAP-104-34` | **P1** | `DecontamLock` 漏盖 9/14 基准、`BlueprintBench` 空指纹槽与 `run_face_tex_bench` 默认 `v1` | `PR-M108-02` |
| `GAP-104-35` | **P2** | 210 处跳过点缺 `--strict-markers` 与原生路径无跳过门禁 | `PR-M108-02` |
| `GAP-104-36` | **P2** | 20 个纯 Mock 测试缺 Fail-Closed 对偶及 8 个弱断言/无断言测试 | `PR-M108-01` |

---

## 4. 逐波次原子 PR 详细规格 (`PR-M104-01 .. PR-M108-03`)

### Wave 1 · `M104`：P0 门禁恢复、安全漏洞止血与 `dervgen_serving` 无状态/沙箱/锁序修复（6 PRs）

| PR 编号 | 解决 GAP | 核心改造范围与实现方案 | 负向契约测试 (`NEG-*`) 与验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M104-01`** | `GAP-104-15`, `17` | **SSRF / Zip-Bomb 安全止血与 AST 卫生守卫加固**：<br>1. 将 `python/synapse/adapters/nano_banana3.py:542`、`python/synapse/reverse/llm_backend.py:324,422` 与 `tools/avatar_assets/research_assets.py:292` 全部迁移至 `synapse.bridge.http_security.safe_urlopen()`（带 `max_bytes` 响应上限与钉扎 IP）；<br>2. 将 `python/synapse/reverse/ingest_art.py:31,63,130` 改用 `synapse.io.png.PNG_MAGIC` 与有界增量解压 `zlib.decompressobj().decompress(..., expected_len + 1)`；<br>3. 升级 `tools/architecture_hygiene_guard.py`：将 `root / "tools"` 纳入扫描根目录，升级 `SEC-URLOPEN` 拦截任何非 `http_security.py` 对 `urlopen` 属性或符号的引用（含默认参数值传递）；修复 `wgp_geo/schema.py:9` Ruff `I001`。 | **`NEG-M104-01`**：构造 `fn=urllib.request.urlopen` 值传递 AST 样本与 `1x1` `IHDR` + 16 MB `IDAT` 压缩炸弹样本，断言守卫与解压器分别以 `ExitCode 10` / 有界截断拦截。<br>`uv run --frozen --extra dev ruff check python/ tests/ scripts/ tools/` |
| **`PR-M104-02`** | `GAP-104-15`, `16`, `19` | **全仓 `66` 项 `mypy --strict` 清零、`trellis2_worker` 崩溃修复与 `jsonschema` 依赖归位**：<br>1. 修复 `scripts/workers/trellis2_worker.py:71` 将不存在的 `dervgen_serving.protocol` 替换为 `synapse.bridge.wire_codec.decode_ndarray`；修复 `scripts/verify_v8_vertical_slices.py:68,98` 导出符号与 `'flame_2023'` / `'gnm_v3'` 枚举及 `scripts/` 其余 18 项类型错；<br>2. 清零 `tools/forge_assets/{build_filmstudio_assets,ai_mesh_ingest}.py`、`python/synapse/reverse/*`、`terrain/generator.py`、`mocap/fmdb_exporter.py`、`bridge/fulgur_anim_bridge.py`、`dervgen_serving/_studio/face_tex.py` 全部 45 项 `mypy --strict` 错误；<br>3. 将运行期必需的 `jsonschema>=4.21.0` 迁出纯 `[dev]`（纳入基础依赖或 `[wgp]`/`[reverse]` 并配齐 `types-jsonschema`），补齐 `pyproject.toml` `full` extra 的 `wgp` 与 `fulgur`。 | **`NEG-M104-02`**：向 `trellis2_worker.py` 传入内联 `{"__ndarray__": ...}` 图像载荷，断言解码成功且不抛 `ModuleNotFoundError`；`mypy --strict` 覆盖 `scripts/` 0 错误。<br>`uv run --frozen --extra dev mypy --strict python/synapse python/dervgen_serving tools/ scripts/` |
| **`PR-M104-03`** | `GAP-104-15`, `19`, `20`, `22` | **破顶文件拆瘦恢复 `architecture_hygiene_guard` 全绿、`just --frozen` 与断链门禁合龙**：<br>1. 按领域职责拆分 9 个突破 LOC 棘轮上限的模块至 `<= 800` LOC（禁止使用 `part_N` 机械命名，禁止上调棘轮）：拆解 `dervgen_serving/server.py`（1,404L → 抽离 `_embedding_http.py` 与 `_reverse_http.py`）、`adapters/nano_banana3.py`（928L → 抽离 `_nb3_transports.py`）、`mocap/{human_motion_fusion,retargeting}.py`、`face_tex/gnm_model.py` 及 `reverse/{outline_contracts,fullbook_extractor,outline_reconstructor,llm_backend}.py`，运行 `--tighten-ratchet`；<br>2. 修复 `docs/archive/plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md:91,126` 2 处 `morph_http.py` 断链；<br>3. 更新 `justfile`：全部 `uv run` 统一加 `--frozen`，将 `scripts/check_doc_links.py`、`scripts/verify_decontam_lock.py` 编入 `py-lint`，`scripts/` 编入 `py-typecheck`，新增 `just pre-pr` 聚合门禁并收窄 `pyproject.toml` 多余 `S310` 豁免。 | **`NEG-M104-03`**：`architecture_hygiene_guard.py --check` 返回 `0`（0 违规）；注入失效 Markdown 链接时 `just py-lint` 必失败。<br>`just pre-pr` |
| **`PR-M104-04`** | `GAP-104-01`, `02` | **清退 `dervgen_serving` 进程内假绿作业表、收敛 BFF Webhook 与 `--service` 严格路由门控**：<br>1. 移除 `SynapseContractJobStore` 与 `ServingEngine._reverse_extract_jobs` 内存队列：`POST /v1/synapse/jobs` 对已注册同步执行器直接执行并返回真实产物，对未接通的异步 `kind` 诚实返回 `ExitCode 50`（HTTP `501`）；`POST /v1/reverse/extract` 对未落盘/未通过安全拉取的 `corpus_uri` Fail-Closed 返回 HTTP `501`/`422`（禁返回永不执行的 `202 Accepted`），并补齐 `inline_corpus_text` 按 `extraction_route` + `chapter_range` 的真实分发；<br>2. 弃用请求线程内同步 `post_catalog_embedding_callback`（由调用方 Go 服务异步消费响应写库，或限制为显式开关）；<br>3. 当 `--service <svc>` 启用单服务隔离时，对所有不归属该服务的编外路由（`/v1/synapse/*`、`/v1/reverse/*`、`/v1/clip/*`、`/v1/dinov2/*`）返回 HTTP `404`/`503`；完善 `ServingEngine.close()` 清理 `_idempotency` 等全部缓存。 | **`NEG-M104-04`**：`--service trellis2` 容器拒绝 `/v1/reverse/extract` 与 `/v1/clip/encode-text`；请求未实装 `kind` 必返 HTTP `501`（`exit_code=50`），零永久 `"queued"` 假收据。<br>`uv run --frozen --extra dev pytest tests/test_rfc0155_nb3_providers_and_contract.py tests/test_serving_boundary_hardening.py -q` |
| **`PR-M104-05`** | `GAP-104-03` | **`synapse_contract.py` 路径沙箱锚定、商用策略透传与错误码契约对齐**：<br>1. 废除仅查 `".."` 的脆弱 `_contains_path_traversal`，复用并扩展 `_studio/security.py` 沙箱解析器，强制 `pack_path`、`mesh_path`、`decontam_lock`、`output_dir` 解析后严格位于 `(engine.cas_dir, *media_roots)` 之内（拒绝任意宿主机绝对路径、符号链接逃逸与 `./output/...` CWD 污染）；<br>2. 向 `dispatch_synapse_contract_request` 透传 `engine.commercial_only`、`VRAMBudgetManager` / 执行互斥锁；<br>3. 修正异常映射：`FileNotFoundError` → `ExitCode.ASSET_NOT_FOUND (20)` / HTTP `404`，参数错误 → `ExitCode.CONTRACT_ERROR (10)` / HTTP `400`，彻底消除非标 `exit_code=1`。 | **`NEG-M104-05`**：通过 HTTP 传入 `pack_path="/etc/hosts"`、`decontam_lock="/etc/passwd"` 或软链逃逸路径必返 HTTP `400`/`403`（`exit_code=10`）；缺失合法沙箱内清单必返 HTTP `404`（`exit_code=20`）。<br>`uv run --frozen --extra dev pytest tests/test_v8_security_hardening.py tests/test_rfc0155_nb3_providers_and_contract.py -q` |
| **`PR-M104-06`** | `GAP-104-04` | **单卡 GPU 锁序修正与 CLIP/DINOv2 显存句柄唯一化**：<br>1. 在 `ServingEngine.infer`、`execute_embedding` 与 `_execute_single_shot_job` 中将 `with self._gpu_exec_lock:` 移至 `vram_manager.pin_model` / `acquire_model` 最外层，确保并发请求有序排队，杜绝并发伪 `503 ERR_VRAM_BUSY` 与跨线程 `torch.cuda.empty_cache()` 竞态；<br>2. 将 `ServingEngine.embedding_service` 注入 `ClipEmbedAdapter` 与 `Dinov2EmbedAdapter`，消除双份模型权重常驻；<br>3. 修正 `submit_job` 同步执行返回真实终态 `done`（不再返回陈旧 `"queued"` 快照）并适度扩充收据环容量。 | **`NEG-M104-06`**：双线程并发请求占满预算的模型时严格串行全部返回 `200`（零伪 `503`），且交替调用 `/v1/clip/encode-image` 与 `/v1/clip_embed` 仅实例化 1 次底层编码器。<br>`uv run --frozen --extra dev pytest tests/test_rfc0128_clip_dinov2_serving.py tests/test_vram_budget_manager.py -q` |

---

### Wave 2 · `M105`：`synapse.io` 下沉 Tier-0、原生核 Fail-Closed 锁死与 `Topic 04/08` + `video_legacy` 真隔离（5 PRs）

| PR 编号 | 解决 GAP | 核心改造范围与实现方案 | 负向契约测试 (`NEG-*`) 与验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M105-01`** | `GAP-104-14` | **`synapse.io` 下沉至 Tier-0 与跨层 IO / HTTP / 光栅去重**：<br>1. 在 `tools/import_dag_guard.py:52` 将 `"io"` 从 Tier-1 下调至 **Tier-0**；<br>2. 删除 `render_core/mesh.py` 中的重复 OBJ 解析/写出、`bridge/aether_classical_ops.py` 中的手拼临时 glTF、`adapters/cloud.py` 中的重复 `_encode_png_stdlib`，统一委托 `synapse.io.{obj,glb,png}`；将 `pipeline/_v2a_schemas.py` 与 `_v2a_reconstruct.py` 重复的 HTTP/Worker 包装收口至 `synapse.bridge`；<br>3. 移除 `morph/renderer.py` 的纯 Python 逐三角光栅循环（生产走 `fulgur` 无头 PBR，纯 CPU 几何单测唯一保留 `render_core.rasterizer`），并将 `inspect/model_evaluator.py` 与 `pipeline/recon_e2e_eval.py` 增补进 `_PERCEPTUAL_JUDGE_FILES`。 | **`NEG-M105-01`**：`import_dag_guard --check` 校验 `io` 仅依赖 Tier-0，且 `model_evaluator.py` / `recon_e2e_eval.py` 导入 `SoftwareRasterizer` 时守卫立即报错。<br>`PYTHONPATH=python python3 tools/import_dag_guard.py --check` |
| **`PR-M105-02`** | `GAP-104-09` | **4 条混合主线 `hybrid_3d_pipelines.py` 切换原生核、修复 IK 膝关节写回与真 PBR `Best-of-N`**：<br>1. 将 Pipeline A (`L328`) 与 D1 (`L223`) 默认几何门禁从 `backend="python"` 切为 `backend="native"`（缺失 `aether_geo` 且未显式传 `allow_python_oracle=True` 时 Fail-Closed 退 `ExitCode 30`；LOD/CoACD 原生调用失败同样拒绝静默返回 `0`）；<br>2. 修复 Pipeline B (`L421-426`)：同时写回 `sl["knees"]` 与 `sl["ankles"]`，保持髋-膝-踝骨骼刚体长度守恒，移除无防滑能力的静默 `"python_ground_clamp_fallback"`；<br>3. 修复 Pipeline C+D1 (`L470-498`)：默认 `prefer_native_worker=True, strict_real_pbr=True, require_tier0_winner=True`，接入多视角 PBR 渲染与 `VisualJevCritic` 评分（取代部件数启发式公式）。 | **`NEG-M105-02`**：在禁用 `allow_python_oracle` 且屏蔽 `aether_geo`/`aether_animation` 时调用 Pipeline A/B/C/D1 必抛 `BackendUnavailableError (ExitCode 30)`；校验 IK 求解前后大腿/小腿骨长误差 `< 1e-4 m`。<br>`uv run --frozen --extra dev pytest tests/test_plan0239_wave_r_real_integration.py -q` |
| **`PR-M105-03`** | `GAP-104-10`, `12`, `18` | **补齐 `WGP-Geo` / `texture_extractor` / `kinematics` `strict_native` 门禁、消除全局回调钩子与统一软肩算子**：<br>1. 为 `wgp_geo/operators.py` (`eval_revolve_op`, `eval_extrude_op`)、`_operators_modifiers.py` (`bevel`) 与 `recon/loop/texture_extractor.py` 补齐 `elif strict_native: raise BackendUnavailableError` 分支；将 `wgp_bridge.py` 默认设为 `strict_wgp=True`；<br>2. 移除 `mocap/human_motion_fusion.py` 模块级可变全局变量 `_GNM_HEAD_EXPORTER`，改为显式参数/工厂注入；清理 `bridge/{aether,caelum,fulgur}_bridge.py` 与 `donor_probe_router.py` 静默 `except Exception: pass`；<br>3. 统一 ACEScg 默认软肩入口至 `[0, 1)` 有界有理双射 `soft_knee_bounded_*`（`R239-F08`），为旧无界二次函数标注 `video_legacy` 兼容说明。 | **`NEG-M105-03`**：`strict_native=True` 且无 C++ 扩展/Worker 时调用 `revolve` / `extrude` / `bevel` / `texture_extractor` 必退 `ExitCode 30`（零静默纯 Python 回退）。<br>`uv run --frozen --extra dev pytest tests/test_wgp_geo_*.py tests/test_style*.py -q` |
| **`PR-M105-04`** | `GAP-104-05` | **`Topic 04`（生产推理）与 `Topic 08`（离线训练/RL/RSI）全链路物理隔离**：<br>1. 重构 `python/synapse/pipeline/stages/__init__.py`：仅顶层注册 `Topic 04` 生产 3D Stage，将 `stages/{training,rl,rsi}.py` 改为按 stage 名惰性导入并在函数体内延迟加载 `synapse.{training,rl,rsi}`；<br>2. 解除 `cli/_bench_domains.py` 等非训练入口对 `synapse.rsi` 的顶层依赖；<br>3. 扩展 `tools/import_dag_guard.py` 的 `Topic 04/08` 防火墙：覆盖全部生产模块（`bundle_worker.py`、生产 `stages/*`、`recon/*`、`mocap/*`、`inspect/*`、`terrain/*`、`reverse/*`）及 `dervgen_serving` 中的 `importlib.import_module` 动态导入。 | **`NEG-M105-04`**：在屏蔽 `synapse.{training,rl,rsi}` 的纯净子进程中运行 `JobBundleWorker` 执行 `asset_inspect_3d` / `wgp_geo_compile` 全程 `0` 训练包导入。<br>`PYTHONPATH=python python3 tools/import_dag_guard.py --check` |
| **`PR-M105-05`** | `GAP-104-06`, `07` | **`video_legacy` 彻底惰性解耦、NB3 3D 桥接独立与 `video_to_asset` 跨服务编排收口**：<br>1. 将 `python/synapse/adapters/__init__.py` 改为 PEP 562 惰性 `__getattr__`（或将 `scene_layer_nb3_bridge.py` / `nano_banana3.py` 抽为零视频依赖子模块），确保导入 3D NB3 桥接时 **0 加载** `wan`/`vace`/`cloud`/`scheduler`；<br>2. 在 `cli/_refine.py`、`cli/_bench.py` (`bench video`) 与 `recon/loop` 视频缝合分支统一接入 `assert_video_legacy_enabled()`（`SYNAPSE_DISABLE_VIDEO_LEGACY=1` 时确定性退 `ExitCode 50`）；删除空孤儿目录 `python/synapse/generators/`；<br>3. 收口 `pipeline/video_to_asset.py`：剥离直连外部服务的 BFF 编排职责（仅保留纯单步路由规划 `plan` 与本地/自洽包算法执行，跨服务 DAG 统一归口 Go `render-farm`）。 | **`NEG-M105-05`**：设置 `SYNAPSE_DISABLE_VIDEO_LEGACY=1` 时，`synapse refine anatomical` 与 `synapse bench video` 均以 `ExitCode 50` 拒绝，而 `SceneLayerNb3Bridge` 正常工作且 `sys.modules` 不含 `synapse.adapters.wan`。<br>`uv run --frozen --extra dev pytest tests/test_plan0239_pr02_p0_fixes_and_isolation.py -q` |

---

### Wave 3 · `M106`：孤岛组件合龙（`reverse` / `terrain` / `NB3`）、巨石拆瘦、迁移工装加固与模型清册纠偏（4 PRs）

| PR 编号 | 解决 GAP | 核心改造范围与实现方案 | 负向契约测试 (`NEG-*`) 与验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M106-01`** | `GAP-104-07`, `08`, `18`, `21` | **`synapse.reverse` 统一 CLI / `JobBundleWorker` Stage / Schema 接线与 L1 AI Egress 收敛**：<br>1. 在 `python/synapse/cli/_reverse.py` 注册 `synapse reverse <extract|distill|bench> [--json]`，统一接入 `SynapseError`（`ExitCode 0..62` + `agent_fix_hint`）；在 `pipeline/stages/` 注册 `reverse_extract` Stage 并新增 `schemas/reverse_outline.v1.schema.json`；<br>2. 重构 `reverse/llm_backend.py`：通过 `Foundary` L1 AI Egress 网关（`DERVGEN_AI_GATEWAY_URL` + `safe_urlopen`）统一出站请求，从 Tier-2 SDK 移除 `AgentCliBackend` 宿主机 `claude`/`codex` 子进程拉起逻辑，并将内嵌长 Prompt 抽离为分层 Prompt Profile（旗舰模型 vs Flash 强约束模板）。 | **`NEG-M106-01`**：非法语料/缺失凭证调用 `synapse reverse extract --json` 输出纯 JSON 且含 `agent_fix_hint` 与确定性 `ExitCode 10/20/30`；AST 守卫确认 `synapse/reverse/` 零宿主机 CLI `subprocess` 调用。<br>`uv run --frozen --extra dev pytest tests/test_reverse_*.py -q` |
| **`PR-M106-02`** | `GAP-104-08`, `14` | **`terrain` 与 `SceneLayerNb3Bridge` CLI + Stage + Schema 合龙及 Top-12 遗留巨石拆瘦**：<br>1. 注册 `synapse terrain generate [--json]` 与 `terrain_generate` Stage + `schemas/terrain_ir.v1.schema.json`（将异常统一为 `ContractValidationError`，诚实标注程序化 FBM 基线与原生网格校验门禁）；注册 `synapse nb3-bridge <reproject-decal|uv-bake|recomposite|blocking> [--json]` 与 `scene_layer_nb3_edit` Stage；<br>2. 按高内聚领域职责拆解 `loc_entropy_ratchet.json` 中 Top-12（`> 1,100 LOC`）历史巨石（含 `recon/multiview.py` 1,457L、`bench/face_tex_rig.py` 1,448L、`mocap/multi_person.py` 1,268L、`couture/synth.py` 1,235L、`inspect/jev_critic.py` 1,223L、`mocap/kinematics.py` 1,201L 等）至 `<= 800` LOC，并执行 `--tighten-ratchet`。 | **`NEG-M106-02`**：`synapse worker run` 可端到端驱动 `terrain_generate`、`reverse_extract`、`scene_layer_nb3_edit` 三个新 Stage（含运动镜头无矩阵退 `ExitCode 43` 与防蒸馏 `.meta.json` 写出）。<br>`PYTHONPATH=python python3 tools/architecture_hygiene_guard.py --check && PYTHONPATH=python python3 tools/wire_guard.py --check` |
| **`PR-M106-03`** | `GAP-104-11` | **加固 `tools/{avatar_assets,forge_assets}` Git 隔离真校验、消除硬编码跨仓写与复用原生网格核**：<br>1. 修复 `tools/avatar_assets/research_assets.py`：解析真实仓库根（`parents[2]`）校验 `.git` 并精确执行 `git ls-files -- tools/avatar_assets/assets/research`；修复 `sync_wgp_stages_from_showcase.py:72` 使用传入的 `wgp_dir` 参数；<br>2. 重构 `tools/forge_assets/build_filmstudio_assets.py`：移除硬编码 `/Volumes/work/dervgen/...` 跨仓写路径，改为必填/沙箱化 `--output-dir` CLI 参数，改用 `synapse.io.glb` 生成 GLB；<br>3. 重构 `tools/forge_assets/ai_mesh_ingest.py`：委托 `synapse.inspect.auto_fix` / `@aether//geo` 执行网格清洗与拓扑校验，消除 `trimesh` 重复实现。 | **`NEG-M106-03`**：在临时 Git 仓库中 `git add` 模拟受限 `assets/research/dummy.bin`，断言 `check_git_isolation()` 非空报错拦截（消除恒空假绿）。<br>`uv run --frozen --extra dev pytest tests/test_avatar_*.py tests/test_forge_*.py -q` |
| **`PR-M106-04`** | `GAP-104-13`, `28` | **执行 `PLAN-0236` 模型注册表清理：清退 `HTTP 401` / 退役模型 ID 并对齐 `models.json v2.0`**：<br>1. 清理 `python/synapse/models/profiles.py`、`training/quadforge_tracks.py`、`bridge/_foundary_models.py` 与 `recon/domains/orchestrator.py` 中的失效/401 模型标识（`TRELLIS.2-large` → `TRELLIS.2-4B`、`Tencent-Hunyuan` → `tencent/HY-Motion-1.0`、移除 `Wan4-Open` / 退役 `cotracker3` / 无主 `"hair_strand_comm"`，严格对齐 `DRIVE_COMMERCIAL_WEIGHT_CATALOG` 与 `foundary` 46 项配方）；<br>2. 刷新 `workenv/google-colab/models.json` 至 `v9.1` 实盘模型清单，锁死商用/非商（`Track-R`）SPDX 边界。 | **`NEG-M106-04`**：全仓注册表扫描断言 0 处 `HTTP 401` 黑名单 Repo ID 与 0 处未在 `SERVING_SERVICES` 注册的孤儿服务名；`verify_cross_repo_contracts.py --require-siblings` `11/11` 全绿。<br>`PYTHONPATH=python python3 scripts/verify_cross_repo_contracts.py --json` |

---

### Wave 4 · `M107`：SSOT 权威文档补全、RFC/PLAN 生命周期诚实对齐与内置 Skills 刷新（4 PRs）

| PR 编号 | 解决 GAP | 核心改造范围与实现方案 | 负向契约测试 (`NEG-*`) 与验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M107-01`** | `GAP-104-24`, `25` | **刷新 `ARCHITECTURE.md`、`WIRE_CONTRACTS.md`、`README.md` 与 `AGENTS.md` 四大根级 SSOT**：<br>1. 在 [ARCHITECTURE.md](../ARCHITECTURE.md) 补全 `synapse.reverse`、`synapse.terrain`、`NanoBanana3Adapter`/`GatewayNB3Provider`、`tools/{avatar,forge}_assets`、新增 CLI 子命令（含 `audio-physio`、`reverse`、`terrain`、`nb3-bridge`）、新增 Stage 与 `SYN-RFC-0079..0083` 导航；<br>2. 在 [WIRE_CONTRACTS.md](WIRE_CONTRACTS.md) 增补 RFC 0155 `dervgen.synapse_service.v1` HTTP 契约、`.flst` v1 地形二进制规范、新增 Schema，并完整对照记录 `[0, 1)` 有界有理软肩 `T_bounded(y)`（主推）与历史二次软肩及 `StyleProfile` 版本串映射；<br>3. 校准 [README.md](../README.md) 与 `AGENTS.md` 中的 `just` 配方数、`wire_guard` 节数、测试文件数与诚实 `L2`/`L3` 状态表述。 | **`NEG-M107-01`**：在 `test_wire_contracts_doc_sync.py` 新增自动断言：`TIER_MAP` 全部子包、`schemas/*.schema.json`、`ExitCode`、`SERVING_SERVICES` 计数与 `just --summary` 配方数必须与 `ARCHITECTURE.md` / `WIRE_CONTRACTS.md` / `AGENTS.md` 精确一致。<br>`uv run --frozen --extra dev pytest tests/test_wire_contracts_doc_sync.py -q` |
| **`PR-M107-02`** | `GAP-104-23`, `26`, `28` | **`PLAN` 与 `SYN-RFC` 生命周期三处强一致纠偏（修复测试硬锁 `Implemented` 反模式）**：<br>1. 重写 `tests/test_wire_contracts_doc_sync.py:41-49`：允许合法 `rfc_status ∈ {Accepted, Implementing, Implemented, Superseded}`，并机械校验每篇 `SYN-RFC-*.md` 的 **YAML `rfc_status` ≡ 正文状态行 ≡ `docs/plans-and-audits-index.md` 标注**；<br>2. 诚实对齐 `SYN-RFC-0060..0062, 0072..0074, 0076, 0077` 状态（将含 `experimental_proxy` 或 `approved_gold_count: 0` 未完结项的 RFC 诚实标为 `Implementing`），为 `0060..0063, 0070` 补齐 `rfc_id`；<br>3. 更新 `PLAN-0239`、`PLAN-0236`、`PLAN-BLUEPRINT` 与 [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) 状态及跨计划承接指针，消除“正文已合入 vs 表格仍 Draft”矛盾，替换残留 `v8_1` / `v8.1.3` 标签。 | **`NEG-M107-02`**：单测注入 YAML `rfc_status: Implemented` 而正文写 `Implementing` 的合成 RFC 样本必失败报错。<br>`uv run --frozen --extra dev pytest tests/test_wire_contracts_doc_sync.py -q` |
| **`PR-M107-03`** | `GAP-104-26`, `27` | **3 篇超限 `SYN-RFC` 瘦身（`<= 30 KB`）、OKF 双向索引闭环与 5 篇已完结 `PLAN` 归档**：<br>1. 将 `SYN-RFC-0071`（56.8 KB）、`SYN-RFC-0072`（59.2 KB）、`SYN-RFC-0076`（38.7 KB）中的长篇算子参数矩阵与评测细表下沉至各自配套 `DESIGN_*.md`，将全部 18 篇 `SYN-RFC-*.md` 严格控制在 `<= 30 KB` 且 `<= 500` 行；<br>2. 将 5 篇 `status: completed` 的 `docs/PLAN-{EXTREMITY-SKIN,INVERSE-MUSCLE-SOFT-TISSUE,ORAL-AURICULAR-AND-MICRO-GROOM,PHYSIO-AV-AND-GRAVITY-DERMAL,SKIN-MICRO-WRINKLE}*.md` 归档至 `docs/archive/plans/` 并同步更新 `docs/index.md`、`docs/plans-and-audits-index.md` 与 `docs/archive/README.md`；<br>3. 为 `tools/forge_assets/README.md` 补齐 OKF frontmatter，规范 `Reference`/`Decision` 类型，在 `test_wire_contracts_doc_sync.py` 增加 `docs/**/*.md -> docs/index.md` 反向完整性校验与 `tools/` frontmatter 扫描。 | **`NEG-M107-03`**：在 `docs/` 下新建未登记至 `docs/index.md` 的临时 `.md` 或任一 `SYN-RFC-*.md` 超过 `30,720` 字节时，文档门禁必红灯。<br>`python3 scripts/check_doc_links.py && uv run --frozen --extra dev pytest tests/test_wire_contracts_doc_sync.py -q` |
| **`PR-M107-04`** | `GAP-104-25`, `29` | **刷新 12 份 `.agents/skills/*/SKILL.md`、`workenv/google-colab/io_spec.md` 与 27 篇活跃文档 RFC 0152 命名**：<br>1. 修复 `.agents/skills/` 与 `io_spec.md` 全部失真处：更新 `dervgen_serving` 至 `v1.2.0`（或当前实装版本）、移除已删 `/api/v1/morph/health`、移除已删 `setup_colab.sh` 调用与已删 `synapse.recon.*` 动捕垫片、修正 `WanAdapter` `soft_knee_forward_tonemap` 描述与 `style_profile.v2.1.0`、补齐退出码 `42/43`、统一 Colab 数据包体积口径；<br>2. 将 27 篇活跃文档中的 `107` 处现行目标仓引用从 `asset-forge`（`:8087`）/ `scene-forge` 统一刷新为 `grand-studio`（`:8091` / `packages/workshop-{asset,scene,avatar,film,lore}`）。 | **`NEG-M107-04`**：自动扫描全部 `.agents/skills/*/SKILL.md` 中引用的仓内 `scripts/*.py` / `workenv/**` 路径均真实存在，且活跃非归档文档 0 处 `asset-forge BFF :8087` 或 `style_profile.v2.0.0`。<br>`python3 scripts/check_doc_links.py && uv run --frozen --extra dev pytest tests/test_wire_contracts_doc_sync.py -q` |

---

### Wave 5 · `M108`：测试盲区清零、防污染锁扩面与 Colab `Tier-G` `v9.1.0` 封板（3 PRs）

| PR 编号 | 解决 GAP | 核心改造范围与实现方案 | 负向契约测试 (`NEG-*`) 与验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M108-01`** | `GAP-104-30`, `31`, `36` | **清除永久 `skip` 死测试、补齐 `synapse.reverse` 等 24 个盲区单测与强化弱断言**：<br>1. 清理 `tests/test_omnimorph_live_e2e.py:800-850`（请求已删 `/api/v1/morph/*`）、`test_cross_repo_contracts.py:953`（退役 `data-inspector`）及 `justfile` 失效的 `morph-bench-live`，将其余 7 项 `OmniMorph` E2E 用例改为注入非 Node 确定性 Mock MCP stdio 传输实跑通过；<br>2. 新建 `tests/test_reverse_{contracts,extractor,state_machine,ingest,cli}.py` 专项套件全面覆盖 `synapse.reverse` 17 个模块（含 `fullbook.py`、`StateMachine` 状态转移、`ingest_art.py`、`ingest_script.py`、`merge_world.py`、`bench.py`）；补齐 `sync_wgp_stages_from_showcase.py`、`terrain` 边界、`mocap/_gdrive`、`dervgen_serving._parity` 与 `scripts/check_doc_links.py` 单测；<br>3. 加固 8 个无断言/`is not None` 弱断言测试并为纯 Mock 测试补齐 `ExitCode 30` Fail-Closed 对偶校验。 | **`NEG-M108-01`**：`test_omnimorph_live_e2e.py` skipped 计数为 `0`；全仓测试可达性扫描断言 `python/synapse/` 与 `tools/` 非 `__init__` 模块 100% 被单测覆盖。<br>`uv run --frozen --extra dev pytest tests/test_omnimorph_live_e2e.py tests/test_reverse_*.py tests/test_terrain_generator.py -q` |
| **`PR-M108-02`** | `GAP-104-32`, `34`, `35` | **扩展 `_check_baselines` 至 `data/manifests/*`、扩面 `DecontamLock` 至 14/14 基准与启用 `--strict-markers`**：<br>1. 扩展 `tools/architecture_hygiene_guard.py` `_check_baselines` 校验 `data/manifests/*report*.json` / `*status*.json`（补齐 `ubuntu24_cpu_verification_report.json` 的 `provenance_tier: "Tier-C"`），并为 8 个缺失 `baseline_v1.json` 的 `benchmarks/*` 目录生成诚实 `Tier-S`/`Tier-C` 基线；<br>2. 将 `DecontamLock` 扩展至全部 `14/14` `benchmarks/*` 套件 + `recon_bench/domains/*`（固化或显式门控 `BlueprintBench` 槽位指纹）；修正 `scripts/run_face_tex_bench.py:64` 默认 `--version v2` 并补齐 `justfile` 中 `reverse-bench`、`terrain-verify`、`hybrid-3d-verify`、`serving-parity` 配方；<br>3. 在 `pyproject.toml` `addopts` 启用 `--strict-markers`，规范补齐 `gpu_smoke` / `external_data` 标记，并在 `ubuntu24` 增加原生扩展零跳过验证配方。 | **`NEG-M108-02`**：在 `data/manifests/` 任一报告写入 `NaN` 或非法 `provenance_tier`，`architecture_hygiene_guard --check` 必以 `ExitCode 10` 拦截；传入未声明 pytest marker 必报错退出。<br>`just pre-pr && PYTHONPATH=python python3 scripts/verify_decontam_lock.py` |
| **`PR-M108-03`** | `GAP-104-33` | **Colab L4/A100 `3D-VS1..3D-VS3` 实卡 `Tier-G` 归档与 `synapse v9.1.0` / `dervgen-serving v1.2.0` 封板签收**：<br>1. 按 [`synapse-colab-testing`](../.agents/skills/synapse-colab-testing/SKILL.md) SOP 在 `ubuntu24` 预构建 `cp312` 原生扩展包并同步至 Colab GPU 实例，基于 Google Drive `647.71 GiB` 真实商用权重实跑 `3D-VS1`（`ReconBench-v1` + 真双渲染对拍）、`3D-VS2`（`FaceTexBench-v2` + `MotionBench-v1.1` 零滑步 IK）、`3D-VS3`（`WGP-RoundTrip-Bench` 真 VLM + 冻结 `Visual-JEV` `Best-of-N`）及 `run_serving_parity_suite.py --mode real-gpu`，确保 `"mock_fallbacks_used": []` 并在结束后立即执行 `colab stop` / `runtime.unassign()`；<br>2. 归档 `data/baselines/v9_1_signoff_report.json`（修正真实可复跑 `colab_runner.py` CLI 参数），同步版本号 `synapse 9.1.0` / `dervgen-serving 1.2.0` 并完成全仓签收。 | **`NEG-M108-03`**：`v9_1_signoff_report.json` 记录的每条 CLI 命令经参数解析器实核 100% 合法，且 `Tier-G` 报告含 `is_synthetic_fixture=true` 或非空 `mock_fallbacks_used` 时立即被守卫拒绝。<br>`just pre-pr && uv run --frozen --extra dev pytest tests/ -m "not slow and not gpu_smoke" -q` |

---

## 5. 全局风险控制与不变量护栏

1. **零跨仓契约破坏锁步**：任何涉及 `dervgen_serving` CLI 参数（`--host` / `--port 8080` / `--service`）、46 项 `SERVING_SERVICES` 服务名、`FGPP v1.0` 15 通道、`StyleProfile v2.1.0` 或 `CommandIR` 映射的 PR，合入前必须额外跑通 `PYTHONPATH=python python3 scripts/verify_cross_repo_contracts.py --require-siblings --json`（`11/11 passed`）。
2. **禁止拉高棘轮或弱化规则伪造绿灯**：`tools/loc_entropy_ratchet.json` 仅允许通过 `--tighten-ratchet` 单向下调；严禁新增 `pyproject.toml` `per-file-ignores`、`# type: ignore` 或 `|| true` 掩盖架构与类型缺陷。
3. **算力纪律 (`R-ENV-03`)**：全量 CPU 回归与原生 C++ 扩展联调统一在 `ubuntu24` `/root/work/workspaces/{user}/{task}/` 隔离目录执行；Colab L4/A100 仅在 Wave 5 `PR-M108-03` 门禁全绿后按三阶段校准规范启动，实测完毕立即停机释放配额。

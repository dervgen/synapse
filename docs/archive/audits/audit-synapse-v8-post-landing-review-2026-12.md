---
type: Audit
title: "Synapse v8.0 封板后架构、工程实现、技术债务、文档质量与冗余信息深度审查报告 (2026-12 · Rev 2)"
description: "基于 HEAD 48c96d5 (v8.0.0 + PR #524–#550 / SYN-RFC-0077 & 0078 / WGP-Calib-v1 / Gemini VLM，全仓 403.0k LOC / 1,162 文件与跨 11 仓源码实核) 对 synapse 架构边界、工程实现与安全质量、技术债务、文档质量及全仓冗余信息的系统性审计报告，输出 48 项 P0/P1/P2 缺陷台账与改进路线锚点。"
tags: [synapse, audit, architecture, implementation, tech_debt, documentation, redundancy, security, cross_repo]
status: superseded
created_date: "2026-12-10"
last_revised: "2026-12-11"
author: "Agent (gemini4-neon)"
stale_after: "2027-06-10T00:00:00Z"
related_repos: [synapse, aether, wgp, foundary, render-farm, asset-vault, forgekit, asset-forge, fulgur, caelum-core, tecton, rules_dervgen_env, all-overview]
---
# Synapse v8.0 封板后全维度深度审查报告 (`Post-v8.0 Review · 2026-12 · Rev 2`)

- **审查基线**: `synapse` @ `main` (`48c96d5`, `PR #550`, `synapse==8.0.0`, `dervgen-serving==1.0.0`)
- **增量窗口**: 继 [2026-12-09 首次全仓审查](AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md)（`628dddc`, `v7.2.0`）与 `PLAN-M92-M96`（30 PRs 封板 `v8.0.0` @ `8215fd1`）之后，主干密集合入 **27 个 PR（`#524–#550`）**，涵盖 Colab L4 Tier-G 验证、`PLAN-0207`、`PLAN-0210`、`SYN-RFC-0077`（蓝图 512 层切片生长与组装）、`SYN-RFC-0078`（`WGP-Geo` 确定性建模、往返基准、空心腔/C柄与 `GeminiVlmWgpBackend`）及 `WGP-Calib-v1` 四重标定验证套件（`#547–#550` 联动 `aether#943/#945`、`wgp#113`、`forgekit#523`、`asset-forge#210/#211`、`foundary#262/#263`）。
- **审查规模**:
  - **仓内全量资产（403,010 LOC / 1,162 文件）**：`python/synapse/`（442 `.py` / 195,262 LOC；含非 `.py` 共 494 文件 / 197,468 LOC）、`python/dervgen_serving/`（36 `.py` / 16,534 LOC）、`scripts/`（63 `.py` / 20,606 LOC）、`tools/`（6 `.py` + 1 `.json` / 3,108 LOC）、`tests/`（298 文件 / 102,937 LOC / 3,100+ 测试项）、`docs/`（109 文件 / 29,117 LOC / 3.11 MB；含根文档、Benchmark README、Colab 文档与 Skills 共 **131 篇 Markdown / 32,300+ LOC / 3.39 MB**）、`benchmarks/`（54 文件 / 11,578 LOC）、`schemas/`（10 文件 / 1,307 LOC）、`data/`（72 文件 / 17,535 LOC）、`workenv/`（8 文件 / 1,441 LOC）、`.agents/`（10 文件 / 1,379 LOC）。
  - **跨仓只读实核（11 个关联仓库）**：`aether`、`wgp`、`foundary`、`render-farm`、`asset-vault`、`forgekit`、`asset-forge`、`fulgur`、`caelum-core`、`tecton`、`rules_dervgen_env`、`all-overview`。
- **配套改进计划**: [`PLAN-M97-M101` (`Synapse v8.1` 止血、跨仓合龙、去冗余与文档瘦身实施计划 · 5 Waves · 24 原子 PR)](../plans/plan-m97-m101-synapse-v8-1-consolidation-and-hygiene.md)

---

## 1. 执行摘要与五维健康度总评

### 1.1 一句话结论

在 `v8.0.0` 封板后的密集迭代中，全仓规模从 **342k LOC 膨胀至 403.0k LOC（+61k LOC / +27 PRs）**；由于 **`justfile` 尾部 `import?` 静默覆盖 `py-lint`**，架构、DAG、卫生与类型门禁在合入链路中形同虚设，最新合入的 `PR #547–#550`（`WGP-Calib-v1` + `SYN-RFC-0078` 加固/VLM）虽补齐了 `aether#945` 原生 `profile_sweep` 桥接与 `wgp#113` Schema 字段，却在 `main` 上**直接新增了顶层 `cli ↔ pipeline` 循环依赖、将 LOC 门禁违规从 1 处扩增至 3 处、引入未消毒 `blueprint_id` 任意文件写漏洞与 `GeminiVlmWgpBackend` 合规绕过、并暴露 `asset-forge` 运行期响应字段错配与 `SYN-RFC-0078` 交付手册大面积不可运行示例**。目前 **`main`（`48c96d5`）上全部 5 项核心静态门禁全线红灯**。

### 1.2 `main` (`48c96d5`) 实跑门禁全景（实证输出）

| 门禁命令 | 实际退出码 | 实测结果与失真原因 |
| :--- | :---: | :--- |
| `PYTHONPATH=python python3 tools/import_dag_guard.py --check` | **`1` (FAIL)** | **新回归 (`PR #549`)**：`CYCLE: cli → pipeline → cli`（`pipeline/stages/blueprint.py:121` 反向导入 `synapse.cli._recon_wgp_geo._load_mask_array`）；此外仍盲视 `dervgen_serving` 18 文件循环 SCC。 |
| `PYTHONPATH=python python3 tools/architecture_hygiene_guard.py --check` | **`10` (FAIL)** | **3 处 `ENTROPY-LOC-PY`（较 `8e356b2` 增 3 倍）**：`bridge/foundary_client.py`（1,287 > 838）、`recon/wgp_geo/operators.py`（**996 > 800**）、`recon/wgp_geo/inverse_decomposer.py`（**841 > 800**）。 |
| `python3 tools/sync_ruff_ssot.py --check` | **`1` (FAIL)** | `pyproject.toml:172-176` 忽略了 SSOT 强制启用的 5 条规则：`N803, N806, RUF001, RUF002, RUF003`。 |
| `python3 ../all-overview/scripts/audit_doc_alignment.py --root .` | **`1` (FAIL)** | **`6` 项 `DOCS_INDEX_STATUS_DRIFT`**（`docs/index.md` 行 67, 92, 93, 94, 95, 98 与文件 frontmatter 不一致；`PR #548` 仅修掉 1 项）。 |
| `uv run --extra dev mypy --strict python/synapse python/dervgen_serving tools/` | **`1` (FAIL)** | **159 项错误 / 58 个文件**（其中 **103 项为非缺失 stub 的真实类型/运行期错误**，且 `python.just:29` 以 `\|\| true` 掩盖）。 |
| `.venv/bin/python tools/wire_guard.py --check` | `0` (盲区) | 跳过 3/10 Schema 的 Python 字段对齐、跳过 `SYN-RFC-0077` / `SYN-RFC-0078` / `WGP-Calib-v1`、仍检查 `StyleProfile v2.0.0`。 |
| `.venv/bin/python scripts/verify_cross_repo_contracts.py --json` | `0` (盲区) | 仅查 6 项窄字符串/枚举；盲视 `foundary` `clip_embed` 启动即崩、`asset-forge` `WgpCompileResponse` 字段错配、`wgp`/`forgekit`/`aether` `SYN-RFC-0077/0078` 漂移与 `caelum`/`fulgur` 失配。 |
| `uv run --extra dev ruff check` / `ruff format --check` / `check_doc_links.py` | `0` (PASS) | 845 `.py` 格式通过；131 `.md` 本地相对路径存在性通过（但未校验 `#anchor` 与 frontmatter）。 |

### 1.3 五维健康度评分（演进对照）

| 审查维度 | 2026-12-09 (v7.2) | 2026-12-10 (`8e356b2`) | 2026-12-10 (`48c96d5`) | 核心实证变化 |
| :--- | :---: | :---: | :---: | :--- |
| **1. 架构与跨仓边界** | 46 / 100 | 50 / 100 | **47 / 100** | `aether#945`/`wgp#113` 补齐了部分 Schema 与 worker 协议，但 `PR #549` 打破顶层 `import_dag_guard`（`cli ↔ pipeline` 循环），`asset-forge#210/#211` 与 `synapse` 出现运行期响应字段错配（UI 渲染 `undefined verts`），`wgp` 仍被完全绕过。 |
| **2. 工程实现与安全质量** | 43 / 100 | 49 / 100 | **46 / 100** | 新增 `blueprint_id` 任意文件写路径穿越与 `GeminiVlmWgpBackend` `NEG-BP03` 绕过 / API Key 泄露；`WGP-Calib-v1` 四重 Oracle 存在离线静默放行与自对比回退；`bevel` C++/Python 均仅缩点不倒角且公式分叉；既有 `face_morph_edit`/`dispatch_native`/`_gdrive` pickle RCE/SSRF 未关闭。 |
| **3. 技术债务与模块内聚** | 52 / 100 | 45 / 100 | **43 / 100** | 55 个遗留巨石零消减，又新增 2 个破上限文件（`operators.py` 996L、`inverse_decomposer.py` 841L）；9 组 45 文件机械拆分债（18.8k LOC）未动；`cli/_recon_wgp_geo.py` 反向耦合 `synapse.bench` 并硬编码假哈希。 |
| **4. 文档质量与一致性** | 54 / 100 | 44 / 100 | **42 / 100** | `#548` 补入了 `SYN-RFC-0078` 入口，但新交付手册 `SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md` 含 **8+ 处复制即报错的 CLI / HTTP / 伪造 `.wgp` DSL 示例** 与错误 Oracle 阈值；`WIRE_CONTRACTS.md` 4/9 错误 `ExitCode` 名、7/13 `SYN-RFC` 状态漂移与 `audit_doc_alignment` 6 错仍在。 |
| **5. 冗余信息控制** | 50 / 100 | 38 / 100 | **36 / 100** | `#547–#550` 再次叠加第 13 套手写软光栅（`wgp_calib_report.py`）、第 13 文件 HTML/MD 生成器、第 48 条 `justfile` 配方与独立 `run_wgp_calib_suite.py`、重复 OBJ 解析器（损坏负索引）、重复线框加载器与重复 `google-genai` 引导。 |
| **综合工程健康度** | **51 / 100** | **46 / 100** | **43 / 100** | **5/5 核心静态门禁全红，必须立即停止功能扩张并执行 `PLAN-M97-M101` 整顿计划。** |

### 1.4 增量复核：`PR #547–#550` 与关联仓提交的真实改善 vs 新回归

| 方向 | 实证进展（已改善） | 残余缺口或新引入回归 |
| :--- | :--- | :--- |
| **`SYN-RFC-0078` 原生桥与 Schema** | `aether#943/#945` 落地 `wgp_profile_sweep_oracle` 与 `aether_geo_worker` `profile_sweep`/`bevel_creases`；`wgp#113` 对齐 `bevel`/`voxel_res`/`provenance`/`wearable_slot` 字段；`synapse#549/#550` 接入 `aether_geo_worker_client` | 仍 **0 次 `import wgp`**；`bevel` C++/Python 均未真正切边倒角且公式不一致；`operators.py` 996L 破上限且 `eval_prim_op`/`eval_template_prior_op` 漏传 `worker_client`；`strict_native=True` 仍静默在 Python 跑 6 类算子；`aether` `outer_loop` vs `outer_loop_2d` 命名分裂 |
| **编译器、线框与 VLM 反演** | `#549` 引入 `part_owner` 并查集修复线性多跳合并 `A→B→C`；`#550` 新增空心腔/C柄与 `GeminiVlmWgpBackend` | `PR #549` 引入 **`cli ↔ pipeline` 顶层循环**（破坏 `import_dag_guard`）；菱形/自合并 `p_owner_id == c_owner_id` 仍删整网格；新增 **`blueprint_id` 任意文件写** 与 **`vlm_backend.py` `NEG-BP03` 绕过 / API Key 泄露**；`inverse_decomposer.py` 841L 破上限、空掩膜崩、VLM 补丁后未重建参数集 |
| **`WGP-Calib-v1` & `WGP-RoundTrip`** | `#547` 新增 10 件标准 `.wgp` 标定模型与四重 Oracle 架构；`#549` 为 `WGP-RoundTrip` 增加 `--staged-dir` 与 `tautological_self_check` 标记 | `WGP-Calib-v1` Oracle 2 离线静默放行、Oracle 3 异常时静默回退自对比、Oracle 4 漏单调性与正体积校验、未测入库 `.wgp` 文件；`WGP-RoundTrip` 默认回放仍 24/24 自对比返回 `all_passed=True` |
| **跨仓与文档同步** | `#548` 将 `SYN-RFC-0077/0078` 与 `WGP-Calib-v1` 写入顶层文档并消掉 1 处 `docs/index.md` 漂移；`forgekit#523` 增设 `wgp-verify`/`wgp-decompose` 路由 | `asset-forge#210/#211` 与 `synapse` 存在运行期 JSON 字段名全线错配；`SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md` 含 8+ 处不可运行命令/伪造 DSL；Stage 实为 **36**（文档仍写 `31`/`32`）；`SYN-RFC-0077` 仍标 `Draft` |

---

## 2. 架构与跨仓边界审查 (`Architecture & Cross-Repo Boundaries`)

### 2.1 P0 级系统性架构故障

1. **`GAP-97-01` [P0] — `just py-lint` / `py-test` / `py-typecheck` 门禁被静默覆盖与失效**：
   - `justfile:3` 声明 `set allow-duplicate-recipes`，`justfile:9-13` 定义含 `import_dag_guard.py` 与 `architecture_hygiene_guard.py` 的 `py-lint`，但尾部 `import? '../rules_dervgen_env/just/python.just'` **在本地存在 `../rules_dervgen_env` 时直接覆盖了 `py-lint`（仅跑 `ruff`）与 `py-test`**，`py-typecheck` 以 `uv run mypy . || true`（`python.just:29`）吞掉全部类型报错。
   - **直接后果**：主干先后放进了 `foundary_client.py`（1,287 LOC）、`wgp_geo/operators.py`（996 LOC）、`wgp_geo/inverse_decomposer.py`（841 LOC）、`cli ↔ pipeline` 顶层循环依赖与 159 项 `mypy --strict` 错误。
2. **`GAP-97-02` [P0] — `foundary` ↔ `dervgen_serving` `clip_embed` 启动即崩溃 (`KeyError`)**：
   - `../foundary/internal/service/serving_recipes.go:422` 配置容器启动参数 `--service clip_embed`，但 `dervgen_serving` 的 `_ADAPTER_CLASSES` 未注册 `clip_embed`，`ServingEngine(service_filter="clip_embed")` 在 `python/dervgen_serving/_adapters/embed_registry.py:558, 604` 直接抛出 `KeyError` 崩溃。
   - 此外 `dervgen_serving` 同时注册了 `delight_open` 与 `open_delight` 两个别名，而 `foundary` 仅配置 `open_delight`。
3. **`GAP-97-03` [P0] — `dervgen_serving` 绑定 `0.0.0.0` 默认 Fail-Open 无鉴权**：
   - `python/dervgen_serving/server.py:721-725, 761-765` 默认 `auth_token=""`，空令牌直接放行全部路由（含 `POST /v1/{service}`、`POST /api/v1/morph/run`、`/encode-*`）；而 `../foundary/internal/service/serving_recipes.go:643, 814` 容器配方始终传入 `--host 0.0.0.0` 且未向容器注入 `DERVGEN_SERVING_AUTH_TOKEN`。
   - `GET /healthz`（`server.py:354`）泄露 `cas_dir`，`GET /api/v1/morph/health`（`server.py:850-857`）在鉴权前执行并泄露内部路径；`server.py:693-703` 的 localhost 任意端口 CORS 通配叠加默认空鉴权，允许任意本机网页调用 GPU 推理。
4. **`GAP-97-04` [P0] — `SYN-RFC-0078` (`wgp_geo`) 仍完全绕过 Layer 0.5 `wgp` 且 `bevel`/原生桥不完整**：
   - 虽然 `wgp#113` 对齐了 `bevel`/`voxel_res`/`provenance`/`wearable_slot` Schema 字段，但全仓 `python/` 对 Layer 0.5 `wgp` 的 `import` 仍为 **`0`**，`pyproject.toml` 无 `wgp` 依赖；`wgp_geo/schema.py`（650+ LOC）仍重复实现 `../wgp/python/wgp/geo_verifier.py` 且存在 `@constraint` 算术文法（`synapse` 放行 `+,-,*,/` vs `wgp` 拒绝）、Socket 命名规则（全小写 vs `startswith("socket_")`）、协议版本（`2.0.0` vs `2.1`）以及 `.wgp` DSL 序列化丢失 `provenance`（`schema.py:558-644`）等实时漂移；同时 `wgp#113` 自身在 `geo_verifier.py:158-172` 与 `455-469` 重复校验 `provenance.training_allowed`（冲突输出 `NEG-BP03` + `NEG-WG06`）。
5. **`GAP-97-05` [P0] — `SYN-RFC-0077` (`BlueprintAssembly-v1`) 跨 `aether`/`forgekit`/`synapse` 三仓线格式漂移**：
   - `../aether/asset_ir/include/aether/asset_ir/blueprint_assembly_ir.h:36`（及 `tools/test_geo_worker_blueprint_guides.cc:63`）与 `../forgekit/packages/asset-ir/src/blueprint-assembly-ir.ts:135` 将 `guides.v1.json` 锁定为 **`"blueprint_guides.v1"`**，而 `python/synapse/recon/blueprint/schema.py:348` 写出的是 **`"topology_guide_bundle.v1"`**；
   - 同协议还存在 5 处并发漂移：`BlueprintGrowthEngine` 枚举数（5 vs 6）、`ring_vertex_count` 默认值（`24` vs `16`）、`domain_category` 默认值（`"generic_rigid"` vs `"body_skin"`）、重复 `connector_id` 校验（拒绝 vs 放行）、`training_allowed` 层级（扁平 vs 嵌套），且 `aether` `geo_worker_mesh_ops.cc` 忽略 `closed`/`is_closed`。
6. **`GAP-97-06` [P0] — `dervgen_serving` 18 文件运行期循环依赖 + `import_dag_guard.py` 盲区**：
   - `tools/import_dag_guard.py:13-14` 文档声称守护 `dervgen_serving` 无内部循环，但 `L467-495` 从未对其运行 Tarjan SCC，也未扫描动态导入，且 `L182` 对 `synapse` 跳过同包内文件级依赖。
   - 文件级 Tarjan SCC 实核暴露 **6 组运行期循环依赖**（含新增 `cli ↔ pipeline`、`dervgen_serving` 18 文件 SCC、`synapse.pipeline` 11 文件 SCC，及 `face_tex`/`mocap`/`adapters.lora` 3 组双文件 SCC）外加 3 组 `TYPE_CHECKING` 循环。
7. **`GAP-97-43` [P0 · 新增 `#549/#550`] — 顶层包级循环 `CYCLE: cli → pipeline → cli` 与双文件破 LOC 上限**：
   - `PR #549` 在 `python/synapse/pipeline/stages/blueprint.py:121`（`handle_wgp_geo_decompose`）反向导入 `from synapse.cli._recon_wgp_geo import _load_mask_array`，与 `cli → pipeline`（`_worker.py:57`、`_bench.py:53` 等）形成顶层循环，**直接打挂 `tools/import_dag_guard.py --check`（exit 1）**；
   - 同批次将 `wgp_geo/operators.py` 推至 **996 LOC**（>800）、`wgp_geo/inverse_decomposer.py` 推至 **841 LOC**（>800）；`pipeline/stages/__init__.py:11-15,59-92` 漏导出 `handle_wgp_geo_compile`/`handle_wgp_geo_decompose`；`cli/_recon_wgp_geo.py:560,601-603` 将生产 CLI 耦合到 `synapse.bench._blueprint_review_html` 并硬编码假哈希（`"wgp_decompose_input"` / `"0000000000000000"`）。
8. **`GAP-97-45` [P0 · 新增 `#549/#550` ↔ `asset-forge#210/#211`] — `asset-forge` 运行期响应字段名全线错配**：
   - `../asset-forge/src/core/blueprintGatewayClient.ts:157-203` 与 `BlueprintAssemblyWorkspace.tsx:279,307` 期望 `vertex_count`/`face_count`/`mesh_sha256`/`manifest_path`、`best_iou`/`rounds_run`/`review_dashboard_path`、`violations`；
   - `synapse`（`wgp_geo/compiler.py:68-80`、`inverse_decomposer.py:105-115`、`cli/_recon_wgp_geo.py:301-338,546-615`）实际返回 `total_vertices`/`total_faces`/`geometry_sha256`/`summary_json`、`final_ortho_iou`/`rounds`（列表）/`dashboard_md_path`、`resolved_params`，致 Studio UI 实测渲染 **`undefined verts`** 且永不展示 `best_iou`；
   - 另 `../forgekit/server/forgekit-gateway/internal/gateway/blueprint_handler.go:460-563`（`#523`）未透传 `#550` 新增的 `--backend`/`--vlm-model`/`--strict-vlm`/`--strict-native`/`--no-native-worker` 参数。

### 2.2 P1/P2 级架构边界、跨仓与构建体系缺陷

- **`GAP-97-07` [P1] — Layer 2.5 边界渗漏（`NG-1` / `R-ARCH-07`）**：`python/synapse/morph/http_service.py`（674 LOC）将 HTTP 端点留在 Tier-3 SDK 且每请求泄漏未清理 `tempfile.mkdtemp`（`L473`）；`morph/cli.py`（766 LOC）独立于 `synapse/cli/`；`dervgen_serving/server.py:63-64, 221-237, 623-672` 维护有状态内存队列 `_jobs`（1024）与 `ThreadPoolExecutor`；`scripts/dev_preview_viewer.py` 保留 `TCPServer` 常驻服务。
- **`GAP-97-08` [P1] — `synapse.recon` 神包膨胀与 7 条并行 3D 建模/重建管线失焦**：`python/synapse/recon/` 膨胀至 **104 文件 / 42,100+ LOC**（混装 Video-to-3D/3DGS/USD、15 个废弃动捕垫片、`face_tex/`、`blueprint/`、`domains/`、`geometry/`、`wgp_geo/`、`loop/` 共 8 个有界上下文），全仓并存 7 条 3D 管线。
- **`GAP-97-09` [P1] — 跨仓校验与 `wire_guard.py` 盲区**：`verify_cross_repo_contracts.py` 仅查 6 项，漏检 `wgp`、`forgekit`、`asset-forge`、`fulgur`、`caelum-core` 与 `asset-vault` RFC 0128 回调 HMAC；`caelum_bridge.py:58, 126` 探测的 `cryptomatte_name_hash` 与 `caelum.metrics.detect_fireflies` 在 `../caelum-core` 中不存在；`fulgur_bridge.py:330` 仍发送 `"schemaVersion": 2`（应 `SceneStageIR v3.0`）；`wire_guard.py` 跳过 3/10 Schema Python 对齐、`job_bundle` 36 Stage 枚举、`SYN-RFC-0077`/`0078`/`WGP-Calib-v1` 及 `server.py:66` 过时 `_DEFAULT_SERVING_VERSION = "0.2.1"`。
- **`GAP-97-10` [P1/P2] — 孤立根部 C++/Bazel 配置、`uv.lock` 版本漂移、失效 CI Job 与无锁 `dervgen-serving`**：零 C++/Bazel 源码却滞留 5 份根配置（`.bazelversion`/`.bazelignore`/`.clang-format`/`.clang-tidy`/`CPPLINT.cfg`）及无用 `pybind11`；`uv.lock:2322` 在 `main` 上仍锁 `synapse == 7.2.0`（与 `pyproject.toml:7` `8.0.0` 漂移）；`python/pyproject.toml` 未纳入根 `uv` workspace 且无锁文件；`.github/workflows/ci.yml:296-356` 仍在已删除 `tools/data-inspector` 跑 Job 3/4，`L102` `mypy` 漏掉 `python/dervgen_serving`，未跑 `ruff format --check` 与 `architecture_hygiene_guard`。

---

## 3. 工程实现、安全与代码质量审查 (`Engineering Implementation & Quality`)

### 3.1 P0 级安全漏洞与反作弊 (`R-GOV-03`) 破口

| ID | 严重度 | 位置 | 实证问题与风险 |
| :--- | :---: | :--- | :--- |
| **`GAP-97-11`** | **P0** | `python/dervgen_serving/face_morph_edit.py:321, 350-370, 472, 575-576` | **客户端参数绕过真权门禁**：HTTP 请求传入 `params.test_fixture_override` 或 `inputs._synthetic_fixture` 即可在 `allow_mock=False` 时绕过 `NEG-207-08` 并伪标 `"is_mock": False`。 |
| **`GAP-97-12`** | **P0** | `python/dervgen_serving/_studio/dispatch_native.py:326-329` | **任意本地文件读**：`_extract_pil_image_for_3d()` 直接 `Image.open(Path(raw))`，无 `_resolve_safe_image_path` 沙箱校验。 |
| **`GAP-97-13`** | **P0** | `python/synapse/mocap/_gdrive/part_2.py:436`, `part_3.py:161`; `scripts/stage_open_motion_benchmark.py:112` | **远程 ZIP `pickle.loads` RCE**：远程 ZIP 无条件 `pickle.loads`（`# noqa: S301`），`stage_open_motion_benchmark.py` 默认 `allow_pickle=True`，逃逸 `architecture_hygiene_guard`。 |
| **`GAP-97-14`** | **P0** | `python/synapse/cli/_bench_domains.py:141-163, 209-226, 279-316` | **标准 CLI 4 处假绿/计数桩**：`synapse bench quality --suite rsi` 硬编码 `0.70` vs `0.78` + `min_scenarios=0` 恒绿；`face v2`/`motion`/`morph` 仅读清单计数。 |
| **`GAP-97-15`** | **P0** | `bench/blueprint_bench.py:496-627`; `bench/wgp_roundtrip_bench.py:650-671`; `bench/wgp_roundtrip_catalog.py:132-133, 209-288` | **新基准自对比与硬编码假绿**：`BlueprintBench` R1 强钳 `0.88`、R2 硬编码 `0.90`、R3 硬编码 `1.0`、`--mode curated` 不测精选资产；`WGP-RoundTrip` 虽在 `#549` 加了 `tautological_self_check` 字段，但默认 `just wgp-roundtrip-bench-replay` 仍 24/24 自对比返 `all_passed=True` 且 HTML 报告隐藏该标记。 |
| **`GAP-97-16`** | **P0** | `dervgen_serving/clip_embedding.py:695-697, 749-786, 919-922`; `morph/http_service.py:568-611` + `ai_planner.py:219` + `perception.py:89` | **两类 SSRF 与 DNS 重绑定绕过**：`clip_embedding.py` 用 `opener.open()` 绕过 `urlopen` AST 守卫、无钉扎 IP 且混用回调/图片白名单；`morph` 校验 `allow_loopback=False` 后下游却以 `allow_loopback=True` 拨号且无读取上限；`scripts/fetch_{classic_mocap_bvh,gnm_assets}.py` 仍用裸 `urlopen` 与无上限 `zlib.decompress`。 |
| **`GAP-97-44`** | **P0 · 新增 `#549/#550`** | `recon/wgp_geo/schema.py:245, 578-586`; `pipeline/stages/blueprint.py:107, 154-156`; `cli/_recon_wgp_geo.py:321, 569-573`; `recon/wgp_geo/vlm_backend.py:9, 99, 115, 150-232` | **未消毒 `blueprint_id` 任意文件写 + `GeminiVlmWgpBackend` 安全与 `NEG-BP03` 绕过**：`blueprint_id` 允许 `../../`（JSON）与 `..`（DSL）并直接拼入 `.wgp`/`.json`/`.glb` 写出路径，叠加 `operators.py:894` `pack_relpath` 路径穿越，可经 VLM 提示注入实现任意读写；`vlm_backend.py` 声称强制 `NEG-BP03` 实未校验/未写入 `provenance(source="gemini_vlm", training_allowed=False)`、`api_key` 缺 `repr=False` 致日志泄露密钥、`read_bytes()` 与 `interactions.create()` 缺大小/超时/token 上限、`propose_graph_patch` 在 `strict=True` 仍静默吞错、且丢弃 `hollow_cavity`/`front_ink_mask`。 |

### 3.2 近期合入的功能、标定与跨端一致性缺陷 (`P1`)

- **`GAP-97-17` [P1] — `bridge/foundary_client.py`（PR `#540`）多重传输缺陷**：循环外算 `url` 致失效重试不重解析（`L1014-1088`）；`submit()`（`L1053`）漏捕 `ValidationError`；4 处无上限 `resp.read()`；控制/数据面混用单 Token；隧道派发无 5xx 重试且重启丢映射；`async_mode=True` 遇 `failed` 未短路。
- **`GAP-97-18` [P1] — `SYN-RFC-0077`（`recon/blueprint/` & `bench/blueprint_*`）正确性缺陷**：`slice_sdf.py:188,235-263` 静默将 512 层降采样至 64 层且各向同性缩放失真；`assembler.py:262-287,351` 自合并误删网格 + 路径穿越、`guide_project.py:500` 路径穿越；`quad_loft.py:330-444` `.obj`/`.glb` 封口拓扑不一致；`retopo_bridge.py:150-155` 非严格模式丢 `guide_bundle`；`blueprint_curator.py:189,458` 非原子写 + 漏 `slot_id` 校验；`_blueprint_review_html.py:189,449,537` 花式索引 Z-Buffer 竞态（需 `np.maximum.at`）+ Markdown 审阅页 `input_image_relpaths` 死节与 CLI 路径 CWD 矛盾。
- **`GAP-97-19` [P1] — `SYN-RFC-0078`（`recon/wgp_geo/` & `rl/wgp_geo_reward.py`）残余缺陷**：`schema.py:356,366,371,435,441` 仍缺 `math.isfinite()` 拦截 `NaN`/`Inf`，且 `min_wall_mm` 按未缩放 `profile_rz` 校验；`operators.py:893-894` `FieldLeafOp.pack_relpath` 仍无路径穿越校验，且 `gnm_v3_head`（14 环椭球）/ `hair_groom_pack`（8 矩形片）仍为占位几何；`compiler.py:252-270,333,371` 菱形/自合并 `p_owner_id == c_owner_id` 仍删除整网格，且非连接 `attach_to` 随子件移动脱落；`wgp_geo_reward.py:365` 将负惩罚钳零且挪用视频字段、未接训练器；`aether_geo_worker_client.py:387,527` 存在 `input.fmesh.bin` 同名覆盖风险且 `_run_algorithm`/`profile_sweep` 漏传 `--sandbox-dir`。
- **`GAP-97-46` [P1 · 新增 `#547/#549`] — `WGP-Calib-v1` 四重 Oracle 静默放行与校验缺口 (`bench/wgp_calib_verifier.py`)**：
  - Oracle 2（`L370`）在未传 `aether_oracle_bin` 时直接返回 `(True, [], {"enabled": False})`——而 `just wgp-calib-verify` 与 `test_wgp_calib_suite.py:84` 均未传入 `--aether-oracle` 且脚本不自动发现二进制，致默认 10/10 绿灯实为 Oracle 2 完全未跑；
  - Oracle 3（`L485-493`）宽泛捕获 `trimesh.load()` 异常后静默回退至 Synapse 自身 `load_staged_mesh_file`（将损坏 GLB 掩盖为自对比通过），且未校验 `watertight` 与 `signed_volume_m3`；
  - Oracle 4（`L535-559`）未执行文档宣称的体积单调性与正体积检查；`expected_cavity_ring_area_m2`（`wgp_calib_models.py:49,224`）从未被校验；套件编译内存构造的对象而非入库的 `benchmarks/wgp_calib_v1/WC01..WC10.wgp` 文件。
- **`GAP-97-47` [P1 · 新增 `#549/#550` ↔ `aether#945`] — `bevel` 几何伪实现与分叉、`aether` 原生路由漏口与反演健壮性**：
  - `../aether/geo/src/profile_sweep.cc:543-624` 与 `operators.py:752-793` 的 `bevel` 均**不切边、不增倒角面**（立方体仍为 8 顶点 12 三角，仅向内缩点），且 C++（焊接法线 `-0.35*width_m`）与 Python（未焊接 1-ring 质心拉拽，对分法线网格为空操作）公式互异，直接破坏 `NEG-WG05` 跨后端确定性；
  - `aether` 内部协议分裂：`geo_worker_mesh_ops.cc:781,791` 用 `outer_loop`/`hole_loops` 而 `wgp_profile_sweep_oracle.cc:192,195` 用 `outer_loop_2d`/`hole_loops_2d`，`worker_cli.cc:15-20` 帮助漏列新算子；
  - `operators.py:130-158,871-882` 漏传 `worker_client`，`strict_native=True` 仍在 Python 跑 `PrimOp`/`QuadLoftOp`/`shell`/`mirror`/`array`/`sdf_smooth_union`，`compiler.py:497` 在部分算子静默回退时仍宣称 `execution_backend="aether_geo_worker"`；
  - `inverse_decomposer.py:232-246,735-755`：`_build_hollow_c_handle_loft` 遇空白掩膜因 `np.min(ys)` 崩 `ValueError` 且硬编码马克杯毫米尺（`3.5–15 mm`），`refine_blueprint_closed_loop` 在 VLM `propose_graph_patch` 新增/重命名参数后不重建 `current_params`/`ranges`。

### 3.3 `dervgen_serving`、核心子系统与静态质量审查 (`P0/P1`)

- **`GAP-97-20` [P1] — `dervgen_serving` 41 项服务实态与策略漏口**：仅 7 项真进程内推理、4 项误标 `production_ready`（`face_flame_fit`/`face_parsing`/`face_delight_iclight`/`face_morph_edit`）、10 项 `experimental_worker_only` 仓内零 worker 脚本（含 `trellis2`/`couture_synth`/`diffusion_renderer`）、15 项 `synthetic_harness`；异步 `_run_async_job` 漏 `is_mock` 阻断；`/api/v1/morph/run` 绕过 `vram_manager`/`commercial_only`；`_handle_embedding_route` 漏捕 `VramBusyRetryError`；VRAM 卸载估算与 `del pipe` 失步。
- **`GAP-97-21` [P1] — `refine/` 断链与零 `Tier-G` 落盘基线**：`refine/pipeline.py:503-532` 调不存在 `"sdxl"` 且期望 `"flux"` 不产出的 `refined_patch`；13 份入库基线中 `0/13` 为 `Tier-G`。
- **`GAP-97-22` [P0] — `mypy --strict` 159 项报错（103 项真实错误，含运行期 Bug）**：`morph/perception.py:558-570` 向 `RevolveCalibrationResult` 传 6 个不存在关键字参数且被 `except Exception: pass` 吞错致原生 C++ 加速 100% 失效；`morph/_mcp_live_route_step.py:606` 误调不存在 `write_png_rgb`；`_feature_builder_prefs.py`（28 错）、`face_morph_edit.py`（12 错）、`neural_models.py`（12 错）、`clip_embedding.py`（8 错）、`_adapters/base.py:185` 等。
- **`GAP-97-23` [P1] — 异常吞噬、库内 `print()`、裸 `assert` 与 CLI 契约缺口**：`python/` 含 193+ 宽泛 `except Exception`（含 24 静默 `pass`、15 静默 `return None`）、88 非 CLI `print()`、150+ 裸 `assert`；`pyproject.toml:184` 对全量 `python/synapse/*` 全局关闭 `S310`；`cli/_generate.py:171`、`morph/schemas.py:46-51`（退出码 `20`/`50` 冲突）、`cli/common.py:161-176`（掩盖 Bug 为退出码 `10`）、`scripts/run_{blueprint,wgp_roundtrip,wgp_calib}_*.py` 存在 `--json` / 退出码偏差。

---

## 4. 技术债务与模块内聚审查 (`Technical Debt & Monoliths`)

- **`GAP-97-24` [P1] — 57 个 >800 LOC Python 巨石 + 27 个 >300 LOC 脚本巨石 + 105+ 超大函数**：55 个棘轮遗留巨石（57,294 LOC）零消减 + `foundary_client.py`（1,287）+ 新增 `wgp_geo/operators.py`（996）与 `wgp_geo/inverse_decomposer.py`（841）；`scripts/` 27 个巨石占 78.9%；最大单函数 `morph/_mcp_live_route_step.py:63-791`（729 LOC）。
- **`GAP-97-25` [P1] — 9 组 45 文件（18,841 LOC）机械拆分债**：`dervgen_serving/_parity/part_{1..4}`、`pipeline/_verification/part_{1..4}`、`mocap/_gdrive/part_{1..4}`、`bench/_staging/part_{1..4}`、`bench/_motion_runner/part_{1..2}`、`morph/_benchmarks_*`（`_runner_5`/`_runner_6`）、`morph/_controller_*`（`_core_4`）、`pipeline/_v2a_*`、`training/_feature_*`（28 项 mypy 报错），每组逐字复制同一 docstring 并迫使 `pyproject.toml:187-193` 豁免 7 处 `S310/S603/T201`；另有 44 个纯 re-export 门面文件。
- **`GAP-97-26` [P1] — 废弃垫片自引与死模块**：15 个 `synapse.recon.*` → `synapse.mocap.*` 垫片中 12 个仍被内部生产代码/脚本/`wire_guard` 引用（持续触发 `DeprecationWarning`）；`vg_bridge.py`/`render_core/backend.py`/`_png_stdlib.py`/`_license_guard.py` 尚未清退；8 个模块（2,438 LOC）生产调用方为 `0`。

---

## 5. 文档质量与一致性审查 (`Documentation Quality & Drift`)

全仓 **131 篇 Markdown 文档总计 32,300+ LOC / 3.39 MB**（`docs/` 109 篇 / 3.11 MB）。

- **`GAP-97-27` [P0] — 生态 `audit_doc_alignment.py` 实测失败**：`docs/index.md` 仍存 **6 处状态漂移**（行 67, 92, 93, 94, 95, 98），另 `archive/plans/` 有 4 篇已归档计划在 frontmatter 与索引中双双滞留 `status: active`；此外因全部 RFC/Design/Plan 平铺在 `docs/` 而未按 `R-GOV-05` 放入 `rfcs/`/`designs/`/`docs/tasks/`，在 `all-overview` `PLAN-0211`（`50456f4b`）新增 `NEG-211-01` 门禁后触发 `ALIGNMENT_EMPTY_ROOT`。
- **`GAP-97-28` [P0] — `docs/WIRE_CONTRACTS.md` 存在 3 处致命契约错误**：4/9 错误 `ExitCode` 常量名（`SUCCESS`/`INVALID_ARGUMENT`/`ASSET_NOT_FOUND`/`QUALITY_GATE_FAILED` 均不存在）；`WorldNormal` 默认填充三方矛盾（代码 `[0,0,1]` vs `WIRE_CONTRACTS` `[0,1,0]` vs `io_spec` `[0,0,0]`）；仍写 9 份 Schema 与 `StyleProfile v2.0.0`（`ambient_ratio=0.3`）。
- **`GAP-97-29` [P0] — `R-GOV-05` `rfc_status` 三处漂移与虚标（7/13 篇 `SYN-RFC` 不合规）**：`SYN-RFC-0077` 仍标 `Draft`（索引标 `Implemented & Hardened`）；`SYN-RFC-0073` YAML 虚标 `Implemented` 而正文写 `Partial`；`SYN-RFC-0076` 用非标准 `Pilot Sealed`；`0060/61/62/72/74` 头身不一致。
- **`GAP-97-30` [P0] — 顶层活文档计数错位与 `CHANGELOG.md` 断档**：`README.md:83,95` 仍写 **31** Stages、`ARCHITECTURE.md:297` 仍写 **32** Stages（均漏 `blueprint_grow_part`/`blueprint_assemble`/`wgp_geo_compile`/`wgp_geo_decompose`，实际 `@register_stage` 共 **36**：35 独立处理器 + 1 别名）；Serving 写 `40`（实为 **41**）；Schema 写 `9`（实为 **10**）；测试数混用 `2,593`/`2,422+`/`961`（实为 **297 文件 / 3,100+ 项**）；`CHANGELOG.md` `[Unreleased]` 漏掉 `#524–#550` 全部 27 个 PR，对比链接停在 `v4.1.0` 且 `L122` 含失效 `docs/audits/` 路径。
- **`GAP-97-48` [P1 · 新增 `#547–#549`] — `SYN-RFC-0078` 交付手册大面积不可运行示例与口径失实**：
  - `docs/SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md` 存在 **8+ 处复制即报错的错误**：`L82-84` `compile -o outputs/wc02_mug.glb`（`-o` 实际是目录）；`L87-88` `snap-contour` 漏 `--mask`；`L91-92`（及 `benchmarks/wgp_roundtrip_bench/README.md:46-48`）`decompose --image ... --rounds 3` 使用不存在参数（实为 `--views-dir`/`--max-rounds`）；`L133-140` `POST /v1/blueprint/wgp-compile` 4 个 JSON 键全错；`L152-165` `.wgp` DSL 速查语法为 100% 虚构（被解析器拒绝）；`L43` 误称 Synapse 调用 `@wgp`；`L110` 误称 5 视角看板（实为 4 图）；`L183-187`（及 `PLAN-WGP-CALIB-VERIFICATION-SUITE.md:21-24`、`benchmarks/wgp_calib_v1/README.md:39-41`）虚报 Oracle 1/3/4 校验项、错写 Oracle 2 阈值（`0.8 mm/1.5%` vs 代码 `1.2 mm/2.0%`）并隐瞒 `24/24 F1=1.0` 实为 `staged_gt_count=0` 自对比；
  - `SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md:20,25` 缺 `created_date` 且标 `forgekit` 为 `Layer 3`（与 `SYN-RFC-0078` 手册 `Layer 2.5` 矛盾）。
- **`GAP-97-31` [P1] — `docs/` 根目录滞留 11 篇已退役/已完成/点状文档（2,200+ LOC / 276 KB）**：含已删除 `tools/data-inspector` 的 `DESIGN_DATA_INSPECTOR.md`（676L，标 `active`）、4 篇历史 PR 评审（`REVIEW-PR414/415/416/469.md`，116.5 KB）、v7.2 审计（`AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md`）、已封板 `PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md` 与 `PLAN-WGP-CALIB-VERIFICATION-SUITE.md`、停滞 Phase-0 的 `PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md`、M0 期 `DESIGN_SYSTEM_ENHANCEMENT.md` 及废弃桩 `docs/ARCHITECTURE.md`。
- **`GAP-97-32` [P1] — 危险 Colab 文档与已退役 API**：`workenv/google-colab/README.md:20` 指导在 Colab 编译已删除的 `tools/data-inspector/native`，`L120-121` 引用不存在的 `webdataset`/`scikit-image`；`io_spec.md` 漏 E6/E7 且与实跑 E5 矛盾；2 份 Skill 仍教学已退役 `caelum.camera.fgpp_exporter`。
- **`GAP-97-33` [P2] — OKF 元数据/命名/个人路径**：93%+ 文档违背 `kebab-case`，11 篇非 `snake_case` 标签，`RETIREMENT-DATA-INSPECTOR.md` 非法小写 `type: decision`，`plans-and-audits-index.md:23` 断锚，残留个人路径 `yanglei` 与 `h:/dervgen/...`，3 个 benchmark 目录缺 `README.md`。

---

## 6. 全仓冗余信息全景清单 (`Cross-Repository Redundancy Inventory`)

| 类别 | ID | 严重度 | 量化规模与精确位置（含 `#547–#550` 增量） | 收敛目标 |
| :--- | :---: | :---: | :--- | :--- |
| **I/O 编解码重复** | **`GAP-97-34`** | **P1** | **9 套**手写 GLB · **9 套**手写 OBJ（`#549` 新增损坏负索引的 `wgp_roundtrip_catalog.py:185-206`）· **7 套**手写 PNG · **26 处**裸 SHA-256 + 9 别名 · 重复线框加载（`cli/_recon_wgp_geo.py:386-416`） | 全面收口至 `synapse.io.{glb,obj,png,hashing}` 与单一图像加载器 |
| **CPU 软光栅重复** | **`GAP-97-35`** | **P1** | **13 套**独立三角投影/重心插值/Z-Buffer 循环（~1,100 LOC，`#547` 新增 `bench/wgp_calib_report.py:65-141`） | 收口至 `render_core.rasterizer` 统一原语 |
| **HTML/MD 报告重复** | **`GAP-97-36`** | **P1** | **13 文件 / 16+ 套**手拼 `<!DOCTYPE html>` 与 Markdown 模板（~5,200+ LOC，`#547/#549` 新增 `wgp_calib_report.py` 与 `wgp_roundtrip_catalog.py` 报告器） | 抽取共享 `synapse.viewer.report_kit` |
| **HTTP/VLM/几何重复** | **`GAP-97-37`** | **P1/P2** | **23 生产模块**手写 HTTP/SDK 引导（`#550` `vlm_backend.py:127-146` 重复 `adapters/cloud.py` `google-genai` 引导且仅认 `GEMINI_API_KEY`）；**9** `compute_normals`、**6** Chamfer、**18** 基础体素、**2** `QuadLoft`、**2** 轮廓追踪、**3** Revolve | 抽取 `synapse.bridge.http_json` 与统一 `google-genai` 凭证层；几何算子收口至 `render_core`/`aether_bridge` |
| **脚本与 Benchmark 膨胀** | **`GAP-97-38`** | **P1** | `justfile` **48 配方中 42 条为评测配方**（`#547` 新增 `wgp-calib-verify` 与 `scripts/run_wgp_calib_suite.py`）；`scripts/` 20.6k LOC（27 巨石占 78.9%）；4 套并行 CLI 派发面 | 业务逻辑下沉至 `python/synapse/`，统一至 `synapse bench <domain>` |
| **数据/清单/环境冗余** | **`GAP-97-39`** | **P2** | 字节完全一致重复 `gt_asset_catalog.json == manifest_v1.json`（34.8 KB）及 5 份重复 OmniMorph GLB；13,760 LOC 过时 `ef88dd5` mock 转储（占 `data/` 73.4%）；3 份重叠资产清单；3 份过时 `workenv/google-colab/*.sh` | 去重删除、清空过时 mock 转储、指向 `all-overview` 纯 Python 引导 |
| **测试套件膨胀与重复** | **`GAP-97-40`** | **P2** | 298 文件 / 102.9k LOC 中 **74+ 文件按里程碑/PR/RFC 命名**；零共享工厂（`_make_camera` 9x、`_try_resolve_real_gnm` 5x 等）；23 组重名测试 | 建 `tests/_helpers/` 并按业务域归并瘦身 |
| **文档巨石与多份拷贝** | **`GAP-97-41`** | **P1/P2** | `IMPLEMENTATION_PLAN.md` **184 KB**（57.8% 重复 `M1–M91` + ~370 断锚）；11 篇根部滞留文档（276 KB）；规范表重复 8–18x；3 份重复 ReconBench/FaceTexBench SOP | 瘦身 `IMPLEMENTATION_PLAN.md` 至 `<15 KB`，归档滞留文档 |
| **Agent Skills 分叉失衡** | **`GAP-97-42`** | **P1/P2** | `google-colab-environment/SKILL.md` 为 **39.5 KB 过时分叉**；缺 `dervgen_serving`、`blueprint/wgp_geo`、`mocap/hymotion`、`morph` 专属 Skill | 改 `<3 KB` 薄指针并补齐核心子域 Skill |

---

## 7. 全量缺陷台账总表与改进计划映射 (`GAP-97-01 .. GAP-97-48`)

| 批次 / 目标 | 覆盖缺陷 ID | 严重度分布 | 对应实施 PR 范围 |
| :--- | :--- | :---: | :--- |
| **M97（Wave 1）：P0 门禁恢复、安全止血、反作弊、类型清零与 RFC77/78 加固** | `GAP-97-01`, `02`, `03`, `11`–`19`, `22`, `23`, `43`, `44`, `46` | **13 P0 + 6 P1** | `PR-M97-01` .. `PR-M97-07` |
| **M98（Wave 2）：跨仓契约合龙（`aether`/`wgp`/`forgekit`/`asset-forge`）、破循环与构建卫生** | `GAP-97-04`, `05`, `06`, `07`, `08`, `09`, `10`, `45`, `47` | **4 P0 + 5 P1** | `PR-M98-01` .. `PR-M98-05` |
| **M99（Wave 3）：机械拆分清偿与代码/脚本/数据/测试全量去冗余** | `GAP-97-24`, `25`, `26`, `34`–`40` | **7 P1 + 3 P2** | `PR-M99-01` .. `PR-M99-05` |
| **M100（Wave 4）：SSOT 纠偏、交付手册修复、文档对齐门禁、知识瘦身与 Skills** | `GAP-97-27`–`33`, `41`, `42`, `48` | **4 P0 + 5 P1 + 1 P2** | `PR-M100-01` .. `PR-M100-04` |
| **M101（Wave 5）：缺失 Worker 补齐、真实 `Tier-G` 基线与 `v8.1.0` L3 封板** | `GAP-97-20`, `21` | **2 P1** | `PR-M101-01` .. `PR-M101-03` |

> 完整波次排期、逐 PR 改动清单、负向测试（`NEG-M97-01 .. NEG-M101-03`）与验收命令见：[PLAN-M97-M101: Synapse v8.1 止血、跨仓合龙、去冗余与文档瘦身实施计划](../plans/plan-m97-m101-synapse-v8-1-consolidation-and-hygiene.md)。

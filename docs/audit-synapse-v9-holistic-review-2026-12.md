---
type: Audit
title: "Synapse v9.0.2 封板后架构、组件、工程质量、文档与测试全维度深度审查报告 (2026-12)"
description: "基于 HEAD 8a8c7f8 (v9.0.2 + PR #635–#659 / PLAN-0260..0280，全仓 1,004 个 Python 文件 / 397.8k Python LOC 与 158 篇 Markdown 实盘核验) 对 synapse 架构边界、组件内聚与接线、工程质量与安全门禁、文档与生命周期治理、测试覆盖与评测诚信的系统性审计报告，输出 36 项 P0/P1/P2 缺陷台账 (GAP-104-01..36)。"
tags: [synapse, audit, architecture, components, engineering_quality, documentation, testing, security, v9]
status: active
created_date: "2026-12-19"
last_revised: "2026-12-19"
author: "Agent (gemini4-carbon)"
stale_after: "2027-06-19T00:00:00Z"
related_repos: [synapse, aether, wgp, fulgur, caelum-core, forgekit, grand-studio, foundary, render-farm, asset-vault, rules_dervgen_env, all-overview]
---
# Synapse `v9.0.2` 全维度深度审查报告（架构 · 组件 · 工程质量 · 文档 · 测试）

- **审查基线**: `synapse` @ `origin/main`（`8a8c7f8`，`PR #659`，`synapse==9.0.2`，`dervgen-serving==1.1.2`）
- **增量演进窗口**: 继 [`v8.1.0` 整顿归档](archive/audits/audit-synapse-v8-post-landing-review-2026-12.md)、`M102–M103` 去重清退及 [`PLAN-0239` (`v9.0.0–v9.0.2`)](plan-synapse-ai-3d-asset-core-rearchitecture.md) 合入之后，主干又密集并入 **`PR #635–#659`**（涵盖 `PLAN-0260` `fulgur` IK 重定向与 FMDB v3、`PLAN-0264/0268` 退役工坊 Python 资产脚本迁入、`PLAN-0265` `WGP-Geo` 校验器与 `synapse.reverse` 全书/剧本/美术逆向迁入、`PLAN-0266` `synapse.terrain` 地形生成、`PLAN-0269` `grand-studio` 命名迁移、`PLAN-0271` Python Native-Only 边界测试、`PLAN-0274` `GatewayNB3Provider` 与 RFC 0155 `synapsecontract v1` 路由、`PLAN-0280` `/v1/reverse/extract` 作业表与 URI 校验）。
- **实盘审查规模**:
  - **Python 资产（`1,004` 文件 / `397,773` LOC）**：`python/synapse/`（`528` `.py` / `233,939` LOC，覆盖 24 个注册子包）、`python/dervgen_serving/`（`43` `.py` / `18,242` LOC，46 项标准服务 + 13 条编外 HTTP 路由）、`tools/`（`14` `.py` / `6,247` LOC + JSON 清单）、`scripts/`（`65` `.py` / `20,672` LOC）、`tests/`（`354` `.py` / `118,673` LOC / `3,195` 个 `test_*` 用例）。
  - **契约、基准与知识文档**：`8` 份 `schemas/*.schema.json`、`14` 个 `benchmarks/*` 套件、`56` 条 `justfile` 配方、`64` 份 `data/` & `benchmarks/` JSON 清单、`158` 篇 `.md` 文档（含 `12` 份 `.agents/skills/*/SKILL.md`、`59` 篇活跃 `docs/*.md` 与 `65` 篇归档 `docs/archive/**/*.md`）。
- **配套系统性改造计划**: [`PLAN-M104-M108`：Synapse `v9.1` 门禁止血、无状态侧车收口、组件合龙与文档测试治理实施计划（5 Waves · 22 原子 PR）](plan-m104-m108-synapse-v9-1-consolidation-and-closure.md)

---

## 1. 执行摘要与五维健康度总评

### 1.1 核心诊断结论

`PLAN-0239` 确立了 `synapse` 作为 **Layer 2.5 AI 原生 3D 资产构建流水线算法核** 的清晰战略边界，且 `import_dag_guard`、`wire_guard` 与 `11/11` 跨仓契约校验保持绿灯。但在 `v9.0.2` 之后 `PR #642–#659` 的多计划并发迁入过程中，由于**停用 GitHub CI 后未严格执行本地/`ubuntu24` `R-GIT-03` 全门禁自检**，主干出现了显著的**静态门禁失守、侧车无状态红线回退、新迁入模块“有代码无接线/无单测”以及权威文档严重滞后**：

1. **主干 Tier-1 门禁当前处于破裂态**：`architecture_hygiene_guard.py --check`（**13 项违规，Exit 10**）、`ruff check`（**`I001` 违规**）、`just py-typecheck`（**13 文件 45 项 `mypy --strict` 错误**，外加漏检 `scripts/` 的 **8 文件 21 项错误**）与 `scripts/check_doc_links.py`（**2 处断链，Exit 1**）在 `HEAD = 8a8c7f8` 上全部红灯。
2. **`dervgen_serving` 无状态侧车边界被重新击穿（`NG-1` / `R-GO-01` / `R-GOV-03`）**：新合入的 `synapse_contract.py` 与 `/v1/reverse/extract` 在侧车进程内重建了 512 槽与 1,024 槽内存作业表，且 `POST /v1/synapse/jobs` 与无内联文本的 `POST /v1/reverse/extract` **仅登记状态却无任何执行器消费（永久滞留 `queued` / `accepted` 的假绿空桩）**；同时 `synapse_contract.py` 存在任意绝对路径读写沙箱逃逸，单卡 GPU 锁与 `VRAMBudgetManager` 存在加锁顺序倒置与 CLIP/DINOv2 双倍显存驻留隐患。
3. **新迁入组件孤岛化与原生核静默回退**：`synapse.terrain`、`synapse.reverse`、`SceneLayerNb3Bridge` 均未完整接入统一 `synapse` CLI / `JobBundleWorker` Stage / `schemas/`；核心 4 主线门面 `hybrid_3d_pipelines.py` 硬编码测试级 `backend="python"`、丢弃零滑步 IK 求解出的膝关节坐标；`WGP-Geo` 旋转/挤出/倒角在 `strict_native=True` 下仍存在静默回退纯 Python 网格的漏检分支；`tools/avatar_assets/research_assets.py` 因 `REPO_ROOT` 层级算错导致 `check_git_isolation()` 恒返空列表假绿。
4. **文档、生命周期与测试诚信脱节**：11.6k LOC 的新子系统与 7 条新 HTTP 路由在 [ARCHITECTURE.md](../ARCHITECTURE.md)、[README.md](../README.md)、[WIRE_CONTRACTS.md](WIRE_CONTRACTS.md) 与 Skills 中完全缺席；`PLAN-0239` 已合入发版 `v9.0.2` 却仍标 `status: draft`；`test_wire_contracts_doc_sync.py` 硬编码强迫未收口 RFC 标 `Implemented`；`test_omnimorph_live_e2e.py` 中 8 个永久 `skip` 测试掩盖了请求已删除 `/api/v1/morph/*` 路由的死代码；`10,978` LOC 的 `synapse.reverse` 无专属单测文件；全仓 `14` 份受检基线中 `Tier-G` 仍为 `0/14`（整体处于 `L2` `Tier-C` 态）。

### 1.2 `origin/main` (`8a8c7f8`) 门禁实测总表

| 门禁 / 检查项 | 退出码 | 实测输出摘要与根因 |
| :--- | :---: | :--- |
| `PYTHONPATH=python python3 tools/architecture_hygiene_guard.py --check` | **`10` (FAIL)** | **13 项违规**：`SEC-URLOPEN` (`nano_banana3.py:542`)、`SEC-ZLIB-UNBOUNDED` (`reverse/ingest_art.py:63`)、2× `IO-RAW-CODEC` (`ingest_art.py:31,130`)、9× `ENTROPY-LOC-PY` 超限（含 `server.py` 1,404L 与 `reverse/*` 4 个 >1,100L 巨石）；且漏扫 `tools/`。 |
| `uv run --offline --no-sync ruff check python/ tests/ scripts/ tools/` | **`1` (FAIL)** | `python/synapse/recon/wgp_geo/schema.py:9` 存在 `I001` 导入未排序（`PR #659` 引入）。 |
| `uv run --extra dev mypy --strict python/synapse python/dervgen_serving tools/` | **`1` (FAIL)** | **13 文件 45 项类型错误**（集中在 `tools/forge_assets/*`、`synapse/reverse/*`、`wgp_geo/geo_verifier.py`、`terrain/generator.py`、`mocap/fmdb_exporter.py`、`bridge/fulgur_anim_bridge.py`）。 |
| `uv run --extra dev mypy --strict scripts/` *(被 `just py-typecheck` 遗漏)* | **`1` (FAIL)** | **8 文件 21 项错误**，暴露 `scripts/workers/trellis2_worker.py:71` 导入不存在模块 `dervgen_serving.protocol` 与 `verify_v8_vertical_slices.py:98` 传入废弃字面量 `'flame_uv'`。 |
| `python3 scripts/check_doc_links.py` *(未接入 `just py-lint`)* | **`1` (FAIL)** | **2 处断链**：`docs/archive/plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md:91,126` 指向已删除的 `morph_http.py`。 |
| `PYTHONPATH=python python3 tools/import_dag_guard.py --check` | `0` (有盲区) | 5-Tier 包级与文件级 Tarjan SCC 0 循环，但 `Topic 04/08` 防火墙仅检查 `hybrid_3d_pipelines.py` 单文件，`synapse.io` 错置 Tier-1。 |
| `PYTHONPATH=python python3 tools/wire_guard.py --check` | `0` (有盲区) | 17 节历史契约全绿，但未覆盖 RFC 0155 `synapsecontract v1`、`/v1/reverse/*`、`terrain` `.flst` 线格式及新增模块 Schema。 |
| `PYTHONPATH=python python3 scripts/verify_cross_repo_contracts.py --json` | `0` (PASS) | `11/11` 项跨仓基础契约（含 46/46 `foundary` 服务双向对齐）通过。 |
| `python3 -m unittest tests/test_python_native_boundary.py` / `sync_ruff_ssot.py` | `0` (PASS) | 零禁用纯 Python 渲染/物理替代包，Ruff 规则集与 `rules_dervgen_env` SSOT 对齐。 |

### 1.3 五维健康度评分矩阵

| 审计维度 | 评分 (`0–100`) | P0 数 | P1 数 | P2 数 | 关键诊断摘要 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 架构与跨仓边界** | **64 / 100** | 3 | 4 | 0 | 5-Tier DAG 无环且 46 服务与 `foundary` 锁步，但 `dervgen_serving` 重现内存伪队列/编外路由/路径沙箱逃逸，`Topic 04/08` 与 `video_legacy` 隔离流于表面。 |
| **2. 组件内聚与原生接线** | **61 / 100** | 0 | 6 | 1 | `terrain`/`reverse`/`NB3` 半接线或孤岛化，`hybrid_3d_pipelines` 硬编码 `backend="python"` 并丢弃 IK 膝关节，`WGP-Geo` `strict_native` 存在漏检，57 个 >800L 巨石并存。 |
| **3. 工程质量与安全门禁** | **55 / 100** | 3 | 2 | 2 | `hygiene_guard`/`ruff`/`mypy` 主干三红，`trellis2_worker` 存在 `ModuleNotFoundError` 崩溃分支，多处 `urlopen` 值传递/未扫目录绕过 SSRF 守卫及无界 `zlib.decompress`。 |
| **4. 文档与生命周期治理** | **62 / 100** | 2 | 6 | 1 | 归档断链致 `check_doc_links` 失败，`PLAN-0239` 与 7 篇 `SYN-RFC` 状态自相矛盾，`reverse`/`terrain`/`synapse_contract` 零架构文档，多份 Skill 指向已删脚本/路由。 |
| **5. 测试覆盖与评测诚信** | **66 / 100** | 1 | 4 | 2 | `3,195` 用例基数扎实，但永久 `skip` 掩盖已删接口死测试，`11k` LOC `reverse` 缺专属单测，`50/64` 份评测 JSON 逃逸基线守卫，实卡 `Tier-G` 仍停留在 `0/14`（`L2`）。 |
| **综合健康度总评** | **61.6 / 100** | **9** | **22** | **6** | *(注：`GAP-104-01..36` 共 36 项独立问题；其中 `GAP-104-13` 同时影响代码注册表与 `PLAN-0236` 治理，已在台账去重归口为 **9 P0 + 20 P1 + 7 P2 = 36 项**)* |

---

## 2. 维度一：架构与跨仓边界深度审查 (`GAP-104-01 .. GAP-104-07`)

### `[GAP-104-01]` [P0] `dervgen_serving` 重建进程内有状态作业表与永不执行的假绿路由（违背 `NG-1` / `R-GO-01` / `R-GOV-03`）
- **定位**: `python/dervgen_serving/synapse_contract.py:80-102, 373-400` · `python/dervgen_serving/server.py:163-165, 777-813, 933-957, 1005-1149`
- **实证问题**:
  1. **`POST /v1/synapse/jobs` 假绿内存队列**：`synapse_contract.py:373-400` 接收任意非空 `kind`（如 `recon_3d`、`nb3_multiview_recon`、`auto_rig`），写入 512 槽内存 `SynapseContractJobStore` 并返回 HTTP `200`（`state="queued"`, `exit_code=0`），**但全仓无任何后台线程、Worker 或适配器消费该存储**；客户端轮询 `GET /v1/synapse/jobs/{job_id}` 将永远收到 `"queued"` 直至被 LRU 驱逐或容器重启。
  2. **`POST /v1/reverse/extract` 半空桩与 1,024 槽内存表**：`server.py:164, 1005-1149` 在侧车内维护 `_reverse_extract_jobs: OrderedDict`（直接倒退 `PR-239-08` 将队列上收 Go `foundary` 的架构决议）。当请求按生产契约仅传 `vault://` 或 `https://` `corpus_uri`（不传测试用 `inline_corpus_text`）时，服务端**从不拉取语料也从不调用 `synapse.reverse`**，直接返回 `202 Accepted` 且轮询永久滞留 `"accepted"`；即便传入 `inline_corpus_text`（`L1121-1137`），实现也完全忽略 `extraction_route`（`world_distill` / `ingest_script` 等）与 `chapter_range`，仅执行分章计数与题材探测。
  3. **请求线程内同步发送 BFF Webhook**：`_handle_embedding_route`（`server.py:933-957`）在 GPU 推理完成后同步向 `asset-vault` 发起 `post_catalog_embedding_callback` 出站 HTTP 回调，将有状态业务通知耦合进单卡推理容器。
- **改造建议**: 彻底移除 `SynapseContractJobStore` 与 `_reverse_extract_jobs`，异步排队与回调统一归口 Go `foundary` / `forgekit-gateway` / `grand-studio` Go BFF；侧车仅提供同步单次推理或流式 NDJSON 执行，未接通的执行类型必须诚实返回 `ExitCode 50`（HTTP `501`）。

### `[GAP-104-02]` [P0] 13 条编外 HTTP 路由绕过 `--service` 单模型容器隔离与 `close()` 清理
- **定位**: `python/dervgen_serving/server.py:117, 150, 281-285, 777-813, 1184-1199` · `python/dervgen_serving/schemas.py:33-90`
- **实证问题**: `SYNAPSE_CONTRACT_ROUTES`（4 POST + 1 GET）、`/v1/reverse/{extract,jobs/*}`（1 POST + 1 GET）以及 6 条 `/encode-*` / `/v1/{clip,dinov2}/*` 路由均不在 46 项 `SERVING_SERVICES` 注册表内；当 `foundary` 以 `--service trellis2` 启动单模型隔离容器时，`do_POST` / `do_GET` 在检查 `self.adapters` 之前无条件拦截并放行这 13 条路由。此外 `ServingEngine.close()`（`L281-285`）仅清空 `_recent_receipts`，遗漏 `_synapse_contract_jobs`、`_reverse_extract_jobs` 与 `_idempotency`。
- **改造建议**: 将所有业务路由纳入统一服务能力门控（当 `service_filter` 非空且不匹配对应能力域时返回 HTTP `404`/`503`），并在 `close()` 中统一释放全部瞬态字典。

### `[GAP-104-03]` [P0] `synapse_contract.py` 任意主机路径读写逃逸、缺省锁与错误码失配
- **定位**: `python/dervgen_serving/synapse_contract.py:62, 123-124, 179-284, 311-371` · `python/dervgen_serving/server.py:1150-1176`
- **实证问题**:
  1. `_contains_path_traversal`（`L123-124`）仅判断 `".." in value or "\x00" in value`；`_execute_blueprint_{validate,project,assemble}` 直接接收客户端传入的任意绝对路径（如 `/etc/...`、`/var/...`，且 `L192-195` 的 `decontam_lock` 参数连 `".."` 都未检查）或向进程工作目录写出 `./output/blueprint_*`（`L228, 264`），未使用 `_studio/security.py` 的 `_resolve_safe_image_path` 锚定 `cas_dir` / `DERVGEN_SERVING_MEDIA_ROOT` 沙箱及符号链接解析。
  2. `dispatch_synapse_contract_request` 未获取 `engine._gpu_exec_lock` 或 `VRAMBudgetManager` 配额，完全忽略 `engine.commercial_only` 与 `req.commercial_only`（`L62`），并在 `L345-350` 将 `FileNotFoundError` 误映射为 `exit_code=10`（HTTP 400）而非契约规定的 `exit_code=20`（HTTP 404），在 `L355` 返回未定义退出码 `exit_code=1`。
- **改造建议**: 强制所有输入/输出路径经 `cas_dir` / 授信挂载根 `.resolve().is_relative_to(...)` 沙箱校验，禁用相对 CWD 默认写目录，接入 `engine.commercial_only` 与并发执行锁，并严格按 `SynapseError` / `ExitCode`（文件缺失 → `20`）映射 HTTP 状态码。

### `[GAP-104-04]` [P1] 单卡侧车 `VRAMBudgetManager` 与 `_gpu_exec_lock` 加锁顺序倒置及 CLIP/DINOv2 双倍显存驻留
- **定位**: `python/dervgen_serving/server.py:129-133, 203-216, 413-417, 536-548, 560-564` · `python/dervgen_serving/vram_manager.py:476-486, 589-606, 651-656` · `python/dervgen_serving/_adapters/embed_registry.py:238-255, 515-523`
- **实证问题**:
  1. **锁序倒置**：`execute_embedding`、`infer` 与 `_execute_single_shot_job` 均在 `_gpu_exec_lock` **外部**先调 `vram_manager.acquire_model` / `pin_model`。当线程 A 持有大模型（`active_refs=1`）执行 GPU 推理时，并发到达的线程 B 不排队等待 `_gpu_exec_lock`，而是立即进入 `acquire_model` 因无可驱逐空间误抛 HTTP `503 ERR_VRAM_BUSY`；若线程 B 驱逐了另一空闲槽位，则会在线程 A 运行 CUDA 核函数期间并发调用 `torch.cuda.empty_cache()`（`vram_manager.py:482`）。
  2. **双份模型句柄共享单份显存账本**：`ServingEngine.embedding_service`（服务 `/v1/clip/*`、`/v1/dinov2/*`）与 `ClipEmbedAdapter` / `Dinov2EmbedAdapter`（服务 `/v1/clip_embed`、`/v1/dinov2_embed`）各自独立实例化并缓存模型权重，却共用 `"clip_embed"` / `"dinov2_embed"` 预算槽位，导致实际显存占用翻倍。
  3. **`submit_job` 状态失真**：`server.py:536-548` 同步跑完作业后却向客户端返回初始 `state="queued"` 快照，且 `_recent_receipts` 仅保留 16 条（突发 >16 请求即丢失已完成结果）。
- **改造建议**: 将 `with self._gpu_exec_lock:` 置于 `vram_manager.pin_model` / `acquire_model` 最外层实现严格单卡串行化；将 `ServingEngine.embedding_service` 显式注入 `ClipEmbedAdapter` 与 `Dinov2EmbedAdapter` 共享唯一句柄。

### `[GAP-104-05]` [P1] `Topic 04`（生产推理）与 `Topic 08`（离线后训练）物理防火墙过窄且被 `JobBundleWorker` 启动链路击穿
- **定位**: `tools/import_dag_guard.py:484-499, 748-759` · `python/synapse/pipeline/bundle_worker.py:68-74, 185` · `python/synapse/pipeline/stages/__init__.py:50-65` · `python/synapse/pipeline/stages/training.py:21-37` · `python/synapse/pipeline/stages/rsi.py:13` · `python/synapse/pipeline/rsi_quadforge.py:26-31`
- **实证问题**: `import_dag_guard.py:748` 仅检查 `pipeline/hybrid_3d_pipelines.py` 单文件不导入 `{training, rl, rsi}`（且未检查 `dervgen_serving` 中的 `importlib.import_module`）。实际运行期，`JobBundleWorker` 执行任何 `Topic 04` 生产 3D Stage 时都会调用 `_ensure_stage_adapters_loaded()` 导入 `synapse.pipeline.stages`，而 `stages/__init__.py` 在模块顶层无条件导入 `stages/training.py`（顶层拉起 `synapse.training.*`）与 `stages/rsi.py`（顶层拉起 `synapse.rsi.*`），使生产无训练依赖镜像无法与 `Topic 08` 真正解耦。
- **改造建议**: 将 `pipeline/stages` 拆分为默认加载的 `Topic 04` 生产 Stage 表与按需惰性注册的 `Topic 08`（`training`/`rl`/`rsi`）及 `video_legacy` Stage 表，并将 `import_dag_guard.py` 的 `Topic 04/08` 防火墙扩展至全部生产推理模块与 `dervgen_serving` 动态导入。

### `[GAP-104-06]` [P1] `video_legacy` 隔离仅停留在薄重导出层，导入 3D NB3 桥接即急切拉起整套历史视频栈
- **定位**: `python/synapse/video_legacy/__init__.py:32-99` · `python/synapse/adapters/__init__.py:12-111` · `python/synapse/cli/_refine.py:20-61` · `python/synapse/recon/loop/closed_loop_runner.py:43-44` · `python/synapse/recon/loop/forward_guide.py:311, 330`
- **实证问题**: `video_legacy` 仅是 129 行薄包装，原 `adapters`、`composite`、`refine` 仍暴露在根 `synapse.__all__`；`python/synapse/adapters/__init__.py` 顶层急切导入 `wan`、`vace`、`cloud`、`scheduler`、`wan_diffusers`、`lora` 等 9 个重型视频模块，导致 3D 场景调用 `from synapse.adapters.scene_layer_nb3_bridge import SceneLayerNb3Bridge` 时被迫加载全套历史视频代码；`SYNAPSE_DISABLE_VIDEO_LEGACY=1` 仅在 `bundle_worker.py:237` 生效，`synapse refine`、`synapse bench video` 与 `recon.loop` 完全绕过；仓内还残留仅含 `__pycache__` 的空目录 `python/synapse/generators/`。
- **改造建议**: 将 `SceneLayerNb3Bridge` / `NanoBanana3Adapter` 抽离至独立 3D 云桥接模块（或将 `adapters/__init__.py` 改为 PEP 562 惰性 `__getattr__`），在 CLI 入口统一挂载 `assert_video_legacy_enabled()`，清理孤儿空目录 `python/synapse/generators/`。

### `[GAP-104-07]` [P1] 跨服务 BFF 编排 `video_to_asset` 滞留未迁，且 Tier-2 `reverse/llm_backend.py` 绕过 L1 AI Egress 与禁用本地子进程边界
- **定位**: `python/synapse/pipeline/video_to_asset.py:1-123` · `python/synapse/pipeline/_v2a_*.py` · `python/synapse/reverse/llm_backend.py:317-630`
- **实证问题**: `PLAN-0239` 明确要求外迁至 Go `render-farm` 的跨服务 HTTP 编排器 `video_to_asset.py` 仍在 `synapse.pipeline` 中活跃；新迁入的 Tier-2 模块 `reverse/llm_backend.py` 不仅直接向公网 `api.openai.com` / `api.deepseek.com` / `generativelanguage.googleapis.com` 发起裸 HTTP 请求（绕过 `Foundary` L1 AI Egress 统一审计网关），还包含 `AgentCliBackend`（`L493-630`）在算法 SDK 内直接通过 `subprocess` 拉起宿主机 `claude` / `codex` CLI 二进制。
- **改造建议**: 将 `reverse/llm_backend.py` 统一收敛至 `Foundary` L1 AI Egress 传输层（复用 `bridge/http_security.py` `safe_urlopen`），从 Tier-2 SDK 移除 `AgentCliBackend` 宿主机 CLI 子进程调用（移至开发脚本或测试工装），并按 `PLAN-0239` 封存或下线跨服务 HTTP 编排分支。

---

## 3. 维度二：组件内聚、原生桥接与接线完整性审查 (`GAP-104-08 .. GAP-104-14`)

### `[GAP-104-08]` [P1] 新合入模块（`terrain`、`reverse`、`SceneLayerNb3Bridge`）违背“防静默失败四问”之接线问
- **定位**: `python/synapse/terrain/generator.py:1-585` · `python/synapse/reverse/__init__.py:1-181` · `python/synapse/reverse/fullbook.py:48` · `python/synapse/adapters/scene_layer_nb3_bridge.py:1-756` · `python/synapse/cli/_app.py` · `python/synapse/pipeline/stages/__init__.py`
- **实证问题**:
  - **`synapse.terrain`（100% 孤岛 + 命名失真）**：除 `synapse/__init__.py` 与单测外全仓 **0 引用**——无 CLI、无 `JobBundleWorker` Stage、无 `schemas/` JSON Schema、无 Serving 路由；文档声称 `"AI & procedural terrain generator"`，实则 `generator.py:85-134` 仅对 4 个英文单词做子串匹配后跑 5 阶 `sin*cos` FBM 与纯 Python 网格侵蚀，既无 AI 模型也未绑定下层 C++ 核。
  - **`synapse.reverse`（半接线）**：`10,978` LOC 未注册进 `synapse` CLI（私设 `python3 -m synapse.reverse.fullbook` 独立入口，不支持统一 `--json` 错误信封、`agent_fix_hint` 与 `ExitCode 0..62`），无 `JobBundleWorker` Stage，无根 `schemas/`，且 Serving 端 `/v1/reverse/extract` 无法实际拉取 `corpus_uri` 执行。
  - **`SceneLayerNb3Bridge` & `GatewayNB3Provider`（仅库级存在）**：无 `synapse` CLI 子命令、无 `JobBundleWorker` Stage、未接入 `hybrid_3d_pipelines.py`，在 `synapse_contract.py` 中亦无真实执行器挂载。
- **改造建议**: 补齐三者的 `synapse` CLI 子命令、`@register_stage` 无状态 Worker 阶段与 JSON Schema（并将 `terrain` 诚实定名为确定性程序化地形基线或接入真实高度场生成权重 + `@aether//geo` 网格核）。

### `[GAP-104-09]` [P1] 标准 4 主线 `hybrid_3d_pipelines.py` 硬编码测试级 `backend="python"`、丢弃 IK 膝关节解并弱化 `Best-of-N`
- **定位**: `python/synapse/pipeline/hybrid_3d_pipelines.py:223, 327-340, 420-446, 470-498` · `python/synapse/inspect/geometry_gate.py:7-9, 70-71`
- **实证问题**:
  1. `geometry_gate.py:7-9` 明文规定 `backend="python"` 仅供单测 Oracle 对拍、**严禁用于生产路径**，但 `hybrid_3d_pipelines.py` 在 Pipeline D1（`L223`）与 Pipeline A（`L328`）均硬编码 `backend="python"`；且当 `native_generate_lod_chain` / `native_convex_decompose` 返回 `None` 时静默产出 `lod_levels=0, convex_hull_count=0`（`L331-340`）。
  2. Pipeline B（`L421-426`）调用 `@aether//animation` `native_solve_zero_slip_foot_ik` 后仅将 `sl["ankles"]` 写回关节张量，**直接丢弃求解出的 `sl["knees"]`**，导致踝关节锁地后大小腿骨骼长度被拉断失真；当原生扩展不可用时（`L439-445`）又静默退化为仅截断 `Y >= ground_y_m`、零水平防滑的 `"python_ground_clamp_fallback"`。
  3. Pipeline C+D1（`L475, 485, 489, 496`）硬编码 `prefer_native_worker=False`、`strict_real_pbr=False, require_tier0_winner=False`，仅用 `0.85 * wgp_ok + 0.15 * min(1.0, len(comp.parts)/4.0)` 打分，未接 `fulgur` PBR 渲染与 `VisualJevCritic`。
- **改造建议**: 生产默认切为 `backend="native"` / `prefer_native_worker=True`（无原生核 Fail-Closed 退 `ExitCode 30`，仅显式 `allow_python_oracle=True` 允许回退），完整写回 `(hip_i, knee_i, ankle_i)` 关节链，并在 Pipeline C+D1 接入真实多视角 PBR + `VisualJevCritic` 评分。

### `[GAP-104-10]` [P1] `WGP-Geo`、`texture_extractor` 与 `mocap` 原生 Fail-Closed 门禁漏检及隐藏全局状态
- **定位**: `python/synapse/recon/wgp_geo/operators.py:256-280, 389-420` · `python/synapse/recon/wgp_geo/_operators_modifiers.py:258-278` · `python/synapse/recon/wgp_geo/wgp_bridge.py:51, 73-79` · `python/synapse/recon/loop/texture_extractor.py:116-140, 255-295` · `python/synapse/mocap/kinematics.py:188, 329, 998` · `python/synapse/mocap/human_motion_fusion.py:44-51, 756-764`
- **实证问题**:
  - `WGP-Geo` 虽在 `eval_boolean_op`（`operators.py:538-540`）实现了 `elif strict_native: raise BackendUnavailableError`，但在 **`eval_revolve_op`（`L256-280`）、`eval_extrude_op`（`L389-420`）与 `bevel`（`_operators_modifiers.py:258-278`）中遗漏了 `elif strict_native:` 分支**，导致 `strict_native=True` 时仍静默回退纯 Python 网格生成；`wgp_bridge.py` 默认 `strict_wgp=False`。
  - `recon/loop/texture_extractor.py` 无 `strict_native` 参数，缺失 `aether_geo` 时静默退化为纯 Python UV Splatting 与 Gram-Schmidt 近似切线；`mocap/kinematics.py` 与 `rl/reward_model.py:105-108` 仍默认 `backend="auto"`。
  - `mocap/human_motion_fusion.py:44-51` 定义模块级可变全局回调 `_GNM_HEAD_EXPORTER`，靠导入 `synapse.recon._human_glb_io` 时的隐式副作用注册，违背 `AGENTS.md §3.2`“零隐藏全局状态”规范。
- **改造建议**: 为 `eval_revolve_op`、`eval_extrude_op`、`bevel` 与 `texture_extractor.py` 补齐 `strict_native=True` Fail-Closed `ExitCode 30` 分支，将 `wgp_bridge` 默认切为 `strict_wgp=True`，并以显式依赖注入替代 `_GNM_HEAD_EXPORTER` 全局钩子。

### `[GAP-104-11]` [P1] `tools/{avatar_assets,forge_assets}` `check_git_isolation()` 恒空假绿、硬编码跨仓写路径与重复网格清洗
- **定位**: `tools/avatar_assets/research_assets.py:30, 76-96, 292` · `tools/avatar_assets/sync_wgp_stages_from_showcase.py:72` · `tools/forge_assets/build_filmstudio_assets.py:16-185, 340-343` · `tools/forge_assets/ai_mesh_ingest.py:21-197`
- **实证问题**:
  1. `research_assets.py:30` 将 `REPO_ROOT = Path(__file__).resolve().parent` 指向子目录 `tools/avatar_assets/`，导致 `check_git_isolation()` 中 `if not (repo_root / ".git").exists(): return []`（`L78-79`）**恒成立并永远返回空错误列表 `[]`**，彻底丧失 `R-GOV-04` 受限资产入库拦截能力；`sync_wgp_stages_from_showcase.py:72` 忽略函数入参 `wgp_dir`。
  2. `build_filmstudio_assets.py:340-343` 硬编码 `/Volumes/work/dervgen/integration-test/...` 与 `/Volumes/work/dervgen/grand-studio/...` 绝对路径直接跨仓写文件（在 `ubuntu24` `/root/work/...` 上不可用），且手写裸 `b"glTF"` 二进制封装（`L180`）。
  3. `ai_mesh_ingest.py` 基于可选 `trimesh` 重复实现浮块剔除、简并面清理与接地对齐，未复用 `synapse.inspect.auto_fix` / `@aether//geo`。
- **改造建议**: 修正 `research_assets.py` Git 根目录解析（`parents[2]` 并精确检查 `tools/avatar_assets/assets/research`），修复 `wgp_dir` 参数使用；移除硬编码 `/Volumes/work/dervgen/...` 改为显式 `--output-dir` 参数，统一复用 `synapse.io.glb` 与 `synapse.inspect.auto_fix`。

### `[GAP-104-12]` [P1] ACEScg 软肩算子双实现分裂，`WanAdapter` / `CloudAdapter` 仍调无界二次软肩
- **定位**: `python/synapse/style/aces_color.py:151-243, 480-516` · `python/synapse/adapters/wan.py:603, 703` · `python/synapse/adapters/cloud.py:112`
- **实证问题**: `aces_color.py` 同时保留无界二次软肩 `soft_knee_forward_tonemap`（别名 `soft_knee_tonemap`）与 `R239-F08` 引入的 `[0, 1)` 有界有理软肩 `soft_knee_bounded_forward_tonemap`。`composite/blend.py` 与 `pipeline/stages/_core_io.py` 已切至有界版，而 `wan.py`、`cloud.py` 仍调用无界版，导致同一仓库内 HDR 高光压缩曲线不统一且与文档冲突。
- **改造建议**: 明确单一权威默认算子（将生产主链统一收敛至与 `@aether//color` 对齐的 `soft_knee_bounded_*`，对历史 `video_legacy` 兼容算子显式标注语义边界与弃用周期）。

### `[GAP-104-13]` [P1] 活跃模型注册表仍残留 `PLAN-0236` 已识别的 `HTTP 401` / 退役模型 ID
- **定位**: `python/synapse/models/profiles.py:127, 146, 211, 224-225, 372, 504, 522, 985, 991, 1013-1014, 1028` · `python/synapse/training/quadforge_tracks.py:120` · `python/synapse/bridge/_foundary_models.py:299` · `python/synapse/recon/domains/orchestrator.py:232, 510`
- **实证问题**: `microsoft/TRELLIS.2-large`（应为 `TRELLIS.2-4B`）、`Tencent-Hunyuan`（应为 `tencent/HY-Motion-1.0`）、`Wan-AI/Wan4-Open`、`nvidia/DiffusionRenderer*`、`buaacyw/MeshAnythingV2`、已退役 `cotracker3` 及无对应服务的 `"hair_strand_comm"` 仍滞留在 `v9.0.2` 代码注册表与 `workenv/google-colab/models.json`（仍停留在 `v1.1.0`）中。
- **改造建议**: 将 [`PLAN-0236`](plan-pipeline-model-refresh-and-gdrive-sync.md) 变基至 `v9.0.2`（46 项服务基线）并清理全部失效 HF Repo ID 与孤儿服务引用。

### `[GAP-104-14]` [P2] `synapse.io` 错置 Tier-1 导致跨层编解码重复、3 套 CPU 软光栅并存与 `57` 个 >800 LOC 巨石堆积
- **定位**: `tools/import_dag_guard.py:52, 681-689` · `tools/loc_entropy_ratchet.json:1-86` · `python/synapse/morph/renderer.py:175-306` · `python/synapse/inspect/model_evaluator.py:215-266` · `python/synapse/pipeline/recon_e2e_eval.py:560-672` · `python/synapse/render_core/mesh.py:99-130, 267-360` · `python/synapse/bridge/aether_classical_ops.py:337-429`
- **实证问题**:
  1. `python/synapse/io/{glb,obj,png,hashing}.py` 仅导入 Tier-0 `synapse.errors`，却在 `import_dag_guard.py:52` 被划为 **Tier-1**，导致 Tier-0 的 `render_core/mesh.py`（重复 OBJ 读写）与 `bridge/aether_classical_ops.py`（手拼临时 glTF+`.bin`）无法复用 `synapse.io`；此外 `adapters/cloud.py:118`、`reverse/ingest_art.py`、`pipeline/_v2a_schemas.py:381`（重复 `bridge/http_json.py`）、`pipeline/_v2a_reconstruct.py:49-107`（重复 `aether_geo_worker_client.py`）亦存在同类轮子复制。
  2. `morph/renderer.py` 仍维护独立纯 Python 三角形光栅循环（与 `render_core/rasterizer.py`、`ortho_clay.py` 并存 3 套），且 `inspect/model_evaluator.py` 与 `pipeline/recon_e2e_eval.py` 未列入 `_PERCEPTUAL_JUDGE_FILES`，仍在评估中使用 `SoftwareRasterizer` 灰模。
  3. `loc_entropy_ratchet.json` 仍豁免 51 个 >800 LOC Python 文件与 26 个 >300 LOC 脚本，叠加本次新破顶的 6 个新文件，全仓共有 **57 个 >800 LOC Python 巨石**（最高 `reverse/outline_contracts.py` 1,827 LOC）。
- **改造建议**: 将 `synapse.io` 下沉至 **Tier-0** 并收口全仓 OBJ/glTF/PNG/HTTP/Worker 重复实现；移除 `morph/renderer.py` Python 三角循环并将 `model_evaluator.py`/`recon_e2e_eval.py` 纳入真 PBR 渲染守卫；分批按领域职责拆解 >1,000 LOC 巨石并单向收紧棘轮。

---

## 4. 维度三：工程质量、安全与静态门禁审查 (`GAP-104-15 .. GAP-104-21`)

### `[GAP-104-15]` [P0] `main` 主干三大 Tier-1 静态门禁（`architecture_hygiene_guard` / `ruff` / `mypy --strict`）同时失守
- **定位**: `python/dervgen_serving/server.py` (1,404L) · `python/synapse/adapters/nano_banana3.py` (928L) · `python/synapse/reverse/{outline_contracts,fullbook_extractor,outline_reconstructor,llm_backend,ingest_art,projectors,fullbook,_schema_validation}.py` · `python/synapse/recon/wgp_geo/{schema,geo_verifier}.py` · `python/synapse/mocap/{human_motion_fusion,retargeting,fmdb_exporter}.py` · `python/synapse/recon/face_tex/gnm_model.py` · `python/synapse/terrain/generator.py` · `python/synapse/bridge/fulgur_anim_bridge.py` · `tools/forge_assets/{build_filmstudio_assets,ai_mesh_ingest}.py`
- **实证问题**: 如 `§1.2` 实测所示，近期跨仓迁移 PR 未跑 `just py-lint && just py-typecheck` 即合入 `main`，造成 **13 项 `architecture_hygiene_guard` 违规**、**1 项 `ruff check` (`I001`) 错误**与 **13 文件 45 项 `mypy --strict` 错误**同时滞留主干。
- **改造建议**: 在 Wave 1 首张止血卡清零全部 13 项卫生违规、1 项 Ruff 错误与 45 项 `mypy --strict` 错误（严禁通过调高 `loc_entropy_ratchet.json` 阈值掩盖巨石膨胀）。

### `[GAP-104-16]` [P0] `scripts/workers/trellis2_worker.py:71` 导入不存在模块致运行期必崩，且 `just py-typecheck` 漏检 `scripts/` 与 `tests/`
- **定位**: `scripts/workers/trellis2_worker.py:71` · `scripts/verify_v8_vertical_slices.py:68, 98` · `justfile:25-27` · `pyproject.toml:116`
- **实证问题**:
  - `scripts/workers/trellis2_worker.py:71` 在处理内联 `__ndarray__` 图像输入时执行 `from dervgen_serving.protocol import decode_ndarray`，但 **`python/dervgen_serving/protocol.py` 根本不存在**（真实实现位于 `synapse.bridge.wire_codec.decode_ndarray`），触发该分支即抛 `ModuleNotFoundError` 崩溃！
  - `scripts/verify_v8_vertical_slices.py:98` 向 `build_anatomical_region_masks` 传入已删除的 UV 空间字面量 `'flame_uv'`（合法枚举为 `'flame_2023'` / `'gnm_v3'` 等）。
  - 根因在于 `pyproject.toml:116` 虽配置了 `files = ["python/synapse", "python/dervgen_serving", "tests", "scripts", "tools"]`，但 `justfile:27` 显式传参 `mypy --strict python/synapse python/dervgen_serving tools/` 覆盖了配置，使 `scripts/`（当前共 **8 文件 21 项错误**）与 `tests/` 完全脱离类型门禁。
- **改造建议**: 修复 `trellis2_worker.py:71`（改用 `synapse.bridge.wire_codec.decode_ndarray`）及 `scripts/` 全部 21 项 `mypy` 错误，并将 `scripts/` 正式纳入 `just py-typecheck` 强门禁。

### `[GAP-104-17]` [P0] SSRF `safe_urlopen` 值传递绕过、`tools/` 扫描盲区与 PNG `IDAT` 无界解压炸弹
- **定位**: `python/synapse/adapters/nano_banana3.py:542` · `python/synapse/reverse/llm_backend.py:324, 353, 422, 459` · `tools/avatar_assets/research_assets.py:292` · `python/synapse/reverse/ingest_art.py:58-69` · `python/dervgen_serving/server.py:960-1003` · `tools/architecture_hygiene_guard.py:175-198, 348, 366, 550`
- **实证问题**:
  1. **直接与间接 SSRF 守卫绕过**：`nano_banana3.py:542` 与 `tools/avatar_assets/research_assets.py:292` 直接调用裸 `urllib.request.urlopen`；`reverse/llm_backend.py:324, 422` 将 `urlopen_fn = urllib.request.urlopen` 作为函数默认参数值绑定并通过 `self._urlopen_fn(...)` 调用，规避了 `architecture_hygiene_guard.py` 仅匹配直接 `ast.Call` 名称的 `SEC-URLOPEN` 规则；`tools/` 目录亦被 `architecture_hygiene_guard.py:550` 完全漏扫；`server.py:960-1003` `_validate_reverse_corpus_uri` 仅校验主机名文本而未做 DNS 解析后 IP 钉扎。
  2. **无界 `zlib.decompress` 内存耗尽风险**：`reverse/ingest_art.py:58-63` 仅检查未授信 PNG 头 `width * height <= 2_000_000` 后即执行 `zlib.decompress(b"".join(idat_parts))`，伪造 `1x1` 头部配高压缩比 `IDAT` 流可在 `L68` 长度校验前耗尽进程内存。
- **改造建议**: 升级 `architecture_hygiene_guard.py` 覆盖 `tools/` 目录并拦截一切非 `http_security.py` 对 `urlopen` 属性/符号的引用（含值传递）；全仓统一改用带字节上限与钉扎 IP 的 `safe_urlopen()`；将 `ingest_art.py` 替换为 `zlib.decompressobj().decompress(data, expected_len + 1)` 或统一委托 `synapse.io.png`。

### `[GAP-104-18]` [P1] `265` 处宽泛 `except Exception`（含 `31` 处静默 `pass`/`continue`）与错误退出码契约漂移
- **定位**: `python/synapse/bridge/{aether,caelum,fulgur}_bridge.py` · `python/synapse/recon/donor_probe_router.py:355, 407` · `python/dervgen_serving/face_morph_edit.py:108, 288` · `python/synapse/terrain/generator.py` · `python/synapse/reverse/fullbook.py`
- **实证问题**: 非测试代码中存在 265 处 `except Exception` 及 31 处单语句 `pass`/`continue` 吞错点，在跨仓桥接、远端资产暂存与面部变形路径中可能掩盖真实 `TypeError` / 损坏权重；同时 `terrain/generator.py` 抛裸 `ValueError`（无 `ExitCode 10` 与 `agent_fix_hint`），`reverse/fullbook.py` 完全未接入 `SynapseError` 异常族。
- **改造建议**: 将桥接可选依赖探测收窄为具体 `(ImportError, OSError)` 并输出结构化 debug 诊断；在公开领域模块统一抛出携带 `agent_fix_hint` 的 `SynapseError` 子类。

### `[GAP-104-19]` [P1] 运行期依赖 `jsonschema` 错放 `[dev]` extra、`full` extra 漏项、18 处 `S310` 豁免与非 `--frozen` `uv run` 44 秒超时阻塞
- **定位**: `pyproject.toml:25-33, 76-78, 195-212, 218` · `python/synapse/recon/wgp_geo/geo_verifier.py:25` · `python/synapse/reverse/_schema_validation.py:18` · `justfile:14-15, 23, 26`
- **实证问题**:
  1. **生产运行期缺包隐患**：`wgp_geo/geo_verifier.py:25` 与 `reverse/_schema_validation.py:18` 在运行期直接导入 `jsonschema`，但 `jsonschema>=4.21.0` 在 `pyproject.toml:32` 仅置于 `[dev]` extra，生产环境仅装 `synapse`（或 `synapse[wgp]`）将抛 `ModuleNotFoundError` 或缺少校验依赖；同时 `pyproject.toml:76-78` 的 `full` extra 漏列 `wgp` 与 `fulgur`。
  2. **离线/非 Mesh 网络 44s 挂起**：`pyproject.toml:218` 配置私有源 `https://pypi.dervgen.com/simple/`，而 `justfile` 中 `uv run --extra dev ...` 未传 `--frozen`，在未连入 Headscale Mesh 时每次执行 `just py-lint` / `py-test` 均因重试连接私有源挂起 ~44 秒。
  3. **过度宽泛的 Ruff `S310` 豁免**：`pyproject.toml:195-212` 为 18 个生产业务文件单独关闭了 `S310` URL 审计规则。
- **改造建议**: 将 `jsonschema>=4.21.0` 迁入核心依赖或对应运行期 extra（并在 `[[tool.mypy.overrides]]` 或 `dev` 补 `types-jsonschema`），补齐 `full` extra 的 `wgp`/`fulgur`；在 `justfile` 统一使用 `uv run --frozen --extra dev`；当 HTTP 请求统一收口至 `http_security.py` 后清理业务文件的 17 处 `S310` 豁免。

### `[GAP-104-20]` [P2] 停用 GitHub CI 后 `just py-lint` 漏接文档断链与防污染锁门禁
- **定位**: `justfile:13-28` · `scripts/check_doc_links.py` · `scripts/verify_decontam_lock.py`
- **实证问题**: 依照 `R-GIT-03` 停用 GitHub Actions 后，`just py-lint` 是合入前唯一机械防线，但当前未串联 `scripts/check_doc_links.py` 与 `scripts/verify_decontam_lock.py`，亦未提供聚合 `py-lint` + `py-typecheck` + 快速契约单测的统一 `just pre-pr` 门禁配方。
- **改造建议**: 将 `check_doc_links.py` 与 `verify_decontam_lock.py` 编入 `just py-lint`，新增 `just pre-pr` 一键合入前自检配方。

### `[GAP-104-21]` [P2] Agent-Friendly 仓库体验短板（CLI 自愈提示一致性与多模型分层 Prompt 管理）
- **定位**: `python/synapse/reverse/{fullbook_extractor,outline_reconstructor,world_distiller}.py` · `python/synapse/recon/wgp_geo/vlm_backend.py`
- **实证问题**: 对照 `agent-friendly-repo-design` L2–L4 标准，新迁入的 `reverse` 与 `tools/{avatar,forge}_assets` 缺少统一 `--json` + `agent_fix_hint` 自愈契约；`reverse` 与 `wgp_geo` 的长篇 LLM/VLM 系统提示词硬编码在 >1,100 LOC 的业务源码中，缺乏针对旗舰推理模型与轻量极速模型（Flash 级强枚举 + Few-Shot）的分层 Profile 组织与 Prompt 回归基准。
- **改造建议**: 抽离结构化 Prompt Profile 模块并补齐 Agent CLI 错误自愈契约测试。

---

## 5. 维度四：文档、OKF 与 RFC/PLAN 生命周期治理审查 (`GAP-104-22 .. GAP-104-29`)

### `[GAP-104-22]` [P0] `scripts/check_doc_links.py` 在 `main` HEAD 失败（2 处指向已删除 `morph_http.py` 的失效链接）
- **定位**: `docs/archive/plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md:91, 126`
- **实证问题**: `PR-239-10` 删除 `python/dervgen_serving/morph_http.py` 时未同步清理历史计划中的相对文件链接，导致 `python3 scripts/check_doc_links.py` 直接以 `exit 1` 失败。
- **改造建议**: 将两处已退役源码相对链接改为纯代码反引号标识 `` `python/dervgen_serving/morph_http.py` `` 并接入 `just py-lint` 常驻守护。

### `[GAP-104-23]` [P0] `PLAN-0239` 生命周期状态自相矛盾且部分承诺交付项未真实收口
- **定位**: `docs/plan-synapse-ai-3d-asset-core-rearchitecture.md:8, 51, 74, 79, 96` · `docs/IMPLEMENTATION_PLAN.md:21, 55` · `docs/plans-and-audits-index.md:15, 28` · `ARCHITECTURE.md:496`
- **实证问题**: `PR-239-02`（`#625`）、`PR-239-10`（`#629`）、`PR-239-11`（`#630`，`v9.0.0`）与 `Wave R`（`#632` `v9.0.2`、`#633`）均已合入 `main`，但 `plan-synapse-ai-3d-asset-core-rearchitecture.md` 仍停留在 `status: draft`；[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) 第 21 行声称“`PLAN-0239` 均已合入 `main`”，第 55 行却又将其列为“拟议计划 (`📋 Draft`)”；同时原计划承诺外迁的 `video_to_asset.py` 及 Colab `3D-VS1..3D-VS3` `Tier-G` 实卡归档报告尚未真正闭环。
- **改造建议**: 遵循 `rfc-design-governance` 现状↔理想对齐三原则，将 `PLAN-0239` 状态更新为 `active`（如实标注已落地 PR 与转入 `PLAN-M104-M108` 收口的残余项），消除总表前后矛盾并刷新 `plans-and-audits-index.md:28` 残留的 `v8.1.3` 字样。

### `[GAP-104-24]` [P1] `v9.0.2` 后新增子系统、HTTP 路由契约与迁移工具在权威 SSOT 文档中全面缺位
- **定位**: [ARCHITECTURE.md](../ARCHITECTURE.md) `§3.1–3.3` · [README.md](../README.md) `§3–4` · [WIRE_CONTRACTS.md](WIRE_CONTRACTS.md) · `.agents/skills/{synapse-overview,synapse-serving}/SKILL.md`
- **实证问题**: 以下已合入主干的生产模块与协议在权威架构与线格式文档中 **0 记录**：
  1. `python/synapse/reverse/`（17 文件 / `10,978` LOC）；
  2. `python/synapse/terrain/`（2 文件 / `612` LOC 及 `.flst` `FLST_MAGIC` v1 二进制高度场线格式）；
  3. `python/dervgen_serving/synapse_contract.py`（RFC 0155 `dervgen.synapse_service.v1` 5 条 `/v1/synapse/*` 路由）与 `/v1/reverse/{extract,jobs/*}`（2 条路由）；
  4. `python/synapse/adapters/nano_banana3.py`（`GatewayNB3Provider` Foundary L1 AI Egress 双通道传输）；
  5. `tools/avatar_assets/`（28 文件）与 `tools/forge_assets/`（4 文件）；
  6. `synapse audio-physio` CLI 子命令及顶层导航中的 `SYN-RFC-0079..0083`。
- **改造建议**: 在组件接线收口后同步更新 `ARCHITECTURE.md`、`README.md`、`WIRE_CONTRACTS.md` 与对应内置 Skills。

### `[GAP-104-25]` [P1] SSOT 数学公式、Schema 版本、定量指标与 `.agents/skills/` 存在多处过期失真
- **定位**: [WIRE_CONTRACTS.md](WIRE_CONTRACTS.md) `L102-121` · [README.md](../README.md) `L55, 78, 96` · `AGENTS.md:24` · `workenv/google-colab/io_spec.md:4, 47, 62` · `.agents/skills/{synapse-overview,synapse-serving,synapse-adapters-and-experiments,synapse-mocap-hymotion,google-colab-environment}/SKILL.md`
- **实证问题**:
  - **公式与方向颠倒**：`WIRE_CONTRACTS.md:102-121` 仅记载旧版无界二次软肩，未收录 `R239-F08` 有界有理软肩；`README.md` `L78` 与 `L96` 自相矛盾；`io_spec.md:62` 与 `synapse-adapters-and-experiments/SKILL.md:19` 将 `WanAdapter` 调用的 `soft_knee_forward_tonemap` 反向误写为 `soft_knee_inverse_tonemap`；
  - **版本与已删资产引用**：`synapse-adapters-and-experiments/SKILL.md:36` 仍要求导出已删除的 `style_profile.v2.0.0`（且 `profile_mapper.py` 内部 `"style_profile.v2.1.0"` 与 `"2.1.0"` 双格式并存）；多份 Skill 仍写 `dervgen-serving v1.1.0`（实为 `1.1.2`）、已删路由 `/api/v1/morph/health`、**已删除的脚本 `workenv/google-colab/setup_colab.sh`** 以及已清理的 `synapse.recon.*` 动捕垫片；`io_spec.md:4` 与 `google-colab-environment/SKILL.md:18` 漏列退出码 `42/43`；
  - **统计口径漂移**：`AGENTS.md:24` 写 `64 条 just 配方`（实为 `56`）；`README.md:55` 写 `hygiene_guard 0 违规` / `wire_guard 12/12`（实为 `13 违规` / `17 节`）；`IMPLEMENTATION_PLAN.md:5` 仍带 `v8_1` 标签。
- **改造建议**: 全面校准 `WIRE_CONTRACTS.md`、`README.md`、`AGENTS.md`、`io_spec.md` 与 12 份内置 Skill，并在 `test_wire_contracts_doc_sync.py` 增加 `just` 配方数、退出码全集及 Skill 引用脚本存在性断言。

### `[GAP-104-26]` [P1] 测试硬编码锁死 `rfc_status: Implemented` 反模式、7 篇 `SYN-RFC` 状态冲突与 3 篇超 `30 KB` 预算
- **定位**: `tests/test_wire_contracts_doc_sync.py:41-49` · `docs/SYN-RFC-0060..0063, 0070..0074, 0076, 0077` · `benchmarks/blueprint_bench/manifest_v1.json:21-164` · `docs/PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md:6, 19-22`
- **实证问题**:
  1. `test_wire_contracts_doc_sync.py:47` 硬编码 `assert "rfc_status: Implemented" in head`，迫使所有 `SYN-RFC-*.md` 在 frontmatter 填 `Implemented`，直接导致 `SYN-RFC-0060/0061/0062`（正文 `Accepted`）、`0072`（正文 `Implementing`，且 4 项人脸服务仍为 `experimental_proxy`）、`0073`（正文 `Partial`）、`0074`（正文 `Active`）、`0076`（正文 `Pilot Sealed`）共 **7 篇 RFC 的 YAML 与正文状态失配**（违背 `rfc-design-governance` 铁律 2）。
  2. `SYN-RFC-0077` 标为 `Implemented`，但 `benchmarks/blueprint_bench/manifest_v1.json:22` 显示 **`approved_gold_count: 0`**（10/10 槽位均为 `pending_generation` 且 SHA-256 / SimHash 全空），配套 `PLAN-BLUEPRINT` 仍滞留 `status: active`。
  3. `SYN-RFC-0060..0063, 0070` 缺少 `rfc_id` 字段；`SYN-RFC-0072`（`59.2 KB`）、`SYN-RFC-0071`（`56.8 KB`）、`SYN-RFC-0076`（`38.7 KB`）超出 `rfc-design-governance` `<= 30 KB` 篇幅预算。
- **改造建议**: 修正 `test_wire_contracts_doc_sync.py` 为校验合法枚举集合（`Accepted | Implementing | Implemented | Superseded`）且强制 `YAML rfc_status ≡ 正文状态 ≡ 索引表` 三处强一致；将存在未完结缺口的 RFC 诚实回调为 `Implementing`；将 3 篇超预算 RFC 的实现细节表下沉至对应 `DESIGN_*.md` 控制在 `<= 30 KB`。

### `[GAP-104-27]` [P1] OKF 元数据遗漏、`docs/index.md` 单向校验盲区与 5 篇已完结 `PLAN` 滞留 `docs/` 根目录
- **定位**: `tools/forge_assets/README.md:1-10` · `tests/test_wire_contracts_doc_sync.py:100-118, 150-158` · `docs/PLAN-{EXTREMITY-SKIN,INVERSE-MUSCLE-SOFT-TISSUE,ORAL-AURICULAR-AND-MICRO-GROOM,PHYSIO-AV-AND-GRAVITY-DERMAL,SKIN-MICRO-WRINKLE}*.md`
- **实证问题**: `tools/forge_assets/README.md` 缺失 OKF YAML frontmatter；`test_neg_m100_03_docs_index_matches_frontmatter_and_files` 仅校验 `index.md` 中列出的行指向有效文件，未反向校验 `docs/**/*.md` 是否全量入表，且 `docs/` 之外的 `19` 篇知识文档（`benchmarks/*/README.md`、`workenv/google-colab/*.md`、`tools/forge_assets/README.md` 等）缺少索引覆盖；5 篇 `status: completed` 的专项 `PLAN-*.md` 未归档至 `docs/archive/plans/`；5 篇文档使用了未在 OKF 类型注册表登记的 `Reference` / `Decision` 类型。
- **改造建议**: 为 `tools/forge_assets/README.md` 补齐 OKF frontmatter 并将 `tools/` 纳入扫描；补齐 `docs/index.md` 双向完整性断言与 `benchmarks/` 索引；将 5 篇已完结 `PLAN-*.md` 迁入 `docs/archive/plans/`。

### `[GAP-104-28]` [P1] `PLAN-0236` 模型升级计划基线停留在 `v8.1.3`（43 服务），与现行 `v9.0.2`（46 服务）脱节
- **定位**: [plan-pipeline-model-refresh-and-gdrive-sync.md](plan-pipeline-model-refresh-and-gdrive-sync.md) `L8, 27` · `workenv/google-colab/models.json:4`
- **实证问题**: `PLAN-0236` 仍基于 `synapse@v8.1.3 / dervgen-serving v1.1.0`（43 服务）编写，未覆盖 `RFC 0145` 新增的 3 项服务与 `v9.0.2` `DRIVE_COMMERCIAL_WEIGHT_CATALOG`，导致文档宣称的新一代模型基座与 `models.json`（`v1.1.0`）处于割裂态。
- **改造建议**: 将 `PLAN-0236` 变基并融合至 `v9.1` 模型注册表清理波次，同步刷新 `workenv/google-colab/models.json`。

### `[GAP-104-29]` [P2] `27` 篇活跃文档仍残留 `107` 处已整合退役工坊名（`asset-forge` / `scene-forge`）作为现行目标
- **定位**: `docs/PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md` · `docs/SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md` · `docs/guide-nano-banana3-blueprint-assembly-sop.md` · `docs/SYN-RFC-0072,0077..0083` 等 27 篇活跃文档
- **实证问题**: `PR #650` 仅更新了根文档与 4 篇设计指南，其余 27 篇活跃规范/手册仍将已依 RFC 0152 整合进 `grand-studio`（`packages/workshop-*`）的 `asset-forge`（含旧 `:8087` BFF）和 `scene-forge` 写为现行交付目标仓；此外 `48/58` 篇历史活跃 `docs/*.md` 仍为大写蛇形命名（新文档统一严格执行 OKF `kebab-case`）。
- **改造建议**: 批量刷新 27 篇活跃文档中的目标仓与 BFF 端口引用至 `grand-studio`（`:8091` / `packages/workshop-*`），并在文档守卫中拦截新增未限定的旧工坊目标引用。

---

## 6. 维度五：测试覆盖、防假绿与评测诚信审查 (`GAP-104-30 .. GAP-104-36`)

### `[GAP-104-30]` [P0] 永久 `pytest.skip` 死测试掩盖已删除 `/api/v1/morph/*` 路由（违背 `R-GOV-03`）
- **定位**: `tests/test_omnimorph_live_e2e.py:63-68, 330..850` · `python/synapse/morph/_mcp_client.py:56-90` · `tests/test_cross_repo_contracts.py:953` · `justfile:125-127`
- **实证问题**: `PR-239-10` 将 `resolve_forgekit_mcp_command()` 改为无条件抛 `OmniMorphExitError`（禁止拉起 Node MCP 子进程），导致 `test_omnimorph_live_e2e.py:63-68` 的 `_has_live_forgekit_mcp()` **在任何环境下恒返回 `False`**，使 8 个端到端测试永久跳过。其中第 8 个测试 `test_live_http_api_v1_morph_run_loopback_e2e`（`L800-850`）仍在请求已被彻底删除的 `GET /api/v1/morph/health` 与 `POST /api/v1/morph/run`（若解除跳过立即 404 失败）；`justfile:125-127` 的 `morph-bench-live` 配方同样已永久失效，另有 `test_cross_repo_contracts.py:953` 残留永久跳过的退役 `data-inspector` 测试桩。
- **改造建议**: 清理请求已删除路由与退役组件的死测试及 `morph-bench-live` 失效配方，将其余 7 项 `OmniMorph` 协议测试改为注入非 Node 确定性 Mock stdio 传输实跑断言（零永久 skip）。

### `[GAP-104-31]` [P1] `24` 个非 `__init__` 模块测试零触达，`10,978` LOC `synapse.reverse` 严重欠测
- **定位**: `python/synapse/reverse/*`（17 文件）· `python/synapse/mocap/{gdrive_builder.py,_gdrive/*}`（5 文件）· `tools/avatar_assets/sync_wgp_stages_from_showcase.py` · `scripts/check_doc_links.py` 等 14 个脚本
- **实证问题**: 全量 `350` 个 `test_*.py` 可达性扫描显示 `24` 个非 `__init__` 模块在测试中 **0 直接或间接导入**：
  - `synapse.reverse`（`10,978` LOC）**无任何专属 `test_reverse_*.py` 文件**，16/17 个子模块无直接单测导入，`fullbook.py` 完全不可达，`StateMachine` 仅执行 `assert StateMachine() is not None`（0 状态转移测试），`ingest_art.py`、`ingest_script.py`、`merge_world.py`、`bench.py` 均无单元覆盖；
  - `synapse.terrain`（`612` LOC）仅有 2 个基础测试函数；
  - `tools/avatar_assets/sync_wgp_stages_from_showcase.py`、`mocap/_gdrive/*` 与 `scripts/check_doc_links.py` 等 14 个脚本均为 **0 测试**。
- **改造建议**: 为 `synapse.reverse` 建立模块化单测矩阵（覆盖分章/大纲契约/状态机/有界 PNG 解析/错误路径），补齐 `terrain`、`sync_wgp_stages_from_showcase.py`、`mocap/_gdrive`、`dervgen_serving._parity` 与 `check_doc_links.py` 单测。

### `[GAP-104-32]` [P1] `_check_baselines` 基线守卫仅覆盖 `14/64` 份 JSON，`8/14` 个基准目录与 `data/manifests/*` 逃逸校验
- **定位**: `tools/architecture_hygiene_guard.py:456-465` · `data/manifests/*.json` · `benchmarks/{blueprint_bench,extremity_skin_bench,muscle_recon_bench,oral_micro_groom_bench,physio_av_grav_bench,skin_wrinkle_bench,wgp_calib_v1,wgp_roundtrip_bench}/`
- **实证问题**: `_check_baselines` 仅匹配 `benchmarks/*/baseline*.json` 与 `data/baselines/**/*.json`（共 `14` 份文件）。`data/manifests/*.json` 全部 `8` 份签收/执行清单（其中 `ubuntu24_cpu_verification_report.json` 缺失 `provenance_tier` 字段）及 `8` 个无 `baseline*.json` 文件的新基准套件均逃逸了 RFC-8259 `NaN`/`Inf` 禁令与 `Tier-S/C/G` 诚信校验。
- **改造建议**: 扩展 `_check_baselines` 纳管 `data/manifests/*report*.json` / `*status*.json` 并为 8 个新基准补齐诚实标注 `Tier-S`/`Tier-C` 的标准基线文件。

### `[GAP-104-33]` [P1] 全仓实卡 `Tier-G`（`L3`）基线仍为 `0/14`，`v9.0` 签收报告断代且含无效 CLI 参数
- **定位**: `data/baselines/v8_1_signoff_report.json:3-10, 97` · `data/manifests/v8_l3_signoff_report.json:3-9` · `data/manifests/gpu_tier_g_execution_status.json:31-56`
- **实证问题**: 现存 14 份受检基线中 **`0` 份为 `Tier-G`**（11 份 `Tier-S` + 3 份 `Tier-C`）；所有签收报告仍冻结在 `2026-12-10`（`v8.0.0` / `v8.1.0`），无 `v9.0.2` 及 `3D-VS1..3D-VS4` 签收清单；且 `v8_1_signoff_report.json:97` 记录的 Colab 复跑命令使用了 `scripts/colab_runner.py` 并不支持的 `--suite` 与 `--strict-tier-g` 参数。
- **改造建议**: 修正签收清单中的 `colab_runner.py` CLI 参数契约，产出 `v9.1` 诚实 `L2`（`ubuntu24` 原生核全绿）签收报告，并在 Colab L4/A100 实跑归档 `3D-VS1..3D-VS3` `Tier-G` 零 Mock 报告。

### `[GAP-104-34]` [P1] `DecontamLock` 未接入 `just py-lint`，漏盖 `9/14` 基准且 `BlueprintBench` 10 槽指纹全空
- **定位**: `scripts/verify_decontam_lock.py` · `python/synapse/models/_decontam_ext.py:39` · `benchmarks/blueprint_bench/manifest_v1.json:35..161` · `scripts/run_face_tex_bench.py:64` · `justfile`
- **实证问题**: `verify_decontam_lock.py` 未编入 `just py-lint`，且仅覆盖 5/14 个 `benchmarks/*` 目录；`blueprint_bench/manifest_v1.json` 中 `BP01..BP10` 的 `simhash64_2d` 与 SHA-256 仍全为空字符串；`reverse`、`terrain`、`hybrid_3d_pipelines`、`serving_parity` 缺少 `justfile` 标准入口；`scripts/run_face_tex_bench.py:64` 默认 `--version` 仍指向已在 `M103` 退役的 `"v1"`。
- **改造建议**: 将 `verify_decontam_lock.py` 接入 `just py-lint` 并扩展覆盖剩余 9 个基准套件，将 `run_face_tex_bench.py` 默认版本切为 `"v2"`，补齐缺失的 `justfile` 标准验证配方。

### `[GAP-104-35]` [P2] `210` 处测试跳过点标记失范，`pyproject.toml` 缺 `--strict-markers` 且默认原生路径可静默跳过
- **定位**: `pyproject.toml:102` · `tests/test_fulgur_retarget_and_fmdb_v3.py:204, 250, 325, 374, 473` · `tests/test_plan0239_wave_r_real_integration.py:456` 等 6 文件 19 处跳过点
- **实证问题**: `pyproject.toml` `addopts` 未开启 `--strict-markers`；全仓 `83` 处 GPU/torch 跳过点仅 `3` 处标注 `@pytest.mark.gpu_smoke`；`19` 处原生 `aether`/`fulgur` C++ 扩展跳过点（含 `PR #644` 默认重定向主路径 `test_pr260_02_default_retarget_routes_to_fulgur_cpp`）未标注 `external_data`，在缺少原生 `.so` 的环境中静默跳过却显示绿灯。
- **改造建议**: 在 `pyproject.toml` 启用 `--strict-markers`，规范标注 `gpu_smoke` / `external_data`，并在 `ubuntu24` 主力门禁中增设 `--require-native` 零跳过断言。

### `[GAP-104-36]` [P2] `20` 个测试文件仅覆盖 `Mock*` 后端，`8` 个测试用例无显式断言或仅测 `is not None`
- **定位**: `tests/test_bridge_and_hitl.py:156, 167, 177` · `tests/test_recon_loop_optimizer.py:223` · `tests/test_adapters_style_traceboard.py:86` · `tests/test_cloud_adapters.py:371` · `tests/test_recon_closed_loop_e2e.py:271` · `tests/test_refine_cli_wire.py:400`
- **实证问题**: 20 个测试文件仅验证 `Mock*` 传输层而无同文件真实契约对偶或 `ExitCode 30` Fail-Closed 校验；4 个用例无任何 `assert` 语句，另有 4 个用例仅断言返回值 `is not None` 而未校验张量维度、数值有限性与契约字段。
- **改造建议**: 为 8 个弱断言用例补齐形状、有限值、退出码与契约字段断言，并为 Mock 测试补齐 Fail-Closed 负向对偶用例。

---

## 7. 系统性改造路线导航

针对上述 **36 项（9 P0 / 20 P1 / 7 P2）** 实证问题，已按“**零新功能扩张 → 先恢复门禁与安全止血 → 收口无状态侧车与原生核 → 接通/拆瘦孤岛巨石 → 对齐 SSOT 文档与生命周期 → 补齐测试覆盖与实卡 `Tier-G` 封板**”的依赖顺序制定完整可执行方案：

- **完整改造实施计划**: [PLAN-M104-M108：Synapse `v9.1` 门禁止血、无状态侧车收口、组件合龙与文档测试治理实施计划（5 Waves · 22 原子 PR）](plan-m104-m108-synapse-v9-1-consolidation-and-closure.md)

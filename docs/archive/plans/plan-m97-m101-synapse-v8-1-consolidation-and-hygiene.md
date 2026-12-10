---
type: Implementation
title: "PLAN-M97-M101: Synapse v8.1 止血、跨仓合龙、去冗余与文档瘦身实施计划 (v2.0)"
description: "基于 HEAD 48c96d5 (含 PR #547–#550 / SYN-RFC-0077 & 0078 / WGP-Calib-v1 / Gemini VLM) 全维度深度审查（48 项 P0/P1/P2 缺陷台账），制定 5 里程碑 / 5 波次 / 24 个原子 PR 的零新功能扩张整顿计划，系统修复 5/5 红灯门禁、安全漏洞、跨仓漂移、机械拆分与代码/脚本/测试/文档冗余并冲击 v8.1.0。"
tags: [synapse, plan, roadmap, v8_1, security, cross_repo, tech_debt, deduplication, documentation, m97, m98, m99, m100, m101]
status: completed
created_date: "2026-12-10"
last_revised: "2026-12-11"
author: "Agent (gemini4-neon)"
stale_after: "2027-06-10T00:00:00Z"
related_repos: [synapse, aether, wgp, foundary, render-farm, asset-vault, forgekit, asset-forge, fulgur, caelum-core, tecton, rules_dervgen_env, all-overview]
---
# PLAN-M97-M101: Synapse v8.1 止血、跨仓合龙、去冗余与文档瘦身实施计划 (`v2.0`)

- **上游审计依据**: [Synapse v8.0 封板后全维度深度审查报告 (`48c96d5` · 48 项差距台账)](../audits/audit-synapse-v8-post-landing-review-2026-12.md)
- **计划范围**: `M97–M101` · **5 Waves · 24 原子 PR**（目标封板版本：`synapse v8.1.0` / `dervgen-serving v1.1.0`）
- **核心治理原则**:
  1. **严禁横向扩张新功能**：在 `M97–M100` 完成前，禁止新增新的 RFC / Serving 适配器 / 评测套件，一切工作聚焦“止血、对齐、合并、瘦身”；
  2. **合入节奏守约 (`R-GIT-01`)**：遵守**单 PLAN 每日 `<= 12 PR`** 铁律，分 3 个工作日按 Wave 顺序合入（Day 1: 11 PRs，Day 2: 10 PRs，Day 3: 3 PRs）；
  3. **Tier-1 全量零误差门禁 (`R-GIT-03`)**：自 `PR-M97-01` 起，每个 PR 合入前必须全绿通过 `just py-lint`（含 `ruff` + `import_dag_guard` + `architecture_hygiene_guard` + `wire_guard` + `sync_ruff_ssot`）、`just py-typecheck`（严格 `mypy --strict`，零 `|| true`）、`check_doc_links.py`、`audit_doc_alignment.py` 与受影响域 `pytest`。

---

## 1. 量化验收北极星指标 (`48c96d5` 现状 → `v8.1.0` 封板目标)

| 指标维度 | `48c96d5` 实测现状 | `v8.1.0` 封板硬目标 | 负责波次 |
| :--- | :---: | :---: | :---: |
| 核心静态门禁绿率 (`dag` / `hygiene` / `sync_ruff` / `doc_align` / `mypy`) | **0 / 5 PASS** | **5 / 5 PASS（零 `\|\| true`、零覆盖）** | Wave 1 & 4 |
| `mypy --strict` 错误数（`synapse` + `dervgen_serving` + `tools`） | **159（103 真实错）** | **0** | Wave 1 |
| P0 安全 / 启动崩溃 / 反作弊 / 跨仓错配破口 | **17 项 P0 活跃** | **0**（100% 负向单测回归锁死） | Wave 1 & 2 |
| 跨仓契约自动守门覆盖（`verify_cross_repo_contracts.py`） | 6 项窄校验 | **13+ 项全仓实核（11 关联仓零漂移）** | Wave 2 |
| 文件级运行期循环依赖 SCC（`synapse` + `dervgen_serving`） | **6 组**（含顶层 `cli↔pipeline` 与 18 文件侧车环） | **0 组（由 `import_dag_guard.py` 机械守护）** | Wave 1 & 2 |
| 机械拆分家族（`part_N.py` / `_4/_5/_6`） | **9 组 / 45 文件 / 18,841 LOC** | **0 组**（且清理 7 项 `pyproject.toml` 豁免） | Wave 3 |
| Python >800 LOC 巨石 / `scripts/` 总 LOC | **57 巨石** / **20,606 LOC** | **Top-14 清零 + 自动收紧棘轮** / **`< 5,000 LOC`** | Wave 1 & 3 |
| 并行重复实现（GLB / OBJ / 软光栅 / HTML / HTTP / 废弃垫片） | 9 / 9 / 13 / 13 / 23 / 19 | **1 / 1 / 1 / 1 / 1 / 0** | Wave 3 |
| `data/` 过时 mock 冗余 & 字节重复文件 | 13,760 LOC mock + 34.8 KB + 5 GLB | **0 字节重复，清理 13.8k LOC 过时 mock** | Wave 3 |
| `docs/` 根部滞留文档 & `IMPLEMENTATION_PLAN.md` 体积 | 11 篇（276 KB） / **184 KB** | **0 滞留** / **`< 15 KB`** | Wave 4 |
| `WIRE_CONTRACTS` / `SYN-RFC` 漂移 / `SYN-RFC-0078` 手册错例 / Colab Skill | 3 错 / 7 漂移 / 8+ 错例 / 39.5 KB | **0 错 / 0 漂移 / 全示例可跑 / `< 3 KB` 薄指针** | Wave 4 |
| `Tier-G` 真实入库基线与缺失核心 Worker | `0/13` `Tier-G` / 10 服务零 Worker | 核心切片 `Tier-G` 实跑入库 + 补齐优先 Worker | Wave 5 |

---

## 2. 波次依赖拓扑 (`Wave Execution DAG`)

```mermaid
flowchart TD
    W1["Wave 1 · M97 (7 PRs)<br/>P0 门禁恢复 / 破 cli-pipeline 环 / 安全与 VLM 止血 / 反作弊 / mypy 清零 / Calib-v1 加固"]
    W2["Wave 2 · M98 (5 PRs)<br/>跨仓契约合龙 (aether/wgp/forgekit/asset-forge) / 破 18 文件循环 / 边界与构建卫生"]
    W3["Wave 3 · M99 (5 PRs)<br/>清偿 9 组机械拆分 / IO-光栅-HTML-HTTP 收口 / 脚本与测试瘦身"]
    W4["Wave 4 · M100 (4 PRs)<br/>WIRE-RFC 纠偏 / 修复 RFC-0078 手册 / audit_doc_alignment 归零 / 文档与 Skill 瘦身"]
    W5["Wave 5 · M101 (3 PRs)<br/>补齐核心 Serving Worker / 真实 Tier-G 基线 / v8.1.0 L3 封板"]

    W1 --> W2
    W1 --> W4
    W2 --> W3
    W3 --> W5
    W4 --> W5

    style W1 fill:#ffebee,stroke:#c62828
    style W2 fill:#fff3e0,stroke:#ef6c00
    style W3 fill:#e8f5e9,stroke:#2e7d32
    style W4 fill:#e3f2fd,stroke:#1565c0
    style W5 fill:#f3e5f5,stroke:#6a1b9a
```

> **排期建议（严守 `<= 12 PR/day`）**：Day 1 执行 Wave 1（7 PRs）+ Wave 4（4 PRs）= 11 PRs；Day 2 执行 Wave 2（5 PRs）+ Wave 3（5 PRs）= 10 PRs；Day 3 执行 Wave 5（3 PRs）+ 云端 Colab GPU 实跑封板。

---

## 3. 逐波次原子 PR 清单 (`PR-M97-01 .. PR-M101-03`)

### Wave 1 · `M97`：P0 门禁恢复、安全止血、反作弊、类型清零与 RFC77/78 加固（7 PRs）

| PR ID | 覆盖 GAP | 核心改动文件与内容 | 负向测试与 Tier-1 验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M97-01`** | `GAP-97-01`, `17`, `43` | **恢复 `just` 门禁 + 破顶层 `cli↔pipeline` 环 + 拆分修复 `foundary_client.py` + 对齐 Ruff SSOT**：<br>1. 将 `justfile` 尾部 `import? '../rules_dervgen_env/just/*.just'` 移至顶部或显式组合，确保 `just py-lint` **必然执行** `ruff` + `import_dag_guard` + `architecture_hygiene_guard` + `wire_guard` + `sync_ruff_ssot`；协调 `pyproject.toml:172-176` 与 `sync_ruff_ssot.py`；<br>2. 将 `cli/_recon_wgp_geo.py` 中的 `_load_mask_array` / `_fill_wireframe_exterior` / `_load_wireframe_ink_mask` / `_extract_slice_cavity_spec` 下沉至 Tier-2 `synapse.recon.wgp_geo.vision_ingest`（消除 `pipeline/stages/blueprint.py:121` 反向导入 `synapse.cli`），在 `pipeline/stages/__init__.py` 补全 `handle_wgp_geo_compile`/`handle_wgp_geo_decompose` 导出，立即恢复 `import_dag_guard.py --check` 为绿；<br>3. 将 `bridge/foundary_client.py`（1,287 LOC）拆分为 `foundary_{config,tunnel,transport,client}.py`（均 `<=500 LOC`），同步修复循环内重解析 `url`、`ValidationError` 包装、`resp.read()` 字节上限、控制/数据面 Token 分离、隧道 5xx 重试与 `failed` 短路。 | `NEG-M97-01`（`import_dag_guard --check` 零循环 + 过期端点重试重解析新 URL + 超大响应拦截 + `just --show py-lint` 含全部 5 守卫）<br>`just py-lint && uv run pytest tests/test_foundary_client.py tests/test_wgp_wave1_hardening.py -q` |
| **`PR-M97-02`** | `GAP-97-02`, `03`, `11`, `12`, `20` | **`dervgen_serving` P0 崩溃与安全止血**：<br>1. 注册 `clip_embed` 至 `_ADAPTER_CLASSES` / `SERVING_SERVICES` / `CANONICAL_FOUNDARY_SERVICE_NAMES`（修复 `foundary` 启动 `KeyError`），统一 `open_delight` 规范名；<br>2. `server.py` 强制非回环 `--host` 未配 `DERVGEN_SERVING_AUTH_TOKEN` 时 Fail-Closed 拒启；`/api/v1/morph/health` 纳管鉴权、`/healthz` 脱敏 `cas_dir`、收敛 localhost CORS；<br>3. 移除 `face_morph_edit.py` 客户端 `test_fixture_override`/`_synthetic_fixture` 绕过路径并开启 `verify_sha256=True`；<br>4. `_studio/dispatch_native.py:326` 强制经 `_resolve_safe_image_path` 沙箱校验；异步 `_run_async_job` 补齐 `is_mock=True` 阻断；`_handle_embedding_route` 捕获 `VramBusyRetryError`；修正 `_DEFAULT_SERVING_VERSION = "1.0.0"`。 | `NEG-M97-02`（`ServingEngine(service_filter="clip_embed")` 零崩溃 + `0.0.0.0` 无 Token 拒启 + 注入 `test_fixture_override` 返 503 + `dispatch_native` `/etc/passwd` 拒退）<br>`uv run pytest tests/test_rfc0128_clip_dinov2_serving.py tests/test_rfc0129_face_morph_edit.py tests/test_v8_security_hardening.py -q` |
| **`PR-M97-03`** | `GAP-97-13`, `16`, `23` | **消除远程 Pickle RCE、SSRF 绕过并升级安全 AST 守卫**：<br>1. 移除 `mocap/_gdrive/part_{2,3}.py` 远程 ZIP `pickle.loads()`，`stage_open_motion_benchmark.py` 默认 `allow_pickle=False`；<br>2. `dervgen_serving/clip_embedding.py:749-786, 919-922` 与 `scripts/fetch_{classic_mocap_bvh,gnm_assets}.py` 迁至钉扎 IP `safe_urlopen()` + 有界 `zlib.decompressobj()`，拆分 `image_url` 与回调主机白名单；<br>3. `morph/{ai_planner,perception}.py` 对客户端 URL 透传 `allow_loopback=False` 与字节上限，`morph/http_service.py` 用 `TemporaryDirectory`；<br>4. 升级 `architecture_hygiene_guard.py` 扫描 `scripts/` 并增 `SEC-OPENER-OPEN`/`SEC-PICKLE-LOAD`/`SEC-TORCH-WEIGHTS-ONLY`；收窄 `pyproject.toml:184` 全局 `S310` 豁免。 | `NEG-M97-03`（302 重定向到 `127.0.0.1` 拦截 + `clip_embedding` 跨白名单拦截 + `hygiene_guard` 检出合成 `opener.open`/`pickle.loads`）<br>`uv run python tools/architecture_hygiene_guard.py --check && uv run pytest tests/test_v8_architecture_hygiene_guard.py tests/test_v8_security_hardening.py -q` |
| **`PR-M97-04`** | `GAP-97-14`, `15`, `20`, `21` | **`R-GOV-03` 反作弊与诚实评测清零**：<br>1. 重写 `cli/_bench_domains.py` 4 处假绿/计数桩（`rsi`/`face v2`/`motion`/`morph`），委派真实运行器或 Fail-Closed Exit 50；<br>2. 移除 `bench/blueprint_bench.py:535,572,617-618` 全部硬编码/向上钳位指标，实现 `--mode curated` 真实加载已审批资产（0 审批 Fail-Closed Exit 20）；<br>3. 修复 `wgp_roundtrip_bench.py` 与 `wgp_roundtrip_catalog.py`（Gate B 真实跑逆向解析；默认无 `--staged-dir` 时明确标 `Tier-S` 编译器自检且不得在 HTML/摘要隐瞒 `tautological_self_check`）；修复 `wgp_geo_reward.py:365` 负向惩罚钳零；<br>4. 将 `dervgen_serving` 4 个代理服务（`face_flame_fit`/`face_parsing`/`face_delight_iclight`/`face_morph_edit`）如实降级标注 `experimental_proxy`。 | `NEG-M97-04`（破坏网格/蓝图后 `BlueprintBench` 与 `WGP-RoundTrip` 指标单调下降且失败 + `synapse bench quality --suite rsi` 拒绝 0.70/0.78 假绿）<br>`uv run pytest tests/test_blueprint_bench.py tests/test_wgp_roundtrip_bench.py tests/test_v8_canonical_bench_cli.py tests/test_v8_anticheat_purge.py -q` |
| **`PR-M97-05`** | `GAP-97-22` | **`mypy --strict` 159 错清零与真实运行期缺陷修复**：<br>1. 修复 `morph/perception.py:558` `RevolveCalibrationResult` 6 个错误参数并移除吞错 `except Exception: pass`（恢复原生 C++ 加速）；修复 `morph/_mcp_live_route_step.py:606` 误调 `write_png_rgb`；<br>2. 清零剩余全部真实类型错（`_feature_builder_prefs.py` 28 错、`face_morph_edit.py` 12 错、`neural_models.py` 12 错、`clip_embedding.py` 8 错、`_adapters/base.py:185`、`donor_probe_router.py` 等）；<br>3. 在 `pyproject.toml` `[[tool.mypy.overrides]]` 补全可选依赖并去除 `py-typecheck` 的 `\|\| true`。 | `NEG-M97-05`（单测覆盖 `morph/perception.py` 原生 C++ 构造路径不抛 `TypeError`）<br>`uv run --extra dev mypy --strict python/synapse python/dervgen_serving tools/ && uv run pytest tests/test_omnimorph_live_e2e.py -q` |
| **`PR-M97-06`** | `GAP-97-18`, `19`, `23` | **`SYN-RFC-0077` & `SYN-RFC-0078` 几何/拓扑/解析正确性修复**：<br>1. 修复 `blueprint/assembler.py` 自合并误删网格与路径穿越、`guide_project.py:500` 路径穿越、`slice_sdf.py` 512 层真执行（或显式上报实际层数）与各向异性缩放、`quad_loft.py` `.obj`/`.glb` 封口拓扑一致、`retopo_bridge.py` 传递 `guide_bundle`；<br>2. 修复 `blueprint_curator.py` 原子写与 `slot_id` 校验、`_blueprint_review_html.py` `np.maximum.at` Z-Buffer 竞态与 Markdown 审阅页 `input_image_relpaths` + CWD；<br>3. 修复 `wgp_geo/compiler.py` 菱形/自合并 `p_owner_id == c_owner_id` 删网格与 `attach_to` 脱落、`schema.py` `math.isfinite` 与缩放后 `min_wall_mm` 校验、`wgp_roundtrip_catalog.py:185-206` 删除损坏负索引的重复 OBJ 加载器改用 `load_staged_mesh_file`、清理运行期裸 `assert`。 | `NEG-M97-06`（菱形/自合并零丢网格 + `NaN`/`Inf` 蓝图拒退 + 负索引 OBJ 正确解析 + 重叠三角 Z-Buffer 确定性）<br>`uv run pytest tests/test_blueprint_*.py tests/test_wgp_geo_*.py tests/test_wgp_wave1_hardening.py -q` |
| **`PR-M97-07`** | `GAP-97-43`, `44`, `46` | **`WGP-Geo` VLM/路径穿越止血 + `operators`/`inverse_decomposer` 拆瘦 + `WGP-Calib-v1` 四重 Oracle 加固**：<br>1. 严格正则校验 `WgpGeoBlueprint.blueprint_id`（`^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$`，禁 `..`/`/`/`\`），对 `operators.py:894` `pack_relpath` 与所有写出路径强加 `.resolve().is_relative_to(root)` 沙箱；<br>2. 加固 `wgp_geo/vlm_backend.py`：强制校验并写入 `provenance(source="gemini_vlm", training_allowed=False)`（含 DSL 保留 `provenance`），为 `api_key` 加 `repr=False`，加 `read_bytes()`/timeout/`max_output_tokens` 上限，修复 `strict=True` 吞错，透传 `hollow_cavity`/`front_ink_mask`，复用统一 `google-genai` 凭证层；<br>3. 拆分 `wgp_geo/operators.py`（996 → `<=650 LOC`）与 `wgp_geo/inverse_decomposer.py`（841 → `<=650 LOC`，同时修复空掩膜崩溃、取消硬编码马克杯尺寸并在 VLM 补丁后重建 `current_params`/`ranges`），解除 `cli/_recon_wgp_geo.py:560,601` 对 `synapse.bench` 的耦合与假哈希，使 `architecture_hygiene_guard.py --check` 全面转绿；<br>4. 加固 `bench/wgp_calib_verifier.py`：Oracle 2 离线须显式标 `SKIPPED` 且 `--require-aether-oracle` 模式 Fail-Closed；Oracle 3 禁静默回退自对比并补齐 `watertight`/`signed_volume_m3`；Oracle 4 补齐体积单调性与正体积；启用 `expected_cavity_ring_area_m2` 并直接解析测试入库的 `WC01..WC10.wgp`。 | `NEG-M97-07`（VLM 返回 `blueprint_id="../../pwn"` 或 `pack_relpath="../../etc/passwd"` 必拒退 + `repr(backend)` 不含 API Key + `WGP-Calib-v1` 损坏 GLB/缺 Oracle 严格报错 + `architecture_hygiene_guard --check` 0 违规）<br>`just py-lint && uv run pytest tests/test_wgp_calib_suite.py tests/test_wgp_p1_p2_hollow_vlm_native.py -q` |

---

### Wave 2 · `M98`：跨仓契约合龙、循环依赖解耦与构建/CI 卫生（5 PRs）

| PR ID | 覆盖 GAP | 核心改动文件与内容 | 负向测试与 Tier-1 验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M98-01`** | `GAP-97-05`, `09` | **`SYN-RFC-0077` 三仓线格式对齐（`synapse` ↔ `aether` ↔ `forgekit`）**：<br>统一 `guides.v1.json` 协议标识为 **`"blueprint_guides.v1"`**，对齐 `BlueprintGrowthEngine` 5 项枚举、`ring_vertex_count=24`、`domain_category="generic_rigid"`、重复 `connector_id` 拒绝校验、`closed`/`is_closed` 与 `training_allowed` 契约，在 `wire_guard.py` 与 `verify_cross_repo_contracts.py` 注册强校验。 | `NEG-M98-01`（重复 `connector_id` / 旧 `topology_guide_bundle.v1` 拒退；联合实核 `aether` 与 `forgekit` 源码）<br>`uv run python tools/wire_guard.py --check && uv run python scripts/verify_cross_repo_contracts.py --require-siblings --json` |
| **`PR-M98-02`** | `GAP-97-04`, `45`, `47` | **`SYN-RFC-0078` 四仓合龙（`wgp` + `aether` + `forgekit` + `asset-forge`）**：<br>1. 接入 Layer 0.5 `wgp`（`wgp.geo_verifier`）替代重复校验逻辑（联动修复 `wgp#113` `NEG-BP03`/`NEG-WG06` 重复规则），统一 `@constraint`/`socket_`/`wgp_version`；<br>2. 协同 `aether` 修复 `bevel_creases` 为真切边倒角并对齐 Python 回退公式（过 `NEG-WG05`），统一 `aether` `outer_loop` vs `outer_loop_2d` 字段名；补全 `operators.py` `worker_client` 透传、精确上报混合执行后端、`aether_geo_worker_client.py` 传 `--sandbox-dir` 并防同名覆盖；替换 `gnm_v3_head`/`hair_groom_pack` 占位几何为真模块委托或 Fail-Closed；<br>3. 对齐 `asset-forge#210/#211`（`blueprintGatewayClient.ts`）与 `synapse` `WgpCompile`/`WgpDecompose`/`WgpVerify` JSON 响应契约，并在 `forgekit#523` 透传 `#550` VLM/native 开关；注册 4 仓契约守卫进 `verify_cross_repo_contracts.py`。 | `NEG-M98-02`（`asset-forge` TS 类型字段与 `synapse` CLI JSON 输出 100% 键对齐 + `aether` vs Python `bevel` 顶点/面数与容差 `NEG-WG05` 一致）<br>`uv run python scripts/verify_cross_repo_contracts.py --require-siblings --json && uv run pytest tests/test_wgp_geo_*.py -q` |
| **`PR-M98-03`** | `GAP-97-06` | **彻底打破全部残余运行期循环依赖并升级 `import_dag_guard.py`**：<br>1. 拆解 `dervgen_serving` **18 文件循环 SCC**（抽出叶模块 `_contracts.py`/`_registry.py`，消除 `adapters`/`_adapters`/`studio_adapters`/`_studio` 互引）；<br>2. 抽取 `synapse/pipeline/registry.py` 拆解 `synapse.pipeline` **11 文件循环 SCC**；拆解 `face_tex`/`mocap`/`adapters.lora` 3 组双文件循环；<br>3. 升级 `tools/import_dag_guard.py`：对 `python/synapse/` 与 `python/dervgen_serving/` **双仓执行文件级 Tarjan SCC + 动态导入扫描**，修正失实 docstring。 | `NEG-M98-03`（向 `dervgen_serving` 或同包内注入双文件循环，`import_dag_guard.py` 必以非零退出拦截）<br>`PYTHONPATH=python python3 tools/import_dag_guard.py --check && uv run pytest tests/test_v8_guard_hardening.py -q` |
| **`PR-M98-04`** | `GAP-97-07`, `09`, `23` | **Layer 2.5 边界收口、跨仓桥接修复与 `wire_guard` 全量补盲**：<br>1. 将 `synapse/morph/http_service.py` 迁入 `dervgen_serving/morph_http.py`，将 `synapse/morph/cli.py` 收归 `synapse/cli/_morph.py`；<br>2. 修复 `cli/_generate.py` 未捕参数错、`morph/schemas.py` 退出码 `20`/`50` 冲突、`cli/common.py` 掩盖 Bug 为 `10`、`scripts/run_{blueprint,wgp_roundtrip,wgp_calib}_*.py` JSON 报错；<br>3. 清理 `caelum_bridge.py` 2 处不存在符号，更新 `fulgur_bridge.py` 至 `SceneStageIR v3.0`；<br>4. `wire_guard.py` 补齐 10/10 Schema 字段对齐（含 `asset_recon_spec.v1`/`style_profile.v2.1.0`/`job_bundle` 36 Stage 枚举与 `oneOf[1]`）、`SYN-RFC-0077`/`0078`/`WGP-Calib-v1` 与 `v8.1.0` 版本守卫；`verify_cross_repo_contracts.py` 补齐 `fulgur`/`caelum-core`/`asset-vault` HMAC 校验。 | `NEG-M98-04`（`synapse` 零 `HTTPStatus` 业务路由；`morph` 门禁失败退出 `40`；10/10 Schema 变异触发 `wire_guard` 报错）<br>`uv run python tools/wire_guard.py --check --require-aether --require-style && uv run python scripts/verify_cross_repo_contracts.py --require-siblings --json` |
| **`PR-M98-05`** | `GAP-97-10` | **根部孤立配置清理、`uv.lock` Workspace 锁定与 CI 修复**：<br>1. 删除 5 份零 C++/Bazel 孤立根配置（`.bazelversion`/`.bazelignore`/`.clang-format`/`.clang-tidy`/`CPPLINT.cfg`）及无用 `pybind11`；<br>2. 刷新 `uv.lock`（消除 `7.2.0` vs `8.0.0` 漂移）并将 `python/pyproject.toml`（`dervgen-serving`）纳入根 `uv` workspace 共享锁文件，升级 `aether-py` 下限；<br>3. 修复 `.github/workflows/ci.yml`：移除已删除 `tools/data-inspector` Job 3/4，将 `python/dervgen_serving` 纳入 `mypy --strict`，补充 `ruff format --check`、`architecture_hygiene_guard`、`sync_ruff_ssot` 与 `audit_doc_alignment`。 | `NEG-M98-05`（`uv lock --check` 通过；`ci.yml` 零引用已删除路径）<br>`uv lock --check && just py-lint` |

---

### Wave 3 · `M99`：机械拆分清偿与代码/脚本/数据/测试全量去冗余（5 PRs）

| PR ID | 覆盖 GAP | 核心改动文件与内容 | 负向测试与 Tier-1 验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M99-01`** | `GAP-97-25`, `23` | **彻底清偿 9 组 45 文件（18.8k LOC）机械拆分债**：重构 `_parity/part_*`、`_verification/part_*`、`_gdrive/part_*`、`_staging/part_*`、`_motion_runner/part_*`、`morph/_benchmarks_*`、`morph/_controller_*`、`pipeline/_v2a_*`、`training/_feature_*` 为领域内聚模块，剥离 88 处库内 `print()`，删除 `pyproject.toml:187-193` 7 条豁免。 | `NEG-M99-01`（`architecture_hygiene_guard` 禁 `part_\d+.py` / `_core_\d+.py` 机械切块文件名）<br>`just py-lint && uv run pytest tests/test_v8_guard_hardening.py tests/test_omnimorph_controller_and_benchmarks.py -q` |
| **`PR-M99-02`** | `GAP-97-34`, `35`, `36`, `37` | **四大公共底座收口（`synapse.io` / `render_core` / `viewer.report_kit` / `bridge.http_json`）**：迁移 9 裸 GLB、9 裸 OBJ、7 裸 PNG、26 裸 SHA-256、重复线框加载至 `synapse.io`；13 套手写软光栅（含 `wgp_calib_report.py`）收口至 `render_core.rasterizer`；13 文件 16+ HTML/MD 生成器收口至 `synapse.viewer.report_kit`；23 个 HTTP/`google-genai` 调用方收口至 `synapse.bridge.http_json` + 统一凭证层。 | `NEG-M99-02`（`hygiene_guard` 禁 `synapse.io` 外手写 `0x46546C67`/`\x89PNG`；报告全量回归）<br>`just py-lint && uv run pytest tests/test_v8_shared_io_and_wire_codec.py tests/test_wgp_calib_suite.py -q` |
| **`PR-M99-03`** | `GAP-97-26`, `08`, `37` | **退役遗留垫片、清理死模块与收敛重复几何算子**：迁移脱离 15 个 `synapse.recon.*` 动捕垫片、`vg_bridge.py`/`render_core/backend.py`/`_png_stdlib.py`/`_license_guard.py` 并删除废弃垫片；接线或删除 8 个零生产调用方模块；收敛重复 `compute_normals`(9x)、Chamfer(6x)、`QuadLoft`(2x)、轮廓追踪(2x)与 18 基础体素。 | `NEG-M99-03`（`pytest -W error::DeprecationWarning` 内部零自触发弃用警告）<br>`uv run pytest tests/test_v8_mocap_package_split.py tests/test_geometry_tier0.py -q` |
| **`PR-M99-04`** | `GAP-97-24`, `38` | **脚本瘦身、`justfile` 统一与 Top-12 Python 巨石拆分**：下沉 27 巨石脚本（16.2k LOC）业务逻辑至 `python/synapse/`，压降 `scripts/` 至 `<5k LOC`（移除 `dev_preview_viewer.py` 常驻服务）；折叠 `justfile` 42 条评测配方（含 `wgp-calib-verify`）与 24 个 `run_*` 脚本至 `synapse bench <domain>`，退役 FaceTexBench-v1；拆分 Top-12 Python 巨石与 `_execute_live_route_step`（729L），为 `loc_entropy_ratchet.json` 启用**自动单向收紧检查**。 | `NEG-M99-04`（棘轮零宽松余量、Top-12 均 `<=800 LOC`、脚本 `<=250 LOC`）<br>`just py-lint && uv run pytest tests/test_td04_module_splits.py tests/test_v8_canonical_bench_cli.py -q` |
| **`PR-M99-05`** | `GAP-97-39`, `40` | **数据/清单/Colab 脚本去重与测试套件归并瘦身**：删字节重复 `gt_asset_catalog.json` 与重复 OmniMorph GLB；清 13,760 LOC 过时 `ef88dd5` mock 转储与 FaceTexBench-v1 配置；合并 3 份重叠资产清单；退役 3 份过时 `workenv/google-colab/*.sh`；建 `tests/_helpers/` 并归并 74 份里程碑命名测试至业务域套件。 | `NEG-M99-05`（全量 `pytest` 通过数不降、执行耗时下降、资产清单零重复）<br>`uv run pytest tests/ -m "not slow and not gpu_smoke" -q` |

---

### Wave 4 · `M100`：文档权威 SSOT 纠偏、交付手册修复与知识瘦身（4 PRs）

| PR ID | 覆盖 GAP | 核心改动文件与内容 | 负向测试与 Tier-1 验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M100-01`** | `GAP-97-27`, `28`, `29` | **P0 线格式 SSOT 纠错、RFC 状态三方对齐与 `audit_doc_alignment` 入门禁**：修复 `WIRE_CONTRACTS.md`（4/9 `ExitCode` 名、`WorldNormal=[0,0,1]`、`StyleProfile v2.1.0` `ambient_ratio=0.2`、10 Schema）；修正 `archive/plans/` 剩余 4 篇 `active` 计划为 `superseded`，对齐 7/13 `SYN-RFC-*` 三处 `rfc_status`；按 `R-GOV-05` 规范目录或适配 `NEG-211-01`（`ALIGNMENT_EMPTY_ROOT`）使 `audit_doc_alignment.py --root . --strict` 全绿，并将其与 `check_doc_links.py` 纳入 `just py-lint`。 | `NEG-M100-01`（`tests/test_wire_contracts_doc_sync.py` 机械校验 `ExitCode` 名与 `WorldNormal` 默认值对齐代码）<br>`python3 ../all-overview/scripts/audit_doc_alignment.py --root . --strict && python3 scripts/check_doc_links.py` |
| **`PR-M100-02`** | `GAP-97-30`, `48` | **同步顶层活文档与 `CHANGELOG.md` + 彻底修复 `SYN-RFC-0078` 交付手册**：<br>1. 同步 `README.md`/`ARCHITECTURE.md`/`AGENTS.md`/`CHANGELOG.md`（补齐 `#524–#550`、补齐 `v4.2.0..v8.0.0` 对比链接、修复 `L122` 路径）/`synapse-overview/SKILL.md` 至真实指标（36 Stage / 35 处理器、41 Serving 适配器、10 Schema、298 测试文件、48 配方、`StyleProfile v2.1.0`）；<br>2. 修复 `docs/SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md`（与 `benchmarks/wgp_roundtrip_bench/README.md`、`PLAN-WGP-CALIB-VERIFICATION-SUITE.md`、`benchmarks/wgp_calib_v1/README.md`）全部 8+ 处错误 CLI/HTTP/DSL 示例、Oracle 阈值（`1.2 mm/2.0%`）与自对比说明，统一 `SYN-RFC-0077`/`0078` 手册 `forgekit` 层级与 `created_date`。 | `NEG-M100-02`（单测提取 `SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md` 内 `.wgp` 示例过 `parse_wgp_geo_dsl` + 扩展 `test_profiles_doc_sync.py` 校验 Stage/Schema/Adapter 计数）<br>`uv run pytest tests/test_profiles_doc_sync.py -q && python3 scripts/check_doc_links.py` |
| **`PR-M100-03`** | `GAP-97-31`, `33`, `41` | **归档 11 篇滞留文档并将 `IMPLEMENTATION_PLAN.md` 从 184 KB 瘦身至 `<15 KB`**：归档 `DESIGN_DATA_INSPECTOR.md`/`DESIGN_SYSTEM_ENHANCEMENT.md`/`AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md`/`REVIEW-PR414..469.md`/`PLAN-WGP-GEO-AND-ROUNDTRIP-BENCH.md`/`PLAN-WGP-CALIB-VERIFICATION-SUITE.md` 至 `docs/archive/`；删除 `docs/ARCHITECTURE.md` 桩；更新 `PLAN-BLUEPRINT-SLICE-GROWTH-AND-ASSEMBLY.md`；将 `IMPLEMENTATION_PLAN.md` 瘦身至 `<15 KB`；修复 `RETIREMENT-DATA-INSPECTOR.md`、`docs/archive/README.md`、`plans-and-audits-index.md:23` 断锚。 | `NEG-M100-03`（`IMPLEMENTATION_PLAN.md < 15,360 B`、`docs/` 根部零已归档/退役文档）<br>`python3 ../all-overview/scripts/audit_doc_alignment.py --root . --strict && python3 scripts/check_doc_links.py` |
| **`PR-M100-04`** | `GAP-97-32`, `33`, `42` | **清理 Colab 危险指南、去重指南/Skill 并补齐缺失覆盖**：将 39.5 KB `google-colab-environment/SKILL.md` 改为 `<3 KB` 薄指针；修复 `workenv/google-colab/{README.md,io_spec.md}`（删 `tools/data-inspector` 编译与幻觉依赖、统一 `WorldNormal` 与 E5/E6/E7、清 `yanglei`）；替换退役 `caelum.camera.fgpp_exporter`；去重 ReconBench/FaceTexBench 3 份 SOP；补齐 3 个 benchmark `README.md` 与 `synapse-serving`/`synapse-blueprint-wgp-geo`/`synapse-mocap-hymotion` Skills；归一化 `snake_case` 标签并清 `h:/dervgen/...`。 | `NEG-M100-04`（全局 grep 零命中 `caelum.camera.fgpp_exporter`/`tools/data-inspector/native`/`h:/dervgen/`/`yanglei`）<br>`python3 ../all-overview/scripts/audit_doc_alignment.py --root . --strict && python3 scripts/check_doc_links.py` |

---

### Wave 5 · `M101`：核心 Serving Worker 补齐、真实 `Tier-G` 基线与 `v8.1.0` 封板（3 PRs）

| PR ID | 覆盖 GAP | 核心改动文件与内容 | 负向测试与 Tier-1/GPU 验收命令 |
| :--- | :--- | :--- | :--- |
| **`PR-M101-01`** | `GAP-97-20`, `21` | **补齐优先核心 Serving Worker 与修复 `refine/` 接线**：补齐 `trellis2`/`couture_synth`/`diffusion_renderer` Worker 或原生适配，落真 `VRAMBudgetManager` 卸载钩子；修复 `refine/pipeline.py:503-532` 与 `dervgen_serving` 服务名/输出契约并取消静默吞错。 | `NEG-M101-01`（`refine/pipeline.py` 断链 Fail-Closed Exit 30 + VRAM 3 轮 LRU 达标）<br>`uv run pytest tests/test_serving_parity_gpu.py tests/test_v8_refine_mitsuba_mujoco.py -q` |
| **`PR-M101-02`** | `GAP-97-21`, `15` | **Colab L4/A100 真实 `Tier-G` 基线入库与 `DecontamLock` 扩展**：实跑 `E1`/`E6`/50-scene、`WGP-RoundTrip-Bench` 真实 GDrive GT 回放（`--staged-dir`）、`WGP-Calib-v1 --require-aether-oracle` 与 `BlueprintBench` 人工审批集，入库首批真实 `Tier-G` 基线；将 `blueprint-bench-v1`/`wgp-roundtrip-bench-v1`/`wgp-calib-v1` 纳入 `decontam_simhash.lock.json`。 | `NEG-M101-02`（`verify_decontam_lock` 覆盖全部 7 大基准 + `Tier-G` 基线严禁 `is_synthetic_fixture=true`）<br>`uv run python scripts/verify_decontam_lock.py --json && uv run python tools/architecture_hygiene_guard.py --check` |
| **`PR-M101-03`** | 全部收口 | **跨仓联调签收与 `synapse v8.1.0` / `dervgen-serving v1.1.0` 封板**：在 `ubuntu24` 全绿跑通全部 8 项静态/类型/跨仓/文档门禁及 `foundary`（含 `clip_embed` + Bearer Auth）↔ `render-farm` ↔ `asset-vault` ↔ `forgekit`/`asset-forge` 实仓验证，签发 `v8_1_signoff_report.json` 并归档本计划。 | 全部 8 项门禁 100% 退出 `0`，零跳过、零 `\|\| true`。 |

---

## 4. 风险控制与防反弹铁律

1. **防门禁失效**：`PR-M97-01` 完成后，`just py-lint` 与 `.github/workflows/ci.yml` 强制串行执行 6 项守卫（`ruff check`/`ruff format --check`/`import_dag_guard`/`architecture_hygiene_guard`/`wire_guard`/`sync_ruff_ssot`），外加无 `|| true` 的 `py-typecheck` 与 `audit_doc_alignment --strict`，永久禁止尾部 `import?` 静默覆盖。
2. **防巨石与机械拆分反弹**：`PR-M99-01` / `PR-M99-04` 启用 `loc_entropy_ratchet.json` 单向自动收紧与 `part_\d+.py` / `_core_\d+.py` 机械切块文件名禁令。
3. **跨仓合龙顺序**：`PR-M98-01`（`aether`/`forgekit` `blueprint_guides.v1`）与 `PR-M98-02`（`wgp`/`aether`/`forgekit`/`asset-forge` `WGP-Geo`）严守“底层契约仓优先 → 中间 `synapse` 消费 → 上层 `forgekit`/`asset-forge` 同步”顺序，由 `verify_cross_repo_contracts.py --require-siblings` 统一收口。

---

## 5. 执行封板台账 (`Release v8.1.0` / `dervgen-serving v1.1.0`)

- **工程与门禁交付状态**：全部 **5 Waves / 24 原子 PRs（`#551–#575`）** 已合入 `main`，`synapse v8.1.0` / `dervgen-serving v1.1.0` 签收报告落盘于 [`data/baselines/v8_1_signoff_report.json`](../../../data/baselines/v8_1_signoff_report.json)。
  - **Audit & Plan**: `#551`
  - **Wave 1 (`M97`, 7/7)**: `#552` (`PR-M97-01`), `#554` (`PR-M97-02`), `#555` (`PR-M97-03`), `#556` (`PR-M97-04`), `#557` (`PR-M97-05`), `#558` (`PR-M97-06`), `#553` (`PR-M97-07`)
  - **Wave 2 (`M98`, 5/5)**: `#563` (`PR-M98-01`), `#564` (`PR-M98-02`), `#565` (`PR-M98-03`), `#566` (`PR-M98-04`), `#567` (`PR-M98-05`)
  - **Wave 3 (`M99`, 5/5)**: `#568` (`PR-M99-01`), `#569` (`PR-M99-02`), `#570` (`PR-M99-03`), `#571` (`PR-M99-04`), `#572` (`PR-M99-05`)
  - **Wave 4 (`M100`, 4/4)**: `#559` (`PR-M100-01`), `#560` (`PR-M100-02`), `#561` (`PR-M100-03`), `#562` (`PR-M100-04`)
  - **Wave 5 (`M101`, 3/3)**: `#573` (`PR-M101-01`), `#574` (`PR-M101-02`), `#575` (`PR-M101-03`)
- **诚实声明 (`R-GOV-03`)**：本地与跨仓静态/类型/DAG/安全/契约/防污染/文档门禁已 100% 实测通过（`Tier-C` / `L2` 签收）；云端 **Colab L4/A100 实卡 `Tier-G` GPU 基线**（`E1`/`E6`/50-scene、`WGP-RoundTrip-Bench --staged-dir`、`WGP-Calib-v1 --require-aether-oracle` 与 `BlueprintBench` 人工审批集）严禁在 CPU 伪造，已以 `pending_gpu_runtime` 明确登记于 [`v8_1_signoff_report.json`](../../../data/baselines/v8_1_signoff_report.json) 待实卡运行回填。

---
name: world-reverse-orchestrator
description: "RFC 0095 v1.2 逆向世界构建总控编排技能。统一调度语料编码清洗、原画多模态锚定、双遍时态隔离状态机抽取、C++20 StateLedgerValidator 校验与防作弊往返重建评测，最终输出 WorldPackage 与多媒介投影。"
---

# World Reverse Orchestrator (`1+5` 总控)

## 1. 适用范围与激活条件
- 将网文长篇（`.txt` / `.epub` / `.md`，支持 `UTF-8-SIG` / `UTF-8` / `UTF-16` / `GB18030`）、剧本（`.fountain`）与人物/场景原画（`.png` / `.jpg`）逆向反编译为四层全息 `WorldPackage`、全书结构 (`BookStructure`) 与逐章因果大纲 (`ChapterOutlineBook`)，并投射多媒介产物。
- 若核心诉求为“全书级结构提取 + 逐章大纲积累 + 无剧透分档小说内容还原”，优先组合或委派 **`reverse-fullbook-outline`**（`synapse.reverse.fullbook` CLI，已按 `ADR-0265-01` 迁移至 `synapse`）。
- 调度顺序遵循单向依存 DAG：本总控仅负责阶段编排、工件落盘交接与硬门禁检查，不绕过专职子技能重写底层规则。

## 2. 四阶段标准流水线 (Stage 1–4)

| 阶段 | 责任模块 / 技能 | 核心输入 | 必需落盘产物 | 硬门禁 / 退出条件 |
|---|---|---|---|---|
| **Stage 1 · 确定性预处理** | `synapse.reverse.ingest_corpus` + `ingest_art` | 原始小说文件、原画目录 | `clean_chapters.json`、`ad_audit.jsonl`、`art_manifest.json` | 零丢字解码；`density_score >= 0.38` 走 `full_extract`，`< 0.38` 走 `compact_trace`；严禁出现 `CopyrightIsolationError` |
| **Stage 2 · Pass 1 基座解译** | `reverse-concept-art` → `reverse-lore-and-rules` | `art_manifest.json`、高密度设定章 | `visual_anchors.json`、`world_substrate.json`（含 L1 `effective_span`）、L2 `entities.json` | 7D 本体键齐备；L1 无 L2/L3/L4 前向引用 (`INV-095-01`)；图文分歧保留为 `VISUAL_TEXT_MISMATCH` |
| **Stage 3 · Pass 2 状态机与审计** | `reverse-narrative-and-beats` → `reconstruct-and-audit` | 滚动 `ContextSlice` (`<= 16K tokens`)、Pass 1 表 | `state_ledger.json`、`entity_resolution_log.jsonl`、`retcon_overrides.json`、`evidence.jsonl` | 通过 C++20 `StateLedgerValidator` (`0` 未豁免冲突)；`prose_ratio <= 0.35`；`quote <= 120` 字符 |
| **Stage 4 · 往返验收与投影** | `rebuild_eval.py` → `project-screenplay-storyboard` | `WorldPackage`、`ContextSlice`、原章盲测集 | `rebuild_report.json`、`screenplay.fountain`、`storyboard_cinematography.json`、`storyboard_refs.json` | 过 `CHEAT_CONTEXT_LEAK` (`8-gram <= 5%`) 与 `CHEAT_PROSE_BLOAT`；跨族评审 `>= 0.85`；`0` 越轴 / `0` 跳切 |

## 3. 工件流与并发断点续跑
1. Pass 2 每 25 章调用 `StateMachine.save_checkpoint()` 固化状态快照，禁止全书重跑覆盖已审定 `retcon_overrides.json`。
2. `export_asset_vault_records(world_package, corpus_result, fountain_text)` 同步生成符合 `asset-vault` Schema 的五类登记载荷（`world_package`、`world_settings`、`character_profiles`、`novel_chapters`、`screenplay_fountain`），与 `kalpa` 的 `WgpVisualAnchor`（`effective_span: [start, end]` 二元组）严格兼容。

## 4. 常用 CLI / Python / MCP 入口
```bash
# 在 synapse 仓库运行 Tier 0 四原型合成包全量门禁（< 15s）
PYTHONPATH=python python3 -m synapse.reverse.bench --tier 0 --strict

# 含 Tier 1–3 本地真实长篇清单核验（lotm, arcana, mortal, soulland）
PYTHONPATH=python python3 -m synapse.reverse.bench --tier all --corpus lotm,arcana,mortal,soulland --strict

# RFC 0104 全书结构与逐章大纲抽取 / 底向上世界设定蒸馏 / 重构 / 评估
PYTHONPATH=python python3 -m synapse.reverse.fullbook extract --corpus <path> --out <dir> --provider <provider>
PYTHONPATH=python python3 -m synapse.reverse.fullbook distill --structure <dir>/book_structure.json --outlines <dir>/chapter_outlines.json --out <dir>
```
- 形式化状态账本校验：`PYTHONPATH=python python3 -m synapse.reverse.bench --tier 0 --strict`（或经 `anima` / `synapse.reverse.state_machine` 校验状态账本）。

## 5. 异常阻断与恢复策略
- **`CorpusEncodingError`**：检查输入字节序 BOM 或混合编码行，严禁 `errors="ignore"` 吞字；先隔离损坏章节再继续。
- **`RuntimeWarning` / Schema 校验报错**：确认通过 `synapse.reverse._schema_validation.load_schema_validator()` 加载双版本兼容校验器（兼容 `jsonschema 4.10` 与 `4.26+`），不得直接硬编码 `RefResolver`。
- **`StateLedgerValidator` 报错**：优先交给 `reconstruct-and-audit` 对照 `evidence.jsonl` 区分 `extraction_gap`（补抽）与 `author_retcon_accepted`（写豁免），严禁删除场景掩盖错误。

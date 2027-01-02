---
name: reverse-fullbook-outline
description: "RFC 0104 全书结构提取、专有概念渐进积累（concept_glossary）与无剧透 3 档分章重构编排技能。调度 BookStructure / ChapterOutlineBook、<=16K 滑动记忆滚动抽取与 5 维可恢复性验收，无原文依赖还原小说主干。"
---

# Reverse Full-Book Outline & Reconstruction (`RFC 0104`)

## 1. 核心定位与适用场景
- 对超长篇小说（`.txt` / `.md` / `.epub`）执行端到端 **全书结构 (`BookStructure`) + 逐章因果大纲 (`ChapterOutlineBook`)** 提取，并在**零原文接触**前提下按 `compact` / `standard` / `full` 三档体量无剧透还原章节正文。
- 面向长线伏笔与早期稀疏世界观设定（如早期章节仅一笔带过的「海盗将军」「四海盗王者」「序列9」等专有概念），强制启用 `extract_concept_candidates()` 与 `concept_glossary[].progressive_facts[]` 渐进累计表，杜绝被后续重构改写成泛化表达。

## 2. 四阶段标准工作流 (`extract -> distill -> reconstruct -> eval -> export`)

1. **Extract · `<=16K` 滑动记忆滚动全书抽取 (`synapse.reverse.fullbook extract`)**
   - Stage A 识别多标签题材 Profile (`western_occult` / `kingdom_magitech` / `scifi_cosmic` / `infinite_flow` / `xianxia_cultivation`) 并启用词法防火墙，避免修仙词缀污染魔导/科幻文本；支持 `--genre-profile` 显式覆写。
   - 预清洗广告与分卷，每章构造 4 层受限工作记忆（宏大骨架 A / 近 1–2 章滑窗与活跃实体 B / `O(|chapter|)` 命中概念切片 C / 当章原文 D），硬约束峰值 `<= 16,000 tokens`。
   - 增量合并专有概念阶段（`seed_mention -> partially_explained -> core_pillar -> promoted_to_entity_or_rule`），标注 `canonical_group` 与 `sub_kind`（拆分技术典籍/功法/圣典/梗书名），单调追加 `{chapter, fact}`。
   - 收尾自动运行底向上世界设定蒸馏器 (`distill_world_setting()`)：自动推导 `ontology_7d`、`growth_tracks[]`、`versioned_rules[]`、`numerical_invariants[]` 及无显式分卷作品的软 `macro_epochs[]`。
   - 每 10 章原子 `os.replace` 落盘 `checkpoints/checkpoint.json`，支持 `--resume` 哈希一致续跑与 `--retry-failed` 单章恢复，且产出强制满足 `compression_ratio <= 0.35`。
2. **Distill · 独立底向上世界设定重编译 (`synapse.reverse.fullbook distill`)**
   - 支持对已有 `book_structure.json` + `chapter_outlines.json` 秒级离线重蒸馏世界设定（不重跑 LLM），可选 `--corpus` 补抽货币汇率/定量锚点。
3. **Reconstruct · 无剧透三档重构 (`synapse.reverse.fullbook reconstruct`)**
   - 严格通过 `build_outline_reconstruction_context(k)` 回放 `< k` 状态机并将 `concept_glossary[].progressive_facts` 截断至 `<= k`，自动生成未来剧透黑名单 (`forbidden_spoilers`)。
   - 支持 `--tier compact`（450–900 字）、`standard`（1,000–2,000 字，默认）、`full`（2,200–3,500+ 字 + `StyleGenome` + 尾段衔接），并触发失真专有名词/锚点修复轮 (`repair_triggered`)。
4. **Eval · 5 维客观核验 (`synapse.reverse.fullbook eval`)**
   - `FactualAnchorRecall >= 0.95` & `CanonicalConceptRecall >= 0.95`（拒绝泛化改写）、`CausalEventCoverage >= 0.80`、`HookContinuity >= 0.80`、`SpoilerFreeScore == 1.0`、`TierLengthCompliance`，以及异族裁判 `validate_judge_isolation`。
5. **Export · 多模态与仓库桥接 (`synapse.reverse.fullbook export`)**
   - 生成 `book_structure.md`、`chapter_outlines.md`、`world_bible.md`，通过 `project_structure_and_outlines_to_world_package()` 投射 RFC 0095 `WorldPackage` 接受 `synapse.reverse.state_machine` / `anima` 状态账本校验，并导出 `asset_vault_records.json` 兼容 `030` 清单。

## 3. 多后端配置与安全铁律 (`NEG-148-02`)
- `llm_backend.py` 严格零三方依赖（纯 Python 标准库）：支持 `offline`、`openai` / `deepseek` / `foundry` / `vllm`（OpenAI 兼容 HTTP + `400 response_format` 回退）、`gemini` REST、以及 `claude` / `codex` 无头 CLI。
- API 密钥仅通过 `--api-key-env` 注入环境变量名，严禁明文密钥落入参数、快照、报告或报错日志。

## 4. 常用 CLI 示例
```bash
# 1. 分卷断点提取（使用本地 Foundry/OpenAI 兼容端或 claude/codex CLI 或 offline）
PYTHONPATH=python python3 -m synapse.reverse.fullbook extract \
  --corpus /path/to/novel.txt --out /tmp/work_out --volume 1 --chapters 1-213 \
  --provider openai --model gpt-4o --api-key-env OPENAI_API_KEY --resume

# 2. 按 standard 档无原文重构第 1-20 章
PYTHONPATH=python python3 -m synapse.reverse.fullbook reconstruct \
  --structure /tmp/work_out/book_structure.json \
  --outlines /tmp/work_out/chapter_outlines.json \
  --out /tmp/rebuilt_out --tier standard --chapters 1-20 --provider openai --api-key-env OPENAI_API_KEY

# 3. 执行 5 维可恢复性与零剧透门禁评估
PYTHONPATH=python python3 -m synapse.reverse.fullbook eval \
  --structure /tmp/work_out/book_structure.json \
  --outlines /tmp/work_out/chapter_outlines.json \
  --rebuilt-dir /tmp/rebuilt_out --tier standard --chapters 1-20 --enforce-tier-bounds

# 4. 导出 Markdown 全书结构/大纲文档、WorldPackage 及 Asset-Vault 记录
PYTHONPATH=python python3 -m synapse.reverse.fullbook export \
  --structure /tmp/work_out/book_structure.json \
  --outlines /tmp/work_out/chapter_outlines.json \
  --out /tmp/export_out

# 5. 对既有产物单独执行底向上世界设定蒸馏 (Ontology 7D / GrowthTracks / VersionedRules / Invariants / Soft Epochs)
PYTHONPATH=python python3 -m synapse.reverse.fullbook distill \
  --structure /tmp/work_out/book_structure.json \
  --outlines /tmp/work_out/chapter_outlines.json \
  --out /tmp/distill_out
```

## 5. 合规与防泄露禁忌 (`INV-095-12`)
- **严禁将受版权保护的商业小说原文、全量大纲或重建长文提交至 Git 仓库**；所有真书压测产物（如《诡秘之主》验证报告数据）一律留在 Git 外工作目录或会话 Scratch 目录下。

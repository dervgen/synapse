---
name: reconstruct-and-audit
description: "RFC 0095 v1.2 无原文往返小说重建与形式化审计技能。在 CHEAT_CONTEXT_LEAK 与 CHEAT_PROSE_BLOAT 双守门下依据 ContextSlice 重建章节，并甄别抽取漏边、原著吃书 (retcon_overrides.json) 与图文矛盾。"
---

# Reconstruct and Audit

## 1. 防作弊往返小说重建闭环 (`INV-095-07`, `INV-095-13`)
1. 调用 `build_context_slice()` 构造待测章之前的无剧透状态切片 + 本章浓缩 `beats[]`；生成器与裁判模型必须满足 `validate_judge_isolation(generator_family, judge_family)` 异族隔离。
2. 执行 `rebuild_eval.evaluate_rebuild(..., judge_fn=..., repeats=3)`：
   - 先过 `check_context_leak()`（`8-gram` 重叠度 `<= 5%`，否则抛 `CHEAT_CONTEXT_LEAK`）；
   - 再过 `check_prose_bloat()`（`prose_ratio <= 0.35` 且单句 `beat.action <= 120`，否则抛 `CHEAT_PROSE_BLOAT`）；
   - 默认运行 `repeats=3` 取 `l_sem` 中位数，区分 `eval_mode == "llm_judge_median"` 与回归哨兵 `"deterministic_rubric"`。

## 2. 形式化状态账本校验 (`synapse.reverse.state_machine` / `anima`)
- 将完整 `WorldPackage` 送入 `synapse.reverse.state_machine` 校验流水线（或执行 `PYTHONPATH=python python3 -m synapse.reverse.bench --tier 0 --strict`），逐条审查八大错误码：
  - `POSTMORTEM_ACTION`（已死亡实体在无复活事件情况下行动/领便当后发言）
  - `INVENTORY_PHANTOM_USE`（使用未入袋、已销毁 `kDestroyItem` 或未装配的唯一道具）
  - `INVENTORY_NEGATIVE_STOCK`（消耗品 `multiplicity == "fungible"` 扣除超余额或唯一品双持）
  - `SLOT_CAPACITY_EXCEEDED`（装配槽位超出 `capacity` 或类型不匹配 `accepted_kinds`）
  - `EPISTEMIC_MASK_LEAK`（未揭示 `persona_id` 或已通过 `kForgetSecret` 遗忘秘密的误引用）
  - `ZONE_TELEPORT`（同章缺失中间 `kMoveZone` 路径或 `from` 不连续）
  - `RULE_EPOCH_MISMATCH`（在 `present` 场景引用的 L1 规则超出其 `effective_span`）
  - `FLASHBACK_ANCHOR_INVALID`（`kFlashback` 缺失 `anchor_discourse_index` 或指向未来）

## 3. 吃书裁决与自检 (`retcon_overrides.json`)
- 对照 `evidence.jsonl` 原文片段逐条分流告警：
  - **`extraction_gap`**：Pass 2 漏抽了中间事件（如换装/购买/移区）→ 退回 `reverse-narrative-and-beats` 补齐，**不可写豁免**；
  - **`author_retcon_accepted` / `intentional_unreliable_narrator`**：原著确实前后矛盾或故意欺骗叙事 → 登记 `retcon_overrides.json` 并附页码证据；然后重跑 `PYTHONPATH=python python3 -m synapse.reverse.bench --tier 0 --strict` 确认净告警归零。

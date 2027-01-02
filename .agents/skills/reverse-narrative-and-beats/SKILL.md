---
name: reverse-narrative-and-beats
description: "RFC 0095 v1.2 Pass 2 滚动状态机叙事抽取技能。在 <= 16K tokens 无剧透 ContextSlice 约束下标注 temporal_mode、执行 4 路实体消歧，并抽取压缩 Beat (<= 120 字符) 与 StateDelta。"
---

# Reverse Narrative and Beats

## 1. 滚动状态机与无剧透切片 (`INV-095-07`)
- 逐章按 `discourse_index` 消费原文切片时，只能读取 `StateMachine.build_context_slice(target_chapter=k)` 返回的 `<= 16K tokens` 历史状态窗口。
- 严禁把第 `k+N` 章揭示的马甲真相、尚未取得的道具或未生效的高阶法则预先写入第 `k` 章人物知识集 (`knows`)。

## 2. 四路实体消歧决策矩阵（严禁编辑距离盲合）

| 判定标签 | 语义条件 | `StateLedger` 处理动作 | 示例 |
|---|---|---|---|
| `SAME_PERSONA` | 同一实体同一外显身份指代（简称/尊称/绰号） | 归并至现有 `entity_id + persona_id` | “韩少侠” → `char_han / p_han` |
| `SAME_ENTITY_DIFFERENT_PERSONA` | 同一实体的隐匿马甲或跨界化名，在未知前对外独立 | 挂接同一 `entity_id` 下新增 `persona_id`，写 `kGrantPersona` / `kRevealPersona`（仅已知者可见） | 克莱恩 ↔ 格尔曼·斯帕罗 ↔ 愚者 |
| `DISTINCT_ENTITY_IMPERSONATION` | A 实体顶替 B 实体身份行事（原主另有独立生命线） | 保留两个独立 `entity_id`，在 `personas[]` 填 `impersonating_entity_id` | 韩墨假借已故挚友“周平”之名 |
| `DISTINCT_ENTITY` | 姓名近似但完全无关的两个独立实体 | 新建独立 `entity_id`，写入 `entity_resolution_log.jsonl` | 兄弟/同姓门人 |

## 3. 时态隔离与状态增量抽提 (`INV-095-14`)
1. 每个场景必须显式标注 `temporal_mode`: `"present" | "flashback" | "dream_hypothetical" | "unreliable_claim"`。
2. 仅 `present` 推进客观 `StateLedger`；`flashback` 必须带有效 `anchor_discourse_index < current_discourse_index` 且禁止改变当前死亡/持有/空间主状态；`dream_hypothetical` 与 `unreliable_claim` 仅限人物信念追踪 (`epistemic_beliefs`)。
3. **增量动词集**：优先使用 `kMoveZone`（填 `from_zone_id`/`zone_id`）、`kAddItem`、`kConsumeItem`、`kEquipSlot`、`kUnequipSlot`、`kDestroyItem`、`kLearnSecret`、`kForgetSecret`、`kRevealPersona`、`kDie`、`kResurrect`。

## 4. 信息密度与引文红线 (`INV-095-05`, `INV-095-13`)
- 单条 `beat.action <= 120` 字符；整章抽取动作与台词摘要 `prose_ratio <= 0.35`（相对于原章字符数）；`evidence.quote <= 120` 字符（严禁整段粘原文逃避压缩）。

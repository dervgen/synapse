---
name: reverse-lore-and-rules
description: "RFC 0095 v1.2 Pass 1 世界基座抽取技能。从高密度设定章与 VisualAnchor 提取 L1 世界法则（带 effective_span）、空间拓扑与 L2 复合可成长实体（multiplicity/slots/PersonaBinding）。"
---

# Reverse Lore and Rules

## 1. 职责与调度时机
- 在 Stage 2 读取经 `ingest_corpus` 标记为 `route == "full_extract"`（`density_score >= 0.38`）的章节与 Stage 2 原画 `VisualAnchor[]`，抽取出 L1 世界基座与 L2 复合可成长实体初表。

## 2. L1 世界法则版本化规范 (`INV-095-03`)
1. **单向依赖红线 (`INV-095-01`)**：L1 只记录本体 `ontology_7d`、纪元 `epochs[]`、空间拓扑 `zones[]` 与 `versioned_rules[]`，严禁直接引用 L2 具体人物 ID、L3 场景 ID 或 L4 镜头 ID。
2. **禁止覆盖旧纪元**：当剧情进入新地图或发生范式颠覆（如从经典以太假设升级至波动相位方程），必须为旧规则闭合 `end_chapter` 与 `superseded_by`，再新增高阶规则条目；每个规则必须包含：
   - `rule_id`、`category`（如 `cultivation`、`physics_axiom`、`social_contract`）、`formal_expr`、`effective_span: { epoch_id, start_chapter, end_chapter }`、`evidence_ids[]`。

## 3. L2 复合实体建档 (`INV-095-02`, `INV-095-11`)

| 字段 | 用途 | 常见反例（禁止） |
|---|---|---|
| `multiplicity` | 严格区分 `"unique"`（唯一主角/神器）与 `"fungible"`（聚灵丹/灵石等堆叠耗材） | 把可消耗丹药建为唯一实体或把灵魂绑定法宝按堆叠数量处理 |
| `growth_tracks[]` | 记录多维成长阶梯（境界、魔导环、战阶），供状态机审计跨阶跳跃 | 把“四阶→七阶”写进一次性自由文本备注 |
| `slots[]` | 定义有容量限制的装备/魂环/记忆槽位（`slot_id`, `accepted_kinds[]`, `capacity`） | 只写 `inventory[]` 导致无限挂载超越上限 |
| `personas[]` | 每个身份面具绑定 `persona_id`、`display_name`、`known_by_default`，跨体伪装必填 `impersonating_entity_id` | 将“愚者”“世界”“周明瑞”混为一个扁平 `aliases[]` 字符串数组 |

## 4. 自检命令与产物校验
- 导出后的 `layer_1_substrate` 与 `layer_2_entities` 必须能直接通过 `merge_world.merge_world_package()`（经 `load_schema_validator()` 验证 `wgp_world_package.schema.json`）及 `export_asset_vault_records()` 的 `world_settings` / `character_profiles` 转换。

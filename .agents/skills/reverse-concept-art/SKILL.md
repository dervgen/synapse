---
name: reverse-concept-art
description: "RFC 0095 v1.2 原画跨模态视觉解译技能。从人物立绘与景色原画提取 ARCH-ONTO-0001 七维本体标签、服饰分层、武器、地标与 EnvClock，并输出按 persona_id 与 effective_span 版本化的 VisualAnchor。"
---

# Reverse Concept Art

## 1. 角色边界与输入输出契约
- **职责**：将原画目录下的角色立绘与场景概念图解析为符合 `schema/wgp_world_package.schema.json`（`visual_anchors` 契约）的版本化 `VisualAnchor[]`，同时补全 `art_manifest.json` 的确定性色彩/亮度指纹。
- **确定性前置工具**：调用 `synapse.reverse.ingest_art.ingest_art_directory(art_dir)` 获取像素宽高、宽高比猜测 (`character` vs `environment_zone`)、主色板 `palette_hex[]`（纯 stdlib `zlib` PNG `IDAT` 解码）与平均亮度 `luma_mean`。

## 2. 七维本体与属性提取规范 (`ARCH-ONTO-0001`)
1. **必填 `ontology_7d` 七键**：`era:`、`biome:`、`worldview:`、`style:`、`role:`、`species:`、`scale:`（均须匹配 `schema/wgp_ontology_taxonomy.json` 枚举）。
2. **版本跨度规范 (`kalpa` 互通红线)**：`effective_span` 必须为 `[start_chapter, end_chapter]` 两元素整数数组（如 `[1, 120]`），同一角色在不同马甲或成长阶段须拆分为独立 `VisualAnchor` 并分别绑定 `persona_id`。
3. **属性字段约束**：
   - 角色锚点填写 `garment_layers[]`、`signature_weapons[]`、`silhouette_traits[]`；
   - 场景锚点填写 `landmarks[]`、`lighting_mood`、`env_clock`、`palette_hex[]`。
   - 为避免下游 `kalpa` 导入歧义，禁止将多值数组塞入未知自定义顶层键。

## 3. 图文冲突检测与严禁静默覆盖
- 完成解译后必须经 `merge_world.detect_visual_text_conflicts()` 比对原画与原文描写：
  - 若文本明确写“黑衣长刀”而原画为“白衣双匕”，保留双方原始断言并写入 `visual_text_conflicts[]`（错误码 `VISUAL_TEXT_MISMATCH`）。
  - 依据 `canonical_priority`（`"art_first" | "text_first" | "manual_resolved"`）标明裁决倾向，**严禁**为消除报错而篡改 `appearance_attributes` 或删减原文证据。

## 4. 验证清单
- [ ] `anchor_id` 全局唯一且 `target_id` 已在 L2 `entities[]` 或 L1 `zones[]` 建档。
- [ ] `effective_span` 为合法 `[start, end]` 二元组且 `start <= end`。
- [ ] 多图像均已通过 `pytest tests/test_reverse_core_suite.py` 的 PNG 调色板/冲突用例校验。

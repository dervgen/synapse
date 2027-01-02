---
name: project-screenplay-storyboard
description: "RFC 0095 v1.2 多媒介投影编译技能（ADR-0265-01 后由 synapse.reverse 执行投影、forgekit/grand-studio 承载分镜契约）。将全息 IR 投影为内心戏外显化 .fountain 剧本、分镜载荷与旁路 storyboard_refs.json，并通过 180° 轴线与 30° 跳切门禁。"
---

# Project Screenplay and Storyboard

## 1. 适用范围与投影产物矩阵
- 消费通过 Stage 3 审计的 `WorldPackage`，生成影视/动画工业兼容的多媒介下游产物，并保留 100% Schema 纯洁度：
  1. `screenplay.fountain`（`compile_fountain(pkg, order="discourse"|"chronological")`）
  2. `storyboard_cinematography.json`（遵循迁移至 `forgekit` / `grand-studio` 的分镜扩展契约，零额外私有字段）
  3. `storyboard_refs.json`（旁路存储原画 URI、`estimated_layout` 空间估算及参考锚点）
  4. `staging_diagram.svg`（通过原生 C++ `export_staging_svg(pkg, storyboard)` 导出调度走位图）

## 2. 剧本投影规范 (`Fountain`)
1. **场景头格式**：根据当前 `zone_id` 生物群系/室内外启发式标识生成 `EXT.` / `INT.`，并优先拼入 `VisualAnchor` 的 `env_clock` / `lighting_mood` 时钟标识（例如 `EXT. zone_arena - NIGHT`）。
2. **内心独白外显化 (`INV-095-08`)**：调用 `_exteriorize_monologue()` 将非镜头直接可见的心声多态化转换为：
   - 可拍摄动作 `[EXTERIORIZED]`（神色/手势/道具动作）或合乎人物当场认知 `knows(t)` 的括号潜台词；禁止所有角色千篇一律复读同一固定句式。
3. **往返验证**：导出后须通过 `validate_fountain_roundtrip()` 校验场景与对话块完整可解析。

## 3. 分镜与视听双门禁 (`INV-095-08`)
- 调用 `compile_storyboard(pkg, fps=24, verify_native_axis=True)` 自动生成：
  - 24fps 整数分子分母 `RationalTime`、场间 `transitions`、`audio_beats`；
  - 完整保留当前节拍全员参与者（如 5 人小队全员）的 `blocking_paths`（不仅限双人！）；
  - 严禁将 `estimated_layout` 或视觉原画字段混入 `storyboard_cinematography.json` 内部（必须剥离至 `storyboard_refs.json`）。
- **双剪辑门禁必须双绿**：
  1. `native_bridge.verify_axis_over_time({"cinematography": storyboard})`（`wgp_verify_cinematic_axis_over_time`）→ `0` 越轴；
  2. `lint_jump_cuts(storyboard["shots"])` → `0` 无动机 `< 30°` / 同倍率跳切。

## 4. 下游联动导出 (`asset-vault` + `kalpa`)
- 调用 `synapse.reverse.projectors.export_asset_vault_records(pkg, corpus_result, fountain)` 输出可直接过 `asset-vault` 校验的五份元数据记录，并确认分镜镜头时间片与 `grand-studio` 导演工作坊导入要求一致。

---
type: Reference
title: "Forge Python Asset Scripts (Migrated per RFC 0152)"
description: "RFC 0152 迁移至 synapse/tools/forge_assets/ 的历史 Forge Python 资产脚本清单与处置说明。"
tags: [synapse, tools, forge_assets, rfc0152]
status: active
last_revised: "2026-12-19"
stale_after: "2027-12-19T00:00:00Z"
---
# Forge Python Asset Scripts (Migrated per RFC 0152 / PLAN-0268 PR-268-07)

Following RFC 0152 (`grand-studio` zero-Python runtime invariant `NEG-264-03`), all non-deprecated Python asset tooling from the archived Forge repositories is consolidated here alongside `tools/avatar_assets/`:

| Source Archived Repo | Original Path | Disposition |
| :--- | :--- | :--- |
| `dervgen/asset-forge@a173f42` | `scripts/ai_mesh_ingest.py` + test | **Migrated** → `tools/forge_assets/ai_mesh_ingest.py` + `tests/test_forge_ai_mesh_ingest.py` |
| `dervgen/film-studio@ffca6cd` | `scripts/build_filmstudio_assets.py` | **Migrated** → `tools/forge_assets/build_filmstudio_assets.py` + `tests/test_forge_filmstudio_assets.py` |
| `dervgen/asset-forge@a173f42` | `agent/eval/run_eval.py` | **Retired** (superseded by `grand-studio/agent/eval` TypeScript `repair-bench` CLI) |
| `dervgen/scene-forge@a36b604` | `agent/eval/run_eval.py`, `agent/eval/analyze.py` | **Retired** (superseded by `grand-studio/agent/eval` TypeScript `repair-bench` CLI) |

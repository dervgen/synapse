---
title: "Retirement Notice — tools/data-inspector"
type: Decision
description: "Formal retirement notice for tools/data-inspector/ (PR-M96-01 Option A), superseded by asset-forge/grand-studio native viewports and zero-CDN HTML dashboards."
status: archived
tags: [synapse, data_inspector, retirement, v8, pr_m96_01]
created_date: "2026-12-10"
last_revised: "2026-12-10"
---

# Retirement Notice: `tools/data-inspector/` (PR-M96-01 · Option A)

> **Decision Date**: 2026-12-10 · **Plan Reference**: [PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md](plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md#pr-m96-01) · **Closes**: `GAP-TOOL-01`, `GAP-XREPO-06`

## Rationale

`tools/data-inspector/` (8,388 LOC across Electron 33 + React + Three.js + C++20 native SHM renderer) has been formally **retired and removed from `synapse`** under Architecture Option A:

1. **Stale & Redundant Scope**: The sub-project had been stagnant across 136+ PRs, pinned to an outdated `aether@0.13.1` module version (`GAP-XREPO-06`), and omitted newer schemas (`InspectionReport v2`, `FaceTexBench-v2`, `MotionBench-v1.1`, `OmniMorph`).
2. **Superseded by Ecosystem & Zero-CDN Viewers**:
   - Interactive 3D desktop inspection lives in `asset-forge` and `grand-studio` native viewports (`R-ARCH-02`).
   - Headless, offline, zero-dependency visual inspection and benchmark reports are served by `synapse view` (`python/synapse/viewer/static_html.py`) and the self-contained zero-CDN HTML dashboards across `synapse.bench`.
3. **Layer 2.5 Boundary Discipline**: Keeps `synapse` focused strictly on pure algorithm SDKs, stateless CLI workers, evaluation suites, and the RFC 0093 GPU serving sidecar without carrying an 8.4k LOC desktop Electron/C++ sub-application.

## Historical Preservation

The full source tree and history of `tools/data-inspector/` remain preserved in Git history prior to `PR-M96-01` (tag/commit ancestor `9ad627a`). The historical design specification remains archived at [DESIGN_DATA_INSPECTOR.md](DESIGN_DATA_INSPECTOR.md).

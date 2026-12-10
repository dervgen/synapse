---
type: Reference
title: "Couture-Bench-v1: Haute Couture, Footwear & Macro Jewelry Evaluation Suite"
description: "Canonical benchmark suite for SYN-RFC-0073 / RFC 0120 part-aware haute couture hero asset synthesis (7 multi-part fixtures, G-CHS-01..06 gates, and micro-surface roughness/tangent parity)."
tags: [synapse, benchmark, couture, rfc0073, verification]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-06-10T00:00:00Z"
---
# Couture-Bench-v1 (`SYN-RFC-0073` / `RFC 0120`)

> **Specification**: [SYN-RFC-0073](../../docs/SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md) · **Manifest**: [`manifest_v1.json`](manifest_v1.json) · **Baseline**: [`baseline_v1.json`](baseline_v1.json)

## 1. Benchmark Scope & Gates (`G-CHS-01 .. G-CHS-06`)

`Couture-Bench-v1` evaluates multi-part hero synthesis across haute couture garments, footwear, and macro jewelry (7 `Apache-2.0` fixtures under `data/fixtures/couture_v1/` with real orthonormal `TANGENT` attributes and per-part roughness maps):

- **`G-CHS-01`**: Minimum semantic part decomposition (`min_parts` & expected `part_ids`).
- **`G-CHS-02`**: Watertightness & 2-manifold geometry invariants per part.
- **`G-CHS-03`**: Valid UV + orthonormal `TANGENT` frame integrity for OpenPBR macro shading.
- **`G-CHS-04`**: Micro-surface roughness & anisotropic weave spectral fidelity.
- **`G-CHS-05`**: Multi-part socket / clearance contact integrity without interpenetration.
- **`G-CHS-06`**: Commercial SPDX compliance & fail-closed GPU serving enforcement (Exit `30` when live serving/weights are absent without `--dry-run-contract`).

## 2. Quick Run

```bash
# Run deterministic CPU contract & fixture benchmark
PYTHONPATH=python python3 scripts/run_couture_bench.py \
  --manifest benchmarks/couture_bench/manifest_v1.json --json

# Run live couture synthesis CLI (fail-closed Exit 30 without serving URL or --dry-run-contract)
PYTHONPATH=python python3 -m synapse.cli couture-synth \
  --category footwear --ref data/fixtures/couture_v1/meshes/footwear.glb \
  --out outputs/couture_demo --dry-run-contract --json
```

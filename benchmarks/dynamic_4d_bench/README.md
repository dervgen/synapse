---
type: Reference
title: "Dynamic4D-Bench v1: 4D Motion, Cloth, Hair, Viseme & Dual-Renderer Parity Benchmark"
description: "Canonical benchmark suite for SYN-RFC-0076 Dynamic4D-Bench measuring temporal 4D physical stability, foot sliding, cloth penetration, hair flicker, viseme consistency, and fulgur/caelum dual-renderer parity."
tags: [synapse, benchmark, dynamic_4d, rfc0076, physics, verification]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-06-10T00:00:00Z"
---
# Dynamic4D-Bench v1 (`SYN-RFC-0076`)

> **Specification**: [SYN-RFC-0076](../../docs/SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md) · **Design**: [DESIGN_EVAL_CAPABILITY_EXPANSION.md](../../docs/DESIGN_EVAL_CAPABILITY_EXPANSION.md) · **Baseline**: [`baseline_v1.json`](baseline_v1.json)

## 1. Evaluated Metrics (33-Frame `Humanoid-53` Replay)

`Dynamic4D-Bench v1` closes temporal 4D blind spots across 7 physical & cross-renderer signals:

| Metric | Physical Invariant |
| :--- | :--- |
| `foot_sliding_cm` | Grounded foot-contact slip (`< 0.3 cm/s` gate) |
| `dynamic_cloth_penetration_mm` | Garment-vs-body dynamic collision penetration |
| `hair_temporal_flicker_score` | Strand/card temporal stability under motion |
| `multi_subject_clearance_err_mm` | Multi-character interaction clearance accuracy |
| `viseme_jaw_consistency` | Audio-driven ARKit/viseme jaw alignment |
| `dual_renderer_delta_e00` | `fulgur` vs `caelum-core` cross-renderer color parity |
| `volume_breathing_pct` | Mesh volume preservation across articulation |

> **Provenance Honesty (`R-GOV-03`)**: Checked-in `baseline_v1.json` is explicitly tagged `provenance_tier="Tier-S"` (`synthetic_contract_probe`, `Apache-2.0` `apache2_humanoid53`, `neg_hm01_inherited=false`). Real GPU/render-farm `Tier-G` baselines are tracked in `PLAN-M97-M101` Wave 5 (`PR-M101-02`).

## 2. Quick Run

```bash
PYTHONPATH=python python3 -m synapse.cli bench quality --suite dynamic4d --json
# Or via pytest regression suite:
uv run pytest tests/ -k "dynamic_4d" -q
```

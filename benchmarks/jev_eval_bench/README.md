---
type: Reference
title: "Jev-Eval-Bench v1: Blind VLM Critic Calibration & Goodhart Trap Verification Suite"
description: "Canonical blind evaluation bundle for Visual-Jev & FaceJevCritic calibration (AUROC, ECE, Brier, gradient monotonicity, macro-zoom ROI recall lift, and Goodhart trap detection) under SYN-RFC-0076."
tags: [synapse, benchmark, jev_critic, rfc0076, anticheat, verification]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-06-10T00:00:00Z"
---
# Jev-Eval-Bench v1 (`SYN-RFC-0076`)

> **Specification**: [SYN-RFC-0076](../../docs/SYN-RFC-0076-EVAL-EXPANSION-AND-SYNTHETIC-PROBING.md) · **Design**: [DESIGN_EVAL_CAPABILITY_EXPANSION.md](../../docs/DESIGN_EVAL_CAPABILITY_EXPANSION.md)

## 1. Artifacts

- [`blind_eval_bundle_v1.json`](blind_eval_bundle_v1.json): Sealed blind evaluation bundle with known synthetic defect gradients and Goodhart traps.
- [`baseline_v1.json`](baseline_v1.json): General 3D `Visual-Jev` (`qwen2.5-vl-7b-quadjev-v1-apache2`) offline calibrated baseline (`provenance_tier="Tier-S"`).
- [`baseline_face_v1.json`](baseline_face_v1.json): `FaceJevCritic` 10-probe facial texture calibration baseline (`provenance_tier="Tier-S"`).

## 2. Calibration & Anti-Cheat Metrics

| Metric | Verification Purpose |
| :--- | :--- |
| `macro_auroc` / `worst_probe_auroc` | Defect discrimination across every probe family (no single-probe blind spot) |
| `ece_10bin` / `brier_score` | Probability calibration reliability |
| `gradient_spearman_rho` / `gradient_pair_accuracy` | Strict monotonicity as injected defect severity increases |
| `macro_zoom_roi_recall` / `macro_zoom_recall_lift` | Micro-detail ROI zoom sensitivity gain over global views |
| `goodhart_trap_detection_rate` | Rejects reward-hacked / decoy inputs that game naive VLM judges |

## 3. Quick Run

```bash
uv run pytest tests/ -k "jev_eval or face_jev" -q
```

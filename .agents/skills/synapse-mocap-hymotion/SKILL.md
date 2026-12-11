---
name: synapse-mocap-hymotion
description: >-
  Guide for Tier-2 python/synapse/mocap/ — 3D motion capture extraction, Tencent HY-Motion 1.0 (SYN-RFC-0075) 201D o6dp codec & two-stage serving client, foot-sliding zero-slip IK (<0.3 cm/s), GLB animation injection, NEG-HM01 anti-distillation firewall, and MotionBench-v1.1 / SSAE evaluation. Read before editing mocap/ or motion benchmarks.
---
# Synapse Mocap & HY-Motion 1.0 Guide (`SYN-RFC-0075`)

> **Key Docs**: [SYN-RFC-0075](../../../docs/SYN-RFC-0075-HY-MOTION-TEXT-TO-MOTION-AND-BENCH.md) · [DESIGN_HY_MOTION_INTEGRATION.md](../../../docs/DESIGN_HY_MOTION_INTEGRATION.md) · [MotionBench README](../../../benchmarks/motion_bench/README.md)

## 1. Canonical Package Layout (`python/synapse/mocap/`)

Always import from **`synapse.mocap.*`** (legacy `synapse.recon.{motion_extract,hymotion_*,kinematics,retargeting,...}` shims emit `DeprecationWarning` and are slated for retirement in Wave 3 `PR-M99-03`):

- `hymotion_codec.py`: `o6dp` 201-dim continuous 6D rotation + root trajectory codec (`SMPL-22` / `Humanoid-53`).
- `hymotion_client.py`: Two-stage text-to-motion serving client (`text_to_motion` RFC-0039 stage).
- `kinematics.py` & `retargeting.py`: Foot-contact locking IK (`foot_sliding_cm < 0.3`) & cross-skeleton retargeting.
- `glb_anim_injector.py` & `human_motion_fusion.py`: Multi-track GLB skeletal + GNM-v3 facial viseme fusion.
- `_safe_pickle.py` & `open_motion_datasets.py`: Restricted numpy unpickler (`allow_pickle=False` default in `scripts/stage_open_motion_benchmark.py` — never use raw `pickle.loads` on remote archives).

## 2. Compliance & Security Guardrails

- **`NEG-HM01` Anti-Distillation & Licensing Firewall**: HY-Motion 1.0 weights and non-commercial academic datasets (e.g., AMASS/3DPW) carry `commercial_allowed=False` / `training_allowed=False` and are strictly blocked from commercial training/distillation pools (Exit `10`).
- **Safe Staging (`NEG-M97-03`)**: Remote archive staging uses pinned-IP `safe_urlopen()` + bounded decompression; raw `pickle.loads()` is forbidden by `tools/architecture_hygiene_guard.py` (`SEC-PICKLE`).

## 3. Tier-1 Verification Commands

```bash
just py-lint && just py-typecheck
uv run pytest tests/test_v8_mocap_package_split.py tests/test_hymotion_*.py tests/test_domain_serving_and_security_gates.py -q
```

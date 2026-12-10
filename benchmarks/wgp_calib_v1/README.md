---
type: Reference
title: "WGP-Calib-v1: 10 Canonical Standard Calibration Models for WGP-Geo -> 3D Verification"
description: "10 standard .wgp calibration models (WC01..WC10) paired with four independent verification oracles (closed-form analytic math, @aether C++20 differential kernel, external trimesh GLB round-trip, and parametric sweep invariance)."
tags: [synapse, wgp_geo, calibration, benchmark, verification]
status: active
created_date: "2026-12-10"
last_revised: "2026-12-10"
stale_after: "2028-06-10T00:00:00Z"
---
# WGP-Calib-v1 Standard Calibration Models (`WC01..WC10`)

Canonical standard `.wgp` modeling benchmarks for non-tautological verification of `WGP-Geo v1.0 -> 3D` compilation ([PLAN-WGP-CALIB-VERIFICATION-SUITE.md](../../docs/PLAN-WGP-CALIB-VERIFICATION-SUITE.md) · [SYN-RFC-0078 Delivery Guide](../../docs/SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md) · [WGP-RoundTrip-Bench v1](../wgp_roundtrip_bench/README.md)):

- `WC01_analytic_sphere_box_torus.wgp` — Closed-form primitives (`box` + `sphere` + genus-1 `torus`, $\chi = 4$)
- `WC02_hollow_ceramic_mug_calib.wgp` — Hollow 4.5 mm `revolve` mug + curved `quad_loft` handle + interior cavity check
- `WC03_six_hole_flange_plate.wgp` — 6-hole planar `extrude` (genus-6 $\chi_{\text{plate}} = -10$) + center boss
- `WC04_tapered_frustum_housing.wgp` — 15° draft-tapered `extrude` exact frustum volume
- `WC05_boolean_drilled_block.wgp` — `boolean` (`difference`) block minus through-cylinder ($\chi = 0$)
- `WC06_circular_array_5spoke_wheel.wgp` — `revolve` rim + `circular_array(5)` spokes + hub
- `WC07_mirrored_parallel_gripper.wgp` — `extrude` palm + `mirror(X)` jaws (verifies positive outward winding & symmetry)
- `WC08_articulated_socket_lamp.wgp` — 3-stage `attach_to` + `socket_*` grounded hierarchy & parameter sweep
- `WC09_open_shell_garment_sleeve.wgp` — Open-cap bodice + mirrored open sleeves (`NEG-BP05`, 6 open boundary loops)
- `WC10_torture_concave_thinwall.wgp` — Concave L-plate with 2 holes + 3.2 mm thin-wall vessel + `@constraint` sweep

## Quick Run (`ubuntu24`)

```bash
just wgp-calib-verify
# With @aether C++20 differential oracle enabled:
PYTHONPATH=python python3 scripts/run_wgp_calib_suite.py \
  --aether-oracle ../aether/bazel-bin/tools/wgp_profile_sweep_oracle \
  --html --output outputs/wgp_calib_v1
```

## Verified Baseline (`ubuntu24`)

- **Overall**: **10/10 PASS** (`11.5s` end-to-end with `@aether` C++20 differential oracle + HTML inspection dashboard).
- **Oracle 1 (Closed-Form Analytic Math)**: Volume, surface area, centroid, Euler characteristic ($\chi \in \{4, 2, -10, 0, -2\}$), cavity mid-section area, and open boundary loop count (`6` on `WC09`) all verified within tolerance.
- **Oracle 2 (`@aether//geo` C++20 Differential)**: All 14 differential parts (`prim`/`revolve`/`extrude`) achieved exact point-to-triangle **`CD = 0.0000 mm`**, **`vol_diff = 0.000%`**, and 100% $\chi$ parity.
- **Oracle 3 (External `trimesh` GLB Reload)**: All 10 binary `.glb` exports reloaded cleanly with **`0.0 m` vertex drift** and positive signed volume on every watertight solid.
- **Oracle 4 (Parametric Sweep)**: Full `[min, default, max]` sweep preserved manifold topology and `@constraint` invariants across every parameterized model.

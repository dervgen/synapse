---
name: synapse-blueprint-wgp-geo
description: >-
  Guide for SYN-RFC-0077 (BlueprintAssembly-v1 512-layer slice growth & modular assembly), SYN-RFC-0078 (WGP-Geo v1.0 deterministic 3D modeling, .wgp DSL, contour snapping, GeminiVlmWgpBackend, WGP-RoundTrip-Bench v1), and WGP-Calib-v1 four-oracle independent verification. Read before editing recon/blueprint/, recon/wgp_geo/, or blueprint/WGP benchmarks.
---
# Synapse Blueprint & `WGP-Geo` Modeling Guide (`SYN-RFC-0077` / `0078`)

> **Key Docs**: [SYN-RFC-0077 Guide](../../../docs/SYN-RFC-0077-DELIVERY-AND-USER-GUIDE.md) · [SYN-RFC-0078 Guide](../../../docs/SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md) · [WGP-Calib-v1](../../../benchmarks/wgp_calib_v1/README.md) · [WGP-RoundTrip-Bench v1](../../../benchmarks/wgp_roundtrip_bench/README.md)

## 1. Module Map & Layer Discipline

- **`python/synapse/recon/blueprint/` (`SYN-RFC-0077`)**: `schema.py`, `ingest.py`, `slice_sdf.py` (512-layer single/triplanar SDF), `quad_loft.py`, `guide_project.py` (4-color guides), `retopo_bridge.py`, `assembler.py` (4 connectors: `seam_loop_bridge`, `sdf_smooth_union`, `mirror_clone`, `scalp_surface_attach`).
- **`python/synapse/recon/wgp_geo/` (`SYN-RFC-0078`)**: `schema.py` (`.wgp` DSL + `@provenance` round-trip + `validate_safe_blueprint_id`), `operators.py` + `_operators_modifiers.py` (8 deterministic operators), `compiler.py`, `contour_snap.py`, `vision_ingest.py` (Tier-2 mask ingestion — never import `synapse.cli` from `pipeline/`), `inverse_decomposer.py` + `_inverse_hollow.py`, `vlm_backend.py` (`GeminiVlmWgpBackend` with `repr=False`, `NEG-BP03` provenance, bounded reads).
- **Pipeline Stages**: `blueprint_grow_part`, `blueprint_assemble`, `wgp_geo_compile`, `wgp_geo_decompose`.

## 2. Canonical CLI Commands

```bash
# Blueprint 512-layer growth & assembly
PYTHONPATH=python python3 -m synapse.cli recon blueprint validate <pack_dir> --json
PYTHONPATH=python python3 -m synapse.cli recon blueprint grow-part <pack_dir> --mode single --layers 512 -o <out_dir> --json

# WGP-Geo verify / compile / snap-contour / decompose
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo verify benchmarks/wgp_calib_v1/WC02_hollow_ceramic_mug_calib.wgp --json
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo compile benchmarks/wgp_calib_v1/WC02_hollow_ceramic_mug_calib.wgp -o outputs/wc02 --strict-determinism --json
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo snap-contour --mask <mask.png> --mode extrude --json
PYTHONPATH=python python3 -m synapse.cli recon wgp-geo decompose --views-dir <views_dir> --max-rounds 3 --backend analytical -o outputs/dec --json
```

## 3. Non-Negotiable Safety & Oracle Invariants

- **Path Sandboxing (`NEG-M97-07`)**: `blueprint_id` must match `^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$`; all output writes & `FieldLeafOp.pack_relpath` are confined via `safe_output_path()`.
- **`NEG-BP03` / `NEG-BP06`**: VLM outputs carry `provenance(source="gemini_vlm", training_allowed=False)`; hair packs are strictly isolated from boolean skin unions.
- **Four-Oracle `WGP-Calib-v1`**: Oracle 2 (`@aether` C++20) enforces `Chamfer <= 1.2 mm` and `vol_diff <= 2.0%` (`SKIPPED` if binary absent; `--require-aether-oracle` fails closed). Oracle 3 (`trimesh`) never silently falls back on parse errors.
- **`WGP-RoundTrip-Bench v1`**: Without `--staged-dir`, replay is explicitly tagged `Tier-S` (`tautological_self_check=true`). Real GT evaluation requires `--staged-dir`.

## 4. Tier-1 Verification Commands

```bash
just py-lint && just py-typecheck
uv run pytest tests/test_wgp_calib_suite.py tests/test_wgp_roundtrip_bench.py tests/test_blueprint_bench.py tests/test_pr_m97_07_wgp_hardening.py tests/test_pr_m97_06_geometry_correctness.py -q
```

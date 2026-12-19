---
name: synapse-serving
description: >-
  Guide for python/dervgen_serving/ — Synapse's stateless single-GPU container inference sidecar controlled by Go foundary (46 canonical services incl. clip_embed, nonverbal_audio_synth & RFC 0145 audio_to_viseme/fauna_pose_recon/compositional_scene_recon, non-loopback fail-closed Bearer auth, CORS port allowlist, VRAMBudgetManager LRU, SPDX commercial firewall, and experimental_proxy labeling). Read before modifying serving adapters, HTTP routes, or foundary recipes.
---
# Synapse `dervgen_serving` Sidecar Guide (`Layer 2.5`)

> **Architecture Boundary (`R-GO-01` / `RFC 0093/0099/0116/0128/0145`)**: `python/dervgen_serving/` (`v1.1.2`) is strictly a **stateless single-GPU container adapter sidecar** managed by Go `foundary`. It depends one-way on `synapse`; `synapse` must never import `dervgen_serving` in runtime code.

## 1. Service Inventory & Readiness Labels (`46` Canonical Services)

- All **46** canonical services (including `clip_embed` registered in `PR-M97-02`, `nonverbal_audio_synth` registered in `SYN-RFC-0083`, and RFC 0145 services `audio_to_viseme`, `fauna_pose_recon`, and `compositional_scene_recon` added in `v8.3.0`) are aligned 1:1 across:
  - `python/dervgen_serving/_adapters/embed_registry.py` (`_ADAPTER_CLASSES`)
  - `python/dervgen_serving/server.py` (`SERVING_SERVICES`)
  - `python/synapse/models/profiles.py` (`CANONICAL_FOUNDARY_SERVICE_NAMES` & `DOMAIN_AND_LEGACY_MODEL_PROFILES`)
  - `../foundary/internal/service/serving_recipes.go`
- **Honest Proxy Labeling (`R-GOV-03`)**: `face_flame_fit`, `face_parsing`, `face_delight_iclight`, and `face_morph_edit` are explicitly tagged `experimental_proxy` (never mislabeled `production_ready`).

## 2. Security & Anti-Cheat Invariants (Enforced by `NEG-M97-02` & `NEG-M97-03`)

1. **Fail-Closed Non-Loopback Auth**: Binding to any non-loopback `--host` (e.g., `0.0.0.0`) without `DERVGEN_SERVING_AUTH_TOKEN` fails closed at startup.
2. **Protected Routes & Redacted Health**: `/healthz` never leaks internal `cas_dir`; `--service <svc>` strictly gates non-owned routes (`/v1/synapse/*`, `/v1/reverse/*`, `/v1/clip/*`, `/v1/dinov2/*`); CORS restricts loopback origins to allowlisted ports with no userinfo/paths.
3. **Server-Authoritative Real Weights**: `allow_mock=False` / `strict_real_3d=True` cannot be overridden by client payloads (`test_fixture_override` / `_synthetic_fixture` are rejected with HTTP `503`), and `_run_async_job()` enforces fail-closed `is_mock=True` rejection.
4. **Sandboxed File & URL Access**: `_studio/dispatch_native.py` enforces `_resolve_safe_image_path()`; `clip_embedding.py` uses pinned-IP `safe_urlopen()` with separate `DERVGEN_ALLOWED_IMAGE_HOSTS` vs `DERVGEN_ALLOWED_CALLBACK_HOSTS` allowlists and bounded zlib decompression.
5. **Commercial Firewall**: Every adapter declares `commercial_allowed: bool` verified against `synapse.models.spdx`.

## 3. Tier-1 Verification Commands

```bash
just py-lint && just py-typecheck
uv run pytest tests/test_v8_security_hardening.py tests/test_rfc0128_clip_dinov2_serving.py tests/test_domain_serving_and_security_gates.py tests/test_serving_boundary_hardening.py -q
```

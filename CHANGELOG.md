---
type: Guide
title: "Changelog"
description: "Synapse release changelog covering v3.6.0 through v9.2.1."
tags: [synapse, changelog]
status: active
last_revised: "2026-12-25"
stale_after: 2027-11-19T00:00:00Z
---
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### In Progress (`PLAN-M104-M108` · `v9.1.0` Draft Roadmap — package versions remain `synapse 9.0.2` / `dervgen-serving 1.1.2`)
- **Roadmap Status**: Tracked as `status: draft` in [docs/plan-m104-m108-synapse-v9-1-consolidation-and-closure.md](docs/plan-m104-m108-synapse-v9-1-consolidation-and-closure.md) (referenced from `README.md` as the `v9.0.2 → v9.1` consolidation baseline); `PR-M104-01` through `PR-M108-02` (`#660–#681`) have landed on `main` ahead of the final `v9.1.0` / `dervgen-serving v1.2.0` release seal:
  - **Waves 1–3 (`M104–M106`)**: Static/security/strict-mypy gate remediation, `dervgen_serving` stub removal & sandbox/VRAM lock fixes, `synapse.io` Tier-0 demotion, Topic 04/08 & `video_legacy` isolation, `reverse`/`terrain`/`nb3-bridge` CLI + Stage + Schema wiring, monolith splits, and `PLAN-0236` model cleanup.
  - **Waves 4–5 (`M107–M108`, in progress)**: SSOT/RFC/OKF/Skill doc alignment (`#676–#679`), dead-skip cleanup & `reverse`/doc-link tests (`#680`), and manifest baseline hygiene, strict pytest markers & `FaceTex v2` defaults (`#681`).

## [9.2.1] — 2026-12-25

### Fixed (`PLAN-0311 Wave R` · `PR-311R-03` · Fence `FR311-2`)
- **RBF Wire JSON Parity (`recon/muscle_detail/contracts.py`)**: Bridged `PoseSpaceRbfTargetSpec.reference_quat_xyzw` (`[x, y, z, w]`) cleanly to Aether wire JSON `"referenceQuatWxyz"` (`[w, x, y, z]`) matching `aether@0.55.0` C++ JSON serializer (`serialization_vfx_sim.cc`), while accepting both `"referenceQuatWxyz"` and `"referenceQuatXyzw"` on input.
- **Reflected Armature Animation Injection (`mocap/glb_anim_injector.py`)**: Applied reflection conjugation (`q_loc[:3] *= rig_spec.armature_det_sign * s_signs`) when `armature_det_sign < 0.0` so injected root animations evaluate with the exact world-space rotation sign.
- **3DGS Non-OpenCV Covariance, Units & SH Guard (`recon/_spz_v2.py`)**: Scaled Gaussian `scales` by `src_mpu / dst_mpu`, permuted anisotropic `scales` by `|B|` across axis-permuting presets (e.g. `BLENDER_Z_UP`, `UNREAL_LH_Z_UP_CM`), and failed closed with `ContractValidationError` on non-empty `sh_rest` outside `{DERVGEN_CANONICAL, OPENCV}`.
- **CLI Dual-Export Canonical Camera Conversion (`cli/_recon_dispatch.py`)**: Converted `ext.camera_trajectory` to `CoordConvention.DERVGEN_CANONICAL` before passing to `export_hero_glb_motion_to_usda`.
- **SO(3) Flat `[9]` Reflection Check (`render_core/camera_math.py`)**: Checked `det(rot_arr.reshape(3, 3, order="F")) <= 0.0` on the native `aether_geo` fast-path for flat 9-element column-major rotations.
- **glTF SPZ Extension Requirement (`recon/gltf_splat.py`)**: Emitted `"extensionsRequired": list(ext_used)` so `compress_spz=True` requires `KHR_gaussian_splatting_compression_spz_2`.
- **FGPP Infinite-Far Standard-Z Vulkan Recovery (`fgpp/frame.py`)**: Preserved recovered `z_near` (with `z_far = 100000.0`) when `p22 == -1` and `z_near > 0`.

## [9.2.0] — 2026-12-25

### Fixed & Changed (`PLAN-0311 Wave 1` · `PR-311-03` · `CM-P0-11`, `CM-P1-10`, `NEG-311-03`, Fence `F311-2`)
- **Upstream & Quaternion Unification (`aether-py>=0.55.0`)**: Upgraded `aether-py` floor to `>=0.55.0` across root & `dervgen-serving`, and migrated `mocap/combat_tracking.py` (`sample_subframe_c2_continuous`) and `recon/muscle_detail/{contracts,fiber_fitter}.py` (`PoseSpaceRbfTargetSpec.reference_quat_xyzw`) to `aether@0.55.0` unified `xyzw` quaternions.
- **Strongly-Typed `CameraTrajectory(convention=...)` & Zero Ad-Hoc `cv_to_gl` (`NEG-311-03`)**: Added `CoordConvention` & `CoordConventionMismatchError` (fail-closed `ExitCode 10`); canonical exporters (`usd_packager.py`, `recon/io.py`) fail closed if passed an `OPENCV` trajectory without `aether.coord.with_coord_system` / `to_convention()`; fixed left-handed `_camera_basis` (`det = +1`) in `morph/renderer.py`, convention-aware projection in `_multiview_tsdf.py` & `face_tex/fitting.py`, and explicit `rotation_space` / SO(3) checks in `camera_math.py`.
- **FGPP `VULKAN_RH_ZO` Depth Metadata (`fgpp/frame.py`)**: Added explicit `depth_range` / `depth_direction` / `projection_convention` metadata so unflipped `[0, 1]` Vulkan projections are never misclassified as OpenGL `[-1, 1]` (halving `z_near`).
- **3DGS & Niantic SPZ v2 (`recon/gltf_splat.py`)**: Aligned `encode_spz_payload`/`decode_spz_payload` with Niantic SPZ v2 (`gzip` + 16-byte `NGSP` v2 header + 24-bit fixed-point positions + uint8 log-scales/alphas/v2 rotations/bucketed SH) and added log-scale, sigmoid/logit opacity, and `aether.coord` COLMAP OpenCV ↔ canonical glTF position/quaternion/SH conversion in `.ply`/`.glb` I/O.
- **Mesh Winding, OpenGL `+Y` Normals & UV V-Flip**: Fixed CW inside-out meshes (`morph/glb_io.py`, `recon/trellis2.py`, `recon/usd_packager.py` `StudioFloor`), fixed DirectX `-Y` → OpenGL `+Y` normal baking (`skin_detail/baker.py`, `extremity_baker.py`), flipped bottom-up UV maps to top-down PNGs/EXRs (`face_tex/packager.py`), and applied `1 - v` OpenUSD `primvars:st` conversion (`usd_packager.py`).
- **Animation Reflection Safety (`det < 0`) & Joint Topological Ordering**: Preserved signed 3D ancestor scales/reflections in `retargeting.py`, added SVD SO(3) polar projection in `bvh_loader.py` (`_mat3_to_q` / `load_glb_animation_gt`), added reflection-safe inverse-transpose normal transform + reflected triangle winding flip + topological joint sorting in `glb_anim_injector.py` and `_fk_math.py`.

## [9.0.2] — 2026-12-13

### Fixed & Verified (`PLAN-0239 Wave R` · `PR-239R-07` · Post-Landing Adversarial Audit Remediation)
- **Cross-Repo Native Bridges Aligned & Integration-Tested Against Real Binaries**: Fixed `aether_classical_ops.py` (`native_generate_lod_chain`, `native_select_lod_level`, `native_compute_mikktspace_tangents`, `native_bake_high_to_low_pbr`, `native_bevel_creases` fail-closed default), `fulgur_bridge.py` (`render_multiview_pbr_aovs_via_fulgur`, `verify_ground_contact_and_equilibrium_via_fulgur`), `recon/loop/texture_extractor.py` (real area-weighted normals & per-texel MikkTSpace splat), and `recon/wgp_geo/wgp_bridge.py` (schema-valid `EXT_wgp_affordance`).
- **Color Math & FGPP Precision**: Paired `soft_knee_bounded_inverse_tonemap` with `soft_knee_bounded_forward_tonemap` in `composite/blend.py`, mapped `+inf -> 1.0` in `style/aces_color.py`, and fixed high-`far/near` OpenGL misclassification and `z_near_meters` metadata loading in `fgpp/frame.py`.
- **Serving Workers & 4-Pipeline Wiring**: Switched `dervgen_serving/_studio/security.py` `"trellis2"` to `trellis2.pipelines.Trellis2ImageTo3DPipeline`, registered `trellis2` and `couture_synth` in `_worker_specs.py`, aligned worker stdin/stdout/stderr & `weights_files`/`ref`/`params.category` IPC contracts, wired `hybrid_3d_pipelines.py` into `synapse worker pipelines`, enforced allowlist `commercial_only=True`, fixed SMPL-22 leg chains & real foot-slip computation, and aligned `DRIVE_COMMERCIAL_WEIGHT_CATALOG` paths and `gnm_v3` `Apache-2.0` license.
- **Anti-Cheat Hardening**: Removed tautological same-rasterizer `IoU=1.0` self-comparison in `ReconBench` `_measure_cross_renderer_iou`, added `--strict-real` on `synapse bench recon`, closed `CompositeRewardModel` `quadforge_tridomain` partial-metric bypass & `evaluate_group(strict_real=...)`, enforced `strict_real` before `MotionBench` Tier-F/`D01`/`D02` early returns, detected partial-horizon sustained levitation in `AnalyticalPhysicsEvaluator`, penalized `MuJoCoPhysicsEvaluator` self-collision/levitation scores, and hardened `provenance_guard.py` recursive dict/string inspection wired into `DINOv2`.
- **Package Metadata & Docs**: Updated `pyproject.toml`, `python/pyproject.toml` (`dervgen-serving 1.1.2`), `synapse/__init__.py`, `README.md`, `ARCHITECTURE.md`, `AGENTS.md`, and `synapse-overview` skill to `v9.0.2`.

## [9.0.0] — 2026-12-13

### Changed, Added & Fixed (`PLAN-0239` · Waves `W0–W4` · `PR-239-02, 10, 11` · AI 3D Asset Core Rearchitecture)
- **4 Canonical Hybrid AI + Classical 3D Asset Pipelines (`synapse.pipeline.hybrid_3d_pipelines`)**: Converged the 7 historical 3D pipelines into `Pipeline A` (AI 3D reconstruction & part generation + `@aether//geo` LOD/CoACD), `Pipeline B` (AI mocap/text-to-motion/auto-rigging & digital human + `@aether//animation` zero-slip IK), `Pipeline C` (LLM/VLM visual-closed-loop `.wgp` direct modeling + native `wgp@0.7.1` 5D verification + hierarchy-preserving `.glb`), and `Pipeline D1` (`Topic 04` frozen `Visual-JEV` QA + `judge_solver_hybrid` `Best-of-N` Test-Time Scaling with zero `training`/`rl`/`rsi` imports).
- **Classical Kernels & Thin Sidecar Cutover (`PR-239-10`)**: Replaced dense `(3N, 3N)` dermal FEM with `O(V+T)` matrix-free PCG, switched WGP-Geo & Cage baking to `@aether//geo` + `fulgur@1.20.1`, retired `dervgen_serving/morph_http.py` (migrated to `forgekit@0.28.1`), and enforced `NEG-239-10` AST guards.
- **Real Commercial Workers & Anti-Cheat Hardening (`PR-239-11` / `NEG-239-11`)**: Upgraded `trellis2_worker` to `Trellis2ImageTo3DPipeline` (`trellis2_4b`, forbidding v1 fallback) and `couture_synth_worker` to multi-part segmented OpenPBR `.glb`; fixed all 6 evaluation flaws across `CompositeRewardModel`, `AnalyticalPhysicsEvaluator`, `MuJoCoPhysicsEvaluator`, `ReconBench`, `FaceTexBench`, and `MotionBench`.

## [8.3.1] — 2026-12-13

### Fixed & Hardened (`RFC 0146` / `PLAN-0241 PR-241R-06` · `R241R-22`, `R241R-23`, `T241R-14`)
- Fixed `assert_anti_distillation_policy(source_model_id="gemini-nano-banana-3")` in `synapse.models.spdx` to unconditionally raise `AntiDistillationViolationError` (`ExitCode 42`) even without `sidecar_meta`, and extended `assert_commercial_training_license` with `sidecar_meta` and automatic sibling `.meta.json` sidecar discovery (`discover_sidecar_meta_paths` / `assert_asset_sidecar_training_allowed`).
- Wired automatic `.meta.json` anti-distillation sidecar enforcement (`ExitCode 42`) into all 4 training ingestion pipelines: `dataset_ingestion.py`, `quad_corpus_ingestor.py`, `quadforge_tracks.py`, and `jev_defect_factory.py`.
- Hardened `SceneLayerNb3Bridge` (`synapse.adapters.scene_layer_nb3_bridge`): fail-closed `ExitCode 43` on moving-camera 3D decal/UV edits missing `camera_view_proj`, unified `> 127` hard-mask threshold with `nano_banana3.py`, symmetric EXIF orientation transposition for both target image and mask with zero silent error swallowing, Lanczos RGBA resampling & full-resolution compositing for `> 2K` edits with `enable_upscale=False`, NB3 standard aspect ratio quantization, and `promote_foreground_indices` bounds validation + `keep_as_matte_card=True` when `settler_fn is None`.

## [8.2.0] — 2026-12-13

### Added & Fixed (`RFC 0146` / `PLAN-0241 PR-241-06` · `R241-F06`, `R241-F14`)
- Added `ExitCode.ANTI_DISTILLATION_VIOLATION` (`42`), `ExitCode.UNANCHORED_MOVING_CAMERA_EDIT` (`43`), `AntiDistillationViolationError`, and `UnanchoredMovingCameraEditError` in `synapse.errors`.
- Added `assert_sidecar_training_allowed` in `synapse.models.spdx` (and wired optional `sidecar_meta` into `assert_anti_distillation_policy`) to mechanically reject `training_allowed=False` and `source_provider="gemini-nano-banana-3"` sidecars with `ExitCode 42`.
- Fixed `NanoBanana3Adapter._apply_hard_mask_visible_lock` to preserve full 4-channel RGBA alpha and compute `unmasked_drift_delta_e00` post-lock (`0.0`) while retaining `pre_lock_unmasked_drift_delta_e00` telemetry.
- Added stateless bidirectional `SceneLayerNb3Bridge` (`synapse.adapters.scene_layer_nb3_bridge`) for 3D Cryptomatte zero-drift editing, `ProjectiveDecalLayerIR` / UV patch emission, optional `4K`/`8K` upscale + re-mask, `.meta.json` sidecar stamping, and reverse `2.5D` multiplane blocking with pluggable `settler_fn` foreground promotion.

## [8.1.3] — 2026-12-11

### Added & Fixed (`SYN-RFC-0083`, `RFC 0132` & Review Audit · `synapse#611–#613`)
- **`#611`**: Aligned `SYN-RFC-0083` gravity inversion and makeup decoupling with `@aether 0.18.5` (package version bumped to `8.1.3`).
- **`#612`**: Enforced `RFC 0132` compliance allowlist & high-elastic strain/thin-fold bounds at runtime in `synapse.recon`.
- **`#613`**: Added Nano Banana 3 web practices audit and adoption plan under `docs/`.

## [8.1.0] — 2026-12-10

### `PLAN-M97-M101` — Synapse v8.1 Consolidation, Security Hardening, Strict Typing, Deduplication & Docs Hygiene (`24/24 PRs` · `synapse#551–#575`)
- **Post-v8.0 Audit & Plan (`#551`)**: Published 5-dimension review (`docs/audit-synapse-v8-post-landing-review-2026-12.md`, 48 findings `GAP-97-01..48`) and 5-wave / 24-PR plan (`docs/plan-m97-m101-synapse-v8-1-consolidation-and-hygiene.md`).
- **Wave 1 (`M97`, 7/7 PRs · `#552–#558`)**:
  - `PR-M97-01` (`#552`): Restored fail-closed `just py-lint` / `just py-typecheck` (removed tail `import?` override & `|| true`), aligned `sync_ruff_ssot.py`, broke top-level `cli ↔ pipeline` cycle via Tier-2 `synapse.recon.wgp_geo.vision_ingest`, and split `foundary_client.py` (1,287 LOC → 4 modules) with retry/auth/streaming hardening.
  - `PR-M97-02` (`#554`): Registered `ClipEmbedAdapter` (`clip_embed`, bringing canonical serving services to **42**), enforced fail-closed non-loopback Bearer auth, protected `/api/v1/morph/health`, redacted `cas_dir` from `/healthz`, locked localhost CORS, blocked `face_morph_edit` client `test_fixture_override` bypasses, sandboxed `_studio/dispatch_native.py` image loading, and fixed `_DEFAULT_SERVING_VERSION`.
  - `PR-M97-03` (`#555`): Eliminated remote `pickle.loads()` RCE in `mocap/_gdrive`, added `_RestrictedNumpyUnpickler`, enforced `torch.load(..., weights_only=True)`, migrated `clip_embedding.py` and fetch scripts to pinned-IP `safe_urlopen()` + bounded zlib decompression with separated image/callback host allowlists, and upgraded `architecture_hygiene_guard.py` to scan `scripts/` and detect `SEC-OPENER-OPEN`/`SEC-PICKLE`/`SEC-TORCH-LOAD`.
  - `PR-M97-04` (`#556`): Replaced 4 fake-green CLI benchmark branches in `cli/_bench_domains.py`, purged hardcoded/clamped metrics in `blueprint_bench.py` with real `--mode curated` asset loading, closed Gate B DSL round-trip + explicit `Tier-S` / `tautological_self_check` surfacing in `wgp_roundtrip_bench.py`, fixed `wgp_geo_reward.py` negative penalty clamping, and honestly labeled 4 proxy serving adapters as `experimental_proxy`.
  - `PR-M97-05` (`#557`): Resolved all **159 `mypy --strict` errors → 0 errors** across `python/synapse`, `python/dervgen_serving`, and `tools/`, fixing real runtime bugs in `morph/perception.py`, `morph/_mcp_live_route_step.py`, `recon/pipeline.py`, and `blueprint_bench.py`.
  - `PR-M97-06` (`#558`): Hardened `SYN-RFC-0077` & `SYN-RFC-0078` geometry/topology/assembler/compiler correctness (self-merge guards, path-traversal guards, `math.isfinite` & scaled `min_wall_mm`, OBJ/GLB cap parity, atomic manifest writes, deterministic `np.maximum.at` Z-buffer).
  - `PR-M97-07` (`#553`): Hardened `WgpGeoBlueprint.blueprint_id` & `FieldLeafOp.pack_relpath` sandboxing, hardened `GeminiVlmWgpBackend` (`repr=False`, `NEG-BP03` provenance round-trip, bounded reads/timeouts), split `wgp_geo/operators.py` & `inverse_decomposer.py` to achieve 0 `architecture_hygiene_guard` violations, and sealed all 4 `WGP-Calib-v1` oracles.
- **Wave 2 (`M98`, 5/5 PRs · `#563–#567`)**:
  - `PR-M98-01` (`#563`): Aligned `SYN-RFC-0077` 3-repo wire contract (`blueprint_guides.v1`) across `synapse`, `aether`, and `forgekit`.
  - `PR-M98-02` (`#564`): Closed `SYN-RFC-0078` 4-repo wire alignment across `wgp`, `aether`, `forgekit`, and `asset-forge`.
  - `PR-M98-03` (`#565`): Broke all 6 file-level runtime import SCCs (including 18-file `dervgen_serving` SCC & 11-file `synapse.pipeline` SCC) and upgraded `tools/import_dag_guard.py` to dual-repo file-level Tarjan SCC enforcement.
  - `PR-M98-04` (`#566`): Moved `morph/http_service.py` → `dervgen_serving/morph_http.py` (0 `HTTPStatus` in `python/synapse/`), moved `morph/cli.py` → `synapse/cli/_morph.py`, hardened CLI/script JSON error handling, upgraded `wire_guard.py` to 10/10 schema Python alignment (36-stage enum), and expanded `verify_cross_repo_contracts.py` to **11/11** live sibling checks (`fulgur`/`caelum-core`/`asset-vault` HMAC).
  - `PR-M98-05` (`#567`): Removed 5 orphan root C++/Bazel configs & unused `pybind11`, added `[tool.uv.workspace] members = ["python"]` with locked `uv.lock`, and modernized `.github/workflows/ci.yml` (removed deleted `tools/data-inspector` jobs, added `dervgen_serving` strict mypy, `ruff format --check`, `architecture_hygiene_guard`, `uv lock --check`).
- **Wave 3 (`M99`, 5/5 PRs · `#568–#572`)**:
  - `PR-M99-01` (`#568`): Refactored all 23 mechanical split files (`part_1..4.py`, `_benchmarks_runner_{5,6}.py`, `_controller_core_4.py`, `_v2a_stage{1,23}.py`) into domain-cohesive modules, replaced 80 non-CLI `print()` calls, removed 7 blanket Ruff exemptions, and added `ARCH-MECH-SPLIT` ban.
  - `PR-M99-02` (`#569`): Consolidated GLB/PNG codecs into `synapse.io` (with `IO-RAW-CODEC` AST ban), added `synapse.io.report_kit` / `synapse.viewer.report_kit`, `synapse.bridge.http_json`, and `render_core.rasterizer.rasterize_ortho_normal_diagnostic`.
  - `PR-M99-03` (`#570`): Retired and deleted all 18 legacy shims (15 `synapse.recon.*` mocap shims + `_png_stdlib.py` + `_license_guard.py` + `render_core/backend.py`), verified zero internal `DeprecationWarning`, and unified `compute_vertex_normals` in Tier-0 `render_core.mesh`.
  - `PR-M99-04` (`#571`): Removed persistent `scripts/dev_preview_viewer.py` (`NG-1`), added one-way `ENTROPY-RATCHET-SLACK` auto-tightening to `architecture_hygiene_guard.py`, unified `synapse bench wgp` CLI + 4 `justfile` recipes, and decomposed 729-LOC `_execute_live_route_step`.
  - `PR-M99-05` (`#572`): Deleted byte-duplicate `gt_asset_catalog.json` & 3 duplicate OmniMorph GLBs, compacted `mock_clean.json`/`mock_perturbed_baseline.json` (-15,176 lines net), retired 3 obsolete Colab scripts, and added `tests/_helpers/`.
- **Wave 4 (`M100`, 4/4 PRs · `#559–#562`)**:
  - `PR-M100-01` (`#559`): Reconciled `docs/WIRE_CONTRACTS.md`, aligned `SYN-RFC-0072/0076/0077` statuses, marked archived plans/reviews `superseded`, and added `tests/test_wire_contracts_doc_sync.py`.
  - `PR-M100-02` (`#560`): Synchronized `README.md`, `ARCHITECTURE.md`, `AGENTS.md`, `CHANGELOG.md`, and `SYN-RFC-0078-DELIVERY-AND-USER-GUIDE.md` against live code counts and runnable `.wgp` examples.
  - `PR-M100-03` (`#561`): Archived 11 stale root docs into `docs/archive/`, removed `docs/ARCHITECTURE.md` stub, and slimmed `docs/IMPLEMENTATION_PLAN.md` from 184 KB to `<15 KB`.
  - `PR-M100-04` (`#562`): Slimmed `google-colab-environment/SKILL.md` to a `<3 KB` pointer, cleaned Colab README/IO spec & retired `caelum.camera.fgpp_exporter` refs, deduplicated benchmark SOPs, and added 3 domain Skills.
- **Wave 5 (`M101`, 3/3 PRs · `#573–#575`)**:
  - `PR-M101-01` (`#573`): Fixed `refine/pipeline.py` candidate dispatch (`("flux", "qwen_image_edit")`, fail-closed Exit 30), wired real offload hooks in `VRAMBudgetManager`, and added fail-closed `trellis2`/`couture_synth`/`diffusion_renderer` serving workers.
  - `PR-M101-02` (`#574`): Expanded `data/manifests/decontam_simhash.lock.json` to all **7 canonical benchmark suites** (124 entries: 110 `geometry_3d` + 14 `image_perceptual_2d`) with real compiled 3D `compute_geometry_simhash64` for `wgp-calib-v1` & `wgp-roundtrip-bench-v1`, plus `NEG-M101-02` Tier-G anti-fabrication tests.
  - `PR-M101-03` (`#575`): Bumped **`synapse` → `8.1.0`** and **`dervgen-serving` → `1.1.0`**, refreshed `uv.lock`, added v8.1.0/1.1.0 version parity guards in `wire_guard.py`, and sealed honest `L2` / cross-repo signoff in `data/baselines/v8_1_signoff_report.json` (with Colab L4/A100 `Tier-G` GPU replay commands explicitly tracked as `pending_gpu_runtime`).

### Post-v8.0 Feature Landings (`synapse#524–#550`)
- **Colab L4 Tier-G & Security/Studio Integrations (`#524–#533`)**: Colab L4 real-GPU validation harnesses, `PLAN-0207` / `PLAN-0210` integrations, `face_morph_edit` & `clip_embedding` serving adapters, and `foundary_client` async/tunnel support (`#540`).
- **`SYN-RFC-0077` (`BlueprintAssembly-v1` · `#534–#537`)**: Nano Banana 3 wireframe/contact-sheet ingestion, 512-layer single/triplanar SDF growth + pure-quad `QuadLoft`, 4-color topology guide projection, 4-connector modular assembly (`blueprint_grow_part`/`blueprint_assemble` stages), and `BlueprintBench-v1` Curator & zero-CDN HTML review dashboard.
- **`SYN-RFC-0078` (`WgpGeoRoundTrip-v1`) & `WGP-Calib-v1` (`#538–#550`)**: `WGP-Geo v1.0` declarative `.wgp` DSL & 8 deterministic operators (`wgp_geo_compile`/`wgp_geo_decompose` stages), 24-asset `WGP-RoundTrip-Bench v1` three-gate harness, `contour_snap` & `inverse_decomposer` (hollow cavity + C-handle + `GeminiVlmWgpBackend`), `wgp_geo_reward.py` (`NEG-BP03`), `@aether//geo` native `profile_sweep` bridge, and 10-model `WGP-Calib-v1` four-oracle verification suite (`WC01..WC10.wgp`).

## [8.0.0] — 2026-12-10

### `PLAN-M92-M96`: Synapse v8.0 Hardening, Cross-Repo Closure, Vertical Slice Verification & Architecture Convergence (`30/30 PRs`)

#### Milestone `M92` — Security, SPDX SSOT, Anti-Cheat & Baseline Provenance (`synapse#493–#499`)
- **Audit & `v8.0` Plan (`#493`)**: Published full-repo holistic review (`docs/AUDIT-SYNAPSE-HOLISTIC-REVIEW-2026-12.md`), North-Star goals (`docs/DESIGN-GOALS-SYNAPSE-V8-NORTH-STAR.md`), and 30-PR executable closure plan (`docs/archive/plans/PLAN-M92-M96-SYNAPSE-V8-HARDENING-AND-CLOSURE.md`).
- **Security Hardening (`PR-M92-01` · `#494`)**: Eliminated `/api/v1/morph/run` RCE, removed `synapse morph --serve`, locked server-authoritative `allow_mock`/`strict_real_3d` with Bearer auth & CORS allowlist in `dervgen_serving`, bounded zlib decompression, stripped auth headers on cross-origin redirects, and replaced all raw `urllib.request.urlopen` calls with `safe_urlopen`.
- **SPDX SSOT & Anti-Distillation Firewall (`PR-M92-02` · `#495`)**: Consolidated 7 diverging SPDX allowlists into `synapse.models.spdx`, centralized all model profiles in `models/profiles.py`, enforced `enforce_commercial_firewall=True` across all 13 non-commercial serving adapters, and closed shard metadata propagation in training/RL.
- **Anti-Cheat Purge (`PR-M92-03` · `#496`)**: Purged tautological/fabricated metrics across `face_tex`, `morph`, `recon/delight`, `recon/multiview`, `couture/bench` (upgrading all 7 fixture `.glb` files with real orthonormal `TANGENT`), `physics/skeleton_recovery`, and `recon/domains`.
- **Metrics Honesty & Baseline Provenance Tiers (`PR-M92-04` · `#497`)**: Fixed `uv_stretch` `[1.0, inf)` normalization and non-double-pooling in `bench/compare.py`; blocked `dino_is_proxy`/`lpips_vgg_is_proxy` in `evaluate_metrics_gate`; added DINOv2 & R3D-18 caching + CUDA + `<16f` FVD proxy guard; sanitized all baseline JSONs to strict RFC-8259 with explicit `provenance_tier` (`Tier-S`/`Tier-C`/`Tier-G`).
- **Worker Stages, Connectors, CLI & Schemas (`PR-M92-05` · `#498`)**: Fixed `inspect_refine` mesh-vs-JSON output separation, `video_to_asset` Stage 1 skip + injectable `DonorVaultConnector`/`RenderFarmConnector`, `fgpp_validate` full EXR/matrix checks, fail-closed `neural_video_generate`/`kinematic_distill`, unified CLI exit codes (`morph`, `couture-synth`, `face-texture`, `lora`), and synced `fgpp.v1.0` & `job_bundle.v1.0` JSON schemas.
- **Guard Hardening & Doc Governance (`PR-M92-06` · `#499`)**: Hardened `wire_guard.py` (10/10 schemas, real `save_metadata()` probe, strict identifier-boundary C++ `@aether//style` parser, `SYN-RFC-0073..0076`), `import_dag_guard.py` (`dervgen_serving` + UTF-8 fail-closed), and `sync_ruff_ssot.py`.

#### Milestone `M93` — Cross-Repo Ecosystem Convergence (`synapse#500–#503`, `foundary#252`, `asset-vault#192`, `render-farm#243`)
- **Embedding Parity & Serving Alignment (`PR-M93-01` · `#500`, `asset-vault#192`)**: Aligned `dervgen_serving/clip_embedding.py` (`clip-vit-base-patch32`, `dinov2-vitb14`) with `asset-vault` `pgvector` visual/hybrid search.
- **StyleProfile v2.1.0 & CommandIR Alignment (`PR-M93-02` · `#501`)**: Synchronized `@aether//style 2.1.0` and `tecton` `CommandIR` fields across C++/TS/Python.
- **HTTP Bridge Payload & Cloud Orchestration Closure (`PR-M93-03` · `#502`, `PR-M93-04` · `#503`)**: Wired real payloads for 5 HTTP bridges (`foundary_client`, `sam2_transport`, `diffusion_renderer`, `caelum_bridge`, `aether_bridge`), removed cross-modality fallback in `ProviderRouter`, and implemented async long-running `GoogleGenAITransport` polling.
- **Cross-Repo Companions (`PR-M93-05` · `foundary#252`, `PR-M93-06` · `render-farm#243`)**: Aligned `foundary` `serving_recipes.go` CLI flags & VRAM tables and registered `SynapseWorkerExecutor` in `render-farm` `default_registry.go`.

#### Milestone `M94` — Vertical Slice Algorithms & Real-GPU Anti-Cheat (`synapse#504–#508, #520`)
- **Video, Flow-Matching, RL & RSI (`PR-M94-01..03` · `#504–#506`)**: Fixed camera-space spatial memory rotation & warm-start latent fusion in `Wan`/`VACE`/`Scheduler`; aligned Flow-Matching velocity `v = eps - x_0`, `ControlNeXtPatchifyStem` gradient hook, streaming `FrameBucketSampler`, `fp16`/`bf16` `FlowGRPOTrainer`, and `WanVaeDecodedCandidateBuilder`; wired real `PreferencePair` JSONL ingestion & DPO/RSI promotion gates.
- **Couture, Domains, Face HF, Refine & MuJoCo (`PR-M94-04..05` · `#507–#508`)**: Delivered real multi-part `.glb` export in `couture_synth`, generalized winding-number SDF sign detection, 4K `NEG-FT03`-guarded face micro-detail residuals, strict full-frame `LocalRefinementPipeline`, real Mitsuba 3 `load_dict`, and self-collision-enabled `MuJoCoPhysicsEvaluator`.
- **Real-GPU Anti-Cheat Closure (`PR-M94-06` · `#520`)**: Purged inverse-luminance E1 pseudo-depth and E7 stick-figure pseudo-Oracle in `scripts/_colab_real_gpu.py`, enforced `NEG-V8-07` Fail-Closed Exit `30`/`40` in `colab_runner.py`, and recorded honest `Tier-G` Colab GPU execution status in `data/manifests/gpu_tier_g_execution_status.json`.

#### Milestone `M95` — Architecture Convergence & Slimming (`synapse#510–#511, #515–#516, #518–#519`)
- **Shared I/O & Package Extraction (`PR-M95-01..03` · `#510, #511, #515`)**: Consolidated GLB/OBJ/SHA256 into Tier-1 `synapse.io`, consolidated bounded `wire_codec`, extracted Tier-2 `synapse.mocap`, and decomposed Top-20 monoliths to `<= 800 LOC`.
- **5 Canonical Bench Suites, Slimmed `scripts/` & External Assets (`PR-M95-04..06` · `#516, #518, #519`)**: Unified 15 benchmark suites into `synapse bench <video|recon|face|motion|quality>`, sank 5 giant scripts (8.5k LOC) into package modules + unified 3 Colab Nightly runners, and ingested `batch_nb3_pilot_v1` 2K PNGs into `decontam_simhash.lock.json` (`image_perceptual_2d`).

#### Milestone `M96` — Governance Guards, Vertical Slice Signoff & `v8.0.0` Seal (`synapse#512–#514, #521–#522, PR-M96-06`)
- **Data-Inspector Retirement & Automated Guards (`PR-M96-01..03` · `#512–#514`)**: Retired `tools/data-inspector/` (Option A), added `scripts/verify_cross_repo_contracts.py` (6/6 sibling repos), and added AST security/SPDX/LOC/Tier-honesty gate `tools/architecture_hygiene_guard.py`.
- **Full-Repo Verification & `VS-1..VS-4` Signoff (`PR-M96-04..05` · `#521–#522`)**: Added `dervgen_serving` security regression matrix, resolved split regressions to achieve **2,593 passed / 0 failed** on `ubuntu24`, and added `scripts/verify_v8_vertical_slices.py` + honest `L2` signoff report `data/manifests/v8_l3_signoff_report.json`.
- **`Release v8.0.0` Seal (`PR-M96-06`)**: Bumped `synapse` to `8.0.0` and `dervgen-serving` to `1.0.0`, upgraded living SSOT docs (`README.md`, `ARCHITECTURE.md`, `CHANGELOG.md`, `SKILL.md`) with honest `L0–L3` readiness, and archived 5 completed plans into `docs/archive/plans/`.

### M88–M91, GNM-v3, HY-Motion 1.0 & EvalExpand-v1 (`synapse#412–#492`)
- **Pipeline & Serving Closure (`PLAN-M88` · `#417–#434`)**: Decoupled `video_to_asset` into `synapse.pipeline`, wired real `fgpp_dir`/`sam2_mask`/`caelum_aov`/`style_profile` stages, and added live serving parity tests.
- **Datasets, Compliance & Licenses (`PLAN-M89` · `#420, #436–#440`)**: Remediated SPDX mislabels, created `decontam_simhash.lock.json`, fixed Track B `97f` Beauty GT & `AssetRegistry` URLs, and added Tier-Git `<=15 MiB` fixtures.
- **Google GNM-v3 Head (`PLAN-GNM-HEAD-INTEGRATION` · `#419–#441`, promoted to `RFC 0127`)**: Pure NumPy LBS runtime, UV split/V-axis fix, grouped BA, `face_gnm_fit` serving, `FaceTexBench-v2` unbiased ablation, and UDIM `1002–1007` GLB export.
- **Tencent HY-Motion 1.0 (`SYN-RFC-0075` · `#451–#468`)**: `o6dp` 201D codec, 2-stage serving offload with EU-27/MAU/anti-distillation firewall (`NEG-HM01`), `text_to_motion` stage, GNM fusion, and clean-room SSAE evaluation.
- **EvalExpand-v1 (`SYN-RFC-0076` · `#471–#489`)**: 14/14 4-track coverage probes, 10 Tier-1 domain metrics, `DecontamLock` + `defect_synth`, NB3 web asset ingest + ToS guard, `Couture S1→S6`, `GenTex-Bench`, `Dynamic4D-Bench`, and `RSI-Flywheel-Eval`.

### Post-v7.2.0 Remediation & Fail-Closed Closure (`synapse#409, #410`)
- **Live `video-to-asset` CLI, `wan4`/`vdm` Serving & Fail-Closed DINOv2 (`PR #409` / `PLAN-0196 PR-196-10`)**: Wired live Foundary/Asset-Vault/ForgeKit-Gateway/Render-Farm HTTP orchestration into `synapse video-to-asset <plan|probe|run>`, added `wan4_open` and `vdm_upscaler_8k` serving adapters in `dervgen_serving.studio_adapters`, and enforced fail-closed `dinov2_torch` probing in `DonorProbeRouter`.
- **Fail-Closed `couture-synth`, WAV RMS Visemes & Serving Adapters (`PR #410`)**: Enforced `ExitCode.BACKEND_UNAVAILABLE (30)` in `run_couture_synth` unless `--serving-url` / `DERVGEN_SERVING_URL` / `SYNAPSE_COUTURE_WEIGHTS_DIR` or explicit `--dry-run-contract` is provided; added `trellis2_4b` & `hunyuan3d_part` serving adapters and WAV RMS energy-to-viseme extraction in `synapse.recon.viseme_performance`.

## [7.2.0] — 2026-12-08

### RFC 0124 OmniMorph & Domain-Aware 3D Recon Release (`synapse#404, #405, #407`)
- **OmniMorph Phase 0–2 Core (`PR #405`)**: Implemented RFC 0124 Phase 0–2 sanitizer, dual-ellipse calibrator, and 5D attribution (`synapse.morph`).
- **OmniMorph Controller, CLI, Slice-0 & Benchmarks (`PR #407`)**: Added `OmniMorphController`, `synapse morph` CLI, Slice-0 pilots, and 46-case benchmarks (`tests/test_omnimorph_*.py`).
- **Domain-Aware 3D Recon (`PR #404`)**: Added domain-aware 3D recon `DomainPacks`, domain benchmark, and `SYN-RFC-0074`.

## [7.1.0] — 2026-12-08

### RFC 0116 & SYN-RFC-0073 Release (`synapse#400, #402`)
- **Video-to-Asset Orchestration & Profiles (`PR #400`)**: Added `synapse.orchestration.ProviderRouter`, `synapse.recon.DonorProbeRouter` (768-dim donor retrieval routing), `synapse video-to-asset` CLI entrypoint, and 4 additional Studio model profiles (`wan4_open`, `diffusion_renderer`, `gvhmr_motion`, `vdm_upscaler_8k`) with matching `dervgen-serving` (`0.2.1`) postprocess routing bypasses.
- **Couture Hero Synthesis & WGP 2.1 Audio Visemes (`PR #402`)**: Added `synapse.couture` (`couture-synth` CLI) and `synapse.recon.viseme_performance` (`AudioSampleClock` 15-viseme track).

### Post-v7.0.0 Tech Debt Closure (`M71–M73` · `PR-TD201 ~ PR-TD206` · `synapse#295–#299, #301`)
- **RL & Physics Fidelity (`PR #295`)**: Added `_build_default_latent_candidate`, explicit `update_scheduler`/`observe_hacking` flags, and surfaced `skipped_steps` in `FlowGRPOTrainer`; upgraded `MuJoCoPhysicsEvaluator` to generate full 16-body articulated humanoids (`_build_articulated_mjcf`) with Y-up ground collision groups and DoF/CoM drift scoring.
- **Cross-Platform Inspector & C++ Modularization (`PR #296`)**: Migrated `inspector_shm_server.*` off raw Win32/POSIX headers onto `@aether//fs` + `@aether//pal:shm`; split `inspector_app.cc` (`1,923` LOC) into `inspector_mesh_io`, `inspector_rasterizer`, and `inspector_app` (`<= 625` LOC), dropping `SYNAPSE_HAS_TINYEXR`.
- **Job & Orchestrator Consolidation (`PR #297`)**: Unified anatomical refine jobs into `run_anatomical_refine_job` and RL/LoRA training into `run_flow_grpo_training` / `run_local_dpo_construct_job` (removing `cli/_lora.py` `min(max_steps, 5)` cap); wired `EnsembleJevCritic` and `ActiveLearningSelector` into `RLRSIRoundSummary`.
- **Sunset Shims, Infra & Gates (`PR #298`)**: Removed `v7.0.0` sunset shims (`synapse.generators/`, `bench/{camera,conditions,procedural,rasterizer}.py`, `_lab_to_srgb_float`, `to_preference_pair`); unpinned `/var/cache/bazel` and added `--all-extensions` in `build_native.py`; shared `build_mock_dit_backbone` in `colab_runner.py`, thread-safe LPIPS cache, and `GateVerdict.skipped_checks`.
- **Python Monolith Splits & Strict Typing (`PR #299`)**: Split `bench_runner.py`, `recon/delight.py`, `training/trainer.py`, and `scripts/prepare_datasets.py` (`<= 722` LOC per module with full re-export facades); narrowed `except Exception` catches in 5 modules; eliminated CLI/camera `# type: ignore[arg-type]`/`[type-arg]` suppressions.
- **CI Hardening, Doc Sync & Plan Archival (`PR #301`)**: Raised `.github/workflows/ci.yml` mypy floor to `300+` (`326` files checked), removed silent `npm ci` fallback, synced `AGENTS.md` to `>=3.12`, cleaned stale `synapse._c_geometry` references, archived 7 completed plans, and landed [`docs/plans/PLAN-M71-M73-TECH-DEBT-CLOSURE.md`](docs/archive/plans/PLAN-M71-M73-TECH-DEBT-CLOSURE.md).

## [7.0.0] — 2026-11-30

### Horizon 16 (`M65–M70` · `SYN-RFC-0070` · `PR-RL01 ~ PR-RL16`) — RL-Augmented 3D LoRA & Physical Self-Evolution
- **Offline Spatial/Temporal DPO Tracks (`M65` · `PR #282`)**: Added 3D defect face mask projection (`synapse.recon.geometry.defects`), `@aether//metrics` `hausdorff_mm` Hausdorff distance, dual-track `LocalDPOPairConstructor` (procedural + fail-closed `VaceAdapter` inpaint), `DenseDPOAligner` under `t: 0→1` & Rule R7 static penalty, M-DPO/LocalDPO/DenseDPO `DiffusionDPOLoss`, paired WebDataset shards, and `--mode` CLI/stage routing.
- **4-Layer Composite Reward, Self-Paced Curriculum & Hacking Defense (`M66` · `PR #284`)**: Registered `ExitCode.REWARD_HACKING=60`, `EMPTY_ADVANTAGE_GROUP=61`, `PHYSICS_SOLVER_FAILURE=62`; added `CompositeRewardModel` (`hard_veto` vs `grpo_shaped`), Hi3DEval `EnsembleJevCritic`, `identity_embedding_sim`, hysteresis `SelfPacedRewardScheduler`, and 4-signal `RewardHackingDetector` with Rule R5 weight boost.
- **Physical Motion Evaluation (`M68` · `PR #285`)**: Added Tier-2 `synapse.physics` (`AnalyticalPhysicsEvaluator` Y-up ZMP + BVH penetration, Apache-2.0 `Humanoid53SkeletonProtocol`, and lazy-imported `[physics]` `MuJoCoPhysicsEvaluator`), wired Layer 2 into `CompositeRewardModel` and `DualVerifierEngine`.
- **Online Flow-GRPO & Multi-Seed Pair Mining (`M67` · `PR #286`)**: Added `t: 0→1` `SDEExplorer`, `DenoisingReductionSchedule`, 3-phase decoupled `FlowGRPOTrainer`, `MultiSeedVariationMiner` (Layer-0 floor + 20% Rule R2 golden anchor), and 4-signal `ActiveLearningSelector`.
- **External 3D Corpus & Closed-Loop Orchestrator (`M69` · `PR #287`)**: Extended `AssetSource.TANKS_AND_TEMPLES` & `AssetRegistry.scan_local_corpus()`, added `synapse.training.dataset_ingestion` unifying 6 external 3D corpora, and `synapse.rl.RLRSIClosedLoopOrchestrator` with 50-scenario monotonic promotion + quarantine rollback.
- **CLI, RFC-0039 Stages, E7 & Release Seal (`M70`)**: Added `synapse rl` (5 subcommands), `lora train --mode=grpo`, 4 RFC-0039 `rl_*` pipeline stages, `E7` verification in `run_cpu_verification.py` & `colab_runner.py`, and `_check_horizon16_contracts()` in `tools/wire_guard.py`.

## [6.1.0] — 2026-11-30

### Horizon 15 & M64 Remediation (`M61–M64` · `synapse#263–#277`, `aether#673–#677`, `caelum-core#613`, `fulgur#602–#607`)
- **Layer-0 `@aether` Acceleration Bridges (`PR-RU02`, `PR-RU03`, `PR-RU05`, `PR-RU06`, `PR-RU13`)**: Connected `aether_metrics` (FLIP, tiled PSNR, error heatmap, HDR comparison, ACEScg 1.3 & tone mapping) and `aether_geo` (`@aether//render_math` L2 SH basis, cosine irradiance, SH rotation & Cryptomatte MD5 `uint32` hash; `meshoptimizer` QEM decimation with vertex compaction; `@aether//io` multi-format mesh loader) with pure NumPy Python Oracles and non-sticky lookup delegation.
- **Track-A `caelum-core` & Track-B `fulgur` True Physical Pipelines (`PR-RU01`, `PR-RU04`, `PR-RU07`, `PR-RU08`, `PR-RU11`, `PR-RU12`)**: Added `fgpp.v1` ↔ `fgpp.v1.0` compatibility (`extract_intrinsics_from_proj_row()` unifying Vulkan negative `p11` and optical center formulas), lossless `R32_UINT` `Cryptomatte.ID` readback via `fulgur_render_graph_readback_pin_r32u` & `FgppPackager`, populated real Cornell-box geometry in `prepare_datasets._try_export_fulgur_in_process()`, integrated `FGPPBatchSession`, decoupled `has_firefly_detector()` from `has_caelum_metrics()` with isolated `sys.path` probing, wired `fulgur.diff_raster` (`execution_device` + `used_slang_kernel` telemetry), and packed 256B `GaussianSplatPoint` SSBOs for `fulgur` GPU preview.
- **Registry, Governance & Parity Gates (`PR-RU09`, `PR-RU10`, `PR #273`, `PR-RU14`)**: Retired legacy stub references (`fulgur_slang`, `caelum.camera.fgpp_exporter`), added 7 dual-track parity & cold-import isolation gates (`tests/test_upstream_reuse_parity.py`), enabled private `pypi/bcr.dervgen.com` resolution, and added `_check_horizon15_contracts()` in `tools/wire_guard.py`.

## [6.0.0] — 2026-11-28

### Horizon 14 (`M53–M60` · `synapse#229–#244`) — 9 Industry Frontier Integrations & 50-Scenario Benchmark
- **Video & Lighting Adapters**: Added `VaceAdapter`, `FLF2V`, `ConditionScheduler` extensions, and `DiffusionRenderer` dual-track inverse lighting & 8-light augmentation.
- **Reconstruction & Spatial Segmentation**: Added `TRELLIS.2` O-Voxel + `TopologyPolicy`, `SAM 2.1` video segmentation, `Spatia` spatial memory, `Mask-Aware LoRA`, `4-bit NF4 QLoRA`, `FrameBucketSampler` auto-tuning, `KHR_gaussian_splatting` glTF/SPZ I/O, and expanded `Synapse-Bench` from 40 to **50 scenarios**.

- **Unified `aether v0.7.2` Alignment (`aether#575`, `v0.7.2` Release)**: Aligned `[traceboard]` optional dependency (`aether-traceboard>=0.7.2`), CI/Colab fallback installs, missing-dependency hints (`@v0.7.2#subdirectory=traceboard/python`), and Traceboard integration docs with `dervgen/aether` lockstep `0.7.2`.

### Traceboard Post-Review Hardening (`aether#569` `v0.1.1` & `synapse` polish)
- **Layer 0 `aether-traceboard v0.1.1` (`aether#569`)**: Made Python `_evaluate_comparison_pass` and C++ `ProbeContext::logComparison` fail closed on non-finite (`NaN`/`Inf`) metrics/thresholds, coerced NumPy scalar types (`np.bool_`, `np.integer`, `np.floating`) in JSON sanitization, held `Probe._lock` across `on_run_open` and `RUN_START` emission with `_active = False` until `RUN_START` completes, and fixed `FileCollector` UTF-8 multi-byte truncation boundaries.
- **Synapse hardening & docs reconciliation**: Enforced `workspace_root` sandboxing on manifest-supplied Traceboard paths in `bundle_worker.py`, emitted `LocalRefinementPipeline(strict=True)` Traceboard comparison/scalar telemetry before raising `QualityGateError`, forwarded `step=step` through `StatelessLoRATrainer._dpo_step()`, tightened `_accepts_kwarg()` against `**kwargs`, updated missing-dependency install hints to the pinned release URL, added `has_tb` CI smoke visibility, and reconciled Traceboard documentation/changelogs.

### Traceboard Remediation, Wire Parity & Rich-Media Hardening (`PR-TR01`–`PR-TR08`: `aether#557`–`#560`, `traceboard-python-v0.1.0`, `synapse#215`–`#219`, `caelum-core#557`, `all-overview#770`)
- **Layer 0 `aether-traceboard v0.1.0` Wire Parity & Release (`aether#557`, `#558`, `#560`, `traceboard-python-v0.1.0`)**: Fixed `.tbevt` `payloadLength = tagLen + len(payload)`, incremental CRC-32, strict RFC 8259 JSON, `STAGE_END` status & `ARTIFACT` metadata; established bi-directional C++↔Python golden interop tests (`bazel test //traceboard:test_golden_interop` + `pytest tests/golden/`); eliminated runtime `typing_extensions`, excluded `tests/` from wheel, cleared `mypy --strict` & `ruff`, and published `traceboard-python-v0.1.0`.
- **Wave TR-2 Runtime, CLI & SSOT Remediation (`synapse#215`–`#217`)**: Added `ProbeProtocol`/`StageProtocol` with `RLock` atomic rollback in `synapse.observability`; exposed shared `--traceboard [LOG_DIR]` across subcommands (`synapse bench --traceboard ...`, `synapse --traceboard ...`, `synapse worker run --traceboard ...`); fixed `BenchPipelineRunner` fail verdicts, monotonic `step` tracking, low-cardinality verifier/inspector tags + `compute_pillar_scores()` SSOT, Colab NVMe-first staging, `run_cpu_verification.py` `finally:` flushes, typed `MagicMock(spec=...)`, and CI `.tbevt` binary verification (`5/5` green).
- **Wave TR-3 Rich Media & Cross-Repo Closure (`synapse#218`, `PR-TR08`, `caelum-core#557`, `all-overview#770`)**: Added `bound_image_u8()`, `safe_log_image()`, and `safe_log_histogram()`; wired Traceboard into `bundle_worker` (`SYNAPSE_TRACEBOARD_DIR` / `JobBundle`), `ConditionScheduler`, `LocalRefinementPipeline` (`COMPARISON`), `BenchPipelineRunner` (`--tb-media`), and `render_comparison_html` (`ARTIFACT`); migrated `caelum-core` helpers to `aether-traceboard` v0.1 API and recorded `DUP-17` golden interop gate in `all-overview`.

### Traceboard Python SDK & Synapse Observability Integration (`#204`–`#212`, paired with `dervgen/aether#523`–`#525`)
- **Observability core & CLI (`#204`, `#205`, `#212`)**: Added PEP 562 lazy `synapse.observability` wrapper (`init_traceboard`, `get_probe`, `shutdown_traceboard`, `traceboard_stage`), registered `observability` in Tier 0 of `tools/import_dag_guard.py`, added `[traceboard]` optional extra (`aether-traceboard>=0.1.0`), and wired `--traceboard LOG_DIR` into `synapse` and `synapse-bench`.
- **Module instrumentation (`#206`–`#209`, `#212`)**: Added non-invasive Traceboard telemetry across 9 subsystems (`adapters`, `bench`, `composite`, `inspect`, `pipeline`, `recon`, `rsi`, `style`, `training`) with zero runtime overhead when uninitialized or absent.
- **Colab / CI / Dual-Track Export (`#210`, `#211`, `#212`)**: Added `--traceboard` to `scripts/colab_runner.py` and `scripts/run_cpu_verification.py`, added dual-track `synapse.bench.traceboard_export.export_reports_to_traceboard()`, documented integration architecture in `docs/DESIGN_TRACEBOARD_INTEGRATION.md`, and published complete plan & landing summary in `docs/archive/plans/PLAN-TRACEBOARD-PYTHON-AND-SYNAPSE.md`.
- **Post-PR #213 Deep Review & Remediation Blueprint**: Completed deep cross-repo review (`docs/archive/audits/REVIEW-PR213-TRACEBOARD-INTEGRATION-2026-11.md`, identifying 20 findings: 6 P0 / 9 P1 / 5 P2) and published an actionable 3-Wave, 8-PR remediation & hardening plan (`docs/archive/plans/PLAN-TRACEBOARD-REMEDIATION-AND-HARDENING.md`).

## [5.0.0] — 2026-11-24

### Horizon 12–13B (M45–M52) — Video-to-3D Twin, 3D Evaluation, External Datasets & 4-Track Leaderboard

Release completing `PLAN-0100 Wave 4` (`M45–M48`), `PR #189` evaluation hardening & external datasets (`M49–M50`), and `Post-H10` strategic governance & 4-track industry comparator (`M51–M52`):

#### Horizon 13A · M49–M50 — 3D Evaluation Hardening, Perceptual Metrics & External Datasets (`PR-203 ~ PR-209`, GH `#191`, `#192`)
- Fixed `PR #189` topology/UV defects (`euler_char` vertex isolation, bowtie non-manifold detection, seam normal jumps, fail-closed UV gates, HTML rendering, `profiles` sync).
- Added perceptual & geometric metrics (`dino_cosine_sim`, `lpips_vgg`, `patch_lpips`, `discrete_mean_curvature_variance`, `surface_roughness_var`, `add_s_norm`, `reprojection_error_px`).
- Integrated external 3D asset sources (`GSO`, `ABO`, `OmniObject3D`, `Thingi10K`, license & Stage-0 filtering), expanding `Synapse-Bench` from 30 to **40 scenarios**.

#### Horizon 12 · M45–M48 — `PLAN-0100 Wave 4` Video-to-3D Twin & 3DGS Compression (`PR-193 ~ PR-202`, GH `#193`, `#194`)
- Unified streaming video decoder/FGPP re-exporter (`recon/io.py`), 12-service async `FoundaryClient` + affine metric scale anchoring, adaptive keyframes & Redline #3 character floor gating, and 16B-aligned `.fmesh.bin` `AetherGeoWorkerClient` (with fail-closed exit `50` on unimplemented `quadriflow`).
- Added dual-track `@aether//animation` IK bridge + fail-closed `backend="native"` (exit `30`) & `>0.5 cm` foot-sliding gate (exit `40`), `FulgurSlangADRendererAdapter`, DP Graph-Cut seam blending, RFC 0058 OpenUSD/OpenPBR/`UsdSkel` packager (`usd_packager.py`), 3DGS SH/Smallest-Three/Draco `.s3dgs` quantizer (`gs_quantizer.py` + `synapse recon compress-3dgs`), and Colab `E6` end-to-end twin benchmark.

#### Horizon 13B · M51–M52 — Tooling Governance, Module Consolidation & `v5.0.0` (`PR-210 ~ PR-215`, GH `#196`)
- Added weekly CUDA GPU smoke runner (`scripts/run_gpu_smoke.py` + `.github/workflows/gpu-smoke-weekly.yml`), `wire_guard.py --require-style`, and standalone-safe Ruff SSOT parity checker (`tools/sync_ruff_ssot.py`, superseding `#163`).
- Consolidated `synapse.generators` into `synapse.bench.{dataset_gen,dataset_visualizer}` with zero-warning shims and unified `bench.model_loader`; hardened RFC-0061 Foundary K=2 candidate hook and RFC-0062 `kappa` lookdev metrics.
- Added 4-track RFC-0063 industry leaderboard aggregator (`bench/compare.py`), HTML leaderboard (`render_comparison_html`), and `synapse bench compare` CLI.

## [4.2.0] — 2026-11-21

### Horizon 11 (M41–M44) — Full-Repository Hardening, Scientific Correctness & 16-Gate Closure

Release completing all 20 atomic PRs (`PR-173 ~ PR-192`, GH `#165 ~ #184`) across four milestones:

#### M41 — Infrastructure, Static Analysis & Security (PR-173 ~ PR-177)
- Hardened Colab workenv notebooks, Tailscale/VS Code TLS & secret handling (`PR-173`).
- Repaired GitHub Actions 5/5 jobs, dual `aether_geo`+`aether_metrics` auto-installation in `build_native.py`, and strict dependency guards (`PR-174`).
- Cleared all `mypy --strict`, `ruff`, and `DeprecationWarning` issues (`PR-175`).
- Pinned-socket `safe_urlopen` preserving POST/TLS/SNI/IPv6 + viewer/bundle symlink & XSS hardening (`PR-176`).
- Fail-closed atomic `PersistentHitlLedger` (`flock` + `fsync`) and deterministic CLI exit codes (`PR-177`).

#### M42 — Cross-Repo Contracts, Dual-Track Math & Worker Runtime (PR-178 ~ PR-182)
- 100% C++↔NumPy `camera_math` parity, CCW primitive winding, and `_generate_pan` pitch sign fix (`PR-178`).
- `MeshData` topology preservation, `load_obj` bounds, `model_evaluator` gates, and FGPP `FULGUR_FINITE_REVERSED_Z`/Vulkan/`bfloat16` hardening (`PR-179`).
- 1:1 Go `render-farm` RFC-0039 `JobBundle` alignment & tamper exit `20` (`PR-180`).
- Full 15ch `SoftwareRasterizer` dataset fallback & fail-closed SHA-256 verification (`PR-181`).
- Bidirectional `wire_guard.py`, sealed `import_dag_guard.py`, and synced `WIRE_CONTRACTS.md` (`PR-182`).

#### M43 — Video Adapters, Color & LoRA Training (PR-183 ~ PR-187)
- Pole-free $C^1$ quadratic soft-knee ACEScg bijection, calibrated `border_ring_lab_match`, and pyramid/mask fixes (`PR-183`).
- `WanAdapter` forward tonemap, cut reanchoring, `fuse_overlapping_latents` mean separation, `MultiLoRAManager` & `cloud.py` fixes (`PR-184`).
- `DiffusersWanBackend` strided `ControlNeXtPatchifyStem`, CFG broadcast, `AutoencoderKLWan` stats, and `colab_runner.py` Drive-only guard (`PR-185`).
- Full `StatelessLoRATrainer` `save_state_dict`/`load_state_dict` parity, auto-instantiated `LatentGeometryProbe`, and `.float()` loss precision (`PR-186`).
- Fail-closed streaming `FeatureStoreBuilder`, causal `[0:1],[1:5],...` binning, 4-block `_WhitelistDiT`, and real multi-bundle orthogonal `lora merge` (`PR-187`).

#### M44 — Recon, Refine, 30-Scenario Bench, Data Inspector & v4.2.0 Release (PR-188 ~ PR-192)
- Resolution-invariant de-rotated ray parallax + H/F GRIC 6-DoF, QEM Link Condition manifold guard, tight MC welding, aligned multiview delight, and strict Redline #3 (`PR-188`).
- Authoritative `anatomical_quality_score` routing, telescoping cascade identity, sharpness-weighted K=2 uncertainty fusion, exact 2D DST-I Poisson solver, closed-loop bbox cropping, and Mitsuba CPU fallback (`PR-189`).
- Activated all 30 Synapse-Bench scenario conditions (T1–T5), fail-closed NaN/missing/proxy-FVD gates, report-file `min_scenarios=30`, and `1e-2` consistency tolerance (`PR-190`).
- Monotonic SHM resize generation counter, standalone Bazel config + `@aether/fs/file_utils.h`, 4-tab DOM (`#timeline-controls`, `#comparison-metrics`, `#btn-export-screenshot`, `R/M` AOV), per-entity visibility, and GLB bounds (`PR-191`).
- 15x scalar-math `_qem_decimate` speedup, 13.5x single-pass `exr.channels()` batch OpenEXR reader, `FGPPSequence.save_metadata()` C++ `fulgur` parity, Test SLA closure, blind-spot unit tests, SSOT doc cleanup, and 16-gate `v4.2.0` release (`PR-192`).

## [4.1.0] — 2026-11-21

### Horizon 10 (M37–M40) — Post-Reconciliation True Closure & v4.1.0

Release consolidating Horizon 10 quality hardening: all 20 PRs (PR-153 ~ PR-172)
resolve the 56 defects identified in AUDIT-POST-HORIZON9-2026-11.md, pushing
health score from 61/100 to ≥95/100 with 14 anti-cheat hard gates verified
green on both `ubuntu24` and GitHub Actions.

#### M37 — 止血合流断裂、真绿 CI、静态门禁与 SSOT 纠偏

- **GitHub Actions CI 5/5 Jobs** — Corrected `sautille-stroke/aether` checkout,
  dual `aether_geo`/`aether_metrics` auto-build, and `native/.bazelrc` cleanup.
  (PR-153, GH #141)
- **mypy --strict zero errors** — Fixed package-base crash, cleared 20 errors
  across 216 files, truly enabled Ruff rules, sealed 4 `import_dag_guard`
  bypasses. (PR-154, GH #144)
- **Colab setup repair** — Fixed notebook watchdog `SyntaxError`, removed
  `curl -k`, hardened `tailscale.sh` secret handling. (PR-155, GH #143)
- **WIRE_CONTRACTS.md rewrite** — Removed phantom 16th channel, archived stale
  architecture docs, cleared 16 broken `csrc/geometry` links. (PR-156, GH #142)

#### M38 — 纯 Python 回退、@aether 加速激活、FGPP 相机与沙箱安全

- **Pure Python fallback** — Restored `requires-python >=3.10`, fixed sphere/cone
  watertight topology, activated full-resolution SIMD color and SSIM/CIEDE2000.
  (PR-157, GH #146)
- **FGPP camera fixes** — Corrected `cy=(1+p12)H/2`, Vulkan/Reversed-Z detection,
  NaN rotation/depth blocking, 8/8 StyleProfile schema lock. (PR-158, GH #145)
- **RFC 0039 sandbox hardening** — Pre-sandbox SHA256 validation, DNS IP binding
  anti-TOCTOU, `PersistentHitlLedger` atomic lock. (PR-159, GH #147)
- **Composite pipeline** — Linear EDT feathering, bounded `[0,1)` soft-knee,
  streaming detector (`<70 MB`), mesh container dedup. (PR-160, GH #150)

#### M39 — 真 Diffusers/PEFT、@aether//geo 焊接与逆向精修真值化

- **Real DiffusersWanBackend** — True `Wan2.1-Diffusers` signatures, latent-space
  fusion, 7ch ControlNeXt hooks, scene-cut reanchoring. (PR-161, GH #151)
- **LoRA trainer fixes** — Fixed ternary/Pickle RCE, streaming FeatureStore,
  whitelist-based `lora {train,merge}` CLI. (PR-162, GH #154/#155)
- **MC vertex welding** — Fixed `(nz,ny,nx)` axis order, CCW winding, xatlas UV
  rebuild with split-point, watertight quad remesh, 6-DoF scale. (PR-163, GH #149)
- **Redline #3 seal** — `has_gen3d_highpoly` defaults strict `False`, real Mitsuba
  AD connected graph with SH+GGX, world-space UV delighting. (PR-164, GH #153)
- **Refinement fusion** — Separated detection confidence from anatomical quality,
  non-degenerate Laplacian/Cascade/Poisson operators, anti-ghost stitcher.
  (PR-165, GH #152)

#### M40 — 真 30 场景基準、真 4-Tab Inspector、SLA 提速与 v4.1.0 封板

- **Synapse-Bench activation** — T1–T5 full parameters, real `light_dir_error_deg`,
  `applicable_keys` alias alignment, FVD `uint8` fix. (PR-166, GH #157)
- **3D evaluator world scale** — Removed default `normalize()`, sealed RSI 0.0
  wash-out, fixed viewer symlink and XSS. (PR-167, GH #156)
- **Data Inspector 4-Tab** — Wired 15ch EXR AOV, multi-entity slots, 4-tab
  rendering, fixed resize freeze and C++ UB. (PR-168, GH #159)
- **Script fixes** — Fixed `prepare_datasets.py` 15ch raster, `run_cpu_verification`
  E4 paths, `colab_runner` real E4 and SIGTERM protection. (PR-169, GH #158)
- **Anti-tautology tests** — Removed `MagicMock` false verification, added
  `WIRE_CONTRACTS` auto-check, real multi-view 3D roundtrip tests. (PR-170, GH #161)
- **Test SLA** — Single-process fast ≤20s, parallel slow ≤40s, zero
  `DeprecationWarning`. (PR-171, GH #160)
- **Release v4.1.0** — 14 anti-cheat hard gates verified green on `ubuntu24` and
  GitHub Actions, sealed Horizon 10. (PR-172)

## [4.0.0] — 2026-11-19

### Horizon 9 (M33–M36) — Holistic Remediation & Evolution

Major release consolidating Horizon 9 quality hardening across all subsystems.
14 hard quality gates verified; 1,488 tests (1,321 fast + 167 slow) passing.

#### Added

- **RFC-0071 `@aether//geo` integration** — All geometry, camera math, and
  metrics computations now delegate to the `aether_geo` C++20 native extension
  via `synapse.bridge.aether_bridge`, removing pure-Python fallback code.
  (PR-136, PR-137, PR-138, PR-139)
- **Wan 2.1 Diffusers backend** — `WanDiffusersTransport` for local in-process
  Wan 2.1 inference using HuggingFace Diffusers with ControlNeXt hooks and
  SSRF hardening. (PR-139)
- **LoRA training pipeline** — `StatelessLoRATrainer` with FeatureStore
  WebDataset streaming, tau-schedule, atomic checkpoint packager, and `lora`
  CLI sub-command. (PR-140)
- **Expanded `csrc/geometry` bindings** — Marching Cubes, Catmull-Clark
  subdivision, xatlas UV unwrapping, KD-Tree queries, robust ICP, and
  zero-copy float64 transfer via `@aether//geo`. (PR-141)
- **Inverse rendering & 3D reconstruction** — TSDF void carving, watertight
  quad remeshing with UV, world-space delight, Mitsuba GGX material fitting,
  and Redline #3 quality gate for `has_gen3d_highpoly`. (PR-142)
- **Local refinement pipeline** — Bypass 100 dB cap, EMA weight floor ≥ 0.85,
  cascade/uncertainty/Poisson refinement, outer border ring, HDR luminance
  ratio, ensemble blending, and HITL persistence. (PR-143)
- **Synapse-Bench** — 30 activated benchmark scenarios with scanned asset
  support, `applicable_keys` fix, and hardened metric thresholds. (PR-144)
- **3D model inspector** — Reference-free evaluator, world-scale estimation,
  `HttpJevTransport`, and RSI automated flywheel bridge. (PR-145)
- **Desktop inspector workspace** — Multi-entity mesh slots, 15-channel EXR
  AOV rendering, and 4-tab desktop UI. (PR-146)
- **Anti-tautology contract tests** — Cross-repo roundtrip verification with
  strict numerical assertions against `@aether//fgpp`. (PR-148)
- **Hypothesis property fuzz** — Property-based fuzz testing for FGPP schemas,
  malformed binary rejection, and ASan regression suite for native code.
  (PR-149)
- **Performance SLA** — Fibonacci vectorisation, geometry operator parallelism,
  and Bazel build cache reuse verification. (PR-150)
- **Three-tier documentation** — Consolidated archive structure with dynamic
  SSOT sync. (PR-151)
- **BCR & tooling distribution** — 3-tier BCR (Bazel Central Registry)
  configuration and cross-platform toolchain links. (PR-133-ext)

#### Changed

- **FGPP schema hardening** — Corrected `p02` projection sign convention,
  camera rotation matrix conventions, EXR channel validation, and wire guard
  `oneOf` schema support. (PR-134)
- **CLI/Worker routing** — RFC-0039 `JobBundle` routing, ancestor sandbox
  isolation, and `--json` output cleanup. (PR-135)
- **Composite & style** — EDT monotonic blend, ACEScg IRLS solver, McCamy CCT
  signed denominator fix, and symlink guard. (PR-137)
- **Render core refactor** — Mesh, camera, and procedural generator
  de-duplication, streaming FGPP reader, and low-memory style pipeline.
  (PR-138)
- **Dataset scripts** — Zero-crash provenance, `colab_runner` real GPU path,
  and offline asset fast-path. (PR-147)

#### Fixed

- **Inspector** — GLB overflow on large meshes, tri-platform `--shm-file`
  shared memory, and 3-slot tear-free ring buffer. (PR-136)
- **CI/Build** — Activated `.github` CI workflow, restored Bazel optimisation
  flags, and updated `pyproject.toml` dependencies. (PR-133)
- **Type safety** — Resolved all mypy strict errors, narrowed `Any` escapes
  in `wan.py` with `TYPE_CHECKING` guards, and eliminated duplicate function
  definitions.
- **Import DAG guard** — Added dynamic-import allowlist for `aether_bridge.py`.
- **Lint** — Resolved all ruff I001 (import-sort) and F401 (unused-import)
  violations.

## [3.6.0] — 2026-11-15

### Horizon 8 — Post-H7 Production Closure (M29–M32)

Baseline release prior to Horizon 9. Includes Horizons 1–8 cumulative work:
core FGPP pipeline, Wan 2.1 adapter with causal sliding window, ACEScg style
lock, Cryptomatte spatial masking, Synapse-Bench framework, 3D model
evaluation, and cross-repo contract verification.

[Unreleased]: https://github.com/dervgen/synapse/compare/v8.1.0...HEAD
[8.1.0]: https://github.com/dervgen/synapse/compare/v8.0.0...v8.1.0
[8.0.0]: https://github.com/dervgen/synapse/compare/v7.2.0...v8.0.0
[7.2.0]: https://github.com/dervgen/synapse/compare/v7.1.0...v7.2.0
[7.1.0]: https://github.com/dervgen/synapse/compare/v7.0.0...v7.1.0
[7.0.0]: https://github.com/dervgen/synapse/compare/v6.1.0...v7.0.0
[6.1.0]: https://github.com/dervgen/synapse/compare/v6.0.0...v6.1.0
[6.0.0]: https://github.com/dervgen/synapse/compare/v5.0.0...v6.0.0
[5.0.0]: https://github.com/dervgen/synapse/compare/v4.2.0...v5.0.0
[4.2.0]: https://github.com/dervgen/synapse/compare/v4.1.0...v4.2.0
[4.1.0]: https://github.com/dervgen/synapse/compare/v4.0.0...v4.1.0
[4.0.0]: https://github.com/dervgen/synapse/compare/v3.6.0...v4.0.0
[3.6.0]: https://github.com/dervgen/synapse/releases/tag/v3.6.0

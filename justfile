# synapse — DervGen project

set allow-duplicate-recipes

# Import shared recipes FIRST so synapse-specific strict gates below override generic defaults
import? '../rules_dervgen_env/just/common.just'
import? '../rules_dervgen_env/just/python.just'

# Default recipe
default: py-lint

# Full Synapse Tier-1 lint & architectural guard suite (overrides rules_dervgen_env default)
py-lint:
    uv run --frozen --extra dev ruff check python/ tests/ scripts/ tools/
    uv run --frozen --extra dev ruff format --check python/ tests/ scripts/ tools/
    PYTHONPATH=python python3 tools/import_dag_guard.py --check
    PYTHONPATH=python python3 tools/architecture_hygiene_guard.py --check --json
    uv run --frozen python tools/wire_guard.py --check
    python3 tools/sync_ruff_ssot.py --check
    python3 scripts/check_doc_links.py
    PYTHONPATH=python python3 scripts/verify_decontam_lock.py
    python3 -m unittest tests/test_python_native_boundary.py -v

py-test *args:
    uv run --frozen --extra dev pytest {{args}}

# Strict mypy type checking (fail-closed)
py-typecheck:
    uv run --frozen --extra dev mypy --strict python/synapse python/dervgen_serving tools/ scripts/

# Aggregated pre-PR static verification gate (R-GIT-03)
pre-pr: py-lint py-typecheck

# Build native C++ extensions (aether_geo + aether_metrics)
build-native:
    python3 scripts/build_native.py --backend=auto

# MotionBench-v1.1 fast PR gate (<30s CPU, default renderer: fulgur)
motion-bench-fast *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --mode fast --renderer fulgur --json {{args}}

# MotionBench-v1.1 full manifest CPU replay gate (21 replay clips)
motion-bench-replay *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --mode cpu-replay --renderer fulgur --json {{args}}

# MotionBench-v1.1 Sunday full GPU benchmark (all 22 scenes)
motion-bench-weekly *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --mode gpu-weekly-all --renderer fulgur --json {{args}}

# MotionBench-v1.1 curated Google Drive stratified subset replay (defaults to nightly-8; pass --eval-tier eval-40 for full 40-clip subset)
motion-bench-subset *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --eval-subset benchmarks/motion_bench/eval_subset_v1.json --eval-tier nightly-8 --mode cpu-replay --renderer fulgur --json {{args}}

# Stage open-source motion GT datasets (EMDB/AIST++/AMASS/BEDLAM/3DPW) into pickle-free Tier G bundle
motion-bench-stage-open *args:
    PYTHONPATH=python python3 scripts/stage_open_motion_benchmark.py --json {{args}}

# ReconBench-v1 fast PR gate (<30s CPU, default renderer: fulgur)
recon-bench-fast *args:
    PYTHONPATH=python python3 scripts/run_recon_bench.py --mode fast --renderer fulgur --json {{args}}

# ReconBench-v1 full 24-asset CPU replay & classical ablation gate
recon-bench-replay *args:
    PYTHONPATH=python python3 scripts/run_recon_bench.py --mode cpu-replay --renderer fulgur --json {{args}}

# ReconBench-v1 Sunday full GPU multi-model ablation benchmark (all 24 assets)
recon-bench-weekly *args:
    PYTHONPATH=python python3 scripts/run_recon_bench.py --mode gpu-weekly-all --renderer fulgur --json {{args}}

# FaceTexBench-v2 fast PR gate (3D->2D->Pipeline->3D roundtrip, R0 vs R5 ablation, NEG-FT08/09)
face-tex-bench-v2-fast *args:
    PYTHONPATH=python python3 scripts/run_face_tex_bench.py --version v2 --mode fast --resolution 64 --render-size 96 --stage-recipes R0_raw_uv_bake,R5_cross_topo_glb --baseline benchmarks/face_tex_bench/baseline_v2.json --json {{args}}

# FaceTexBench-v2 full Track A 20 + Track B 8 CPU replay, FaceJevCritic & animated HTML v2 dashboard
face-tex-bench-v2-replay *args:
    PYTHONPATH=python python3 scripts/run_face_tex_bench.py --version v2 --mode cpu-replay --resolution 128 --render-size 128 --baseline benchmarks/face_tex_bench/baseline_v2.json --render-videos --json {{args}}

# FaceTexBench-v2 Colab GPU weekly dual-track multi-lane ablation with 360 light-sweep MP4 videos
face-tex-bench-v2-weekly *args:
    PYTHONPATH=python python3 scripts/run_face_tex_bench_nightly_gpu.py --version v2 --suite weekly-all --render-videos --json {{args}}

# FaceTexBench-v2 GNM-v3 unbiased dual-GT ablation (cpu_classical vs cpu_gnm)
face-tex-bench-v2-gnm *args:
    PYTHONPATH=python python3 scripts/run_face_tex_bench.py --version v2 --mode fast --recipes cpu_classical,cpu_gnm --gt-uv-space gnm_v3 --resolution 128 --render-size 128 --stage-recipes R0_raw_uv_bake,R5_cross_topo_glb --json {{args}}

# Synapse-Bench 4-track fast PR gate (6 scenarios, 32px, 5 frames)
synapse-bench-fast *args:
    PYTHONPATH=python python3 scripts/run_4track_baseline.py --limit 6 --resolution 32 --num-frames 5 --output-dir outputs/synapse_bench_fast --json {{args}}

# Synapse-Bench 4-track full 50-scenario CPU replay gate
synapse-bench-replay *args:
    PYTHONPATH=python python3 scripts/run_4track_baseline.py --resolution 64 --num-frames 5 --json {{args}}

# Synapse-Bench Colab GPU weekly Wan 2.1 / multi-adapter smoke & baseline run
synapse-bench-weekly *args:
    PYTHONPATH=python python3 scripts/run_gpu_smoke.py --json {{args}}

# DomainRecon multi-domain 3D reconstruction fast PR gate (hair/apparel/footwear/jewelry)
domain-recon-bench-fast *args:
    PYTHONPATH=python python3 -m synapse.cli --json bench recon-domain --domain all --mode fast {{args}}

# DomainRecon multi-domain 3D reconstruction full CPU replay gate (enforces NEG-M90-03 Fail-Closed 20)
domain-recon-bench-replay data_dir="data/benchmarks/domain_recon" *args:
    PYTHONPATH=python python3 -m synapse.cli --json bench recon-domain --domain all --mode cpu-replay --data-dir {{data_dir}} {{args}}

# DomainRecon multi-domain 3D reconstruction weekly full-suite run (enforces NEG-M90-03 Fail-Closed 20)
domain-recon-bench-weekly data_dir="data/benchmarks/domain_recon" *args:
    PYTHONPATH=python python3 -m synapse.cli --json bench recon-domain --domain all --mode gpu-weekly --data-dir {{data_dir}} {{args}}

# Jev-Eval-Bench blind 5-split / 6-dimension evaluation gate (RFC 0106)
jev-eval-bench *args:
    PYTHONPATH=python python3 scripts/run_jev_eval_bench.py --bundle benchmarks/jev_eval_bench/blind_eval_bundle_v1.json {{args}}

# E2E-ReconRig-Bench Stage 1->5 end-to-end evaluation with Delta Attribution (PLAN-0141)
recon-e2e-eval *args:
    PYTHONPATH=python python3 scripts/evaluate_recon_e2e.py --json {{args}}

# Couture-Bench fast PR gate (3 multi-part couture categories, G-CHS-01..06)
couture-bench-fast *args:
    PYTHONPATH=python python3 scripts/run_couture_bench.py --manifest benchmarks/couture_bench/manifest_v1.json --mode fast --commercial-only --json {{args}}

# Couture-Bench full 7-category CPU replay gate (G-CHS-01..06)
couture-bench-replay *args:
    PYTHONPATH=python python3 scripts/run_couture_bench.py --manifest benchmarks/couture_bench/manifest_v1.json --mode replay --commercial-only --json {{args}}

# OmniMorph-Forge 46-case benchmark suite (offline simulated contract mode)
morph-bench-sim *args:
    PYTHONPATH=python python3 -m synapse.cli --json morph --benchmark --simulate {{args}}

# HY-Motion 1.0 full unit & contract gate (PR-HM01..07 + commercial firewall + DAG/wire guards)
hymotion-test *args:
    PYTHONPATH=python python3 tools/import_dag_guard.py --check
    PYTHONPATH=python python3 tools/wire_guard.py --check
    PYTHONPATH=python pytest tests/test_hymotion_*.py tests/test_commercial_firewall_e2e.py -q {{args}}

# HY-Motion 1.0 6-category fast CPU contract & HTML report gate
hymotion-bench-fast *args:
    PYTHONPATH=python python3 scripts/run_hymotion_eval.py --mode cpu-fast --territory US --allow-restricted-community --json {{args}}

# Nano Banana 3 / Web synthetic evaluation asset ingestion & decontamination gate (SYN-RFC-0076; pass --staging-dir <dir>)
web-eval-ingest *args:
    PYTHONPATH=python python3 scripts/ingest_web_eval_assets.py --json {{args}}

# GenTex-Bench 4K generative face texture R6a/R6b/R6c fast CPU ablation gate (SYN-RFC-0076)
gen-tex-bench-fast *args:
    PYTHONPATH=python python3 scripts/run_gentex_bench.py --mode fast --json {{args}}

# Couture S1->S6 E2E evaluation gate (SYN-RFC-0076)
couture-e2e-bench *args:
    PYTHONPATH=python python3 scripts/run_couture_e2e_bench.py --mode fast --json {{args}}

# Dynamic4D-Bench human-cloth-expression-hair coupled fast CPU gate (SYN-RFC-0076)
dynamic-4d-bench *args:
    PYTHONPATH=python python3 scripts/run_dynamic_4d_bench.py --mode fast --json {{args}}

# BlueprintBench-v1 fast CPU 4-recipe ablation & NEG-BP09 gate (SYN-RFC-0077)
blueprint-bench-fast *args:
    PYTHONPATH=python python3 -m synapse.cli bench --json wgp --suite blueprint --mode fast {{args}}

# WGP-RoundTrip-Bench v1 24-slot GDrive manifest audit & G1..G4 3-Gate closed-loop gate (SYN-RFC-0078)
wgp-roundtrip-bench-fast *args:
    PYTHONPATH=python python3 -m synapse.cli bench --json wgp --suite roundtrip --mode fast {{args}}

# WGP-RoundTrip-Bench v1 full 24-slot reference W_GT Gate A compiler ceiling replay (SYN-RFC-0078)
wgp-roundtrip-bench-replay *args:
    PYTHONPATH=python python3 -m synapse.cli bench --json wgp --suite roundtrip --mode replay {{args}}

# WGP-Calib-v1 10-model four-oracle WGP->3D calibration verification & zero-CDN HTML dashboard
wgp-calib-verify *args:
    PYTHONPATH=python python3 -m synapse.cli bench --json wgp --suite calib --html --output-dir outputs/wgp_calib_v1 {{args}}

# SkinWrinkleBench-v1 fast 6-case Fitzpatrick I-VI & joint-crease gate (SYN-RFC-0079)
skin-wrinkle-bench-fast *args:
    uv run --frozen python benchmarks/skin_wrinkle_bench/evaluate.py --mode fast --json {{args}}

# SkinWrinkleBench-v1 full replay 6-case evaluation & Antigravity Markdown dashboard (SYN-RFC-0079)
skin-wrinkle-bench-replay *args:
    uv run --frozen python benchmarks/skin_wrinkle_bench/evaluate.py --mode replay --json {{args}}

# ExtremitySkinBench-v1 fast 12-case 5-finger/nail/foot-ankle gate (SYN-RFC-0080)
extremity-skin-bench-fast *args:
    uv run --frozen python benchmarks/extremity_skin_bench/evaluate.py --mode fast --json {{args}}

# ExtremitySkinBench-v1 full replay 12-case evaluation & zero-CDN 4x macro HTML dashboard (SYN-RFC-0080)
extremity-skin-bench-replay *args:
    uv run --frozen python benchmarks/extremity_skin_bench/evaluate.py --mode replay --json {{args}}

# MuscleReconBench-v1 fast 8-scenario inverse muscle/tissue/vein gate (SYN-RFC-0081)
muscle-recon-bench-fast *args:
    uv run --frozen python benchmarks/muscle_recon_bench/evaluate.py --mode fast --json {{args}}

# MuscleReconBench-v1 full replay 8-scenario evaluation & zero-CDN HTML dashboard (SYN-RFC-0081)
muscle-recon-bench-replay *args:
    uv run --frozen python benchmarks/muscle_recon_bench/evaluate.py --mode replay --json {{args}}

# OralMicroGroomBench-v1 fast 12-case FACS12/ear/oral/3D-groom & Modesty gate (SYN-RFC-0082)
oral-micro-groom-bench-fast *args:
    uv run --frozen python benchmarks/oral_micro_groom_bench/evaluate.py --mode fast --json {{args}}

# OralMicroGroomBench-v1 full replay 12-case evaluation & zero-CDN HTML dashboard (SYN-RFC-0082)
oral-micro-groom-bench-replay *args:
    uv run --frozen python benchmarks/oral_micro_groom_bench/evaluate.py --mode replay --json {{args}}

# PhysioAV-GravBench-v1 fast 12-case Audio-to-Physio/gravity/makeup gate (SYN-RFC-0083)
physio-av-grav-bench-fast *args:
    uv run --frozen python benchmarks/physio_av_grav_bench/evaluate.py --mode fast --json {{args}}

# PhysioAV-GravBench-v1 full replay 12-case evaluation & zero-CDN HTML dashboard (SYN-RFC-0083)
physio-av-grav-bench-replay *args:
    uv run --frozen python benchmarks/physio_av_grav_bench/evaluate.py --mode replay --json {{args}}

# RSI-Flywheel-Eval closed-loop monotonic progression & rollback gate (SYN-RFC-0076)
rsi-flywheel-eval *args:
    PYTHONPATH=python python3 scripts/run_rsi_flywheel_eval.py --mode fast --json {{args}}

# Cross-repo contract verifier (aether/foundary/render-farm/asset-vault/tecton; PR-M96-02)
verify-cross-repo *args:
    PYTHONPATH=python python3 scripts/verify_cross_repo_contracts.py --json {{args}}

# Canonical 5-domain benchmark CLI suites (PR-M95-04)
bench-video *args:
    PYTHONPATH=python python3 -m synapse.cli --json bench video {{args}}

bench-recon *args:
    PYTHONPATH=python python3 -m synapse.cli --json bench recon-domain --domain all --include-ext --mode fast {{args}}

bench-face *args:
    PYTHONPATH=python python3 -m synapse.cli --json bench face --suite all --mode fast {{args}}

bench-motion *args:
    PYTHONPATH=python python3 -m synapse.cli --json bench motion --suite all --mode fast {{args}}

bench-quality *args:
    PYTHONPATH=python python3 -m synapse.cli --json bench quality --suite all --mode fast {{args}}

# Reverse-world Tier-0 fixture benchmark (RFC 0104 / PR-M108-02)
reverse-bench *args:
    PYTHONPATH=python python3 -m synapse.cli --json reverse bench {{args}}

# Terrain generator & NB3 bridge stage contract verification (PR-M108-02)
terrain-verify *args:
    PYTHONPATH=python pytest tests/test_terrain_generator.py tests/test_terrain_nb3_stages.py -q {{args}}

# Hybrid 3D pipeline fail-closed & integration verification (PR-M108-02)
hybrid-3d-verify *args:
    PYTHONPATH=python pytest tests/test_plan0239_pr11_v9_pipelines_and_anticheat.py -q {{args}}

# Serving offline-vs-HTTP parity suite (pass --mode real-gpu on CUDA hosts; PR-M108-02)
serving-parity *args:
    PYTHONPATH=python python3 scripts/run_serving_parity_suite.py --mode dry-run --json {{args}}

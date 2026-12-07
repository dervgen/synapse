# ReconBench-v1: Whitebox Multi-View & Video 3D Reconstruction Benchmark

Versioned 24-asset, 6-tier **real high-precision** 3D model reconstruction benchmark & pre/post-processing ablation suite (`SYN-RFC-0071`, catalog `v1.1.0`), mirroring `MotionBench-v1`:

- **Tier A (`R01–R04`)**: High-res analytical & classic CG scans — `chamfer_cube` (3K), `torus_genus1` (6K), `utah_teapot` (11K), `stanford_bunny` (69K→22K Open3D MIT).
- **Tier B (`R05–R08`)**: Khronos glTF-Sample-Assets hard-surface props — `damaged_helmet` (15K), `antique_camera` (20K), `sheen_chair` (40K→22K), `flight_helmet` (95K→22K).
- **Tier C (`R09–R11`)**: Thin-shell, open surfaces (`kOpenSurfaceAllowed`) & high-genus — `potted_plant_open` (68K→22K), `lantern_cage_high_genus` (5.4K), `corset_thin_garment` (18K).
- **Tier D (`R12–R14`)**: High-detail organic sculptures — `barramundi_fish` (3.9K), `stanford_armadillo` (346K→22K Open3D MIT), `stanford_dragon_hires` (871K→22K Stanford Scan CC0).
- **Tier E (`R15–R21`)**: 7 **Blender Studio CC0 Human Base Meshes v1.4.1** high-res anatomies (22K each) — `human_realistic_male`, `human_realistic_female`, `human_head_facial_sculpt`, `human_spread_hand_5finger`, `human_stylized_female`, `human_stylized_male`, `human_anatomical_skeleton` (272K→22K).
- **Tier F (`R22–R24`)**: Adversarial hollow/thin/detailed props — `barn_lamp_hollow_cage` (10K), `sunglasses_thin_frames` (13K), `sneaker_detailed_shoe` (22K).

> Offline `--procedural-only` PR CI mode remains supported via per-asset `procedural_recipe` fallbacks; real high-precision normalized `.obj` GT meshes (`3K–22K` tris each, SHA-256 & `SimHash64` verified) are archived at `gdrive:dervgen/data/benchmarks/recon_bench_v1/gt_hires_v2/`.

## Generating Whitebox Multi-View & Orbit Video Dataset

```bash
# Default renderer: fulgur (real-time Vulkan/D3D12) in matte clay whitebox mode
python scripts/build_recon_bench_dataset.py \
  --output-dir /path/to/recon_bench_v1 \
  --renderer fulgur \
  --shading-mode clay_matte

# Offline path-traced reference or dual-renderer parity
python scripts/build_recon_bench_dataset.py \
  --output-dir /path/to/recon_bench_v1 \
  --renderer both \
  --shading-mode clay_matte
```

Large GT `.glb`/`.fmesh.bin`, rendered PNG views, and orbit MP4 videos are archived on Google Drive (`gdrive:dervgen/data/benchmarks/recon_bench_v1/`) — never commit large binaries to Git.

## Unified Scheduler Entrypoints (Stateless / Deterministic Exit Codes)

| Tier | Suggested Cadence | Command | Exit Codes |
|---|---|---|---|
| **PR Fast Gate (`<30s` CPU)** | Every PR | `just recon-bench-fast` | `0` pass / `40` gate fail |
| **Daily CPU Replay (24 assets)** | Daily `02:30 CST` (`ubuntu24`) | `just recon-bench-replay --output-dir out/daily_cpu` | `0` / `20` / `40` / `60` |
| **Daily GPU Smoke (6 core assets)** | Daily `03:30 CST` (Colab T4/L4) | `python3 scripts/run_recon_bench_nightly_gpu.py --suite nightly-6 --renderer fulgur --json` | `0` / `20` / `30` / `40` / `60` |
| **Sunday Full GPU Ablation (24 assets)** | Sunday `05:00 CST` (Colab L4/A100) | `python3 scripts/run_recon_bench_nightly_gpu.py --suite weekly-all --renderer fulgur --json` | `0` / `20` / `30` / `40` / `60` |

## Reference 4-Model Leaderboard (NVIDIA L4, Real High-Res 24-Asset `v1.1.0`, 384 Evaluations)

Full 24-asset real high-precision (`gt_hires_v2`, 3K–22K tris each) × 4-model × 4-recipe ablation verified on Google Colab NVIDIA L4 (`0/24` border clipping, `20.2°` min novel-view separation, `2.13 CU` total):

| Model | License | Best Recipe | Raw Score | Best Score (`ΔRaw`) | Sim(3) Chamfer | F@1% | 3D IoU | Manifold | Tier-E Humanoid | L4 Speed / VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tencent Hunyuan3D-2mini-Turbo** | Non-Comm | `full_classical` | 74.31 | **75.92** (`+1.61`) | **6.77 mm** | **0.797** | **0.857** | **100.0%** | **87.59** | `4.6s` / `4.48 GB` |
| **Microsoft TRELLIS-image-large** | **MIT** | `full_classical` | 67.32 | **70.95** (`+3.63`) | 12.49 mm | 0.643 | 0.762 | **100.0%** | 78.32 | `6.0s` / `10.5 GB` |
| **Classical VisualHull-SDF** | **Apache-2.0** | `full_classical` | 64.75 | **67.98** (`+3.23`) | 20.29 mm | 0.488 | 0.713 | **100.0%** | 67.43 | `0.15s` / CPU |
| **VAST AI TripoSG 1.5B** | **MIT** | `raw_baseline` | 65.68 | **65.68** (`0.00`) | 13.00 mm | 0.657 | 0.727 | 66.7% (`100%` post) | 73.84 | `7.9s` / `5.14 GB` |

For detailed Colab GPU setup, model-specific pitfalls, visual/360° turntable video report generation, and `NEG-RB01~07` anti-cheat gates, see [docs/recon-bench-testing-guide.md](../../docs/recon-bench-testing-guide.md) and [.agents/skills/synapse-recon-bench/SKILL.md](../../.agents/skills/synapse-recon-bench/SKILL.md).

---
type: Guide
title: "ReconBench-v1: Whitebox Multi-View & Video 3D Reconstruction Benchmark"
description: "ReconBench-v1 (SYN-RFC-0071) 24-asset 6-tier dataset catalog, M87 calibrated 8-model leaderboard SSOT, and dataset/ablation commands."
tags: [synapse, benchmark, recon_bench, 3d_reconstruction]
status: active
last_revised: "2026-12-08"
stale_after: 2028-12-07T00:00:00Z
---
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

## Reference Leaderboards (Real High-Res 24-Asset `v1.1.0`, 384 Evaluations Each)

### PLAN-M87 Calibrated Apples-to-Apples 8-Model Leaderboard (Zero Scale-Lottery, Zero Pillar-5 Inflation)

Re-scored under unified `PLAN-M87` pillars across the exact same 24 real high-precision (`gt_hires_v2`) GT assets (separating `3D Vol IoU` from `Novel 2D IoU`, adding `Median` / `P90` Chamfer, and removing non-humanoid unit-box scale noise):

| Rank | Gen / GPU | Model | License / Mode | Best Recipe | Composite (Med) | Chamfer Mean / Med / P90 | F@1% | 3D Vol IoU | P1 Geom / P3 Topo | Manifold |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|
| **#1** | Gen-2 (A100) | **Tencent `Hunyuan3D-2mv-Turbo`** | Non-Comm / **4-View** | `post_meshopt_game` | **85.52** (88.17) | **6.81 / 6.06 / 12.4 mm** | 0.787 | **0.715** | **77.9 / 96.8** | **100.0%** |
| #2 | Gen-1 (L4) | Tencent `Hunyuan3D-2mini-Turbo` | Non-Comm / 1-View | `full_classical` | 84.59 (88.16) | 6.77 / **5.30** / 12.9 mm | **0.797** | 0.705 | 77.6 / 94.7 | **100.0%** |
| **#3** | Gen-2 (A100) | **ByteDance `Hi3DGen` (MIT #1)** | **MIT** / 1-View Normal | `post_meshopt_game` | **78.20** (80.49) | **8.27 / 7.76 / 14.4 mm** | 0.731 | 0.659 | 71.2 / 88.4 | **100.0%** |
| #4 | Gen-1 (L4) | Microsoft `TRELLIS-image-large` (v1) | **MIT** / 1-View SLAT | `full_classical` | 74.87 (77.88) | 12.49 / 8.37 / 21.5 mm | 0.643 | 0.581 | 63.3 / 91.6 | **100.0%** |
| **#5** | Gen-2 (A100) | **Microsoft `TRELLIS.2-4B` (`FlexGEMM+CuMesh`)** | **MIT** / 4B O-Voxel | `full_classical` | **74.77** (78.18)† | **9.23** (`pre` **8.71**) / 7.11 / **18.0 mm** | **0.729** (`pre` **0.744**) | 0.574 (`pre` 0.586) | **68.3 / 83.9** | 87.5% (`post` **100%**) |
| **#6** | Gen-2 (A100) | **Meta / Oxford `VGGT-1B`** | Non-Comm / **12-View** | `post_meshopt_game` | **70.78** (74.63) | 22.45* / **6.43** / 32.3 mm | 0.703 | 0.598 | 63.3 / 81.0 | 95.8% |
| #7 | Gen-1 (L4) | VAST AI `TripoSG 1.5B` | **MIT** / 1-View SDF | `raw_baseline` | 70.26 (76.68) | 13.00 / 8.88 / 22.4 mm | 0.657 | 0.565 | 63.0 / 82.3 | 66.7% |
| #8 | Gen-1 (L4) | Classical `VisualHull-SDF` | **Apache-2.0** / 12-View | `full_classical` | 63.22 (67.32) | 20.29 / 14.79 / 35.4 mm | 0.488 | 0.464 | 45.3 / 85.5 | **100.0%** |

> \* `VGGT-1B` degrades only on textureless symmetric primitives (`R01` 145 mm / `R02` 211 mm); its Median Chamfer (`6.43 mm`) ranks #3 overall and Tier-C High-Genus leads at `73.92`.
> † Verified A100 re-run (`gdrive:dervgen/work/recon_bench_runs/reconbench_v3_trellis2_cumesh_20261207_065139`) with official **`CuMesh` + `FlexGEMM` + `transformers==4.57.6`** (native `DINOv3-L` RoPE): boosted `TRELLIS.2-4B` from `68.54 → 74.77` (`+6.23`), cut `Roughness Var` **19×** (`0.580 → 0.031`), achieved **`F@1% = 0.744`** & **2D Novel IoU `0.798`** (`pre_classical`), and reached **`0.3 mm / F@1%=0.997 / 2D-IoU=0.99`** on `R24` Sneaker at just `2.77 GB` VRAM (`9.1s`).

### Gen-1 Historical L4 Reference (Original `v1.1.0` Run Including 2D Novel-View Pillar 2)

| Model | License | Best Recipe | Raw Score | Best Score (`ΔRaw`) | Sim(3) Chamfer | F@1% | 3D Vol IoU | Novel 2D IoU | Manifold | L4 Speed / VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tencent Hunyuan3D-2mini-Turbo** | Non-Comm | `full_classical` | 74.31 | **75.92** (`+1.61`) | **6.77 mm** | **0.797** | **0.705** | **0.857** | **100.0%** | `4.6s` / `4.48 GB` |
| **Microsoft TRELLIS-image-large** | **MIT** | `full_classical` | 67.32 | **70.95** (`+3.63`) | 12.49 mm | 0.643 | 0.581 | 0.762 | **100.0%** | `6.0s` / `10.5 GB` |
| **Classical VisualHull-SDF** | **Apache-2.0** | `full_classical` | 64.75 | **67.98** (`+3.23`) | 20.29 mm | 0.488 | 0.464 | 0.713 | **100.0%** | `0.15s` / CPU |
| **VAST AI TripoSG 1.5B** | **MIT** | `raw_baseline` | 65.68 | **65.68** (`0.00`) | 13.00 mm | 0.657 | 0.565 | 0.727 | 66.7% (`100%` post) | `7.9s` / `5.14 GB` |

For detailed Colab GPU setup, model-specific pitfalls, visual/360° turntable video report generation, and `NEG-RB01~07` anti-cheat gates, see [docs/recon-bench-testing-guide.md](../../docs/recon-bench-testing-guide.md) and [.agents/skills/synapse-recon-bench/SKILL.md](../../.agents/skills/synapse-recon-bench/SKILL.md).

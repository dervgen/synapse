# ReconBench-v1: Whitebox Multi-View & Video 3D Reconstruction Benchmark

Versioned 24-asset, 6-tier 3D model reconstruction benchmark & pre/post-processing ablation suite (`SYN-RFC-0071`), mirroring `MotionBench-v1`:

- **Tier A (`R01–R04`)**: Analytical primitives & procedural humanoid (`fast` offline PR gate).
- **Tier B (`R05–R08`)**: Hard-surface props & thin cavities (mug, camera/gear, chair, helmet).
- **Tier C (`R09–R11`)**: Thin-shell, open surfaces (`kOpenSurfaceAllowed`) & high-genus geometry.
- **Tier D (`R12–R14`)**: High-detail organic sculptures & multi-limb creatures.
- **Tier E (`R15–R21`)**: Full-spectrum articulated humanoids (A/T-pose, facial detail, spread hands/fingers, dynamic poses, clothed/skirt & prop interaction).
- **Tier F (`R22–R24`)**: Adversarial self-occlusion, extreme aspect ratio & dual-renderer parity (`fulgur` vs `caelum-core`).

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

## Reference 4-Model Leaderboard (NVIDIA L4, `synapse@9f55bf3`, 384 Evaluations)

Full 24-asset × 4-model × 4-recipe ablation verified on Google Colab NVIDIA L4 (`47/47` pytest green with native `aether_geo.so`, `0/24` border clipping, `20.2°` min novel-view separation):

| Model | License | Best Recipe | Raw Score | Best Score (`ΔRaw`) | Sim(3) Chamfer | F@1% | Novel IoU | Manifold | Humanoid ROI CD | L4 Speed / VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tencent Hunyuan3D-2mini-Turbo** | Non-Comm | `post_meshopt_game` | 76.50 | **78.82** (`+2.32`) | **23.45 mm** | **0.866** | **0.891** | **100.0%** | **7.44 mm** | `4.6s` / `4.48 GB` |
| **VAST AI TripoSG 1.5B** | **MIT** | `raw_baseline` | 73.00 | **73.00** (`0.00`) | 33.70 mm | 0.688 | 0.804 | **100.0%** | **8.53 mm** | `7.9s` / `5.14 GB` |
| **Classical VisualHull-SDF** | **Apache-2.0** | `full_classical` | 65.82 | **69.55** (`+3.73`) | 36.24 mm | 0.538 | 0.807 | **100.0%** | 19.59 mm | `0.15s` / CPU |
| **Microsoft TRELLIS-image-large** | **MIT** | `post_meshopt_game` | 65.48 | **67.76** (`+2.28`) | 53.80 mm | 0.532 | 0.766 | **100.0%** | 15.25 mm | `6.0s` / `10.5 GB` |

For detailed Colab GPU setup, model-specific pitfalls, visual/360° turntable video report generation, and `NEG-RB01~07` anti-cheat gates, see [docs/recon-bench-testing-guide.md](../../docs/recon-bench-testing-guide.md) and [.agents/skills/synapse-recon-bench/SKILL.md](../../.agents/skills/synapse-recon-bench/SKILL.md).

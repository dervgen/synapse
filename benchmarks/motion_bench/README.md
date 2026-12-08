---
type: Guide
title: "MotionBench-v1.1: Video-to-3D Motion Matrix Benchmark & Nightly Suite"
description: "MotionBench-v1.1 22-clip Tier A-G benchmark catalog, SO(3)/SE(3) trajectory metrics, and open-source dataset staging guide."
tags: [synapse, benchmark, motion_bench, recon]
status: active
last_revised: "2026-12-08"
stale_after: 2028-12-07T00:00:00Z
---
# MotionBench-v1.1: Video-to-3D Motion Matrix Benchmark & Nightly Suite

Versioned 22-clip benchmark (+ extensible Tier G open-source real-video GT manifests) covering:
- **Tier A (`A01–A06`)**: 3D rendered Ground-Truth skeleton & camera clips (`Soldier.glb` `-Z` 49-bone, `Michelle.glb` `+Z` 65-bone, static & orbit cameras, occlusion, airborne jump).
- **Tier B (`B01–B04`)**: Real-world monocular videos (`tennis.mp4` static, handheld walk, spin dance, lowlight).
- **Tier C (`C01–C04`)**: Classic optical mocap GT clips (Bandai Namco / SFU / LAFAN1 BVH or deterministic classic primitives: jog-turn, squat-reach, punch-kick, dance) + extensible Google Flow / Veo 3 slots (`google_flow_prompts.yaml`).
- **Tier D (`D01–D02`)**: Multi-rig adversarial retargeting (`-Z`, `+Z`, `+X`, non-unit scale) & dual-renderer parity (`fulgur` default vs `caelum-core`, `cross_renderer_iou >= 0.95`).
- **Tier E (`E01–E03`)**: High-dynamic / complex single-person choreography (boxing combo, wushu 360° spinning kick, Tai Chi Cloud Hands).
- **Tier F (`F01–F03`)**: 2P/3P multi-person interaction scenes evaluated with `evaluate_multi_person_fidelity` (IDSW = 0, track completeness, inter-person penetration).
- **Tier G (`G01+`, external staging)**: Open-source real/synthetic video GT datasets (**EMDB, AIST++, AMASS, BEDLAM, 3DPW**) staged into pickle-free canonical Y-up SMPL-22 via `scripts/stage_open_motion_benchmark.py`.

## Core Motion Matrix & World Trajectory Metrics

- **World Trajectory (GVHMR / WHAM / EMDB standard)**: `wa_mpjpe_mm` (chunk rigid SE(3)-aligned, no scale), `w_mpjpe_first_mm` (first-2-frame aligned world drift), `rte_pct` (path-normalized root translation error %).
- **SO(3) / SE(3) Motion Matrices**: `local_joint_geodesic_err_deg` (joints `1..J-1`, yaw-invariant), `root_rot_err_deg` (world-offset-invariant root tracking), `global_bone_geodesic_err_deg` (FK-accumulated chain error), `angular_vel_err_deg_s` (frame-to-frame relative rotation error).
- **Dynamics & Closed-Loop Parity**: `foot_sliding_cm`, `swing_lift_preservation` (measured pre-IK vs post-IK), `rms_jerk_mps3`, `reprojection_pck_05` / `reprojection_rmse_px`, `cross_renderer_iou`, `retarget_facing_cos`.

## Staging Open-Source Real-Video Benchmarks (EMDB / AIST++ / AMASS / BEDLAM / 3DPW)

```bash
# Convert extracted EMDB / AIST++ / AMASS / BEDLAM / 3DPW files into pickle-free Tier G bundle
python scripts/stage_open_motion_benchmark.py \
  --dataset emdb \
  --input-dir /path/to/emdb_raw \
  --output-dir /path/to/eval/motion_bench_emdb \
  --json

# Run MotionBench against the staged Tier G manifest
PYTHONPATH=python python scripts/run_motion_bench.py \
  --manifest /path/to/eval/motion_bench_emdb/manifest_emdb.json \
  --data-dir /path/to/eval/motion_bench_emdb \
  --mode cpu-replay \
  --output-dir out/emdb_eval \
  --json
```

> Non-commercial academic datasets (`commercial_allowed=False`) are strictly isolated from commercial training paths by `stage_open_motion_benchmark.py` (Exit 10 on policy violation).

## Generating Classic Skeleton GT Dataset

```bash
# Default renderer: fulgur (real-time Vulkan/D3D12)
python scripts/build_motion_bench_dataset.py \
  --output-dir /path/to/motion_bench_v1 \
  --renderer fulgur \
  --hero-rigs-dir h:/dervgen/fulgur/samples/assets/models

# Optional offline path-traced GT videos via caelum-core (or both)
python scripts/build_motion_bench_dataset.py \
  --output-dir /content/motion_bench_v1 \
  --renderer caelum \
  --bvh-dir /path/to/cmu_bvh
```

Large MP4/GLB/NPZ artifacts are archived on Google Drive (`gdrive:dervgen/data/benchmarks/motion_bench_v1/`) — never commit large binary assets to Git.

## Unified Scheduler Entrypoints (Stateless / Deterministic Exit Codes)

No cron/systemd timers are installed automatically; wire these commands into your unified scheduler:

| Tier | Suggested Cadence | Command | Exit Codes |
|---|---|---|---|
| **PR Fast Gate (`<30s` CPU)** | Every PR | `just motion-bench-fast` | `0` pass / `40` gate fail |
| **Daily CPU Replay (22 clips)** | Daily `02:00 CST` (`ubuntu24`) | `just motion-bench-replay --output-dir out/daily_cpu` | `0` / `20` / `40` |
| **Daily GPU Smoke (4 core clips)** | Daily `03:00 CST` (Colab T4) | `python3 scripts/run_motion_bench_nightly_gpu.py --suite nightly-4 --renderer fulgur --json` | `0` / `20` / `30` / `40` |
| **Sunday Full GPU Matrix (All 22 clips)** | Sunday `04:00 CST` (Colab GPU) | `python3 scripts/run_motion_bench_nightly_gpu.py --suite weekly-all --renderer fulgur --backends gvhmr,prompthmr --json` | `0` / `20` / `30` / `40` |

Pass `--renderer caelum` or `--renderer both` on any command to switch from the default `fulgur` renderer to offline `caelum-core` or dual-renderer parity mode.

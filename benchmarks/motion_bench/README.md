# MotionBench-v1: Video-to-3D Human Motion Benchmark & Nightly Suite

Versioned 16-clip benchmark covering:
- **Tier A (`A01–A06`)**: 3D rendered Ground-Truth skeleton & camera clips (`Soldier.glb` `-Z` 49-bone, `Michelle.glb` `+Z` 65-bone, static & orbit cameras, occlusion, airborne jump).
- **Tier B (`B01–B04`)**: Real-world monocular videos (`tennis.mp4` static, handheld walk, spin dance, lowlight).
- **Tier C (`C01–C04`)**: Classic skeleton mocap GT clips (CMU / LaFAN1 / Mixamo BVH or deterministic classic primitives: jog-turn, squat-reach, punch-kick, dance) + extensible Google Flow / Veo 3 slots (`google_flow_prompts.yaml`).
- **Tier D (`D01–D02`)**: Multi-rig adversarial retargeting (`-Z`, `+Z`, `+X`, non-unit scale) & dual-renderer parity (`fulgur` default vs `caelum-core`).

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
| **Daily CPU Replay (16 clips)** | Daily `02:00 CST` (`ubuntu24`) | `just motion-bench-replay --output-dir out/daily_cpu` | `0` / `20` / `40` |
| **Daily GPU Smoke (4 core clips)** | Daily `03:00 CST` (Colab T4) | `python3 scripts/run_motion_bench_nightly_gpu.py --suite nightly-4 --renderer fulgur --json` | `0` / `20` / `30` / `40` |
| **Sunday Full GPU Matrix (All 16 clips)** | Sunday `04:00 CST` (Colab GPU) | `python3 scripts/run_motion_bench_nightly_gpu.py --suite weekly-all --renderer fulgur --backends gvhmr,prompthmr --json` | `0` / `20` / `30` / `40` |

Pass `--renderer caelum` or `--renderer both` on any command to switch from the default `fulgur` renderer to offline `caelum-core` or dual-renderer parity mode.


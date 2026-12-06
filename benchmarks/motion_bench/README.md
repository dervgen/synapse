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

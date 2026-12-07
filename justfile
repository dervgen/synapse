# synapse — DervGen project

set allow-duplicate-recipes

# Default recipe
default: py-lint

# Fallback Python lint/test when ../rules_dervgen_env is absent (overridden by python.just when present)
py-lint:
    uvx ruff check python/ tests/ scripts/ tools/
    uvx ruff format --check python/ tests/ scripts/ tools/

py-test *args:
    uv run pytest {{args}}

# Build native C++ extensions (aether_geo + aether_metrics)
build-native:
    python3 scripts/build_native.py --backend=auto

# MotionBench-v1.1 fast PR gate (<30s CPU, default renderer: fulgur)
motion-bench-fast *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --mode fast --renderer fulgur --json {{args}}

# MotionBench-v1.1 full 22-clip CPU replay gate
motion-bench-replay *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --mode cpu-replay --renderer fulgur --json {{args}}

# MotionBench-v1.1 Sunday full GPU benchmark (all 22 scenes)
motion-bench-weekly *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --mode gpu-weekly-all --renderer fulgur --json {{args}}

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

# FaceTexBench-v1 fast PR gate (<20s CPU, Fitzpatrick I-VI light-flip invariance + UV transfer)
face-tex-bench-fast *args:
    PYTHONPATH=python python3 scripts/run_face_tex_bench.py --mode fast --recipes cpu_classical --baseline benchmarks/face_tex_bench/baseline_v1.json --json {{args}}

# FaceTexBench-v1 full 16-case CPU replay & HTML dashboard gate
face-tex-bench-replay *args:
    PYTHONPATH=python python3 scripts/run_face_tex_bench.py --mode cpu-replay --recipes cpu_classical --baseline benchmarks/face_tex_bench/baseline_v1.json --json {{args}}

# FaceTexBench-v1 Colab GPU weekly multi-recipe benchmark
face-tex-bench-weekly *args:
    PYTHONPATH=python python3 scripts/run_face_tex_bench_nightly_gpu.py --suite weekly-all --json {{args}}

# Import shared recipes (optional so standalone checkouts work without rules_dervgen_env)
import? '../rules_dervgen_env/just/common.just'
import? '../rules_dervgen_env/just/python.just'

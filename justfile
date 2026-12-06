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

# MotionBench-v1 fast PR gate (<30s CPU, default renderer: fulgur)
motion-bench-fast *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --mode fast --renderer fulgur --json {{args}}

# MotionBench-v1 full 16-clip CPU replay gate
motion-bench-replay *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --mode cpu-replay --renderer fulgur --json {{args}}

# MotionBench-v1 Sunday full GPU benchmark (all 16 scenes)
motion-bench-weekly *args:
    PYTHONPATH=python python3 scripts/run_motion_bench.py --mode gpu-weekly-all --renderer fulgur --json {{args}}

# Import shared recipes (optional so standalone checkouts work without rules_dervgen_env)
import? '../rules_dervgen_env/just/common.just'
import? '../rules_dervgen_env/just/python.just'

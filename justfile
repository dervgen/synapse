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

# Import shared recipes (optional so standalone checkouts work without rules_dervgen_env)
import? '../rules_dervgen_env/just/common.just'
import? '../rules_dervgen_env/just/python.just'

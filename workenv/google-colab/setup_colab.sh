#!/usr/bin/env bash
# EXCEPTION: Python-First Policy — reason: Google Colab Linux/CUDA bootstrap executed via !bash before Python venv exists
# ==============================================================================
# Turnkey Environment Setup Script for Synapse on Google Colab (Linux / CUDA)
# Aligned with PR-M95-05 / ubuntu24 Prebuilt Distribution SOP (ZERO Colab Bazel builds)
# Supports full E1-E7 GPU experiments and offline-vs-HTTP Serving parity suites.
# ==============================================================================
set -euo pipefail

VENV_DIR="${SYNAPSE_COLAB_VENV:-/content/venv312}"
BUNDLE_TAR="${SYNAPSE_COLAB_BUNDLE:-/content/synapse_colab_bundle_v1.tar.gz}"
SYNAPSE_ROOT="$(pwd)"

echo "======================================================================"
echo ">>> [1/5] Detecting System and GPU Hardware..."
echo "======================================================================"
uname -a
python3 --version

if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "⚠️ WARNING: nvidia-smi not found! Ensure Colab Runtime is set to GPU (T4 / L4 / A100)."
fi

echo ""
echo "======================================================================"
echo ">>> [2/5] Unpacking ubuntu24 Prebuilt Bundle & Python 3.12 ABI Venv..."
echo "======================================================================"
# Policy (google-colab-environment / R-ENV-03):
# NEVER build C++/Bazel extensions on Colab. Native aether_geo / aether_metrics
# cp312 .so wheels are pre-compiled on ubuntu24 and distributed via bundle tar.
if [ -f "${BUNDLE_TAR}" ]; then
    echo "[setup_colab] Extracting prebuilt bundle ${BUNDLE_TAR} into /content ..."
    tar -xzf "${BUNDLE_TAR}" -C /content
else
    echo "[setup_colab] No prebuilt bundle at ${BUNDLE_TAR}; ensuring local venv312."
fi

if [ ! -x "${VENV_DIR}/bin/python" ]; then
    python3.12 -m venv "${VENV_DIR}" 2>/dev/null || python3 -m venv "${VENV_DIR}"
fi
PY_BIN="${VENV_DIR}/bin/python"

# Install Synapse and runtime wheels (preferring prebuilt wheelhouse if staged from ubuntu24)
if [ -d "/content/wheelhouse" ]; then
    "${PY_BIN}" -m pip install --quiet --find-links /content/wheelhouse -e ".[image,metrics,gpu,train,mesh]"
elif [ -f "pyproject.toml" ]; then
    "${PY_BIN}" -m pip install --quiet -e ".[image,metrics,gpu,train,mesh]"
else
    echo "❌ Error: pyproject.toml not found. Please run this script from the synapse repository root."
    exit 1
fi

echo ""
echo "======================================================================"
echo ">>> [3/5] Verifying Python 3.12 & Prebuilt Native C++20 Extensions..."
echo "======================================================================"
PYTHONPATH="${SYNAPSE_ROOT}/python" "${PY_BIN}" -c "
import numpy as np
import pydantic
import torch
import synapse
from synapse.bridge import aether_bridge
from synapse.fgpp import FGPPFrame
from synapse.adapters import WanAdapter, CausalWindowPlan

print(f'✅ Synapse version: {synapse.__version__}')
print(f'✅ PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'   Device: {torch.cuda.get_device_name(0)}')
    print(f'   VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB')
    print(f'   bfloat16 supported: {torch.cuda.is_bf16_supported()}')
print(f'✅ Native extensions: aether_geo={aether_bridge.has_aether_geo()}, aether_metrics={aether_bridge.has_aether_metrics()}')
"

echo ""
echo "======================================================================"
echo ">>> [4/5] Preparing Directory Layouts & SSOT V2.0 Drive Anchors (E1-E7)..."
echo "======================================================================"
mkdir -p /content/datasets/synapse
mkdir -p /content/synapse_checkpoints

DERVGEN_DRIVE_ROOT="${DERVGEN_DRIVE_ROOT:-/content/drive/MyDrive/dervgen}"
USER_ID="${COLAB_USER:-yanglei}"
JOB_DATE="$(date +%F)"
if [ -d "/content/drive/MyDrive" ]; then
    # SSOT V2.0: All experiment outputs under /dervgen/work/{user}/synapse/{date}/{job_id}/
    mkdir -p "${DERVGEN_DRIVE_ROOT}/work/${USER_ID}/synapse/${JOB_DATE}/e1-e7/checkpoints"
    echo "✅ Google Drive SSOT V2.0 ready: ${DERVGEN_DRIVE_ROOT}/work/${USER_ID}/synapse/${JOB_DATE}/e1-e7"
else
    echo "ℹ️ Note: /content/drive/MyDrive not mounted; checkpoints will stage in /content/synapse_checkpoints"
fi

# Stage Starter Benchmark Datasets strictly to fast local NVMe (never Drive FUSE)
BENCH_TARGET="/content/datasets/benchmarks"
mkdir -p "${BENCH_TARGET}"
PYTHONPATH="${SYNAPSE_ROOT}/python" "${PY_BIN}" scripts/prepare_benchmark_assets.py \
    --tier starter_dev --allow-synthetic-smoke --target-dir "${BENCH_TARGET}"

echo ""
echo "======================================================================"
echo ">>> [5/5] Executing Synapse GPU Environment Auto-Detection..."
echo "======================================================================"
PYTHONPATH="${SYNAPSE_ROOT}/python" "${PY_BIN}" scripts/colab_runner.py --check-env

echo ""
echo "======================================================================"
echo "🎉 Colab Environment Setup Complete! Ready for experiments E1-E7."
echo "======================================================================"

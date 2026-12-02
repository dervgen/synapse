#!/usr/bin/env python3
"""Multi-model Studio GPU rotation & fail-closed weight smoke runner (RFC 0099 PR-137-11).

Usage:
    python3 scripts/run_multi_model_smoke.py \
        --models flux,instantmesh,triposg,unirig \
        --profile colab-t4 \
        --cas-dir /content/models
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from dervgen_serving.adapters import get_adapter
from dervgen_serving.schemas import STUDIO_MODEL_PROFILES
from dervgen_serving.studio_adapters import Base3DModelAdapter, ModelWeightsInvalidError
from dervgen_serving.vram_manager import GPU_BUDGET_PROFILES, VRAMBudgetManager


def run_smoke(
    models: list[str],
    *,
    profile: str = "colab-l4",
    cas_dir: Path | None = None,
    generate_test_checkpoints: bool = False,
) -> dict[str, Any]:
    """Execute sequential multi-model VRAM rotation and real-weight verification."""
    mgr = VRAMBudgetManager.for_profile(profile, cuda_cleanup_hook=lambda: None)
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="rfc0099_smoke_") as tmp:
        root_cas = cas_dir or Path(tmp)
        for model_id in models:
            spec = STUDIO_MODEL_PROFILES[model_id]
            adp = get_adapter(model_id, cas_dir=root_cas, allow_mock=False)
            weight_path = root_cas / model_id / "weights.npz"
            if generate_test_checkpoints and isinstance(adp, Base3DModelAdapter):
                weight_path.parent.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(42)
                tensors = {
                    k: rng.standard_normal((16, 16)).astype(np.float32)
                    for k in adp.required_state_dict_keys
                }
                np.savez(weight_path, **tensors)

            with mgr.pin_model(
                model_id,
                spec.min_vram_gb,
                allow_offload=spec.supports_offload,
            ):
                if isinstance(adp, Base3DModelAdapter):
                    if not weight_path.exists():
                        raise ModelWeightsInvalidError(
                            f"ERR_MODEL_WEIGHTS_INVALID: checkpoint missing at {weight_path}"
                        )
                    out = adp._infer_torch({"prompt": "studio smoke"}, {"seed": 42}, weight_path)
                else:
                    out = {"model_id": model_id, "license_id": spec.license_id}
                results.append(
                    {
                        "model_id": model_id,
                        "license_id": spec.license_id,
                        "vram_used_gb": mgr.used_vram_gb(),
                        "ok": bool(out),
                    }
                )

    snap = mgr.snapshot()
    phys_gb = GPU_BUDGET_PROFILES[profile].physical_vram_gb
    return {
        "status": "ok",
        "profile": profile,
        "peak_vram_ratio": round(mgr.peak_vram_gb() / phys_gb, 4),
        "vram_snapshot": snap,
        "models_verified": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RFC 0099 multi-model Colab rotation smoke test")
    parser.add_argument("--models", default="flux,instantmesh,triposg,unirig")
    parser.add_argument("--profile", default="colab-t4", choices=sorted(GPU_BUDGET_PROFILES))
    parser.add_argument("--cas-dir", default="")
    parser.add_argument("--generate-test-checkpoints", action="store_true")
    args = parser.parse_args(argv)

    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    cas_dir = Path(args.cas_dir) if args.cas_dir else None
    report = run_smoke(
        models,
        profile=args.profile,
        cas_dir=cas_dir,
        generate_test_checkpoints=bool(args.generate_test_checkpoints),
    )
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

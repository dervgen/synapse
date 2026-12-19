#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Isolated subprocess worker for Couture-Synth multi-part garment synthesis (PLAN-0239 PR-239-11)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from synapse.errors import ExitCode, SynapseError


def run_worker(
    request: dict[str, Any], *, model_dir: Path | None = None
) -> tuple[int, dict[str, Any]]:
    """Run Couture-Synth via real TRELLIS.2-4B checkpoint + multi-part OpenPBR GLB segmentation."""
    from scripts.workers.trellis2_worker import run_worker as run_trellis2

    rc, gen_payload = run_trellis2(request, model_dir=model_dir)
    if rc != int(ExitCode.OK):
        gen_payload["service"] = "couture_synth"
        return rc, gen_payload

    from synapse.couture.synth import COUTURE_CATEGORIES, CoutureSynthConfig, run_couture_synth

    raw_inputs = request.get("inputs")
    inputs: dict[str, Any] = raw_inputs if isinstance(raw_inputs, dict) else {}
    raw_params = request.get("params")
    params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
    raw_cat = (
        str(
            params.get("category")
            or request.get("category")
            or inputs.get("category")
            or "footwear"
        )
        .strip()
        .lower()
    )
    category = raw_cat if raw_cat in COUTURE_CATEGORIES else "footwear"
    image_ref = str(
        inputs.get("image_path")
        or inputs.get("ref")
        or request.get("image_path")
        or request.get("ref")
        or "couture_ref"
    )
    raw_out = params.get("out_dir") or request.get("out_dir") or inputs.get("out_dir")
    out_dir = Path(str(raw_out)) if raw_out else Path(tempfile.mkdtemp(prefix="couture_synth_"))

    try:
        synth_res = run_couture_synth(
            CoutureSynthConfig(
                category=category,
                ref=image_ref,
                out_dir=out_dir,
                generator_backend="trellis2_4b",
                mesh_runner=lambda _cfg: {
                    "vertices": gen_payload["vertices"],
                    "faces": gen_payload["faces"],
                },
            )
        )
    except SynapseError as exc:
        return (
            int(exc.exit_code),
            {
                "status": "error",
                "service": "couture_synth",
                "exit_code": int(exc.exit_code),
                "error": str(exc),
                "agent_fix_hint": exc.agent_fix_hint,
            },
        )

    out_payload: dict[str, Any] = {
        **gen_payload,
        "service": "couture_synth",
        "generator_backend": "trellis2_4b",
        "asset_id": synth_res.asset_id,
        "category": synth_res.category,
        "parts": synth_res.parts,
        "glb_path": synth_res.glb_path,
        "manifest_path": synth_res.manifest_path,
        "provenance_path": synth_res.provenance_path,
        "microsurface_report": synth_res.microsurface_report,
    }
    return int(ExitCode.OK), out_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed Couture-Synth isolated serving worker."
    )
    parser.add_argument("--model-dir", default=None, help="Path to garment/TRELLIS.2-4B weights.")
    parser.add_argument(
        "--input-json", default=None, help="Optional JSON request file (else stdin)."
    )
    args = parser.parse_args(argv)
    try:
        raw = (
            Path(args.input_json).read_text(encoding="utf-8")
            if args.input_json
            else sys.stdin.read()
        )
        req = json.loads(raw) if raw.strip() else {}
    except Exception as exc:
        sys.stdout.write(
            json.dumps(
                {
                    "status": "error",
                    "service": "couture_synth",
                    "exit_code": int(ExitCode.CONTRACT_ERROR),
                    "error": f"Invalid JSON input: {exc}",
                }
            )
            + "\n"
        )
        return int(ExitCode.CONTRACT_ERROR)
    rc, payload = run_worker(req, model_dir=Path(args.model_dir) if args.model_dir else None)
    serialized = json.dumps(payload) + "\n"
    if rc != int(ExitCode.OK):
        sys.stderr.write(serialized)
    sys.stdout.write(serialized)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Isolated subprocess worker for DiffusionRenderer / Open-Delight inverse PBR AOV decomposition."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from synapse.errors import ExitCode


def run_worker(
    request: dict[str, Any], *, model_dir: Path | None = None
) -> tuple[int, dict[str, Any]]:
    """Run inverse PBR AOV decomposition when DiffusionRenderer runtime & weights exist; else Exit 30."""
    resolved_dir = model_dir or (
        Path(str(request["model_dir"])) if request.get("model_dir") else None
    )
    if resolved_dir is None or not resolved_dir.is_dir():
        return (
            int(ExitCode.BACKEND_UNAVAILABLE),
            {
                "status": "error",
                "service": "diffusion_renderer",
                "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
                "error": f"DiffusionRenderer model directory not found: {resolved_dir}",
            },
        )
    weights = [
        p
        for p in resolved_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".safetensors", ".pt", ".pth", ".bin")
    ]
    if not weights:
        return (
            int(ExitCode.BACKEND_UNAVAILABLE),
            {
                "status": "error",
                "service": "diffusion_renderer",
                "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
                "error": f"No checkpoint weight files found under {resolved_dir}",
            },
        )
    try:
        dr_mod = importlib.import_module("diffusion_renderer")
        run_fn = getattr(dr_mod, "decompose_inverse_pbr", None)
    except Exception as exc:
        return (
            int(ExitCode.BACKEND_UNAVAILABLE),
            {
                "status": "error",
                "service": "diffusion_renderer",
                "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
                "error": f"diffusion_renderer runtime unavailable: {exc}",
            },
        )
    if not callable(run_fn):
        return (
            int(ExitCode.BACKEND_UNAVAILABLE),
            {
                "status": "error",
                "service": "diffusion_renderer",
                "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
                "error": "diffusion_renderer.decompose_inverse_pbr entry point missing",
            },
        )
    result = dict(run_fn(str(resolved_dir), request.get("inputs", {}), request.get("params", {})))
    return int(ExitCode.OK), {"status": "ok", "service": "diffusion_renderer", **result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed DiffusionRenderer / Open-Delight inverse PBR worker."
    )
    parser.add_argument("--model-dir", default=None, help="Path to DiffusionRenderer weights.")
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
                    "service": "diffusion_renderer",
                    "exit_code": int(ExitCode.CONTRACT_ERROR),
                    "error": f"Invalid JSON input: {exc}",
                }
            )
            + "\n"
        )
        return int(ExitCode.CONTRACT_ERROR)
    rc, payload = run_worker(req, model_dir=Path(args.model_dir) if args.model_dir else None)
    sys.stdout.write(json.dumps(payload) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

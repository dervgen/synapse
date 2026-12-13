#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Isolated subprocess worker for TRELLIS.2-4B image-to-3D serving (PLAN-0239 PR-239-11 / R-GOV-03)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from synapse.errors import ExitCode


def _fail(message: str, *, code: ExitCode = ExitCode.BACKEND_UNAVAILABLE, hint: str = "") -> int:
    payload = {
        "status": "error",
        "service": "trellis2",
        "exit_code": int(code),
        "error": message,
        "agent_fix_hint": hint
        or "Install the 'trellis2' GPU runtime (Trellis2ImageTo3DPipeline) and stage trellis2_4b .safetensors weights.",
    }
    sys.stdout.write(json.dumps(payload) + "\n")
    return int(code)


def run_worker(
    request: dict[str, Any], *, model_dir: Path | None = None
) -> tuple[int, dict[str, Any]]:
    """Execute TRELLIS.2-4B inference if runtime + checkpoints are present, else fail closed (Exit 30).

    Explicitly forbids falling back to legacy TRELLIS v1 (`trellis.pipelines.TrellisImageTo3DPipeline`).
    """
    resolved_dir = model_dir or (
        Path(str(request["model_dir"])) if request.get("model_dir") else None
    )
    if resolved_dir is None or not resolved_dir.is_dir():
        return (
            int(ExitCode.BACKEND_UNAVAILABLE),
            {
                "status": "error",
                "service": "trellis2",
                "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
                "error": f"TRELLIS.2-4B model directory not found: {resolved_dir}",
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
                "service": "trellis2",
                "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
                "error": f"No TRELLIS.2-4B checkpoint weight files found under {resolved_dir}",
            },
        )
    try:
        trellis2_mod = importlib.import_module("trellis2.pipelines")
        pipe_cls = getattr(trellis2_mod, "Trellis2ImageTo3DPipeline", None)
    except Exception as exc:
        return (
            int(ExitCode.BACKEND_UNAVAILABLE),
            {
                "status": "error",
                "service": "trellis2",
                "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
                "error": (
                    f"trellis2.pipelines (Trellis2ImageTo3DPipeline / trellis2_4b) unavailable: {exc}; "
                    "legacy TRELLIS v1 fallback is forbidden (R-GOV-03)."
                ),
            },
        )
    if pipe_cls is None:
        return (
            int(ExitCode.BACKEND_UNAVAILABLE),
            {
                "status": "error",
                "service": "trellis2",
                "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
                "error": "Trellis2ImageTo3DPipeline not found in trellis2.pipelines (legacy v1 rejected).",
            },
        )

    from PIL import Image

    image_path = request.get("inputs", {}).get("image_path") or request.get("image_path")
    if not image_path or not Path(str(image_path)).is_file():
        return (
            int(ExitCode.RESOURCE_MISSING),
            {
                "status": "error",
                "service": "trellis2",
                "exit_code": int(ExitCode.RESOURCE_MISSING),
                "error": f"Input image_path not found: {image_path}",
            },
        )
    pipe = pipe_cls.from_pretrained(str(resolved_dir))
    outputs = pipe.run(Image.open(str(image_path)).convert("RGB"))
    mesh = outputs["mesh"][0]
    verts = mesh.vertices.detach().cpu().numpy().tolist()
    faces = mesh.faces.detach().cpu().numpy().tolist()
    return (
        int(ExitCode.OK),
        {
            "status": "ok",
            "service": "trellis2",
            "generator_backend": "trellis2_4b",
            "vertices": verts,
            "faces": faces,
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed TRELLIS.2-4B isolated serving worker."
    )
    parser.add_argument(
        "--model-dir", default=None, help="Path to TRELLIS.2-4B checkpoint directory."
    )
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
        return _fail(f"Invalid JSON input: {exc}", code=ExitCode.CONTRACT_ERROR)
    rc, payload = run_worker(req, model_dir=Path(args.model_dir) if args.model_dir else None)
    sys.stdout.write(json.dumps(payload) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

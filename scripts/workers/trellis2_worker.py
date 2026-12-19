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


def _resolve_model_dir(request: dict[str, Any], model_dir: Path | None) -> Path | None:
    if model_dir is not None:
        return model_dir
    if request.get("model_dir"):
        return Path(str(request["model_dir"]))
    raw_params = request.get("params")
    params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
    if params.get("model_dir"):
        return Path(str(params["model_dir"]))
    weight_files = request.get("weights_files")
    if isinstance(weight_files, list) and weight_files:
        first = Path(str(weight_files[0]))
        return first.parent if first.is_file() else first
    return None


def _load_input_rgb_image(request: dict[str, Any]) -> Any:
    """Resolve input RGB PIL.Image from path (`image_path`/`ref`) or ndarray payload (`image`/`concept_image`)."""
    import numpy as np
    from PIL import Image

    raw_inputs = request.get("inputs")
    inputs: dict[str, Any] = raw_inputs if isinstance(raw_inputs, dict) else {}
    raw_path = (
        inputs.get("image_path")
        or inputs.get("ref")
        or request.get("image_path")
        or request.get("ref")
    )
    if isinstance(raw_path, str) and raw_path.strip():
        p = Path(raw_path.strip())
        if p.is_file():
            return Image.open(str(p)).convert("RGB")
    for key in ("image", "concept_image", "rgb"):
        val = inputs.get(key)
        if val is None:
            continue
        if isinstance(val, dict) and "__ndarray__" in val:
            from synapse.bridge.wire_codec import decode_wire_ndarray

            arr = np.asarray(decode_wire_ndarray(val))
        else:
            arr = np.asarray(val)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            if np.issubdtype(arr.dtype, np.floating):
                arr_u8 = np.clip(arr[..., :3] * 255.0, 0, 255).astype(np.uint8)
            else:
                arr_u8 = np.clip(arr[..., :3], 0, 255).astype(np.uint8)
            return Image.fromarray(arr_u8, mode="RGB")
    return None


def run_worker(
    request: dict[str, Any], *, model_dir: Path | None = None
) -> tuple[int, dict[str, Any]]:
    """Execute TRELLIS.2-4B inference if runtime + checkpoints are present, else fail closed (Exit 30).

    Explicitly forbids falling back to legacy TRELLIS v1 (`trellis.pipelines.TrellisImageTo3DPipeline`).
    """
    resolved_dir = _resolve_model_dir(request, model_dir)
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

    pil_img = _load_input_rgb_image(request)
    if pil_img is None:
        return (
            int(ExitCode.RESOURCE_MISSING),
            {
                "status": "error",
                "service": "trellis2",
                "exit_code": int(ExitCode.RESOURCE_MISSING),
                "error": "Input image_path/ref/image not found or unreadable.",
            },
        )
    pipe = pipe_cls.from_pretrained(str(resolved_dir))
    try:
        import torch

        if torch.cuda.is_available() and hasattr(pipe, "cuda"):
            pipe.cuda()
    except ImportError:
        pass
    outputs = pipe.run(pil_img)
    if isinstance(outputs, dict) and "mesh" in outputs:
        mesh = outputs["mesh"][0]
    elif isinstance(outputs, (list, tuple)) and outputs:
        mesh = outputs[0]
    else:
        mesh = outputs
    verts_raw = mesh.vertices
    faces_raw = mesh.faces
    verts = (
        verts_raw.detach().cpu().numpy().tolist()
        if hasattr(verts_raw, "detach")
        else list(verts_raw)
    )
    faces = (
        faces_raw.detach().cpu().numpy().tolist()
        if hasattr(faces_raw, "detach")
        else list(faces_raw)
    )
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
    serialized = json.dumps(payload) + "\n"
    if rc != int(ExitCode.OK):
        sys.stderr.write(serialized)
    sys.stdout.write(serialized)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

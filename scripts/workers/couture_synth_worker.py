#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Isolated subprocess worker for Couture-Synth garment synthesis (PR-M101-01 / R-GOV-03 fail-closed)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from synapse.errors import ExitCode


def run_worker(
    request: dict[str, Any], *, model_dir: Path | None = None
) -> tuple[int, dict[str, Any]]:
    """Run Couture-Synth via TRELLIS.2 checkpoint + garment post-processing, or fail closed (Exit 30)."""
    from scripts.workers.trellis2_worker import run_worker as run_trellis2

    rc, gen_payload = run_trellis2(request, model_dir=model_dir)
    if rc != int(ExitCode.OK):
        gen_payload["service"] = "couture_synth"
        return rc, gen_payload
    gen_payload["service"] = "couture_synth"
    gen_payload["generator_backend"] = "trellis2_4b"
    return int(ExitCode.OK), gen_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed Couture-Synth isolated serving worker."
    )
    parser.add_argument("--model-dir", default=None, help="Path to garment/TRELLIS.2 weights.")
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
    sys.stdout.write(json.dumps(payload) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

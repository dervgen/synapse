#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI runner for Couture-Bench (SYN-RFC-0073 ``G-CHS-01 .. G-CHS-06``).

Deterministic exit codes:
    0  — All 6 hard gates passed across all evaluated assets
    10 — Contract validation or G-CHS-06 commercial SPDX license violation
    20 — Missing manifest, missing GLB/roughness asset, or SHA-256 mismatch
    30 — Requested native geometry backend (aether_geo) unavailable
    40 — One or more G-CHS-01..05 quality gates failed (e.g. flat roughness grid)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.couture.bench import run_couture_bench
from synapse.errors import SynapseError

DEFAULT_MANIFEST = REPO_ROOT / "benchmarks" / "couture_bench" / "manifest_v1.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run SYN-RFC-0073 Couture-Bench (G-CHS-01..06) batch evaluation."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to Couture-Bench manifest JSON (default: benchmarks/couture_bench/manifest_v1.json).",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "replay"),
        default="replay",
        help="Evaluation mode: fast (3 multi-part categories) or replay (all 7 categories).",
    )
    parser.add_argument(
        "--commercial-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce G-CHS-06 commercial-safe SPDX license allowlist (default: True).",
    )
    parser.add_argument(
        "--geometry-backend",
        choices=("auto", "native", "python"),
        default="auto",
        help="Geometry validation backend for G-CHS-01 (default: auto).",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        default=False,
        help="Skip SHA-256 verification on fixture files (diagnostics only).",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Optional comma-separated category subset (e.g. footwear,blouse).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write couture_bench_scorecard.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit pure JSON scorecard to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cats = (
        [c.strip() for c in str(args.categories).split(",") if c.strip()]
        if args.categories
        else None
    )
    try:
        report = run_couture_bench(
            manifest_path=args.manifest,
            mode=cast(Literal["fast", "replay"], args.mode),
            commercial_only=bool(args.commercial_only),
            output_dir=args.output_dir,
            geometry_backend=cast(Literal["auto", "native", "python"], args.geometry_backend),
            verify_sha256=not bool(args.skip_sha256),
            categories=cats,
            raise_on_fail=False,
        )
        payload = report.to_dict()
        if args.json:
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        else:
            status = "PASS" if report.passed else "FAIL"
            sys.stdout.write(
                f"[Couture-Bench {report.mode}] {status}: "
                f"{report.passed_assets}/{report.total_assets} assets passed "
                f"(backend={report.geometry_backend}, exit_code={report.exit_code}).\n"
            )
            if report.failed_gate_ids:
                sys.stderr.write(f"Failed gates: {', '.join(report.failed_gate_ids)}\n")
        return report.exit_code
    except SynapseError as exc:
        err_payload = exc.to_json_dict()
        if args.json:
            sys.stdout.write(json.dumps(err_payload, indent=2) + "\n")
        else:
            sys.stderr.write(f"Error [{int(exc.exit_code)}]: {exc}\n")
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())

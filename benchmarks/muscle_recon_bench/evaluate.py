#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI runner for MuscleReconBench-v1 (SYN-RFC-0081)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal, cast

from synapse.bench.muscle_recon_bench import run_muscle_recon_bench
from synapse.errors import ExitCode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MuscleReconBench-v1 (SYN-RFC-0081)")
    parser.add_argument(
        "--manifest",
        default=str(Path(__file__).resolve().parent / "manifest.json"),
        help="Path to MuscleReconBench-v1 manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/muscle_recon_bench",
        help="Directory for IR outputs, summary.json, and zero-CDN HTML dashboard",
    )
    parser.add_argument("--mode", choices=["fast", "replay"], default="fast")
    parser.add_argument("--json", action="store_true", default=False)
    args = parser.parse_args(argv)

    report = run_muscle_recon_bench(
        manifest_path=Path(args.manifest),
        output_dir=Path(args.output_dir),
        mode=cast(Literal["fast", "replay"], args.mode),
    )
    payload = report.to_dict()
    if args.json:
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        status = "PASS" if report.passed else "FAIL"
        sys.stdout.write(
            f"MuscleReconBench-v1 [{status}] {report.passed_count}/{report.scenario_count} "
            f"(Fitzpatrick F1 spread={report.fitzpatrick_f1_spread:.4f}, "
            f"elapsed={report.elapsed_seconds:.2f}s) -> {report.html_report_path}\n"
        )
    return int(ExitCode.OK if report.passed else ExitCode.CIRCUIT_BREAKER)


if __name__ == "__main__":
    sys.exit(main())

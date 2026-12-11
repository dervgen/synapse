#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI runner for ExtremitySkinBench-v1 (SYN-RFC-0080)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal, cast

from synapse.bench.extremity_skin_bench import run_extremity_skin_bench
from synapse.errors import ExitCode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ExtremitySkinBench-v1 (SYN-RFC-0080)")
    parser.add_argument(
        "--manifest",
        default=str(Path(__file__).resolve().parent / "manifest.json"),
        help="Path to ExtremitySkinBench-v1 manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/extremity_skin_bench",
        help="Directory for baked maps, summary.json, and zero-CDN HTML dashboard",
    )
    parser.add_argument("--mode", choices=["fast", "replay"], default="fast")
    parser.add_argument("--json", action="store_true", default=False)
    args = parser.parse_args(argv)

    report = run_extremity_skin_bench(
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
            f"ExtremitySkinBench-v1 [{status}] {report.passed_count}/{report.case_count} "
            f"(Fitzpatrick spread={report.fitzpatrick_delta_e_spread:.3f}, "
            f"elapsed={report.elapsed_seconds:.2f}s) -> {report.html_report_path}\n"
        )
    return int(ExitCode.OK if report.passed else ExitCode.CIRCUIT_BREAKER)


if __name__ == "__main__":
    sys.exit(main())

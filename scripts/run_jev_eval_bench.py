#!/usr/bin/env python3
"""CLI entrypoint for RFC 0106 Jev-Eval-Bench (5 blind splits / 6 dimensions)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from synapse.bench.jev_eval_bench import (
    JevEvalBundle,
    evaluate_jev_eval_bench,
    write_jev_eval_report,
)
from synapse.errors import SynapseError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run RFC 0106 Jev-Eval-Bench blind evaluation and emit jev_eval_report_v1.json."
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="Path to JevEvalBundle JSON file containing all 5 blind splits.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for jev_eval_report_v1.json.",
    )
    parser.add_argument(
        "--allow-non-production",
        action="store_true",
        default=False,
        help="Disable NEG-106-02 strict promotion guard (local diagnostics only).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        raw = args.bundle.read_text(encoding="utf-8")
        bundle = JevEvalBundle.model_validate_json(raw)
        report = evaluate_jev_eval_bench(
            bundle,
            strict_promotion=not args.allow_non_production,
            raise_on_fail=False,
        )
        if args.output is not None:
            write_jev_eval_report(report, args.output)
        print(json.dumps(report.model_dump(), indent=2))
        return 0 if report.passed else 40
    except SynapseError as exc:
        print(json.dumps({"error": str(exc), "exit_code": int(exc.exit_code)}), file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())

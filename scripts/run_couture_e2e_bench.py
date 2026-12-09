#!/usr/bin/env python3
"""CLI runner for Couture S1->S6 End-to-End evaluation suite (SYN-RFC-0076 / PR-EV07)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.couture_e2e_bench import CoutureE2EMode, run_couture_e2e_bench
from synapse.errors import SynapseError

DEFAULT_MANIFEST = REPO_ROOT / "benchmarks" / "couture_bench" / "manifest_v1.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--mode", choices=("fast", "replay"), default="fast")
    parser.add_argument("--commercial-only", action="store_true", default=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--write-baseline", action="store_true", default=False)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    mode: CoutureE2EMode = "replay" if args.mode == "replay" else "fast"
    try:
        report = run_couture_e2e_bench(
            args.manifest,
            mode=mode,
            commercial_only=bool(args.commercial_only),
            output_dir=args.output_dir,
            baseline_path=args.baseline,
            write_baseline=bool(args.write_baseline),
            raise_on_fail=False,
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(
                f"[Couture-E2E] mode={report.mode} passed={report.passed} "
                f"failed={list(report.failed_stages)} elapsed={report.elapsed_sec:.2f}s"
            )
        return int(report.exit_code)
    except SynapseError as exc:
        if args.json:
            print(json.dumps(exc.to_json_dict(), indent=2))
        else:
            print(f"Error [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())

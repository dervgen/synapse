#!/usr/bin/env python3
"""CLI runner for Couture S1->S6 End-to-End evaluation suite (SYN-RFC-0076 / PR-EV07)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.couture_e2e_bench import CoutureE2EMode, run_couture_e2e_bench
from synapse.cli.common import run_script_cli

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

    def _run() -> tuple[dict[str, Any], int]:
        report = run_couture_e2e_bench(
            args.manifest,
            mode=mode,
            commercial_only=bool(args.commercial_only),
            output_dir=args.output_dir,
            baseline_path=args.baseline,
            write_baseline=bool(args.write_baseline),
            raise_on_fail=False,
        )
        return report.to_dict(), int(report.exit_code)

    return run_script_cli(
        _run,
        json_mode=bool(args.json),
        indent=2,
        on_human_output=lambda p: print(
            f"[Couture-E2E] mode={p['mode']} passed={p['passed']} "
            f"failed={list(p['failed_stages'])} elapsed={p['elapsed_sec']:.2f}s"
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())

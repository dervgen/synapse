#!/usr/bin/env python3
"""CLI runner for Dynamic4D-Bench coupled evaluation suite (SYN-RFC-0076 / PR-EV08B)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.dynamic_4d_bench import Dynamic4DMode, run_dynamic_4d_bench
from synapse.cli.common import run_script_cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "replay"), default="fast")
    parser.add_argument("--num-frames", type=int, default=None)
    parser.add_argument("--motion-source", default="apache2_humanoid53")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--write-baseline", action="store_true", default=False)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    mode: Dynamic4DMode = "replay" if args.mode == "replay" else "fast"

    def _run() -> tuple[dict[str, Any], int]:
        report = run_dynamic_4d_bench(
            mode=mode,
            num_frames=args.num_frames,
            motion_source=args.motion_source,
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
            f"[Dynamic4D-Bench] mode={p['mode']} T={p['num_frames']} "
            f"passed={p['passed']} failed={list(p['failed_gates'])}"
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())

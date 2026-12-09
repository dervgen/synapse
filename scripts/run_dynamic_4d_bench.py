#!/usr/bin/env python3
"""CLI runner for Dynamic4D-Bench coupled evaluation suite (SYN-RFC-0076 / PR-EV08B)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.dynamic_4d_bench import Dynamic4DMode, run_dynamic_4d_bench
from synapse.errors import SynapseError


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
    try:
        report = run_dynamic_4d_bench(
            mode=mode,
            num_frames=args.num_frames,
            motion_source=args.motion_source,
            output_dir=args.output_dir,
            baseline_path=args.baseline,
            write_baseline=bool(args.write_baseline),
            raise_on_fail=False,
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(
                f"[Dynamic4D-Bench] mode={report.mode} T={report.num_frames} "
                f"passed={report.passed} failed={list(report.failed_gates)}"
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

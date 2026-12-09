#!/usr/bin/env python3
"""CLI runner for GenTex-Bench R6_generative_4k_hf 3-way ablation (SYN-RFC-0076 / PR-EV08A)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.gen_tex_bench import GenTexMode, run_gentex_bench
from synapse.errors import SynapseError

DEFAULT_RECIPES_YAML = REPO_ROOT / "benchmarks" / "face_tex_bench" / "gentex_recipes_v1.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "replay"), default="fast")
    parser.add_argument("--recipes-yaml", type=Path, default=DEFAULT_RECIPES_YAML)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--write-baseline", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    mode: GenTexMode = "replay" if args.mode == "replay" else "fast"
    try:
        report = run_gentex_bench(
            mode=mode,
            recipes_yaml=args.recipes_yaml,
            output_dir=args.output_dir,
            baseline_path=args.baseline,
            write_baseline=bool(args.write_baseline),
            seed=args.seed,
            raise_on_fail=False,
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(
                f"[GenTex-Bench] mode={report.mode} passed={report.passed} "
                f"snr_gain={report.hf_snr_gain_r6c_vs_r6b_db:.2f}dB elapsed={report.elapsed_sec:.2f}s"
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

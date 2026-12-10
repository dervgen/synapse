#!/usr/bin/env python3
"""CLI runner for GenTex-Bench R6_generative_4k_hf 3-way ablation (SYN-RFC-0076 / PR-EV08A)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.gen_tex_bench import GenTexMode, run_gentex_bench
from synapse.cli.common import run_script_cli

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

    def _run() -> tuple[dict[str, Any], int]:
        report = run_gentex_bench(
            mode=mode,
            recipes_yaml=args.recipes_yaml,
            output_dir=args.output_dir,
            baseline_path=args.baseline,
            write_baseline=bool(args.write_baseline),
            seed=args.seed,
            raise_on_fail=False,
        )
        return report.to_dict(), int(report.exit_code)

    return run_script_cli(
        _run,
        json_mode=bool(args.json),
        indent=2,
        on_human_output=lambda p: print(
            f"[GenTex-Bench] mode={p['mode']} passed={p['passed']} "
            f"snr_gain={p['hf_snr_gain_r6c_vs_r6b_db']:.2f}dB elapsed={p['elapsed_sec']:.2f}s"
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())

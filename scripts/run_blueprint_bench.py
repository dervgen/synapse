#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""BlueprintBench-v1 fast CPU ablation & curated manifest gate runner (SYN-RFC-0077 PR-BP13B)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from synapse.bench.blueprint_bench import BenchMode, run_blueprint_bench_ablation
from synapse.errors import ExitCode, SynapseError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run BlueprintBench-v1 4-recipe ablation or curated NEG-BP09 verification gate."
    )
    parser.add_argument("--mode", choices=["fast", "curated"], default="fast")
    parser.add_argument("--manifest", default=None, help="Path to manifest_v1.json")
    parser.add_argument(
        "--output", "-o", default=None, help="Optional directory for HTML & JSON reports"
    )
    parser.add_argument("--json", action="store_true", default=False, help="Emit pure JSON stdout")
    args = parser.parse_args(argv)

    mode: BenchMode = "curated" if args.mode == "curated" else "fast"
    manifest_path = Path(args.manifest) if args.manifest else None
    out_dir = Path(args.output) if args.output else None

    try:
        report = run_blueprint_bench_ablation(
            mode=mode,
            manifest_path=manifest_path,
            output_dir=out_dir,
        )
    except SynapseError as exc:
        if args.json:
            json.dump(exc.to_json_dict("blueprint-bench"), sys.stdout, default=str)
            print()
        else:
            print(f"[BlueprintBench-v1] {exc}. {exc.agent_fix_hint}", file=sys.stderr)
        return int(exc.exit_code)
    except Exception as exc:
        code = (
            ExitCode.RESOURCE_MISSING
            if isinstance(exc, FileNotFoundError)
            else ExitCode.CONTRACT_ERROR
        )
        err = SynapseError(str(exc), code, "Check --manifest / --output arguments and retry.")
        if args.json:
            json.dump(err.to_json_dict("blueprint-bench"), sys.stdout, default=str)
            print()
        else:
            print(
                f"[BlueprintBench-v1] Unexpected error ({type(exc).__name__}): {exc}",
                file=sys.stderr,
            )
        return int(err.exit_code)

    payload = report.to_dict()
    payload["status"] = "ok" if report.all_passed else "gate_failed"
    if args.json:
        json.dump(payload, sys.stdout)
        print()
    else:
        for row in report.recipes:
            tag = "PASS" if row.passed else "FAIL"
            print(
                f"[{tag}] {row.recipe_id}: slice_iou={row.slice_section_iou:.3f} "
                f"fingers={row.finger_separation_score:.2f} quad={row.quad_ratio:.2f} "
                f"({row.elapsed_ms:.1f} ms)"
            )
    return int(ExitCode.OK if report.all_passed else ExitCode.CIRCUIT_BREAKER)


if __name__ == "__main__":
    raise SystemExit(main())

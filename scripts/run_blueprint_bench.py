#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""BlueprintBench-v1 fast CPU ablation & curated manifest gate runner (SYN-RFC-0077 PR-BP13B)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from synapse.bench.blueprint_bench import BenchMode, run_blueprint_bench_ablation
from synapse.cli.common import run_script_cli
from synapse.errors import ExitCode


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

    def _run() -> tuple[dict[str, Any], int]:
        report = run_blueprint_bench_ablation(
            mode=mode, manifest_path=manifest_path, output_dir=out_dir
        )
        payload = report.to_dict()
        payload["status"] = "ok" if report.all_passed else "gate_failed"
        return payload, int(ExitCode.OK if report.all_passed else ExitCode.CIRCUIT_BREAKER)

    def _print_human(payload: dict[str, Any]) -> None:
        for row in payload.get("recipes", []):
            tag = "PASS" if row["passed"] else "FAIL"
            print(
                f"[{tag}] {row['recipe_id']}: slice_iou={row['slice_section_iou']:.3f} "
                f"fingers={row['finger_separation_score']:.2f} quad={row['quad_ratio']:.2f} "
                f"({row['elapsed_ms']:.1f} ms)"
            )

    return run_script_cli(
        _run,
        json_mode=bool(args.json),
        trace_id="blueprint-bench",
        prefix="[BlueprintBench-v1]",
        on_human_output=_print_human,
        unexpected_hint="Check --manifest / --output arguments and retry.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

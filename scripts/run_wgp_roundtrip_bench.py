#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""WGP-RoundTrip-Bench v1 fast & 24-slot replay runner (SYN-RFC-0078 PR-WG04/WG06)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from synapse.bench.wgp_roundtrip_bench import run_wgp_roundtrip_pilot_suite
from synapse.bench.wgp_roundtrip_catalog import run_wgp_roundtrip_24slot_replay
from synapse.cli.common import run_script_cli
from synapse.errors import ExitCode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run WGP-RoundTrip-Bench v1 24-slot manifest audit, fast 3-Gate suite, or 24-slot replay."
    )
    parser.add_argument("--mode", choices=["fast", "replay"], default="fast")
    parser.add_argument("--manifest", default=None, help="Path to manifest_v1.json")
    parser.add_argument(
        "--staged-dir",
        default=None,
        help="Optional directory with staged external Google Drive M_GT meshes (<dir>/<slot_id>/*.obj)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional directory for Markdown, HTML & JSON scorecard reports",
    )
    parser.add_argument("--json", action="store_true", default=False, help="Emit pure JSON stdout")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest) if args.manifest else None
    staged_dir = Path(args.staged_dir) if args.staged_dir else None
    out_dir = Path(args.output) if args.output else None

    def _run() -> tuple[dict[str, Any], int]:
        if args.mode == "replay":
            rep24 = run_wgp_roundtrip_24slot_replay(
                manifest_path=manifest_path, staged_dir=staged_dir, output_dir=out_dir
            )
            payload, all_passed = rep24.to_dict(), rep24.all_passed
        else:
            rep = run_wgp_roundtrip_pilot_suite(manifest_path=manifest_path, output_dir=out_dir)
            payload, all_passed = rep.to_dict(), rep.all_passed
        payload["status"] = "ok" if all_passed else "gate_failed"
        return payload, int(ExitCode.OK if all_passed else ExitCode.CIRCUIT_BREAKER)

    def _print_human(payload: dict[str, Any]) -> None:
        if args.mode == "replay":
            print(
                f"[WGP-RoundTrip-Bench replay] passed={payload['passed_count']}/{payload['slot_count']} "
                f"elapsed={payload['elapsed_ms']:.1f}ms"
            )
            return
        for row in payload["pilot_results"]:
            tag = "PASS" if row["passed"] else "FAIL"
            ga, gb, gc = row["gate_a"], row["gate_b"], row["gate_c"]
            print(
                f"[{tag}] {row['slot_id']}: GateA_F1={ga['f1_at_2mm']:.3f} "
                f"GateB_PartF1={gb['part_graph_f1']:.3f} "
                f"GateC_CD={gc['init_chamfer_mm']:.2f}->{gc['refined_chamfer_mm']:.2f}mm"
            )

    return run_script_cli(
        _run,
        json_mode=bool(args.json),
        trace_id="wgp-roundtrip-bench",
        prefix="[WGP-RoundTrip-Bench]",
        on_human_output=_print_human,
        unexpected_hint="Check --manifest / --staged-dir / --output arguments and retry.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""WGP-RoundTrip-Bench v1 3-Gate fast CPU runner & NEG-WG06 audit (SYN-RFC-0078 PR-WG04)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from synapse.bench.wgp_roundtrip_bench import run_wgp_roundtrip_pilot_suite
from synapse.errors import ExitCode, SynapseError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run WGP-RoundTrip-Bench v1 24-slot manifest audit & G1..G4 3-Gate closed-loop gate."
    )
    parser.add_argument("--mode", choices=["fast"], default="fast")
    parser.add_argument("--manifest", default=None, help="Path to manifest_v1.json")
    parser.add_argument(
        "--output", "-o", default=None, help="Optional directory for HTML & JSON scorecard reports"
    )
    parser.add_argument("--json", action="store_true", default=False, help="Emit pure JSON stdout")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest) if args.manifest else None
    out_dir = Path(args.output) if args.output else None

    try:
        report = run_wgp_roundtrip_pilot_suite(
            manifest_path=manifest_path,
            output_dir=out_dir,
        )
    except SynapseError as exc:
        if args.json:
            json.dump(exc.to_json_dict("wgp-roundtrip-bench"), sys.stdout, default=str)
            print()
        else:
            print(f"[WGP-RoundTrip-Bench] {exc}. {exc.agent_fix_hint}", file=sys.stderr)
        return int(exc.exit_code)

    payload = report.to_dict()
    payload["status"] = "ok" if report.all_passed else "gate_failed"
    if args.json:
        json.dump(payload, sys.stdout)
        print()
    else:
        for row in report.pilot_results:
            tag = "PASS" if row["passed"] else "FAIL"
            ga = row["gate_a"]
            gb = row["gate_b"]
            gc = row["gate_c"]
            print(
                f"[{tag}] {row['slot_id']}: GateA_F1={ga['f1_at_2mm']:.3f} "
                f"GateB_PartF1={gb['part_graph_f1']:.3f} "
                f"GateC_CD={gc['init_chamfer_mm']:.2f}->{gc['refined_chamfer_mm']:.2f}mm"
            )
    return int(ExitCode.OK if report.all_passed else ExitCode.CIRCUIT_BREAKER)


if __name__ == "__main__":
    raise SystemExit(main())

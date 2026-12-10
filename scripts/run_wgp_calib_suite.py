#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""WGP-Calib-v1 four-oracle standard model verification runner (PLAN-WGP-CALIB-V1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from synapse.bench.wgp_calib_models import export_standard_wgp_files
from synapse.bench.wgp_calib_verifier import run_wgp_calib_verification_suite
from synapse.errors import ExitCode, SynapseError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run WGP-Calib-v1 10-model four-oracle WGP->3D correctness verification."
    )
    parser.add_argument(
        "--aether-oracle",
        default=None,
        help="Optional path to compiled @aether//tools:wgp_profile_sweep_oracle C++20 binary",
    )
    parser.add_argument(
        "--require-aether-oracle",
        action="store_true",
        default=False,
        help="Fail closed if Oracle 2 C++20 binary is unavailable (no silent offline skip)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional output directory for .glb exports, JSON report, and zero-CDN HTML dashboard",
    )
    parser.add_argument(
        "--html",
        action="store_true",
        default=False,
        help="Generate zero-CDN engineering inspection HTML dashboard inside --output",
    )
    parser.add_argument(
        "--export-wgp-dir",
        default=None,
        help="Optional directory to materialize canonical WC01..WC10 .wgp DSL files",
    )
    parser.add_argument("--models", default="", help="Optional comma-separated subset of calib_ids")
    parser.add_argument("--json", action="store_true", default=False, help="Emit pure JSON stdout")
    args = parser.parse_args(argv)

    selected = [s.strip() for s in args.models.split(",") if s.strip()] or None
    oracle_bin = Path(args.aether_oracle) if args.aether_oracle else None
    out_dir = Path(args.output) if args.output else None

    try:
        if args.export_wgp_dir:
            export_standard_wgp_files(Path(args.export_wgp_dir))
        report = run_wgp_calib_verification_suite(
            aether_oracle_bin=oracle_bin,
            require_aether_oracle=bool(args.require_aether_oracle),
            output_dir=out_dir,
            render_html_report=bool(args.html),
            calib_ids=selected,
        )
    except SynapseError as exc:
        if args.json:
            json.dump(exc.to_json_dict("wgp-calib-v1"), sys.stdout, default=str)
            print()
        else:
            print(f"[WGP-Calib-v1] {exc}. {exc.agent_fix_hint}", file=sys.stderr)
        return int(exc.exit_code)
    except Exception as exc:
        code = (
            ExitCode.RESOURCE_MISSING
            if isinstance(exc, FileNotFoundError)
            else ExitCode.CONTRACT_ERROR
        )
        err = SynapseError(
            str(exc), code, "Check --aether-oracle / --output / --models arguments and retry."
        )
        if args.json:
            json.dump(err.to_json_dict("wgp-calib-v1"), sys.stdout, default=str)
            print()
        else:
            print(f"[WGP-Calib-v1] Unexpected error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return int(err.exit_code)

    payload = report.to_dict()
    payload["status"] = "ok" if report.all_passed else "gate_failed"
    if args.json:
        json.dump(payload, sys.stdout)
        print()
    else:
        for row in report.results:
            tag = "PASS" if row.passed else "FAIL"
            an = row.analytic_oracle
            print(
                f"[{tag}] {row.calib_id}: vol={an['total_signed_volume_m3']:.6e} "
                f"chi={an['total_euler_chi']} non_man={an['non_manifold_edges']} "
                f"glb={row.glb_oracle.get('validator')} fails={len(row.failures)}"
            )
            for msg in row.failures:
                print(f"       -> {msg}")
    return int(ExitCode.OK if report.all_passed else ExitCode.CIRCUIT_BREAKER)


if __name__ == "__main__":
    raise SystemExit(main())

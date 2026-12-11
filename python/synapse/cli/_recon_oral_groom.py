# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI subcommands ``synapse recon oral-groom {run,verify}`` (SYN-RFC-0082 PR-OG05)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from synapse.cli.common import (
    AssetNotFoundError,
    ContractValidationError,
    ExitCode,
    SynapseError,
    _run_with_json_mode,
)


def register_oral_groom_subparser(
    recon_sub: Any,
    parents: list[argparse.ArgumentParser],
) -> None:
    """Register ``synapse recon oral-groom {run,verify}`` subparsers."""
    og_parser = recon_sub.add_parser(
        "oral-groom",
        help="SYN-RFC-0082 FACS12 wrinkles, auricular thickness, oral cavity & 3D micro-groom",
        parents=parents,
    )
    og_sub = og_parser.add_subparsers(dest="oral_groom_cmd")

    run_p = og_sub.add_parser(
        "run",
        help="Run oral, auricular, FACS12/lip & 3D micro-groom reconstruction",
        parents=parents,
    )
    run_p.add_argument("--input", required=True, help="Path to input JSON manifest or PNG plate")
    run_p.add_argument("--mesh", required=True, help="Path to head/body mesh (.npz/.json)")
    run_p.add_argument(
        "--modes",
        default="facs12,auricular,oral,micro_groom",
        help="Comma-separated modes: facs12,auricular,oral,micro_groom",
    )
    run_p.add_argument("--out", "-o", required=True, help="Output bundle directory")
    run_p.add_argument("--commercial-only", action="store_true", default=True)
    run_p.add_argument("--allow-non-commercial", action="store_true", default=False)
    run_p.add_argument("--require-gpu", action="store_true", default=False)

    ver_p = og_sub.add_parser(
        "verify",
        help="Verify exported oral-groom bundle against NEG-OG01..08",
        parents=parents,
    )
    ver_p.add_argument("--bundle", required=True, help="Path to output bundle directory")


def _cmd_oral_groom_run(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.domains.oral_groom_pipeline import run_oral_groom_bundle

    modes = {m.strip() for m in str(args.modes).split(",") if m.strip()}
    valid_modes = {"facs12", "auricular", "oral", "micro_groom"}
    unknown = modes - valid_modes
    if not modes or unknown:
        raise ContractValidationError(
            f"Invalid --modes: {sorted(unknown) if unknown else 'empty'}.",
            agent_fix_hint="Choose comma-separated subset of facs12,auricular,oral,micro_groom.",
        )
    commercial_only = not bool(getattr(args, "allow_non_commercial", False))
    res = run_oral_groom_bundle(
        input_path=Path(str(args.input)),
        mesh_path=Path(str(args.mesh)),
        output_dir=Path(str(args.out)),
        modes=modes,
        commercial_only=commercial_only,
        require_gpu=bool(args.require_gpu),
    )
    if not res["passed"]:
        raise SynapseError(
            "Oral-groom bundle failed quality verification.",
            ExitCode.CIRCUIT_BREAKER,
            "Inspect oral_groom_bundle.json checks for failing NEG-OG gates.",
            details=res,
        )
    res["status"] = "ok"
    return res


def _cmd_oral_groom_verify(args: argparse.Namespace) -> dict[str, Any]:
    bundle_dir = Path(str(args.bundle))
    manifest_p = bundle_dir / "oral_groom_bundle.json" if bundle_dir.is_dir() else bundle_dir
    if not manifest_p.is_file():
        raise AssetNotFoundError(
            f"oral_groom_bundle.json not found: {manifest_p}",
            agent_fix_hint="Provide an output directory containing oral_groom_bundle.json via --bundle.",
        )
    data = json.loads(manifest_p.read_text(encoding="utf-8"))
    passed = bool(data.get("passed", False))
    if not passed:
        raise SynapseError(
            "Oral-groom bundle manifest reports failed verification.",
            ExitCode.CIRCUIT_BREAKER,
            "Re-run 'synapse recon oral-groom run' with valid inputs.",
            details=data,
        )
    data["status"] = "ok"
    return dict(data)


def dispatch_recon_oral_groom(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
) -> int:
    """Dispatch ``synapse recon oral-groom`` subcommands."""
    sub = getattr(parsed, "oral_groom_cmd", None)
    if sub == "run":
        return _run_with_json_mode(_cmd_oral_groom_run, parsed, json_mode, trace_ctx)
    if sub == "verify":
        return _run_with_json_mode(_cmd_oral_groom_verify, parsed, json_mode, trace_ctx)

    err = SynapseError(
        "Missing oral-groom subcommand (run|verify).",
        ExitCode.CONTRACT_ERROR,
        "Use 'synapse recon oral-groom run --help' or 'synapse recon oral-groom verify --help'.",
    )
    if json_mode:
        json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
        print()
    return int(err.exit_code)

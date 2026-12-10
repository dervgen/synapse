# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI subcommands ``synapse recon skin-detail {bake,verify}`` (SYN-RFC-0079 PR-SW05)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal, cast

from synapse.cli.common import (
    AssetNotFoundError,
    ContractValidationError,
    ExitCode,
    SynapseError,
    _run_with_json_mode,
)


def register_skin_detail_subparser(
    recon_sub: Any,
    parents: list[argparse.ArgumentParser],
) -> None:
    """Register ``synapse recon skin-detail {bake,verify}`` subparsers."""
    sd_parser = recon_sub.add_parser(
        "skin-detail",
        help="SYN-RFC-0079 dual-pose skin micro-wrinkle & joint crease baking/verification",
        parents=parents,
    )
    sd_sub = sd_parser.add_subparsers(dest="skin_detail_cmd")

    bake_p = sd_sub.add_parser(
        "bake",
        help="Bake dual-pose (neutral + flexed) macro skin plates into SkinWrinkleBankIR maps",
        parents=parents,
    )
    bake_p.add_argument("--neutral-plate", required=True, help="Path to neutral-pose macro PNG")
    bake_p.add_argument("--flexed-plate", required=True, help="Path to flexed-pose macro PNG")
    bake_p.add_argument("--output", "-o", required=True, help="Output directory for baked maps")
    bake_p.add_argument("--landmarks", default="", help="Optional 21-point landmarks JSON path")
    bake_p.add_argument("--domain", choices=["hand", "body"], default="hand")
    bake_p.add_argument("--side", choices=["l", "r"], default="l")
    bake_p.add_argument("--displacement-max-mm", type=float, default=1.6)
    bake_p.add_argument("--strict-native", action="store_true", default=False)

    verify_p = sd_sub.add_parser(
        "verify",
        help="Verify baked skin_wrinkle_bank.json against NEG-SW03/04/07",
        parents=parents,
    )
    verify_p.add_argument("--bank", required=True, help="Path to skin_wrinkle_bank.json")


def _cmd_skin_detail_bake(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.skin_detail.baker import SkinDetailBakeConfig, bake_dual_pose_from_files

    neu_path = Path(str(args.neutral_plate))
    flx_path = Path(str(args.flexed_plate))
    if not neu_path.is_file():
        raise AssetNotFoundError(
            f"Neutral skin plate not found: {neu_path}",
            agent_fix_hint="Provide an existing PNG path via --neutral-plate.",
        )
    if not flx_path.is_file():
        raise AssetNotFoundError(
            f"Flexed skin plate not found: {flx_path}",
            agent_fix_hint="Provide an existing PNG path via --flexed-plate.",
        )

    domain_val = cast(Literal["hand", "body"], str(args.domain))
    side_val = cast(Literal["l", "r"], str(args.side))
    lm_raw = str(getattr(args, "landmarks", "") or "").strip()
    try:
        res = bake_dual_pose_from_files(
            neutral_plate_path=neu_path,
            flexed_plate_path=flx_path,
            output_dir=Path(str(args.output)),
            config=SkinDetailBakeConfig(
                anatomical_domain=domain_val,
                side=side_val,
                displacement_max_mm=float(args.displacement_max_mm),
                strict_native=bool(args.strict_native),
            ),
            landmarks_json_path=Path(lm_raw) if lm_raw else None,
        )
    except ValueError as exc:
        raise ContractValidationError(
            str(exc),
            agent_fix_hint="Check --displacement-max-mm (hand<=2.0mm, body<=3.5mm) and matching plate sizes.",
        ) from exc

    summary = res.to_summary_dict()
    if not res.verification.passed:
        raise SynapseError(
            f"Skin detail verification failed: {'; '.join(res.verification.violations)}",
            ExitCode.CIRCUIT_BREAKER,
            "Ensure dual-pose plates have flat lighting (NEG-SW03) and distinct flex crease deltas (NEG-SW04).",
        )
    summary["status"] = "ok"
    return summary


def _cmd_skin_detail_verify(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.skin_detail.verifier import verify_skin_wrinkle_bank_file

    bank_path = Path(str(args.bank))
    if not bank_path.is_file():
        raise AssetNotFoundError(
            f"skin_wrinkle_bank.json not found: {bank_path}",
            agent_fix_hint="Provide an existing skin_wrinkle_bank.json via --bank.",
        )
    report = verify_skin_wrinkle_bank_file(bank_path)
    out = report.to_dict()
    if not report.passed:
        raise SynapseError(
            f"Skin wrinkle bank failed verification: {'; '.join(report.violations)}",
            ExitCode.CIRCUIT_BREAKER,
            "Re-bake with distinct flexed/neutral dual-pose plates and balanced flat lighting.",
        )
    out["status"] = "ok"
    return out


def dispatch_recon_skin_detail(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
) -> int:
    """Dispatch ``synapse recon skin-detail`` subcommands."""
    sub = getattr(parsed, "skin_detail_cmd", None)
    if sub == "bake":
        return _run_with_json_mode(_cmd_skin_detail_bake, parsed, json_mode, trace_ctx)
    if sub == "verify":
        return _run_with_json_mode(_cmd_skin_detail_verify, parsed, json_mode, trace_ctx)

    err = SynapseError(
        "Missing skin-detail subcommand (bake|verify).",
        ExitCode.CONTRACT_ERROR,
        "Use 'synapse recon skin-detail bake --help' or 'synapse recon skin-detail verify --help'.",
    )
    if json_mode:
        json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
        print()
    return int(err.exit_code)

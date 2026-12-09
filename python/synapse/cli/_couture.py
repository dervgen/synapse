"""RFC 0120 / SYN-RFC-0073 ``synapse couture-synth`` CLI subcommand."""

from __future__ import annotations

from typing import cast

from synapse.cli.common import (
    Any,
    ContractValidationError,
    Path,
    TraceContext,
    _run_with_json_mode,
    argparse,
)
from synapse.couture.synth import (
    COUTURE_CATEGORIES,
    CoutureSynthConfig,
    run_couture_synth,
)


def register_couture_synth_subparser(
    subparsers: Any,
    *,
    json_parent: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Register ``synapse couture-synth`` on the top-level CLI."""
    parser = subparsers.add_parser(
        "couture-synth",
        help="SYN-RFC-0073 / RFC 0120 part-aware haute couture hero asset synthesis",
        parents=[json_parent],
    )
    parser.add_argument(
        "--category",
        required=True,
        choices=list(COUTURE_CATEGORIES),
        help="Target couture hero asset category.",
    )
    parser.add_argument(
        "--ref",
        required=True,
        help="Reference image path or structured design prompt.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for manifest, microsurface report, and provenance.",
    )
    parser.add_argument("--asset-id", default="", help="Optional explicit asset identifier.")
    parser.add_argument(
        "--backend",
        default="trellis2_4b",
        choices=["trellis2_4b", "hunyuan3d_part"],
        help="3D part-aware generator backend.",
    )
    parser.add_argument(
        "--skip-delight",
        action="store_true",
        help="Skip DiffusionRenderer delighting (intentionally trips NEG-120-01 fail-closed gate).",
    )
    parser.add_argument(
        "--shoe-last-clearance-mm",
        type=float,
        default=1.8,
        help="Inner shoe-last clearance in millimeters (>= 1.5 mm).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic synthesis seed.")
    parser.add_argument(
        "--dry-run-contract",
        action="store_true",
        help="Explicit contract-only mode when GPU inference backend weights are absent.",
    )
    parser.add_argument(
        "--serving-url",
        default="",
        help="Optional dervgen_serving endpoint URL for real GPU inference.",
    )
    return cast(argparse.ArgumentParser, parser)


def _cmd_couture_synth(args: argparse.Namespace) -> dict[str, Any]:
    if not getattr(args, "category", None):
        raise ContractValidationError(
            "Missing required --category flag.",
            agent_fix_hint="Pass --category <apparel|footwear|jewelry> to synapse couture-synth.",
        )
    cfg = CoutureSynthConfig(
        category=str(args.category),
        ref=str(args.ref),
        out_dir=Path(str(args.out)),
        asset_id=str(getattr(args, "asset_id", "")),
        generator_backend=str(getattr(args, "backend", "trellis2_4b")),
        delight_enabled=not bool(getattr(args, "skip_delight", False)),
        shoe_last_clearance_mm=float(getattr(args, "shoe_last_clearance_mm", 1.8)),
        seed=int(getattr(args, "seed", 42)),
        dry_run_contract=bool(getattr(args, "dry_run_contract", False)),
        serving_url=str(getattr(args, "serving_url", "")),
    )
    result = run_couture_synth(cfg)
    return {
        "command": "couture-synth",
        "asset_id": result.asset_id,
        "category": result.category,
        "execution_mode": result.provenance.get("execution_mode", ""),
        "part_count": len(result.parts),
        "parts": result.parts,
        "manifest_path": result.manifest_path,
        "provenance_path": result.provenance_path,
        "microsurface_report": result.microsurface_report,
    }


def dispatch_couture_synth(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: TraceContext,
    parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse couture-synth`` through the unified JSON/error wrapper."""
    return _run_with_json_mode(
        _cmd_couture_synth,
        parsed,
        json_mode=json_mode,
        trace_ctx=trace_ctx,
    )

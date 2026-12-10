# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Blueprint-guided 3D modeling CLI subcommands (``synapse recon blueprint ...``, SYN-RFC-0077)."""

from __future__ import annotations

from typing import Any, cast

from synapse.cli.common import (
    ContractValidationError,
    ExitCode,
    Path,
    SynapseError,
    _run_with_json_mode,
    argparse,
    json,
    sys,
)


def register_blueprint_subparser(
    recon_sub: argparse._SubParsersAction,  # type: ignore[type-arg]
    parents: list[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    """Register ``synapse recon blueprint`` subcommand group."""
    bp_parser = recon_sub.add_parser(
        "blueprint",
        help="2D wireframe blueprint validation, 512-slice growth & multi-part assembly (SYN-RFC-0077)",
        parents=parents,
    )
    bp_sub = bp_parser.add_subparsers(dest="blueprint_command")

    bp_val = bp_sub.add_parser(
        "validate",
        help="Validate a wireframe_blueprint_pack.v1 or assembly_blueprint.v1 directory/manifest",
        parents=parents,
    )
    bp_val.add_argument(
        "pack_path",
        help="Path to part/assembly directory or manifest JSON file",
    )
    bp_val.add_argument(
        "--decontam-lock",
        default=None,
        help="Optional DecontamLock JSON path for 2D SimHash64 collision checks (NEG-BP03)",
    )
    bp_val.add_argument(
        "--max-view-drift",
        type=float,
        default=0.08,
        help="Maximum allowed orthographic cross-view height/width drift ratio (default: 0.08)",
    )
    bp_val.add_argument(
        "--max-slice-drift",
        type=float,
        default=0.10,
        help="Maximum allowed Contact Sheet cell envelope drift ratio (default: 0.10)",
    )
    bp_val.add_argument(
        "--enforce-resolution-tier",
        action="store_true",
        default=False,
        help="Enforce 2K/4K minimum pixel dimensions declared in manifest entries",
    )
    return cast(argparse.ArgumentParser, bp_parser)


def _cmd_blueprint_validate(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.blueprint.ingest import validate_blueprint_pack

    pack_path = Path(str(args.pack_path))
    lock_raw = getattr(args, "decontam_lock", None)
    lock_path = Path(str(lock_raw)) if lock_raw else None
    max_view_drift = float(getattr(args, "max_view_drift", 0.08))
    max_slice_drift = float(getattr(args, "max_slice_drift", 0.10))
    enforce_res = bool(getattr(args, "enforce_resolution_tier", False))

    if max_view_drift <= 0.0 or max_slice_drift <= 0.0:
        raise ContractValidationError(
            "Drift thresholds (--max-view-drift, --max-slice-drift) must be > 0.",
            agent_fix_hint="Use positive ratios such as --max-view-drift 0.08 --max-slice-drift 0.10.",
        )

    report = validate_blueprint_pack(
        pack_path,
        decontam_lock_path=lock_path,
        max_view_drift=max_view_drift,
        max_slice_drift=max_slice_drift,
        enforce_resolution_tier=enforce_res,
    )
    payload = report.to_dict()
    payload["status"] = "ok"
    return payload


def dispatch_recon_blueprint(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
) -> int:
    """Dispatch ``synapse recon blueprint <subcmd>``."""
    bp_cmd = getattr(parsed, "blueprint_command", None)
    if bp_cmd == "validate":
        return _run_with_json_mode(_cmd_blueprint_validate, parsed, json_mode, trace_ctx)

    err = SynapseError(
        "Missing blueprint sub-command (validate)",
        ExitCode.CONTRACT_ERROR,
        "Use 'synapse recon blueprint validate <pack_dir> --json'.",
    )
    if json_mode:
        json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
        print()
    else:
        print(f"[Synapse] {err}. {err.agent_fix_hint}", file=sys.stderr)
    return int(err.exit_code)


__all__ = [
    "dispatch_recon_blueprint",
    "register_blueprint_subparser",
]

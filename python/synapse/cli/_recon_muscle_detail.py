# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI subcommands ``synapse recon muscle-detail {fit,verify}`` (SYN-RFC-0081 PR-MR04)."""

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


def register_muscle_detail_subparser(
    recon_sub: Any,
    parents: list[argparse.ArgumentParser],
) -> None:
    """Register ``synapse recon muscle-detail {fit,verify}`` subparsers."""
    md_parser = recon_sub.add_parser(
        "muscle-detail",
        help="SYN-RFC-0081 inverse muscle, soft-tissue & subdermal detail reconstruction",
        parents=parents,
    )
    md_sub = md_parser.add_subparsers(dest="muscle_detail_cmd")

    fit_p = md_sub.add_parser(
        "fit",
        help="Invert MuscleFiberSpec, RBF PSD, soft-tissue compliance, and vein/sulcus maps",
        parents=parents,
    )
    fit_p.add_argument("--relaxed", required=True, help="Path to relaxed pose mesh (.npz/.json)")
    fit_p.add_argument("--flexed", required=True, help="Path to flexed pose mesh (.npz/.json)")
    fit_p.add_argument("--skeleton", default="", help="Optional skeleton JSON path")
    fit_p.add_argument("--out", "-o", required=True, help="Output directory for IR JSON & maps")
    fit_p.add_argument(
        "--body-profile",
        choices=["athletic", "average", "high_adipose"],
        default="average",
    )
    fit_p.add_argument("--character-id", default="character_01")
    fit_p.add_argument("--commercial-only", action="store_true", default=True)
    fit_p.add_argument("--allow-non-commercial", action="store_true", default=False)
    fit_p.add_argument("--require-gpu", action="store_true", default=False)

    ver_p = md_sub.add_parser(
        "verify",
        help="Verify exported muscle_tissue_ir.json & muscle_surface_detail.json (NEG-MR01..07)",
        parents=parents,
    )
    ver_p.add_argument("--ir", required=True, help="Path to muscle_tissue_ir.json")
    ver_p.add_argument("--surface-detail", required=True, help="Path to muscle_surface_detail.json")
    ver_p.add_argument("--commercial-only", action="store_true", default=True)


def _cmd_muscle_detail_fit(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.muscle_detail.muscle_ingest import load_pose_mesh_file
    from synapse.recon.muscle_detail.pipeline import (
        MuscleDetailReconConfig,
        run_muscle_detail_recon,
    )

    relaxed_obs = load_pose_mesh_file(str(args.relaxed), pose_label="relaxed", frame_index=0)
    flexed_obs = load_pose_mesh_file(str(args.flexed), pose_label="flexed", frame_index=1)
    skel_raw = str(getattr(args, "skeleton", "") or "").strip()
    if skel_raw and not Path(skel_raw).is_file():
        raise AssetNotFoundError(
            f"Skeleton JSON not found: {skel_raw}",
            agent_fix_hint="Provide a valid --skeleton JSON path or omit to use 65-bone default.",
        )

    commercial_only = not bool(getattr(args, "allow_non_commercial", False))
    body_profile = cast(
        Literal["athletic", "average", "high_adipose"],
        str(args.body_profile),
    )
    cfg = MuscleDetailReconConfig(
        character_id=str(args.character_id),
        body_profile=body_profile,
        commercial_only=commercial_only,
        require_gpu_backend=bool(args.require_gpu),
        gpu_backend_available=False,
        output_dir=Path(str(args.out)),
    )
    res = run_muscle_detail_recon(
        relaxed_obs=relaxed_obs,
        flexed_obs=flexed_obs,
        config=cfg,
    )
    summary = res.to_summary_dict()
    summary["status"] = "ok"
    return summary


def _cmd_muscle_detail_verify(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    from synapse.recon.muscle_detail.contracts import (
        MuscleSurfaceDetailSpec,
        MuscleTissueIRBundle,
    )
    from synapse.recon.muscle_detail.verifier import verify_muscle_recon_outputs

    ir_path = Path(str(args.ir))
    sd_path = Path(str(args.surface_detail))
    if not ir_path.is_file():
        raise AssetNotFoundError(
            f"muscle_tissue_ir.json not found: {ir_path}",
            agent_fix_hint="Provide an existing muscle_tissue_ir.json via --ir.",
        )
    if not sd_path.is_file():
        raise AssetNotFoundError(
            f"muscle_surface_detail.json not found: {sd_path}",
            agent_fix_hint="Provide an existing muscle_surface_detail.json via --surface-detail.",
        )

    try:
        ir_raw = json.loads(ir_path.read_text(encoding="utf-8"))
        sd_raw = json.loads(sd_path.read_text(encoding="utf-8"))
        bundle = MuscleTissueIRBundle.from_aether_wire_dict(ir_raw)
        sd_spec = MuscleSurfaceDetailSpec.from_aether_wire_dict(sd_raw)
    except Exception as exc:
        raise ContractValidationError(
            f"Invalid muscle detail IR JSON: {exc}",
            agent_fix_hint="Regenerate muscle_tissue_ir.json & muscle_surface_detail.json via 'synapse recon muscle-detail fit'.",
        ) from exc

    vein_npy = ir_path.parent / "vein_displacement_mm.npy"
    vein_arr = np.load(vein_npy) if vein_npy.is_file() else None
    report = verify_muscle_recon_outputs(
        bundle,
        surface_detail=sd_spec,
        vein_displacement_mm=vein_arr,
        require_non_degenerate=False,
        commercial_only=bool(args.commercial_only),
        raise_on_failure=True,
    )
    out = report.to_dict()
    out["status"] = "ok"
    return out


def dispatch_recon_muscle_detail(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
) -> int:
    """Dispatch ``synapse recon muscle-detail`` subcommands."""
    sub = getattr(parsed, "muscle_detail_cmd", None)
    if sub == "fit":
        return _run_with_json_mode(_cmd_muscle_detail_fit, parsed, json_mode, trace_ctx)
    if sub == "verify":
        return _run_with_json_mode(_cmd_muscle_detail_verify, parsed, json_mode, trace_ctx)

    err = SynapseError(
        "Missing muscle-detail subcommand (fit|verify).",
        ExitCode.CONTRACT_ERROR,
        "Use 'synapse recon muscle-detail fit --help' or 'synapse recon muscle-detail verify --help'.",
    )
    if json_mode:
        json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
        print()
    return int(err.exit_code)

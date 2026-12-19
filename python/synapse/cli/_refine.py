"""Refine subcommand handlers: anatomical."""

from __future__ import annotations

from typing import cast

from synapse.cli.common import (
    Any,
    ContractValidationError,
    ExitCode,
    Path,
    SynapseError,
    _run_with_json_mode,
    argparse,
    json,
    sys,
)


def _cmd_refine_anatomical(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run anatomical local refinement pipeline (RFC 0061) via shared job runner."""
    from synapse.video_legacy import assert_video_legacy_enabled

    assert_video_legacy_enabled("anatomical_refine")
    from synapse.refine.pipeline import run_anatomical_refine_job

    output_dir = Path(getattr(args, "output", "./output/refine"))
    shot_id = getattr(args, "shot_id", None)
    if shot_id is not None and (not isinstance(shot_id, str) or not shot_id.strip()):
        raise ContractValidationError(
            f"Invalid --shot-id value: {shot_id!r}. Must be a non-empty string.",
            agent_fix_hint="Provide a valid shot identifier, e.g. '--shot-id shot_001'.",
        )

    group_id = str(
        shot_id or getattr(args, "asset_id", None) or output_dir.name or "default_refine"
    )
    region_str: str = getattr(args, "regions", "HAND,FACE")
    region_names = [r.strip() for r in region_str.split(",") if r.strip()]
    fusion_name = str(getattr(args, "fusion_method", "LAPLACIAN_FREQUENCY"))

    res = run_anatomical_refine_job(
        video_path=getattr(args, "video", None),
        roi_path=getattr(args, "roi_meta", None),
        group_id=group_id,
        regions=region_names,
        fusion_method_name=fusion_name,
        output_dir=output_dir,
        hitl_intent="anatomical_refine_cli",
        video_missing_hint=(
            "Provide '--video <path>' pointing to a valid .npy file "
            "of shape (T, H, W, 3) float32 ACEScg."
        ),
        roi_missing_hint=(
            "Provide '--roi-meta <path>' pointing to a valid ROI metadata file (JSON or NPY)."
        ),
    )
    return {
        "session_payload": res["session_payload"],
        "output_dir": res["output_dir"],
        "diagnostics": res["diagnostics"],
    }


def register_refine_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register the ``refine`` subcommand tree."""
    parents = [json_parent] if json_parent is not None else []
    refine_parser = subparsers.add_parser(
        "refine",
        help="Anatomical local refinement commands (RFC 0061)",
        parents=parents,
    )
    refine_sub = refine_parser.add_subparsers(
        dest="refine_command",
    )

    refine_anatomical = refine_sub.add_parser(
        "anatomical",
        help="Run end-to-end anatomical refinement pipeline",
        parents=parents,
    )
    refine_anatomical.add_argument(
        "--video",
        default=None,
        help="Path to video frames .npy file (T, H, W, 3) float32 ACEScg",
    )
    refine_anatomical.add_argument(
        "--roi-meta",
        default=None,
        help="Path to ROI metadata JSON or .npy file",
    )
    refine_anatomical.add_argument(
        "--output",
        "-o",
        default="./output/refine",
        help="Output directory for refined frames and diagnostics",
    )
    refine_anatomical.add_argument(
        "--regions",
        default="HAND,FACE",
        help="Comma-separated anatomical regions (default: HAND,FACE)",
    )
    refine_anatomical.add_argument(
        "--fusion-method",
        default="LAPLACIAN_FREQUENCY",
        choices=[
            "LAPLACIAN_FREQUENCY",
            "CASCADE",
            "LATENT_TIMESTEP_SWITCH",
            "UNCERTAINTY_WEIGHTED",
            "POISSON_GRADIENT",
        ],
        help="Fusion strategy (default: LAPLACIAN_FREQUENCY)",
    )
    refine_anatomical.add_argument(
        "--shot-id",
        default=None,
        help=(
            "Shot identifier for HITL budget tracking.  Required for "
            "production use; omit only for quick local tests."
        ),
    )
    return cast(argparse.ArgumentParser, refine_parser)


def dispatch_refine(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
    refine_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse refine <sub-command>``."""
    refine_cmd = getattr(parsed, "refine_command", None)
    if refine_cmd == "anatomical":
        return _run_with_json_mode(
            _cmd_refine_anatomical,
            parsed,
            json_mode,
            trace_ctx,
        )
    else:
        if json_mode:
            err = SynapseError(
                "Missing refine sub-command (anatomical)",
                ExitCode.CONTRACT_ERROR,
                "Use 'synapse refine anatomical --help'.",
            )
            json.dump(
                err.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
            return int(err.exit_code)
        refine_parser.print_help()
        return int(ExitCode.CONTRACT_ERROR)

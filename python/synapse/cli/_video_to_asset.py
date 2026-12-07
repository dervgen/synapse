"""RFC 0116 ``synapse video-to-asset`` CLI subcommand (probe / plan / run)."""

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
from synapse.orchestration.provider_router import ProviderRouter
from synapse.recon.donor_probe_router import (
    DonorCandidate,
    MorphDistortionReport,
    extract_8view_clay_probe,
    route_donor_initialization,
)

STAGE2_TIMEOUT_LIMIT_S: float = 900.0  # 15 min circuit breaker (ExitCode 40)


def _parse_models(raw: str) -> list[str]:
    models = [m.strip() for m in raw.split(",") if m.strip()]
    if not models:
        raise ContractValidationError(
            "Model list '--models' must contain at least one model ID.",
            agent_fix_hint="Pass e.g. '--models gemini-4-hydrogen,wan4_open,trellis2'.",
        )
    return models


def _cmd_v2a_plan(args: argparse.Namespace) -> dict[str, Any]:
    router = ProviderRouter()
    models = _parse_models(str(getattr(args, "models", "gemini-4-hydrogen,wan4_open,trellis2")))
    commercial_only = bool(getattr(args, "commercial_only", True))
    decisions, commercial_and = router.plan_pipeline(models, commercial_only=commercial_only)
    return {
        "command": "video-to-asset.plan",
        "commercial_only": commercial_only,
        "commercial_allowed": commercial_and,
        "routes": [
            {
                "model_id": d.model_id,
                "execution_plane": d.execution_plane,
                "gpu_slots_allocated": d.gpu_slots_allocated,
                "min_vram_gb": d.min_vram_gb,
                "commercial_allowed": d.commercial_allowed,
                "license_id": d.license_id,
                "endpoint_hint": d.endpoint_hint,
            }
            for d in decisions
        ],
    }


def _cmd_v2a_probe(args: argparse.Namespace) -> dict[str, Any]:
    asset_sig = str(getattr(args, "asset_id", "probe_asset"))
    models = _parse_models(str(getattr(args, "models", "wan4_open,trellis2")))
    commercial_only = bool(getattr(args, "commercial_only", True))
    similarity = float(getattr(args, "similarity", 0.0))
    donor_id = str(getattr(args, "donor_id", "donor_hero_001"))
    donor_license = str(getattr(args, "donor_license", "CC0-1.0"))
    max_jacobian = float(getattr(args, "max_jacobian", 1.5))

    probe_vec = extract_8view_clay_probe(asset_signature=asset_sig, backend="cpu_deterministic")
    candidates: list[DonorCandidate] = []
    if similarity > 0.0:
        candidates.append(
            DonorCandidate(
                donor_id=donor_id,
                category="hero_asset",
                cosine_similarity=similarity,
                license_id=donor_license,
            )
        )
    distortion = MorphDistortionReport(
        max_jacobian_ratio=max_jacobian,
        inverted_face_count=0,
        loop_guard_passed=True,
    )
    decision = route_donor_initialization(
        candidates,
        pipeline_model_ids=models,
        commercial_only=commercial_only,
        distortion_report=distortion,
        probe_embedding=probe_vec,
    )
    return {
        "command": "video-to-asset.probe",
        "probe_dim": int(probe_vec.shape[0]),
        "probe_l2_norm": round(float((probe_vec @ probe_vec) ** 0.5), 6),
        "route": decision.route,
        "selected_donor_id": decision.selected_donor_id,
        "cosine_similarity": decision.cosine_similarity,
        "commercial_allowed": decision.commercial_allowed,
        "fallback_reason": decision.fallback_reason,
    }


def _cmd_v2a_run(args: argparse.Namespace) -> dict[str, Any]:
    input_path = getattr(args, "input", None)
    if not input_path:
        raise SynapseError(
            "Missing required '--input' video or multi-view frame directory.",
            ExitCode.RESOURCE_MISSING,
            agent_fix_hint="Pass '--input <path>' pointing to an existing video file or frame directory.",
        )
    src = Path(str(input_path))
    if not src.exists():
        raise SynapseError(
            f"Input source not found: {src}",
            ExitCode.RESOURCE_MISSING,
            agent_fix_hint="Verify the input path exists on disk or mount CAS before retrying.",
        )

    stage2_elapsed = float(getattr(args, "stage2_elapsed_s", 0.0))
    if stage2_elapsed > STAGE2_TIMEOUT_LIMIT_S:
        raise SynapseError(
            f"Stage 2 iterative sculpt exceeded 15 min circuit breaker ({stage2_elapsed:.1f}s > {STAGE2_TIMEOUT_LIMIT_S:.0f}s).",
            ExitCode.CIRCUIT_BREAKER,
            agent_fix_hint="Preserve ckpt_s1 and best-round checkpoint; resume with reduced sculpt iterations or escalate to HITL.",
            details={"stage2_elapsed_s": stage2_elapsed, "checkpoint_preserved": True},
        )

    if bool(getattr(args, "require_live_gpu", False)):
        raise SynapseError(
            "Foundary GPU inference backend unreachable in offline CLI mode.",
            ExitCode.BACKEND_UNAVAILABLE,
            agent_fix_hint="Start Foundary serving worker or run without '--require-live-gpu' for dry-run validation.",
        )

    if str(getattr(args, "stage", "all")) == "experimental_neural_relight":
        raise SynapseError(
            "Requested experimental stage 'experimental_neural_relight' is not yet implemented.",
            ExitCode.NOT_IMPLEMENTED,
            agent_fix_hint="Use '--stage all' or standard RFC 0116 stages 1..4.",
        )

    plan_res = _cmd_v2a_plan(args)
    probe_res = _cmd_v2a_probe(args)
    return {
        "command": "video-to-asset.run",
        "input": str(src),
        "plan": plan_res,
        "probe": probe_res,
        "commercial_allowed": bool(
            plan_res["commercial_allowed"] and probe_res["commercial_allowed"]
        ),
    }


def register_video_to_asset_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register the ``video-to-asset`` subcommand tree (RFC 0116)."""
    parents = [json_parent] if json_parent is not None else []
    v2a_parser = subparsers.add_parser(
        "video-to-asset",
        help="RFC 0116 Video-to-Cinema-Asset routing, donor probe, and orchestration CLI",
        parents=parents,
    )
    v2a_sub = v2a_parser.add_subparsers(dest="video_to_asset_command")

    for name, help_text in (
        ("plan", "Plan cloud HTTP vs Foundary GPU routing and commercial compliance"),
        ("probe", "Compute 8-view clay 768-dim probe and 3-way ARAP initialization route"),
        ("run", "Validate and orchestrate RFC 0116 video-to-asset pipeline stages"),
    ):
        sub = v2a_sub.add_parser(name, help=help_text, parents=parents)
        sub.add_argument(
            "--models",
            default="wan4_open,trellis2"
            if name == "probe"
            else "gemini-4-hydrogen,wan4_open,trellis2",
            help="Comma-separated model/provider IDs",
        )
        sub.add_argument(
            "--commercial-only",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Enforce strict commercial SPDX & model compliance (default: true)",
        )
        if name in ("probe", "run"):
            sub.add_argument("--asset-id", default="probe_asset", help="Asset signature ID")
            sub.add_argument(
                "--similarity", type=float, default=0.0, help="Top donor cosine similarity"
            )
            sub.add_argument(
                "--donor-id", default="donor_hero_001", help="Matched donor template ID"
            )
            sub.add_argument(
                "--donor-license", default="CC0-1.0", help="Matched donor SPDX license"
            )
            sub.add_argument(
                "--max-jacobian", type=float, default=1.5, help="ARAP max Jacobian ratio"
            )
        if name == "run":
            sub.add_argument(
                "--input", default=None, help="Input video file or multi-view directory"
            )
            sub.add_argument("--stage", default="all", help="Pipeline stage selector")
            sub.add_argument(
                "--stage2-elapsed-s", type=float, default=0.0, help="Elapsed Stage 2 seconds"
            )
            sub.add_argument(
                "--require-live-gpu",
                action="store_true",
                default=False,
                help="Require live Foundary GPU backend (returns ExitCode 30 when unavailable)",
            )

    return cast(argparse.ArgumentParser, v2a_parser)


def dispatch_video_to_asset(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
    v2a_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse video-to-asset <plan|probe|run>``."""
    sub_cmd = getattr(parsed, "video_to_asset_command", None)
    if sub_cmd == "plan":
        return _run_with_json_mode(_cmd_v2a_plan, parsed, json_mode, trace_ctx)
    if sub_cmd == "probe":
        return _run_with_json_mode(_cmd_v2a_probe, parsed, json_mode, trace_ctx)
    if sub_cmd == "run":
        return _run_with_json_mode(_cmd_v2a_run, parsed, json_mode, trace_ctx)

    if json_mode:
        err = SynapseError(
            "Missing video-to-asset sub-command (plan, probe, run)",
            ExitCode.CONTRACT_ERROR,
            "Use 'synapse video-to-asset --help'.",
        )
        json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
        print()
        return int(err.exit_code)
    v2a_parser.print_help()
    return int(ExitCode.CONTRACT_ERROR)

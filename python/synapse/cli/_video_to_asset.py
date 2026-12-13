"""RFC 0116 ``synapse video-to-asset`` CLI subcommand (probe / plan / run).

Thin CLI argument parser and JSON envelope wrapper delegating all execution to
:mod:`synapse.pipeline.video_to_asset`.
"""

from __future__ import annotations

from typing import cast

from synapse.cli.common import (
    Any,
    ContractValidationError,
    ExitCode,
    SynapseError,
    _run_with_json_mode,
    argparse,
    json,
    sys,
)
from synapse.pipeline.video_to_asset import (
    _VALID_STAGES as _VALID_STAGES,
)
from synapse.pipeline.video_to_asset import (
    STAGE2_TIMEOUT_LIMIT_S as STAGE2_TIMEOUT_LIMIT_S,
)
from synapse.pipeline.video_to_asset import (
    _check_service_health as _check_service_health,
)
from synapse.pipeline.video_to_asset import (
    _compute_input_sha256 as _compute_input_sha256,
)
from synapse.pipeline.video_to_asset import (
    _http_json_request as _http_json_request,
)
from synapse.pipeline.video_to_asset import (
    _parse_models as _parse_models,
)
from synapse.pipeline.video_to_asset import (
    _stage1_foundary_and_vault as _stage1_foundary_and_vault,
)
from synapse.pipeline.video_to_asset import (
    _stage2_and_3_sculpt_bake as _stage2_and_3_sculpt_bake,
)
from synapse.pipeline.video_to_asset import (
    _stage4_render_farm_submit as _stage4_render_farm_submit,
)
from synapse.pipeline.video_to_asset import (
    _write_json_artifact as _write_json_artifact,
)
from synapse.pipeline.video_to_asset import (
    decode_keyframes_for_probe as decode_keyframes_for_probe,
)
from synapse.pipeline.video_to_asset import (
    plan_video_to_asset,
    probe_video_to_asset,
    run_video_to_asset,
)
from synapse.recon.donor_probe_router import ProbeBackend


def _parse_cloud_endpoints(raw_items: list[str] | None) -> dict[str, str]:
    """Parse repeatable ``--cloud-endpoint model_id=url`` flags into a dict."""
    endpoints: dict[str, str] = {}
    for item in raw_items or []:
        text = str(item).strip()
        if not text:
            continue
        if "=" not in text:
            raise ContractValidationError(
                f"Invalid --cloud-endpoint value {text!r}; expected 'MODEL_ID=URL'.",
                agent_fix_hint="Pass e.g. '--cloud-endpoint gemini-4-hydrogen=https://proxy.example/v1'.",
            )
        key, val = text.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key or not val:
            raise ContractValidationError(
                f"Invalid --cloud-endpoint value {text!r}; both model ID and URL must be non-empty.",
                agent_fix_hint="Pass e.g. '--cloud-endpoint gemini-4-hydrogen=https://proxy.example/v1'.",
            )
        endpoints[key] = val
    return endpoints


def _cmd_v2a_plan(args: argparse.Namespace) -> dict[str, Any]:
    return plan_video_to_asset(
        models=str(getattr(args, "models", "gemini-4-hydrogen,wan4_open,trellis2")),
        commercial_only=bool(getattr(args, "commercial_only", True)),
    )


def _cmd_v2a_probe(args: argparse.Namespace) -> dict[str, Any]:
    return probe_video_to_asset(
        input_path=getattr(args, "input", None),
        asset_id=str(getattr(args, "asset_id", "probe_asset")),
        category=str(getattr(args, "category", "hero_asset")),
        models=str(getattr(args, "models", "wan4_open,trellis2")),
        commercial_only=bool(getattr(args, "commercial_only", True)),
        similarity=float(getattr(args, "similarity", 0.0)),
        donor_id=str(getattr(args, "donor_id", "donor_hero_001")),
        donor_license=str(getattr(args, "donor_license", "CC0-1.0")),
        max_jacobian=float(getattr(args, "max_jacobian", 1.5)),
        probe_backend=cast(ProbeBackend, str(getattr(args, "probe_backend", "cpu_deterministic"))),
        dinov2_weights=getattr(args, "dinov2_weights", None),
    )


def _cmd_v2a_run(args: argparse.Namespace) -> dict[str, Any]:
    cloud_endpoints = _parse_cloud_endpoints(getattr(args, "cloud_endpoint", None))
    return run_video_to_asset(
        input_path=getattr(args, "input", None),
        stage=str(getattr(args, "stage", "all")),
        models=str(getattr(args, "models", "gemini-4-hydrogen,wan4_open,trellis2")),
        commercial_only=bool(getattr(args, "commercial_only", True)),
        asset_id=str(getattr(args, "asset_id", "probe_asset")),
        category=str(getattr(args, "category", "hero_asset")),
        probe_backend=cast(ProbeBackend, str(getattr(args, "probe_backend", "cpu_deterministic"))),
        dinov2_weights=getattr(args, "dinov2_weights", None),
        require_live_gpu=bool(getattr(args, "require_live_gpu", False)),
        http_timeout_s=float(getattr(args, "http_timeout_s", 30.0)),
        stage2_elapsed_s=float(getattr(args, "stage2_elapsed_s", 0.0)),
        stage2_timeout_s=float(getattr(args, "stage2_timeout_s", STAGE2_TIMEOUT_LIMIT_S)),
        foundary_url=str(getattr(args, "foundary_url", "") or ""),
        asset_vault_url=str(getattr(args, "asset_vault_url", "") or ""),
        forgekit_gateway_url=str(getattr(args, "forgekit_gateway_url", "") or ""),
        render_farm_url=str(getattr(args, "render_farm_url", "") or ""),
        aether_geo_worker_bin=str(getattr(args, "aether_geo_worker_bin", "") or ""),
        cloud_endpoints=cloud_endpoints or None,
        output_dir=getattr(args, "output_dir", None),
        similarity=float(getattr(args, "similarity", 0.0)),
        donor_id=str(getattr(args, "donor_id", "donor_hero_001")),
        donor_license=str(getattr(args, "donor_license", "CC0-1.0")),
        max_jacobian=float(getattr(args, "max_jacobian", 1.5)),
        allow_partial_skip=bool(getattr(args, "allow_partial_skip", False)),
        dry_run_plan=bool(getattr(args, "dry_run_plan", False)),
        prompt=str(getattr(args, "prompt", "") or ""),
    )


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
            sub.add_argument(
                "--input",
                default=None,
                help="Input image, video file, numpy array, or multi-view directory",
            )
            sub.add_argument("--asset-id", default="probe_asset", help="Asset signature ID")
            sub.add_argument("--category", default="hero_asset", help="Donor template category")
            sub.add_argument(
                "--probe-backend",
                choices=["cpu_deterministic", "deterministic_hash", "dinov2_torch"],
                default="cpu_deterministic",
                help="8-view clay probe backend ('dinov2_torch' requires materialized ViT-B/14 weights)",
            )
            sub.add_argument(
                "--dinov2-weights",
                default=None,
                help="Explicit local path to DINOv2 ViT-B/14 weights (.pt/.pth/.safetensors or HF dir)",
            )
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
            sub.add_argument("--stage", default="all", help="Pipeline stage selector")
            sub.add_argument(
                "--stage2-elapsed-s", type=float, default=0.0, help="Elapsed Stage 2 seconds"
            )
            sub.add_argument(
                "--stage2-timeout-s",
                type=float,
                default=STAGE2_TIMEOUT_LIMIT_S,
                help="Stage 2 circuit breaker timeout in seconds (capped at 900s = 15 min)",
            )
            sub.add_argument(
                "--http-timeout-s",
                type=float,
                default=30.0,
                help="Per-request HTTP timeout for live service handshakes",
            )
            sub.add_argument(
                "--foundary-url",
                default="",
                help="Foundary / dervgen_serving HTTP endpoint URL (or set FOUNDARY_URL)",
            )
            sub.add_argument(
                "--asset-vault-url",
                default="",
                help="[DEPRECATED v9.0 / NEG-239-10] Forbidden direct asset-vault HTTP URL; use JobBundle presigned URLs.",
            )
            sub.add_argument(
                "--forgekit-gateway-url",
                default="",
                help="forgekit-gateway (:8086) HTTP endpoint URL for ARAP/sculpt/bake (or set FORGEKIT_GATEWAY_URL)",
            )
            sub.add_argument(
                "--render-farm-url",
                default="",
                help="[DEPRECATED v9.0 / NEG-239-10] Forbidden direct render-farm HTTP URL; submit via render-farm Go scheduler.",
            )
            sub.add_argument(
                "--aether-geo-worker-bin",
                default="",
                help="Optional path to aether_geo_worker binary for Stage 2/3 when gateway is not set",
            )
            sub.add_argument(
                "--cloud-endpoint",
                action="append",
                default=[],
                help="Repeatable cloud HTTP override in 'MODEL_ID=URL' form (e.g. gemini-4-hydrogen=https://...)",
            )
            sub.add_argument(
                "--prompt",
                default="",
                help="Optional guidance prompt forwarded to cloud_http and Foundary GPU models",
            )
            sub.add_argument(
                "--output-dir",
                default=None,
                help="Optional directory to write structured JSON stage artifacts and ckpt_s1.json",
            )
            sub.add_argument(
                "--require-live-gpu",
                action="store_true",
                default=False,
                help="Require live Foundary GPU backend (returns ExitCode 30 when unreachable or weights missing)",
            )
            sub.add_argument(
                "--allow-partial-skip",
                action="store_true",
                default=False,
                help="Explicitly allow skipping unconfigured cloud_http/gateway/render-farm endpoints",
            )
            sub.add_argument(
                "--dry-run-plan",
                action="store_true",
                default=False,
                help="Plan and validate routes/probe offline without invoking remote HTTP services",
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

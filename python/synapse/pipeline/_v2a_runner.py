"""RFC 0116 Video-to-Cinema-Asset 4-stage execution engine.

Decoupled from ``synapse.cli._video_to_asset`` into Tier-4 ``synapse.pipeline``
so ``JobBundleWorker`` stage adapters (``synapse.pipeline.stages.workflow``) and
CLI entrypoints share a single authoritative execution core with zero
``cli <-> pipeline`` import cycles.

Key invariants (PLAN-M88 PR-M88-06):
- ``cloud_http`` routes (e.g. ``gemini-4-hydrogen``, ``deepseek-cloud``) are
  executed over SSRF-safe HTTP (``synapse.bridge.http_security.safe_urlopen``)
  using ``cloud_endpoints`` or ``DERVGEN_*_ENDPOINT`` environment variables,
  failing closed with ``BackendUnavailableError`` (ExitCode 30) in live runs
  unless ``allow_partial_skip=True`` or ``dry_run_plan=True``.
- ``dinov2_torch`` probe decoding loads **real keyframes** from input images,
  directories, numpy arrays, or videos — never synthetic RNG noise.
- Stage 1 Foundary POST payloads align with ``dervgen_serving`` schemas
  (``/v1/dinov2_embed``, ``/v1/wan4_open``, ``/v1/trellis2*``).
- Stage 2 (sculpt) and Stage 3 (bake) execute independently when selected via
  ``--stage stage2`` vs ``--stage stage3``, pass ``--input <src>`` to
  ``aether_geo_worker``, and fail closed (ExitCode 30) when gateway/render-farm
  endpoints are unconfigured in live mode.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from synapse.errors import (
    AssetNotFoundError,
    CircuitBreakerError,
    NotImplementedStageError,
)
from synapse.pipeline._v2a_ingest import (
    RenderFarmConnector,
    _stage1_foundary_and_vault,
)
from synapse.pipeline._v2a_reconstruct import (
    _stage2_and_3_sculpt_bake,
    _stage4_render_farm_submit,
)
from synapse.pipeline._v2a_schemas import (
    _VALID_STAGES,
    STAGE2_TIMEOUT_LIMIT_S,
    DonorVaultConnector,
    _compute_input_sha256,
    _parse_models,
    _write_json_artifact,
    plan_video_to_asset,
    probe_video_to_asset,
)
from synapse.recon.donor_probe_router import (
    ProbeBackend,
)

logger = logging.getLogger(__name__)


def run_video_to_asset(
    *,
    input_path: str | Path | None,
    stage: str = "all",
    models: str | Sequence[str] = "gemini-4-hydrogen,wan4_open,trellis2",
    commercial_only: bool = True,
    asset_id: str = "probe_asset",
    category: str = "hero_asset",
    probe_backend: ProbeBackend = "cpu_deterministic",
    dinov2_weights: str | Path | None = None,
    require_live_gpu: bool = False,
    http_timeout_s: float = 30.0,
    stage2_elapsed_s: float = 0.0,
    stage2_timeout_s: float = STAGE2_TIMEOUT_LIMIT_S,
    foundary_url: str = "",
    asset_vault_url: str = "",
    forgekit_gateway_url: str = "",
    render_farm_url: str = "",
    aether_geo_worker_bin: str = "",
    cloud_endpoints: Mapping[str, str] | None = None,
    output_dir: str | Path | None = None,
    similarity: float = 0.0,
    donor_id: str = "donor_hero_001",
    donor_license: str = "CC0-1.0",
    max_jacobian: float = 1.5,
    allow_partial_skip: bool = False,
    dry_run_plan: bool = False,
    prompt: str = "",
    donor_vault_connector: DonorVaultConnector | None = None,
    render_farm_connector: RenderFarmConnector | None = None,
    allow_cross_service_orchestration: bool = True,
) -> dict[str, Any]:
    """Orchestrate the RFC 0116 4-stage video-to-asset pipeline.

    Multi-service DAG orchestration is owned by Go ``render-farm``; when
    ``SYNAPSE_DISABLE_VIDEO_LEGACY=1`` or ``allow_cross_service_orchestration=False``
    is set for a live ``stage="all"`` invocation, this function fails closed with
    ``NotImplementedStageError`` (ExitCode 50).
    """
    if not input_path:
        raise AssetNotFoundError(
            "Missing required '--input' video or multi-view frame directory.",
            agent_fix_hint="Pass '--input <path>' pointing to an existing video file or frame directory.",
        )
    src = Path(str(input_path))
    if not src.exists():
        raise AssetNotFoundError(
            f"Input source not found: {src}",
            agent_fix_hint="Verify the input path exists on disk or mount CAS before retrying.",
        )

    stage_sel = str(stage).strip().lower()
    if stage_sel not in _VALID_STAGES:
        raise NotImplementedStageError(
            f"Requested stage {stage_sel!r} is not implemented.",
            agent_fix_hint="Use '--stage all' or standard RFC 0116 stages stage1..stage4.",
        )

    if not dry_run_plan and stage_sel == "all":
        from synapse.video_legacy import is_video_legacy_enabled

        if not allow_cross_service_orchestration or not is_video_legacy_enabled():
            raise NotImplementedStageError(
                "Multi-service video-to-asset DAG orchestration is owned by Go render-farm "
                "and is disabled here (exit_code=50).",
                agent_fix_hint=(
                    "Submit multi-service DAG workflows via Go render-farm, pass "
                    "dry_run_plan=True for local route planning, or invoke a single stage."
                ),
                details={"orchestration_owner": "render-farm", "stage": stage_sel},
            )
        if any(
            str(u).strip()
            for u in (
                foundary_url,
                asset_vault_url,
                forgekit_gateway_url,
                render_farm_url,
            )
        ):
            logger.warning(
                "Cross-service live DAG orchestration in run_video_to_asset(stage='all') is "
                "owned by Go render-farm; prefer submitting multi-service DAGs via render-farm."
            )

    effective_s2_limit = min(float(stage2_timeout_s), STAGE2_TIMEOUT_LIMIT_S)
    if float(stage2_elapsed_s) > effective_s2_limit:
        raise CircuitBreakerError(
            f"Stage 2 iterative sculpt exceeded 15 min circuit breaker "
            f"({float(stage2_elapsed_s):.1f}s > {effective_s2_limit:.0f}s).",
            agent_fix_hint=(
                "Preserve ckpt_s1 and best-round checkpoint; resume with reduced sculpt "
                "iterations or escalate to HITL."
            ),
            details={"stage2_elapsed_s": float(stage2_elapsed_s), "checkpoint_preserved": True},
        )

    parsed_models = _parse_models(models)
    resolved_foundary = (
        foundary_url.strip()
        or os.environ.get("FOUNDARY_URL", "").strip()
        or os.environ.get("DERVGEN_SERVING_URL", "").strip()
    )
    resolved_vault = asset_vault_url.strip() or os.environ.get("ASSET_VAULT_URL", "").strip()
    resolved_gw = forgekit_gateway_url.strip() or os.environ.get("FORGEKIT_GATEWAY_URL", "").strip()
    resolved_farm = render_farm_url.strip() or os.environ.get("RENDER_FARM_URL", "").strip()
    resolved_worker = (
        aether_geo_worker_bin.strip() or os.environ.get("AETHER_GEO_WORKER_BIN", "").strip()
    )

    out_dir_path = Path(str(output_dir)) if output_dir else None
    input_sha256 = _compute_input_sha256(src)
    plan_res = plan_video_to_asset(models=parsed_models, commercial_only=commercial_only)

    artifacts: dict[str, str] = {}
    run_s1 = stage_sel in ("all", "stage1", "1")
    ckpt_s1_path: str | None = None

    if run_s1:
        probe_res, stage1_artifact = _stage1_foundary_and_vault(
            src=src,
            input_sha256=input_sha256,
            asset_id=asset_id,
            category=category,
            models=parsed_models,
            plan_res=plan_res,
            commercial_only=commercial_only,
            probe_backend=probe_backend,
            dinov2_weights=dinov2_weights,
            foundary_url=resolved_foundary,
            asset_vault_url=resolved_vault,
            require_live_gpu=require_live_gpu,
            http_timeout_s=http_timeout_s,
            similarity_fallback=similarity,
            donor_id_fallback=donor_id,
            donor_license_fallback=donor_license,
            max_jacobian=max_jacobian,
            cloud_endpoints=cloud_endpoints,
            allow_partial_skip=allow_partial_skip,
            dry_run_plan=dry_run_plan,
            prompt=prompt,
            donor_vault_connector=donor_vault_connector,
        )
        s1_path = _write_json_artifact(out_dir_path, "stage1_probe_route.json", stage1_artifact)
        ckpt_s1_path = _write_json_artifact(
            out_dir_path,
            "ckpt_s1.json",
            {
                "checkpoint": "ckpt_s1",
                "asset_id": asset_id,
                "input_sha256": input_sha256,
                "route": probe_res["route"],
                "selected_donor_id": probe_res["selected_donor_id"],
                "foundary_outputs": stage1_artifact.get("foundary_outputs", {}),
                "commercial_allowed": bool(
                    plan_res["commercial_allowed"] and probe_res["commercial_allowed"]
                ),
            },
        )
        if s1_path:
            artifacts["stage1"] = s1_path
        if ckpt_s1_path:
            artifacts["ckpt_s1"] = ckpt_s1_path
    else:
        # Stage 2/3/4 selected: reuse saved Stage 1 checkpoint if present instead of re-running Stage 1
        saved_s1_path = out_dir_path / "stage1_probe_route.json" if out_dir_path else None
        saved_ckpt_path = out_dir_path / "ckpt_s1.json" if out_dir_path else None
        if saved_s1_path is not None and saved_s1_path.is_file():
            loaded_s1 = json.loads(saved_s1_path.read_text(encoding="utf-8"))
            probe_res = dict(loaded_s1.get("probe") or {})
            stage1_artifact = {
                **loaded_s1,
                "status": "reused_from_checkpoint",
            }
            artifacts["stage1"] = str(saved_s1_path)
            if saved_ckpt_path is not None and saved_ckpt_path.is_file():
                ckpt_s1_path = str(saved_ckpt_path)
                artifacts["ckpt_s1"] = ckpt_s1_path
        elif saved_ckpt_path is not None and saved_ckpt_path.is_file():
            loaded_ckpt = json.loads(saved_ckpt_path.read_text(encoding="utf-8"))
            probe_res = {
                "command": "video-to-asset.probe",
                "route": loaded_ckpt.get("route", "from_scratch_3d"),
                "selected_donor_id": loaded_ckpt.get("selected_donor_id"),
                "commercial_allowed": bool(loaded_ckpt.get("commercial_allowed", True)),
            }
            stage1_artifact = {
                "stage": "stage1_recon_probe_donor_fit",
                "status": "reused_from_checkpoint",
                "foundary_outputs": dict(loaded_ckpt.get("foundary_outputs") or {}),
                "probe": probe_res,
            }
            ckpt_s1_path = str(saved_ckpt_path)
            artifacts["ckpt_s1"] = ckpt_s1_path
        else:
            probe_res = probe_video_to_asset(
                asset_id=asset_id,
                category=category,
                similarity=similarity,
                donor_id=donor_id,
                donor_license=donor_license,
                models=parsed_models,
                commercial_only=commercial_only,
                max_jacobian=max_jacobian,
                probe_backend=probe_backend,
                input_path=src,
                dinov2_weights=dinov2_weights,
            )
            stage1_artifact = {
                "stage": "stage1_recon_probe_donor_fit",
                "status": "skipped",
                "foundary_outputs": {},
                "probe": probe_res,
            }

    commercial_allowed = bool(
        plan_res["commercial_allowed"] and probe_res.get("commercial_allowed", True)
    )

    stage2_res: dict[str, Any] = {"stage": "stage2_tri_model_sculpt", "status": "skipped"}
    stage3_res: dict[str, Any] = {"stage": "stage3_delight_and_dual_bake", "status": "skipped"}
    stage4_res: dict[str, Any] = {"stage": "stage4_frame_match_and_parity", "status": "skipped"}

    run_s2 = stage_sel in ("all", "stage2", "2")
    run_s3 = stage_sel in ("all", "stage3", "3")
    if run_s2 or run_s3:
        stage2_res, stage3_res = _stage2_and_3_sculpt_bake(
            src=src,
            asset_id=asset_id,
            probe_res=probe_res,
            commercial_only=commercial_only,
            forgekit_gateway_url=resolved_gw,
            aether_geo_worker_bin=resolved_worker,
            stage2_elapsed_prior_s=float(stage2_elapsed_s),
            stage2_timeout_s=float(stage2_timeout_s),
            http_timeout_s=http_timeout_s,
            ckpt_s1_path=ckpt_s1_path,
            run_stage2=run_s2,
            run_stage3=run_s3,
            allow_partial_skip=allow_partial_skip,
            dry_run_plan=dry_run_plan,
            stage1_outputs=stage1_artifact.get("foundary_outputs"),
        )
        if run_s2:
            s2_path = _write_json_artifact(out_dir_path, "stage2_sculpt_arap.json", stage2_res)
            if s2_path:
                artifacts["stage2"] = s2_path
        if run_s3:
            s3_path = _write_json_artifact(out_dir_path, "stage3_bake_export.json", stage3_res)
            if s3_path:
                artifacts["stage3"] = s3_path

    if stage_sel in ("all", "stage4", "4"):
        stage4_res = _stage4_render_farm_submit(
            render_farm_url=resolved_farm,
            asset_id=asset_id,
            src=src,
            input_sha256=input_sha256,
            models=parsed_models,
            probe_res=probe_res,
            commercial_allowed=commercial_allowed,
            ckpt_s1_path=ckpt_s1_path,
            http_timeout_s=http_timeout_s,
            allow_partial_skip=allow_partial_skip,
            dry_run_plan=dry_run_plan,
            render_farm_connector=render_farm_connector,
        )
        s4_path = _write_json_artifact(out_dir_path, "stage4_render_farm.json", stage4_res)
        if s4_path:
            artifacts["stage4"] = s4_path

    result: dict[str, Any] = {
        "command": "video-to-asset.run",
        "input": str(src),
        "input_sha256": input_sha256,
        "plan": plan_res,
        "probe": probe_res,
        "stages": {
            "stage1": stage1_artifact,
            "stage2": stage2_res,
            "stage3": stage3_res,
            "stage4": stage4_res,
        },
        "artifacts": artifacts,
        "commercial_allowed": commercial_allowed,
    }
    summary_path = _write_json_artifact(out_dir_path, "run_summary.json", result)
    if summary_path:
        result["artifacts"]["summary"] = summary_path
    return result

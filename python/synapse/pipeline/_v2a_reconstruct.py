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

import contextlib
import json
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from synapse.errors import (
    BackendUnavailableError,
    CircuitBreakerError,
    ContractValidationError,
)
from synapse.pipeline._v2a_ingest import (
    RenderFarmConnector,
)
from synapse.pipeline._v2a_schemas import (
    STAGE2_TIMEOUT_LIMIT_S,
    _check_service_health,
    _http_json_request,
)


def _run_aether_geo_worker(
    *,
    worker_bin: str,
    algorithm: str,
    src: Path,
    route: str,
    asset_id: str,
    timeout_s: float,
    stage2_elapsed_prior_s: float,
    effective_limit_s: float,
    ckpt_s1_path: str | None,
    stage_label: str,
) -> tuple[dict[str, Any], float]:
    """Invoke ``aether_geo_worker`` subprocess with explicit ``--input <src>``."""
    worker_path = Path(worker_bin)
    if not worker_path.is_file():
        raise BackendUnavailableError(
            f"Configured aether_geo_worker binary not found: {worker_path}",
            agent_fix_hint="Build @aether//tools:aether_geo_worker or set AETHER_GEO_WORKER_BIN.",
            details={"worker_bin": str(worker_path)},
        )
    t0 = time.monotonic()
    try:
        proc = subprocess.run(  # noqa: S603
            [
                str(worker_path),
                "--algorithm",
                algorithm,
                "--input",
                str(src),
                "--route",
                route,
                "--asset-id",
                asset_id,
            ],
            capture_output=True,
            text=True,
            timeout=max(0.05, timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = stage2_elapsed_prior_s + (time.monotonic() - t0)
        raise CircuitBreakerError(
            f"{stage_label} aether_geo_worker timed out after {elapsed:.2f}s "
            f"(limit={effective_limit_s:.1f}s).",
            agent_fix_hint="Preserve ckpt_s1 checkpoint and reduce sculpt/ARAP iterations.",
            details={
                "stage2_elapsed_s": round(elapsed, 3),
                "checkpoint_preserved": True,
                "ckpt_s1_path": ckpt_s1_path,
            },
        ) from exc

    elapsed_worker = stage2_elapsed_prior_s + (time.monotonic() - t0)
    if proc.returncode != 0:
        raise BackendUnavailableError(
            f"aether_geo_worker exited with code {proc.returncode}: {proc.stderr.strip()[:400]}",
            agent_fix_hint="Inspect aether_geo_worker binary and ARAP/bake arguments.",
        )
    if stage_label == "Stage 2" and elapsed_worker > effective_limit_s:
        raise CircuitBreakerError(
            f"Stage 2 aether_geo_worker exceeded timeout "
            f"({elapsed_worker:.2f}s > {effective_limit_s:.1f}s).",
            agent_fix_hint="Preserve ckpt_s1 checkpoint and resume Stage 2.",
            details={
                "stage2_elapsed_s": round(elapsed_worker, 3),
                "checkpoint_preserved": True,
                "ckpt_s1_path": ckpt_s1_path,
            },
        )

    worker_out: dict[str, Any]
    try:
        parsed = json.loads(proc.stdout) if proc.stdout.strip() else {}
        worker_out = parsed if isinstance(parsed, dict) else {"stdout": proc.stdout.strip()}
    except json.JSONDecodeError:
        worker_out = {"stdout": proc.stdout.strip()}
    return worker_out, elapsed_worker


def _stage2_and_3_sculpt_bake(
    *,
    src: Path,
    asset_id: str,
    probe_res: dict[str, Any],
    commercial_only: bool,
    forgekit_gateway_url: str,
    aether_geo_worker_bin: str,
    stage2_elapsed_prior_s: float,
    stage2_timeout_s: float,
    http_timeout_s: float,
    ckpt_s1_path: str | None,
    run_stage2: bool = True,
    run_stage3: bool = True,
    allow_partial_skip: bool = False,
    dry_run_plan: bool = False,
    stage1_outputs: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Stage 2 (ARAP/sculpt) and/or Stage 3 (bake) independently via gateway or worker."""
    stage2_skipped: dict[str, Any] = {"stage": "stage2_tri_model_sculpt", "status": "skipped"}
    stage3_skipped: dict[str, Any] = {"stage": "stage3_delight_and_dual_bake", "status": "skipped"}

    if not run_stage2 and not run_stage3:
        return stage2_skipped, stage3_skipped

    effective_limit_s = min(float(stage2_timeout_s), STAGE2_TIMEOUT_LIMIT_S)
    if run_stage2 and stage2_elapsed_prior_s > effective_limit_s:
        raise CircuitBreakerError(
            f"Stage 2 iterative sculpt exceeded circuit breaker "
            f"({stage2_elapsed_prior_s:.1f}s > {effective_limit_s:.1f}s).",
            agent_fix_hint=(
                "Preserve ckpt_s1 and best-round checkpoint; resume with reduced sculpt "
                "iterations or escalate to HITL."
            ),
            details={
                "stage2_elapsed_s": stage2_elapsed_prior_s,
                "stage2_timeout_s": effective_limit_s,
                "checkpoint_preserved": True,
                "ckpt_s1_path": ckpt_s1_path,
            },
        )

    if dry_run_plan:
        s2_out = (
            {
                "stage": "stage2_tri_model_sculpt",
                "executor": "offline_dry_run",
                "route": probe_res["route"],
                "elapsed_s": round(stage2_elapsed_prior_s, 4),
                "status": "skipped_dry_run_plan",
            }
            if run_stage2
            else stage2_skipped
        )
        s3_out = (
            {
                "stage": "stage3_delight_and_dual_bake",
                "executor": "offline_dry_run",
                "status": "skipped_dry_run_plan",
            }
            if run_stage3
            else stage3_skipped
        )
        return s2_out, s3_out

    t0 = time.monotonic()
    remaining_s = max(0.05, effective_limit_s - stage2_elapsed_prior_s)
    req_timeout_s = min(float(http_timeout_s), remaining_s)

    if forgekit_gateway_url:
        gw_root = forgekit_gateway_url.rstrip("/")
        gw_health = _check_service_health(
            gw_root, service_label="forgekit-gateway", timeout_s=req_timeout_s
        )
        session_id = ""
        stage2_res = stage2_skipped
        stage3_res = stage3_skipped

        try:
            if run_stage2:
                try:
                    s_status, s_body = _http_json_request(
                        f"{gw_root}/api/v1/sculpt/sessions",
                        method="POST",
                        payload={
                            "asset_id": asset_id,
                            "input_path": str(src),
                            "route": probe_res["route"],
                            "donor_id": probe_res["selected_donor_id"],
                            "commercial_only": commercial_only,
                            "timeout_s": remaining_s,
                            "stage1_outputs": dict(stage1_outputs or {}),
                        },
                        timeout_s=req_timeout_s,
                        service_label="forgekit-gateway:sculpt",
                    )
                except TimeoutError as exc:
                    elapsed = stage2_elapsed_prior_s + (time.monotonic() - t0)
                    raise CircuitBreakerError(
                        f"Stage 2 sculpt session timed out after {elapsed:.2f}s "
                        f"(limit={effective_limit_s:.1f}s): {exc}",
                        agent_fix_hint="Preserve ckpt_s1 checkpoint and retry Stage 2 with fewer sculpt iterations.",
                        details={
                            "stage2_elapsed_s": round(elapsed, 3),
                            "stage2_timeout_s": effective_limit_s,
                            "checkpoint_preserved": True,
                            "ckpt_s1_path": ckpt_s1_path,
                        },
                    ) from exc

                elapsed_after_s2 = stage2_elapsed_prior_s + (time.monotonic() - t0)
                if s_status == 504 or s_body.get("stop_reason") == "timeout_15m_circuit_breaker":
                    raise CircuitBreakerError(
                        f"Stage 2 sculpt circuit breaker triggered by forgekit-gateway ({elapsed_after_s2:.2f}s).",
                        agent_fix_hint="Preserve ckpt_s1 checkpoint and inspect Stage 2 sculpt diagnostics.",
                        details={
                            "stage2_elapsed_s": round(elapsed_after_s2, 3),
                            "checkpoint_preserved": True,
                            "ckpt_s1_path": ckpt_s1_path,
                        },
                    )
                if s_status >= 500:
                    raise BackendUnavailableError(
                        f"forgekit-gateway sculpt session failed (HTTP {s_status}): {s_body}",
                        agent_fix_hint="Verify forgekit-gateway (:8086) and aether_geo_worker daemon health.",
                        details={
                            "http_status": s_status,
                            "forgekit_gateway_url": forgekit_gateway_url,
                        },
                    )
                if s_status >= 400:
                    raise ContractValidationError(
                        f"forgekit-gateway rejected sculpt session (HTTP {s_status}): {s_body}",
                        agent_fix_hint="Verify Stage 2 sculpt session payload and donor route parameters.",
                    )
                if elapsed_after_s2 > effective_limit_s:
                    raise CircuitBreakerError(
                        f"Stage 2 iterative sculpt exceeded timeout "
                        f"({elapsed_after_s2:.2f}s > {effective_limit_s:.1f}s).",
                        agent_fix_hint="Preserve ckpt_s1 checkpoint and resume Stage 2 with bounded rounds.",
                        details={
                            "stage2_elapsed_s": round(elapsed_after_s2, 3),
                            "stage2_timeout_s": effective_limit_s,
                            "checkpoint_preserved": True,
                            "ckpt_s1_path": ckpt_s1_path,
                        },
                    )

                session_id = str(s_body.get("session_id") or s_body.get("sessionId") or "")
                stage2_res = {
                    "stage": "stage2_tri_model_sculpt",
                    "executor": "forgekit_gateway",
                    "gateway_url": gw_root,
                    "gateway_health": gw_health,
                    "session_id": session_id,
                    "route": probe_res["route"],
                    "elapsed_s": round(elapsed_after_s2, 4),
                    "status": "completed",
                    "response": s_body,
                }

            if run_stage3:
                try:
                    b_status, b_body = _http_json_request(
                        f"{gw_root}/api/v1/mesh/process",
                        method="POST",
                        payload={
                            "algorithm": "optimize_recon",
                            "asset_id": asset_id,
                            "input_path": str(src),
                            "session_id": session_id,
                            "route": probe_res["route"],
                            "donor_id": probe_res["selected_donor_id"],
                            "commercial_only": commercial_only,
                        },
                        timeout_s=float(http_timeout_s),
                        service_label="forgekit-gateway:mesh_process",
                    )
                except TimeoutError as exc:
                    raise BackendUnavailableError(
                        f"Stage 3 forgekit-gateway mesh bake timed out: {exc}",
                        agent_fix_hint="Check forgekit-gateway (:8086) load or increase --http-timeout-s.",
                    ) from exc

                if b_status >= 500:
                    raise BackendUnavailableError(
                        f"forgekit-gateway Stage 3 bake failed (HTTP {b_status}): {b_body}",
                        agent_fix_hint="Verify aether_geo_worker behind forgekit-gateway (:8086).",
                    )
                if b_status >= 400:
                    raise ContractValidationError(
                        f"forgekit-gateway rejected Stage 3 mesh bake (HTTP {b_status}): {b_body}",
                        agent_fix_hint="Check Stage 3 mesh process parameters.",
                    )

                stage3_res = {
                    "stage": "stage3_delight_and_dual_bake",
                    "executor": "forgekit_gateway",
                    "gateway_url": gw_root,
                    "status": "completed",
                    "response": b_body,
                }
        finally:
            if session_id:
                with contextlib.suppress(Exception):
                    _http_json_request(
                        f"{gw_root}/api/v1/sculpt/sessions/{session_id}",
                        method="DELETE",
                        timeout_s=min(5.0, float(http_timeout_s)),
                        service_label="forgekit-gateway:close_session",
                    )

        return stage2_res, stage3_res

    if aether_geo_worker_bin:
        stage2_res = stage2_skipped
        stage3_res = stage3_skipped
        if run_stage2:
            s2_out, elapsed_worker = _run_aether_geo_worker(
                worker_bin=aether_geo_worker_bin,
                algorithm="donor_arap",
                src=src,
                route=str(probe_res["route"]),
                asset_id=asset_id,
                timeout_s=remaining_s,
                stage2_elapsed_prior_s=stage2_elapsed_prior_s,
                effective_limit_s=effective_limit_s,
                ckpt_s1_path=ckpt_s1_path,
                stage_label="Stage 2",
            )
            stage2_res = {
                "stage": "stage2_tri_model_sculpt",
                "executor": "aether_geo_worker",
                "worker_bin": str(Path(aether_geo_worker_bin)),
                "route": probe_res["route"],
                "elapsed_s": round(elapsed_worker, 4),
                "status": "completed",
                "response": s2_out,
            }
        if run_stage3:
            s3_out, _ = _run_aether_geo_worker(
                worker_bin=aether_geo_worker_bin,
                algorithm="optimize_recon",
                src=src,
                route=str(probe_res["route"]),
                asset_id=asset_id,
                timeout_s=float(http_timeout_s),
                stage2_elapsed_prior_s=0.0,
                effective_limit_s=effective_limit_s,
                ckpt_s1_path=ckpt_s1_path,
                stage_label="Stage 3",
            )
            stage3_res = {
                "stage": "stage3_delight_and_dual_bake",
                "executor": "aether_geo_worker",
                "worker_bin": str(Path(aether_geo_worker_bin)),
                "status": "completed",
                "response": s3_out,
            }
        return stage2_res, stage3_res

    if not allow_partial_skip:
        missing_stages = [
            name for name, active in (("stage2", run_stage2), ("stage3", run_stage3)) if active
        ]
        raise BackendUnavailableError(
            f"Stage(s) {missing_stages} require forgekit-gateway (--forgekit-gateway-url / "
            "FORGEKIT_GATEWAY_URL) or aether_geo_worker (--aether-geo-worker-bin / "
            "AETHER_GEO_WORKER_BIN).",
            agent_fix_hint=(
                "Configure FORGEKIT_GATEWAY_URL or AETHER_GEO_WORKER_BIN, or explicitly pass "
                "'--allow-partial-skip' / '--dry-run-plan'."
            ),
            details={"stages": missing_stages},
        )

    return (
        {
            "stage": "stage2_tri_model_sculpt",
            "executor": "offline_dry_run",
            "route": probe_res["route"],
            "elapsed_s": round(stage2_elapsed_prior_s, 4),
            "status": "skipped_no_gateway_configured",
        }
        if run_stage2
        else stage2_skipped,
        {
            "stage": "stage3_delight_and_dual_bake",
            "executor": "offline_dry_run",
            "status": "skipped_no_gateway_configured",
        }
        if run_stage3
        else stage3_skipped,
    )


def _stage4_render_farm_submit(
    *,
    render_farm_url: str,
    asset_id: str,
    src: Path,
    input_sha256: str,
    models: list[str],
    probe_res: dict[str, Any],
    commercial_allowed: bool,
    ckpt_s1_path: str | None,
    http_timeout_s: float,
    allow_partial_skip: bool = False,
    dry_run_plan: bool = False,
    render_farm_connector: RenderFarmConnector | None = None,
) -> dict[str, Any]:
    """Execute Stage 4: submit ``video_to_asset`` pipeline job via ``RenderFarmConnector``."""
    if dry_run_plan:
        return {
            "stage": "stage4_frame_match_and_parity",
            "executor": "offline_dry_run",
            "status": "skipped_dry_run_plan",
        }
    active_farm_connector: RenderFarmConnector | None = render_farm_connector
    if active_farm_connector is None and render_farm_url:
        raise ContractValidationError(
            "NEG-239-10 violation: direct render-farm project HTTP submission from synapse is retired; "
            "Go render-farm BuildVideoToAssetDAG (PR-239-09) orchestrates multi-stage DAGs.",
            agent_fix_hint=(
                "Submit multi-stage video_to_asset DAGs directly to Go render-farm "
                "or inject an explicit RenderFarmConnector in unit tests."
            ),
            details={"redline": "NEG-239-10"},
        )
    if active_farm_connector is None:
        if allow_partial_skip:
            return {
                "stage": "stage4_frame_match_and_parity",
                "executor": "offline_dry_run",
                "status": "skipped_no_render_farm_configured",
            }
        raise BackendUnavailableError(
            "Stage 4 requires render-farm endpoint (--render-farm-url / RENDER_FARM_URL) "
            "or an injected RenderFarmConnector.",
            agent_fix_hint=(
                "Configure RENDER_FARM_URL or pass '--render-farm-url http://<host>:<port>', "
                "or explicitly pass '--allow-partial-skip' / '--dry-run-plan'."
            ),
            details={"stage": "stage4"},
        )
    job_payload: dict[str, Any] = {
        "name": f"v2a-{asset_id}",
        "pipeline_type": "video_to_asset",
        "auto_submit": True,
        "scene_source": {
            "type": "local",
            "uri": str(src),
            "sha256": input_sha256,
        },
        "output": {
            "format": "exr",
            "destination": f"asset-vault://video-to-asset/{asset_id}",
        },
        "render_settings": {
            "width": 1024,
            "height": 1024,
            "samples": 32,
            "engine": "caelum",
        },
        "metadata": {
            "asset_id": asset_id,
            "models": models,
            "route": probe_res["route"],
            "selected_donor_id": probe_res["selected_donor_id"],
            "commercial_allowed": commercial_allowed,
            "ckpt_s1_path": ckpt_s1_path,
        },
    }
    return active_farm_connector.submit_job(job_payload=job_payload)

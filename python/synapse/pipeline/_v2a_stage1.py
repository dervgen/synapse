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

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
)
from synapse.pipeline._v2a_schemas import (
    DonorVaultConnector,
    _build_foundary_inputs,
    _check_service_health,
    _extract_embedding_from_outputs,
    _http_json_request,
    _resolve_cloud_endpoint,
    _try_decode_keyframes_optional,
    decode_keyframes_for_probe,
)
from synapse.recon.donor_probe_router import (
    DonorCandidate,
    MorphDistortionReport,
    ProbeBackend,
    extract_8view_clay_probe,
    route_donor_initialization,
)


@runtime_checkable
class RenderFarmConnector(Protocol):
    """Injectable protocol decoupling Stage 4 job submission from direct render-farm HTTP (NG-4)."""

    def submit_job(
        self,
        *,
        job_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Submit a ``video_to_asset`` job bundle and return receipt metadata."""
        ...


class HttpDonorVaultConnector:
    """Default HTTP adapter for explicit ``asset_vault_url`` donor queries."""

    def __init__(self, asset_vault_url: str, *, timeout_s: float = 30.0) -> None:
        self._root = asset_vault_url.rstrip("/")
        self._timeout_s = timeout_s

    def query_donors(
        self,
        *,
        category: str,
        shape_vec: list[float],
        commercial_only: bool,
        top_k: int = 5,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        try:
            v_status, v_body = _http_json_request(
                f"{self._root}/api/v1/donor-templates/query",
                method="POST",
                payload={
                    "category": category,
                    "shape_vec": shape_vec,
                    "commercial_only": commercial_only,
                    "exclude_copyleft": commercial_only,
                    "top_k": top_k,
                },
                timeout_s=self._timeout_s,
                service_label="asset-vault",
            )
        except TimeoutError as exc:
            raise BackendUnavailableError(
                f"asset-vault donor query timed out: {exc}",
                agent_fix_hint="Verify asset-vault availability at --asset-vault-url / ASSET_VAULT_URL.",
            ) from exc

        if v_status >= 500:
            raise BackendUnavailableError(
                f"asset-vault donor-templates query failed (HTTP {v_status}): {v_body}",
                agent_fix_hint="Verify asset-vault PostgreSQL/pgvector pool health.",
                details={"http_status": v_status, "asset_vault_url": self._root},
            )
        if v_status >= 400:
            raise ContractValidationError(
                f"asset-vault rejected donor-templates query (HTTP {v_status}): {v_body}",
                agent_fix_hint=str(
                    v_body.get(
                        "agent_fix_hint",
                        "Verify category and 768-dim shape_vec for POST /api/v1/donor-templates/query.",
                    )
                ),
                details={"http_status": v_status},
            )

        raw_matches = v_body.get("matches")
        matches = (
            [item for item in raw_matches if isinstance(item, dict)]
            if isinstance(raw_matches, list)
            else []
        )
        summary = {
            "endpoint": f"{self._root}/api/v1/donor-templates/query",
            "http_status": v_status,
            "match_count": len(matches),
            "commercial_only": commercial_only,
        }
        return matches, summary


class HttpRenderFarmConnector:
    """Default HTTP adapter for explicit ``render_farm_url`` job submission."""

    def __init__(self, render_farm_url: str, *, timeout_s: float = 30.0) -> None:
        self._root = render_farm_url.rstrip("/")
        self._timeout_s = timeout_s

    def submit_job(self, *, job_payload: dict[str, Any]) -> dict[str, Any]:
        rf_health = _check_service_health(
            self._root, service_label="render-farm", timeout_s=self._timeout_s
        )
        try:
            status, body = _http_json_request(
                f"{self._root}/api/v1/projects",
                method="POST",
                payload=job_payload,
                timeout_s=self._timeout_s,
                service_label="render-farm",
            )
        except TimeoutError as exc:
            raise BackendUnavailableError(
                f"render-farm video_to_asset submission timed out: {exc}",
                agent_fix_hint="Verify render-farm API responsiveness at --render-farm-url / RENDER_FARM_URL.",
            ) from exc

        if status >= 500:
            raise BackendUnavailableError(
                f"render-farm video_to_asset job submission failed (HTTP {status}): {body}",
                agent_fix_hint="Inspect render-farm API/worker logs and retry.",
                details={"http_status": status, "render_farm_url": self._root},
            )
        if status >= 400:
            raise ContractValidationError(
                f"render-farm rejected video_to_asset job payload (HTTP {status}): {body}",
                agent_fix_hint="Verify render-farm POST /api/v1/projects contract and pipeline_type='video_to_asset'.",
                details={"http_status": status},
            )

        return {
            "stage": "stage4_frame_match_and_parity",
            "executor": "render_farm",
            "render_farm_url": self._root,
            "render_farm_health": rf_health,
            "pipeline_type": "video_to_asset",
            "http_status": status,
            "job_id": body.get("id") or body.get("job_id") or body.get("project_id"),
            "status": "submitted",
            "response": body,
        }


def _stage1_foundary_and_vault(
    *,
    src: Path,
    input_sha256: str,
    asset_id: str,
    category: str,
    models: list[str],
    plan_res: dict[str, Any],
    commercial_only: bool,
    probe_backend: ProbeBackend,
    dinov2_weights: str | Path | None,
    foundary_url: str,
    asset_vault_url: str,
    require_live_gpu: bool,
    http_timeout_s: float,
    similarity_fallback: float,
    donor_id_fallback: str,
    donor_license_fallback: str,
    max_jacobian: float,
    cloud_endpoints: Mapping[str, str] | None = None,
    allow_partial_skip: bool = False,
    dry_run_plan: bool = False,
    prompt: str = "",
    donor_vault_connector: DonorVaultConnector | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Stage 1: cloud_http routes + Foundary GPU inference + probe + Asset-Vault routing."""
    cloud_receipts: list[dict[str, Any]] = []
    foundary_receipts: list[dict[str, Any]] = []
    foundary_outputs: dict[str, dict[str, Any]] = {}
    foundary_health: dict[str, Any] | None = None
    foundary_probe_vec: NDArray[np.float32] | None = None
    active_prompt = prompt.strip() or f"video-to-asset {category} {asset_id}"

    cloud_routes = [r for r in plan_res["routes"] if r["execution_plane"] == "cloud_http"]
    gpu_routes = [r for r in plan_res["routes"] if r["execution_plane"] == "foundary_gpu"]

    # 1A. Execute cloud_http routes via SSRF-safe HTTP (never silently dropped!)
    for route in cloud_routes:
        model_id = str(route["model_id"])
        endpoint_url, env_var = _resolve_cloud_endpoint(route, cloud_endpoints)
        if dry_run_plan:
            cloud_receipts.append(
                {
                    "model_id": model_id,
                    "execution_plane": "cloud_http",
                    "endpoint": endpoint_url or None,
                    "env_var": env_var or None,
                    "status": "skipped_dry_run_plan",
                    "commercial_allowed": route["commercial_allowed"],
                }
            )
            continue
        if not endpoint_url:
            if allow_partial_skip:
                cloud_receipts.append(
                    {
                        "model_id": model_id,
                        "execution_plane": "cloud_http",
                        "endpoint": None,
                        "env_var": env_var or None,
                        "status": "skipped_no_cloud_endpoint",
                        "commercial_allowed": route["commercial_allowed"],
                    }
                )
                continue
            env_hint = env_var or "DERVGEN_GEMINI_ENDPOINT / DERVGEN_DEEPSEEK_ENDPOINT"
            raise BackendUnavailableError(
                f"Cloud HTTP route '{model_id}' has no configured endpoint ({env_hint}).",
                agent_fix_hint=(
                    f"Set {env_hint} or pass '--cloud-endpoint {model_id}=https://...' "
                    "for live execution, or pass '--allow-partial-skip' / '--dry-run-plan'."
                ),
                details={
                    "model_id": model_id,
                    "execution_plane": "cloud_http",
                    "env_var": env_var,
                },
            )

        try:
            c_status, c_body = _http_json_request(
                endpoint_url,
                method="POST",
                payload={
                    "model": model_id,
                    "asset_id": asset_id,
                    "category": category,
                    "input_path": str(src),
                    "input_sha256": input_sha256,
                    "commercial_only": commercial_only,
                    "prompt": active_prompt,
                },
                timeout_s=http_timeout_s,
                service_label=f"cloud_http:{model_id}",
            )
        except TimeoutError as exc:
            raise BackendUnavailableError(
                f"Cloud HTTP route '{model_id}' timed out at '{endpoint_url}': {exc}",
                agent_fix_hint="Increase --http-timeout-s or verify cloud proxy responsiveness.",
                details={"model_id": model_id, "endpoint": endpoint_url},
            ) from exc

        if c_status == 403 or c_body.get("error_code") == "ERR_COMMERCIAL_LICENSE_VIOLATION":
            raise ContractValidationError(
                f"Cloud HTTP provider rejected '{model_id}' (HTTP {c_status}): {c_body}",
                agent_fix_hint="Verify commercial API policy and credentials.",
                details={"model_id": model_id, "http_status": c_status},
            )
        if c_status >= 500 or c_status == 404:
            raise BackendUnavailableError(
                f"Cloud HTTP provider '{model_id}' failed (HTTP {c_status}): {c_body}",
                agent_fix_hint=f"Verify cloud endpoint '{endpoint_url}' is healthy.",
                details={"model_id": model_id, "http_status": c_status, "endpoint": endpoint_url},
            )
        if c_status >= 400:
            raise ContractValidationError(
                f"Cloud HTTP provider '{model_id}' rejected payload (HTTP {c_status}): {c_body}",
                agent_fix_hint="Check request payload schema for cloud provider endpoint.",
                details={"model_id": model_id, "http_status": c_status},
            )

        refined = c_body.get("refined_prompt") or c_body.get("prompt")
        if isinstance(refined, str) and refined.strip():
            active_prompt = refined.strip()

        cloud_receipts.append(
            {
                "model_id": model_id,
                "execution_plane": "cloud_http",
                "endpoint": endpoint_url,
                "http_status": c_status,
                "status": c_body.get("status", "ok"),
                "commercial_allowed": c_body.get("commercial_allowed", route["commercial_allowed"]),
                "response_keys": sorted(c_body.keys()),
            }
        )

    # Decode real keyframes once if needed for dinov2_torch or dinov2_embed serving payload
    decoded_views: list[NDArray[np.float32]] | None = None
    if probe_backend == "dinov2_torch":
        decoded_views = decode_keyframes_for_probe(src)
    else:
        decoded_views = _try_decode_keyframes_optional(src)
    first_frame = decoded_views[0] if decoded_views else None

    # 1B. Execute foundary_gpu routes with schema-aligned dervgen_serving payloads
    if foundary_url and not dry_run_plan:
        foundary_health = _check_service_health(
            foundary_url, service_label="foundary", timeout_s=http_timeout_s
        )
        weights_ready = foundary_health.get("weights_ready")
        runtime_ready = foundary_health.get("runtime_ready")
        allow_mock_srv = bool(foundary_health.get("allow_mock", False))
        if (
            (isinstance(weights_ready, dict) or isinstance(runtime_ready, dict))
            and require_live_gpu
            and not allow_mock_srv
        ):
            missing_models: list[str] = []
            for r in gpu_routes:
                mid = str(r["model_id"])
                in_rt = isinstance(runtime_ready, dict) and mid in runtime_ready
                in_wt = isinstance(weights_ready, dict) and mid in weights_ready
                if not (in_rt or in_wt):
                    continue
                is_ready = bool(
                    (isinstance(runtime_ready, dict) and runtime_ready.get(mid))
                    or (isinstance(weights_ready, dict) and weights_ready.get(mid))
                )
                if not is_ready:
                    missing_models.append(mid)
            if missing_models:
                raise BackendUnavailableError(
                    f"Foundary serving weights not ready for required GPU model(s): {missing_models}",
                    agent_fix_hint=(
                        "Materialize model weights into Foundry CAS before running with --require-live-gpu."
                    ),
                    details={"missing_models": missing_models, "foundary_url": foundary_url},
                )

        root = foundary_url.rstrip("/")
        for route in gpu_routes:
            model_id = str(route["model_id"])
            req_inputs = _build_foundary_inputs(
                model_id,
                src=src,
                input_sha256=input_sha256,
                asset_id=asset_id,
                category=category,
                prompt=active_prompt,
                decoded_frame=first_frame,
            )
            try:
                status, body = _http_json_request(
                    f"{root}/v1/{model_id}",
                    method="POST",
                    payload={
                        "service": model_id,
                        "inputs": req_inputs,
                        "params": {
                            "commercial_only": commercial_only,
                            "allow_non_commercial": not commercial_only,
                        },
                    },
                    timeout_s=http_timeout_s,
                    service_label=f"foundary:{model_id}",
                )
            except TimeoutError as exc:
                raise BackendUnavailableError(
                    f"Foundary inference timed out for '{model_id}': {exc}",
                    agent_fix_hint="Increase --http-timeout-s or inspect Foundary GPU worker load.",
                    details={"model_id": model_id, "foundary_url": foundary_url},
                ) from exc

            if status == 403 or body.get("error_code") == "ERR_COMMERCIAL_LICENSE_VIOLATION":
                raise ContractValidationError(
                    f"Foundary commercial firewall rejected '{model_id}': {body.get('error_message', body)}",
                    agent_fix_hint=str(
                        body.get(
                            "agent_fix_hint",
                            "Use commercial-safe models or pass --no-commercial-only.",
                        )
                    ),
                    details={"model_id": model_id, "commercial_allowed": False},
                )
            if status >= 500 or status == 404:
                raise BackendUnavailableError(
                    f"Foundary inference failed for '{model_id}' (HTTP {status}): "
                    f"{body.get('error_message', body)}",
                    agent_fix_hint=(
                        f"Verify Foundary serving adapter '{model_id}' and CAS weights at '{root}'."
                    ),
                    details={
                        "model_id": model_id,
                        "http_status": status,
                        "error_code": body.get("error_code", ""),
                    },
                )
            if status >= 400:
                raise ContractValidationError(
                    f"Foundary rejected request for '{model_id}' (HTTP {status}): {body}",
                    agent_fix_hint="Verify input payload and model parameters for Foundary serving.",
                    details={"model_id": model_id, "http_status": status},
                )

            outputs = body.get("outputs", {}) if isinstance(body.get("outputs"), dict) else {}
            if foundary_probe_vec is None:
                foundary_probe_vec = _extract_embedding_from_outputs(outputs)
            # Preserve structured Stage 1 outputs for downstream Stage 2/3 consumption
            foundary_outputs[model_id] = {
                k: v
                for k, v in outputs.items()
                if not isinstance(v, (bytes, bytearray))
                and not (isinstance(v, str) and len(v) > 65536)
            }

            foundary_receipts.append(
                {
                    "model_id": model_id,
                    "http_status": status,
                    "status": body.get("status", "ok"),
                    "output_keys": sorted(outputs.keys()),
                    "weights_sha256": outputs.get("weights_sha256"),
                    "commercial_allowed": outputs.get(
                        "commercial_allowed", route["commercial_allowed"]
                    ),
                }
            )

        # Query dedicated /v1/dinov2_embed when advertised ready or requested for dinov2_torch
        dinov2_advertised = bool(
            (isinstance(runtime_ready, dict) and runtime_ready.get("dinov2_embed"))
            or (isinstance(weights_ready, dict) and weights_ready.get("dinov2_embed"))
        )
        should_query_dinov2 = foundary_probe_vec is None and (
            dinov2_advertised or (probe_backend == "dinov2_torch" and not dinov2_weights)
        )
        if should_query_dinov2:
            dino_inputs = _build_foundary_inputs(
                "dinov2_embed",
                src=src,
                input_sha256=input_sha256,
                asset_id=asset_id,
                category=category,
                prompt=active_prompt,
                decoded_frame=first_frame,
            )
            try:
                d_status, d_body = _http_json_request(
                    f"{root}/v1/dinov2_embed",
                    method="POST",
                    payload={
                        "service": "dinov2_embed",
                        "inputs": dino_inputs,
                        "params": {
                            "commercial_only": commercial_only,
                            "allow_non_commercial": not commercial_only,
                        },
                    },
                    timeout_s=http_timeout_s,
                    service_label="foundary:dinov2_embed",
                )
            except TimeoutError as exc:
                raise BackendUnavailableError(
                    f"Foundary dinov2_embed request timed out: {exc}",
                    agent_fix_hint="Increase --http-timeout-s or verify Foundary dinov2_embed load.",
                ) from exc

            if 200 <= d_status < 300:
                d_outputs = (
                    d_body.get("outputs", {}) if isinstance(d_body.get("outputs"), dict) else {}
                )
                foundary_probe_vec = _extract_embedding_from_outputs(d_outputs)
                foundary_receipts.append(
                    {
                        "model_id": "dinov2_embed",
                        "http_status": d_status,
                        "status": d_body.get("status", "ok"),
                        "output_keys": sorted(d_outputs.keys()),
                        "commercial_allowed": d_outputs.get("commercial_allowed", True),
                    }
                )
            elif dinov2_advertised or require_live_gpu:
                raise BackendUnavailableError(
                    f"Foundary /v1/dinov2_embed failed (HTTP {d_status}): "
                    f"{d_body.get('error_message', d_body)}",
                    agent_fix_hint="Verify dinov2_embed adapter weights and payload at Foundary.",
                    details={"model_id": "dinov2_embed", "http_status": d_status},
                )
    elif require_live_gpu and not dry_run_plan:
        raise BackendUnavailableError(
            "Foundary GPU inference endpoint not configured (--foundary-url / FOUNDARY_URL) "
            "while --require-live-gpu is set.",
            agent_fix_hint=(
                "Pass '--foundary-url http://<host>:<port>' or set FOUNDARY_URL, or omit "
                "'--require-live-gpu' for offline validation."
            ),
            details={"require_live_gpu": True},
        )

    # 1C. Compute probe vector from Foundary embedding or real decoded keyframes
    if foundary_probe_vec is not None:
        probe_vec = foundary_probe_vec
    else:
        probe_vec = extract_8view_clay_probe(
            decoded_views,
            asset_signature=asset_id,
            backend=probe_backend,
            weights_path=dinov2_weights,
        )

    # 1D. Asset-Vault donor query (via injectable DonorVaultConnector protocol) + 3-way ARAP routing
    candidates: list[DonorCandidate] = []
    vault_response_summary: dict[str, Any] | None = None
    active_vault_connector: DonorVaultConnector | None = donor_vault_connector
    if active_vault_connector is None and asset_vault_url and not dry_run_plan:
        active_vault_connector = HttpDonorVaultConnector(asset_vault_url, timeout_s=http_timeout_s)
    if active_vault_connector is not None and not dry_run_plan:
        raw_matches, vault_response_summary = active_vault_connector.query_donors(
            category=category,
            shape_vec=[float(x) for x in probe_vec.tolist()],
            commercial_only=commercial_only,
            top_k=5,
        )
        for item in raw_matches:
            did = str(item.get("asset_id") or item.get("donor_id") or "donor_unknown")
            lic = str(item.get("spdx_license_id") or item.get("license_id") or "UNKNOWN")
            sim = float(item.get("cosine_similarity", 0.0))
            cat = str(item.get("category") or category)
            candidates.append(
                DonorCandidate(
                    donor_id=did,
                    category=cat,
                    cosine_similarity=sim,
                    license_id=lic,
                )
            )
    elif similarity_fallback > 0.0:
        candidates.append(
            DonorCandidate(
                donor_id=donor_id_fallback,
                category=category,
                cosine_similarity=similarity_fallback,
                license_id=donor_license_fallback,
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

    probe_res: dict[str, Any] = {
        "command": "video-to-asset.probe",
        "probe_backend": probe_backend,
        "probe_dim": int(probe_vec.shape[0]),
        "probe_l2_norm": round(float((probe_vec @ probe_vec) ** 0.5), 6),
        "probe_embedding_sha256": hashlib.sha256(
            np.ascontiguousarray(probe_vec, dtype=np.float32).tobytes()
        ).hexdigest(),
        "real_frames_decoded": decoded_views is not None,
        "route": decision.route,
        "selected_donor_id": decision.selected_donor_id,
        "cosine_similarity": decision.cosine_similarity,
        "commercial_allowed": decision.commercial_allowed,
        "fallback_reason": decision.fallback_reason,
    }
    stage1_artifact: dict[str, Any] = {
        "stage": "stage1_recon_probe_donor_fit",
        "asset_id": asset_id,
        "category": category,
        "input_path": str(src),
        "input_sha256": input_sha256,
        "cloud_receipts": cloud_receipts,
        "foundary_url": foundary_url or None,
        "foundary_health": foundary_health,
        "foundary_receipts": foundary_receipts,
        "foundary_outputs": foundary_outputs,
        "asset_vault": vault_response_summary,
        "probe": probe_res,
    }
    return probe_res, stage1_artifact

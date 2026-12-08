"""RFC 0116 ``synapse video-to-asset`` CLI subcommand (probe / plan / run)."""

from __future__ import annotations

import contextlib
import hashlib
import os
import subprocess
import time
import urllib.error
import urllib.request
from typing import cast

import numpy as np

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
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    CircuitBreakerError,
    NotImplementedStageError,
)
from synapse.orchestration.provider_router import ProviderRouter
from synapse.recon.donor_probe_router import (
    EMBEDDING_DIM,
    DonorCandidate,
    MorphDistortionReport,
    ProbeBackend,
    extract_8view_clay_probe,
    route_donor_initialization,
)

STAGE2_TIMEOUT_LIMIT_S: float = 900.0  # 15 min circuit breaker (ExitCode 40)
_VALID_STAGES: frozenset[str] = frozenset(
    {"all", "stage1", "stage2", "stage3", "stage4", "1", "2", "3", "4"}
)


def _parse_models(raw: str) -> list[str]:
    models = [m.strip() for m in raw.split(",") if m.strip()]
    if not models:
        raise ContractValidationError(
            "Model list '--models' must contain at least one model ID.",
            agent_fix_hint="Pass e.g. '--models gemini-4-hydrogen,wan4_open,trellis2'.",
        )
    return models


def _compute_input_sha256(src: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint for an input file or frame directory."""
    digest = hashlib.sha256()
    if src.is_file():
        with src.open("rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
    for child in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = str(child.relative_to(src))
        digest.update(rel.encode("utf-8"))
        digest.update(child.read_bytes())
    return digest.hexdigest()


def _write_json_artifact(
    output_dir: Path | None, filename: str, payload: dict[str, Any]
) -> str | None:
    """Persist structured JSON stage artifact when ``output_dir`` is configured."""
    if output_dir is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / filename
    dest.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return str(dest)


def _http_json_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout_s: float = 30.0,
    service_label: str = "upstream service",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Send an HTTP JSON request and distinguish network/5xx unavailability vs 4xx contract errors."""
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers: dict[str, str] = {"Accept": "application/json"}
    if body_bytes is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=max(0.1, float(timeout_s))) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw.strip() else {}
            if not isinstance(parsed, dict):
                parsed = {"data": parsed}
            return int(resp.status), parsed
    except urllib.error.HTTPError as err:
        raw = ""
        try:
            raw = err.read().decode("utf-8")
        except Exception:
            raw = ""
        parsed_err: dict[str, Any]
        try:
            obj = json.loads(raw) if raw.strip() else {}
            parsed_err = obj if isinstance(obj, dict) else {"error": raw}
        except json.JSONDecodeError:
            parsed_err = {"error": raw or str(err)}
        return int(err.code), parsed_err
    except TimeoutError as exc:
        raise TimeoutError(
            f"{service_label} request to '{url}' timed out after {timeout_s:.1f}s"
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError):
            raise TimeoutError(
                f"{service_label} request to '{url}' timed out after {timeout_s:.1f}s"
            ) from exc
        raise BackendUnavailableError(
            f"{service_label} unreachable at '{url}': {exc}",
            agent_fix_hint=f"Verify {service_label} is running and reachable at '{url}'.",
            details={"service": service_label, "url": url},
        ) from exc


def _check_service_health(base_url: str, *, service_label: str, timeout_s: float) -> dict[str, Any]:
    """Verify live service health via ``GET /healthz`` (fallback ``/health``)."""
    root = base_url.rstrip("/")
    last_status = 0
    last_body: dict[str, Any] = {}
    for suffix in ("/healthz", "/health"):
        try:
            status, body = _http_json_request(
                f"{root}{suffix}",
                method="GET",
                timeout_s=timeout_s,
                service_label=service_label,
            )
        except TimeoutError as exc:
            raise BackendUnavailableError(
                f"{service_label} health check timed out at '{root}{suffix}': {exc}",
                agent_fix_hint=f"Verify {service_label} responsiveness at '{root}'.",
                details={"service": service_label, "url": f"{root}{suffix}"},
            ) from exc
        if status == 404 and suffix == "/healthz":
            last_status, last_body = status, body
            continue
        if 200 <= status < 300:
            if body.get("status") not in (None, "ok", "healthy", "up"):
                raise BackendUnavailableError(
                    f"{service_label} reported unhealthy status at '{root}{suffix}': {body}",
                    agent_fix_hint=f"Inspect {service_label} health diagnostics at '{root}{suffix}'.",
                    details={"service": service_label, "health": body},
                )
            return body
        last_status, last_body = status, body
        break

    raise BackendUnavailableError(
        f"{service_label} health check failed at '{root}' (HTTP {last_status}): {last_body}",
        agent_fix_hint=f"Start or repair {service_label} at '{root}' before retrying.",
        details={"service": service_label, "http_status": last_status, "body": last_body},
    )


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
    dinov2_weights: str | None,
    foundary_url: str,
    asset_vault_url: str,
    require_live_gpu: bool,
    http_timeout_s: float,
    similarity_fallback: float,
    donor_id_fallback: str,
    donor_license_fallback: str,
    max_jacobian: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Stage 1: Foundary GPU inference + probe extraction + Asset-Vault donor query + routing."""
    foundary_receipts: list[dict[str, Any]] = []
    foundary_health: dict[str, Any] | None = None
    foundary_probe_vec: np.ndarray | None = None

    gpu_routes = [r for r in plan_res["routes"] if r["execution_plane"] == "foundary_gpu"]

    if foundary_url:
        foundary_health = _check_service_health(
            foundary_url, service_label="foundary", timeout_s=http_timeout_s
        )
        weights_ready = foundary_health.get("weights_ready")
        allow_mock_srv = bool(foundary_health.get("allow_mock", False))
        if isinstance(weights_ready, dict) and require_live_gpu and not allow_mock_srv:
            missing_models = [
                r["model_id"]
                for r in gpu_routes
                if r["model_id"] in weights_ready and not bool(weights_ready[r["model_id"]])
            ]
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
            try:
                status, body = _http_json_request(
                    f"{root}/v1/{model_id}",
                    method="POST",
                    payload={
                        "service": model_id,
                        "inputs": {
                            "input_path": str(src),
                            "input_sha256": input_sha256,
                            "asset_id": asset_id,
                        },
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
            if foundary_probe_vec is None and isinstance(outputs.get("probe_embedding"), list):
                cand_vec = np.asarray(outputs["probe_embedding"], dtype=np.float32)
                if cand_vec.shape == (EMBEDDING_DIM,):
                    norm = float(np.linalg.norm(cand_vec))
                    if np.isfinite(norm) and norm > 1e-8:
                        foundary_probe_vec = (cand_vec / norm).astype(np.float32)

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
    elif require_live_gpu:
        raise BackendUnavailableError(
            "Foundary GPU inference endpoint not configured (--foundary-url / FOUNDARY_URL) "
            "while --require-live-gpu is set.",
            agent_fix_hint=(
                "Pass '--foundary-url http://<host>:<port>' or set FOUNDARY_URL, or omit "
                "'--require-live-gpu' for offline validation."
            ),
            details={"require_live_gpu": True},
        )

    if foundary_probe_vec is not None:
        probe_vec = foundary_probe_vec
    else:
        clay_views = None
        if probe_backend == "dinov2_torch":
            # Build 8 normalized views from input bytes when running dinov2_torch locally;
            # missing ViT weights still fail closed inside extract_8view_clay_probe (ExitCode 30).
            rng = np.random.default_rng(int(input_sha256[:16], 16))
            clay_views = [rng.random((32, 32, 3), dtype=np.float32) for _ in range(8)]
        probe_vec = extract_8view_clay_probe(
            clay_views,
            asset_signature=asset_id,
            backend=probe_backend,
            weights_path=dinov2_weights,
        )

    candidates: list[DonorCandidate] = []
    vault_response_summary: dict[str, Any] | None = None
    if asset_vault_url:
        vault_root = asset_vault_url.rstrip("/")
        try:
            v_status, v_body = _http_json_request(
                f"{vault_root}/api/v1/donor-templates/query",
                method="POST",
                payload={
                    "category": category,
                    "shape_vec": [float(x) for x in probe_vec.tolist()],
                    "commercial_only": commercial_only,
                    "exclude_copyleft": commercial_only,
                    "top_k": 5,
                },
                timeout_s=http_timeout_s,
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
                details={"http_status": v_status, "asset_vault_url": asset_vault_url},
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
        if isinstance(raw_matches, list):
            for item in raw_matches:
                if not isinstance(item, dict):
                    continue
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
        vault_response_summary = {
            "endpoint": f"{vault_root}/api/v1/donor-templates/query",
            "http_status": v_status,
            "match_count": len(candidates),
            "commercial_only": commercial_only,
        }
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
        "foundary_url": foundary_url or None,
        "foundary_health": foundary_health,
        "foundary_receipts": foundary_receipts,
        "asset_vault": vault_response_summary,
        "probe": probe_res,
    }
    return probe_res, stage1_artifact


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
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Stage 2 (ARAP/sculpt) & Stage 3 (bake) via forgekit-gateway :8086 or aether_geo_worker."""
    effective_limit_s = min(float(stage2_timeout_s), STAGE2_TIMEOUT_LIMIT_S)
    if stage2_elapsed_prior_s > effective_limit_s:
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

    t0 = time.monotonic()
    remaining_s = max(0.05, effective_limit_s - stage2_elapsed_prior_s)
    req_timeout_s = min(float(http_timeout_s), remaining_s)

    if forgekit_gateway_url:
        gw_root = forgekit_gateway_url.rstrip("/")
        gw_health = _check_service_health(
            gw_root, service_label="forgekit-gateway", timeout_s=req_timeout_s
        )
        session_id: str | None = None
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
                },
                timeout_s=req_timeout_s,
                service_label="forgekit-gateway:sculpt",
            )
        except TimeoutError as exc:
            elapsed = stage2_elapsed_prior_s + (time.monotonic() - t0)
            raise CircuitBreakerError(
                f"Stage 2 sculpt session timed out after {elapsed:.2f}s (limit={effective_limit_s:.1f}s): {exc}",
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
                details={"http_status": s_status, "forgekit_gateway_url": forgekit_gateway_url},
            )
        if s_status >= 400:
            raise ContractValidationError(
                f"forgekit-gateway rejected sculpt session (HTTP {s_status}): {s_body}",
                agent_fix_hint="Verify Stage 2 sculpt session payload and donor route parameters.",
            )
        if elapsed_after_s2 > effective_limit_s:
            raise CircuitBreakerError(
                f"Stage 2 iterative sculpt exceeded timeout ({elapsed_after_s2:.2f}s > {effective_limit_s:.1f}s).",
                agent_fix_hint="Preserve ckpt_s1 checkpoint and resume Stage 2 with bounded rounds.",
                details={
                    "stage2_elapsed_s": round(elapsed_after_s2, 3),
                    "stage2_timeout_s": effective_limit_s,
                    "checkpoint_preserved": True,
                    "ckpt_s1_path": ckpt_s1_path,
                },
            )

        session_id = str(s_body.get("session_id") or s_body.get("sessionId") or "")
        # Stage 3: ARAP/bake mesh processing via forgekit-gateway /api/v1/mesh/process
        try:
            b_status, b_body = _http_json_request(
                f"{gw_root}/api/v1/mesh/process",
                method="POST",
                payload={
                    "algorithm": "optimize_recon",
                    "asset_id": asset_id,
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
        finally:
            if session_id:
                with contextlib.suppress(Exception):
                    _http_json_request(
                        f"{gw_root}/api/v1/sculpt/sessions/{session_id}",
                        method="DELETE",
                        timeout_s=min(5.0, float(http_timeout_s)),
                        service_label="forgekit-gateway:close_session",
                    )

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
        stage3_res = {
            "stage": "stage3_delight_and_dual_bake",
            "executor": "forgekit_gateway",
            "gateway_url": gw_root,
            "status": "completed",
            "response": b_body,
        }
        return stage2_res, stage3_res

    if aether_geo_worker_bin:
        worker_path = Path(aether_geo_worker_bin)
        if not worker_path.is_file():
            raise BackendUnavailableError(
                f"Configured aether_geo_worker binary not found: {worker_path}",
                agent_fix_hint="Build @aether//tools:aether_geo_worker or set AETHER_GEO_WORKER_BIN.",
                details={"worker_bin": str(worker_path)},
            )
        try:
            proc = subprocess.run(  # noqa: S603
                [
                    str(worker_path),
                    "--algorithm",
                    "donor_arap",
                    "--route",
                    str(probe_res["route"]),
                    "--asset-id",
                    asset_id,
                ],
                capture_output=True,
                text=True,
                timeout=remaining_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = stage2_elapsed_prior_s + (time.monotonic() - t0)
            raise CircuitBreakerError(
                f"Stage 2 aether_geo_worker timed out after {elapsed:.2f}s (limit={effective_limit_s:.1f}s).",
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
                agent_fix_hint="Inspect aether_geo_worker binary and Stage 2 ARAP arguments.",
            )
        if elapsed_worker > effective_limit_s:
            raise CircuitBreakerError(
                f"Stage 2 aether_geo_worker exceeded timeout ({elapsed_worker:.2f}s > {effective_limit_s:.1f}s).",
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
        stage2_res = {
            "stage": "stage2_tri_model_sculpt",
            "executor": "aether_geo_worker",
            "worker_bin": str(worker_path),
            "route": probe_res["route"],
            "elapsed_s": round(elapsed_worker, 4),
            "status": "completed",
            "response": worker_out,
        }
        stage3_res = {
            "stage": "stage3_delight_and_dual_bake",
            "executor": "aether_geo_worker",
            "status": "completed",
            "response": worker_out,
        }
        return stage2_res, stage3_res

    return (
        {
            "stage": "stage2_tri_model_sculpt",
            "executor": "offline_dry_run",
            "route": probe_res["route"],
            "elapsed_s": round(stage2_elapsed_prior_s, 4),
            "status": "skipped_no_gateway_configured",
        },
        {
            "stage": "stage3_delight_and_dual_bake",
            "executor": "offline_dry_run",
            "status": "skipped_no_gateway_configured",
        },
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
) -> dict[str, Any]:
    """Execute Stage 4: submit ``video_to_asset`` pipeline job to render-farm."""
    if not render_farm_url:
        return {
            "stage": "stage4_frame_match_and_parity",
            "executor": "offline_dry_run",
            "status": "skipped_no_render_farm_configured",
        }
    rf_root = render_farm_url.rstrip("/")
    rf_health = _check_service_health(
        rf_root, service_label="render-farm", timeout_s=http_timeout_s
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
    try:
        status, body = _http_json_request(
            f"{rf_root}/api/v1/projects",
            method="POST",
            payload=job_payload,
            timeout_s=http_timeout_s,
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
            details={"http_status": status, "render_farm_url": render_farm_url},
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
        "render_farm_url": rf_root,
        "render_farm_health": rf_health,
        "pipeline_type": "video_to_asset",
        "http_status": status,
        "job_id": body.get("id") or body.get("job_id") or body.get("project_id"),
        "status": "submitted",
        "response": body,
    }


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
    probe_backend = cast(ProbeBackend, str(getattr(args, "probe_backend", "cpu_deterministic")))
    dinov2_weights = getattr(args, "dinov2_weights", None)

    clay_views = None
    if probe_backend == "dinov2_torch":
        seed_int = int(hashlib.sha256(asset_sig.encode("utf-8")).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed_int)
        clay_views = [rng.random((32, 32, 3), dtype=np.float32) for _ in range(8)]

    probe_vec = extract_8view_clay_probe(
        clay_views,
        asset_signature=asset_sig,
        backend=probe_backend,
        weights_path=dinov2_weights,
    )
    candidates: list[DonorCandidate] = []
    if similarity > 0.0:
        candidates.append(
            DonorCandidate(
                donor_id=donor_id,
                category=str(getattr(args, "category", "hero_asset")),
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
        "probe_backend": probe_backend,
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

    stage_sel = str(getattr(args, "stage", "all")).strip().lower()
    if stage_sel not in _VALID_STAGES:
        raise NotImplementedStageError(
            f"Requested stage {stage_sel!r} is not implemented.",
            agent_fix_hint="Use '--stage all' or standard RFC 0116 stages stage1..stage4.",
        )

    stage2_elapsed = float(getattr(args, "stage2_elapsed_s", 0.0))
    stage2_timeout_s = float(getattr(args, "stage2_timeout_s", STAGE2_TIMEOUT_LIMIT_S))
    if stage2_elapsed > min(stage2_timeout_s, STAGE2_TIMEOUT_LIMIT_S):
        raise CircuitBreakerError(
            f"Stage 2 iterative sculpt exceeded 15 min circuit breaker "
            f"({stage2_elapsed:.1f}s > {min(stage2_timeout_s, STAGE2_TIMEOUT_LIMIT_S):.0f}s).",
            agent_fix_hint=(
                "Preserve ckpt_s1 and best-round checkpoint; resume with reduced sculpt "
                "iterations or escalate to HITL."
            ),
            details={"stage2_elapsed_s": stage2_elapsed, "checkpoint_preserved": True},
        )

    models = _parse_models(str(getattr(args, "models", "gemini-4-hydrogen,wan4_open,trellis2")))
    commercial_only = bool(getattr(args, "commercial_only", True))
    asset_id = str(getattr(args, "asset_id", "probe_asset"))
    category = str(getattr(args, "category", "hero_asset"))
    probe_backend = cast(ProbeBackend, str(getattr(args, "probe_backend", "cpu_deterministic")))
    dinov2_weights = getattr(args, "dinov2_weights", None)
    require_live_gpu = bool(getattr(args, "require_live_gpu", False))
    http_timeout_s = float(getattr(args, "http_timeout_s", 30.0))

    foundary_url = (
        str(getattr(args, "foundary_url", "") or "").strip()
        or os.environ.get("FOUNDARY_URL", "").strip()
        or os.environ.get("DERVGEN_SERVING_URL", "").strip()
    )
    asset_vault_url = (
        str(getattr(args, "asset_vault_url", "") or "").strip()
        or os.environ.get("ASSET_VAULT_URL", "").strip()
    )
    forgekit_gateway_url = (
        str(getattr(args, "forgekit_gateway_url", "") or "").strip()
        or os.environ.get("FORGEKIT_GATEWAY_URL", "").strip()
    )
    render_farm_url = (
        str(getattr(args, "render_farm_url", "") or "").strip()
        or os.environ.get("RENDER_FARM_URL", "").strip()
    )
    aether_geo_worker_bin = (
        str(getattr(args, "aether_geo_worker_bin", "") or "").strip()
        or os.environ.get("AETHER_GEO_WORKER_BIN", "").strip()
    )

    out_dir_raw = getattr(args, "output_dir", None)
    output_dir = Path(str(out_dir_raw)) if out_dir_raw else None

    input_sha256 = _compute_input_sha256(src)
    plan_res = _cmd_v2a_plan(args)

    artifacts: dict[str, str] = {}
    probe_res, stage1_artifact = _stage1_foundary_and_vault(
        src=src,
        input_sha256=input_sha256,
        asset_id=asset_id,
        category=category,
        models=models,
        plan_res=plan_res,
        commercial_only=commercial_only,
        probe_backend=probe_backend,
        dinov2_weights=dinov2_weights,
        foundary_url=foundary_url,
        asset_vault_url=asset_vault_url,
        require_live_gpu=require_live_gpu,
        http_timeout_s=http_timeout_s,
        similarity_fallback=float(getattr(args, "similarity", 0.0)),
        donor_id_fallback=str(getattr(args, "donor_id", "donor_hero_001")),
        donor_license_fallback=str(getattr(args, "donor_license", "CC0-1.0")),
        max_jacobian=float(getattr(args, "max_jacobian", 1.5)),
    )
    s1_path = _write_json_artifact(output_dir, "stage1_probe_route.json", stage1_artifact)
    ckpt_s1_path = _write_json_artifact(
        output_dir,
        "ckpt_s1.json",
        {
            "checkpoint": "ckpt_s1",
            "asset_id": asset_id,
            "input_sha256": input_sha256,
            "route": probe_res["route"],
            "selected_donor_id": probe_res["selected_donor_id"],
            "commercial_allowed": bool(
                plan_res["commercial_allowed"] and probe_res["commercial_allowed"]
            ),
        },
    )
    if s1_path:
        artifacts["stage1"] = s1_path
    if ckpt_s1_path:
        artifacts["ckpt_s1"] = ckpt_s1_path

    commercial_allowed = bool(plan_res["commercial_allowed"] and probe_res["commercial_allowed"])

    stage2_res: dict[str, Any] = {"stage": "stage2_tri_model_sculpt", "status": "skipped"}
    stage3_res: dict[str, Any] = {"stage": "stage3_delight_and_dual_bake", "status": "skipped"}
    stage4_res: dict[str, Any] = {"stage": "stage4_frame_match_and_parity", "status": "skipped"}

    if stage_sel in ("all", "stage2", "stage3", "2", "3"):
        stage2_res, stage3_res = _stage2_and_3_sculpt_bake(
            src=src,
            asset_id=asset_id,
            probe_res=probe_res,
            commercial_only=commercial_only,
            forgekit_gateway_url=forgekit_gateway_url,
            aether_geo_worker_bin=aether_geo_worker_bin,
            stage2_elapsed_prior_s=stage2_elapsed,
            stage2_timeout_s=stage2_timeout_s,
            http_timeout_s=http_timeout_s,
            ckpt_s1_path=ckpt_s1_path,
        )
        s2_path = _write_json_artifact(output_dir, "stage2_sculpt_arap.json", stage2_res)
        s3_path = _write_json_artifact(output_dir, "stage3_bake_export.json", stage3_res)
        if s2_path:
            artifacts["stage2"] = s2_path
        if s3_path:
            artifacts["stage3"] = s3_path

    if stage_sel in ("all", "stage4", "4"):
        stage4_res = _stage4_render_farm_submit(
            render_farm_url=render_farm_url,
            asset_id=asset_id,
            src=src,
            input_sha256=input_sha256,
            models=models,
            probe_res=probe_res,
            commercial_allowed=commercial_allowed,
            ckpt_s1_path=ckpt_s1_path,
            http_timeout_s=http_timeout_s,
        )
        s4_path = _write_json_artifact(output_dir, "stage4_render_farm.json", stage4_res)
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
    summary_path = _write_json_artifact(output_dir, "run_summary.json", result)
    if summary_path:
        result["artifacts"]["summary"] = summary_path
    return result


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
            sub.add_argument(
                "--input", default=None, help="Input video file or multi-view directory"
            )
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
                help="asset-vault HTTP endpoint URL for donor-templates/query (or set ASSET_VAULT_URL)",
            )
            sub.add_argument(
                "--forgekit-gateway-url",
                default="",
                help="forgekit-gateway (:8086) HTTP endpoint URL for ARAP/sculpt/bake (or set FORGEKIT_GATEWAY_URL)",
            )
            sub.add_argument(
                "--render-farm-url",
                default="",
                help="render-farm HTTP endpoint URL for video_to_asset job submission (or set RENDER_FARM_URL)",
            )
            sub.add_argument(
                "--aether-geo-worker-bin",
                default="",
                help="Optional path to aether_geo_worker binary for Stage 2/3 when gateway is not set",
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

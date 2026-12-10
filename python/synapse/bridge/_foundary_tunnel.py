# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Environment resolution, bounded HTTP response reader, and StudioTunnel wire helpers."""

from __future__ import annotations

import json
import logging
import os
import urllib.parse
from typing import Any, Literal

from synapse.bridge._foundary_models import FoundaryJobStatus, FoundaryRequest

logger = logging.getLogger("synapse.bridge.foundary_client")

DEFAULT_ENDPOINT_CACHE_TTL_SECONDS: float = 60.0
DEFAULT_RETRY_BASE_DELAY_SECONDS: float = 0.5
DEFAULT_RETRY_MAX_DELAY_SECONDS: float = 8.0
DEFAULT_TUNNEL_POLL_INTERVAL_SECONDS: float = 0.5
MAX_TRACKED_TUNNEL_JOBS: int = 1024
DEFAULT_MAX_HTTP_RESPONSE_BYTES: int = 64 * 1024 * 1024
TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({502, 503, 504})


def resolve_env_with_legacy_fallback(canonical_key: str, legacy_key: str) -> str:
    """Read *canonical_key* first, falling back to deprecated *legacy_key* with a warning."""
    canonical_val = os.environ.get(canonical_key, "").strip()
    if canonical_val:
        return canonical_val
    legacy_val = os.environ.get(legacy_key, "").strip()
    if legacy_val:
        logger.warning(
            "Environment variable %s is deprecated; set canonical %s instead.",
            legacy_key,
            canonical_key,
        )
        return legacy_val
    return ""


def read_bounded_json_response(
    resp: Any,
    *,
    max_bytes: int = DEFAULT_MAX_HTTP_RESPONSE_BYTES,
    context: str = "Foundary HTTP response",
) -> Any:
    """Read a bounded HTTP response body and decode JSON, rejecting oversized payloads."""
    from synapse.errors import BackendUnavailableError

    limit = max(1, int(max_bytes))
    try:
        raw: bytes = resp.read(limit + 1)
    except TypeError:
        raw = resp.read()
    if len(raw) > limit:
        raise BackendUnavailableError(
            f"{context} exceeded maximum response size ({len(raw)} > {limit} bytes).",
            agent_fix_hint="Return a compact JSON payload or pass artifacts via CAS/presigned URL.",
        )
    return json.loads(raw.decode("utf-8"))


def parse_loopback_agent_endpoint(url: str) -> str | None:
    """Parse a Foundary StudioTunnel ``loopback://agent/{machine_id}`` URI."""
    from synapse.errors import ContractValidationError

    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme.lower() != "loopback":
        return None

    if parsed.netloc.lower() != "agent":
        raise ContractValidationError(
            f"Invalid loopback tunnel endpoint host in {url!r}: "
            "expected 'loopback://agent/{machine_id}'",
            agent_fix_hint=(
                "Foundary StudioTunnel endpoints must use 'loopback://agent/{machine_id}'."
            ),
        )
    if parsed.params or parsed.query or parsed.fragment:
        raise ContractValidationError(
            f"Loopback tunnel endpoint must not contain query, params, or fragment: {url!r}",
            agent_fix_hint="Provide a plain 'loopback://agent/{machine_id}' endpoint.",
        )

    raw_id = parsed.path.strip("/")
    machine_id = urllib.parse.unquote(raw_id)
    if (
        not raw_id
        or not machine_id
        or len(machine_id) > 128
        or "/" in raw_id
        or "/" in machine_id
        or "\\" in raw_id
        or "\\" in machine_id
        or raw_id in (".", "..")
        or machine_id in (".", "..")
        or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw_id)
        or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in machine_id)
    ):
        raise ContractValidationError(
            f"Invalid loopback tunnel machine_id in {url!r}",
            agent_fix_hint=(
                "Provide a valid single-segment machine_id in 'loopback://agent/{machine_id}'."
            ),
        )
    return machine_id


def parse_tunnel_job_status(
    payload: Any,
    *,
    fallback_job_id: str = "",
    fallback_service: str = "",
) -> FoundaryJobStatus:
    """Parse Foundary StudioTunnel ``api.Response{data: TunnelJob}`` into :class:`FoundaryJobStatus`."""
    from synapse.errors import BackendUnavailableError

    if not isinstance(payload, dict):
        raise BackendUnavailableError(
            "Foundary StudioTunnel returned a non-object JSON payload",
            agent_fix_hint="Verify Foundary server /api/v1/serving/tunnel response schema.",
        )

    raw_data = payload.get("data")
    if isinstance(raw_data, dict):
        job_data = raw_data
    elif "job_id" in payload or "status" in payload or "state" in payload:
        job_data = payload
    else:
        raise BackendUnavailableError(
            "Foundary StudioTunnel response missing 'data' job object",
            agent_fix_hint="Verify Foundary server /api/v1/serving/tunnel response envelope.",
        )

    job_id = str(job_data.get("job_id") or fallback_job_id).strip()
    if not job_id:
        raise BackendUnavailableError(
            "Foundary StudioTunnel response missing job_id",
            agent_fix_hint="Check Foundary StudioTunnel dispatch handler response.",
        )

    service = str(job_data.get("service") or fallback_service).strip()
    raw_state = str(job_data.get("state") or job_data.get("status") or "queued").strip().lower()
    state: Literal["queued", "running", "succeeded", "failed"]
    if raw_state in ("completed", "succeeded", "ok"):
        state = "succeeded"
    elif raw_state in ("failed", "error", "cancelled"):
        state = "failed"
    elif raw_state == "running":
        state = "running"
    else:
        state = "queued"

    raw_progress = job_data.get("progress")
    raw_pct = job_data.get("progress_pct")
    if isinstance(raw_progress, (int, float)) and not isinstance(raw_progress, bool):
        progress = max(0.0, min(1.0, float(raw_progress)))
    elif isinstance(raw_pct, (int, float)) and not isinstance(raw_pct, bool):
        progress = max(0.0, min(1.0, float(raw_pct) / 100.0))
    else:
        progress = 1.0 if state in ("succeeded", "failed") else 0.0

    raw_artifacts = job_data.get("artifacts")
    raw_outputs = job_data.get("outputs")
    if isinstance(raw_artifacts, dict):
        outputs: dict[str, Any] = dict(raw_artifacts)
    elif isinstance(raw_outputs, dict):
        outputs = dict(raw_outputs)
    else:
        outputs = {}

    error_message = str(job_data.get("error_message") or "")
    return FoundaryJobStatus(
        job_id=job_id,
        service=service,
        state=state,
        progress=progress,
        outputs=outputs,
        error_message=error_message,
    )


def build_tunnel_dispatch_body(request: FoundaryRequest) -> dict[str, Any]:
    """Build a Foundary ``TunnelDispatchRequest`` payload from *request*."""
    tunnel_params: dict[str, Any] = dict(request.params)
    if request.inputs:
        tunnel_params.setdefault("inputs", dict(request.inputs))

    raw_model_id = request.params.get("model_id")
    model_id = (
        raw_model_id.strip()
        if isinstance(raw_model_id, str) and raw_model_id.strip()
        else request.service
    )
    body: dict[str, Any] = {
        "service": request.service,
        "model_id": model_id,
        "params": tunnel_params,
    }
    if request.inputs:
        body["inputs"] = dict(request.inputs)

    raw_input_urls = request.inputs.get("input_urls") or request.params.get("input_urls")
    if isinstance(raw_input_urls, list) and all(isinstance(u, str) for u in raw_input_urls):
        body["input_urls"] = list(raw_input_urls)

    for key in ("output_put_url", "org_id", "colab_account"):
        val = request.params.get(key)
        if isinstance(val, str) and val.strip():
            body[key] = val.strip()

    raw_vram = request.params.get("required_vram_gb")
    if isinstance(raw_vram, int) and not isinstance(raw_vram, bool) and raw_vram > 0:
        body["required_vram_gb"] = raw_vram
    return body

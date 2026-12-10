"""Client models and transport for foundary container inference services.

The ``foundary`` container hosts heavyweight GPU inference services
(TRELLIS, Hunyuan3D, SAM2, GVHMR, Visual-JEV) behind a thin HTTP
endpoint.  Cohesive internals live in ``_foundary_models``,
``_foundary_tunnel``, and ``_foundary_transport`` (PR-M97-01).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from synapse.bridge._foundary_models import (
    CANONICAL_FOUNDARY_SERVICE_NAMES,
    DEPRECATED_FOUNDARY_SERVICE_NAMES,
    FOUNDARY_SERVICE_NAMES,
    FoundaryJobStatus,
    FoundaryRequest,
    FoundaryResponse,
    FoundaryServiceName,
    FoundaryTransport,
    MockFoundaryTransport,
)
from synapse.bridge._foundary_transport import HttpFoundaryTransport
from synapse.bridge._foundary_tunnel import (
    DEFAULT_ENDPOINT_CACHE_TTL_SECONDS as _DEFAULT_ENDPOINT_CACHE_TTL_SECONDS,
)
from synapse.bridge._foundary_tunnel import (
    DEFAULT_MAX_HTTP_RESPONSE_BYTES as _DEFAULT_MAX_HTTP_RESPONSE_BYTES,
)
from synapse.bridge._foundary_tunnel import (
    DEFAULT_RETRY_BASE_DELAY_SECONDS as _DEFAULT_RETRY_BASE_DELAY_SECONDS,
)
from synapse.bridge._foundary_tunnel import (
    DEFAULT_RETRY_MAX_DELAY_SECONDS as _DEFAULT_RETRY_MAX_DELAY_SECONDS,
)
from synapse.bridge._foundary_tunnel import (
    DEFAULT_TUNNEL_POLL_INTERVAL_SECONDS as _DEFAULT_TUNNEL_POLL_INTERVAL_SECONDS,
)
from synapse.bridge._foundary_tunnel import (
    MAX_TRACKED_TUNNEL_JOBS as _MAX_TRACKED_TUNNEL_JOBS,
)
from synapse.bridge._foundary_tunnel import (
    TRANSIENT_HTTP_CODES as _TRANSIENT_HTTP_CODES,
)
from synapse.bridge._foundary_tunnel import (
    parse_loopback_agent_endpoint as _parse_loopback_agent_endpoint,
)
from synapse.bridge._foundary_tunnel import (
    parse_tunnel_job_status as _parse_tunnel_job_status,
)
from synapse.bridge._foundary_tunnel import (
    read_bounded_json_response as _read_bounded_json_response,
)
from synapse.bridge._foundary_tunnel import (
    resolve_env_with_legacy_fallback as _resolve_env_with_legacy_fallback,
)

logger = logging.getLogger(__name__)

_MAX_FOUNDARY_NDARRAY_BYTES = 256 * 1024 * 1024


def encode_foundary_ndarray(arr: Any) -> dict[str, Any]:
    """Encode a NumPy ndarray cleanly for ``dervgen_serving`` HTTP JSON requests."""
    from synapse.bridge.wire_codec import encode_wire_ndarray

    return encode_wire_ndarray(arr)


def decode_foundary_ndarray(
    value: Any,
    *,
    dtype: Any = None,
    max_bytes: int = _MAX_FOUNDARY_NDARRAY_BYTES,
) -> Any:
    """Decode either a compact ``encode_foundary_ndarray`` dict or raw nested list."""
    from synapse.bridge.wire_codec import decode_wire_ndarray

    return decode_wire_ndarray(value, dtype=dtype, max_bytes=max_bytes)


class FoundaryClient:
    """High-level ergonomic client for foundary container and LLM inference services."""

    def __init__(self, transport: FoundaryTransport | None = None) -> None:
        self.transport: FoundaryTransport = transport or HttpFoundaryTransport()

    def list_serving_recipes(
        self,
        rfc: str = "RFC-0060",
        role: str = "",
    ) -> list[dict[str, Any]]:
        """List Foundary serving recipes filtered by optional RFC anchor and role."""
        return self.transport.list_serving_recipes(rfc=rfc, role=role)

    def resolve_service_endpoint(self, service: str) -> str:
        """Resolve serving data-plane URL for *service*."""
        return self.transport.resolve_service_endpoint(service)

    def infer(
        self,
        service: FoundaryServiceName,
        inputs: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        *,
        job_id: str = "",
        async_mode: bool = False,
        timeout_seconds: float = 300.0,
    ) -> FoundaryResponse:
        """Execute synchronous or polled-async inference against *service*."""
        from synapse.errors import BackendUnavailableError

        req = FoundaryRequest(
            service=service,
            job_id=job_id,
            inputs=inputs or {},
            params=params or {},
        )
        if async_mode:
            status = self.transport.submit_job(req)
            if status.state == "succeeded":
                return FoundaryResponse(
                    status="ok",
                    service=status.service or service,
                    outputs=status.outputs,
                )
            if status.state == "failed":
                raise BackendUnavailableError(
                    f"Foundary async job '{status.job_id}' ({service}) failed: "
                    f"{status.error_message or 'unknown error'}",
                    agent_fix_hint="Inspect foundary container job logs and GPU VRAM.",
                )
            return self.transport.wait_for_job(
                status.job_id,
                service=service,
                timeout_seconds=timeout_seconds,
            )
        return self.transport.submit(req)


__all__ = [
    "CANONICAL_FOUNDARY_SERVICE_NAMES",
    "DEPRECATED_FOUNDARY_SERVICE_NAMES",
    "FOUNDARY_SERVICE_NAMES",
    "_DEFAULT_ENDPOINT_CACHE_TTL_SECONDS",
    "_DEFAULT_MAX_HTTP_RESPONSE_BYTES",
    "_DEFAULT_RETRY_BASE_DELAY_SECONDS",
    "_DEFAULT_RETRY_MAX_DELAY_SECONDS",
    "_DEFAULT_TUNNEL_POLL_INTERVAL_SECONDS",
    "_MAX_FOUNDARY_NDARRAY_BYTES",
    "_MAX_TRACKED_TUNNEL_JOBS",
    "_TRANSIENT_HTTP_CODES",
    "FoundaryClient",
    "FoundaryJobStatus",
    "FoundaryRequest",
    "FoundaryResponse",
    "FoundaryServiceName",
    "FoundaryTransport",
    "HttpFoundaryTransport",
    "MockFoundaryTransport",
    "_parse_loopback_agent_endpoint",
    "_parse_tunnel_job_status",
    "_read_bounded_json_response",
    "_resolve_env_with_legacy_fallback",
    "decode_foundary_ndarray",
    "encode_foundary_ndarray",
    "logger",
    "time",
]

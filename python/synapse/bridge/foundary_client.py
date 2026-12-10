"""Client models and transport for foundary container inference services.

The ``foundary`` container hosts heavyweight GPU inference services
(TRELLIS, Hunyuan3D, SAM2, GVHMR, Visual-JEV) behind a thin HTTP
endpoint.  This module defines the Pydantic request/response envelope
models and two transport implementations:

- :class:`MockFoundaryTransport` — returns dummy success for testing.
- :class:`HttpFoundaryTransport` — live HTTP transport for foundary container
  endpoints; raises :class:`~synapse.errors.BackendUnavailableError` when
  invoked without a configured/reachable endpoint.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Request / Response models
# -----------------------------------------------------------------------


# Canonical 41 services aligned 1:1 with dervgen_serving.schemas.SERVING_SERVICES
CANONICAL_FOUNDARY_SERVICE_NAMES: tuple[str, ...] = (
    # Legacy RFC 0060 / 0093 / 0094 services (12)
    "sam2",
    "human_parsing",
    "trellis",
    "wham",
    "unirig",
    "gvhmr",
    "hamer",
    "smirk",
    "multi_hmr",
    "buddi",
    "mv_adapter",
    "decloth",
    # RFC 0099 Web 3D Studio multi-model superset (8)
    "flux",
    "instantmesh",
    "triposg",
    "trellis2",
    "hunyuan3d",
    "dust3r_sam2",
    "composable_human",
    "mv_adapter_iclight",
    # SYN-RFC-0072 Facial PBR Texture Reconstruction services (6)
    "face_parsing",
    "face_flame_fit",
    "face_gnm_fit",
    "face_delight_iclight",
    "face_uv_inpaint",
    "face_pbr_decompose",
    # RFC 0116 / PLAN-0196 Video-to-Asset & commercial-safe alternatives (7)
    "wan4_open",
    "vdm_upscaler_8k",
    "diffusion_renderer",
    "gvhmr_motion",
    "delight_open",
    "open_delight",
    "wham_comm",
    # SYN-RFC-0073 / RFC 0120 Couture & Video Motion Extraction (2)
    "couture_synth",
    "motion_extract",
    # RFC 0124 OmniMorph commercial & research-eval services (3)
    "face_landmark_ba",
    "dinov2_embed",
    "arcface_r100",
    # SYN-RFC-0075 Tencent HY-Motion 1.0 Text-to-Motion services (2)
    "hy_motion_1_0",
    "hy_motion_1_0_lite",
    # RFC 0129 Split-Plane photo-guided face morph edit (1)
    "face_morph_edit",
)

# Deprecated / legacy aliases retained only for backward-compatible contract parsing
DEPRECATED_FOUNDARY_SERVICE_NAMES: tuple[str, ...] = (
    "cotracker",
    "megasam",
    "depth_anything",
    "visual_jev",
    "delight",
    "wan",
    "sdxl",
    "dust3r",
    "metric3d",
    "intrinsic_image",
)

FOUNDARY_SERVICE_NAMES: tuple[str, ...] = (
    CANONICAL_FOUNDARY_SERVICE_NAMES + DEPRECATED_FOUNDARY_SERVICE_NAMES
)

FoundaryServiceName = Literal[
    # Canonical 41 dervgen_serving services
    "sam2",
    "human_parsing",
    "trellis",
    "wham",
    "unirig",
    "gvhmr",
    "hamer",
    "smirk",
    "multi_hmr",
    "buddi",
    "mv_adapter",
    "decloth",
    "flux",
    "instantmesh",
    "triposg",
    "trellis2",
    "hunyuan3d",
    "dust3r_sam2",
    "composable_human",
    "mv_adapter_iclight",
    "face_parsing",
    "face_flame_fit",
    "face_gnm_fit",
    "face_delight_iclight",
    "face_uv_inpaint",
    "face_pbr_decompose",
    "wan4_open",
    "vdm_upscaler_8k",
    "diffusion_renderer",
    "gvhmr_motion",
    "delight_open",
    "open_delight",
    "wham_comm",
    "couture_synth",
    "motion_extract",
    "face_landmark_ba",
    "dinov2_embed",
    "arcface_r100",
    "hy_motion_1_0",
    "hy_motion_1_0_lite",
    "face_morph_edit",
    "cotracker",
    "megasam",
    "depth_anything",
    "visual_jev",
    "delight",
    "wan",
    "sdxl",
    "dust3r",
    "metric3d",
    "intrinsic_image",
]


class FoundaryRequest(BaseModel):
    """Base request model for foundary services.

    Attributes:
        service: Name of the target inference service.
        job_id: Opaque job identifier assigned by the upstream scheduler.
        inputs: Arbitrary input payload (paths, arrays, etc.).
        params: Service-specific hyper-parameters.
    """

    service: FoundaryServiceName
    job_id: str = ""
    inputs: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)


class FoundaryResponse(BaseModel):
    """Base response model from foundary services.

    Attributes:
        status: ``"ok"`` or ``"error"``.
        service: Echo of the service name from the request.
        outputs: Arbitrary output payload.
        error_message: Human-readable error description (empty on success).
        elapsed_seconds: Wall-clock inference time in seconds.
    """

    status: Literal["ok", "error"] = "ok"
    service: str = ""
    outputs: dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""
    elapsed_seconds: float = 0.0


class FoundaryJobStatus(BaseModel):
    """Async job status descriptor for foundary container inference."""

    job_id: str
    service: str
    state: Literal["queued", "running", "succeeded", "failed"] = "queued"
    progress: float = 0.0
    outputs: dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""


# -----------------------------------------------------------------------
# Abstract transport
# -----------------------------------------------------------------------


class FoundaryTransport(ABC):
    """Abstract transport for communicating with foundary services."""

    @abstractmethod
    def submit(self, request: FoundaryRequest) -> FoundaryResponse:
        """Submit a request and return the response.

        Args:
            request: Validated :class:`FoundaryRequest`.

        Returns:
            A :class:`FoundaryResponse` with status and outputs.
        """

    def submit_job(self, request: FoundaryRequest) -> FoundaryJobStatus:
        """Submit an asynchronous inference job (default wraps synchronous :meth:`submit`)."""
        resp = self.submit(request)
        jid = request.job_id or f"job_{request.service}"
        if resp.status == "error":
            return FoundaryJobStatus(
                job_id=jid,
                service=request.service,
                state="failed",
                progress=1.0,
                outputs=resp.outputs,
                error_message=resp.error_message,
            )
        return FoundaryJobStatus(
            job_id=jid,
            service=request.service,
            state="succeeded",
            progress=1.0,
            outputs=resp.outputs,
        )

    def poll_job(self, job_id: str, service: str = "") -> FoundaryJobStatus:
        """Query current state of an asynchronous inference job.

        Subclasses must implement real status polling rather than silently
        returning a synthetic ``succeeded`` status.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.poll_job(job_id={job_id!r}, service={service!r}) "
            "is not implemented."
        )

    def wait_for_job(
        self,
        job_id: str,
        service: str = "",
        *,
        timeout_seconds: float = 300.0,
        poll_interval_seconds: float = 0.5,
    ) -> FoundaryResponse:
        """Poll an async job until completion or raise ``BackendUnavailableError`` (exit 30)."""
        from synapse.errors import BackendUnavailableError

        deadline = time.monotonic() + max(0.0, timeout_seconds)
        delay = max(0.01, poll_interval_seconds)
        while True:
            status = self.poll_job(job_id, service=service)
            if status.state == "succeeded":
                return FoundaryResponse(
                    status="ok",
                    service=status.service or service,
                    outputs=status.outputs,
                )
            if status.state == "failed":
                raise BackendUnavailableError(
                    f"Foundary async job '{job_id}' ({service}) failed: "
                    f"{status.error_message or 'unknown error'}",
                    agent_fix_hint="Inspect foundary container job logs and GPU VRAM.",
                )
            if time.monotonic() >= deadline:
                raise BackendUnavailableError(
                    f"Timed out waiting for foundary job '{job_id}' ({service}) "
                    f"after {timeout_seconds:.1f}s.",
                    agent_fix_hint="Increase timeout_seconds or inspect foundary worker queue.",
                )
            time.sleep(min(delay, max(0.01, deadline - time.monotonic())))
            delay = min(delay * 1.5, 5.0)

    def list_serving_recipes(
        self,
        rfc: str = "RFC-0060",
        role: str = "",
    ) -> list[dict[str, Any]]:
        """Query registered serving recipes filtered by optional RFC anchor and role."""
        _ = (rfc, role)
        return []

    def resolve_service_endpoint(self, service: str) -> str:
        """Resolve data-plane base URL for *service*."""
        _ = service
        return ""


# -----------------------------------------------------------------------
# Mock transport — testing only
# -----------------------------------------------------------------------


class MockFoundaryTransport(FoundaryTransport):
    """Mock transport that returns dummy successful responses.

    Args:
        latency_seconds: Simulated latency echoed in
            :attr:`FoundaryResponse.elapsed_seconds`.
    """

    def __init__(self, latency_seconds: float = 0.0) -> None:
        self._latency = latency_seconds
        self._jobs: dict[str, FoundaryJobStatus] = {}

    def submit(self, request: FoundaryRequest) -> FoundaryResponse:
        """Return a synthetic ``ok`` response with ``{"mock": True}``."""
        return FoundaryResponse(
            status="ok",
            service=request.service,
            outputs={"mock": True},
            elapsed_seconds=self._latency,
        )

    def submit_job(self, request: FoundaryRequest) -> FoundaryJobStatus:
        """Simulate async job submission and cache completion payload."""
        resp = self.submit(request)
        jid = request.job_id or f"mock_{request.service}_{len(self._jobs) + 1}"
        st = FoundaryJobStatus(
            job_id=jid,
            service=request.service,
            state="succeeded" if resp.status == "ok" else "failed",
            progress=1.0,
            outputs=resp.outputs,
            error_message=resp.error_message,
        )
        self._jobs[jid] = st
        return st

    def poll_job(self, job_id: str, service: str = "") -> FoundaryJobStatus:
        """Return cached mock job status."""
        if job_id in self._jobs:
            return self._jobs[job_id]
        return FoundaryJobStatus(
            job_id=job_id,
            service=service,
            state="succeeded",
            progress=1.0,
            outputs={"mock": True},
        )

    def list_serving_recipes(
        self,
        rfc: str = "RFC-0060",
        role: str = "",
    ) -> list[dict[str, Any]]:
        """Return built-in Foundary serving recipe metadata for offline tests."""
        catalog: list[dict[str, Any]] = [
            {"id": "sam2", "role": "segmentation", "rfc_anchor": "RFC-0060", "engine": "container"},
            {"id": "dust3r", "role": "sfm", "rfc_anchor": "RFC-0060", "engine": "container"},
            {"id": "metric3d-v2", "role": "depth", "rfc_anchor": "RFC-0060", "engine": "container"},
            {
                "id": "cotracker3",
                "role": "tracking",
                "rfc_anchor": "RFC-0060",
                "engine": "container",
            },
            {"id": "wham", "role": "mocap", "rfc_anchor": "RFC-0060", "engine": "container"},
            {"id": "trellis", "role": "gen3d", "rfc_anchor": "RFC-0060", "engine": "container"},
            {
                "id": "intrinsic-image",
                "role": "intrinsic",
                "rfc_anchor": "RFC-0060",
                "engine": "container",
            },
            {"id": "deepseek-r1", "role": "planner", "rfc_anchor": "RFC-0053", "engine": "vllm"},
            {"id": "deepseek-v3", "role": "actor", "rfc_anchor": "RFC-0053", "engine": "vllm"},
            {"id": "qwen2.5-vl-72b", "role": "critic", "rfc_anchor": "RFC-0053", "engine": "vllm"},
            {
                "id": "qwen2.5-vl-7b",
                "role": "critic_lite",
                "rfc_anchor": "RFC-0053",
                "engine": "vllm",
            },
        ]
        rfc_norm = rfc.strip().upper()
        role_norm = role.strip().lower()
        return [
            item
            for item in catalog
            if (not rfc_norm or item["rfc_anchor"].upper() == rfc_norm)
            and (not role_norm or item["role"].lower() == role_norm)
        ]

    def resolve_service_endpoint(self, service: str) -> str:
        """Return synthetic mock endpoint URL for tests."""
        return f"mock://foundary/{service}"


# -----------------------------------------------------------------------
# HTTP transport — live foundary container endpoint
# -----------------------------------------------------------------------

_DEFAULT_ENDPOINT_CACHE_TTL_SECONDS: float = 60.0
_DEFAULT_RETRY_BASE_DELAY_SECONDS: float = 0.5
_DEFAULT_RETRY_MAX_DELAY_SECONDS: float = 8.0
_DEFAULT_TUNNEL_POLL_INTERVAL_SECONDS: float = 0.5
_MAX_TRACKED_TUNNEL_JOBS: int = 1024
_TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({502, 503, 504})


def _resolve_env_with_legacy_fallback(canonical_key: str, legacy_key: str) -> str:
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


def _parse_loopback_agent_endpoint(url: str) -> str | None:
    """Parse a Foundary StudioTunnel ``loopback://agent/{machine_id}`` URI.

    Returns the extracted ``machine_id`` if *url* uses the ``loopback`` scheme,
    or ``None`` for non-loopback schemes (e.g. ``http://`` / ``https://``).

    Raises:
        ContractValidationError: If *url* uses the ``loopback`` scheme with an
            invalid host, query/fragment, traversal segment, or malformed machine ID.
    """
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


def _parse_tunnel_job_status(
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


class HttpFoundaryTransport(FoundaryTransport):
    """Dual-plane HTTP transport for Foundary control plane and ``dervgen_serving`` data plane.

    Control-plane endpoints (``/api/v1/serving/recipes``, ``/api/v1/serving/endpoints/{service}``,
    and StudioTunnel routes ``/api/v1/serving/tunnel/{machine_id}/dispatch`` and
    ``/api/v1/serving/tunnel/jobs/{job_id}``) are addressed via ``control_url`` or canonical
    ``FOUNDRY_URL`` (falling back to deprecated ``FOUNDARY_URL``). Data-plane inference routes
    (``/v1/{service}``, ``/v1/{service}/jobs``, ``/v1/jobs/{job_id}``) are addressed via
    ``serving_url``, ``DERVGEN_SERVING_URL``, or dynamically discovered from the Foundary
    control plane. For backwards compatibility, explicit ``base_url`` populates both planes
    when dedicated URLs are omitted.
    """

    def __init__(
        self,
        base_url: str = "",
        timeout_seconds: float = 300.0,
        max_retries: int = 3,
        allow_loopback: bool = False,
        *,
        control_url: str = "",
        serving_url: str = "",
        auth_token: str = "",
        endpoint_cache_ttl_seconds: float = _DEFAULT_ENDPOINT_CACHE_TTL_SECONDS,
        tunnel_poll_interval_seconds: float = _DEFAULT_TUNNEL_POLL_INTERVAL_SECONDS,
        retry_base_delay_seconds: float = _DEFAULT_RETRY_BASE_DELAY_SECONDS,
        retry_max_delay_seconds: float = _DEFAULT_RETRY_MAX_DELAY_SECONDS,
    ) -> None:
        self._allow_loopback = allow_loopback
        env_serving = os.environ.get("DERVGEN_SERVING_URL", "").strip()

        resolved_control = control_url.strip() or base_url.strip()
        if not resolved_control:
            resolved_control = _resolve_env_with_legacy_fallback("FOUNDRY_URL", "FOUNDARY_URL")

        if serving_url.strip():
            resolved_serving = serving_url.strip()
        elif base_url.strip():
            resolved_serving = base_url.strip()
        else:
            resolved_serving = env_serving

        if resolved_control:
            self._validate_url(resolved_control)
        if resolved_serving:
            self._validate_endpoint_url(resolved_serving)

        self._control_url = resolved_control.rstrip("/")
        self._serving_url = resolved_serving.rstrip("/")
        self._base_url = self._serving_url or self._control_url

        resolved_token = (
            auth_token.strip() or os.environ.get("DERVGEN_SERVING_AUTH_TOKEN", "").strip()
        )
        if not resolved_token:
            resolved_token = _resolve_env_with_legacy_fallback(
                "FOUNDRY_API_TOKEN", "FOUNDARY_API_TOKEN"
            )
        self._auth_token = resolved_token

        self._timeout = timeout_seconds
        self._max_retries = max(1, int(max_retries))
        self._retry_base_delay = max(0.0, float(retry_base_delay_seconds))
        self._retry_max_delay = max(self._retry_base_delay, float(retry_max_delay_seconds))
        self._endpoint_cache_ttl = max(0.0, float(endpoint_cache_ttl_seconds))
        self._tunnel_poll_interval = max(0.01, float(tunnel_poll_interval_seconds))
        self._endpoint_cache: dict[str, tuple[str, float]] = {}
        self._tunnel_jobs: dict[str, str] = {}

    def _validate_url(self, url: str) -> None:
        from synapse.bridge.http_security import validate_safe_url

        if self._allow_loopback:
            validate_safe_url(url, allow_loopback=True)
        else:
            validate_safe_url(url)

    def _validate_endpoint_url(self, url: str) -> str | None:
        """Validate *url* as either a StudioTunnel ``loopback://agent/{id}`` or safe HTTP(S) URL.

        Returns the parsed tunnel ``machine_id`` for loopback tunnel endpoints, or ``None``
        for direct ``http://`` / ``https://`` endpoints.
        """
        machine_id = _parse_loopback_agent_endpoint(url)
        if machine_id is not None:
            return machine_id
        self._validate_url(url)
        return None

    def _open_url(self, req: Any, *, timeout: float | None = None) -> Any:
        from synapse.bridge.http_security import safe_urlopen

        eff_timeout = self._timeout if timeout is None else timeout
        if self._allow_loopback:
            return safe_urlopen(req, timeout=eff_timeout, allow_loopback=True)
        return safe_urlopen(req, timeout=eff_timeout)

    def _control_headers(self) -> dict[str, str]:
        from synapse.telemetry import TraceContext

        headers: dict[str, str] = dict(TraceContext.current().to_headers())
        if self._auth_token:
            headers["Authorization"] = f"Bearer {self._auth_token}"
        return headers

    def _data_headers(self, *, payload: bytes | None = None) -> dict[str, str]:
        """Build data-plane headers carrying Authorization, TraceContext, and Idempotency-Key."""
        headers = self._control_headers()
        if payload is not None:
            headers["Content-Type"] = "application/json"
            headers["Idempotency-Key"] = hashlib.sha256(payload).hexdigest()
        return headers

    def _retry_delay(self, attempt: int) -> float:
        factor = float(2 ** max(0, attempt))
        return min(self._retry_base_delay * factor, self._retry_max_delay)

    def _get_cached_endpoint(self, svc_key: str) -> str | None:
        entry = self._endpoint_cache.get(svc_key)
        if entry is None:
            return None
        endpoint_url, expires_at = entry
        if time.monotonic() >= expires_at:
            self._endpoint_cache.pop(svc_key, None)
            return None
        return endpoint_url

    def _set_cached_endpoint(self, svc_key: str, endpoint_url: str) -> None:
        if self._endpoint_cache_ttl > 0.0:
            self._endpoint_cache[svc_key] = (
                endpoint_url,
                time.monotonic() + self._endpoint_cache_ttl,
            )

    def _invalidate_cached_endpoint(self, service: str = "", endpoint_url: str = "") -> None:
        svc_key = service.strip().lower()
        if svc_key:
            self._endpoint_cache.pop(svc_key, None)
        if endpoint_url:
            stale_keys = [
                key for key, (ep, _) in self._endpoint_cache.items() if ep == endpoint_url
            ]
            for key in stale_keys:
                self._endpoint_cache.pop(key, None)

    def _first_valid_cached_endpoint(self) -> str:
        now = time.monotonic()
        expired = [key for key, (_, exp) in self._endpoint_cache.items() if now >= exp]
        for key in expired:
            self._endpoint_cache.pop(key, None)
        for endpoint_url, _ in self._endpoint_cache.values():
            return endpoint_url
        return ""

    @staticmethod
    def _should_invalidate_cache(exc: Exception) -> bool:
        if isinstance(exc, urllib.error.HTTPError):
            return exc.code == 404 or 500 <= exc.code < 600
        return isinstance(
            exc,
            (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException),
        )

    def _track_tunnel_job(self, job_id: str, service: str) -> None:
        if len(self._tunnel_jobs) >= _MAX_TRACKED_TUNNEL_JOBS:
            oldest = next(iter(self._tunnel_jobs))
            self._tunnel_jobs.pop(oldest, None)
        self._tunnel_jobs[job_id] = service

    def _get_json_with_retry(
        self,
        url: str,
        *,
        headers: dict[str, str],
        error_context: str,
        agent_fix_hint: str,
        invalidate_service: str = "",
        invalidate_endpoint: str = "",
    ) -> Any:
        """Execute an idempotent HTTP GET returning parsed JSON with bounded exponential backoff."""
        from synapse.errors import BackendUnavailableError, ContractValidationError

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            req = urllib.request.Request(url, headers=dict(headers), method="GET")
            try:
                with self._open_url(req) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except ContractValidationError:
                raise
            except urllib.error.HTTPError as exc:
                last_error = exc
                if (invalidate_service or invalidate_endpoint) and self._should_invalidate_cache(
                    exc
                ):
                    self._invalidate_cached_endpoint(invalidate_service, invalidate_endpoint)
                if exc.code in _TRANSIENT_HTTP_CODES and attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay(attempt))
                    continue
                raise BackendUnavailableError(
                    f"{error_context}: HTTP {exc.code} {exc.reason}",
                    agent_fix_hint=agent_fix_hint,
                ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                http.client.HTTPException,
            ) as exc:
                last_error = exc
                if invalidate_service or invalidate_endpoint:
                    self._invalidate_cached_endpoint(invalidate_service, invalidate_endpoint)
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay(attempt))
                    continue
                raise BackendUnavailableError(
                    f"{error_context}: {exc}",
                    agent_fix_hint=agent_fix_hint,
                ) from exc
            except Exception as exc:
                raise BackendUnavailableError(
                    f"{error_context}: {exc}",
                    agent_fix_hint=agent_fix_hint,
                ) from exc

        raise BackendUnavailableError(
            f"{error_context} after {self._max_retries} attempts: {last_error}",
            agent_fix_hint=agent_fix_hint,
        )

    def _build_tunnel_dispatch_body(self, request: FoundaryRequest) -> dict[str, Any]:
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

    def _dispatch_tunnel_job(
        self,
        machine_id: str,
        request: FoundaryRequest,
        *,
        endpoint_url: str = "",
    ) -> FoundaryJobStatus:
        """Dispatch an inference job via Foundary StudioTunnel."""
        from synapse.errors import BackendUnavailableError, ContractValidationError

        ctrl = self._control_url
        if not ctrl:
            raise BackendUnavailableError(
                "Foundary control-plane HTTP endpoint not configured for StudioTunnel dispatch",
                agent_fix_hint="Set FOUNDRY_URL (or control_url) to dispatch loopback://agent jobs.",
            )
        self._validate_url(ctrl)

        encoded_mid = urllib.parse.quote(machine_id, safe="")
        url = f"{ctrl}/api/v1/serving/tunnel/{encoded_mid}/dispatch"
        payload = json.dumps(self._build_tunnel_dispatch_body(request)).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers=self._data_headers(payload=payload),
            method="POST",
        )
        try:
            with self._open_url(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except ContractValidationError:
            raise
        except Exception as exc:
            if self._should_invalidate_cache(exc):
                self._invalidate_cached_endpoint(request.service, endpoint_url)
            raise BackendUnavailableError(
                f"Failed to dispatch StudioTunnel job to {url}: {exc}",
                agent_fix_hint=(
                    "Verify Foundary control-plane reachability and that tunnel worker "
                    f"'{machine_id}' is online."
                ),
            ) from exc

        status = _parse_tunnel_job_status(
            data,
            fallback_job_id=request.job_id,
            fallback_service=request.service,
        )
        self._track_tunnel_job(status.job_id, request.service)
        return status

    def _poll_tunnel_job(
        self,
        job_id: str,
        service: str = "",
        *,
        endpoint_url: str = "",
    ) -> FoundaryJobStatus:
        """Poll a StudioTunnel job via ``GET /api/v1/serving/tunnel/jobs/{job_id}``."""
        from synapse.errors import BackendUnavailableError

        ctrl = self._control_url
        if not ctrl:
            raise BackendUnavailableError(
                "Foundary control-plane HTTP endpoint not configured for StudioTunnel polling",
                agent_fix_hint="Set FOUNDRY_URL (or control_url) to poll StudioTunnel jobs.",
            )
        self._validate_url(ctrl)

        encoded_jid = urllib.parse.quote(job_id, safe="")
        url = f"{ctrl}/api/v1/serving/tunnel/jobs/{encoded_jid}"
        payload = self._get_json_with_retry(
            url,
            headers=self._control_headers(),
            error_context=f"Failed to poll StudioTunnel job '{job_id}' at {url}",
            agent_fix_hint="Check Foundary StudioTunnel server health and worker connectivity.",
            invalidate_service=service,
            invalidate_endpoint=endpoint_url,
        )
        return _parse_tunnel_job_status(
            payload,
            fallback_job_id=job_id,
            fallback_service=service,
        )

    def is_available(self) -> bool:
        """Check whether either data-plane ``/healthz`` or control-plane discovery responds."""
        candidates: list[str] = []
        if self._serving_url and _parse_loopback_agent_endpoint(self._serving_url) is None:
            candidates.extend([f"{self._serving_url}/healthz", self._serving_url])
        elif self._control_url:
            candidates.extend(
                [
                    f"{self._control_url}/healthz",
                    f"{self._control_url}/api/v1/serving/recipes",
                ]
            )
        else:
            return False

        for url in candidates:
            try:
                self._validate_url(url)
                req = urllib.request.Request(
                    url,
                    headers=self._control_headers() if "/api/v1/" in url else {},
                    method="GET",
                )
                with self._open_url(req, timeout=3.0) as resp:
                    if resp.status in (200, 204):
                        return True
            except urllib.error.HTTPError as exc:
                if exc.code in (200, 204, 405):
                    return True
            except Exception:
                continue
        return False

    def resolve_service_endpoint(self, service: str) -> str:
        """Resolve data-plane base URL via ``DERVGEN_SERVING_URL`` or control-plane lookup."""
        from synapse.errors import BackendUnavailableError

        if self._serving_url:
            self._validate_endpoint_url(self._serving_url)
            return self._serving_url

        svc_key = service.strip().lower()
        cached = self._get_cached_endpoint(svc_key)
        if cached:
            self._validate_endpoint_url(cached)
            return cached

        if not self._control_url:
            raise BackendUnavailableError(
                "Foundary HTTP endpoint not configured",
                agent_fix_hint=(
                    "Set FOUNDRY_URL (control plane) or DERVGEN_SERVING_URL (data plane), "
                    "or use MockFoundaryTransport for testing."
                ),
            )

        self._validate_url(self._control_url)
        encoded_svc = urllib.parse.quote(svc_key, safe="")
        lookup_url = f"{self._control_url}/api/v1/serving/endpoints/{encoded_svc}"
        payload = self._get_json_with_retry(
            lookup_url,
            headers=self._control_headers(),
            error_context=f"Failed to resolve serving endpoint for '{service}' at {lookup_url}",
            agent_fix_hint=(
                "Ensure a healthy serving workload for this service exists in Foundary "
                "or configure DERVGEN_SERVING_URL."
            ),
        )

        data = payload.get("data") if isinstance(payload, dict) else None
        endpoint_url = ""
        if isinstance(data, dict):
            raw_ep = data.get("endpoint_url")
            if isinstance(raw_ep, str) and raw_ep.strip():
                endpoint_url = raw_ep.strip().rstrip("/")
            else:
                eps = data.get("endpoints")
                if isinstance(eps, list) and eps and isinstance(eps[0], dict):
                    ep_val = eps[0].get("endpoint_url")
                    if isinstance(ep_val, str):
                        endpoint_url = ep_val.strip().rstrip("/")

        if not endpoint_url:
            raise BackendUnavailableError(
                f"Control plane {lookup_url} returned no healthy endpoint_url for '{service}'.",
                agent_fix_hint="Deploy/wake serving recipe or set DERVGEN_SERVING_URL.",
            )

        # Strict validation: allow StudioTunnel loopback://agent/{id} or SSRF-safe HTTP(S) URL
        self._validate_endpoint_url(endpoint_url)
        self._set_cached_endpoint(svc_key, endpoint_url)
        return endpoint_url

    def submit(self, request: FoundaryRequest) -> FoundaryResponse:
        """Submit a request to data-plane ``POST /v1/{service}`` or StudioTunnel."""
        from synapse.errors import BackendUnavailableError, ContractValidationError

        data_base = self.resolve_service_endpoint(request.service)
        machine_id = self._validate_endpoint_url(data_base)
        if machine_id is not None:
            status = self._dispatch_tunnel_job(machine_id, request, endpoint_url=data_base)
            if status.state == "succeeded":
                return FoundaryResponse(
                    status="ok",
                    service=status.service or request.service,
                    outputs=status.outputs,
                )
            if status.state == "failed":
                raise BackendUnavailableError(
                    f"Foundary tunnel job '{status.job_id}' ({request.service}) failed: "
                    f"{status.error_message or 'unknown error'}",
                    agent_fix_hint="Inspect Foundary StudioTunnel worker logs and GPU VRAM.",
                )
            return self.wait_for_job(
                status.job_id,
                service=request.service,
                timeout_seconds=self._timeout,
                poll_interval_seconds=self._tunnel_poll_interval,
            )

        encoded_svc = urllib.parse.quote(request.service, safe="")
        url = f"{data_base}/v1/{encoded_svc}"
        payload = request.model_dump_json().encode("utf-8")
        headers = self._data_headers(payload=payload)

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            req = urllib.request.Request(
                url,
                data=payload,
                headers=dict(headers),
                method="POST",
            )
            try:
                with self._open_url(req) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    resp_obj = FoundaryResponse.model_validate(data)
                    if resp_obj.status == "error":
                        raise BackendUnavailableError(
                            f"Foundary service '{request.service}' reported error: "
                            f"{resp_obj.error_message or 'unknown error'}",
                            agent_fix_hint="Check foundary container logs and GPU health.",
                        )
                    return resp_obj
            except ContractValidationError:
                raise
            except urllib.error.HTTPError as exc:
                last_error = exc
                if self._should_invalidate_cache(exc):
                    self._invalidate_cached_endpoint(request.service, data_base)
                if exc.code in _TRANSIENT_HTTP_CODES and attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay(attempt))
                    continue
                raise BackendUnavailableError(
                    f"Foundary service '{request.service}' HTTP {exc.code}: {exc.reason}",
                    agent_fix_hint="Check foundary container logs and GPU health.",
                ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                http.client.HTTPException,
            ) as exc:
                last_error = exc
                self._invalidate_cached_endpoint(request.service, data_base)
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay(attempt))
                    continue
                raise BackendUnavailableError(
                    f"Cannot reach foundary service at {url}: {exc}",
                    agent_fix_hint="Ensure the dervgen_serving container is running and reachable.",
                ) from exc
            except json.JSONDecodeError as exc:
                last_error = exc
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay(attempt))
                    continue
                raise BackendUnavailableError(
                    f"Cannot reach foundary service at {url}: {exc}",
                    agent_fix_hint="Ensure the dervgen_serving container is running and reachable.",
                ) from exc

        raise BackendUnavailableError(
            f"Failed to submit to foundary after {self._max_retries} attempts: {last_error}",
            agent_fix_hint="Verify foundary endpoint availability and network connectivity.",
        )

    def submit_job(self, request: FoundaryRequest) -> FoundaryJobStatus:
        """Submit an async job to data-plane ``POST /v1/{service}/jobs`` or StudioTunnel."""
        from synapse.errors import BackendUnavailableError, ContractValidationError

        data_base = self.resolve_service_endpoint(request.service)
        machine_id = self._validate_endpoint_url(data_base)
        if machine_id is not None:
            return self._dispatch_tunnel_job(machine_id, request, endpoint_url=data_base)

        encoded_svc = urllib.parse.quote(request.service, safe="")
        url = f"{data_base}/v1/{encoded_svc}/jobs"
        payload = request.model_dump_json().encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers=self._data_headers(payload=payload),
            method="POST",
        )
        try:
            with self._open_url(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return FoundaryJobStatus.model_validate(data)
        except ContractValidationError:
            raise
        except Exception as exc:
            if self._should_invalidate_cache(exc):
                self._invalidate_cached_endpoint(request.service, data_base)
            raise BackendUnavailableError(
                f"Failed to submit async foundary job to {url}: {exc}",
                agent_fix_hint="Verify dervgen_serving endpoint availability and async jobs route.",
            ) from exc

    def poll_job(self, job_id: str, service: str = "") -> FoundaryJobStatus:
        """Query async job status from data-plane ``GET /v1/jobs/{job_id}`` or StudioTunnel."""
        from synapse.errors import BackendUnavailableError

        if job_id in self._tunnel_jobs:
            tracked_svc = service.strip() or self._tunnel_jobs[job_id]
            cached_ep = self._get_cached_endpoint(tracked_svc.lower()) if tracked_svc else ""
            return self._poll_tunnel_job(job_id, service=tracked_svc, endpoint_url=cached_ep or "")

        if self._serving_url:
            data_base = self._serving_url
        elif service.strip():
            data_base = self.resolve_service_endpoint(service)
        else:
            data_base = self._first_valid_cached_endpoint() or self._control_url

        if not data_base:
            raise BackendUnavailableError(
                "Foundary serving HTTP endpoint not configured for job polling",
                agent_fix_hint="Set DERVGEN_SERVING_URL or FOUNDRY_URL.",
            )

        machine_id = self._validate_endpoint_url(data_base)
        if machine_id is not None:
            return self._poll_tunnel_job(job_id, service=service, endpoint_url=data_base)

        encoded_jid = urllib.parse.quote(job_id, safe="")
        url = f"{data_base}/v1/jobs/{encoded_jid}"
        data = self._get_json_with_retry(
            url,
            headers=self._data_headers(),
            error_context=f"Failed to poll async foundary job '{job_id}'",
            agent_fix_hint="Check dervgen_serving health and network connectivity.",
            invalidate_service=service,
            invalidate_endpoint=data_base,
        )
        try:
            return FoundaryJobStatus.model_validate(data)
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to poll async foundary job '{job_id}': {exc}",
                agent_fix_hint="Check dervgen_serving health and network connectivity.",
            ) from exc

    def list_serving_recipes(
        self,
        rfc: str = "RFC-0060",
        role: str = "",
    ) -> list[dict[str, Any]]:
        """Fetch serving recipes from control-plane ``GET /api/v1/serving/recipes``."""
        from synapse.errors import BackendUnavailableError

        ctrl = self._control_url
        if not ctrl:
            raise BackendUnavailableError(
                "Foundary control-plane HTTP endpoint not configured",
                agent_fix_hint="Set FOUNDRY_URL or use MockFoundaryTransport.",
            )
        self._validate_url(ctrl)

        params: dict[str, str] = {}
        if rfc.strip():
            params["rfc"] = rfc.strip()
        if role.strip():
            params["role"] = role.strip()
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        url = f"{ctrl}/api/v1/serving/recipes{query}"
        payload = self._get_json_with_retry(
            url,
            headers=self._control_headers(),
            error_context=f"Failed to query serving recipes at {url}",
            agent_fix_hint="Check foundary server health and /api/v1/serving/recipes route.",
        )
        data = payload.get("data", []) if isinstance(payload, dict) else []
        return [item for item in data if isinstance(item, dict)]


def encode_foundary_ndarray(arr: Any) -> dict[str, Any]:
    """Encode a NumPy ndarray cleanly for ``dervgen_serving`` HTTP JSON requests."""
    from synapse.bridge.wire_codec import encode_wire_ndarray

    return encode_wire_ndarray(arr)


_MAX_FOUNDARY_NDARRAY_BYTES = 256 * 1024 * 1024


def decode_foundary_ndarray(
    value: Any,
    *,
    dtype: Any = None,
    max_bytes: int = _MAX_FOUNDARY_NDARRAY_BYTES,
) -> Any:
    """Decode either a compact ``encode_foundary_ndarray`` dict or raw nested list.

    Enforces strict shape and decompressed byte ceilings via incremental
    ``zlib.decompressobj`` to prevent Zip-Bomb OOM attacks.
    """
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
            return self.transport.wait_for_job(
                status.job_id,
                service=service,
                timeout_seconds=timeout_seconds,
            )
        return self.transport.submit(req)

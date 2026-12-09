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

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

# -----------------------------------------------------------------------
# Request / Response models
# -----------------------------------------------------------------------


# Canonical 40 services aligned 1:1 with dervgen_serving.schemas.SERVING_SERVICES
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
    # SYN-RFC-0075 HY-Motion 1.0 Text-to-Motion services (2)
    "hy_motion_1_0",
    "hy_motion_1_0_lite",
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
    # Canonical 40 dervgen_serving services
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
    # Deprecated legacy aliases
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
        import time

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


class HttpFoundaryTransport(FoundaryTransport):
    """Dual-plane HTTP transport for Foundary control plane and ``dervgen_serving`` data plane.

    Control-plane endpoints (``/api/v1/serving/recipes``, ``/api/v1/serving/endpoints/{service}``)
    are addressed via ``control_url`` or ``FOUNDARY_URL``. Data-plane inference routes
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
    ) -> None:
        import os

        self._allow_loopback = allow_loopback
        env_control = os.environ.get("FOUNDARY_URL", "").strip()
        env_serving = os.environ.get("DERVGEN_SERVING_URL", "").strip()

        resolved_control = control_url.strip() or base_url.strip() or env_control
        if serving_url.strip():
            resolved_serving = serving_url.strip()
        elif base_url.strip():
            resolved_serving = base_url.strip()
        else:
            resolved_serving = env_serving

        if resolved_control:
            self._validate_url(resolved_control)
        if resolved_serving:
            self._validate_url(resolved_serving)

        self._control_url = resolved_control.rstrip("/")
        self._serving_url = resolved_serving.rstrip("/")
        self._base_url = self._serving_url or self._control_url
        self._auth_token = (
            auth_token.strip()
            or os.environ.get("DERVGEN_SERVING_AUTH_TOKEN", "").strip()
            or os.environ.get("FOUNDARY_API_TOKEN", "").strip()
        )
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._endpoint_cache: dict[str, str] = {}

    def _validate_url(self, url: str) -> None:
        from synapse.bridge.http_security import validate_safe_url

        if self._allow_loopback:
            validate_safe_url(url, allow_loopback=True)
        else:
            validate_safe_url(url)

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
        import hashlib

        headers = self._control_headers()
        if payload is not None:
            headers["Content-Type"] = "application/json"
            headers["Idempotency-Key"] = hashlib.sha256(payload).hexdigest()
        return headers

    def is_available(self) -> bool:
        """Check whether either data-plane ``/healthz`` or control-plane discovery responds."""
        import urllib.error

        candidates: list[str] = []
        if self._serving_url:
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

        import urllib.request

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
        import json
        import urllib.parse
        import urllib.request

        from synapse.errors import BackendUnavailableError

        if self._serving_url:
            self._validate_url(self._serving_url)
            return self._serving_url

        svc_key = service.strip().lower()
        cached = self._endpoint_cache.get(svc_key)
        if cached:
            self._validate_url(cached)
            return cached

        if not self._control_url:
            raise BackendUnavailableError(
                "Foundary HTTP endpoint not configured",
                agent_fix_hint=(
                    "Set FOUNDARY_URL (control plane) or DERVGEN_SERVING_URL (data plane), "
                    "or use MockFoundaryTransport for testing."
                ),
            )

        self._validate_url(self._control_url)
        encoded_svc = urllib.parse.quote(svc_key, safe="")
        lookup_url = f"{self._control_url}/api/v1/serving/endpoints/{encoded_svc}"
        req = urllib.request.Request(lookup_url, headers=self._control_headers(), method="GET")
        try:
            with self._open_url(req) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to resolve serving endpoint for '{service}' at {lookup_url}: {exc}",
                agent_fix_hint=(
                    "Ensure a healthy serving workload for this service exists in Foundary "
                    "or configure DERVGEN_SERVING_URL."
                ),
            ) from exc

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

        # Strict SSRF check against untrusted dynamic endpoint strings
        self._validate_url(endpoint_url)
        self._endpoint_cache[svc_key] = endpoint_url
        return endpoint_url

    def submit(self, request: FoundaryRequest) -> FoundaryResponse:
        """Submit a request to data-plane ``POST /v1/{service}``."""
        import http.client
        import json
        import time
        import urllib.error
        import urllib.request

        from synapse.errors import BackendUnavailableError

        data_base = self.resolve_service_endpoint(request.service)
        self._validate_url(data_base)
        url = f"{data_base}/v1/{request.service}"
        payload = request.model_dump_json().encode("utf-8")
        headers = self._data_headers(payload=payload)

        req = urllib.request.Request(
            url,
            data=payload,
            headers=headers,
            method="POST",
        )

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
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
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (502, 503, 504) and attempt < self._max_retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise BackendUnavailableError(
                    f"Foundary service '{request.service}' HTTP {exc.code}: {exc.reason}",
                    agent_fix_hint="Check foundary container logs and GPU health.",
                ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                http.client.HTTPException,
                json.JSONDecodeError,
            ) as exc:
                last_error = exc
                if attempt < self._max_retries - 1:
                    time.sleep(0.5 * (2**attempt))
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
        """Submit an async job to data-plane ``POST /v1/{service}/jobs``."""
        import json
        import urllib.request

        from synapse.errors import BackendUnavailableError

        data_base = self.resolve_service_endpoint(request.service)
        self._validate_url(data_base)
        url = f"{data_base}/v1/{request.service}/jobs"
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
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to submit async foundary job to {url}: {exc}",
                agent_fix_hint="Verify dervgen_serving endpoint availability and async jobs route.",
            ) from exc

    def poll_job(self, job_id: str, service: str = "") -> FoundaryJobStatus:
        """Query async job status from data-plane ``GET /v1/jobs/{job_id}``."""
        import json
        import urllib.request

        from synapse.errors import BackendUnavailableError

        if self._serving_url:
            data_base = self._serving_url
        elif service.strip():
            data_base = self.resolve_service_endpoint(service)
        elif self._endpoint_cache:
            data_base = next(iter(self._endpoint_cache.values()))
        else:
            data_base = self._control_url

        if not data_base:
            raise BackendUnavailableError(
                "Foundary serving HTTP endpoint not configured for job polling",
                agent_fix_hint="Set DERVGEN_SERVING_URL or FOUNDARY_URL.",
            )
        self._validate_url(data_base)

        url = f"{data_base}/v1/jobs/{job_id}"
        req = urllib.request.Request(url, headers=self._data_headers(), method="GET")
        try:
            with self._open_url(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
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
        import json
        import urllib.parse
        import urllib.request

        from synapse.errors import BackendUnavailableError

        ctrl = self._control_url
        if not ctrl:
            raise BackendUnavailableError(
                "Foundary control-plane HTTP endpoint not configured",
                agent_fix_hint="Set FOUNDARY_URL or use MockFoundaryTransport.",
            )
        self._validate_url(ctrl)

        params: dict[str, str] = {}
        if rfc.strip():
            params["rfc"] = rfc.strip()
        if role.strip():
            params["role"] = role.strip()
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        url = f"{ctrl}/api/v1/serving/recipes{query}"
        req = urllib.request.Request(url, headers=self._control_headers(), method="GET")
        try:
            with self._open_url(req) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                data = payload.get("data", []) if isinstance(payload, dict) else []
                return [item for item in data if isinstance(item, dict)]
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to query serving recipes at {url}: {exc}",
                agent_fix_hint="Check foundary server health and /api/v1/serving/recipes route.",
            ) from exc


def encode_foundary_ndarray(arr: Any) -> dict[str, Any]:
    """Encode a NumPy ndarray cleanly for ``dervgen_serving`` HTTP JSON requests."""
    import base64
    import zlib

    import numpy as np

    contiguous = np.ascontiguousarray(arr)
    compressed = zlib.compress(contiguous.tobytes(), level=3)
    return {
        "__ndarray__": True,
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "encoding": "zlib_b64",
        "data": base64.b64encode(compressed).decode("ascii"),
    }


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
    import base64
    import math
    import zlib

    import numpy as np

    from synapse.errors import ContractValidationError

    if isinstance(value, np.ndarray):
        return value.astype(dtype, copy=False) if dtype is not None else value
    if isinstance(value, dict) and value.get("__ndarray__"):
        if max_bytes <= 0:
            raise ContractValidationError(
                "ERR_NDARRAY_DECOMPRESS_LIMIT: max_bytes must be positive.",
                agent_fix_hint="Provide a positive max_bytes ceiling for ndarray decoding.",
            )
        raw_shape = value.get("shape")
        if not isinstance(raw_shape, (list, tuple)):
            raise ContractValidationError(
                "ERR_NDARRAY_SHAPE_INVALID: 'shape' must be a list of non-negative ints.",
                agent_fix_hint="Encode ndarrays using encode_foundary_ndarray().",
            )
        try:
            shape = tuple(int(d) for d in raw_shape)
        except (TypeError, ValueError) as exc:
            raise ContractValidationError(
                f"ERR_NDARRAY_SHAPE_INVALID: invalid shape metadata {raw_shape!r}: {exc}",
                agent_fix_hint="Ensure shape entries are non-negative integers.",
            ) from exc
        if any(d < 0 for d in shape):
            raise ContractValidationError(
                f"ERR_NDARRAY_SHAPE_INVALID: negative dimension in shape {shape}.",
                agent_fix_hint="Ensure all shape dimensions are non-negative.",
            )
        try:
            src_dtype = np.dtype(str(value["dtype"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractValidationError(
                f"ERR_NDARRAY_DTYPE_INVALID: invalid dtype metadata: {exc}",
                agent_fix_hint="Provide a valid NumPy dtype string.",
            ) from exc
        expected_bytes = int(math.prod(shape)) * int(src_dtype.itemsize)
        if expected_bytes > max_bytes:
            raise ContractValidationError(
                f"ERR_NDARRAY_DECOMPRESS_LIMIT: declared array size {expected_bytes} bytes "
                f"exceeds ceiling {max_bytes} bytes.",
                agent_fix_hint="Reduce tensor payload size or split across chunks.",
            )
        try:
            compressed = base64.b64decode(str(value["data"]).encode("ascii"))
        except Exception as exc:
            raise ContractValidationError(
                f"ERR_NDARRAY_DECODE_INVALID: invalid base64 ndarray payload: {exc}",
                agent_fix_hint="Encode ndarrays using encode_foundary_ndarray().",
            ) from exc
        try:
            decompressor = zlib.decompressobj()
            raw_bytes = decompressor.decompress(compressed, max_bytes + 1)
            if len(raw_bytes) > max_bytes or decompressor.unconsumed_tail:
                raise ContractValidationError(
                    f"ERR_NDARRAY_DECOMPRESS_LIMIT: decompressed payload exceeds ceiling "
                    f"{max_bytes} bytes.",
                    agent_fix_hint="Reject oversized or Zip-Bomb compressed ndarray payloads.",
                )
            tail = decompressor.flush()
            if len(raw_bytes) + len(tail) > max_bytes:
                raise ContractValidationError(
                    f"ERR_NDARRAY_DECOMPRESS_LIMIT: decompressed payload exceeds ceiling "
                    f"{max_bytes} bytes.",
                    agent_fix_hint="Reject oversized or Zip-Bomb compressed ndarray payloads.",
                )
            raw_bytes += tail
        except zlib.error as exc:
            raise ContractValidationError(
                f"ERR_NDARRAY_DECODE_INVALID: corrupted zlib ndarray payload: {exc}",
                agent_fix_hint="Re-encode payload with valid zlib compression.",
            ) from exc
        if len(raw_bytes) != expected_bytes:
            raise ContractValidationError(
                f"ERR_NDARRAY_SHAPE_INVALID: decompressed size {len(raw_bytes)} bytes != "
                f"expected {expected_bytes} bytes for shape={shape}, dtype={src_dtype}.",
                agent_fix_hint="Verify ndarray shape/dtype match compressed buffer length.",
            )
        arr = np.frombuffer(raw_bytes, dtype=src_dtype).reshape(shape).copy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr
    return np.asarray(value, dtype=dtype)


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

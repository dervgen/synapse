# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Dual-plane HTTP transport for Foundary control plane and ``dervgen_serving`` data plane."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from pydantic import ValidationError

from synapse.bridge._foundary_models import (
    FoundaryJobStatus,
    FoundaryRequest,
    FoundaryResponse,
    FoundaryTransport,
)
from synapse.bridge._foundary_tunnel import (
    DEFAULT_ENDPOINT_CACHE_TTL_SECONDS,
    DEFAULT_MAX_HTTP_RESPONSE_BYTES,
    DEFAULT_RETRY_BASE_DELAY_SECONDS,
    DEFAULT_RETRY_MAX_DELAY_SECONDS,
    DEFAULT_TUNNEL_POLL_INTERVAL_SECONDS,
    MAX_TRACKED_TUNNEL_JOBS,
    TRANSIENT_HTTP_CODES,
    build_tunnel_dispatch_body,
    parse_loopback_agent_endpoint,
    parse_tunnel_job_status,
    read_bounded_json_response,
    resolve_env_with_legacy_fallback,
)


class HttpFoundaryTransport(FoundaryTransport):
    """Dual-plane HTTP transport for Foundary control plane and ``dervgen_serving`` data plane."""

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
        control_auth_token: str = "",
        serving_auth_token: str = "",
        endpoint_cache_ttl_seconds: float = DEFAULT_ENDPOINT_CACHE_TTL_SECONDS,
        tunnel_poll_interval_seconds: float = DEFAULT_TUNNEL_POLL_INTERVAL_SECONDS,
        retry_base_delay_seconds: float = DEFAULT_RETRY_BASE_DELAY_SECONDS,
        retry_max_delay_seconds: float = DEFAULT_RETRY_MAX_DELAY_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_HTTP_RESPONSE_BYTES,
    ) -> None:
        self._allow_loopback = allow_loopback
        env_serving = os.environ.get("DERVGEN_SERVING_URL", "").strip()

        resolved_control = control_url.strip() or base_url.strip()
        if not resolved_control:
            resolved_control = resolve_env_with_legacy_fallback("FOUNDRY_URL", "FOUNDARY_URL")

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

        explicit_shared = auth_token.strip()
        env_serving_tok = os.environ.get("DERVGEN_SERVING_AUTH_TOKEN", "").strip()
        if control_auth_token.strip():
            resolved_control_tok = control_auth_token.strip()
        elif explicit_shared:
            resolved_control_tok = explicit_shared
        else:
            resolved_control_tok = resolve_env_with_legacy_fallback(
                "FOUNDRY_API_TOKEN", "FOUNDARY_API_TOKEN"
            )
        if serving_auth_token.strip():
            resolved_serving_tok = serving_auth_token.strip()
        elif explicit_shared:
            resolved_serving_tok = explicit_shared
        else:
            resolved_serving_tok = env_serving_tok

        self._control_auth_token = resolved_control_tok
        self._serving_auth_token = resolved_serving_tok
        # Legacy single-token inspection attribute retained for backward compatibility.
        self._auth_token = resolved_serving_tok or resolved_control_tok

        self._timeout = timeout_seconds
        self._max_retries = max(1, int(max_retries))
        self._retry_base_delay = max(0.0, float(retry_base_delay_seconds))
        self._retry_max_delay = max(self._retry_base_delay, float(retry_max_delay_seconds))
        self._endpoint_cache_ttl = max(0.0, float(endpoint_cache_ttl_seconds))
        self._tunnel_poll_interval = max(0.01, float(tunnel_poll_interval_seconds))
        self._max_response_bytes = max(1024, int(max_response_bytes))
        self._endpoint_cache: dict[str, tuple[str, float]] = {}
        self._tunnel_jobs: dict[str, str] = {}

    def _validate_url(self, url: str) -> None:
        from synapse.bridge.http_security import validate_safe_url

        if self._allow_loopback:
            validate_safe_url(url, allow_loopback=True)
        else:
            validate_safe_url(url)

    def _validate_endpoint_url(self, url: str) -> str | None:
        machine_id = parse_loopback_agent_endpoint(url)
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

    def _control_headers(self, *, payload: bytes | None = None) -> dict[str, str]:
        from synapse.telemetry import TraceContext

        headers: dict[str, str] = dict(TraceContext.current().to_headers())
        if self._control_auth_token:
            headers["Authorization"] = f"Bearer {self._control_auth_token}"
        if payload is not None:
            headers["Content-Type"] = "application/json"
            headers["Idempotency-Key"] = hashlib.sha256(payload).hexdigest()
        return headers

    def _data_headers(self, *, payload: bytes | None = None) -> dict[str, str]:
        from synapse.telemetry import TraceContext

        headers: dict[str, str] = dict(TraceContext.current().to_headers())
        # Separate data-plane token: only fall back to control token if serving shares control URL.
        token = self._serving_auth_token
        if not token and self._control_auth_token and self._serving_url == self._control_url:
            token = self._control_auth_token
        if token:
            headers["Authorization"] = f"Bearer {token}"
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
        if len(self._tunnel_jobs) >= MAX_TRACKED_TUNNEL_JOBS:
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
        from synapse.errors import BackendUnavailableError, ContractValidationError

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            req = urllib.request.Request(url, headers=dict(headers), method="GET")
            try:
                with self._open_url(req) as resp:
                    return read_bounded_json_response(
                        resp, max_bytes=self._max_response_bytes, context=error_context
                    )
            except ContractValidationError:
                raise
            except BackendUnavailableError:
                raise
            except urllib.error.HTTPError as exc:
                last_error = exc
                if (invalidate_service or invalidate_endpoint) and self._should_invalidate_cache(
                    exc
                ):
                    self._invalidate_cached_endpoint(invalidate_service, invalidate_endpoint)
                if exc.code in TRANSIENT_HTTP_CODES and attempt < self._max_retries - 1:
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
        return build_tunnel_dispatch_body(request)

    def _dispatch_tunnel_job(
        self,
        machine_id: str,
        request: FoundaryRequest,
        *,
        endpoint_url: str = "",
    ) -> FoundaryJobStatus:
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
        headers = self._control_headers(payload=payload)

        last_error: Exception | None = None
        data: Any = None
        for attempt in range(self._max_retries):
            req = urllib.request.Request(url, data=payload, headers=dict(headers), method="POST")
            try:
                with self._open_url(req) as resp:
                    data = read_bounded_json_response(
                        resp,
                        max_bytes=self._max_response_bytes,
                        context=f"StudioTunnel dispatch response from {url}",
                    )
                break
            except ContractValidationError:
                raise
            except BackendUnavailableError:
                raise
            except urllib.error.HTTPError as exc:
                last_error = exc
                if self._should_invalidate_cache(exc):
                    self._invalidate_cached_endpoint(request.service, endpoint_url)
                if exc.code in TRANSIENT_HTTP_CODES and attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay(attempt))
                    continue
                raise BackendUnavailableError(
                    f"Failed to dispatch StudioTunnel job to {url}: HTTP {exc.code} {exc.reason}",
                    agent_fix_hint=(
                        "Verify Foundary control-plane reachability and that tunnel worker "
                        f"'{machine_id}' is online."
                    ),
                ) from exc
            except Exception as exc:
                last_error = exc
                if self._should_invalidate_cache(exc):
                    self._invalidate_cached_endpoint(request.service, endpoint_url)
                raise BackendUnavailableError(
                    f"Failed to dispatch StudioTunnel job to {url}: {exc}",
                    agent_fix_hint=(
                        "Verify Foundary control-plane reachability and that tunnel worker "
                        f"'{machine_id}' is online."
                    ),
                ) from exc
        else:
            raise BackendUnavailableError(
                f"Failed to dispatch StudioTunnel job to {url}: {last_error}",
                agent_fix_hint=f"Verify tunnel worker '{machine_id}' connectivity.",
            )

        status = parse_tunnel_job_status(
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
        status = parse_tunnel_job_status(
            payload,
            fallback_job_id=job_id,
            fallback_service=service,
        )
        if status.state in ("succeeded", "failed"):
            self._tunnel_jobs.pop(job_id, None)
        return status

    def is_available(self) -> bool:
        """Check whether either data-plane ``/healthz`` or control-plane discovery responds."""
        candidates: list[str] = []
        if self._serving_url and parse_loopback_agent_endpoint(self._serving_url) is None:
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

        self._validate_endpoint_url(endpoint_url)
        self._set_cached_endpoint(svc_key, endpoint_url)
        return endpoint_url

    def _submit_via_tunnel(
        self, machine_id: str, request: FoundaryRequest, data_base: str
    ) -> FoundaryResponse:
        from synapse.errors import BackendUnavailableError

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

    def submit(self, request: FoundaryRequest) -> FoundaryResponse:
        """Submit a request to data-plane ``POST /v1/{service}`` or StudioTunnel.

        Re-resolves the service endpoint inside the retry loop so cache invalidation
        on transient 5xx / connection errors actually routes subsequent retries to a
        fresh healthy endpoint.
        """
        from synapse.errors import BackendUnavailableError, ContractValidationError

        encoded_svc = urllib.parse.quote(request.service, safe="")
        payload = request.model_dump_json().encode("utf-8")
        headers = self._data_headers(payload=payload)

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            data_base = self.resolve_service_endpoint(request.service)
            machine_id = self._validate_endpoint_url(data_base)
            if machine_id is not None:
                return self._submit_via_tunnel(machine_id, request, data_base)

            url = f"{data_base}/v1/{encoded_svc}"
            req = urllib.request.Request(
                url,
                data=payload,
                headers=dict(headers),
                method="POST",
            )
            try:
                with self._open_url(req) as resp:
                    data = read_bounded_json_response(
                        resp,
                        max_bytes=self._max_response_bytes,
                        context=f"Foundary service '{request.service}' response",
                    )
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
            except BackendUnavailableError:
                raise
            except ValidationError as exc:
                raise BackendUnavailableError(
                    f"Foundary service '{request.service}' returned invalid response schema: {exc}",
                    agent_fix_hint="Verify dervgen_serving response matches FoundaryResponse.",
                ) from exc
            except urllib.error.HTTPError as exc:
                last_error = exc
                if self._should_invalidate_cache(exc):
                    self._invalidate_cached_endpoint(request.service, data_base)
                if exc.code in TRANSIENT_HTTP_CODES and attempt < self._max_retries - 1:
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
                data = read_bounded_json_response(
                    resp,
                    max_bytes=self._max_response_bytes,
                    context=f"Async foundary job response from {url}",
                )
                return FoundaryJobStatus.model_validate(data)
        except ContractValidationError:
            raise
        except BackendUnavailableError:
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

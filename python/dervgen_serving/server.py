"""Lightweight HTTP inference server for dervgen_serving (RFC 0093)."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib
import importlib.metadata
import ipaddress
import json
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import uuid
from collections import OrderedDict
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from synapse.errors import NotImplementedStageError

from dervgen_serving._server_security import (
    _DEFAULT_CORS_ORIGINS as _DEFAULT_CORS_ORIGINS,
)
from dervgen_serving._server_security import (
    _assert_non_loopback_auth,
    _is_cors_origin_allowed,
    _resolve_cors_allowed_origins,
    _validate_adapter_commercial_policy,
    _ValidatedAdapterRegistry,
)
from dervgen_serving.adapters import (
    BaseServingAdapter,
    ServiceWeightsUnavailableError,
    build_default_adapters,
)
from dervgen_serving.cas import resolve_cas_dir
from dervgen_serving.clip_embedding import (
    EMBEDDING_VRAM_GB,
    CatalogEmbeddingService,
    EmbeddingWeightsUnavailableError,
    UnsafeMediaRequestError,
    build_vault_callback_payload,
    collect_image_payloads,
    parse_multipart_images,
    post_catalog_embedding_callback,
    resolve_callback_secret,
    validate_outbound_url,
)
from dervgen_serving.schemas import (
    SERVING_SERVICES,
    STUDIO_MODEL_PROFILES,
    ServingJobStatus,
    ServingRequest,
    ServingResponse,
)
from dervgen_serving.studio_adapters import CommercialLicenseViolationError
from dervgen_serving.synapse_contract import (
    HEADER_DERVGEN_CONTRACT,
    ROUTE_SYNAPSE_JOBS_PREFIX,
    SYNAPSE_CONTRACT_ROUTES,
    SYNAPSE_CONTRACT_VERSION,
    SynapseContractJobStore,
    dispatch_synapse_contract_request,
)
from dervgen_serving.vram_manager import (
    InsufficientVramError,
    VRAMBudgetManager,
    VramBusyRetryError,
    resolve_gpu_budget_profile,
)

logger = logging.getLogger("dervgen_serving.server")

_RECENT_RECEIPTS_CAP = 16
_MAX_IDEMPOTENCY = 512
_MAX_BODY_BYTES = 32 * 1024 * 1024
_DEFAULT_SERVING_VERSION = "1.1.2"


def _resolve_serving_version() -> str:
    """Return installed ``dervgen-serving`` package version (aligned with python/pyproject.toml)."""
    try:
        return importlib.metadata.version("dervgen-serving")
    except importlib.metadata.PackageNotFoundError:
        return _DEFAULT_SERVING_VERSION


def _probe_cuda_allocated_gb() -> float:
    """Return currently allocated CUDA VRAM in GiB for fragmentation watchdog probes."""
    try:
        torch_mod = importlib.import_module("torch")

        if torch_mod.cuda.is_available():
            return float(torch_mod.cuda.memory_allocated()) / float(1024**3)
    except Exception:
        pass
    return 0.0


class ServingEngine:
    """Thread-safe dispatcher hosting sync and async inference routes."""

    def __init__(
        self,
        *,
        adapters: dict[str, BaseServingAdapter] | None = None,
        cas_dir: Path | None = None,
        service_filter: str = "",
        allow_mock: bool = False,
        allow_synthetic_reference: bool = False,
        strict_real_3d: bool | None = None,
        commercial_only: bool | None = None,
        allow_non_commercial: bool = False,
        max_workers: int = 2,
        vram_manager: VRAMBudgetManager | None = None,
        gpu_profile: str | None = None,
        embedding_service: CatalogEmbeddingService | None = None,
    ) -> None:
        self.cas_dir = resolve_cas_dir(cas_dir)
        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else CatalogEmbeddingService(cas_dir=self.cas_dir)
        )
        self.service_filter = service_filter.strip().lower()
        self.allow_mock = allow_mock or os.environ.get("DERVGEN_SERVING_ALLOW_MOCK", "") == "1"
        self.allow_synthetic_reference = (
            allow_synthetic_reference
            or os.environ.get("DERVGEN_SERVING_ALLOW_SYNTHETIC_REFERENCE", "") == "1"
        )
        if strict_real_3d is None:
            self.strict_real_3d = os.environ.get("DERVGEN_STRICT_REAL_3D", "1") == "1"
        else:
            self.strict_real_3d = bool(strict_real_3d)
        self.commercial_only = commercial_only
        self.allow_non_commercial = False if commercial_only is True else bool(allow_non_commercial)
        raw_adapters: dict[str, BaseServingAdapter] = (
            dict(adapters)
            if adapters is not None
            else build_default_adapters(
                service=self.service_filter,
                cas_dir=self.cas_dir,
                allow_mock=self.allow_mock,
                allow_non_commercial=self.allow_non_commercial,
                allow_synthetic_reference=self.allow_synthetic_reference,
                strict_real_3d=self.strict_real_3d,
            )
        )
        self.adapters: dict[str, BaseServingAdapter] = _ValidatedAdapterRegistry(raw_adapters)
        self._assert_all_adapters_declare_commercial_policy()
        self._lock = threading.Lock()
        self._gpu_exec_lock = threading.RLock()
        self._recent_receipts: OrderedDict[str, ServingJobStatus] = OrderedDict()
        self._synapse_contract_jobs = SynapseContractJobStore()
        self._reverse_extract_jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._idempotency: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        if vram_manager is not None:
            self.gpu_profile = (gpu_profile or "custom").strip().lower()
            self.vram_manager = vram_manager
        else:
            resolved_profile, budget_gb = resolve_gpu_budget_profile(gpu_profile)
            self.gpu_profile = resolved_profile
            self.vram_manager = VRAMBudgetManager(
                max_vram_gb=budget_gb,
                on_evict=self._evict_adapter_handle,
                allocated_vram_probe=_probe_cuda_allocated_gb,
            )
        _ = max_workers  # Single-GPU stateless sidecar; queueing moved to Go foundary (PR-239-08).

    def _assert_all_adapters_declare_commercial_policy(self) -> None:
        """Startup invariant: verify every registered adapter declares ``commercial_allowed: bool``."""
        for service_name, adapter in self.adapters.items():
            _validate_adapter_commercial_policy(service_name, adapter)

    def register_adapter(self, service: str, adapter: BaseServingAdapter) -> None:
        """Dynamically register or replace a serving adapter after enforcing commercial invariants."""
        key = service.strip().lower()
        if not key:
            raise ValueError("Service name must not be empty.")
        _validate_adapter_commercial_policy(key, adapter)
        self.adapters[key] = adapter

    def _evict_adapter_handle(self, service_name: str) -> None:
        """Release resident adapter or embedding runtime handle when LRU-evicted from VRAMBudgetManager."""
        if service_name in ("clip_embed", "dinov2_embed"):
            self.embedding_service.evict_runtime(service_name)
        adapter = self.adapters.get(service_name)
        if adapter is not None:
            if hasattr(adapter, "release_model_handle"):
                adapter.release_model_handle()
            elif hasattr(adapter, "_model_handle"):
                adapter._model_handle = None

    def execute_embedding(
        self,
        slot_id: str,
        fn: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run a CatalogEmbeddingService call under VRAMBudgetManager accounting & single-GPU lock."""
        req_gb = float(EMBEDDING_VRAM_GB.get(slot_id, 1.5))
        self.vram_manager.acquire_model(slot_id, req_gb, allow_offload=True)
        try:
            with self._gpu_exec_lock:
                return fn()
        finally:
            self.vram_manager.release_model(slot_id)

    def _vram_requirement_for(
        self,
        service_name: str,
        adapter: BaseServingAdapter,
    ) -> tuple[float, bool]:
        """Resolve (required_vram_gb, allow_offload) for a serving service."""
        profile = STUDIO_MODEL_PROFILES.get(service_name)
        if profile is None:
            profile = getattr(adapter, "profile", None)
        if profile is not None:
            return float(profile.min_vram_gb), bool(profile.supports_offload)
        return float(max(1, getattr(adapter.meta, "min_vram_gb", 4))), True

    def list_models(self) -> dict[str, Any]:
        """Return all registered adapter profiles plus live VRAMBudgetManager slot status."""
        models: list[dict[str, Any]] = []
        for svc_name, adapter in sorted(self.adapters.items()):
            prof = getattr(adapter, "profile", None) or STUDIO_MODEL_PROFILES.get(svc_name)
            if prof is not None:
                entry = prof.model_dump()
                entry["service_name"] = svc_name
                entry["commercial_allowed"] = bool(prof.commercial_allowed)
            else:
                entry = {
                    "model_id": svc_name,
                    "service_name": svc_name,
                    "family": adapter.meta.role,
                    "model_repo": adapter.meta.model_repo,
                    "min_vram_gb": float(adapter.meta.min_vram_gb),
                    "license_id": str(getattr(adapter, "license_id", "Apache-2.0")),
                    "commercial_allowed": bool(getattr(adapter, "commercial_allowed", True)),
                }
            entry["runtime_ready"] = bool(adapter.runtime_ready())
            entry["weights_ready"] = bool(adapter.weights_ready())
            entry["runtime_tier"] = str(getattr(adapter, "runtime_tier", "production_ready"))
            models.append(entry)
        return {
            "status": "ok",
            "models": models,
            "count": len(models),
            "gpu_profile": self.gpu_profile,
            "vram": self.vram_manager.snapshot(),
        }

    def iter_job_events(
        self,
        service: str,
        payload: dict[str, Any],
    ) -> tuple[int, Any]:
        """Stream live stage NDJSON events incrementally via background thread + queue."""
        from dervgen_serving._streaming import iter_job_events as _iter_job_events

        return _iter_job_events(self, service, payload)

    def stream_job_events(
        self,
        service: str,
        payload: dict[str, Any],
    ) -> tuple[int, list[dict[str, Any]]]:
        """Execute a job and collect ordered NDJSON progress frames."""
        from dervgen_serving._streaming import stream_job_events_sync

        return stream_job_events_sync(self, service, payload)

    def close(self) -> None:
        """Clear transient receipts cleanly (stateless single-GPU sidecar)."""
        with self._lock:
            self._recent_receipts.clear()

    def health(self, *, include_internal_paths: bool = False) -> dict[str, Any]:
        """Return structured health status for Kubernetes/Foundary probes."""
        weights = {name: adp.weights_ready() for name, adp in sorted(self.adapters.items())}
        runtimes = {name: adp.runtime_ready() for name, adp in sorted(self.adapters.items())}
        payload: dict[str, Any] = {
            "status": "ok",
            "version": _resolve_serving_version(),
            "service": self.service_filter or "all",
            "services": sorted(self.adapters.keys()),
            "supported_services": list(SERVING_SERVICES),
            "cas_dir_configured": bool(self.cas_dir),
            "weights_ready": weights,
            "runtime_ready": runtimes,
            "allow_mock": self.allow_mock,
            "gpu_profile": self.gpu_profile,
            "vram_budget_gb": self.vram_manager.max_vram_gb,
        }
        if include_internal_paths:
            payload["cas_dir"] = str(self.cas_dir)
        return payload

    def _build_effective_params(self, req: ServingRequest) -> dict[str, Any]:
        """Build effective request params while locking server-authoritative security policies."""
        effective_params = dict(req.params)
        if req.fauna_archetype is not None and "fauna_archetype" not in effective_params:
            effective_params["fauna_archetype"] = req.fauna_archetype
        # Server-authoritative mock & strict_real_3d policies cannot be weakened by HTTP clients.
        if not self.allow_mock and effective_params.get("allow_mock") is True:
            effective_params["allow_mock"] = False
        if (
            not self.allow_synthetic_reference
            and effective_params.get("allow_synthetic_reference") is True
        ):
            effective_params["allow_synthetic_reference"] = False
        if self.strict_real_3d and not self.allow_mock:
            effective_params["strict_real_3d"] = True
        if self.commercial_only is True:
            # Server-level commercial firewall is strictly non-overridable by per-request params.
            effective_params["commercial_only"] = True
            effective_params["allow_non_commercial"] = False
        else:
            if self.commercial_only is not None and "commercial_only" not in effective_params:
                effective_params["commercial_only"] = self.commercial_only
            if self.allow_non_commercial and "allow_non_commercial" not in effective_params:
                effective_params["allow_non_commercial"] = True
        return effective_params

    def infer(
        self,
        service: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str = "",
        progress_callback: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        """Execute synchronous ``POST /v1/{service}`` inference."""
        key = service.strip().lower()
        adapter = self.adapters.get(key)
        if adapter is None:
            resp = ServingResponse(
                status="error",
                service=key,
                error_message=f"Unknown or disabled service '{key}'.",
            )
            return int(HTTPStatus.NOT_FOUND), resp.model_dump()

        if idempotency_key:
            with self._lock:
                cached = self._idempotency.get((key, idempotency_key))
                if cached is not None:
                    self._idempotency.move_to_end((key, idempotency_key))
                    return int(HTTPStatus.OK), cached

        req_data = dict(payload)
        req_data.setdefault("service", key)
        try:
            req = ServingRequest.model_validate(req_data)
        except (ValidationError, ValueError) as exc:
            body = ServingResponse(
                status="error",
                service=key,
                error_message=str(exc),
            ).model_dump()
            body["error_code"] = "ERR_INVALID_REQUEST"
            return int(HTTPStatus.BAD_REQUEST), body
        if "worker_cmd" in req.params:
            body = ServingResponse(
                status="error",
                service=key,
                error_message=(
                    "ERR_UNTRUSTED_WORKER_CMD: per-request params['worker_cmd'] is forbidden; "
                    "configure isolated workers via server-side DERVGEN_RECON_WORKER_* env vars."
                ),
            ).model_dump()
            body["error_code"] = "ERR_UNTRUSTED_WORKER_CMD"
            return int(HTTPStatus.BAD_REQUEST), body
        effective_params = self._build_effective_params(req)
        t0 = time.monotonic()

        def _err(msg: str, code: str) -> dict[str, Any]:
            b = ServingResponse(
                status="error",
                service=key,
                error_message=msg,
                elapsed_seconds=time.monotonic() - t0,
            ).model_dump()
            b["error_code"] = code
            return b

        try:
            adapter.assert_commercial_policy(effective_params)
        except CommercialLicenseViolationError as exc:
            body = _err(f"{exc} Hint: {exc.agent_fix_hint}", exc.error_code)
            body.update(
                {
                    "exit_code": int(exc.exit_code),
                    "commercial_allowed": False,
                    "agent_fix_hint": exc.agent_fix_hint,
                }
            )
            return int(HTTPStatus.FORBIDDEN), body
        req_gb, allow_offload = self._vram_requirement_for(key, adapter)
        if key == "face_morph_edit":
            effective_params.setdefault("available_vram_gb", self.vram_manager.max_vram_gb)
        if progress_callback is not None and getattr(adapter, "supports_progress_callback", False):
            effective_params["_progress_callback"] = progress_callback
        try:
            with (
                self.vram_manager.pin_model(key, req_gb, allow_offload=allow_offload),
                self._gpu_exec_lock,
            ):
                outputs = adapter.infer(req.inputs, effective_params)
            if (
                not self.allow_mock
                and not effective_params.get("allow_synthetic_reference", False)
                and isinstance(outputs, dict)
                and outputs.get("is_mock") is True
            ):
                err = ServiceWeightsUnavailableError(
                    f"ERR_WORKER_UNAVAILABLE: service '{key}' returned is_mock=True in non-mock serving mode (NEG-207-08).",
                    agent_fix_hint=f"Stage real weights or worker for '{key}'; mock outputs are rejected fail-closed.",
                )
                err.error_code = "ERR_WORKER_UNAVAILABLE"
                raise err
            body = ServingResponse(
                status="ok", service=key, outputs=outputs, elapsed_seconds=time.monotonic() - t0
            ).model_dump()
            if idempotency_key:
                with self._lock:
                    self._idempotency[(key, idempotency_key)] = body
                    while len(self._idempotency) > _MAX_IDEMPOTENCY:
                        self._idempotency.popitem(last=False)
            return int(HTTPStatus.OK), body
        except CommercialLicenseViolationError as exc:
            body = _err(f"{exc} Hint: {exc.agent_fix_hint}", exc.error_code)
            body.update(
                {
                    "exit_code": int(exc.exit_code),
                    "commercial_allowed": False,
                    "agent_fix_hint": exc.agent_fix_hint,
                }
            )
            return int(HTTPStatus.FORBIDDEN), body
        except InsufficientVramError as exc:
            return int(HTTPStatus.SERVICE_UNAVAILABLE), _err(str(exc), "ERR_INSUFFICIENT_VRAM")
        except VramBusyRetryError as exc:
            return int(HTTPStatus.SERVICE_UNAVAILABLE), _err(str(exc), "ERR_VRAM_BUSY")
        except ServiceWeightsUnavailableError as exc:
            comm_ok = bool(getattr(adapter, "commercial_allowed", True))
            body = _err(
                f"{exc} Hint: {exc.agent_fix_hint}",
                getattr(exc, "error_code", "ERR_MODEL_WEIGHTS_INVALID"),
            )
            body.update(
                {
                    "agent_fix_hint": exc.agent_fix_hint
                    or f"Stage verified weights or worker for '{key}'.",
                    "commercial_allowed": comm_ok,
                    "license_id": str(getattr(adapter, "license_id", "Apache-2.0")),
                    "compliance_tier": "production_safe" if comm_ok else "research_only",
                }
            )
            return int(HTTPStatus.SERVICE_UNAVAILABLE), body
        except NotImplementedStageError as exc:
            body = _err(str(exc), "ERR_EXPERIMENTAL_NOT_IMPLEMENTED")
            body.update({"exit_code": int(exc.exit_code), "agent_fix_hint": exc.agent_fix_hint})
            return int(HTTPStatus.NOT_IMPLEMENTED), body
        except (ValueError, ValidationError) as exc:
            return int(HTTPStatus.BAD_REQUEST), _err(
                str(exc), getattr(exc, "error_code", "ERR_INVALID_REQUEST")
            )
        except Exception as exc:
            logger.exception("Unhandled internal error during inference for service '%s'", key)
            return int(HTTPStatus.INTERNAL_SERVER_ERROR), _err(
                str(exc), getattr(exc, "error_code", "ERR_INTERNAL_SERVER_ERROR")
            )

    def submit_job(self, service: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Enqueue asynchronous ``POST /v1/{service}/jobs`` inference."""
        key = service.strip().lower()
        adapter = self.adapters.get(key)
        if adapter is None:
            status = ServingJobStatus(
                job_id="",
                service=key,
                state="failed",
                error_message=f"Unknown or disabled service '{key}'.",
            )
            return int(HTTPStatus.NOT_FOUND), status.model_dump()

        req_data = dict(payload)
        req_data.setdefault("service", key)
        try:
            req = ServingRequest.model_validate(req_data)
        except (ValidationError, ValueError) as exc:
            rejected = ServingJobStatus(
                job_id="",
                service=key,
                state="failed",
                error_message=str(exc),
            ).model_dump()
            rejected["error_code"] = "ERR_INVALID_REQUEST"
            return int(HTTPStatus.BAD_REQUEST), rejected
        if "worker_cmd" in req.params:
            rejected = ServingJobStatus(
                job_id=req.job_id.strip(),
                service=key,
                state="failed",
                error_message=(
                    "ERR_UNTRUSTED_WORKER_CMD: per-request params['worker_cmd'] is forbidden."
                ),
            ).model_dump()
            rejected["error_code"] = "ERR_UNTRUSTED_WORKER_CMD"
            return int(HTTPStatus.BAD_REQUEST), rejected
        effective_params = self._build_effective_params(req)
        try:
            adapter.assert_commercial_policy(effective_params)
        except CommercialLicenseViolationError as exc:
            rejected = ServingJobStatus(
                job_id=req.job_id.strip(),
                service=key,
                state="failed",
                error_message=f"{exc} Hint: {exc.agent_fix_hint}",
            ).model_dump()
            rejected["error_code"] = exc.error_code
            rejected["exit_code"] = int(exc.exit_code)
            rejected["commercial_allowed"] = False
            rejected["agent_fix_hint"] = exc.agent_fix_hint
            return int(HTTPStatus.FORBIDDEN), rejected
        jid = req.job_id.strip() or f"job-{uuid.uuid4().hex[:16]}"
        initial = ServingJobStatus(
            job_id=jid,
            service=key,
            state="queued",
            progress=0.0,
        )
        # Execute synchronously under single-GPU lock (1024-slot background queue moved to Go foundary PR-239-08)
        done = self._execute_single_shot_job(jid, adapter, req)
        with self._lock:
            self._recent_receipts[jid] = done
            while len(self._recent_receipts) > _RECENT_RECEIPTS_CAP:
                self._recent_receipts.popitem(last=False)
        return int(HTTPStatus.ACCEPTED), initial.model_dump()

    def _execute_single_shot_job(
        self,
        job_id: str,
        adapter: BaseServingAdapter,
        req: ServingRequest,
    ) -> ServingJobStatus:
        try:
            effective_params = self._build_effective_params(req)
            adapter.assert_commercial_policy(effective_params)
            req_gb, allow_offload = self._vram_requirement_for(req.service, adapter)
            with (
                self.vram_manager.pin_model(req.service, req_gb, allow_offload=allow_offload),
                self._gpu_exec_lock,
            ):
                outputs = adapter.infer(req.inputs, effective_params)
            if (
                not self.allow_mock
                and not effective_params.get("allow_synthetic_reference", False)
                and isinstance(outputs, dict)
                and outputs.get("is_mock") is True
            ):
                raise ServiceWeightsUnavailableError(
                    f"ERR_WORKER_UNAVAILABLE: service '{req.service}' returned is_mock=True "
                    "in non-mock serving mode (NEG-207-08).",
                    agent_fix_hint=(
                        f"Stage real weights or worker for '{req.service}'; "
                        "mock outputs are rejected fail-closed."
                    ),
                )
            return ServingJobStatus(
                job_id=job_id,
                service=req.service,
                state="succeeded",
                progress=1.0,
                outputs=outputs,
            )
        except Exception as exc:
            return ServingJobStatus(
                job_id=job_id,
                service=req.service,
                state="failed",
                progress=1.0,
                error_message=str(exc),
            )

    def get_job(self, job_id: str) -> tuple[int, dict[str, Any]]:
        """Query stateless single-shot ``GET /v1/jobs/{job_id}`` receipt."""
        with self._lock:
            job = self._recent_receipts.get(job_id)
        if job is None:
            missing = ServingJobStatus(
                job_id=job_id,
                service="",
                state="failed",
                error_message=f"Job '{job_id}' not found.",
            )
            return int(HTTPStatus.NOT_FOUND), missing.model_dump()
        return int(HTTPStatus.OK), job.model_dump()


class ServingHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a bound :class:`ServingEngine`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: ServingEngine,
        *,
        auth_token: str | None = None,
        cors_allowed_origins: tuple[str, ...] | None = None,
        allow_unauthenticated_non_loopback: bool = False,
    ) -> None:
        self.engine = engine
        self.auth_token: str = (
            auth_token.strip()
            if auth_token is not None
            else os.environ.get("DERVGEN_SERVING_AUTH_TOKEN", "").strip()
        )
        _assert_non_loopback_auth(
            server_address[0],
            self.auth_token,
            allow_unauthenticated_non_loopback=allow_unauthenticated_non_loopback,
        )
        self.cors_allowed_origins: tuple[str, ...] = _resolve_cors_allowed_origins(
            cors_allowed_origins
        )
        super().__init__(server_address, _ServingRequestHandler)

    def server_close(self) -> None:
        """Close socket and worker pool cleanly."""
        self.engine.close()
        super().server_close()


class _ServingRequestHandler(BaseHTTPRequestHandler):
    """Minimal HTTP/1.1 handler for /healthz and /v1/{service}[/jobs]."""

    protocol_version = "HTTP/1.1"
    server: ServingHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug(format, *args)

    def _emit_cors_headers(self) -> bool:
        """Emit explicit CORS headers only when the request Origin matches the allowlist."""
        origin = self.headers.get("Origin", "").strip()
        if not origin:
            return True
        if _is_cors_origin_allowed(origin, self.server.cors_allowed_origins):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers", "Content-Type, Authorization, Idempotency-Key"
            )
            return True
        return False

    def _require_bearer_auth(self) -> bool:
        """Enforce server-configured Bearer token auth; returns True if authorized."""
        expected = self.server.auth_token
        if not expected:
            return True
        raw_auth = self.headers.get("Authorization", "").strip()
        prefix = "Bearer "
        if not raw_auth.startswith(prefix):
            self._send_json(
                int(HTTPStatus.UNAUTHORIZED),
                {
                    "status": "error",
                    "error_code": "ERR_UNAUTHORIZED",
                    "error_message": "Missing or invalid Bearer Authorization header.",
                },
            )
            return False
        provided = raw_auth[len(prefix) :].strip()
        if not hmac.compare_digest(provided, expected):
            self._send_json(
                int(HTTPStatus.UNAUTHORIZED),
                {
                    "status": "error",
                    "error_code": "ERR_UNAUTHORIZED",
                    "error_message": "Invalid Bearer Authorization token.",
                },
            )
            return False
        return True

    def _send_json(
        self,
        status_code: int,
        body: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(body, default=str).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for h_key, h_val in extra_headers.items():
                self.send_header(h_key, h_val)
        self._emit_cors_headers()
        traceparent = self.headers.get("traceparent")
        if traceparent:
            self.send_header("traceparent", traceparent)
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        """Handle CORS preflight for explicitly allowlisted browser/Electron clients."""
        origin = self.headers.get("Origin", "").strip()
        if origin and not _is_cors_origin_allowed(origin, self.server.cors_allowed_origins):
            self._send_json(
                int(HTTPStatus.FORBIDDEN),
                {
                    "status": "error",
                    "error_code": "ERR_CORS_ORIGIN_FORBIDDEN",
                    "error_message": f"Origin '{origin}' is not in the allowed CORS origin list.",
                },
            )
            return
        self.send_response(int(HTTPStatus.NO_CONTENT))
        self._emit_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _read_raw_body(self) -> bytes:
        raw_len = self.headers.get("Content-Length", "0").strip()
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length: {raw_len!r}") from exc
        if length < 0 or length > _MAX_BODY_BYTES:
            raise ValueError(f"Payload length {length} outside [0, {_MAX_BODY_BYTES}]")
        if length == 0:
            return b""
        return self.rfile.read(length)

    def _read_json_body(self) -> dict[str, Any]:
        data = self._read_raw_body()
        if not data:
            return {}
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object.")
        return parsed

    def _send_ndjson(self, status_code: int, events: Any) -> None:
        from dervgen_serving._streaming import send_ndjson_chunked

        send_ndjson_chunked(self, status_code, iter(events))

    def do_GET(self) -> None:
        """Handle ``GET /healthz``, ``GET /v1/models``, and ``GET /v1/jobs/{job_id}``."""
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path in ("/healthz", "/health"):
            self._send_json(int(HTTPStatus.OK), self.server.engine.health())
            return
        if not self._require_bearer_auth():
            return
        if path == "/v1/models":
            self._send_json(int(HTTPStatus.OK), self.server.engine.list_models())
            return
        if path.startswith(ROUTE_SYNAPSE_JOBS_PREFIX):
            job_id = path[len(ROUTE_SYNAPSE_JOBS_PREFIX) :].strip()
            receipt = self.server.engine._synapse_contract_jobs.get(job_id)
            if receipt is None:
                self._send_json(
                    int(HTTPStatus.NOT_FOUND),
                    {
                        "contract_version": SYNAPSE_CONTRACT_VERSION,
                        "state": "failed",
                        "error": f"Unknown synapse contract job_id: {job_id}",
                        "exit_code": 10,
                        "training_allowed": False,
                    },
                    extra_headers={HEADER_DERVGEN_CONTRACT: SYNAPSE_CONTRACT_VERSION},
                )
                return
            self._send_json(
                int(HTTPStatus.OK),
                receipt,
                extra_headers={HEADER_DERVGEN_CONTRACT: SYNAPSE_CONTRACT_VERSION},
            )
            return
        if path.startswith("/v1/reverse/jobs/"):
            job_id = path[len("/v1/reverse/jobs/") :].strip()
            with self.server.engine._lock:
                receipt = self.server.engine._reverse_extract_jobs.get(job_id)
            if receipt is None:
                self._send_json(
                    int(HTTPStatus.NOT_FOUND),
                    {
                        "status": "error",
                        "error_message": f"Unknown reverse extraction job_id: {job_id}",
                    },
                )
                return
            self._send_json(int(HTTPStatus.OK), dict(receipt))
            return
        if path.startswith("/v1/jobs/"):
            job_id = path[len("/v1/jobs/") :].strip()
            if not job_id:
                self._send_json(int(HTTPStatus.NOT_FOUND), {"error": "Missing job_id"})
                return
            code, payload = self.server.engine.get_job(job_id)
            self._send_json(code, payload)
            return
        self._send_json(int(HTTPStatus.NOT_FOUND), {"error": f"Unknown path: {path}"})

    def _handle_embedding_route(self, path: str) -> None:
        """Handle RFC 0128 CLIP/DINOv2 embedding routes (multipart + JSON, SSRF & HMAC safe)."""
        content_type = self.headers.get("Content-Type", "").strip()
        multipart_images: list[bytes] | None = None
        try:
            if not path.endswith("/encode-text") and content_type.lower().startswith(
                "multipart/form-data"
            ):
                raw_body = self._read_raw_body()
                multipart_images, form_fields = parse_multipart_images(content_type, raw_body)
                body: dict[str, Any] = dict(form_fields)
            else:
                body = self._read_json_body()
        except Exception as exc:
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "status": "error",
                    "error_code": "ERR_INVALID_REQUEST",
                    "error_message": str(exc),
                },
            )
            return

        cb_url = str(body.get("callback_url", "")).strip()
        embed_svc = self.server.engine.embedding_service
        try:
            if cb_url:
                validate_outbound_url(cb_url, purpose="callback")
            if path.endswith("/encode-text"):
                result = self.server.engine.execute_embedding(
                    "clip_embed",
                    lambda: embed_svc.encode_text(str(body.get("text", ""))),
                )
            elif path.endswith("/encode-image"):
                raw_imgs = (
                    multipart_images
                    if multipart_images is not None
                    else collect_image_payloads(body)
                )
                result = self.server.engine.execute_embedding(
                    "clip_embed",
                    lambda: embed_svc.encode_images_clip(raw_imgs),
                )
            else:
                raw_imgs = (
                    multipart_images
                    if multipart_images is not None
                    else collect_image_payloads(body)
                )
                result = self.server.engine.execute_embedding(
                    "dinov2_embed",
                    lambda: embed_svc.encode_multiview_dinov2(raw_imgs),
                )
        except InsufficientVramError as exc:
            self._send_json(
                int(HTTPStatus.SERVICE_UNAVAILABLE),
                {
                    "status": "error",
                    "error_code": "ERR_INSUFFICIENT_VRAM",
                    "exit_code": 30,
                    "error_message": str(exc),
                },
            )
            return
        except VramBusyRetryError as exc:
            self._send_json(
                int(HTTPStatus.SERVICE_UNAVAILABLE),
                {
                    "status": "error",
                    "error_code": "ERR_VRAM_BUSY",
                    "exit_code": 30,
                    "error_message": str(exc),
                },
            )
            return
        except EmbeddingWeightsUnavailableError as exc:
            self._send_json(
                int(HTTPStatus.SERVICE_UNAVAILABLE),
                {
                    "status": "error",
                    "error_code": exc.error_code,
                    "exit_code": exc.exit_code,
                    "error_message": str(exc),
                    "agent_fix_hint": exc.agent_fix_hint,
                },
            )
            return
        except UnsafeMediaRequestError as exc:
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "status": "error",
                    "error_code": exc.error_code,
                    "error_message": str(exc),
                },
            )
            return
        except (ValueError, OSError) as exc:
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "status": "error",
                    "error_code": "ERR_INVALID_REQUEST",
                    "error_message": str(exc),
                },
            )
            return

        if cb_url:
            cb_payload = build_vault_callback_payload(
                asset_id=str(body.get("asset_id", "")),
                version_id=str(body.get("version_id", "")),
                result=result,
            )
            try:
                cb_status = post_catalog_embedding_callback(
                    cb_url,
                    cb_payload,
                    hmac_secret=resolve_callback_secret(),
                )
                result["callback_dispatched"] = True
                result["callback_status"] = cb_status
            except urllib.error.HTTPError as cb_exc:
                logger.warning("Embedding callback HTTP error for %s: %s", cb_url, cb_exc)
                result["callback_dispatched"] = False
                result["callback_status"] = int(cb_exc.code)
                result["callback_error"] = str(cb_exc)
            except Exception as cb_exc:
                logger.warning("Embedding callback delivery failed for %s: %s", cb_url, cb_exc)
                result["callback_dispatched"] = False
                result["callback_status"] = None
                result["callback_error"] = str(cb_exc)
        self._send_json(int(HTTPStatus.OK), result)

    @staticmethod
    def _validate_reverse_corpus_uri(raw_uri: str) -> str:
        """Enforce canonical ``vault://`` or public ``https://`` corpus_uri (PLAN-0280 NEG-280-04)."""
        uri = raw_uri.strip()
        if not uri:
            raise ValueError("corpus_uri must be a non-empty canonical vault:// or https:// URI.")
        if any(ord(ch) < 32 or ch.isspace() for ch in uri):
            raise ValueError("corpus_uri must not contain whitespace or control characters.")
        if ".." in uri or "\\" in uri:
            raise ValueError(
                "corpus_uri must not contain path traversal segments ('..' or '\\\\')."
            )
        parsed = urllib.parse.urlsplit(uri)
        scheme = parsed.scheme.lower()
        if scheme not in ("vault", "https"):
            raise ValueError(
                f"Unsupported corpus_uri scheme '{scheme or '<none>'}': only 'vault://' and 'https://' are allowed."
            )
        if parsed.username or parsed.password:
            raise ValueError("corpus_uri must not embed userinfo credentials.")
        if scheme == "vault":
            if not (parsed.netloc or parsed.path.lstrip("/")):
                raise ValueError("vault:// corpus_uri must specify an object path.")
            return uri
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not host:
            raise ValueError("https:// corpus_uri must include a valid hostname.")
        if host in ("localhost", "ip6-localhost", "ip6-loopback") or host.endswith(
            (".localhost", ".local", ".internal")
        ):
            raise ValueError(f"Blocked loopback/internal https host in corpus_uri: '{host}'.")
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            addr = None
        if addr is not None and (
            addr.is_loopback
            or addr.is_private
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
        ):
            raise ValueError(f"Blocked non-public IP address in corpus_uri: '{host}'.")
        return uri

    def _handle_reverse_extract_route(self) -> None:
        """Handle ``POST /v1/reverse/extract`` forwarded by grand-studio :8091 Go BFF (PLAN-0265 / PLAN-0280)."""
        allowed_routes = frozenset(
            {"fullbook_outline", "world_distill", "ingest_corpus", "ingest_script"}
        )
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {"status": "error", "error_message": str(exc)},
            )
            return

        work_id = str(body.get("work_id", "")).strip()
        if not work_id:
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "status": "error",
                    "error_message": "work_id and canonical vault:// or https:// corpus_uri are required.",
                },
            )
            return
        try:
            corpus_uri = self._validate_reverse_corpus_uri(str(body.get("corpus_uri", "")))
        except ValueError as exc:
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {"status": "error", "error_message": str(exc)},
            )
            return

        chapter_range = body.get("chapter_range")
        if chapter_range is not None and (
            not isinstance(chapter_range, list)
            or len(chapter_range) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in chapter_range)
            or chapter_range[0] < 1
            or chapter_range[1] < chapter_range[0]
        ):
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "status": "error",
                    "error_message": "chapter_range must be a 2-element [start, end] integer list with 1 <= start <= end.",
                },
            )
            return

        genre_profiles = body.get("genre_profiles")
        if genre_profiles is not None and (
            not isinstance(genre_profiles, list)
            or not all(isinstance(g, str) and g.strip() for g in genre_profiles)
        ):
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "status": "error",
                    "error_message": "genre_profiles must be a list of non-empty strings.",
                },
            )
            return

        raw_route = body.get("extraction_route", "fullbook_outline")
        extraction_route = str(raw_route).strip() if raw_route is not None else "fullbook_outline"
        if not extraction_route:
            extraction_route = "fullbook_outline"
        if extraction_route not in allowed_routes:
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "status": "error",
                    "error_message": (
                        f"Unsupported extraction_route '{extraction_route}'. "
                        f"Allowed: {sorted(allowed_routes)}."
                    ),
                },
            )
            return
        tenant_id = str(body.get("tenant_id", "")).strip()

        from synapse.reverse import __name__ as reverse_pkg_name
        from synapse.reverse import chunk_chapters_and_scenes, detect_genre_profiles

        digest = hashlib.sha256(
            json.dumps(
                {
                    "work_id": work_id,
                    "corpus_uri": corpus_uri,
                    "tenant_id": tenant_id,
                    "extraction_route": extraction_route,
                    "chapter_range": chapter_range,
                    "genre_profiles": genre_profiles,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16]
        job_id = f"synrev_{digest}"

        receipt: dict[str, Any] = {
            "status": "accepted",
            "job_id": job_id,
            "work_id": work_id,
            "corpus_uri": corpus_uri,
            "tenant_id": tenant_id,
            "extraction_route": extraction_route,
            "chapter_range": chapter_range,
            "genre_profiles": genre_profiles or [],
            "backend": reverse_pkg_name,
            "poll_url": f"/v1/reverse/jobs/{job_id}",
            "created_at_unix": round(time.time(), 3),
        }

        inline_text = body.get("inline_corpus_text")
        if inline_text is not None:
            if not isinstance(inline_text, str) or not inline_text.strip():
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {
                        "status": "error",
                        "error_message": "inline_corpus_text must be a non-empty string when provided.",
                    },
                )
                return
            chapters = chunk_chapters_and_scenes(inline_text)
            detected = detect_genre_profiles(inline_text)
            receipt["status"] = "completed"
            receipt["summary"] = {
                "chapter_count": len(chapters),
                "detected_genre_profiles": list(detected),
            }

        with self.server.engine._lock:
            self.server.engine._reverse_extract_jobs[job_id] = receipt
            self.server.engine._reverse_extract_jobs.move_to_end(job_id)
            while len(self.server.engine._reverse_extract_jobs) > 1024:
                self.server.engine._reverse_extract_jobs.popitem(last=False)

        http_status = (
            int(HTTPStatus.OK) if receipt["status"] == "completed" else int(HTTPStatus.ACCEPTED)
        )
        self._send_json(http_status, receipt)

    def _handle_synapse_contract_route(self, path: str) -> None:
        """Handle RFC 0155 ``dervgen.synapse_service.v1`` contract routes."""
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "contract_version": SYNAPSE_CONTRACT_VERSION,
                    "state": "failed",
                    "error": str(exc),
                    "exit_code": 10,
                    "training_allowed": False,
                },
                extra_headers={HEADER_DERVGEN_CONTRACT: SYNAPSE_CONTRACT_VERSION},
            )
            return
        status_code, resp_body = dispatch_synapse_contract_request(
            path,
            body,
            job_store=self.server.engine._synapse_contract_jobs,
        )
        self._send_json(
            status_code,
            resp_body,
            extra_headers={HEADER_DERVGEN_CONTRACT: SYNAPSE_CONTRACT_VERSION},
        )

    def do_POST(self) -> None:
        """Handle ``POST /v1/{service}`` and ``POST /v1/{service}/jobs[?stream=ndjson]``."""
        if not self._require_bearer_auth():
            return
        path_only, _, query = self.path.partition("?")
        path = path_only.rstrip("/")
        if path in SYNAPSE_CONTRACT_ROUTES:
            self._handle_synapse_contract_route(path)
            return
        if path == "/v1/reverse/extract":
            self._handle_reverse_extract_route()
            return
        if path in (
            "/encode-text",
            "/v1/clip/encode-text",
            "/encode-image",
            "/v1/clip/encode-image",
            "/encode-shape-768",
            "/v1/dinov2/encode-multiview",
        ):
            self._handle_embedding_route(path)
            return
        if not path.startswith("/v1/"):
            self._send_json(int(HTTPStatus.NOT_FOUND), {"error": f"Unknown path: {path}"})
            return
        parts = [p for p in path[len("/v1/") :].split("/") if p]
        if not parts:
            self._send_json(int(HTTPStatus.NOT_FOUND), {"error": "Missing service name"})
            return
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {"status": "error", "error_message": str(exc)},
            )
            return

        if len(parts) == 1:
            idem = self.headers.get("Idempotency-Key", "")
            code, resp = self.server.engine.infer(parts[0], body, idempotency_key=idem)
            self._send_json(code, resp)
            return
        if len(parts) == 2 and parts[1] == "jobs":
            if "stream=ndjson" in query:
                code, event_iter = self.server.engine.iter_job_events(parts[0], body)
                self._send_ndjson(code, event_iter)
                return
            code, resp = self.server.engine.submit_job(parts[0], body)
            self._send_json(code, resp)
            return
        self._send_json(int(HTTPStatus.NOT_FOUND), {"error": f"Unknown path: {path}"})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    *,
    service: str = "",
    cas_dir: Path | None = None,
    allow_mock: bool = False,
    allow_synthetic_reference: bool = False,
    strict_real_3d: bool | None = None,
    commercial_only: bool | None = None,
    allow_non_commercial: bool = False,
    adapters: dict[str, BaseServingAdapter] | None = None,
    gpu_profile: str | None = None,
    embedding_service: CatalogEmbeddingService | None = None,
    auth_token: str | None = None,
    cors_allowed_origins: tuple[str, ...] | None = None,
    allow_unauthenticated_non_loopback: bool = False,
) -> ServingHTTPServer:
    """Create a configured threaded HTTP serving instance."""
    engine = ServingEngine(
        adapters=adapters,
        cas_dir=cas_dir,
        service_filter=service,
        allow_mock=allow_mock,
        allow_synthetic_reference=allow_synthetic_reference,
        strict_real_3d=strict_real_3d,
        commercial_only=commercial_only,
        allow_non_commercial=allow_non_commercial,
        gpu_profile=gpu_profile,
        embedding_service=embedding_service,
    )
    return ServingHTTPServer(
        (host, port),
        engine,
        auth_token=auth_token,
        cors_allowed_origins=cors_allowed_origins,
        allow_unauthenticated_non_loopback=allow_unauthenticated_non_loopback,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dervgen-serving",
        description="DervGen multi-model GPU inference server (RFC 0093)",
    )
    parser.add_argument(
        "--service",
        "--model",
        dest="service",
        default=os.environ.get("SERVICE_NAME", ""),
        help="Optional single service/model to host (default: all registered services).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("DERVGEN_SERVING_HOST", "127.0.0.1"),
        help="Bind host address (pass 0.0.0.0 explicitly in container workloads).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("DERVGEN_SERVING_PORT", "8080")),
        help="Bind TCP port (default: 8080).",
    )
    parser.add_argument(
        "--cas-dir",
        default="",
        help="Override CAS directory (default: FOUNDRY_CAS_DIR or /var/lib/foundry/cas).",
    )
    parser.add_argument(
        "--allow-mock",
        action="store_true",
        help="Enable schema-valid synthetic outputs when GPU/CAS weights are absent (test only).",
    )
    parser.add_argument(
        "--commercial-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce commercial licensing firewall (default: true; pass --no-commercial-only to allow Research-NC models).",
    )
    parser.add_argument(
        "--check-weights",
        action="store_true",
        help="Verify CAS weights for active services and exit 0 (ready) or 30 (unavailable).",
    )
    parser.add_argument(
        "--gpu-profile",
        default=os.environ.get("DERVGEN_GPU_PROFILE", "auto"),
        choices=[
            "auto",
            "t4",
            "l4",
            "a100",
            "colab-t4",
            "colab-l4",
            "colab-a100-40g",
            "colab-a100-80g",
        ],
        help="GPU VRAM budget profile (auto, t4, l4, a100; default: DERVGEN_GPU_PROFILE or auto).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run blocking HTTP inference server until SIGINT/SIGTERM."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args(argv)
    cas_path = Path(args.cas_dir) if args.cas_dir else None
    if bool(args.check_weights):
        engine = ServingEngine(
            cas_dir=cas_path,
            service_filter=args.service,
            allow_mock=bool(args.allow_mock),
            gpu_profile=args.gpu_profile,
        )
        try:
            health = engine.health(include_internal_paths=True)
            weights_map = health["weights_ready"]
            runtime_map = health.get("runtime_ready", {})
            missing = [
                k
                for k, ok in sorted(weights_map.items())
                if not (bool(ok) or bool(runtime_map.get(k, False)))
            ]
            ready = len(missing) == 0
            exit_code = 0 if (ready or bool(args.allow_mock)) else 30
            sys.stdout.write(
                json.dumps(
                    {
                        "status": "ok" if exit_code == 0 else "error",
                        "exit_code": exit_code,
                        "cas_dir": health["cas_dir"],
                        "missing_services": missing,
                        "weights_ready": weights_map,
                        "runtime_ready": runtime_map,
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
            return exit_code
        finally:
            engine.close()

    server = create_http_server(
        args.host,
        args.port,
        service=args.service,
        cas_dir=cas_path,
        allow_mock=bool(args.allow_mock),
        commercial_only=bool(args.commercial_only),
        allow_non_commercial=not bool(args.commercial_only),
        gpu_profile=args.gpu_profile,
    )
    logger.info(
        "dervgen_serving listening on %s:%s (services=%s, cas_dir=%s)",
        args.host,
        server.server_address[1],
        sorted(server.engine.adapters.keys()),
        server.engine.cas_dir,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

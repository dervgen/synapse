"""HTTP/1.1 transport server and request handler for ``dervgen_serving`` (RFC 0093)."""

from __future__ import annotations

import hmac
import json
import logging
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

from dervgen_serving._embedding_http import handle_embedding_route
from dervgen_serving._reverse_http import (
    handle_reverse_extract_route,
    handle_reverse_job_get,
    validate_reverse_corpus_uri,
)
from dervgen_serving._server_security import (
    _assert_non_loopback_auth,
    _is_cors_origin_allowed,
    _resolve_cors_allowed_origins,
)
from dervgen_serving.synapse_contract import (
    HEADER_DERVGEN_CONTRACT,
    ROUTE_SYNAPSE_JOBS_PREFIX,
    SYNAPSE_CONTRACT_ROUTES,
    SYNAPSE_CONTRACT_VERSION,
    dispatch_synapse_contract_request,
)

if TYPE_CHECKING:
    from dervgen_serving.server import ServingEngine

logger = logging.getLogger("dervgen_serving.server")

_MAX_BODY_BYTES = 32 * 1024 * 1024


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

    def _service_filter_allows_route(self, required: frozenset[str], path: str) -> bool:
        """Enforce single-service isolation when ``engine.service_filter`` is set."""
        sf = self.server.engine.service_filter
        if not sf:
            return True
        if sf in required or any(svc in self.server.engine.adapters for svc in required):
            return True
        self._send_json(
            int(HTTPStatus.NOT_FOUND),
            {
                "status": "error",
                "error_code": "ERR_SERVICE_DISABLED",
                "error_message": f"Route '{path}' is disabled under --service '{sf}'.",
            },
        )
        return False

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
            if not self._service_filter_allows_route(
                frozenset({"synapse_contract", "blueprint"}), path
            ):
                return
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
            if not self._service_filter_allows_route(frozenset({"reverse_extract"}), path):
                return
            job_id = path[len("/v1/reverse/jobs/") :].strip()
            handle_reverse_job_get(self, job_id)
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
        """Delegate RFC 0128 CLIP/DINOv2 embedding routes."""
        handle_embedding_route(self, path)

    @staticmethod
    def _validate_reverse_corpus_uri(raw_uri: str) -> str:
        """Validate canonical ``vault://`` or public ``https://`` corpus_uri."""
        return validate_reverse_corpus_uri(raw_uri)

    def _handle_reverse_extract_route(self) -> None:
        """Delegate ``POST /v1/reverse/extract`` route."""
        handle_reverse_extract_route(self)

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
            adapters=self.server.engine.adapters,
            cas_dir=self.server.engine.cas_dir,
            commercial_only=self.server.engine.commercial_only,
            exec_lock=self.server.engine._gpu_exec_lock,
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
            if not self._service_filter_allows_route(
                frozenset({"synapse_contract", "blueprint"}), path
            ):
                return
            self._handle_synapse_contract_route(path)
            return
        if path == "/v1/reverse/extract":
            if not self._service_filter_allows_route(frozenset({"reverse_extract"}), path):
                return
            self._handle_reverse_extract_route()
            return
        if path in (
            "/encode-text",
            "/v1/clip/encode-text",
            "/encode-image",
            "/v1/clip/encode-image",
        ):
            if not self._service_filter_allows_route(frozenset({"clip_embed"}), path):
                return
            self._handle_embedding_route(path)
            return
        if path in (
            "/encode-shape-768",
            "/v1/dinov2/encode-multiview",
        ):
            if not self._service_filter_allows_route(frozenset({"dinov2_embed"}), path):
                return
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

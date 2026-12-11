"""Hardening unit tests for HttpFoundaryTransport (PLAN-0210 PR-210-07 / CTR-210-05).

Covers:
- Canonical ``FOUNDRY_URL`` / ``FOUNDRY_API_TOKEN`` precedence vs deprecated
  ``FOUNDARY_URL`` / ``FOUNDARY_API_TOKEN`` fallback with deprecation warnings.
- StudioTunnel ``loopback://agent/{machine_id}`` endpoint resolution, dispatch,
  and polling unwrapping ``api.Response.data`` and reading ``TunnelJob.artifacts``.
- ``_endpoint_cache`` TTL expiration and automatic eviction on HTTP 5xx/404 and
  connection errors.
- Bounded exponential-backoff retries on idempotent GETs (``resolve_service_endpoint``,
  ``list_serving_recipes``, ``poll_job``) and URL path quoting of ``job_id`` and
  ``machine_id``.
"""

from __future__ import annotations

import io
import json
import logging
import threading
import urllib.error
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import patch

import pytest
from synapse.bridge.foundary_client import (
    CANONICAL_FOUNDARY_SERVICE_NAMES,
    FoundaryClient,
    FoundaryRequest,
    HttpFoundaryTransport,
)
from synapse.errors import BackendUnavailableError, ContractValidationError


class _FakeHTTPResponse:
    """Minimal context-manager response object matching urllib response interface."""

    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))
        self.status = status

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _http_error(url: str, code: int, reason: str = "error") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url=url,
        code=code,
        msg=reason,
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b""),
    )


# -----------------------------------------------------------------------
# 1. Canonical FOUNDRY_* vs deprecated FOUNDARY_* environment variables
# -----------------------------------------------------------------------


def test_canonical_foundry_env_vars_take_precedence_without_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Canonical FOUNDRY_URL and FOUNDRY_API_TOKEN win over legacy vars with no warning."""
    monkeypatch.setenv("FOUNDRY_URL", "http://127.0.0.1:9100")
    monkeypatch.setenv("FOUNDARY_URL", "http://127.0.0.1:9200")
    monkeypatch.setenv("FOUNDRY_API_TOKEN", "fdy-canonical-token")
    monkeypatch.setenv("FOUNDARY_API_TOKEN", "fdy-legacy-token")
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_AUTH_TOKEN", raising=False)

    with caplog.at_level(logging.WARNING, logger="synapse.bridge.foundary_client"):
        transport = HttpFoundaryTransport(allow_loopback=True)

    assert transport._control_url == "http://127.0.0.1:9100"
    assert transport._auth_token == "fdy-canonical-token"
    assert caplog.records == []


def test_legacy_foundary_env_vars_fallback_with_deprecation_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Deprecated FOUNDARY_URL and FOUNDARY_API_TOKEN still work and log warnings."""
    monkeypatch.delenv("FOUNDRY_URL", raising=False)
    monkeypatch.delenv("FOUNDRY_API_TOKEN", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("FOUNDARY_URL", "http://127.0.0.1:9200")
    monkeypatch.setenv("FOUNDARY_API_TOKEN", "fdy-legacy-token")

    with caplog.at_level(logging.WARNING, logger="synapse.bridge.foundary_client"):
        transport = HttpFoundaryTransport(allow_loopback=True)

    assert transport._control_url == "http://127.0.0.1:9200"
    assert transport._auth_token == "fdy-legacy-token"
    messages = [rec.getMessage() for rec in caplog.records]
    assert any("FOUNDARY_URL" in msg and "FOUNDRY_URL" in msg for msg in messages)
    assert any("FOUNDARY_API_TOKEN" in msg and "FOUNDRY_API_TOKEN" in msg for msg in messages)


def test_explicit_constructor_args_do_not_log_legacy_deprecation(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Explicit control_url and auth_token bypass legacy env vars without warnings."""
    monkeypatch.delenv("FOUNDRY_URL", raising=False)
    monkeypatch.delenv("FOUNDRY_API_TOKEN", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("FOUNDARY_URL", "http://127.0.0.1:9200")
    monkeypatch.setenv("FOUNDARY_API_TOKEN", "fdy-legacy-token")

    with caplog.at_level(logging.WARNING, logger="synapse.bridge.foundary_client"):
        transport = HttpFoundaryTransport(
            control_url="http://127.0.0.1:9300",
            auth_token="explicit-token",
            allow_loopback=True,
        )

    assert transport._control_url == "http://127.0.0.1:9300"
    assert transport._auth_token == "explicit-token"
    assert caplog.records == []


# -----------------------------------------------------------------------
# 2. StudioTunnel loopback://agent/{machine_id} dispatch & poll
# -----------------------------------------------------------------------


def _start_studio_tunnel_stub(
    *,
    machine_id: str = "colab-l4-01",
    fail_message: str = "",
) -> tuple[ThreadingHTTPServer, dict[str, Any]]:
    """Launch a local HTTP stub matching Foundary's api.Response + TunnelJob wire schema."""
    state: dict[str, Any] = {
        "dispatch_requests": [],
        "poll_count": 0,
        "endpoint_lookups": 0,
        "job_counter": 0,
    }

    class _TunnelHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path.startswith("/api/v1/serving/endpoints/"):
                state["endpoint_lookups"] += 1
                svc = path.rsplit("/", 1)[-1]
                self._send_json(
                    int(HTTPStatus.OK),
                    {
                        "code": 200,
                        "message": "success",
                        "data": {
                            "service": svc,
                            "endpoint_url": f"loopback://agent/{machine_id}",
                            "endpoints": [
                                {
                                    "workload_id": "wl-1",
                                    "endpoint_url": f"loopback://agent/{machine_id}",
                                    "status": "healthy",
                                }
                            ],
                        },
                    },
                )
                return

            if path.startswith("/api/v1/serving/tunnel/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                state["poll_count"] += 1
                if fail_message:
                    self._send_json(
                        int(HTTPStatus.OK),
                        {
                            "code": 200,
                            "message": "success",
                            "data": {
                                "job_id": job_id,
                                "machine_id": machine_id,
                                "service": "trellis2",
                                "status": "failed",
                                "progress_pct": 25,
                                "error_message": fail_message,
                            },
                        },
                    )
                    return

                if state["poll_count"] == 1:
                    self._send_json(
                        int(HTTPStatus.OK),
                        {
                            "code": 200,
                            "message": "success",
                            "data": {
                                "job_id": job_id,
                                "machine_id": machine_id,
                                "service": "trellis2",
                                "status": "running",
                                "progress_pct": 50,
                            },
                        },
                    )
                else:
                    self._send_json(
                        int(HTTPStatus.OK),
                        {
                            "code": 200,
                            "message": "success",
                            "data": {
                                "job_id": job_id,
                                "machine_id": machine_id,
                                "service": "trellis2",
                                "status": "completed",
                                "progress_pct": 100,
                                "artifacts": {
                                    "glb": "s3://bucket/out.glb",
                                    "preview": "s3://bucket/preview.png",
                                },
                            },
                        },
                    )
                return

            self._send_json(int(HTTPStatus.NOT_FOUND), {"code": 404, "message": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            content_len = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(content_len).decode("utf-8"))
            state["dispatch_requests"].append(
                {
                    "path": path,
                    "auth": self.headers.get("Authorization", ""),
                    "idempotency_key": self.headers.get("Idempotency-Key", ""),
                    "body": body,
                }
            )
            state["job_counter"] += 1
            jid = f"tjob_{state['job_counter']:04d}"
            self._send_json(
                int(HTTPStatus.ACCEPTED),
                {
                    "code": 202,
                    "message": "tunnel job dispatched",
                    "data": {
                        "job_id": jid,
                        "machine_id": machine_id,
                        "service": body.get("service", ""),
                        "model_id": body.get("model_id", ""),
                        "status": "queued",
                        "progress_pct": 0,
                    },
                },
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _TunnelHandler)
    srv.daemon_threads = True
    return srv, state


def test_loopback_agent_studio_tunnel_sync_and_async_dispatch_poll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """loopback://agent/{id} dispatches and polls Foundary StudioTunnel unwrapping data.artifacts."""
    srv, state = _start_studio_tunnel_stub(machine_id="colab-l4-01")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        ctrl_url = f"http://127.0.0.1:{srv.server_address[1]}"
        monkeypatch.setenv("FOUNDRY_URL", ctrl_url)
        monkeypatch.setenv("FOUNDRY_API_TOKEN", "fdy-tunnel-tok")
        monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
        monkeypatch.delenv("DERVGEN_SERVING_AUTH_TOKEN", raising=False)

        transport = HttpFoundaryTransport(
            allow_loopback=True,
            tunnel_poll_interval_seconds=0.01,
        )
        assert transport.resolve_service_endpoint("trellis2") == "loopback://agent/colab-l4-01"

        client = FoundaryClient(transport)
        resp = client.infer(
            "trellis2",
            inputs={"input_urls": ["https://minio.local/a.png"], "seed": 42},
            params={"steps": 16},
        )
        assert resp.status == "ok"
        assert resp.service == "trellis2"
        assert resp.outputs == {
            "glb": "s3://bucket/out.glb",
            "preview": "s3://bucket/preview.png",
        }
        assert state["poll_count"] == 2
        assert len(state["dispatch_requests"]) == 1
        dispatched = state["dispatch_requests"][0]
        assert dispatched["path"] == "/api/v1/serving/tunnel/colab-l4-01/dispatch"
        assert dispatched["auth"] == "Bearer fdy-tunnel-tok"
        assert len(dispatched["idempotency_key"]) == 64
        assert dispatched["body"]["service"] == "trellis2"
        assert dispatched["body"]["model_id"] == "trellis2"
        assert dispatched["body"]["input_urls"] == ["https://minio.local/a.png"]
        assert dispatched["body"]["params"]["steps"] == 16
        assert dispatched["body"]["params"]["inputs"]["seed"] == 42

        # Async submit_job + poll_job also works end-to-end
        state["poll_count"] = 0
        async_resp = client.infer(
            "trellis2",
            inputs={"input_urls": ["https://minio.local/b.png"]},
            async_mode=True,
            timeout_seconds=5.0,
        )
        assert async_resp.status == "ok"
        assert async_resp.outputs["glb"] == "s3://bucket/out.glb"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_loopback_agent_endpoint_allowed_without_allow_loopback_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production mode (allow_loopback=False) accepts loopback://agent/{id} from control plane."""
    monkeypatch.setattr(
        "synapse.bridge.http_security.validate_safe_url",
        lambda url: (url, ["10.20.30.40"]),
    )
    transport = HttpFoundaryTransport(
        control_url="https://foundry.internal",
        auth_token="tok-prod",
        allow_loopback=False,
        tunnel_poll_interval_seconds=0.01,
    )
    seen_urls: list[str] = []

    def _fake_open(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        seen_urls.append(req.full_url)
        if req.full_url.endswith("/api/v1/serving/endpoints/sam2"):
            return _FakeHTTPResponse(
                {
                    "code": 200,
                    "message": "success",
                    "data": {"service": "sam2", "endpoint_url": "loopback://agent/colab:gpu+0"},
                }
            )
        if "/api/v1/serving/tunnel/colab%3Agpu%2B0/dispatch" in req.full_url:
            return _FakeHTTPResponse(
                {
                    "code": 202,
                    "message": "tunnel job dispatched",
                    "data": {"job_id": "tjob_q1", "service": "sam2", "status": "queued"},
                },
                status=202,
            )
        if req.full_url.endswith("/api/v1/serving/tunnel/jobs/tjob_q1"):
            return _FakeHTTPResponse(
                {
                    "code": 200,
                    "message": "success",
                    "data": {
                        "job_id": "tjob_q1",
                        "service": "sam2",
                        "status": "completed",
                        "progress_pct": 100,
                        "artifacts": {"mask_uri": "s3://bucket/mask.png"},
                    },
                }
            )
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    with patch.object(transport, "_open_url", side_effect=_fake_open):
        resp = transport.submit(FoundaryRequest(service="sam2", inputs={"prompt": "hero"}))

    assert resp.status == "ok"
    assert resp.outputs == {"mask_uri": "s3://bucket/mask.png"}
    assert seen_urls == [
        "https://foundry.internal/api/v1/serving/endpoints/sam2",
        "https://foundry.internal/api/v1/serving/tunnel/colab%3Agpu%2B0/dispatch",
        "https://foundry.internal/api/v1/serving/tunnel/jobs/tjob_q1",
    ]


def test_loopback_agent_tunnel_job_failure_raises_exit_30() -> None:
    """Failed StudioTunnel job propagates error_message via BackendUnavailableError (exit 30)."""
    srv, _ = _start_studio_tunnel_stub(machine_id="colab-l4-01", fail_message="CUDA OOM on T4")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        ctrl_url = f"http://127.0.0.1:{srv.server_address[1]}"
        transport = HttpFoundaryTransport(
            control_url=ctrl_url,
            allow_loopback=True,
            tunnel_poll_interval_seconds=0.01,
        )
        with pytest.raises(BackendUnavailableError) as exc_info:
            transport.submit(FoundaryRequest(service="trellis2"))
        assert exc_info.value.exit_code == 30
        assert "CUDA OOM on T4" in str(exc_info.value)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


@pytest.mark.parametrize(
    "bad_endpoint",
    [
        "loopback://evil/colab-01",
        "loopback://agent/",
        "loopback://agent",
        "loopback://agent/a/b",
        "loopback://agent/..",
        "loopback://agent/..%2Fadmin",
        "loopback://agent/colab-01?x=1",
        "loopback://agent/colab-01#frag",
        "loopback://agent:8080/colab-01",
    ],
)
def test_invalid_loopback_tunnel_endpoints_rejected(bad_endpoint: str) -> None:
    """Malformed or traversal loopback:// endpoints fail closed with ContractValidationError."""
    transport = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9999",
        allow_loopback=True,
    )
    with (
        patch.object(
            transport,
            "_open_url",
            return_value=_FakeHTTPResponse(
                {"code": 200, "data": {"service": "sam2", "endpoint_url": bad_endpoint}}
            ),
        ),
        pytest.raises(ContractValidationError) as exc_info,
    ):
        transport.resolve_service_endpoint("sam2")
    assert exc_info.value.exit_code == 10


# -----------------------------------------------------------------------
# 3. _endpoint_cache TTL expiry & eviction on 5xx / 404 / connection errors
# -----------------------------------------------------------------------


def test_endpoint_cache_ttl_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cached endpoints are reused before TTL and re-fetched after TTL expires."""
    clock = {"now": 1000.0}
    monkeypatch.setattr("synapse.bridge.foundary_client.time.monotonic", lambda: clock["now"])

    transport = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9000",
        allow_loopback=True,
        endpoint_cache_ttl_seconds=30.0,
    )
    endpoints = iter(["http://127.0.0.1:8101", "http://127.0.0.1:8102"])
    lookup_calls = 0

    def _fake_open(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal lookup_calls
        lookup_calls += 1
        assert req.full_url.endswith("/api/v1/serving/endpoints/sam2")
        return _FakeHTTPResponse(
            {"code": 200, "data": {"service": "sam2", "endpoint_url": next(endpoints)}}
        )

    with patch.object(transport, "_open_url", side_effect=_fake_open):
        assert transport.resolve_service_endpoint("sam2") == "http://127.0.0.1:8101"
        assert lookup_calls == 1

        # Within 30s TTL -> served from cache without hitting control plane
        clock["now"] = 1025.0
        assert transport.resolve_service_endpoint("sam2") == "http://127.0.0.1:8101"
        assert lookup_calls == 1

        # Past 30s TTL -> expired and refreshed from control plane
        clock["now"] = 1030.5
        assert transport.resolve_service_endpoint("sam2") == "http://127.0.0.1:8102"
        assert lookup_calls == 2


def test_endpoint_cache_eviction_on_503_404_and_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached endpoint is automatically evicted on 5xx, 404, or connection errors (not 400)."""
    monkeypatch.setattr("synapse.bridge.foundary_client.time.sleep", lambda _s: None)

    transport = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9000",
        allow_loopback=True,
        max_retries=1,
        endpoint_cache_ttl_seconds=60.0,
    )

    current_ep = {"url": "http://127.0.0.1:8201"}
    behavior: dict[str, Any] = {"mode": "503"}
    lookup_calls = 0

    def _fake_open(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal lookup_calls
        if "/api/v1/serving/endpoints/" in req.full_url:
            lookup_calls += 1
            return _FakeHTTPResponse(
                {"code": 200, "data": {"service": "sam2", "endpoint_url": current_ep["url"]}}
            )
        mode = behavior["mode"]
        if mode == "503":
            raise _http_error(req.full_url, 503, "Service Unavailable")
        if mode == "404":
            raise _http_error(req.full_url, 404, "Not Found")
        if mode == "conn":
            raise urllib.error.URLError("connection refused")
        if mode == "400":
            raise _http_error(req.full_url, 400, "Bad Request")
        return _FakeHTTPResponse({"status": "ok", "service": "sam2", "outputs": {"ok": True}})

    with patch.object(transport, "_open_url", side_effect=_fake_open):
        # 1. Populate cache -> submit gets 503 -> cache evicted -> resolves new endpoint
        assert transport.resolve_service_endpoint("sam2") == "http://127.0.0.1:8201"
        assert "sam2" in transport._endpoint_cache
        with pytest.raises(BackendUnavailableError):
            transport.submit(FoundaryRequest(service="sam2"))
        assert "sam2" not in transport._endpoint_cache

        current_ep["url"] = "http://127.0.0.1:8202"
        assert transport.resolve_service_endpoint("sam2") == "http://127.0.0.1:8202"
        assert lookup_calls == 2

        # 2. submit_job gets 404 -> cache evicted
        behavior["mode"] = "404"
        with pytest.raises(BackendUnavailableError):
            transport.submit_job(FoundaryRequest(service="sam2"))
        assert "sam2" not in transport._endpoint_cache

        # 3. Connection error on submit -> cache evicted
        current_ep["url"] = "http://127.0.0.1:8203"
        assert transport.resolve_service_endpoint("sam2") == "http://127.0.0.1:8203"
        behavior["mode"] = "conn"
        with pytest.raises(BackendUnavailableError):
            transport.submit(FoundaryRequest(service="sam2"))
        assert "sam2" not in transport._endpoint_cache

        # 4. poll_job gets 503 -> cache evicted
        current_ep["url"] = "http://127.0.0.1:8204"
        assert transport.resolve_service_endpoint("sam2") == "http://127.0.0.1:8204"
        behavior["mode"] = "503"
        with pytest.raises(BackendUnavailableError):
            transport.poll_job("job-1", service="sam2")
        assert "sam2" not in transport._endpoint_cache

        # 5. Client 400 Bad Request does NOT evict cached endpoint
        current_ep["url"] = "http://127.0.0.1:8205"
        assert transport.resolve_service_endpoint("sam2") == "http://127.0.0.1:8205"
        behavior["mode"] = "400"
        with pytest.raises(BackendUnavailableError):
            transport.submit(FoundaryRequest(service="sam2"))
        assert "sam2" in transport._endpoint_cache

        # 6. StudioTunnel dispatch 503 also evicts cached loopback://agent/{id} endpoint
        transport._endpoint_cache.clear()
        current_ep["url"] = "loopback://agent/colab-dead-01"
        assert transport.resolve_service_endpoint("sam2") == "loopback://agent/colab-dead-01"
        assert "sam2" in transport._endpoint_cache
        behavior["mode"] = "503"
        with pytest.raises(BackendUnavailableError):
            transport.submit(FoundaryRequest(service="sam2"))
        assert "sam2" not in transport._endpoint_cache


# -----------------------------------------------------------------------
# 4. poll_job URL quoting & transient 503 / connection retries on GETs
# -----------------------------------------------------------------------


def test_poll_job_quotes_special_characters_in_direct_and_tunnel_urls() -> None:
    """poll_job applies urllib.parse.quote(job_id, safe='') for both direct and tunnel routes."""
    unsafe_job_id = "job/../../admin?x=1#frag"
    expected_quoted = "job%2F..%2F..%2Fadmin%3Fx%3D1%23frag"

    # Direct data plane
    direct = HttpFoundaryTransport(serving_url="http://127.0.0.1:8080", allow_loopback=True)
    direct_urls: list[str] = []

    def _fake_direct(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        direct_urls.append(req.full_url)
        return _FakeHTTPResponse(
            {"job_id": unsafe_job_id, "service": "sam2", "state": "succeeded", "progress": 1.0}
        )

    with patch.object(direct, "_open_url", side_effect=_fake_direct):
        st = direct.poll_job(unsafe_job_id, service="sam2")
    assert st.state == "succeeded"
    assert direct_urls == [f"http://127.0.0.1:8080/v1/jobs/{expected_quoted}"]

    # StudioTunnel control plane
    tunnel = HttpFoundaryTransport(
        control_url="http://127.0.0.1:8090",
        serving_url="loopback://agent/colab-01",
        allow_loopback=True,
    )
    tunnel_urls: list[str] = []

    def _fake_tunnel(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        tunnel_urls.append(req.full_url)
        return _FakeHTTPResponse(
            {
                "code": 200,
                "message": "success",
                "data": {
                    "job_id": unsafe_job_id,
                    "service": "sam2",
                    "status": "completed",
                    "progress_pct": 100,
                    "artifacts": {"ok": True},
                },
            }
        )

    with patch.object(tunnel, "_open_url", side_effect=_fake_tunnel):
        st_tunnel = tunnel.poll_job(unsafe_job_id, service="sam2")
    assert st_tunnel.state == "succeeded"
    assert st_tunnel.outputs == {"ok": True}
    assert tunnel_urls == [f"http://127.0.0.1:8090/api/v1/serving/tunnel/jobs/{expected_quoted}"]


def test_idempotent_gets_retry_transient_503_and_connection_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_service_endpoint, list_serving_recipes, and poll_job retry with bounded backoff."""
    sleeps: list[float] = []
    monkeypatch.setattr("synapse.bridge.foundary_client.time.sleep", sleeps.append)

    transport = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9000",
        allow_loopback=True,
        max_retries=4,
        retry_base_delay_seconds=0.5,
        retry_max_delay_seconds=1.5,
    )

    # 1. poll_job retries 503, 502, URLError then succeeds; backoff is bounded at 1.5s
    poll_attempts = 0

    def _flaky_poll(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal poll_attempts
        poll_attempts += 1
        if poll_attempts == 1:
            raise _http_error(req.full_url, 503, "Service Unavailable")
        if poll_attempts == 2:
            raise _http_error(req.full_url, 502, "Bad Gateway")
        if poll_attempts == 3:
            raise urllib.error.URLError("connection reset")
        return _FakeHTTPResponse(
            {"job_id": "j-1", "service": "sam2", "state": "succeeded", "progress": 1.0}
        )

    direct = HttpFoundaryTransport(
        serving_url="http://127.0.0.1:8080",
        allow_loopback=True,
        max_retries=4,
        retry_base_delay_seconds=0.5,
        retry_max_delay_seconds=1.5,
    )
    with patch.object(direct, "_open_url", side_effect=_flaky_poll):
        st = direct.poll_job("j-1", service="sam2")
    assert st.state == "succeeded"
    assert poll_attempts == 4
    assert sleeps == [0.5, 1.0, 1.5]

    # 2. resolve_service_endpoint retries 504 then succeeds
    sleeps.clear()
    ep_attempts = 0

    def _flaky_resolve(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal ep_attempts
        ep_attempts += 1
        if ep_attempts == 1:
            raise _http_error(req.full_url, 504, "Gateway Timeout")
        return _FakeHTTPResponse(
            {"code": 200, "data": {"service": "sam2", "endpoint_url": "http://127.0.0.1:8888"}}
        )

    with patch.object(transport, "_open_url", side_effect=_flaky_resolve):
        assert transport.resolve_service_endpoint("sam2") == "http://127.0.0.1:8888"
    assert ep_attempts == 2
    assert sleeps == [0.5]

    # 3. list_serving_recipes retries 503 then succeeds
    sleeps.clear()
    recipe_attempts = 0

    def _flaky_recipes(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal recipe_attempts
        recipe_attempts += 1
        if recipe_attempts == 1:
            raise _http_error(req.full_url, 503, "Service Unavailable")
        return _FakeHTTPResponse({"code": 200, "data": [{"id": "sam2", "role": "segmentation"}]})

    with patch.object(transport, "_open_url", side_effect=_flaky_recipes):
        recipes = transport.list_serving_recipes(rfc="RFC-0060")
    assert recipes == [{"id": "sam2", "role": "segmentation"}]
    assert recipe_attempts == 2
    assert sleeps == [0.5]

    # 4. StudioTunnel poll_job also retries transient 503 then unwraps data.artifacts
    sleeps.clear()
    tunnel_poll_attempts = 0
    tunnel_transport = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9000",
        serving_url="loopback://agent/colab-01",
        allow_loopback=True,
        max_retries=3,
        retry_base_delay_seconds=0.5,
        retry_max_delay_seconds=2.0,
    )

    def _flaky_tunnel_poll(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal tunnel_poll_attempts
        tunnel_poll_attempts += 1
        if tunnel_poll_attempts == 1:
            raise _http_error(req.full_url, 503, "Service Unavailable")
        return _FakeHTTPResponse(
            {
                "code": 200,
                "message": "success",
                "data": {
                    "job_id": "tjob_retry",
                    "service": "trellis2",
                    "status": "completed",
                    "progress_pct": 100,
                    "artifacts": {"mesh": "s3://bucket/retry.glb"},
                },
            }
        )

    with patch.object(tunnel_transport, "_open_url", side_effect=_flaky_tunnel_poll):
        st_retry = tunnel_transport.poll_job("tjob_retry", service="trellis2")
    assert st_retry.state == "succeeded"
    assert st_retry.outputs == {"mesh": "s3://bucket/retry.glb"}
    assert tunnel_poll_attempts == 2
    assert sleeps == [0.5]

    # 5. Non-transient 404 fails immediately without sleeping/retrying
    sleeps.clear()
    fail_attempts = 0

    def _not_found(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal fail_attempts
        fail_attempts += 1
        raise _http_error(req.full_url, 404, "Not Found")

    with (
        patch.object(direct, "_open_url", side_effect=_not_found),
        pytest.raises(BackendUnavailableError),
    ):
        direct.poll_job("missing-job", service="sam2")
    assert fail_attempts == 1
    assert sleeps == []


def test_canonical_service_count_is_consistent() -> None:
    """CANONICAL_FOUNDARY_SERVICE_NAMES has 43 unique services matching the module comments."""
    assert len(CANONICAL_FOUNDARY_SERVICE_NAMES) == 43
    assert len(set(CANONICAL_FOUNDARY_SERVICE_NAMES)) == 43

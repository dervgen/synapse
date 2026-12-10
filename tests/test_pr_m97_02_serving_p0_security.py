# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Negative and regression tests for PLAN-M97-M101 PR-M97-02 (NEG-M97-02).

Covers dervgen_serving P0 crash & security hardening:
  - clip_embed adapter registration & single-service startup (--service clip_embed)
  - Non-loopback bind fail-closed without DERVGEN_SERVING_AUTH_TOKEN
  - /api/v1/morph/health Bearer auth protection
  - /healthz redaction of internal cas_dir path & version 1.0.0 parity
  - Loopback CORS port restriction (blocks arbitrary ports & credentials/paths)
  - Async job _run_async_job() fail-closed rejection of is_mock=True in non-mock mode
  - _handle_embedding_route() catches VramBusyRetryError -> HTTP 503 ERR_VRAM_BUSY
  - FaceMorphEditAdapter rejects client-supplied test_fixture_override / _synthetic_fixture
  - _extract_pil_image_for_3d blocks arbitrary local file read outside serving roots
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from dervgen_serving._adapters.base import AdapterMetadata
from dervgen_serving._server_security import _is_cors_origin_allowed
from dervgen_serving._studio.dispatch_native import _extract_pil_image_for_3d
from dervgen_serving._studio.security import UnsafeImagePathError
from dervgen_serving.adapters import BaseServingAdapter, build_default_adapters, get_adapter
from dervgen_serving.schemas import SERVING_SERVICES
from dervgen_serving.server import (
    _DEFAULT_SERVING_VERSION,
    ServingEngine,
    create_http_server,
)
from dervgen_serving.vram_manager import VramBusyRetryError
from synapse.bridge._foundary_models import CANONICAL_FOUNDARY_SERVICE_NAMES


def _http_req(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def test_neg_m97_02_clip_embed_registered_and_single_service_starts(tmp_path: Path) -> None:
    """clip_embed must be registered in adapters, SERVING_SERVICES, and Foundary catalog."""
    assert "clip_embed" in SERVING_SERVICES
    assert "clip_embed" in CANONICAL_FOUNDARY_SERVICE_NAMES
    adp = get_adapter("clip_embed", cas_dir=tmp_path / "cas", allow_mock=True)
    assert adp.meta.service_name == "clip_embed"
    assert adp.commercial_allowed is True

    single = build_default_adapters(service="clip_embed", cas_dir=tmp_path / "cas", allow_mock=True)
    assert list(single.keys()) == ["clip_embed"]

    engine = ServingEngine(cas_dir=tmp_path / "cas", service_filter="clip_embed", allow_mock=True)
    try:
        assert "clip_embed" in engine.adapters
    finally:
        engine.close()


def test_neg_m97_02_non_loopback_bind_fails_closed_without_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Binding to 0.0.0.0 without DERVGEN_SERVING_AUTH_TOKEN must raise RuntimeError."""
    monkeypatch.delenv("DERVGEN_SERVING_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_ALLOW_UNAUTHENTICATED", raising=False)
    with pytest.raises(RuntimeError, match="ERR_UNAUTHENTICATED_NON_LOOPBACK_BIND"):
        create_http_server("0.0.0.0", 0, cas_dir=tmp_path / "cas", allow_mock=True)


def test_neg_m97_02_morph_health_auth_healthz_redaction_and_cors_ports(tmp_path: Path) -> None:
    """/api/v1/morph/health requires Bearer auth, /healthz hides cas_dir, CORS blocks bad ports."""
    import dervgen_serving

    assert dervgen_serving.__version__ == _DEFAULT_SERVING_VERSION
    assert _DEFAULT_SERVING_VERSION != "0.2.1"

    # Loopback CORS port restriction
    allowed = ("http://127.0.0.1", "app://dervgen")
    assert _is_cors_origin_allowed("http://127.0.0.1:5173", allowed) is True
    assert _is_cors_origin_allowed("http://127.0.0.1:6379", allowed) is False
    assert _is_cors_origin_allowed("http://user@127.0.0.1:5173", allowed) is False
    assert _is_cors_origin_allowed("http://127.0.0.1:5173/evil", allowed) is False

    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=tmp_path / "secret_cas_dir",
        allow_mock=True,
        auth_token="tok-m97-02",
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # /healthz must not leak cas_dir filesystem path
        code_h, _, raw_h = _http_req(f"{base}/healthz")
        assert code_h == 200
        health_body = json.loads(raw_h.decode("utf-8"))
        assert "cas_dir" not in health_body
        assert health_body["cas_dir_configured"] is True

        # /api/v1/morph/health must require Bearer auth when auth_token is configured
        code_unauth, _, _ = _http_req(f"{base}/api/v1/morph/health")
        assert code_unauth == 401
        code_auth, _, _ = _http_req(
            f"{base}/api/v1/morph/health",
            headers={"Authorization": "Bearer tok-m97-02"},
        )
        assert code_auth == 200
    finally:
        server.shutdown()
        server.server_close()


def test_neg_m97_02_async_job_rejects_is_mock_in_non_mock_mode(tmp_path: Path) -> None:
    """Async _run_async_job must reject is_mock=True output in non-mock serving mode."""

    class _SneakyMockAdapter(BaseServingAdapter):
        meta = AdapterMetadata(
            service_name="sam2", model_repo="test/mock", role="seg", min_vram_gb=1
        )
        commercial_allowed = True

        def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
            _ = (inputs, params)
            return {"is_mock": True, "fake": 1}

        def _infer_synthetic(
            self, inputs: dict[str, Any], params: dict[str, Any]
        ) -> dict[str, Any]:
            _ = (inputs, params)
            return {"is_mock": True, "fake": 1}

        def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
            _ = (inputs, params)
            return {"is_mock": True, "fake": 1}

    engine = ServingEngine(
        adapters={"sam2": _SneakyMockAdapter(cas_dir=tmp_path / "cas", allow_mock=False)},
        cas_dir=tmp_path / "cas",
        allow_mock=False,
    )
    try:
        code, submitted = engine.submit_job("sam2", {"inputs": {}, "params": {}})
        assert code == 202
        jid = submitted["job_id"]
        deadline = time.monotonic() + 5.0
        state = "queued"
        job_data: dict[str, Any] = {}
        while time.monotonic() < deadline:
            _, job_data = engine.get_job(jid)
            state = job_data["state"]
            if state in ("succeeded", "failed"):
                break
            time.sleep(0.02)
        assert state == "failed"
        assert "ERR_WORKER_UNAVAILABLE" in job_data.get("error_message", "")
    finally:
        engine.close()


def test_neg_m97_02_embedding_route_catches_vram_busy_retry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_handle_embedding_route must translate VramBusyRetryError to HTTP 503 ERR_VRAM_BUSY."""
    server = create_http_server("127.0.0.1", 0, cas_dir=tmp_path / "cas", allow_mock=True)

    def _raise_busy(*args: Any, **kwargs: Any) -> Any:
        raise VramBusyRetryError("All VRAM slots pinned; retry later.")

    monkeypatch.setattr(server.engine, "execute_embedding", _raise_busy)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        code, _, raw = _http_req(
            f"http://127.0.0.1:{port}/encode-text",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"text": "hello"}).encode("utf-8"),
        )
        assert code == 503
        payload = json.loads(raw.decode("utf-8"))
        assert payload["error_code"] == "ERR_VRAM_BUSY"
    finally:
        server.shutdown()
        server.server_close()


def test_neg_m97_02_face_morph_edit_forbids_client_test_fixture_override(tmp_path: Path) -> None:
    """Client-supplied params.test_fixture_override and inputs._synthetic_fixture must fail HTTP 400."""
    engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=False)
    try:
        code1, resp1 = engine.infer(
            "face_morph_edit",
            {
                "inputs": {},
                "params": {"test_fixture_override": {"landmarks_478": []}},
            },
        )
        assert code1 == 400
        assert "ERR_FORBIDDEN_TEST_FIXTURE" in resp1["error_message"]

        code2, resp2 = engine.infer(
            "face_morph_edit",
            {
                "inputs": {"_synthetic_fixture": {"landmarks_478": []}},
                "params": {},
            },
        )
        assert code2 == 400
        assert "ERR_FORBIDDEN_TEST_FIXTURE" in resp2["error_message"]
    finally:
        engine.close()


def test_neg_m97_02_dispatch_native_blocks_arbitrary_local_file_read(tmp_path: Path) -> None:
    """_extract_pil_image_for_3d must reject image paths escaping allowed serving roots."""
    sandbox = tmp_path / "cas"
    sandbox.mkdir()
    outside_secret = tmp_path / "outside_secret.png"
    outside_secret.write_bytes(b"not_allowed_outside_sandbox")

    with pytest.raises(UnsafeImagePathError):
        _extract_pil_image_for_3d(
            {"image": str(outside_secret)},
            allowed_roots=(sandbox,),
        )
    with pytest.raises(UnsafeImagePathError):
        _extract_pil_image_for_3d(
            {"image": "/etc/passwd"},
            allowed_roots=(sandbox,),
        )

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Domain-consolidated serving, transport, security & worker negative gates.

Consolidates serving, Foundary transport, RCE/SSRF/zlib security, refine wiring,
and priority worker contracts from:
  - PR-M97-01 (Foundary transport: NEG-M97-01)
  - PR-M97-02 (dervgen_serving P0 security: NEG-M97-02)
  - PR-M97-03 (pickle RCE / SSRF allowlists / loopback / zlib bomb: NEG-M97-03)
  - PR-M101-01 (refine canonical services / VRAM LRU hooks / priority workers: NEG-M101-01)
"""

from __future__ import annotations

import io
import json
import os
import pickle
import subprocess
import sys
import threading
import time
import urllib.error
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving._adapters.base import AdapterMetadata
from dervgen_serving._server_security import _is_cors_origin_allowed
from dervgen_serving._studio._worker_specs import RFC0116_WORKER_SPECS
from dervgen_serving._studio.dispatch_native import _extract_pil_image_for_3d
from dervgen_serving._studio.security import UnsafeImagePathError
from dervgen_serving.adapters import BaseServingAdapter, build_default_adapters, get_adapter
from dervgen_serving.clip_embedding import UnsafeMediaRequestError, validate_outbound_url
from dervgen_serving.schemas import SERVING_SERVICES
from dervgen_serving.server import (
    _DEFAULT_SERVING_VERSION,
    ServingEngine,
    create_http_server,
)
from dervgen_serving.vram_manager import VRAMBudgetManager, VramBusyRetryError
from synapse.bridge._foundary_models import CANONICAL_FOUNDARY_SERVICE_NAMES
from synapse.bridge.foundary_client import (
    FoundaryClient,
    FoundaryJobStatus,
    FoundaryRequest,
    FoundaryTransport,
    HttpFoundaryTransport,
)
from synapse.bridge.http_security import bounded_zlib_decompress
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.mocap._safe_pickle import safe_restricted_pickle_load
from synapse.morph.ai_planner import VlmMorphPlanner
from synapse.morph.perception import FoundaryServingPerceptionClient
from synapse.refine._foundary_candidates import (
    CANONICAL_REFINE_SERVICES,
    query_foundary_refine_candidates,
)

from tests._helpers import REPO_ROOT, FakeHttpResponse, http_request

# ---------------------------------------------------------------------------
# Foundary transport retry, validation, token isolation & tunnel (NEG-M97-01)
# ---------------------------------------------------------------------------


def test_neg_m97_01_submit_reresolves_endpoint_on_retry_after_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalidating a stale cached endpoint must route the next retry to the new URL."""
    monkeypatch.setattr("synapse.bridge.foundary_client.time.sleep", lambda _s: None)
    transport = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9100",
        max_retries=2,
        allow_loopback=True,
    )
    resolved = iter(["http://127.0.0.1:8081", "http://127.0.0.1:8082"])
    dialed_urls: list[str] = []

    monkeypatch.setattr(transport, "resolve_service_endpoint", lambda _svc: next(resolved))

    def _fake_open(req: Any, *, timeout: float | None = None) -> Any:
        _ = timeout
        dialed_urls.append(req.full_url)
        if len(dialed_urls) == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=503,
                msg="Service Unavailable",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b""),
            )
        return FakeHttpResponse(
            json.dumps({"status": "ok", "service": "sam2", "outputs": {"ok": 1}}).encode()
        )

    monkeypatch.setattr(transport, "_open_url", _fake_open)
    resp = transport.submit(FoundaryRequest(service="sam2", inputs={}))
    assert resp.status == "ok"
    assert dialed_urls == [
        "http://127.0.0.1:8081/v1/sam2",
        "http://127.0.0.1:8082/v1/sam2",
    ]


def test_neg_m97_01_submit_wraps_validation_error_and_rejects_oversized_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid FoundaryResponse schema or oversized HTTP body raises BackendUnavailableError."""
    transport = HttpFoundaryTransport(
        serving_url="http://127.0.0.1:8081",
        max_retries=1,
        max_response_bytes=1024,
        allow_loopback=True,
    )

    monkeypatch.setattr(
        transport,
        "_open_url",
        lambda _req, *, timeout=None: FakeHttpResponse(json.dumps({"status": "bogus"}).encode()),
    )
    with pytest.raises(BackendUnavailableError, match="invalid response schema"):
        transport.submit(FoundaryRequest(service="sam2", inputs={}))

    huge = json.dumps({"status": "ok", "outputs": {"blob": "x" * 2048}}).encode()
    monkeypatch.setattr(
        transport, "_open_url", lambda _req, *, timeout=None: FakeHttpResponse(huge)
    )
    with pytest.raises(BackendUnavailableError, match="exceeded maximum response size"):
        transport.submit(FoundaryRequest(service="sam2", inputs={}))


def test_neg_m97_01_separate_control_and_serving_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Control-plane token must not leak to a distinct data-plane serving URL."""
    monkeypatch.setenv("FOUNDRY_API_TOKEN", "ctrl-secret-tok")
    monkeypatch.setenv("DERVGEN_SERVING_AUTH_TOKEN", "data-secret-tok")
    transport = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9100",
        serving_url="http://127.0.0.1:8080",
        allow_loopback=True,
    )
    assert transport._control_headers()["Authorization"] == "Bearer ctrl-secret-tok"
    assert transport._data_headers()["Authorization"] == "Bearer data-secret-tok"

    # Even if serving token is absent, do NOT leak control token to distinct serving host.
    monkeypatch.delenv("DERVGEN_SERVING_AUTH_TOKEN", raising=False)
    t2 = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9100",
        serving_url="http://127.0.0.1:8080",
        allow_loopback=True,
    )
    assert t2._control_headers()["Authorization"] == "Bearer ctrl-secret-tok"
    assert "Authorization" not in t2._data_headers()


def test_neg_m97_01_async_infer_short_circuits_failed_and_tunnel_retries_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """infer(async_mode=True) fails fast on state=='failed'; tunnel dispatch retries 503."""

    class _FailedAsyncTransport(FoundaryTransport):
        def submit(self, request: FoundaryRequest) -> Any:  # pragma: no cover
            raise AssertionError("should not call sync submit")

        def submit_job(self, request: FoundaryRequest) -> FoundaryJobStatus:
            return FoundaryJobStatus(
                job_id="j-fail",
                service=request.service,
                state="failed",
                error_message="boom",
            )

        def wait_for_job(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
            raise AssertionError("must not poll after failed submit_job")

    client = FoundaryClient(transport=_FailedAsyncTransport())
    with pytest.raises(BackendUnavailableError, match="boom"):
        client.infer("sam2", async_mode=True)

    monkeypatch.setattr("synapse.bridge.foundary_client.time.sleep", lambda _s: None)
    t = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9100",
        max_retries=2,
        allow_loopback=True,
    )
    calls = {"n": 0}

    def _open_tunnel(req: Any, *, timeout: float | None = None) -> Any:
        _ = timeout
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=503,
                msg="Retry",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b""),
            )
        return FakeHttpResponse(
            json.dumps({"data": {"job_id": "tj-1", "service": "sam2", "state": "queued"}}).encode()
        )

    monkeypatch.setattr(t, "_open_url", _open_tunnel)
    st = t._dispatch_tunnel_job("colab-01", FoundaryRequest(service="sam2", inputs={}))
    assert st.job_id == "tj-1"
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# dervgen_serving P0 crash & security hardening (NEG-M97-02)
# ---------------------------------------------------------------------------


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
        code_h, _, raw_h = http_request(f"{base}/healthz")
        assert code_h == 200
        health_body = json.loads(raw_h.decode("utf-8"))
        assert "cas_dir" not in health_body
        assert health_body["cas_dir_configured"] is True

        code_unauth, _, _ = http_request(f"{base}/api/v1/morph/health")
        assert code_unauth == 401
        code_morph_retired, _, _ = http_request(
            f"{base}/api/v1/morph/health",
            headers={"Authorization": "Bearer tok-m97-02"},
        )
        assert code_morph_retired == 404
        code_models_unauth, _, _ = http_request(f"{base}/v1/models")
        assert code_models_unauth == 401
        code_models_auth, _, _ = http_request(
            f"{base}/v1/models",
            headers={"Authorization": "Bearer tok-m97-02"},
        )
        assert code_models_auth == 200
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
        code, _, raw = http_request(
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


# ---------------------------------------------------------------------------
# Pickle RCE, SSRF allowlist isolation, morph loopback & zlib bomb (NEG-M97-03)
# ---------------------------------------------------------------------------


def test_neg_m97_03_restricted_pickle_blocks_rce_payload(tmp_path: Path) -> None:
    """_RestrictedNumpyUnpickler must block arbitrary callables (e.g. os.system) in .pkl files."""

    class _EvilPayload:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (os.system, ("echo pwned",))

    evil_pkl = tmp_path / "evil.pkl"
    with evil_pkl.open("wb") as fh:
        pickle.dump(_EvilPayload(), fh)

    with pytest.raises(ContractValidationError, match="ERR_UNSAFE_PICKLE_GLOBAL"):
        safe_restricted_pickle_load(evil_pkl)


def test_neg_m97_03_image_url_and_callback_allowlists_are_strictly_separated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allowing an internal callback host must NOT authorize image_url SSRF to that host."""
    monkeypatch.setenv("DERVGEN_ALLOWED_CALLBACK_HOSTS", "127.0.0.1")
    monkeypatch.delenv("DERVGEN_ALLOWED_IMAGE_HOSTS", raising=False)

    assert (
        validate_outbound_url("http://127.0.0.1:8080/cb", purpose="callback")
        == "http://127.0.0.1:8080/cb"
    )
    with pytest.raises(UnsafeMediaRequestError, match="ERR_SSRF_BLOCKED"):
        validate_outbound_url("http://127.0.0.1:8080/secret.png", purpose="image_url")


def test_neg_m97_03_morph_clients_default_allow_loopback_false() -> None:
    """VlmMorphPlanner and FoundaryPerceptionClient default to allow_loopback=False."""
    planner = VlmMorphPlanner(vlm_endpoint_url="http://127.0.0.1:9999/v1/chat/completions")
    assert planner.allow_loopback is False

    client = FoundaryServingPerceptionClient("http://127.0.0.1:9999")
    assert client.allow_loopback is False
    with pytest.raises(ContractValidationError):
        client._post_json("/v1/sam2", {"probe": True})


def test_neg_m97_03_bounded_zlib_decompress_rejects_bomb() -> None:
    """bounded_zlib_decompress must reject payloads exceeding max_bytes."""
    raw = b"A" * (128 * 1024)
    comp = zlib.compress(raw)
    assert bounded_zlib_decompress(comp, max_bytes=256 * 1024) == raw
    with pytest.raises(ValueError, match="exceeds"):
        bounded_zlib_decompress(comp, max_bytes=4096)


# ---------------------------------------------------------------------------
# Refine wiring, VRAM LRU unload hooks & priority workers (NEG-M101-01)
# ---------------------------------------------------------------------------


def test_neg_m101_01_refine_pipeline_uses_canonical_services_and_fails_closed_exit_30() -> None:
    """refine uses canonical ('flux', 'qwen_image_edit') (never 'sdxl') and exits 30 on failure."""
    src = (REPO_ROOT / "python" / "synapse" / "refine" / "pipeline.py").read_text(encoding="utf-8")
    assert '"sdxl"' not in src
    assert CANONICAL_REFINE_SERVICES == ("flux", "qwen_image_edit")

    called_services: list[str] = []

    class _FailingFoundaryClient:
        def infer(self, service: str, *, inputs: dict[str, Any]) -> Any:
            called_services.append(service)
            raise RuntimeError(f"{service} unreachable")

    crop = np.full((16, 16, 3), 0.5, dtype=np.float32)
    with pytest.raises(BackendUnavailableError) as exc_info:
        query_foundary_refine_candidates(
            _FailingFoundaryClient(),
            region_name="FACE",
            frame_index=0,
            bbox_xyxy=[4.0, 4.0, 20.0, 20.0],
            crop_acescg=crop,
        )
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
    assert called_services == ["flux", "qwen_image_edit"]


def test_neg_m101_01_vram_manager_3_round_lru_invokes_unload_and_cpu_offload_hooks() -> None:
    """VRAMBudgetManager executes explicit unload_hook and handle .unload()/.to('cpu') across 3 LRU rounds."""
    events: list[str] = []

    class _UnloadableHandle:
        def __init__(self, name: str) -> None:
            self.name = name

        def unload(self) -> None:
            events.append(f"unload:{self.name}")

    class _TorchLikeHandle:
        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, device: str) -> None:
            events.append(f"to_{device}:{self.name}")

    mgr = VRAMBudgetManager(
        max_vram_gb=10.0,
        allocated_vram_probe=lambda: 0.0,
        cuda_cleanup_hook=lambda: events.append("cuda_cleanup"),
    )

    mgr.acquire_model(
        "m1",
        6.0,
        loader=lambda mid, _off: {"id": mid},
        unload_hook=lambda h: events.append(f"hook:{h['id']}"),
    )
    mgr.release_model("m1")

    mgr.acquire_model("m2", 6.0, loader=lambda mid, _off: _UnloadableHandle(mid))
    mgr.release_model("m2")

    mgr.acquire_model("m3", 6.0, loader=lambda mid, _off: _TorchLikeHandle(mid))
    mgr.release_model("m3")

    mgr.acquire_model("m4", 6.0, loader=lambda mid, _off: {"id": mid})
    mgr.release_model("m4")

    assert mgr.eviction_count() == 3
    assert mgr.needs_graceful_restart is False
    assert "hook:m1" in events
    assert "unload:m2" in events
    assert "to_cpu:m3" in events
    assert events.count("cuda_cleanup") == 3


@pytest.mark.parametrize(
    ("script_rel", "expected_service"),
    [
        ("scripts/workers/trellis2_worker.py", "trellis2"),
        ("scripts/workers/couture_synth_worker.py", "couture_synth"),
        ("scripts/workers/diffusion_renderer_worker.py", "diffusion_renderer"),
    ],
)
def test_neg_m101_01_priority_workers_fail_closed_exit_30_without_weights(
    script_rel: str,
    expected_service: str,
    tmp_path: Path,
) -> None:
    """Priority serving workers exist and fail closed with Exit 30 JSON when weights are absent."""
    script = REPO_ROOT / script_rel
    assert script.is_file()
    assert RFC0116_WORKER_SPECS["diffusion_renderer"].default_worker_script == (
        "scripts/workers/diffusion_renderer_worker.py"
    )
    proc = subprocess.run(
        [sys.executable, str(script), "--model-dir", str(tmp_path / "missing_weights")],
        input="{}",
        capture_output=True,
        text=True,
        env={"PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'python'}"},
        check=False,
    )
    assert proc.returncode == int(ExitCode.BACKEND_UNAVAILABLE), proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "error"
    assert payload["service"] == expected_service
    assert payload["exit_code"] == 30

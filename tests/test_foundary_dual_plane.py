"""Tests for Foundary dual-plane discovery & live SAM2/TRELLIS backends (PR-125-14)."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest
from dervgen_serving import create_http_server
from synapse.bridge.foundary_client import FoundaryClient, HttpFoundaryTransport
from synapse.bridge.sam2_transport import FoundarySAM2Backend, SAM2Prompt, SAM2PromptType
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.recon.trellis2 import FoundaryTrellis2Backend, TopologyPolicy


def _start_control_plane(serving_url: str, *, malicious_ssrf: bool = False) -> Any:
    """Launch minimal Foundary control-plane HTTP stub serving recipes & endpoints."""

    class _ControlHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/healthz":
                raw = b'{"status":"ok"}'
                self.send_response(int(HTTPStatus.OK))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/v1/serving/recipes":
                payload = {
                    "code": 200,
                    "data": [
                        {"id": "sam2", "role": "segmentation", "rfc_anchor": "RFC-0060"},
                        {"id": "human_parsing", "role": "human_parsing", "rfc_anchor": "RFC-0060"},
                        {"id": "trellis", "role": "gen3d", "rfc_anchor": "RFC-0060"},
                    ],
                }
            elif path.startswith("/api/v1/serving/endpoints/"):
                svc = path.rsplit("/", 1)[-1]
                ep = "http://169.254.169.254/latest" if malicious_ssrf else serving_url
                payload = {
                    "code": 200,
                    "data": {
                        "service": svc,
                        "endpoint_url": ep,
                        "endpoints": [
                            {"service_name": svc, "endpoint_url": ep, "status": "healthy"}
                        ],
                    },
                }
            else:
                self.send_response(int(HTTPStatus.NOT_FOUND))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ControlHandler)
    srv.daemon_threads = True
    return srv


@pytest.fixture
def dual_plane_urls(tmp_path: Any) -> Any:
    """Start isolated dervgen_serving data-plane + mock Foundary control-plane servers."""
    data_srv = create_http_server("127.0.0.1", 0, cas_dir=tmp_path / "cas", allow_mock=True)
    data_thread = threading.Thread(target=data_srv.serve_forever, daemon=True)
    data_thread.start()
    data_url = f"http://127.0.0.1:{data_srv.server_address[1]}"

    ctrl_srv = _start_control_plane(data_url)
    ctrl_thread = threading.Thread(target=ctrl_srv.serve_forever, daemon=True)
    ctrl_thread.start()
    ctrl_url = f"http://127.0.0.1:{ctrl_srv.server_address[1]}"

    try:
        yield ctrl_url, data_url
    finally:
        ctrl_srv.shutdown()
        ctrl_srv.server_close()
        ctrl_thread.join(timeout=2.0)
        data_srv.shutdown()
        data_srv.server_close()
        data_thread.join(timeout=2.0)


def test_http_transport_env_dual_plane_discovery(
    dual_plane_urls: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FOUNDARY_URL control plane discovers data-plane endpoint for inference."""
    ctrl_url, data_url = dual_plane_urls
    monkeypatch.setenv("FOUNDARY_URL", ctrl_url)
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)

    transport = HttpFoundaryTransport(allow_loopback=True)
    assert transport.is_available() is True

    client = FoundaryClient(transport)
    recipes = client.list_serving_recipes(rfc="RFC-0060")
    assert any(r["id"] == "human_parsing" for r in recipes)
    assert client.resolve_service_endpoint("human_parsing") == data_url

    resp = client.infer("human_parsing", inputs={"frame_shape": [2, 32, 32, 3]}, params={})
    assert resp.status == "ok"
    assert len(resp.outputs["taxonomy"]) == 15

    async_resp = client.infer(
        "human_parsing",
        inputs={"frame_shape": [1, 16, 16, 3]},
        async_mode=True,
        timeout_seconds=5.0,
    )
    assert async_resp.status == "ok"
    assert "label_maps" in async_resp.outputs


def test_direct_serving_url_env(
    dual_plane_urls: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DERVGEN_SERVING_URL reaches data plane directly without FOUNDRY_URL / FOUNDARY_URL."""
    _, data_url = dual_plane_urls
    monkeypatch.delenv("FOUNDRY_URL", raising=False)
    monkeypatch.delenv("FOUNDARY_URL", raising=False)
    monkeypatch.setenv("DERVGEN_SERVING_URL", data_url)

    transport = HttpFoundaryTransport(allow_loopback=True)
    assert transport.resolve_service_endpoint("sam2") == data_url
    resp = FoundaryClient(transport).infer(
        "wham",
        inputs={"frame_shape": [3, 16, 16, 3]},
        params={"allow_non_commercial": True},
    )
    assert resp.status == "ok"


def test_ssrf_blocked_on_dynamic_control_plane_response() -> None:
    """Compromised control plane returning link-local metadata IP is rejected by validate_safe_url."""
    ctrl_srv = _start_control_plane("http://169.254.169.254/latest", malicious_ssrf=True)
    t = threading.Thread(target=ctrl_srv.serve_forever, daemon=True)
    t.start()
    try:
        ctrl_url = f"http://127.0.0.1:{ctrl_srv.server_address[1]}"
        transport = HttpFoundaryTransport(control_url=ctrl_url, allow_loopback=True)
        with pytest.raises(ContractValidationError):
            transport.resolve_service_endpoint("sam2")
    finally:
        ctrl_srv.shutdown()
        ctrl_srv.server_close()
        t.join(timeout=2.0)


def test_live_foundary_sam2_and_trellis_backends(
    dual_plane_urls: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FoundarySAM2Backend & FoundaryTrellis2Backend run against discovered dervgen_serving."""
    ctrl_url, _ = dual_plane_urls
    monkeypatch.setenv("FOUNDARY_URL", ctrl_url)
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)

    sam_backend = FoundarySAM2Backend(allow_loopback=True)
    assert sam_backend.is_available() is True
    video = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    prompts = [SAM2Prompt(prompt_type=SAM2PromptType.POINT, points=np.array([[16.0, 16.0]]))]
    sam_res = sam_backend.segment_video(video, prompts=prompts)
    assert len(sam_res.frames) == 3
    assert sam_res.frames[0].combined_mask is not None
    assert sam_res.frames[0].combined_mask.shape == (32, 32)

    tr_backend = FoundaryTrellis2Backend(allow_loopback=True)
    assert tr_backend.is_available() is True
    tr_res = tr_backend.reconstruct(
        video[:2],
        prompts=["hero"],
        topology_hint=TopologyPolicy.OPEN_SURFACE_ALLOWED,
    )
    assert tr_res.mesh.vertex_count > 50
    assert tr_res.mesh.face_count > 50
    assert tr_res.topology_policy == TopologyPolicy.OPEN_SURFACE_ALLOWED
    assert tr_res.pbr_maps.base_color.ndim == 3


def test_unconnected_backends_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """NEG-125-10: Empty FOUNDRY_URL / FOUNDARY_URL / DERVGEN_SERVING_URL fails with Exit 30."""
    monkeypatch.delenv("FOUNDRY_URL", raising=False)
    monkeypatch.delenv("FOUNDARY_URL", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)

    sam = FoundarySAM2Backend()
    assert not sam.is_available()
    with pytest.raises(BackendUnavailableError) as exc1:
        sam.segment_video(np.zeros((2, 16, 16, 3), dtype=np.uint8))
    assert exc1.value.exit_code == 30

    tr = FoundaryTrellis2Backend()
    assert not tr.is_available()
    with pytest.raises(BackendUnavailableError) as exc2:
        tr.reconstruct(np.zeros((2, 16, 16, 3), dtype=np.uint8))
    assert exc2.value.exit_code == 30

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0155 / PLAN-0274 PR-274-07 tests: Dual NB3 Providers & synapsecontract v1 serving."""

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.server import create_http_server
from dervgen_serving.synapse_contract import (
    HEADER_DERVGEN_CONTRACT,
    ROUTE_BLUEPRINT_VALIDATE,
    ROUTE_SYNAPSE_JOBS,
    SYNAPSE_CONTRACT_VERSION,
    map_exit_code_to_http_status,
)
from synapse.adapters import (
    GatewayNB3Provider,
    MockNB3Provider,
    NanoBanana3Adapter,
    NB3RequestSpec,
    OfficialAPINB3Provider,
    create_nb3_provider,
)
from synapse.errors import ContractValidationError
from synapse.io.png import encode_png_stdlib


def _make_png() -> bytes:
    img = np.full((16, 16, 3), 120, dtype=np.uint8)
    return encode_png_stdlib(img)


def test_create_nb3_provider_selection_and_zero_static_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_nb3_provider selects GatewayNB3Provider when gateway URL is set, OfficialAPINB3Provider otherwise."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DERVGEN_AI_GATEWAY_URL", raising=False)
    monkeypatch.delenv("DERVGEN_GEMINI_ENDPOINT", raising=False)

    assert isinstance(create_nb3_provider("auto"), OfficialAPINB3Provider)
    assert isinstance(create_nb3_provider("official"), OfficialAPINB3Provider)
    assert isinstance(create_nb3_provider("mock"), MockNB3Provider)

    monkeypatch.setenv("DERVGEN_AI_GATEWAY_URL", "http://127.0.0.1:8082/api/v1/ai")
    assert isinstance(create_nb3_provider("auto"), GatewayNB3Provider)

    with pytest.raises(ContractValidationError):
        create_nb3_provider("unsupported")  # type: ignore[arg-type]


def test_gateway_nb3_provider_routes_m2m_retries_429_and_enforces_antidistill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GatewayNB3Provider calls /api/v1/ai/gemini/generate with M2M bearer, zero GEMINI_API_KEY, handles 429 Retry-After."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    sample_png = _make_png()
    seen: list[dict[str, Any]] = []
    call_count = {"n": 0}

    class _StubEgressHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            _ = (fmt, args)

        def do_POST(self) -> None:
            call_count["n"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            seen.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "biz_id": self.headers.get("X-Client-Business-Id"),
                    "body": body,
                }
            )
            if call_count["n"] == 1:
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"rate_limited"}')
                return

            payload = json.dumps(
                {
                    "id": "egress_nb3_01",
                    "outputs": [
                        {
                            "type": "image",
                            "mime_type": "image/png",
                            "data": base64.b64encode(sample_png).decode("ascii"),
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubEgressHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        provider = GatewayNB3Provider(
            gateway_url=f"http://127.0.0.1:{port}/api/v1/ai",
            token_provider=lambda: "passport-m2m-token-01",
        )
        slept: list[float] = []
        adapter = NanoBanana3Adapter(
            transport=provider,
            max_retries=2,
            base_backoff_s=0.0,
            sleep_fn=slept.append,
        )
        artifact = adapter.invoke(
            NB3RequestSpec(
                task_mode="generate",
                prompt="orthographic turnaround of brass lantern",
                image_size="2K",
            )
        )
        assert artifact.attempts == 2
        assert slept == [0.0]
        assert artifact.interaction_id == "egress_nb3_01"
        assert len(artifact.images_png) == 1
        assert artifact.images_png[0] == sample_png
        assert artifact.provenance["training_allowed"] is False
        assert artifact.provenance["execution_plane"] == "cloud_http"
        assert len(seen) == 2
        assert seen[0]["path"] == "/api/v1/ai/gemini/generate"
        assert seen[0]["auth"] == "Bearer passport-m2m-token-01"
        assert seen[0]["body"]["model"] == "gemini-nano-banana-3"
    finally:
        srv.shutdown()
        srv.server_close()


def test_dervgen_serving_synapse_contract_v1_routes_and_exit_mapping(tmp_path: Path) -> None:
    """dervgen_serving hosts /v1/synapse/* matching forgekit synapsecontract v1 with real fail-closed validation & job receipts."""
    assert map_exit_code_to_http_status(0) == 200
    assert map_exit_code_to_http_status(10) == 400
    assert map_exit_code_to_http_status(20) == 404
    assert map_exit_code_to_http_status(30) == 503
    assert map_exit_code_to_http_status(42) == 422
    assert map_exit_code_to_http_status(50) == 501
    assert map_exit_code_to_http_status(60) == 409

    srv = create_http_server(
        host="127.0.0.1", port=0, cas_dir=tmp_path, allow_mock=True, adapters={}
    )
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Nonexistent blueprint pack INSIDE cas_dir MUST fail closed (404 / ExitCode 20; R274R-01)
        req_missing = urllib.request.Request(
            f"http://127.0.0.1:{port}{ROUTE_BLUEPRINT_VALIDATE}",
            data=json.dumps(
                {
                    "contract_version": SYNAPSE_CONTRACT_VERSION,
                    "kind": "blueprint_validate",
                    "pack_path": str(tmp_path / "does_not_exist_pack.json"),
                    "commercial_only": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_missing:
            urllib.request.urlopen(req_missing, timeout=5)
        assert exc_missing.value.code == 404
        missing_body = json.loads(exc_missing.value.read().decode("utf-8"))
        assert missing_body["exit_code"] == 20
        assert missing_body["state"] == "failed"

        # 1b. Outside-sandbox absolute path MUST be rejected (400 / ExitCode 10; NEG-M104-05)
        req_escape = urllib.request.Request(
            f"http://127.0.0.1:{port}{ROUTE_BLUEPRINT_VALIDATE}",
            data=json.dumps(
                {
                    "contract_version": SYNAPSE_CONTRACT_VERSION,
                    "kind": "blueprint_validate",
                    "pack_path": "/etc/hosts",
                    "commercial_only": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_escape:
            urllib.request.urlopen(req_escape, timeout=5)
        assert exc_escape.value.code == 400
        assert json.loads(exc_escape.value.read().decode("utf-8"))["exit_code"] == 10

        # 2. Anti-distillation ExitCode 42 -> HTTP 422 (including TS enum nb3_multiview_recon; R274R-09)
        for closed_kind in ("nb3", "nb3_multiview_recon"):
            req_distill = urllib.request.Request(
                f"http://127.0.0.1:{port}{ROUTE_SYNAPSE_JOBS}",
                data=json.dumps(
                    {
                        "contract_version": SYNAPSE_CONTRACT_VERSION,
                        "kind": closed_kind,
                        "params": {"training_allowed": True},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_distill, timeout=5)
            assert exc_info.value.code == 422
            err_body = json.loads(exc_info.value.read().decode("utf-8"))
            assert err_body["exit_code"] == 42
            assert err_body["training_allowed"] is False

        # 3. Unregistered kind on POST /v1/synapse/jobs MUST fail closed (501 / ExitCode 50; NEG-M104-04)
        req_unimpl = urllib.request.Request(
            f"http://127.0.0.1:{port}{ROUTE_SYNAPSE_JOBS}",
            data=json.dumps(
                {
                    "contract_version": SYNAPSE_CONTRACT_VERSION,
                    "kind": "recon_3d",
                    "input_uri": "vault://assets/lantern-01",
                    "commercial_only": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_unimpl:
            urllib.request.urlopen(req_unimpl, timeout=5)
        assert exc_unimpl.value.code == 501
        unimpl_body = json.loads(exc_unimpl.value.read().decode("utf-8"))
        assert unimpl_body["exit_code"] == 50
        assert unimpl_body["state"] == "failed"

        # 3b. Unknown job receipt lookup -> 404
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/synapse/jobs/synjob_unknown_404", timeout=5
            )
        assert exc_404.value.code == 404

        # 4. Path traversal -> ExitCode 10 -> HTTP 400
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}{ROUTE_BLUEPRINT_VALIDATE}",
            data=json.dumps(
                {
                    "contract_version": SYNAPSE_CONTRACT_VERSION,
                    "pack_path": "../../etc/passwd",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            urllib.request.urlopen(req_bad, timeout=5)
        assert exc_bad.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_neg_m104_04_service_isolation_sync_jobs_and_close_cleanup(tmp_path: Path) -> None:
    """NEG-M104-04: --service isolates routes, registered jobs run synchronously, close() clears caches."""
    from dervgen_serving.adapters import AdapterMetadata, BaseServingAdapter

    class _EchoAdapter(BaseServingAdapter):
        meta = AdapterMetadata(
            service_name="echo_test",
            role="test",
            model_repo="local/echo",
            min_vram_gb=1,
        )
        commercial_allowed = True

        def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
            return {
                "echo": inputs.get("input_uri", ""),
                "commercial_only": params.get("commercial_only"),
            }

        def _infer_synthetic(
            self, inputs: dict[str, Any], params: dict[str, Any]
        ) -> dict[str, Any]:
            return self._infer_torch(inputs, params)

    # 1. Registered adapter executes synchronously on POST /v1/synapse/jobs & GET roundtrip succeeds
    srv_echo = create_http_server(
        host="127.0.0.1",
        port=0,
        cas_dir=tmp_path,
        allow_mock=True,
        adapters={"echo_test": _EchoAdapter(cas_dir=tmp_path, allow_mock=True)},
    )
    ep = srv_echo.server_address[1]
    t_echo = threading.Thread(target=srv_echo.serve_forever, daemon=True)
    t_echo.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{ep}{ROUTE_SYNAPSE_JOBS}",
            data=json.dumps(
                {
                    "contract_version": SYNAPSE_CONTRACT_VERSION,
                    "kind": "echo_test",
                    "input_uri": "vault://assets/ok",
                    "commercial_only": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get(HEADER_DERVGEN_CONTRACT) == SYNAPSE_CONTRACT_VERSION
            created = json.loads(resp.read().decode("utf-8"))
            assert created["state"] == "succeeded"
            assert created["payload"]["echo"] == "vault://assets/ok"
            job_id = created["job_id"]

        with urllib.request.urlopen(
            f"http://127.0.0.1:{ep}/v1/synapse/jobs/{job_id}", timeout=5
        ) as resp_get:
            assert resp_get.status == 200
            assert json.loads(resp_get.read().decode("utf-8"))["state"] == "succeeded"

        # close() clears ALL transient caches
        srv_echo.engine._idempotency[("echo_test", "k1")] = {"status": "ok"}
        srv_echo.engine._reverse_extract_jobs["synrev_x"] = {"status": "completed"}
        srv_echo.engine.close()
        assert len(srv_echo.engine._recent_receipts) == 0
        assert len(srv_echo.engine._idempotency) == 0
        assert len(srv_echo.engine._reverse_extract_jobs) == 0
        assert srv_echo.engine._synapse_contract_jobs.get(job_id) is None
    finally:
        srv_echo.shutdown()
        srv_echo.server_close()

    # 2. --service trellis2 MUST reject out-of-registry routes with HTTP 404 ERR_SERVICE_DISABLED
    srv_iso = create_http_server(
        host="127.0.0.1",
        port=0,
        service="trellis2",
        cas_dir=tmp_path,
        allow_mock=True,
        allow_sync_callbacks=False,
    )
    ip = srv_iso.server_address[1]
    t_iso = threading.Thread(target=srv_iso.serve_forever, daemon=True)
    t_iso.start()
    try:
        for route, body in (
            ("/v1/reverse/extract", {"work_id": "w", "corpus_uri": "vault://a.txt"}),
            ("/v1/clip/encode-text", {"text": "hi"}),
            ("/v1/dinov2/encode-multiview", {"images": []}),
            (
                "/v1/synapse/jobs",
                {"contract_version": SYNAPSE_CONTRACT_VERSION, "kind": "recon_3d"},
            ),
        ):
            r = urllib.request.Request(
                f"http://127.0.0.1:{ip}{route}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_iso:
                urllib.request.urlopen(r, timeout=5)
            assert exc_iso.value.code == 404, f"Expected 404 for {route}"
            err = json.loads(exc_iso.value.read().decode("utf-8"))
            assert err["error_code"] == "ERR_SERVICE_DISABLED"
    finally:
        srv_iso.shutdown()
        srv_iso.server_close()

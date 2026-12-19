"""RFC 0155 v1.4 (R155-V14-04 / INV-0155-07b) non-NB3 L1 AI Egress gateway priority tests."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import numpy as np
import pytest
from synapse.adapters._cloud_transports import GoogleGenAITransport
from synapse.adapters.base import VideoGenerationConfig
from synapse.adapters.cloud import DegradedSegment, GeminiOmniAdapter
from synapse.bench.motion_ssae_eval import HttpVlmSsaeJudge, decompose_motion_prompt_to_ssae
from synapse.morph.ai_planner import VlmMorphPlanner
from synapse.orchestration.provider_router import CLOUD_CLOSED_PROVIDERS, ProviderRouter
from synapse.pipeline._v2a_schemas import _resolve_cloud_endpoint
from synapse.recon.wgp_geo.schema import WgpGeoBlueprint
from synapse.recon.wgp_geo.vlm_backend import GeminiVlmWgpBackend


def _clear_ai_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "DERVGEN_AI_GATEWAY_URL",
        "DERVGEN_AI_GATEWAY_TOKEN",
        "DERVGEN_PASSPORT_TOKEN",
        "DERVGEN_GEMINI_ENDPOINT",
        "DERVGEN_DEEPSEEK_ENDPOINT",
        "DERVGEN_GEMINI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "OMNIMORPH_VLM_URL",
        "OMNIMORPH_VLM_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


def test_provider_router_prefers_ai_gateway_url_and_preserves_legacy_hint() -> None:
    for model_id in ("gemini-4-hydrogen", "gemini-4-pro", "deepseek-cloud"):
        spec = CLOUD_CLOSED_PROVIDERS[model_id]
        assert spec.endpoint_env_var == "DERVGEN_AI_GATEWAY_URL"
        assert spec.legacy_endpoint_env_var
        decision = ProviderRouter().resolve(model_id, require_gpu_slot=False)
        assert decision.execution_plane == "cloud_http"
        assert decision.gpu_slots_allocated == 0
        assert decision.endpoint_hint == "env:DERVGEN_AI_GATEWAY_URL"
        assert decision.legacy_endpoint_hint == f"env:{spec.legacy_endpoint_env_var}"


def test_http_vlm_ssae_judge_prefers_ai_gateway_url_over_legacy_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_ai_envs(monkeypatch)
    monkeypatch.setenv("DERVGEN_AI_GATEWAY_URL", "http://127.0.0.1:18082")
    monkeypatch.setenv("DERVGEN_GEMINI_ENDPOINT", "https://legacy.invalid/v1/chat")
    monkeypatch.setenv("DERVGEN_AI_GATEWAY_TOKEN", "m2m-ssae-tok")

    captured: dict[str, Any] = {}

    def _transport(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_sec: float,
    ) -> dict[str, Any]:
        captured["url"] = url
        captured["headers"] = headers
        content_list = payload["messages"][0]["content"]
        verdicts: dict[str, str] = {}
        for line in str(content_list[0]["text"]).splitlines():
            if line.startswith("- c"):
                verdicts[line.split()[1]] = "Yes"
        return {"choices": [{"message": {"content": json.dumps({"verdicts": verdicts})}}]}

    judge = HttpVlmSsaeJudge(judge_model="gemini-4-hydrogen", transport=_transport)
    url, env_name = judge.resolve_endpoint()
    assert env_name == "DERVGEN_AI_GATEWAY_URL"
    assert url == "http://127.0.0.1:18082/api/v1/ai/chat/completions"

    spec = decompose_motion_prompt_to_ssae("Walk forward", "locomotion")
    out = judge(spec, b"\x89PNG\r\n\x1a\n")
    assert '"verdicts"' in out
    assert captured["url"] == "http://127.0.0.1:18082/api/v1/ai/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer m2m-ssae-tok"


def test_v2a_and_omnimorph_prefer_ai_gateway_url_and_m2m_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_ai_envs(monkeypatch)
    monkeypatch.setenv("DERVGEN_AI_GATEWAY_URL", "http://127.0.0.1:18082/api/v1/ai")
    monkeypatch.setenv("DERVGEN_GEMINI_ENDPOINT", "https://legacy-v2a.invalid/v1/chat")
    monkeypatch.setenv("OMNIMORPH_VLM_URL", "https://legacy-morph.invalid/v1/chat")
    monkeypatch.setenv("DERVGEN_PASSPORT_TOKEN", "passport-m2m-tok")

    url, src = _resolve_cloud_endpoint(
        {
            "model_id": "gemini-4-hydrogen",
            "endpoint_hint": "env:DERVGEN_AI_GATEWAY_URL",
            "legacy_endpoint_hint": "env:DERVGEN_GEMINI_ENDPOINT",
        },
        None,
    )
    assert src == "DERVGEN_AI_GATEWAY_URL"
    assert url == "http://127.0.0.1:18082/api/v1/ai/chat/completions"

    planner = VlmMorphPlanner()
    assert planner.vlm_endpoint_url == "http://127.0.0.1:18082/api/v1/ai/chat/completions"
    assert planner.api_key == "passport-m2m-tok"
    assert planner.allow_loopback is True


def test_wgp_vlm_and_cloud_adapters_route_via_gateway_without_gemini_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_ai_envs(monkeypatch)

    seen_requests: list[tuple[str, str, dict[str, Any]]] = []
    sample_bp = WgpGeoBlueprint.model_validate(
        {
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "gw_vlm_box",
            "category": "prop.test",
            "metric_bbox_m": [0.1, 0.1, 0.1],
            "parts": [
                {
                    "part_id": "body",
                    "operator": {
                        "op": "prim",
                        "kind": "box",
                        "size_m": [0.1, 0.1, 0.1],
                    },
                }
            ],
        }
    )

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            _ = (fmt, args)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen_requests.append((self.path, self.headers.get("Authorization", ""), body))
            if body.get("model") == "veo-2.0-generate-001":
                resp = {"frames": np.full((2, 8, 8, 3), 42, dtype=np.uint8).tolist()}
            else:
                resp = {"output_text": json.dumps(sample_bp.model_dump(mode="json"))}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base_url = f"http://127.0.0.1:{srv.server_port}"
        monkeypatch.setenv("DERVGEN_AI_GATEWAY_URL", base_url)
        monkeypatch.setenv("DERVGEN_AI_GATEWAY_TOKEN", "gw-m2m-secret")

        # 1. GeminiVlmWgpBackend strict mode succeeds via gateway with zero GEMINI_API_KEY
        vlm = GeminiVlmWgpBackend(strict=True)
        bp = vlm.propose_blueprint(
            blueprint_id="gw_vlm_box",
            category="prop.test",
            metric_bbox_m=(0.1, 0.1, 0.1),
            ortho_masks={"front": np.ones((16, 16), dtype=bool)},
        )
        assert bp.blueprint_id == "gw_vlm_box"
        assert vlm.fallback_used is False

        # 2. GoogleGenAITransport & GeminiOmniAdapter work via gateway with zero GEMINI_API_KEY
        transport = GoogleGenAITransport()
        assert transport.is_available() is True
        adapter = GeminiOmniAdapter()
        seg = DegradedSegment(
            start_frame=0,
            end_frame=1,
            first_anchor_png=b"\x89PNG\r\n\x1a\na",
            last_anchor_png=b"\x89PNG\r\n\x1a\nb",
            camera_trajectory=np.eye(4)[None, ...],
            camera_motion_enum="static",
            motion_intensity=0.0,
        )
        cfg = VideoGenerationConfig(seed=1, width=8, height=8, num_frames=2)
        frames = adapter._ensure_transport().submit_segment(seg, cfg)
        assert frames.shape == (2, 8, 8, 3)

        assert len(seen_requests) == 2
        assert all(path == "/api/v1/ai/gemini/generate" for path, _, _ in seen_requests)
        assert all(auth == "Bearer gw-m2m-secret" for _, auth, _ in seen_requests)
    finally:
        srv.shutdown()
        srv.server_close()

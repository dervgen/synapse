"""Tests for PR-M93-01: RFC 0128 model names alignment & FoundaryClient 40-service parity."""

from __future__ import annotations

import io
import json
from typing import Any
from unittest.mock import patch

import pytest
from dervgen_serving.clip_embedding import (
    CLIP_MODEL_ID,
    DINOV2_MODEL_ID,
    build_vault_callback_payload,
    normalize_embedding_model_name,
)
from dervgen_serving.schemas import SERVING_SERVICES
from synapse.bridge.foundary_client import (
    CANONICAL_FOUNDARY_SERVICE_NAMES,
    DEPRECATED_FOUNDARY_SERVICE_NAMES,
    FOUNDARY_SERVICE_NAMES,
    FoundaryClient,
    FoundaryRequest,
    FoundaryResponse,
    FoundaryTransport,
    HttpFoundaryTransport,
    MockFoundaryTransport,
)


def test_rfc0128_canonical_model_names_match_asset_vault_exactly() -> None:
    """CLIP & DINOv2 model IDs match asset-vault visual_search/hybrid_search byte-for-byte."""
    assert CLIP_MODEL_ID == "clip-vit-base-patch32"
    assert DINOV2_MODEL_ID == "dinov2-vitb14"

    # Legacy aliases resolve transparently to canonical IDs
    assert normalize_embedding_model_name("clip-vit-b-32") == "clip-vit-base-patch32"
    assert normalize_embedding_model_name("dinov2-vit-b-14") == "dinov2-vitb14"
    assert normalize_embedding_model_name("clip-vit-base-patch32") == "clip-vit-base-patch32"
    assert normalize_embedding_model_name("dinov2-vitb14") == "dinov2-vitb14"

    cb_clip = build_vault_callback_payload(
        asset_id="a1",
        version_id="v1",
        result={"model": "clip-vit-b-32", "dim": 512, "embedding": [0.0] * 512},
    )
    assert cb_clip["embedding"]["model_name"] == "clip-vit-base-patch32"

    cb_dino = build_vault_callback_payload(
        asset_id="a2",
        version_id="v1",
        result={"model": DINOV2_MODEL_ID, "dim": 768, "embedding": [0.0] * 768},
    )
    assert cb_dino["embedding"]["model_name"] == "dinov2-vitb14"


def test_foundary_client_catalog_matches_all_40_serving_services() -> None:
    """CANONICAL_FOUNDARY_SERVICE_NAMES matches dervgen_serving.schemas.SERVING_SERVICES 1:1."""
    assert set(CANONICAL_FOUNDARY_SERVICE_NAMES) == set(SERVING_SERVICES)
    assert len(CANONICAL_FOUNDARY_SERVICE_NAMES) == 42
    assert set(DEPRECATED_FOUNDARY_SERVICE_NAMES).isdisjoint(set(CANONICAL_FOUNDARY_SERVICE_NAMES))
    assert set(FOUNDARY_SERVICE_NAMES) == (
        set(CANONICAL_FOUNDARY_SERVICE_NAMES) | set(DEPRECATED_FOUNDARY_SERVICE_NAMES)
    )

    client = FoundaryClient(MockFoundaryTransport())
    for svc in ("wan4_open", "open_delight", "face_gnm_fit", "couture_synth", "hy_motion_1_0"):
        resp = client.infer(svc, inputs={"probe": True})
        assert resp.status == "ok"
        assert resp.service == svc


def test_base_foundary_transport_poll_job_raises_not_implemented() -> None:
    """Base FoundaryTransport.poll_job() must raise NotImplementedError (never silent success)."""

    class _SyncOnlyTransport(FoundaryTransport):
        def submit(self, request: FoundaryRequest) -> FoundaryResponse:
            return FoundaryResponse(status="ok", service=request.service)

    transport = _SyncOnlyTransport()
    with pytest.raises(NotImplementedError):
        transport.poll_job("job-123", service="wan4_open")


def test_http_foundary_transport_propagates_auth_trace_and_idempotency_headers() -> None:
    """submit, submit_job, and poll_job all propagate Authorization, traceparent & Idempotency-Key."""
    captured: list[tuple[str, dict[str, str]]] = []

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    transport = HttpFoundaryTransport(
        serving_url="http://127.0.0.1:8080",
        allow_loopback=True,
        auth_token="secret-tok-123",
    )

    def _fake_open(req: Any, **_kwargs: Any) -> _FakeResp:
        hdrs = {k.lower(): v for k, v in req.header_items()}
        captured.append((req.full_url, hdrs))
        if req.full_url.endswith("/v1/wan4_open"):
            return _FakeResp({"status": "ok", "service": "wan4_open", "outputs": {"ok": 1}})
        return _FakeResp(
            {
                "job_id": "job-1",
                "service": "wan4_open",
                "state": "succeeded",
                "progress": 1.0,
                "outputs": {"ok": 1},
            }
        )

    with patch.object(transport, "_open_url", side_effect=_fake_open):
        req = FoundaryRequest(service="wan4_open", job_id="job-1")
        transport.submit(req)
        transport.submit_job(req)
        transport.poll_job("job-1", service="wan4_open")

    assert len(captured) == 3
    for idx, (_url, hdrs) in enumerate(captured):
        assert hdrs.get("authorization") == "Bearer secret-tok-123"
        assert "traceparent" in hdrs
        if idx in (0, 1):
            assert "idempotency-key" in hdrs and len(hdrs["idempotency-key"]) == 64

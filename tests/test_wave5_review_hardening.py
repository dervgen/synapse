# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RED->GREEN regression tests for Wave 5 Synapse review hardening (REV-SYNAPSE-01..05)."""

from __future__ import annotations

import contextlib
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving._adapters.base import AdapterMetadata, BaseServingAdapter
from dervgen_serving._studio import dispatch_native
from dervgen_serving.synapse_contract import ROUTE_SYNAPSE_JOBS, dispatch_synapse_contract_request
from synapse.bridge.http_security import SafeRedirectHandler, validate_safe_url
from synapse.errors import ContractValidationError
from synapse.morph._mcp_client import OmniMorphExitError, resolve_forgekit_mcp_command
from synapse.observability import bound_image_u8
from synapse.reverse.llm_backend import ModelConfig, OpenAICompatibleBackend


class _NonCommercialStubAdapter(BaseServingAdapter):
    meta = AdapterMetadata(
        service_name="non_comm_stub",
        model_repo="test/non-comm",
        role="test_stub",
        min_vram_gb=1,
    )
    commercial_allowed = False
    license_id = "CC-BY-NC-4.0"

    def _infer_synthetic(
        self, inputs: dict[str, Any], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return {"ok": True}

    def _infer_torch(
        self, inputs: dict[str, Any], params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return {"ok": True}

    def infer(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"ok": True, "is_mock": bool((params or {}).get("return_mock", False))}


def test_rev_synapse_01_commercial_only_and_worker_cmd_enforcement(tmp_path: Path) -> None:
    adapter = _NonCommercialStubAdapter(cas_dir=tmp_path, allow_mock=False)
    # commercial_only=True MUST take precedence over client allow_non_commercial=True
    status, body = dispatch_synapse_contract_request(
        ROUTE_SYNAPSE_JOBS,
        {
            "kind": "non_comm_stub",
            "params": {"allow_non_commercial": True},
        },
        adapters={"non_comm_stub": adapter},
        commercial_only=True,
    )
    assert status != 200
    assert body.get("error")

    # worker_cmd injection in params must be rejected
    status_cmd, body_cmd = dispatch_synapse_contract_request(
        ROUTE_SYNAPSE_JOBS,
        {
            "kind": "non_comm_stub",
            "params": {"worker_cmd": ["/bin/sh", "-c", "id"]},
        },
        adapters={"non_comm_stub": adapter},
        commercial_only=False,
    )
    assert status_cmd != 200
    assert "worker_cmd" in body_cmd["error"]

    # Mock output rejected when adapter.allow_mock is False
    status_mock, body_mock = dispatch_synapse_contract_request(
        ROUTE_SYNAPSE_JOBS,
        {
            "kind": "non_comm_stub",
            "commercial_only": False,
            "params": {"allow_non_commercial": True, "return_mock": True},
        },
        adapters={"non_comm_stub": adapter},
        commercial_only=False,
    )
    assert status_mock != 200
    assert "mock" in body_mock["error"].lower()


def test_rev_synapse_02_reject_shell_mcp_command(tmp_path: Path) -> None:
    with pytest.raises(OmniMorphExitError):
        resolve_forgekit_mcp_command(["sh", "-c", "id"], safe_root=tmp_path)
    with pytest.raises(OmniMorphExitError):
        resolve_forgekit_mcp_command(["bash", "-c", "id"], safe_root=tmp_path)


def test_rev_synapse_03_private_ssrf_and_redirect_headers() -> None:
    for blocked in (
        "http://10.0.0.5/internal",
        "http://172.16.0.10/internal",
        "http://192.168.1.20/internal",
        "http://100.64.0.6:9092/mesh",
        "http://[fd00::1]/ula",
    ):
        with pytest.raises(ContractValidationError):
            validate_safe_url(blocked, allow_loopback=False)

    # Loopback allowed only when allow_loopback=True, still blocking RFC1918
    url, ips = validate_safe_url("http://127.0.0.1:8080/health", allow_loopback=True)
    assert url.startswith("http://127.0.0.1")
    assert "127.0.0.1" in ips
    with pytest.raises(ContractValidationError):
        validate_safe_url("http://10.0.0.1/secret", allow_loopback=True)

    assert "x-callback-signature" in SafeRedirectHandler._SENSITIVE_HEADERS

    # Substring localhost bypass in LLMBackend must fail
    evil_backend = OpenAICompatibleBackend(
        ModelConfig(provider="openai", base_url="https://localhost.attacker.example/v1")
    )
    assert evil_backend._is_loopback_endpoint() is False
    ok_backend = OpenAICompatibleBackend(
        ModelConfig(provider="openai", base_url="http://localhost:8000/v1")
    )
    assert ok_backend._is_loopback_endpoint() is True


def test_rev_synapse_04_triposg_use_flash_decoder_and_local_files_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        dispatch_native, "_extract_pil_image_for_3d", lambda *_a, **_kw: "fake_pil_image"
    )

    class _FakeTripoSGPipe:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> _FakeTripoSGPipe:
            recorded["from_pretrained_kwargs"] = dict(kwargs)
            return cls()

        def __call__(
            self,
            image: Any = None,
            num_inference_steps: int = 50,
            generator: Any = None,
            use_flash_decoder: bool = True,
        ) -> dict[str, Any]:
            recorded["use_flash_decoder"] = use_flash_decoder
            return {"vertices": np.zeros((3, 3), dtype=np.float32), "faces": np.array([[0, 1, 2]])}

    class _FakeGen:
        def manual_seed(self, seed: int) -> _FakeGen:
            return self

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def empty_cache() -> None:
            pass

    fake_torch = type(
        "_FakeTorch",
        (),
        {
            "cuda": _FakeCuda,
            "Generator": staticmethod(lambda device="cpu": _FakeGen()),
            "inference_mode": staticmethod(lambda: contextlib.nullcontext()),
        },
    )

    spec = type("Spec", (), {"model_id": "triposg"})()
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    _ = dispatch_native._dispatch_triposg_package(
        _FakeTripoSGPipe,
        spec,
        tmp_path,
        {"image": img},
        {"num_inference_steps": 4},
        fake_torch,
        "cpu",
    )
    assert recorded["from_pretrained_kwargs"].get("local_files_only") is True
    assert recorded["use_flash_decoder"] is False
    assert (
        inspect.signature(validate_safe_url).parameters["allow_private_networks"].default is False
    )


def test_rev_synapse_05_tier0_linear_to_srgb_no_cycle() -> None:
    arr = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
    out = bound_image_u8(arr, is_linear=True)
    assert out.dtype == np.uint8
    assert int(out[0, 0, 0]) == 0
    assert 185 <= int(out[0, 0, 1]) <= 189
    assert int(out[0, 0, 2]) == 255

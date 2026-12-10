# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Negative and regression tests for PLAN-M97-M101 PR-M97-03 (NEG-M97-03).

Covers remote pickle RCE elimination, restricted unpickling, SSRF host-allowlist
separation & pinned-IP migration, morph loopback SSRF defaults, bounded zlib
decompression, and upgraded architecture_hygiene_guard AST checks on python/ + scripts/.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import pytest
from dervgen_serving.clip_embedding import UnsafeMediaRequestError, validate_outbound_url
from synapse.bridge.http_security import bounded_zlib_decompress
from synapse.errors import ContractValidationError
from synapse.mocap._safe_pickle import safe_restricted_pickle_load
from synapse.morph.ai_planner import VlmMorphPlanner
from synapse.morph.perception import FoundaryServingPerceptionClient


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

    # Callback to 127.0.0.1 is allowed
    assert (
        validate_outbound_url("http://127.0.0.1:8080/cb", purpose="callback")
        == "http://127.0.0.1:8080/cb"
    )
    # image_url to 127.0.0.1 MUST still be blocked!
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
    import zlib

    raw = b"A" * (128 * 1024)
    comp = zlib.compress(raw)
    assert bounded_zlib_decompress(comp, max_bytes=256 * 1024) == raw
    with pytest.raises(ValueError, match="exceeds"):
        bounded_zlib_decompress(comp, max_bytes=4096)


def test_neg_m97_03_hygiene_guard_detects_scripts_opener_pickle_and_torch_load(
    tmp_path: Path,
) -> None:
    """architecture_hygiene_guard must scan scripts/ and flag opener.open, pickle.loads, torch.load."""
    import importlib.util
    import sys

    guard_path = Path(__file__).resolve().parents[1] / "tools" / "architecture_hygiene_guard.py"
    spec = importlib.util.spec_from_file_location("architecture_hygiene_guard", guard_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["architecture_hygiene_guard"] = mod
    spec.loader.exec_module(mod)

    bad_script = tmp_path / "scripts" / "bad_fetch.py"
    bad_script.parent.mkdir(parents=True, exist_ok=True)
    bad_script.write_text(
        "import pickle, torch, urllib.request\n"
        "opener = urllib.request.build_opener()\n"
        "opener.open('https://example.com')\n"
        "pickle.loads(b'abc')\n"
        "torch.load('x.pt', weights_only=False)\n",
        encoding="utf-8",
    )
    code, payload = mod.run_hygiene_guard(repo_root=tmp_path)
    assert code == 10
    rule_ids = {v["rule_id"] for v in payload["violations"]}
    assert "SEC-OPENER-OPEN" in rule_ids
    assert "SEC-PICKLE" in rule_ids
    assert "SEC-TORCH-LOAD" in rule_ids

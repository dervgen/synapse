"""Security, packaging, and cross-package DAG regression tests for PLAN-M74 Wave 1."""

from __future__ import annotations

import base64
import sys
import tomllib
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import get_adapter
from dervgen_serving.schemas import (
    STUDIO_MODEL_PROFILES,
    decode_ndarray,
    encode_ndarray,
)
from dervgen_serving.server import ServingEngine
from dervgen_serving.studio_adapters import (
    ReconModelRunnerRegistry,
    UnsafeImagePathError,
    UntrustedWorkerCommandError,
    _resolve_safe_image_path,
)
from synapse.models.profiles import (
    ARKIT52_NAMES,
    WEARABLE_PART_LABELS,
)
from synapse.models.profiles import (
    STUDIO_MODEL_PROFILES as SYNAPSE_STUDIO_PROFILES,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_td_p0_01_rejects_untrusted_worker_cmd_rce_in_params(tmp_path: Path) -> None:
    """TD-P0-01: Per-request params['worker_cmd'] MUST be rejected at registry, adapter, and HTTP server."""
    ReconModelRunnerRegistry.clear_custom_runners()
    with pytest.raises(UntrustedWorkerCommandError, match="ERR_UNTRUSTED_WORKER_CMD"):
        ReconModelRunnerRegistry.resolve_worker_cmd(
            "trellis2",
            {"worker_cmd": [sys.executable, "-c", "print('pwned')"]},
        )

    model_dir = tmp_path / "trellis2"
    model_dir.mkdir(parents=True)
    rng = np.random.default_rng(42)
    weights_payload: dict[str, Any] = {
        "slat_flow.blocks.0.attn.qkv.weight": rng.standard_normal((8, 8)).astype(np.float32),
        "pbr_decoder.head.weight": rng.standard_normal((8, 8)).astype(np.float32),
    }
    np.savez(model_dir / "weights.npz", **weights_payload)

    adp = get_adapter("trellis2", cas_dir=tmp_path, allow_mock=False)
    with pytest.raises(UntrustedWorkerCommandError, match="ERR_UNTRUSTED_WORKER_CMD"):
        adp.infer({"prompt": "chair"}, {"worker_cmd": "/bin/sh -c id"})

    engine = ServingEngine(cas_dir=tmp_path, allow_mock=False)
    try:
        code, resp = engine.infer(
            "trellis2",
            {
                "service": "trellis2",
                "inputs": {"prompt": "chair"},
                "params": {"worker_cmd": [sys.executable, "-c", "print('pwned')"]},
            },
        )
        assert code == 400
        assert resp["status"] == "error"
        assert resp.get("error_code") == "ERR_UNTRUSTED_WORKER_CMD"

        job_code, job_resp = engine.submit_job(
            "trellis2",
            {
                "service": "trellis2",
                "inputs": {"prompt": "chair"},
                "params": {"worker_cmd": "/bin/sh -c id"},
            },
        )
        assert job_code == 400
        assert job_resp["state"] == "failed"
        assert job_resp.get("error_code") == "ERR_UNTRUSTED_WORKER_CMD"
    finally:
        engine.close()


def test_td_p0_01_decode_ndarray_blocks_zlib_decompression_bomb_and_shape_mismatch() -> None:
    """TD-P0-01: decode_ndarray enforces streaming max_bytes ceiling and exact shape byte match."""
    # Round-trip small valid array succeeds
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    enc = encode_ndarray(arr)
    dec = decode_ndarray(enc)
    np.testing.assert_array_equal(dec, arr)

    # Highly compressible 4 MiB zero payload vs 64 KiB cap triggers decompression ceiling
    raw_zeros = bytes(4 * 1024 * 1024)
    bomb_b64 = base64.b64encode(zlib.compress(raw_zeros, level=9)).decode("ascii")
    assert len(bomb_b64) < 16384  # Tiny compressed payload

    # Case 1: declared shape lies small, but decompressed stream explodes past max_bytes
    deceptive_envelope: dict[str, Any] = {
        "__ndarray__": True,
        "dtype": "uint8",
        "shape": [16],
        "encoding": "zlib_b64",
        "data": bomb_b64,
    }
    with pytest.raises(ValueError, match="ERR_NDARRAY_DECOMPRESS_LIMIT"):
        decode_ndarray(deceptive_envelope, max_bytes=64 * 1024)

    # Case 2: declared shape exceeds max_bytes immediately
    oversized_envelope: dict[str, Any] = {
        "__ndarray__": True,
        "dtype": "float32",
        "shape": [1024, 1024, 128],  # 512 MiB
        "encoding": "zlib_b64",
        "data": bomb_b64,
    }
    with pytest.raises(ValueError, match="ERR_NDARRAY_DECOMPRESS_LIMIT"):
        decode_ndarray(oversized_envelope)

    # Case 3: negative dimension rejected
    with pytest.raises(ValueError, match="ERR_NDARRAY_SHAPE_INVALID"):
        decode_ndarray({**enc, "shape": [-1, 4]})

    # Case 4: mismatched byte length rejected
    with pytest.raises(ValueError, match="ERR_NDARRAY_SHAPE_INVALID"):
        decode_ndarray({**enc, "shape": [2, 4]})


def test_td_p0_01_resolve_safe_image_path_blocks_traversal(tmp_path: Path) -> None:
    """TD-P0-01: inputs['image_path'] cannot escape allowed serving roots."""
    allowed = tmp_path / "cas"
    allowed.mkdir()
    ok_img = allowed / "input.png"
    ok_img.write_bytes(b"png")

    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    assert _resolve_safe_image_path(str(ok_img), (allowed,)) == ok_img.resolve()

    with pytest.raises(UnsafeImagePathError, match="ERR_UNSAFE_IMAGE_PATH"):
        _resolve_safe_image_path(str(allowed / ".." / "secret.txt"), (allowed,))

    with pytest.raises(UnsafeImagePathError, match="ERR_UNSAFE_IMAGE_PATH"):
        _resolve_safe_image_path(str(outside), (allowed,))

    with pytest.raises(UnsafeImagePathError, match="ERR_UNSAFE_IMAGE_PATH"):
        _resolve_safe_image_path("", (allowed,))


def test_td_p1_01_packaging_version_and_one_way_profiles_ssot(tmp_path: Path) -> None:
    """TD-P1-01: dervgen-serving declares synapse dependency, version matches health(), SSOT shared."""
    serving_toml = tomllib.loads(
        (_REPO_ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8")
    )
    deps = serving_toml["project"]["dependencies"]
    assert any(d.startswith("synapse") for d in deps), f"Missing synapse dependency in {deps}"
    declared_version = serving_toml["project"]["version"]

    engine = ServingEngine(cas_dir=tmp_path, allow_mock=True)
    try:
        health = engine.health()
        assert health["version"] == declared_version
    finally:
        engine.close()

    # Single source of truth identity between synapse.models.profiles and dervgen_serving.schemas
    assert STUDIO_MODEL_PROFILES is SYNAPSE_STUDIO_PROFILES
    assert len(ARKIT52_NAMES) == 52
    assert len(WEARABLE_PART_LABELS) == 15


def test_td_p1_02_data_inspector_retired_with_archive_record() -> None:
    """PR-M96-01 (Option A): tools/data-inspector is formally retired and documented."""
    di_dir = _REPO_ROOT / "tools" / "data-inspector"
    assert not di_dir.exists(), "tools/data-inspector must remain retired (PR-M96-01 Option A)"
    retirement_doc = _REPO_ROOT / "docs" / "archive" / "RETIREMENT-DATA-INSPECTOR.md"
    assert retirement_doc.is_file()
    assert "PR-M96-01" in retirement_doc.read_text(encoding="utf-8")

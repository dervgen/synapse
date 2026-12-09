# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for PR-M95-01: shared synapse.io, bridge.wire_codec, and dead-code/bug cleanup."""

from __future__ import annotations

import base64
import hashlib
import re
import types
import zlib
from pathlib import Path

import numpy as np
import pytest
from synapse.bridge.foundary_client import decode_foundary_ndarray, encode_foundary_ndarray
from synapse.bridge.wire_codec import (
    decode_wire_ndarray,
    encode_wire_ndarray,
    generate_traceparent,
    select_default_cuda_dtype,
    select_torch_device_and_dtype,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.io import (
    pack_glb_chunks,
    parse_glb_chunks,
    parse_glb_chunks_bytes,
    parse_obj_text,
    read_glb_accessor,
    read_obj_groups,
    read_obj_raw,
    sha256_bytes,
    sha256_file,
    write_glb_chunks,
    write_obj_raw,
)
from synapse.telemetry import MemoryForecaster
from synapse.viewer.static_html import VIEWER_HTML_TEMPLATE


def test_sha256_file_and_bytes(tmp_path: Path) -> None:
    payload = b"synapse-v8-shared-io-hash-check" * 128
    p = tmp_path / "sample.bin"
    p.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert sha256_bytes(payload) == expected
    assert sha256_file(p) == expected


def test_glb_chunk_roundtrip_and_accessor(tmp_path: Path) -> None:
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    raw_bin = positions.tobytes()
    doc = {
        "asset": {"version": "2.0"},
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(raw_bin)}],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
            }
        ],
    }
    glb_bytes = pack_glb_chunks(doc, raw_bin)
    parsed_doc, parsed_bin = parse_glb_chunks_bytes(glb_bytes)
    assert parsed_doc["asset"]["version"] == "2.0"
    decoded = read_glb_accessor(parsed_bin, parsed_doc["bufferViews"], parsed_doc["accessors"][0])
    np.testing.assert_allclose(decoded, positions)

    out_path = tmp_path / "tri.glb"
    write_glb_chunks(out_path, doc, raw_bin)
    disk_doc, disk_bin = parse_glb_chunks(out_path)
    assert disk_doc["buffers"][0]["byteLength"] % 4 == 0
    assert len(disk_bin) % 4 == 0

    with pytest.raises(AssetNotFoundError):
        parse_glb_chunks(tmp_path / "missing.glb")
    with pytest.raises(ContractValidationError):
        parse_glb_chunks_bytes(b"NOT_GLTF_HEADER_00000000")


def test_obj_raw_and_groups_roundtrip(tmp_path: Path) -> None:
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    obj_path = tmp_path / "quad.obj"
    write_obj_raw(obj_path, verts, faces)
    v2, f2 = read_obj_raw(obj_path)
    np.testing.assert_allclose(v2, verts)
    np.testing.assert_array_equal(f2, faces)

    text = "g part_a\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n"
    pv, pf = parse_obj_text(text)
    assert pv.shape == (4, 3)
    assert pf.shape == (2, 3)

    grp_path = tmp_path / "grouped.obj"
    grp_path.write_text(text, encoding="utf-8")
    gv, gf, groups = read_obj_groups(grp_path)
    assert gv.shape == (4, 3)
    assert gf.shape == (2, 3)
    assert list(groups.keys()) == ["part_a"]


def test_wire_ndarray_roundtrip_and_zip_bomb_guard() -> None:
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    env = encode_wire_ndarray(arr)
    assert env["__ndarray__"] is True
    out = decode_wire_ndarray(env)
    np.testing.assert_array_equal(out, arr)
    # Foundary client delegates cleanly
    np.testing.assert_array_equal(decode_foundary_ndarray(encode_foundary_ndarray(arr)), arr)

    # Zip-bomb ceiling enforcement
    huge_zeros = b"\x00" * 1024
    bomb = {
        "__ndarray__": True,
        "dtype": "uint8",
        "shape": [16],
        "encoding": "zlib_b64",
        "data": base64.b64encode(zlib.compress(huge_zeros, level=9)).decode("ascii"),
    }
    with pytest.raises(ContractValidationError, match="ERR_NDARRAY_DECOMPRESS_LIMIT"):
        decode_wire_ndarray(bomb, max_bytes=64)


def test_traceparent_and_cuda_dtype_selection() -> None:
    tp = generate_traceparent()
    assert re.fullmatch(r"00-[0-9a-f]{32}-[0-9a-f]{16}-01", tp)

    def _fake_torch(cap_major: int, bf16_ok: bool) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            device=lambda name: f"dev:{name}",
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                is_bf16_supported=lambda: bf16_ok,
                get_device_capability=lambda _idx: (cap_major, 5),
            ),
        )

    assert select_default_cuda_dtype(_fake_torch(7, True), "cuda") == "fp16"
    assert select_default_cuda_dtype(_fake_torch(8, True), "cuda") == "bf16"
    assert select_default_cuda_dtype(_fake_torch(8, True), "cpu") == "fp32"
    dev, dt = select_torch_device_and_dtype(_fake_torch(7, True), "auto", "auto")
    assert dev == "dev:cuda" and dt == "fp16"


def test_viewer_html_guards_and_telemetry_multimodel() -> None:
    assert "f.camera_position || [0, 0, 0]" in VIEWER_HTML_TEMPLATE
    assert "fetch('./manifest.json')" in VIEWER_HTML_TEMPLATE
    assert 'href="./manifest.json"' in VIEWER_HTML_TEMPLATE

    f_trellis = MemoryForecaster.estimate_dit_peak_gb(1, 512, 512, model_variant="trellis2_4b")
    f_vace = MemoryForecaster.estimate_dit_peak_gb(17, 480, 832, model_variant="vace_1.3b")
    assert f_trellis.breakdown["weights_gb"] == 10.5
    assert f_vace.breakdown["weights_gb"] == 5.8

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Canonical binary glTF 2.0 (``.glb``) chunk & accessor I/O helpers (Tier-1 SSOT)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.errors import AssetNotFoundError, ContractValidationError

__all__ = [
    "CHUNK_BIN",
    "CHUNK_JSON",
    "GLB_MAGIC",
    "GLB_MAGIC_BYTES",
    "GLB_VERSION",
    "pack_glb_chunks",
    "parse_glb_chunks",
    "parse_glb_chunks_bytes",
    "read_glb_accessor",
    "write_glb_chunks",
    "write_mesh_gltf_pair",
]

GLB_MAGIC: int = 0x46546C67  # b"glTF"
GLB_MAGIC_BYTES: bytes = b"glTF"
GLB_VERSION: int = 2
CHUNK_JSON: int = 0x4E4F534A  # b"JSON"
CHUNK_BIN: int = 0x004E4942  # b"BIN\0"

_ACCESSOR_NCOMP: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

_ACCESSOR_DTYPE: dict[int, Any] = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}


def parse_glb_chunks_bytes(
    raw: bytes,
    *,
    source_label: str = "<bytes>",
) -> tuple[dict[str, Any], bytes]:
    """Parse glTF 2.0 JSON document and optional BIN buffer from raw ``.glb`` bytes."""
    if len(raw) < 20:
        raise ContractValidationError(
            f"GLB payload too small ({len(raw)} bytes): {source_label}",
            agent_fix_hint="Provide a valid glTF 2.0 binary (.glb) asset.",
        )
    magic, version, _total_len = struct.unpack("<III", raw[:12])
    if magic != GLB_MAGIC or version != GLB_VERSION:
        raise ContractValidationError(
            f"Invalid GLB header (magic={magic:#x}, version={version}) in {source_label}",
            agent_fix_hint="Ensure the file is a glTF 2.0 binary (.glb) starting with b'glTF'.",
        )
    json_len, json_type = struct.unpack("<II", raw[12:20])
    if json_type != CHUNK_JSON:
        raise ContractValidationError(
            f"First GLB chunk is not JSON (type={json_type:#x}) in {source_label}",
            agent_fix_hint="glTF 2.0 requires the first GLB chunk to be JSON.",
        )
    json_end = 20 + json_len
    if json_end > len(raw):
        raise ContractValidationError(
            f"Truncated GLB JSON chunk ({json_end} > {len(raw)}) in {source_label}",
            agent_fix_hint="Re-export the .glb asset; the file appears truncated.",
        )
    try:
        doc: dict[str, Any] = json.loads(raw[20:json_end].decode("utf-8"))
    except Exception as exc:
        raise ContractValidationError(
            f"Corrupt GLB JSON chunk in {source_label}: {exc}",
            agent_fix_hint="Validate the glTF 2.0 JSON chunk encoding.",
        ) from exc

    bin_data = b""
    if json_end + 8 <= len(raw):
        bin_len, bin_type = struct.unpack("<II", raw[json_end : json_end + 8])
        if bin_type == CHUNK_BIN:
            bin_data = raw[json_end + 8 : json_end + 8 + bin_len]
    return doc, bin_data


def parse_glb_chunks(glb_path: str | Path) -> tuple[dict[str, Any], bytearray]:
    """Read and parse glTF 2.0 JSON document and mutable BIN buffer from *glb_path*."""
    path = Path(glb_path)
    if not path.is_file():
        raise AssetNotFoundError(
            f"GLB file not found: {path}",
            agent_fix_hint="Provide an existing binary glTF 2.0 (.glb) file path.",
        )
    doc, bin_bytes = parse_glb_chunks_bytes(path.read_bytes(), source_label=str(path))
    return doc, bytearray(bin_bytes)


def pack_glb_chunks(doc: dict[str, Any], bin_data: bytes | bytearray) -> bytes:
    """Serialize a glTF 2.0 JSON dict and binary buffer into 4-byte-aligned ``.glb`` bytes."""
    bin_buf = bytearray(bin_data)
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    out_doc = dict(doc)
    if bin_buf:
        if out_doc.get("buffers"):
            buffers = [dict(b) for b in out_doc["buffers"]]
            buffers[0]["byteLength"] = len(bin_buf)
            out_doc["buffers"] = buffers
        else:
            out_doc["buffers"] = [{"byteLength": len(bin_buf)}]

    json_bytes = json.dumps(out_doc, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    has_bin = len(bin_buf) > 0
    total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_buf) if has_bin else 0)
    header = struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes
    if not has_bin:
        return header + json_chunk
    bin_chunk = struct.pack("<II", len(bin_buf), CHUNK_BIN) + bytes(bin_buf)
    return header + json_chunk + bin_chunk


def write_glb_chunks(
    out_path: str | Path,
    doc: dict[str, Any],
    bin_data: bytes | bytearray,
) -> Path:
    """Write 4-byte-aligned glTF 2.0 ``.glb`` chunks to *out_path*."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(pack_glb_chunks(doc, bin_data))
    return dest


def read_glb_accessor(
    bin_data: bytes | bytearray,
    buffer_views: list[dict[str, Any]],
    accessor: dict[str, Any],
) -> NDArray[Any]:
    """Decode a glTF 2.0 accessor buffer view into a little-endian NumPy array."""
    bv = buffer_views[int(accessor.get("bufferView", 0))]
    offset = int(bv.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    count = int(accessor["count"])
    comp_type = int(accessor["componentType"])
    acc_type = str(accessor["type"])
    if acc_type not in _ACCESSOR_NCOMP or comp_type not in _ACCESSOR_DTYPE:
        raise ContractValidationError(
            f"Unsupported glTF accessor format: type={acc_type!r}, componentType={comp_type!r}",
            agent_fix_hint="Use standard glTF 2.0 SCALAR/VEC*/MAT* and int8..float32 accessors.",
        )
    ncomp = _ACCESSOR_NCOMP[acc_type]
    dt = np.dtype(_ACCESSOR_DTYPE[comp_type]).newbyteorder("<")
    elem_bytes = dt.itemsize * ncomp
    stride = int(bv.get("byteStride") or elem_bytes)
    if stride == elem_bytes:
        arr = np.frombuffer(bin_data, dtype=dt, count=count * ncomp, offset=offset).copy()
        return arr.reshape((count, ncomp)) if ncomp > 1 else arr
    out = np.empty((count, ncomp), dtype=dt)
    for i in range(count):
        out[i] = np.frombuffer(bin_data, dtype=dt, count=ncomp, offset=offset + i * stride)
    return out if ncomp > 1 else out.reshape((count,))


def write_mesh_gltf_pair(
    path: str | Path,
    vertices: NDArray[Any],
    faces: NDArray[Any],
    *,
    uvs: NDArray[Any] | None = None,
    normals: NDArray[Any] | None = None,
    generator: str = "synapse-io-glb",
) -> Path:
    """Serialize an in-memory triangle mesh (POSITION/NORMAL/TEXCOORD_0/indices) to glTF 2.0 + ``.bin``."""
    v_arr = np.ascontiguousarray(vertices, dtype=np.float32)
    f_arr = np.ascontiguousarray(faces, dtype=np.uint32).ravel()
    if normals is not None and len(normals) == len(v_arr):
        n_arr = np.ascontiguousarray(normals, dtype=np.float32)
    else:
        n_acc = np.zeros_like(v_arr, dtype=np.float64)
        f2 = np.asarray(faces, dtype=np.int64)
        if len(f2) > 0:
            e1 = v_arr[f2[:, 1]].astype(np.float64) - v_arr[f2[:, 0]].astype(np.float64)
            e2 = v_arr[f2[:, 2]].astype(np.float64) - v_arr[f2[:, 0]].astype(np.float64)
            fn = np.cross(e1, e2)
            for c in range(3):
                np.add.at(n_acc, f2[:, c], fn)
        n_len = np.linalg.norm(n_acc, axis=-1, keepdims=True)
        n_arr = np.where(
            n_len > 1e-12, n_acc / np.maximum(n_len, 1e-12), np.array([0.0, 0.0, 1.0])
        ).astype(np.float32)

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def _append_chunk(raw_bytes: bytes, target: int) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw_bytes)
        idx = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": off, "byteLength": len(raw_bytes), "target": target}
        )
        return idx

    bv_pos = _append_chunk(v_arr.tobytes(), 34962)
    bv_nrm = _append_chunk(n_arr.tobytes(), 34962)
    acc_pos = len(accessors)
    accessors.append(
        {
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": len(v_arr),
            "type": "VEC3",
            "min": [float(x) for x in np.min(v_arr, axis=0)],
            "max": [float(x) for x in np.max(v_arr, axis=0)],
        }
    )
    acc_nrm = len(accessors)
    accessors.append(
        {"bufferView": bv_nrm, "componentType": 5126, "count": len(n_arr), "type": "VEC3"}
    )
    attrs: dict[str, int] = {"POSITION": acc_pos, "NORMAL": acc_nrm}
    if uvs is not None and len(uvs) == len(v_arr):
        uv_arr = np.ascontiguousarray(uvs, dtype=np.float32)
        bv_uv = _append_chunk(uv_arr.tobytes(), 34962)
        acc_uv = len(accessors)
        accessors.append(
            {"bufferView": bv_uv, "componentType": 5126, "count": len(uv_arr), "type": "VEC2"}
        )
        attrs["TEXCOORD_0"] = acc_uv
    bv_idx = _append_chunk(f_arr.tobytes(), 34963)
    acc_idx = len(accessors)
    accessors.append(
        {"bufferView": bv_idx, "componentType": 5125, "count": len(f_arr), "type": "SCALAR"}
    )
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    gltf_path = Path(path)
    gltf_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path = gltf_path.with_suffix(".bin")
    bin_path.write_bytes(bytes(bin_buf))
    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": generator},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": acc_idx, "mode": 4}]}],
        "buffers": [{"uri": bin_path.name, "byteLength": len(bin_buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    gltf_path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return gltf_path

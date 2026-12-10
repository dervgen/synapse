# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Leaf pure-NumPy mesh loaders for WGP-RoundTrip staging & catalog (breaks bench staging<->catalog cycle)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError


def _load_obj_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("f "):
            toks = line.split()[1:]
            idxs: list[int] = []
            for tok in toks:
                raw_i = tok.split("/")[0]
                if not raw_i:
                    continue
                vi = int(raw_i)
                idxs.append(vi - 1 if vi > 0 else len(verts) + vi)
            for k in range(1, len(idxs) - 1):
                faces.append((idxs[0], idxs[k], idxs[k + 1]))
    if not verts or not faces:
        raise ContractValidationError(
            f"OBJ mesh '{path}' has empty geometry (V={len(verts)}, F={len(faces)}).",
            agent_fix_hint="Provide a non-empty triangulated or polygonal Wavefront .obj mesh.",
        )
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _load_glb_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Minimal zero-dependency binary glTF 2.0 (.glb) POSITION + INDICES mesh reader."""
    raw = path.read_bytes()
    from synapse.io.glb import GLB_MAGIC_BYTES

    if len(raw) < 20 or raw[:4] != GLB_MAGIC_BYTES:
        raise ContractValidationError(
            f"Invalid GLB magic header in '{path}'.",
            agent_fix_hint="Provide a valid binary glTF 2.0 (.glb) file.",
        )
    offset = 12
    gltf_json: dict[str, Any] = {}
    bin_chunk = b""
    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_chunk = chunk_data

    accessors: list[dict[str, Any]] = gltf_json.get("accessors", [])
    views: list[dict[str, Any]] = gltf_json.get("bufferViews", [])
    meshes: list[dict[str, Any]] = gltf_json.get("meshes", [])
    comp_dtypes: dict[int, np.dtype[Any]] = {
        5121: np.dtype("<u1"),
        5123: np.dtype("<u2"),
        5125: np.dtype("<u4"),
        5126: np.dtype("<f4"),
    }
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def _read_accessor(acc_idx: int) -> np.ndarray:
        acc = accessors[acc_idx]
        bv = views[int(acc["bufferView"])]
        byte_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        dtype = comp_dtypes[int(acc["componentType"])]
        n_comp = type_counts[str(acc["type"])]
        count = int(acc["count"])
        byte_stride = int(bv.get("byteStride", 0))
        elem_bytes = dtype.itemsize * n_comp
        if byte_stride <= elem_bytes:
            arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * n_comp, offset=byte_off)
            return arr.reshape((count, n_comp)) if n_comp > 1 else arr.copy()
        out = np.empty((count, n_comp), dtype=dtype)
        for i in range(count):
            start = byte_off + i * byte_stride
            out[i] = np.frombuffer(bin_chunk, dtype=dtype, count=n_comp, offset=start)
        return out if n_comp > 1 else out[:, 0]

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    v_offset = 0
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor(int(attrs["POSITION"])).astype(np.float64)
            if "indices" in prim:
                idx = _read_accessor(int(prim["indices"])).astype(np.int64).reshape(-1, 3)
            else:
                n_tri = (len(pos) // 3) * 3
                idx = np.arange(n_tri, dtype=np.int64).reshape(-1, 3)
            all_v.append(pos)
            all_f.append(idx + v_offset)
            v_offset += len(pos)

    if not all_v or not all_f:
        raise ContractValidationError(
            f"GLB mesh '{path}' contains no triangle primitives.",
            agent_fix_hint="Export mesh with POSITION attributes and triangle indices.",
        )
    return np.vstack(all_v), np.vstack(all_f)


def load_staged_mesh_file(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(vertices, faces)`` from ``.npz``, ``.obj``, or binary ``.glb``."""
    if not mesh_path.is_file():
        raise AssetNotFoundError(
            f"Staged 3D mesh file not found: {mesh_path}",
            agent_fix_hint="Stage the Google Drive mesh file (.obj/.glb/.npz) before running.",
        )
    suffix = mesh_path.suffix.lower()
    if suffix == ".npz":
        data = np.load(mesh_path)
        verts = np.asarray(data["vertices"], dtype=np.float64)
        faces = np.asarray(data["faces"], dtype=np.int64)
        if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
            raise ContractValidationError(
                f"Invalid .npz mesh shapes in '{mesh_path}': V={verts.shape}, F={faces.shape}.",
                agent_fix_hint="Store vertices as (N, 3) float and faces as (M, 3) int.",
            )
        return verts, faces
    if suffix == ".obj":
        return _load_obj_mesh(mesh_path)
    if suffix == ".glb":
        return _load_glb_mesh(mesh_path)
    raise ContractValidationError(
        f"Unsupported staged mesh extension '{suffix}' for '{mesh_path}'.",
        agent_fix_hint="Convert staged 3D mesh to .glb, .obj, or .npz.",
    )


__all__ = [
    "_load_glb_mesh",
    "_load_obj_mesh",
    "load_staged_mesh_file",
]

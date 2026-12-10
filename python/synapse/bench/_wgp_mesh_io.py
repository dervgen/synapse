# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Leaf pure-NumPy mesh loaders for WGP-RoundTrip staging & catalog (breaks bench staging<->catalog cycle)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.io.glb import parse_glb_chunks, read_glb_accessor
from synapse.io.obj import read_obj_raw


def _load_obj_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = read_obj_raw(path)
    if len(verts) == 0 or len(faces) == 0:
        raise ContractValidationError(
            f"OBJ mesh '{path}' has empty geometry (V={len(verts)}, F={len(faces)}).",
            agent_fix_hint="Provide a non-empty triangulated or polygonal Wavefront .obj mesh.",
        )
    return verts, faces


def _load_glb_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Minimal zero-dependency binary glTF 2.0 (.glb) POSITION + INDICES mesh reader."""
    gltf_json, bin_chunk = parse_glb_chunks(path)
    accessors: list[dict[str, Any]] = gltf_json.get("accessors", [])
    views: list[dict[str, Any]] = gltf_json.get("bufferViews", [])
    meshes: list[dict[str, Any]] = gltf_json.get("meshes", [])

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    v_offset = 0
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = read_glb_accessor(bin_chunk, views, accessors[int(attrs["POSITION"])]).astype(
                np.float64
            )
            if "indices" in prim:
                idx = (
                    read_glb_accessor(bin_chunk, views, accessors[int(prim["indices"])])
                    .astype(np.int64)
                    .reshape(-1, 3)
                )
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

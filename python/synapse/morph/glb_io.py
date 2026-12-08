# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Binary glTF 2.0 (``.glb``) I/O and real 3D mesh geometry utilities for RFC 0124 OmniMorph."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "GlbMeshData",
    "compute_mesh_bounds",
    "compute_vertex_normals",
    "extract_mesh_axisymmetric_profile",
    "make_revolve_glass_mesh",
    "read_glb",
    "write_glb",
]

_GLB_MAGIC: int = 0x46546C67  # "glTF"
_GLB_VERSION: int = 2
_CHUNK_JSON: int = 0x4E4F534A  # "JSON"
_CHUNK_BIN: int = 0x004E4942  # "BIN\0"


@dataclass
class GlbMeshData:
    """In-memory indexed triangle mesh with optional normals, morph targets, and PBR factors."""

    positions: NDArray[np.float32]  # (V, 3)
    indices: NDArray[np.uint32]  # (F, 3)
    normals: NDArray[np.float32] | None = None
    morph_targets: dict[str, NDArray[np.float32]] = field(default_factory=dict)
    morph_target_weights: dict[str, float] = field(default_factory=dict)
    base_color_factor: tuple[float, float, float, float] = (0.82, 0.84, 0.88, 1.0)
    metallic_factor: float = 0.0
    roughness_factor: float = 0.35

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.indices.shape[0])


def compute_vertex_normals(
    positions: NDArray[np.float32],
    indices: NDArray[np.uint32],
) -> NDArray[np.float32]:
    """Compute smooth area-weighted per-vertex normals ``(V, 3)``."""
    pos = np.asarray(positions, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64)
    normals = np.zeros_like(pos, dtype=np.float64)
    if idx.size == 0 or pos.size == 0:
        return normals.astype(np.float32)
    p0 = pos[idx[:, 0]]
    p1 = pos[idx[:, 1]]
    p2 = pos[idx[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    np.add.at(normals, idx[:, 0], fn)
    np.add.at(normals, idx[:, 1], fn)
    np.add.at(normals, idx[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(lens > 1e-10, normals / np.maximum(lens, 1e-10), np.array([0.0, 1.0, 0.0]))
    return normals.astype(np.float32)


def compute_mesh_bounds(
    positions: NDArray[np.float32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(aabb_min, aabb_max)`` as shape ``(3,)`` float64 arrays."""
    pos = np.asarray(positions, dtype=np.float64)
    if pos.size == 0:
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    return pos.min(axis=0), pos.max(axis=0)


def _read_accessor(
    bin_data: bytes,
    buffer_views: list[dict[str, Any]],
    accessor: dict[str, Any],
) -> NDArray[Any]:
    bv = buffer_views[int(accessor.get("bufferView", 0))]
    offset = int(bv.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    count = int(accessor["count"])
    comp_type = int(accessor["componentType"])
    acc_type = str(accessor["type"])
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc_type]
    dtype_map: dict[int, Any] = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    dt = np.dtype(dtype_map[comp_type]).newbyteorder("<")
    elem_bytes = dt.itemsize * ncomp
    stride = int(bv.get("byteStride") or elem_bytes)
    if stride == elem_bytes:
        arr = np.frombuffer(bin_data, dtype=dt, count=count * ncomp, offset=offset).copy()
        return arr.reshape((count, ncomp)) if ncomp > 1 else arr
    out = np.empty((count, ncomp), dtype=dt)
    for i in range(count):
        out[i] = np.frombuffer(bin_data, dtype=dt, count=ncomp, offset=offset + i * stride)
    return out if ncomp > 1 else out.reshape((count,))


def read_glb(path: str | Path) -> GlbMeshData:
    """Read a binary glTF 2.0 (``.glb``) mesh file into :class:`GlbMeshData`."""
    raw = Path(path).read_bytes()
    if len(raw) < 20:
        raise ValueError(f"GLB file too small: {path}")
    magic, version, _length = struct.unpack_from("<III", raw, 0)
    if magic != _GLB_MAGIC or version != _GLB_VERSION:
        raise ValueError(f"Invalid GLB header in {path}: magic=0x{magic:x}, version={version}")

    json_obj: dict[str, Any] | None = None
    bin_data: bytes = b""
    off = 12
    while off + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, off)
        body = raw[off + 8 : off + 8 + chunk_len]
        if chunk_type == _CHUNK_JSON:
            json_obj = json.loads(body.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN:
            bin_data = body
        off += 8 + chunk_len

    if json_obj is None:
        raise ValueError(f"GLB missing JSON chunk: {path}")

    meshes = json_obj.get("meshes") or []
    if not meshes:
        raise ValueError(f"GLB contains no meshes: {path}")
    accessors = json_obj.get("accessors") or []
    buffer_views = json_obj.get("bufferViews") or []

    all_pos: list[NDArray[np.float32]] = []
    all_idx: list[NDArray[np.uint32]] = []
    all_norm: list[NDArray[np.float32]] = []
    morph_targets: dict[str, NDArray[np.float32]] = {}
    vert_offset = 0

    for mesh_idx, mesh in enumerate(meshes):
        extras = mesh.get("extras") or {}
        t_names = list(extras.get("targetNames") or [])
        for prim_idx, prim in enumerate(mesh.get("primitives") or []):
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor(bin_data, buffer_views, accessors[int(attrs["POSITION"])]).astype(
                np.float32
            )
            if "indices" in prim:
                idx_raw = _read_accessor(
                    bin_data, buffer_views, accessors[int(prim["indices"])]
                ).astype(np.uint32)
            else:
                idx_raw = np.arange(pos.shape[0], dtype=np.uint32)
            tri_count = idx_raw.size // 3
            idx = idx_raw[: tri_count * 3].reshape((tri_count, 3)) + np.uint32(vert_offset)
            all_pos.append(pos)
            all_idx.append(idx)

            if "NORMAL" in attrs:
                nrm = _read_accessor(
                    bin_data, buffer_views, accessors[int(attrs["NORMAL"])]
                ).astype(np.float32)
                all_norm.append(nrm)

            if mesh_idx == 0 and prim_idx == 0:
                for ti, tdict in enumerate(prim.get("targets") or []):
                    if "POSITION" in tdict:
                        t_name = str(t_names[ti]) if ti < len(t_names) else f"target_{ti}"
                        morph_targets[t_name] = _read_accessor(
                            bin_data, buffer_views, accessors[int(tdict["POSITION"])]
                        ).astype(np.float32)

            vert_offset += int(pos.shape[0])

    if not all_pos:
        raise ValueError(f"GLB contains no POSITION primitives: {path}")

    positions = np.concatenate(all_pos, axis=0)
    indices = np.concatenate(all_idx, axis=0)
    normals = (
        np.concatenate(all_norm, axis=0)
        if len(all_norm) == len(all_pos)
        else compute_vertex_normals(positions, indices)
    )

    base_color = (0.82, 0.84, 0.88, 1.0)
    metallic = 0.0
    roughness = 0.35
    materials = json_obj.get("materials") or []
    if materials:
        pbr = materials[0].get("pbrMetallicRoughness") or {}
        bcf = pbr.get("baseColorFactor")
        if isinstance(bcf, list) and len(bcf) == 4:
            base_color = (float(bcf[0]), float(bcf[1]), float(bcf[2]), float(bcf[3]))
        metallic = float(pbr.get("metallicFactor", metallic))
        roughness = float(pbr.get("roughnessFactor", roughness))

    return GlbMeshData(
        positions=positions,
        indices=indices,
        normals=normals,
        morph_targets=morph_targets,
        base_color_factor=base_color,
        metallic_factor=metallic,
        roughness_factor=roughness,
    )


def write_glb(path: str | Path, mesh: GlbMeshData) -> Path:
    """Write :class:`GlbMeshData` as a valid binary glTF 2.0 (``.glb``) file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pos = np.ascontiguousarray(mesh.positions, dtype="<f4")
    idx = np.ascontiguousarray(mesh.indices.reshape(-1), dtype="<u4")
    nrm = (
        np.ascontiguousarray(mesh.normals, dtype="<f4")
        if mesh.normals is not None and mesh.normals.shape == pos.shape
        else np.ascontiguousarray(compute_vertex_normals(pos, mesh.indices), dtype="<f4")
    )

    bin_chunks: list[bytes] = []
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    byte_off = 0

    def _append_view(raw_bytes: bytes, target: int | None = None) -> int:
        nonlocal byte_off
        pad = (4 - (len(raw_bytes) % 4)) % 4
        bv_idx = len(buffer_views)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": byte_off, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        bin_chunks.append(raw_bytes + (b"\x00" * pad))
        byte_off += len(raw_bytes) + pad
        return bv_idx

    pos_bv = _append_view(pos.tobytes(), 34962)
    pmin = pos.min(axis=0).tolist() if pos.size else [0.0, 0.0, 0.0]
    pmax = pos.max(axis=0).tolist() if pos.size else [0.0, 0.0, 0.0]
    accessors.append(
        {
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": int(pos.shape[0]),
            "type": "VEC3",
            "min": [float(x) for x in pmin],
            "max": [float(x) for x in pmax],
        }
    )

    idx_bv = _append_view(idx.tobytes(), 34963)
    accessors.append(
        {
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": int(idx.size),
            "type": "SCALAR",
        }
    )

    nrm_bv = _append_view(nrm.tobytes(), 34962)
    accessors.append(
        {
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": int(nrm.shape[0]),
            "type": "VEC3",
        }
    )

    target_defs: list[dict[str, int]] = []
    target_names: list[str] = []
    for t_name, t_delta in mesh.morph_targets.items():
        td = np.ascontiguousarray(t_delta, dtype="<f4")
        if td.shape != pos.shape:
            continue
        td_bv = _append_view(td.tobytes(), 34962)
        acc_i = len(accessors)
        accessors.append(
            {
                "bufferView": td_bv,
                "componentType": 5126,
                "count": int(td.shape[0]),
                "type": "VEC3",
                "min": [float(x) for x in td.min(axis=0).tolist()],
                "max": [float(x) for x in td.max(axis=0).tolist()],
            }
        )
        target_defs.append({"POSITION": acc_i})
        target_names.append(t_name)

    prim: dict[str, Any] = {
        "attributes": {"POSITION": 0, "NORMAL": 2},
        "indices": 1,
        "material": 0,
    }
    if target_defs:
        prim["targets"] = target_defs

    mesh_obj: dict[str, Any] = {"name": "omnimorph_mesh", "primitives": [prim]}
    if target_names:
        mesh_obj["weights"] = [0.0] * len(target_names)
        mesh_obj["extras"] = {"targetNames": target_names}

    bin_bytes = b"".join(bin_chunks)
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "synapse.morph.glb_io"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [mesh_obj],
        "materials": [
            {
                "name": "pbr_material",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [float(c) for c in mesh.base_color_factor],
                    "metallicFactor": float(mesh.metallic_factor),
                    "roughnessFactor": float(mesh.roughness_factor),
                },
            }
        ],
        "buffers": [{"byteLength": len(bin_bytes)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_raw = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_raw) % 4)) % 4
    json_bytes = json_raw + (b" " * json_pad)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<III", _GLB_MAGIC, _GLB_VERSION, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), _CHUNK_JSON)
    b_hdr = struct.pack("<II", len(bin_bytes), _CHUNK_BIN)
    out_path.write_bytes(header + j_hdr + json_bytes + b_hdr + bin_bytes)
    return out_path


def extract_mesh_axisymmetric_profile(
    positions: NDArray[np.float32],
    *,
    num_samples: int = 64,
    axis: str = "y",
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Extract normalized 1D outer radial profile ``(y_norm, r_over_h, height_m)`` from a 3D mesh."""
    pos = np.asarray(positions, dtype=np.float64)
    ax_idx = {"x": 0, "y": 1, "z": 2}[axis]
    t0, t1 = [i for i in range(3) if i != ax_idx]
    h_vals = pos[:, ax_idx]
    h_min = float(h_vals.min())
    h_max = float(h_vals.max())
    height = max(h_max - h_min, 1e-6)
    y_norm_v = (h_vals - h_min) / height

    cx = 0.5 * float(pos[:, t0].min() + pos[:, t0].max())
    cz = 0.5 * float(pos[:, t1].min() + pos[:, t1].max())
    radii_norm = np.hypot(pos[:, t0] - cx, pos[:, t1] - cz) / height

    y_grid = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    r_grid = np.zeros(num_samples, dtype=np.float64)
    half_bin = 1.0 / max(num_samples - 1, 1)
    for i, yc in enumerate(y_grid):
        sel = np.abs(y_norm_v - yc) <= half_bin * 1.15
        if np.any(sel):
            r_grid[i] = float(np.max(radii_norm[sel]))
        else:
            nearest = int(np.argmin(np.abs(y_norm_v - yc)))
            r_grid[i] = float(radii_norm[nearest])
    return y_grid, r_grid, height


def make_revolve_glass_mesh(
    profile_y_norm: NDArray[np.float64],
    profile_r_over_h: NDArray[np.float64],
    *,
    height_m: float = 0.22,
    wall_thickness_mm: float = 2.0,
    radial_segments: int = 40,
    bowl_start_y_norm: float = 0.46,
) -> GlbMeshData:
    """Build a watertight dual-wall axisymmetric glass mesh from a 1D profile ``(y_norm, r/H)``."""
    y_arr = np.asarray(profile_y_norm, dtype=np.float64)
    r_arr = np.asarray(profile_r_over_h, dtype=np.float64) * float(height_m)
    wall_m = float(wall_thickness_mm) * 0.001

    # Construct closed 2D meridian loop (outer wall bottom->top, rim lip, inner cavity top->bowl floor)
    meridian: list[tuple[float, float]] = [(0.0, 0.0)]
    for y, r in zip(y_arr, r_arr, strict=True):
        meridian.append((max(float(r), 0.0015), float(y) * height_m))
    # Rim inner lip -> bowl cavity bottom
    rim_r = max(float(r_arr[-1]) - wall_m, 0.002)
    meridian.append((rim_r, float(y_arr[-1]) * height_m))
    bowl_indices = [
        i for i in range(len(y_arr) - 1, -1, -1) if float(y_arr[i]) >= bowl_start_y_norm
    ]
    for i in bowl_indices:
        r_in = max(float(r_arr[i]) - wall_m, 0.0015)
        meridian.append((r_in, float(y_arr[i]) * height_m))
    meridian.append((0.0, float(bowl_start_y_norm) * height_m))

    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    ring_indices: list[list[int]] = []

    for r_val, y_val in meridian:
        if r_val <= 1e-5:
            idx = len(verts)
            verts.append((0.0, y_val, 0.0))
            ring_indices.append([idx])
        else:
            ring: list[int] = []
            for s in range(radial_segments):
                ang = (2.0 * math.pi * s) / radial_segments
                ring.append(len(verts))
                verts.append((r_val * math.cos(ang), y_val, r_val * math.sin(ang)))
            ring_indices.append(ring)

    for k in range(len(ring_indices) - 1):
        r0 = ring_indices[k]
        r1 = ring_indices[k + 1]
        if len(r0) == 1 and len(r1) == radial_segments:
            c = r0[0]
            for s in range(radial_segments):
                sn = (s + 1) % radial_segments
                tris.append((c, r1[sn], r1[s]))
        elif len(r0) == radial_segments and len(r1) == 1:
            c = r1[0]
            for s in range(radial_segments):
                sn = (s + 1) % radial_segments
                tris.append((r0[s], r0[sn], c))
        elif len(r0) == radial_segments and len(r1) == radial_segments:
            for s in range(radial_segments):
                sn = (s + 1) % radial_segments
                tris.append((r0[s], r0[sn], r1[sn]))
                tris.append((r0[s], r1[sn], r1[s]))

    pos_arr = np.asarray(verts, dtype=np.float32)
    idx_arr = np.asarray(tris, dtype=np.uint32)
    return GlbMeshData(
        positions=pos_arr,
        indices=idx_arr,
        normals=compute_vertex_normals(pos_arr, idx_arr),
        base_color_factor=(0.86, 0.91, 0.94, 1.0),
        metallic_factor=0.0,
        roughness_factor=0.06,
    )

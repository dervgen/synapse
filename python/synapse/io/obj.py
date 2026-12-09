# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Canonical Wavefront ``.obj`` mesh parsing & export helpers (Tier-1 SSOT)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from synapse.errors import AssetNotFoundError, ContractValidationError

__all__ = [
    "parse_obj_text",
    "read_obj_groups",
    "read_obj_raw",
    "write_obj_raw",
]


def parse_obj_text(
    obj_text: str,
    *,
    source_label: str = "<obj>",
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Parse Wavefront ``.obj`` text into raw ``(V, 3) float64`` and triangulated ``(F, 3) int64``."""
    raw_verts: list[list[float]] = []
    raw_faces: list[list[int]] = []
    for line in obj_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        key = parts[0]
        if key == "v" and len(parts) >= 4:
            raw_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif key == "f" and len(parts) >= 4:
            poly: list[int] = []
            for token in parts[1:]:
                vi_raw = int(token.split("/")[0])
                if vi_raw == 0:
                    raise ContractValidationError(
                        f"OBJ file '{source_label}' contains invalid 0 vertex index.",
                        agent_fix_hint="OBJ vertex indices must be 1-based or negative relative.",
                    )
                idx = vi_raw - 1 if vi_raw > 0 else len(raw_verts) + vi_raw
                if idx < 0 or idx >= len(raw_verts):
                    raise ContractValidationError(
                        f"OBJ file '{source_label}' has out-of-range vertex index {vi_raw}.",
                        agent_fix_hint="Verify face indices in the OBJ file.",
                    )
                poly.append(idx)
            for k in range(1, len(poly) - 1):
                raw_faces.append([poly[0], poly[k], poly[k + 1]])
    verts = (
        np.asarray(raw_verts, dtype=np.float64) if raw_verts else np.zeros((0, 3), dtype=np.float64)
    )
    faces = np.asarray(raw_faces, dtype=np.int64) if raw_faces else np.zeros((0, 3), dtype=np.int64)
    return verts, faces


def read_obj_raw(path: str | Path) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Read a Wavefront ``.obj`` file preserving raw vertices and fan-triangulated faces."""
    src = Path(path)
    if not src.is_file():
        raise AssetNotFoundError(
            f"OBJ file not found: {src}",
            agent_fix_hint="Provide an existing Wavefront .obj mesh path.",
        )
    return parse_obj_text(src.read_text(encoding="utf-8"), source_label=str(src))


def read_obj_groups(
    path: str | Path,
) -> tuple[NDArray[np.float64], NDArray[np.int64], dict[str, list[list[int]]]]:
    """Read a multi-group ``.obj`` returning ``(vertices, all_faces, group_name -> faces)``."""
    src = Path(path)
    if not src.is_file():
        raise AssetNotFoundError(
            f"OBJ file not found: {src}",
            agent_fix_hint="Provide an existing Wavefront .obj mesh path.",
        )
    raw_verts: list[list[float]] = []
    all_faces: list[list[int]] = []
    groups: dict[str, list[list[int]]] = {}
    current_group = "default"
    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            key = parts[0]
            if key in ("g", "o") and len(parts) >= 2:
                current_group = parts[1]
            elif key == "v" and len(parts) >= 4:
                raw_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif key == "f" and len(parts) >= 4:
                poly: list[int] = []
                for token in parts[1:]:
                    vi_raw = int(token.split("/")[0])
                    if vi_raw == 0:
                        raise ContractValidationError(
                            f"OBJ file '{src}' contains invalid 0 vertex index."
                        )
                    idx = vi_raw - 1 if vi_raw > 0 else len(raw_verts) + vi_raw
                    if idx < 0 or idx >= len(raw_verts):
                        raise ContractValidationError(
                            f"OBJ file '{src}' has out-of-range vertex index {vi_raw}."
                        )
                    poly.append(idx)
                bucket = groups.setdefault(current_group, [])
                for k in range(1, len(poly) - 1):
                    tri = [poly[0], poly[k], poly[k + 1]]
                    all_faces.append(tri)
                    bucket.append(tri)
    verts = (
        np.asarray(raw_verts, dtype=np.float64) if raw_verts else np.zeros((0, 3), dtype=np.float64)
    )
    faces = np.asarray(all_faces, dtype=np.int64) if all_faces else np.zeros((0, 3), dtype=np.int64)
    return verts, faces, groups


def write_obj_raw(
    path: str | Path,
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    *,
    normals: NDArray[np.floating] | None = None,
    uvs: NDArray[np.floating] | None = None,
    header_comment: str = "# Exported by synapse.io.obj",
) -> Path:
    """Write a Wavefront ``.obj`` mesh file with optional per-vertex UVs and normals."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    has_uv = uvs is not None and len(uvs) == len(v)
    has_vn = normals is not None and len(normals) == len(v)

    lines: list[str] = [header_comment]
    for vx, vy, vz in v:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    if has_uv and uvs is not None:
        for u, w in np.asarray(uvs, dtype=np.float64):
            lines.append(f"vt {u:.6f} {w:.6f}")
    if has_vn and normals is not None:
        for nx, ny, nz in np.asarray(normals, dtype=np.float64):
            lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
    for tri in f:
        i0, i1, i2 = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
        if has_uv and has_vn:
            lines.append(f"f {i0}/{i0}/{i0} {i1}/{i1}/{i1} {i2}/{i2}/{i2}")
        elif has_uv:
            lines.append(f"f {i0}/{i0} {i1}/{i1} {i2}/{i2}")
        elif has_vn:
            lines.append(f"f {i0}//{i0} {i1}//{i1} {i2}//{i2}")
        else:
            lines.append(f"f {i0} {i1} {i2}")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest

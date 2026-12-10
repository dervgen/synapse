# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Leaf watertight depth-to-mesh lifting helper (breaks dispatch_3d <-> dispatch_native <-> base_3d cycle)."""

from __future__ import annotations

import numpy as np

from dervgen_serving._studio.security import validate_finite_mesh


def depth_map_to_watertight_mesh(
    depth_2d: np.ndarray,
    *,
    grid_res: int = 32,
    depth_scale: float = 0.45,
    base_thickness: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift a 2D depth map to a closed, watertight 3D relief solid using vectorized NumPy."""
    arr = np.asarray(depth_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"depth_2d must be 2D with shape >= (2, 2), got {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)

    n = max(4, int(grid_res))
    ys = np.linspace(0, arr.shape[0] - 1, n).astype(np.int64)
    xs = np.linspace(0, arr.shape[1] - 1, n).astype(np.int64)
    sampled = arr[np.ix_(ys, xs)]
    d_min = float(np.min(sampled))
    d_max = float(np.max(sampled))
    denom = max(d_max - d_min, 1e-6)
    z_norm = (sampled - d_min) / denom

    u = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    v = np.linspace(0.5, -0.5, n, dtype=np.float32)
    xx, yy = np.meshgrid(u, v)
    zz_front = (z_norm * depth_scale + base_thickness * 0.5).astype(np.float32)
    zz_back = np.full_like(zz_front, -base_thickness * 0.5, dtype=np.float32)

    front_verts = np.stack([xx, yy, zz_front], axis=-1).reshape(-1, 3)
    back_verts = np.stack([xx, yy, zz_back], axis=-1).reshape(-1, 3)
    vertices = np.concatenate([front_verts, back_verts], axis=0).astype(np.float32)

    idx = np.arange(n * n, dtype=np.int32).reshape(n, n)
    offset = np.int32(n * n)

    f00 = idx[:-1, :-1].reshape(-1)
    f01 = idx[:-1, 1:].reshape(-1)
    f10 = idx[1:, :-1].reshape(-1)
    f11 = idx[1:, 1:].reshape(-1)
    front_tris = np.concatenate(
        [np.stack([f00, f10, f11], axis=-1), np.stack([f00, f11, f01], axis=-1)],
        axis=0,
    )

    b00, b01, b10, b11 = f00 + offset, f01 + offset, f10 + offset, f11 + offset
    back_tris = np.concatenate(
        [np.stack([b00, b11, b10], axis=-1), np.stack([b00, b01, b11], axis=-1)],
        axis=0,
    )

    def _stitch_edge(edge_front: np.ndarray) -> np.ndarray:
        a = edge_front[:-1]
        b = edge_front[1:]
        a_back = a + offset
        b_back = b + offset
        return np.concatenate(
            [np.stack([a, b, b_back], axis=-1), np.stack([a, b_back, a_back], axis=-1)],
            axis=0,
        )

    top_edge = idx[0, :]
    right_edge = idx[:, -1]
    bottom_edge = idx[-1, ::-1]
    left_edge = idx[::-1, 0]
    skirt_tris = np.concatenate(
        [
            _stitch_edge(top_edge),
            _stitch_edge(right_edge),
            _stitch_edge(bottom_edge),
            _stitch_edge(left_edge),
        ],
        axis=0,
    )

    faces = np.concatenate([front_tris, back_tris, skirt_tris], axis=0).astype(np.int32)
    validate_finite_mesh(vertices, faces)
    return vertices, faces


__all__ = ["depth_map_to_watertight_mesh"]

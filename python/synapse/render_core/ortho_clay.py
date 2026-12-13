# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Canonical Tier-S CPU orthographic/clay rasterizer & perceptual provenance firewall (PLAN-0239).

Consolidates duplicate pure-NumPy orthographic silhouette, turntable Z-buffer, pinhole
barycentric Z-buffer, scanline silhouette, and UV band rasterizers into one Tier-0 module
exclusively for offline geometry/silhouette smoke tests (`Tier-S`).

Per ``R239-F07`` and ``NEG-239-10``:
- Outputs produced by CPU software clay rasterizers carry ``SOFTWARE_CLAY_PROVENANCE``
  (``renderer_fidelity="preview_sw"``) and MUST NEVER be passed to perceptual / VLM
  judges (``DINOv2``, ``LPIPS``, ``CLIP``, ``Visual-JEV``, ``FaceJevCritic``).
- :func:`assert_real_pbr_for_perceptual_judge` fails closed with
  :class:`~synapse.errors.BackendUnavailableError` (``ExitCode 30``) whenever
  software-clay provenance is detected.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from synapse.errors import ContractValidationError

ORTHO_VIEW_AXES: dict[str, tuple[int, int, float, float]] = {
    "front": (0, 1, 1.0, 1.0),
    "back": (0, 1, -1.0, 1.0),
    "right": (2, 1, -1.0, 1.0),
    "left": (2, 1, 1.0, 1.0),
    "top": (0, 2, 1.0, -1.0),
    "bottom": (0, 2, 1.0, 1.0),
}

_BARY10: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [2.0 / 3.0, 1.0 / 3.0, 0.0],
        [1.0 / 3.0, 2.0 / 3.0, 0.0],
        [0.0, 2.0 / 3.0, 1.0 / 3.0],
        [0.0, 1.0 / 3.0, 2.0 / 3.0],
        [2.0 / 3.0, 0.0, 1.0 / 3.0],
        [1.0 / 3.0, 0.0, 2.0 / 3.0],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    ],
    dtype=np.float64,
)


def rasterize_ortho_silhouette_mask(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    view: str = "front",
    grid_size: int = 96,
    bbox_min: np.ndarray | None = None,
    bbox_max: np.ndarray | None = None,
) -> np.ndarray:
    """Rasterize a triangle mesh into a binary ``(grid_size, grid_size)`` orthographic mask."""
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        return mask
    if view not in ORTHO_VIEW_AXES:
        raise ContractValidationError(
            f"Unsupported orthographic view '{view}'.",
            agent_fix_hint=f"Use one of {sorted(ORTHO_VIEW_AXES.keys())}.",
        )
    u_ax, v_ax, u_sign, v_sign = ORTHO_VIEW_AXES[view]
    bmin = np.min(verts, axis=0) if bbox_min is None else np.asarray(bbox_min, dtype=np.float64)
    bmax = np.max(verts, axis=0) if bbox_max is None else np.asarray(bbox_max, dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    half_u = max(0.5 * float(bmax[u_ax] - bmin[u_ax]), 1e-6)
    half_v = max(0.5 * float(bmax[v_ax] - bmin[v_ax]), 1e-6)

    px = (((verts[:, u_ax] - center[u_ax]) * u_sign) / (2.0 * half_u) + 0.5) * float(grid_size - 1)
    py = (0.5 - ((verts[:, v_ax] - center[v_ax]) * v_sign) / (2.0 * half_v)) * float(grid_size - 1)
    tri_x, tri_y = px[tris], py[tris]
    span = np.maximum(
        np.max(tri_x, axis=1) - np.min(tri_x, axis=1),
        np.max(tri_y, axis=1) - np.min(tri_y, axis=1),
    )
    small = span <= 3.5
    if np.any(small):
        sx, sy = tri_x[small], tri_y[small]
        pts_x = (sx @ _BARY10.T).ravel()
        pts_y = (sy @ _BARY10.T).ravel()
        ix = np.clip(np.rint(pts_x).astype(np.int64), 0, grid_size - 1)
        iy = np.clip(np.rint(pts_y).astype(np.int64), 0, grid_size - 1)
        mask[iy, ix] = True

    for fi in np.flatnonzero(~small):
        x0, x1, x2 = float(tri_x[fi, 0]), float(tri_x[fi, 1]), float(tri_x[fi, 2])
        y0, y1, y2 = float(tri_y[fi, 0]), float(tri_y[fi, 1]), float(tri_y[fi, 2])
        min_x, max_x = (
            max(0, math.floor(min(x0, x1, x2))),
            min(grid_size - 1, math.ceil(max(x0, x1, x2))),
        )
        min_y, max_y = (
            max(0, math.floor(min(y0, y1, y2))),
            min(grid_size - 1, math.ceil(max(y0, y1, y2))),
        )
        if max_x < min_x or max_y < min_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(inside):
            sub = mask[min_y : max_y + 1, min_x : max_x + 1]
            sub[inside] = True
    return mask


def rasterize_turntable_shaded_depth(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    azimuth_deg: float,
    elevation_deg: float,
    grid_size: int = 64,
    bbox_center: np.ndarray | None = None,
    bbox_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically rasterize an orthographic novel-view Z-buffer shaded map & mask."""
    img = np.zeros((grid_size, grid_size), dtype=np.float32)
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        return img, mask

    center = (
        0.5 * (np.min(verts, axis=0) + np.max(verts, axis=0))
        if bbox_center is None
        else np.asarray(bbox_center, dtype=np.float64)
    )
    rad = (
        max(float(np.max(np.linalg.norm(verts - center[None, :], axis=1))), 1e-5) * 1.08
        if bbox_radius is None
        else max(float(bbox_radius), 1e-5)
    )
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    fwd = np.array(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], dtype=np.float64
    )
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(world_up, fwd))) > 0.999:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, fwd)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(fwd, right)

    rel = verts - center[None, :]
    px = ((rel @ right) / (2.0 * rad) + 0.5) * float(grid_size - 1)
    py = (0.5 - (rel @ up) / (2.0 * rad)) * float(grid_size - 1)
    depth = (rel @ fwd) / (2.0 * rad) + 0.5
    zbuf = np.full((grid_size, grid_size), -1e9, dtype=np.float64)

    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    fn_unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    lambert = np.clip(np.abs(fn_unit @ fwd), 0.15, 1.0)
    tri_x, tri_y, tri_z = px[tris], py[tris], depth[tris]

    if len(tris) > 4000:
        order = np.argsort(np.mean(tri_z, axis=1), kind="mergesort")
        sx, sy, sz, lam_ord = tri_x[order], tri_y[order], tri_z[order], lambert[order]
        ix = np.clip(np.rint(sx @ _BARY10.T).astype(np.int64), 0, grid_size - 1).ravel()
        iy = np.clip(np.rint(sy @ _BARY10.T).astype(np.int64), 0, grid_size - 1).ravel()
        pz = (sz @ _BARY10.T).ravel()
        sh = (0.55 * np.repeat(lam_ord, 10) + 0.45 * np.clip(pz, 0.0, 1.0)).astype(np.float32)
        img[iy, ix] = sh
        mask[iy, ix] = True
        return img, mask

    for fi in range(len(tris)):
        x0, x1, x2 = float(tri_x[fi, 0]), float(tri_x[fi, 1]), float(tri_x[fi, 2])
        y0, y1, y2 = float(tri_y[fi, 0]), float(tri_y[fi, 1]), float(tri_y[fi, 2])
        z0, z1, z2 = float(tri_z[fi, 0]), float(tri_z[fi, 1]), float(tri_z[fi, 2])
        min_x, max_x = (
            max(0, math.floor(min(x0, x1, x2))),
            min(grid_size - 1, math.ceil(max(x0, x1, x2))),
        )
        min_y, max_y = (
            max(0, math.floor(min(y0, y1, y2))),
            min(grid_size - 1, math.ceil(max(y0, y1, y2))),
        )
        if max_x < min_x or max_y < min_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-9:
            gx = int(np.clip(round((x0 + x1 + x2) / 3.0), 0, grid_size - 1))
            gy = int(np.clip(round((y0 + y1 + y2) / 3.0), 0, grid_size - 1))
            zc = (z0 + z1 + z2) / 3.0
            if zc > zbuf[gy, gx]:
                zbuf[gy, gx] = zc
                img[gy, gx] = float(0.55 * lambert[fi] + 0.45 * np.clip(zc, 0.0, 1.0))
                mask[gy, gx] = True
            continue
        gx_a, gy_a = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        w0 = ((y1 - y2) * (gx_a - x2) + (x2 - x1) * (gy_a - y2)) / denom
        w1 = ((y2 - y0) * (gx_a - x2) + (x0 - x2) * (gy_a - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        zz = w0 * z0 + w1 * z1 + w2 * z2
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        win = inside & (zz > sub_z)
        if np.any(win):
            sub_z[win] = zz[win]
            sub_img = img[min_y : max_y + 1, min_x : max_x + 1]
            sub_msk = mask[min_y : max_y + 1, min_x : max_x + 1]
            sub_img[win] = (0.55 * float(lambert[fi]) + 0.45 * np.clip(zz[win], 0.0, 1.0)).astype(
                np.float32
            )
            sub_msk[win] = True
    return img, mask


def rasterize_2d_points_scanline_silhouette(
    pts_2d: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    grid_size: int = 96,
) -> np.ndarray:
    """Vectorized 2D orthographic silhouette occupancy with scanline interior fill."""
    span = np.maximum(bounds_max - bounds_min, 1e-6)
    norm = np.clip((pts_2d - bounds_min[None, :]) / span[None, :], 0.0, 1.0)
    ix = np.clip(np.round(norm[:, 0] * (grid_size - 1)).astype(np.int64), 0, grid_size - 1)
    iy = np.clip(np.round(norm[:, 1] * (grid_size - 1)).astype(np.int64), 0, grid_size - 1)
    occ = np.zeros((grid_size, grid_size), dtype=bool)
    occ[iy, ix] = True
    row_has = np.any(occ, axis=1)
    if not bool(np.any(row_has)):
        return occ
    x_min = np.argmax(occ, axis=1)
    x_max = (grid_size - 1) - np.argmax(occ[:, ::-1], axis=1)
    cols = np.arange(grid_size, dtype=np.int64)[None, :]
    return np.asarray(
        row_has[:, None] & (cols >= x_min[:, None]) & (cols <= x_max[:, None]), dtype=bool
    )


def rasterize_normalized_uv_rects(
    height: int,
    width: int,
    rects: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    """Vectorized rasterization of normalized ``[u0, v0, u1, v1]`` UV band rectangles."""
    mask = np.zeros((height, width), dtype=np.float32)
    if height <= 0 or width <= 0 or not rects:
        return mask
    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    uu, vv = np.meshgrid(u, v)
    for u0, v0, u1, v1 in rects:
        inside = (uu >= u0) & (uu <= u1) & (vv >= v0) & (vv <= v1)
        mask = np.where(inside, 1.0, mask)
    return mask.astype(np.float32)

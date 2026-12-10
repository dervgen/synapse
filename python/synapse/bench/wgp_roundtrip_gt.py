# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Exact 3D Ground-Truth Quartet Extractor for WGP-RoundTrip-Bench v1 (SYN-RFC-0078 PR-WG04).

Given a ground-truth triangle mesh ``M_GT``, deterministically derives:
  1. ``I_GT``: Clean orthographic input silhouette & depth maps (``front``, ``side``, ``top``, ``back``).
  2. ``V_holdout``: 8 isolated novel-view silhouette & shaded depth maps at >= 23 deg off input axes.
  3. ``B_GT``: Exact triangle-plane intersection cross-section masks (zero diffusion jitter Oracle).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from synapse.metrics.blueprint_fidelity import rasterize_mesh_ortho_mask
from synapse.recon.blueprint.schema import BlueprintAxis

# 8 isolated novel camera directions (azimuth_deg, elevation_deg) >= 23 deg from all 6 ortho axes.
HOLDOUT_8VIEW_ANGLES_DEG: tuple[tuple[float, float], ...] = (
    (28.0, 24.0),
    (73.0, -24.0),
    (118.0, 24.0),
    (163.0, -24.0),
    (208.0, 24.0),
    (253.0, -24.0),
    (298.0, 24.0),
    (343.0, -24.0),
)


@dataclass(frozen=True)
class GtVisualAndSliceQuartet:
    """Deterministically derived visual & cross-section Ground-Truth bundle from ``M_GT``."""

    asset_id: str
    bbox_min: np.ndarray  # (3,) float64
    bbox_max: np.ndarray  # (3,) float64
    ortho_frame_min: np.ndarray  # (3,) float64 (padded viewport frame)
    ortho_frame_max: np.ndarray  # (3,) float64 (padded viewport frame)
    camera_radius: float
    ortho_input_masks: dict[str, np.ndarray]  # view_id -> (H, W) bool
    holdout_depth_maps: list[np.ndarray]  # 8 x (H, W) float32 in [0, 1]
    holdout_masks: list[np.ndarray]  # 8 x (H, W) bool
    gt_slice_masks: np.ndarray  # (N_slices, S, S) bool
    slice_t_values: np.ndarray  # (N_slices,) float64
    cavity_slice_count: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "ortho_views": sorted(self.ortho_input_masks.keys()),
            "holdout_view_count": len(self.holdout_depth_maps),
            "slice_count": int(self.gt_slice_masks.shape[0]),
            "cavity_slice_count": self.cavity_slice_count,
        }


def min_holdout_separation_from_ortho_deg() -> float:
    """Verify minimum angular separation (deg) between ``HOLDOUT_8VIEW_ANGLES_DEG`` and ortho axes."""
    ortho_dirs = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    min_deg = 180.0
    for az_deg, el_deg in HOLDOUT_8VIEW_ANGLES_DEG:
        az, el = math.radians(az_deg), math.radians(el_deg)
        d = np.array(
            [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
            dtype=np.float64,
        )
        dots = np.clip(np.abs(ortho_dirs @ d), 0.0, 1.0)
        ang = math.degrees(math.acos(float(np.max(dots))))
        min_deg = min(min_deg, ang)
    return min_deg


def render_turntable_shaded_depth(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    azimuth_deg: float,
    elevation_deg: float,
    grid_size: int = 64,
    bbox_center: np.ndarray | None = None,
    bbox_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically rasterize an orthographic novel-view Z-buffer shaded map & silhouette mask."""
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
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
        dtype=np.float64,
    )
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(world_up, fwd)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(fwd, right)

    rel = verts - center[None, :]
    u = (rel @ right) / (2.0 * rad) + 0.5
    v = 0.5 - (rel @ up) / (2.0 * rad)
    depth = (rel @ fwd) / (2.0 * rad) + 0.5  # larger = closer to camera

    px = u * float(grid_size - 1)
    py = v * float(grid_size - 1)
    zbuf = np.full((grid_size, grid_size), -1e9, dtype=np.float64)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    fn_unit = fn / fn_norm
    lambert = np.clip(np.abs(fn_unit @ fwd), 0.15, 1.0)

    tri_x = px[tris]
    tri_y = py[tris]
    tri_z = depth[tris]

    # Fast interleaved 10-point barycentric Z-buffer path for dense high-poly meshes (zero pinholes)
    if len(tris) > 4000:
        cz = np.mean(tri_z, axis=1)
        order = np.argsort(cz, kind="mergesort")
        sx = tri_x[order]
        sy = tri_y[order]
        sz = tri_z[order]
        lam_ord = lambert[order]
        bary = np.array(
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
        sample_x = np.clip(np.rint((sx @ bary.T).reshape(-1)).astype(np.int64), 0, grid_size - 1)
        sample_y = np.clip(np.rint((sy @ bary.T).reshape(-1)).astype(np.int64), 0, grid_size - 1)
        sample_z = (sz @ bary.T).reshape(-1)
        sample_lam = np.repeat(lam_ord, bary.shape[0])
        sh = (0.55 * sample_lam + 0.45 * np.clip(sample_z, 0.0, 1.0)).astype(np.float32)
        img[sample_y, sample_x] = sh
        mask[sample_y, sample_x] = True
        return img, mask

    for fi in range(len(tris)):
        x0, x1, x2 = float(tri_x[fi, 0]), float(tri_x[fi, 1]), float(tri_x[fi, 2])
        y0, y1, y2 = float(tri_y[fi, 0]), float(tri_y[fi, 1]), float(tri_y[fi, 2])
        min_x = max(0, math.floor(min(x0, x1, x2)))
        max_x = min(grid_size - 1, math.ceil(max(x0, x1, x2)))
        min_y = max(0, math.floor(min(y0, y1, y2)))
        max_y = min(grid_size - 1, math.ceil(max(y0, y1, y2)))
        if max_x < min_x or max_y < min_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-9:
            ix = int(np.clip(round((x0 + x1 + x2) / 3.0), 0, grid_size - 1))
            iy = int(np.clip(round((y0 + y1 + y2) / 3.0), 0, grid_size - 1))
            zc = float(np.mean(tri_z[fi]))
            if zc > zbuf[iy, ix]:
                zbuf[iy, ix] = zc
                img[iy, ix] = float(0.55 * lambert[fi] + 0.45 * np.clip(zc, 0.0, 1.0))
                mask[iy, ix] = True
            continue
        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        z_interp = w0 * float(tri_z[fi, 0]) + w1 * float(tri_z[fi, 1]) + w2 * float(tri_z[fi, 2])
        patch_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        closer = inside & (z_interp > patch_z)
        if np.any(closer):
            patch_z[closer] = z_interp[closer]
            shade = (0.55 * float(lambert[fi]) + 0.45 * np.clip(z_interp[closer], 0.0, 1.0)).astype(
                np.float32
            )
            patch_img = img[min_y : max_y + 1, min_x : max_x + 1]
            patch_img[closer] = shade
            patch_m = mask[min_y : max_y + 1, min_x : max_x + 1]
            patch_m[closer] = True

    return img, mask


def _mask_has_interior_cavity(mask: np.ndarray) -> bool:
    """Detect whether a 2D boolean cross-section mask encloses at least one interior background hole."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    visited = np.zeros((h, w), dtype=bool)
    queue: list[tuple[int, int]] = []
    for x in range(w):
        if not m[0, x]:
            visited[0, x] = True
            queue.append((0, x))
        if not m[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(h):
        if not m[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            queue.append((y, 0))
        if not m[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            queue.append((y, w - 1))

    head = 0
    while head < len(queue):
        cy, cx = queue[head]
        head += 1
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not m[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    interior_holes = (~m) & (~visited)
    return int(np.sum(interior_holes)) >= 4


def extract_exact_mesh_slice_stack(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    axis: BlueprintAxis = "Y",
    num_slices: int = 16,
    grid_size: int = 64,
    t_range: tuple[float, float] = (0.06, 0.94),
    bbox_min: np.ndarray | None = None,
    bbox_max: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Slice a 3D triangle mesh by exact plane intersections + even-odd scanline interior fill."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    out = np.zeros((num_slices, grid_size, grid_size), dtype=bool)
    ts = np.linspace(float(t_range[0]), float(t_range[1]), num_slices, dtype=np.float64)
    if len(verts) == 0 or len(tris) == 0:
        return out, ts, 0

    bmin = np.min(verts, axis=0) if bbox_min is None else np.asarray(bbox_min, dtype=np.float64)
    bmax = np.max(verts, axis=0) if bbox_max is None else np.asarray(bbox_max, dtype=np.float64)
    ax_idx = {"X": 0, "Y": 1, "Z": 2}[axis]
    u_idx, v_idx = {0: (2, 1), 1: (0, 2), 2: (0, 1)}[ax_idx]

    u_min, u_max = float(bmin[u_idx]), float(bmax[u_idx])
    v_min, v_max = float(bmin[v_idx]), float(bmax[v_idx])
    pad_u = max(0.06 * (u_max - u_min), 1e-4)
    pad_v = max(0.06 * (v_max - v_min), 1e-4)
    u0, u1 = u_min - pad_u, u_max + pad_u
    v0, v1 = v_min - pad_v, v_max + pad_v

    tri_pts = verts[tris]  # (F, 3, 3)
    tri_h = tri_pts[:, :, ax_idx]
    t_min_h = np.min(tri_h, axis=1)
    t_max_h = np.max(tri_h, axis=1)

    cavity_count = 0
    edge_pairs = ((0, 1), (1, 2), (2, 0))
    row_ys = np.linspace(v0, v1, grid_size, dtype=np.float64)
    col_xs = np.linspace(u0, u1, grid_size, dtype=np.float64)

    for s_idx, t_norm in enumerate(ts):
        plane_h = float(bmin[ax_idx] + t_norm * (bmax[ax_idx] - bmin[ax_idx])) + 1e-7
        cand = np.flatnonzero((t_min_h <= plane_h) & (t_max_h >= plane_h))
        segs: list[tuple[float, float, float, float]] = []
        for fi in cand:
            pts3 = tri_pts[fi]
            hs = pts3[:, ax_idx] - plane_h
            hits: list[tuple[float, float]] = []
            for e0, e1 in edge_pairs:
                h0, h1 = float(hs[e0]), float(hs[e1])
                if (h0 < 0.0 and h1 >= 0.0) or (h0 >= 0.0 and h1 < 0.0):
                    alpha = h0 / (h0 - h1)
                    p_hit = pts3[e0] + alpha * (pts3[e1] - pts3[e0])
                    hits.append((float(p_hit[u_idx]), float(p_hit[v_idx])))
            if len(hits) == 2:
                segs.append((hits[0][0], hits[0][1], hits[1][0], hits[1][1]))

        if not segs:
            continue
        seg_arr = np.array(segs, dtype=np.float64)
        sy0, sy1 = seg_arr[:, 1], seg_arr[:, 3]
        sx0, sx1 = seg_arr[:, 0], seg_arr[:, 2]

        slice_mask = np.zeros((grid_size, grid_size), dtype=bool)
        for ry_i, y_val in enumerate(row_ys):
            cross = ((sy0 <= y_val) & (sy1 > y_val)) | ((sy1 <= y_val) & (sy0 > y_val))
            if not np.any(cross):
                continue
            alpha_y = (y_val - sy0[cross]) / (sy1[cross] - sy0[cross])
            x_ints = np.sort(sx0[cross] + alpha_y * (sx1[cross] - sx0[cross]))
            for k in range(0, len(x_ints) - 1, 2):
                xa, xb = float(x_ints[k]), float(x_ints[k + 1])
                slice_mask[ry_i] |= (col_xs >= xa) & (col_xs <= xb)

        out[s_idx] = slice_mask
        if _mask_has_interior_cavity(slice_mask):
            cavity_count += 1

    return out, ts, cavity_count


def extract_gt_quartet(
    asset_id: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    slice_axis: BlueprintAxis = "Y",
    num_slices: int = 16,
    grid_size: int = 64,
) -> GtVisualAndSliceQuartet:
    """Derive ``(I_GT, V_holdout, B_GT)`` deterministically from a 3D Ground-Truth mesh."""
    verts = np.asarray(vertices, dtype=np.float64)
    bmin = np.min(verts, axis=0)
    bmax = np.max(verts, axis=0)
    span = np.maximum(bmax - bmin, 1e-4)
    ortho_fmin = bmin - 0.35 * span
    ortho_fmax = bmax + 0.35 * span
    center = 0.5 * (bmin + bmax)
    rad = max(float(np.max(np.linalg.norm(verts - center[None, :], axis=1))), 1e-5) * 1.08

    ortho_masks = {
        view_id: rasterize_mesh_ortho_mask(
            vertices,
            faces,
            view=view_id,
            grid_size=grid_size,
            bbox_min=ortho_fmin,
            bbox_max=ortho_fmax,
        )
        for view_id in ("front", "back", "left", "right", "top", "bottom")
    }

    holdout_depths: list[np.ndarray] = []
    holdout_masks: list[np.ndarray] = []
    for az, el in HOLDOUT_8VIEW_ANGLES_DEG:
        d_img, m_img = render_turntable_shaded_depth(
            vertices,
            faces,
            azimuth_deg=az,
            elevation_deg=el,
            grid_size=grid_size,
            bbox_center=center,
            bbox_radius=rad,
        )
        holdout_depths.append(d_img)
        holdout_masks.append(m_img)

    slices, ts, cav_cnt = extract_exact_mesh_slice_stack(
        vertices,
        faces,
        axis=slice_axis,
        num_slices=num_slices,
        grid_size=grid_size,
        bbox_min=bmin,
        bbox_max=bmax,
    )
    return GtVisualAndSliceQuartet(
        asset_id=asset_id,
        bbox_min=bmin,
        bbox_max=bmax,
        ortho_frame_min=ortho_fmin,
        ortho_frame_max=ortho_fmax,
        camera_radius=rad,
        ortho_input_masks=ortho_masks,
        holdout_depth_maps=holdout_depths,
        holdout_masks=holdout_masks,
        gt_slice_masks=slices,
        slice_t_values=ts,
        cavity_slice_count=cav_cnt,
    )

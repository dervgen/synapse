# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Multi-view / video photometric UV projection, Laplacian pyramid fusion & SR (PR-FT07).

Implements:
- Vectorized inverse UV projection with Z-Buffer self-occlusion rejection,
  grazing angle attenuation ``max(0, n.v)^alpha``, 19-class semantic parsing
  occluder masking, and highlight/shadow exposure penalties.
- Multi-band Laplacian pyramid UV seam blending (reusing ``synapse.render_core.pyramid``)
  achieving >= 40% seam gradient reduction over hard stitching (``G-FT04``).
- Multi-frame sub-pixel video UV super-resolution fusion.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from synapse.recon.face_tex.fitting import _project_points
from synapse.recon.face_tex.schemas import FaceFitState, FaceFrameFit, FaceKeyframe
from synapse.render_core.pyramid import (
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    reconstruct_laplacian_pyramid,
    separable_gaussian,
)


@dataclass(frozen=True)
class StaticUVRasterCache:
    """Precomputed static UV-space triangle barycentric lookup for fixed-topology baking.

    Avoids re-rasterizing ``24,820+`` UV triangles on every keyframe when vertex
    positions deform across views/frames while ``(faces, uvs, resolution)`` stay fixed.
    """

    resolution: int
    valid_mask: np.ndarray  # (R, R) bool
    valid_rows: np.ndarray  # (M,) int32
    valid_cols: np.ndarray  # (M,) int32
    v0_idx: np.ndarray  # (M,) int32
    v1_idx: np.ndarray  # (M,) int32
    v2_idx: np.ndarray  # (M,) int32
    w0: np.ndarray  # (M,) float32
    w1: np.ndarray  # (M,) float32
    w2: np.ndarray  # (M,) float32


@dataclass
class UVBakeResult:
    """Output of Stage 3 multi-view / video photometric UV baking."""

    raw_baked_uv: np.ndarray  # (R, R, 3) float32 linear RGB
    visibility_mask: np.ndarray  # (R, R) float32 confidence in [0, 1]
    world_normal_uv: np.ndarray  # (R, R, 3) float32 unit world normals
    uv_valid_mesh_mask: np.ndarray  # (R, R) bool texels covered by mesh triangles
    dominant_view_idx: np.ndarray  # (R, R) int32 winning frame index (-1 where invisible)
    per_frame_uvs: list[np.ndarray]
    per_frame_weights: list[np.ndarray]


def _iter_rasterized_triangle_chunks(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    area: np.ndarray,
    valid_f: np.ndarray,
    height: int,
    width: int,
    *,
    chunk_max_px: int = 524_288,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield vectorized ``(tri_idx, ry, rx, w0, w1, w2)`` batches for all inside pixels."""
    if valid_f.size == 0 or height <= 0 or width <= 0:
        return
    p0_v = p0[valid_f]
    p1_v = p1[valid_f]
    p2_v = p2[valid_f]
    inv_a_v = 1.0 / area[valid_f]

    min_x = np.clip(
        np.floor(np.minimum(np.minimum(p0_v[:, 0], p1_v[:, 0]), p2_v[:, 0])), 0, width - 1
    ).astype(np.int64)
    max_x = np.clip(
        np.ceil(np.maximum(np.maximum(p0_v[:, 0], p1_v[:, 0]), p2_v[:, 0])), 0, width - 1
    ).astype(np.int64)
    min_y = np.clip(
        np.floor(np.minimum(np.minimum(p0_v[:, 1], p1_v[:, 1]), p2_v[:, 1])), 0, height - 1
    ).astype(np.int64)
    max_y = np.clip(
        np.ceil(np.maximum(np.maximum(p0_v[:, 1], p1_v[:, 1]), p2_v[:, 1])), 0, height - 1
    ).astype(np.int64)

    bw = max_x - min_x + 1
    bh = max_y - min_y + 1
    n_px = bw * bh
    csum = np.cumsum(n_px, dtype=np.int64)
    n_total = int(valid_f.shape[0])

    pos = 0
    while pos < n_total:
        base = int(csum[pos - 1]) if pos > 0 else 0
        end = int(np.searchsorted(csum, base + chunk_max_px, side="right"))
        if end <= pos:
            end = pos + 1

        n_c = n_px[pos:end]
        total_m = int(csum[end - 1]) - base
        if total_m <= 0:
            pos = end
            continue

        bw_c = bw[pos:end]
        x0_c = min_x[pos:end]
        y0_c = min_y[pos:end]
        starts = np.empty(end - pos, dtype=np.int64)
        starts[0] = 0
        if end - pos > 1:
            starts[1:] = np.cumsum(n_c[:-1], dtype=np.int64)

        tri_local = np.repeat(np.arange(end - pos, dtype=np.int64), n_c)
        off = np.arange(total_m, dtype=np.int64) - starts[tri_local]
        bw_rep = bw_c[tri_local]
        ly = off // bw_rep
        lx = off - ly * bw_rep
        rx = x0_c[tri_local] + lx
        ry = y0_c[tri_local] + ly

        loc = pos + tri_local
        a0 = p0_v[loc, 0]
        b0 = p0_v[loc, 1]
        a1 = p1_v[loc, 0]
        b1 = p1_v[loc, 1]
        a2 = p2_v[loc, 0]
        b2 = p2_v[loc, 1]
        inv_a = inv_a_v[loc]

        xx = rx.astype(np.float64)
        yy = ry.astype(np.float64)
        w0 = ((a1 - xx) * (b2 - yy) - (b1 - yy) * (a2 - xx)) * inv_a
        w1 = ((a2 - xx) * (b0 - yy) - (b2 - yy) * (a0 - xx)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(inside):
            yield (
                valid_f[loc[inside]],
                ry[inside],
                rx[inside],
                w0[inside],
                w1[inside],
                w2[inside],
            )
        pos = end


def _rasterize_frame_zbuffer(
    vertices: np.ndarray,
    faces: np.ndarray,
    camera_k: np.ndarray,
    w2c: np.ndarray,
    height: int,
    width: int,
    *,
    near_is_larger_z: bool = False,
) -> np.ndarray:
    """Fast vectorized Z-buffer for triangle front-surface depth occlusion testing."""
    proj, z = _project_points(
        vertices.astype(np.float64),
        camera_k.astype(np.float64),
        w2c.astype(np.float64),
    )
    init_val = -np.inf if near_is_larger_z else np.inf
    zbuf = np.full((height, width), init_val, dtype=np.float64)

    f = np.asarray(faces, dtype=np.int64)
    p0, p1, p2 = proj[f[:, 0]], proj[f[:, 1]], proj[f[:, 2]]
    z0, z1, z2 = z[f[:, 0]], z[f[:, 1]], z[f[:, 2]]

    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
        p2[:, 0] - p0[:, 0]
    )
    valid_f = np.flatnonzero((np.abs(area) > 1e-4) & (z0 > 0.05) & (z1 > 0.05) & (z2 > 0.05))
    for fi_in, ry, rx, w0, w1, w2 in _iter_rasterized_triangle_chunks(
        p0, p1, p2, area, valid_f, height, width
    ):
        tri_z = w0 * z0[fi_in] + w1 * z1[fi_in] + w2 * z2[fi_in]
        if near_is_larger_z:
            np.maximum.at(zbuf, (ry, rx), tri_z)
        else:
            np.minimum.at(zbuf, (ry, rx), tri_z)
    return zbuf


def build_static_uv_raster_cache(
    faces: np.ndarray,
    uvs: np.ndarray,
    resolution: int,
) -> StaticUVRasterCache:
    """Rasterize static ``(faces, uvs)`` once into a reusable barycentric UV texel cache."""
    f = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uvs, dtype=np.float64)

    tri_id_grid = np.full((resolution, resolution), -1, dtype=np.int32)
    w0_grid = np.zeros((resolution, resolution), dtype=np.float32)
    w1_grid = np.zeros((resolution, resolution), dtype=np.float32)
    w2_grid = np.zeros((resolution, resolution), dtype=np.float32)

    px_uv = uv * float(resolution - 1)
    uv0, uv1, uv2 = px_uv[f[:, 0]], px_uv[f[:, 1]], px_uv[f[:, 2]]
    area = (uv1[:, 0] - uv0[:, 0]) * (uv2[:, 1] - uv0[:, 1]) - (uv1[:, 1] - uv0[:, 1]) * (
        uv2[:, 0] - uv0[:, 0]
    )
    valid_f = np.flatnonzero(np.abs(area) > 1e-8)
    for fi_in, ry, rx, bw0, bw1, bw2 in _iter_rasterized_triangle_chunks(
        uv0, uv1, uv2, area, valid_f, resolution, resolution
    ):
        tri_id_grid[ry, rx] = fi_in.astype(np.int32)
        w0_grid[ry, rx] = bw0.astype(np.float32)
        w1_grid[ry, rx] = bw1.astype(np.float32)
        w2_grid[ry, rx] = bw2.astype(np.float32)

    valid_mask = tri_id_grid >= 0
    rows, cols = np.nonzero(valid_mask)
    t_ids = tri_id_grid[rows, cols]
    return StaticUVRasterCache(
        resolution=resolution,
        valid_mask=valid_mask,
        valid_rows=rows.astype(np.int32),
        valid_cols=cols.astype(np.int32),
        v0_idx=f[t_ids, 0].astype(np.int32),
        v1_idx=f[t_ids, 1].astype(np.int32),
        v2_idx=f[t_ids, 2].astype(np.int32),
        w0=w0_grid[rows, cols],
        w1=w1_grid[rows, cols],
        w2=w2_grid[rows, cols],
    )


def sample_cached_uv_geometry(
    vertices: np.ndarray,
    normals: np.ndarray,
    cache: StaticUVRasterCache,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate 3D positions & unit world normals onto UV grid via ``StaticUVRasterCache``."""
    res = cache.resolution
    v = np.asarray(vertices, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)

    pos_uv = np.zeros((res, res, 3), dtype=np.float64)
    nrm_uv = np.zeros((res, res, 3), dtype=np.float64)
    if cache.valid_rows.size > 0:
        bw0 = cache.w0.astype(np.float64)[:, None]
        bw1 = cache.w1.astype(np.float64)[:, None]
        bw2 = cache.w2.astype(np.float64)[:, None]
        pos_m = bw0 * v[cache.v0_idx] + bw1 * v[cache.v1_idx] + bw2 * v[cache.v2_idx]
        nrm_m = bw0 * n[cache.v0_idx] + bw1 * n[cache.v1_idx] + bw2 * n[cache.v2_idx]
        pos_uv[cache.valid_rows, cache.valid_cols] = pos_m
        nrm_uv[cache.valid_rows, cache.valid_cols] = nrm_m

    norms = np.linalg.norm(nrm_uv, axis=-1, keepdims=True)
    nrm_uv = np.where(norms > 1e-8, nrm_uv / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 1.0]))
    return pos_uv, nrm_uv, cache.valid_mask.copy()


def rasterize_uv_geometry(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize 3D positions & world normals into the ``(R, R)`` UV grid."""
    v = np.asarray(vertices, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uvs, dtype=np.float64)

    pos_uv = np.zeros((resolution, resolution, 3), dtype=np.float64)
    nrm_uv = np.zeros((resolution, resolution, 3), dtype=np.float64)
    valid = np.zeros((resolution, resolution), dtype=np.bool_)

    px_uv = uv * float(resolution - 1)
    uv0, uv1, uv2 = px_uv[f[:, 0]], px_uv[f[:, 1]], px_uv[f[:, 2]]
    min_x = np.clip(
        np.floor(np.minimum(np.minimum(uv0[:, 0], uv1[:, 0]), uv2[:, 0])), 0, resolution - 1
    ).astype(np.int64)
    max_x = np.clip(
        np.ceil(np.maximum(np.maximum(uv0[:, 0], uv1[:, 0]), uv2[:, 0])), 0, resolution - 1
    ).astype(np.int64)
    min_y = np.clip(
        np.floor(np.minimum(np.minimum(uv0[:, 1], uv1[:, 1]), uv2[:, 1])), 0, resolution - 1
    ).astype(np.int64)
    max_y = np.clip(
        np.ceil(np.maximum(np.maximum(uv0[:, 1], uv1[:, 1]), uv2[:, 1])), 0, resolution - 1
    ).astype(np.int64)
    area = (uv1[:, 0] - uv0[:, 0]) * (uv2[:, 1] - uv0[:, 1]) - (uv1[:, 1] - uv0[:, 1]) * (
        uv2[:, 0] - uv0[:, 0]
    )

    for fi in np.flatnonzero(np.abs(area) > 1e-8):
        x0, x1 = int(min_x[fi]), int(max_x[fi])
        y0, y1 = int(min_y[fi]), int(max_y[fi])
        if x1 < x0 or y1 < y0:
            continue
        gx = np.arange(x0, x1 + 1, dtype=np.float64)
        gy = np.arange(y0, y1 + 1, dtype=np.float64)
        xx, yy = np.meshgrid(gx, gy)
        inv_a = 1.0 / area[fi]
        a0, b0 = uv0[fi, 0], uv0[fi, 1]
        a1, b1 = uv1[fi, 0], uv1[fi, 1]
        a2, b2 = uv2[fi, 0], uv2[fi, 1]
        w0 = ((a1 - xx) * (b2 - yy) - (b1 - yy) * (a2 - xx)) * inv_a
        w1 = ((a2 - xx) * (b0 - yy) - (b2 - yy) * (a0 - xx)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        iy, ix = np.nonzero(inside)
        ry, rx = y0 + iy, x0 + ix
        bw0, bw1, bw2 = w0[iy, ix][:, None], w1[iy, ix][:, None], w2[iy, ix][:, None]
        i0, i1, i2 = f[fi, 0], f[fi, 1], f[fi, 2]
        pos_uv[ry, rx] = bw0 * v[i0] + bw1 * v[i1] + bw2 * v[i2]
        nrm_uv[ry, rx] = bw0 * n[i0] + bw1 * n[i1] + bw2 * n[i2]
        valid[ry, rx] = True

    norms = np.linalg.norm(nrm_uv, axis=-1, keepdims=True)
    nrm_uv = np.where(norms > 1e-8, nrm_uv / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 1.0]))
    return pos_uv, nrm_uv, valid


def _bilinear_sample_image(img: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Vectorized bilinear sample of ``(H, W)`` or ``(H, W, C)`` at pixel coordinates ``(px, py)``."""
    arr = np.asarray(img, dtype=np.float64)
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[..., None]
    h, w, c = arr.shape
    fx = np.clip(px, 0.0, float(w - 1))
    fy = np.clip(py, 0.0, float(h - 1))
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]
    val = (
        arr[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + arr[y0, x1] * wx * (1.0 - wy)
        + arr[y1, x0] * (1.0 - wx) * wy
        + arr[y1, x1] * wx * wy
    )
    if is_2d:
        return np.asarray(val[..., 0], dtype=np.float64)
    return np.asarray(val.reshape(*px.shape, c), dtype=np.float64)


def project_frame_to_uv(
    keyframe: FaceKeyframe,
    frame_fit: FaceFrameFit,
    faces: np.ndarray,
    uvs: np.ndarray,
    *,
    resolution: int = 256,
    grazing_exponent: float = 2.5,
    z_occlusion_tol_m: float = 0.012,
    uv_cache: StaticUVRasterCache | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project one posed frame into canonical UV with 4-factor visibility weighting.

    Returns ``(uv_rgb (R,R,3), weight (R,R), world_nrm (R,R,3), valid_mesh (R,R))``.
    """
    if uv_cache is not None and uv_cache.resolution == resolution:
        pos_uv, nrm_uv, valid_mesh = sample_cached_uv_geometry(
            frame_fit.posed_vertices,
            frame_fit.vertex_normals,
            uv_cache,
        )
    else:
        pos_uv, nrm_uv, valid_mesh = rasterize_uv_geometry(
            frame_fit.posed_vertices,
            frame_fit.vertex_normals,
            faces,
            uvs,
            resolution,
        )
    h, w = keyframe.image_linear.shape[:2]
    cam_k = frame_fit.camera_k.astype(np.float64)
    w2c = frame_fit.extrinsics_w2c.astype(np.float64)

    # Determine camera facing convention: in OpenCV w2c, front of head (+Z_world) has smaller Z_cam
    # and cam_nrm_z < 0; in fitting.py identity w2c, front of head has larger Z_cam and cam_nrm_z > 0.
    v_nrm = frame_fit.vertex_normals.astype(np.float64)
    _, vz = _project_points(frame_fit.posed_vertices.astype(np.float64), cam_k, w2c)
    front_v = v_nrm[:, 2] > 0.5
    back_v = v_nrm[:, 2] < -0.5
    near_is_larger_z = bool(
        np.any(front_v)
        and np.any(back_v)
        and float(np.mean(vz[front_v])) > float(np.mean(vz[back_v]))
    )

    # 1. Z-Buffer self-occlusion test
    zbuf = _rasterize_frame_zbuffer(
        frame_fit.posed_vertices,
        faces,
        cam_k,
        w2c,
        h,
        w,
        near_is_larger_z=near_is_larger_z,
    )

    pts_flat = pos_uv.reshape(-1, 3)
    proj_flat, z_flat = _project_points(pts_flat, cam_k, w2c)
    px = proj_flat[:, 0].reshape(resolution, resolution)
    py = proj_flat[:, 1].reshape(resolution, resolution)
    depth = z_flat.reshape(resolution, resolution)

    in_img = (
        (px >= 1.0) & (px <= float(w - 2)) & (py >= 1.0) & (py <= float(h - 2)) & (depth > 0.05)
    )
    ix = np.clip(np.round(px).astype(np.int64), 0, w - 1)
    iy = np.clip(np.round(py).astype(np.int64), 0, h - 1)
    front_z = zbuf[iy, ix]
    if near_is_larger_z:
        vis_z = (depth >= (front_z - z_occlusion_tol_m)) & np.isfinite(front_z)
    else:
        vis_z = (depth <= (front_z + z_occlusion_tol_m)) & np.isfinite(front_z)

    # 2. Grazing angle attenuation max(0, n_cam . view_dir)^alpha
    cam_nrm = nrm_uv.reshape(-1, 3) @ w2c[:3, :3].T
    cam_nrm = cam_nrm.reshape(resolution, resolution, 3)
    facing_sign = 1.0 if near_is_larger_z else -1.0
    ndotv = np.clip(facing_sign * cam_nrm[..., 2], 0.0, 1.0)
    w_grazing = np.power(ndotv, grazing_exponent)

    # 3. Clean skin semantic parsing mask weight (zeros out glasses, hair, hands, cloth)
    skin_sample = _bilinear_sample_image(keyframe.clean_skin_mask, px, py)
    w_parse = np.clip(skin_sample, 0.0, 1.0)

    # 4. Sample RGB & exposure/highlight clipping penalty + frame sharpness factor
    uv_rgb = _bilinear_sample_image(keyframe.image_linear, px, py)
    lum = 0.2126 * uv_rgb[..., 0] + 0.7152 * uv_rgb[..., 1] + 0.0722 * uv_rgb[..., 2]
    sat = (np.max(uv_rgb, axis=-1) - np.min(uv_rgb, axis=-1)) / np.maximum(
        np.max(uv_rgb, axis=-1), 1e-6
    )
    # Penalize specular blown-out hotspots and crushed black shadows (skin-tone safe floor)
    w_exposure = np.where((lum > 0.92) & (sat < 0.16), 0.05, 1.0)
    w_exposure = np.where(lum < 0.008, 0.10, w_exposure)

    sharp_scale = float(np.clip(0.5 + 25.0 * keyframe.sharpness_score, 0.5, 2.0))
    total_w = np.where(
        valid_mesh & in_img & vis_z, w_grazing * w_parse * w_exposure * sharp_scale, 0.0
    )
    # Normalize per-frame weight into [0, 1] confidence scale
    w_max = max(float(np.max(total_w)), 1e-6)
    norm_w = np.clip(total_w / max(w_max, 1.0), 0.0, 1.0)

    uv_rgb = np.where((norm_w > 1e-4)[..., None], uv_rgb, 0.0)
    return (
        np.asarray(uv_rgb, dtype=np.float32),
        np.asarray(norm_w, dtype=np.float32),
        np.asarray(nrm_uv, dtype=np.float32),
        valid_mesh,
    )


def hard_stitch_multiview_uv(
    per_frame_uvs: list[np.ndarray],
    per_frame_weights: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Winner-take-all hard UV stitching (baseline for ablation vs Laplacian pyramid fusion)."""
    uv_stack = np.stack([np.asarray(u, dtype=np.float32) for u in per_frame_uvs], axis=0)
    w_stack = np.stack([np.asarray(w, dtype=np.float32) for w in per_frame_weights], axis=0)
    best_idx = np.argmax(w_stack, axis=0)
    max_w = np.max(w_stack, axis=0)

    r, c = best_idx.shape
    rr, cc = np.meshgrid(np.arange(r), np.arange(c), indexing="ij")
    stitched = uv_stack[best_idx, rr, cc]
    stitched = np.where((max_w > 1e-4)[..., None], stitched, 0.0)
    dom = np.where(max_w > 1e-4, best_idx, -1).astype(np.int32)
    return np.asarray(stitched, dtype=np.float32), np.asarray(max_w, dtype=np.float32), dom


def fuse_multiview_uv_laplacian(
    per_frame_uvs: list[np.ndarray],
    per_frame_weights: list[np.ndarray],
    *,
    n_levels: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seam-free multi-band Laplacian pyramid UV fusion across views (G-FT04).

    Low-frequency bands blend smoothly across views via normalized Gaussian weight
    pyramids (eliminating exposure/WB seams), while high-frequency bands preserve
    crisp pore/skin detail weighted toward the highest-confidence near-frontal views.
    """
    n_views = len(per_frame_uvs)
    if n_views == 0:
        raise ValueError("Cannot fuse 0 UV projections.")
    if n_views == 1:
        w = np.clip(np.asarray(per_frame_weights[0], dtype=np.float32), 0.0, 1.0)
        dom = np.where(w > 1e-4, 0, -1).astype(np.int32)
        return np.asarray(per_frame_uvs[0], dtype=np.float32), w, dom

    res = per_frame_uvs[0].shape[0]
    levels = min(n_levels, max(1, int(np.floor(np.log2(max(res, 8)))) - 2))

    # First compute smooth weighted-average base to fill invisible pixels inside each view
    # so zero-valued holes never bleed dark halos across Laplacian pyramid levels!
    w_stack = np.stack([np.asarray(w, dtype=np.float64) for w in per_frame_weights], axis=0)
    uv_stack = np.stack([np.asarray(u, dtype=np.float64) for u in per_frame_uvs], axis=0)
    w_sum = np.sum(w_stack, axis=0)
    valid_any = w_sum > 1e-5
    base_avg = np.where(
        valid_any[..., None],
        np.sum(uv_stack * w_stack[..., None], axis=0) / np.maximum(w_sum[..., None], 1e-6),
        0.0,
    )

    # Sharpness-boosted weights for high-frequency detail selection vs smooth weights for low-frequency
    norm_w = w_stack / np.maximum(w_sum[None, ...], 1e-6)
    filled_uvs = [
        np.where((w_stack[i] > 1e-4)[..., None], uv_stack[i], base_avg).astype(np.float32)
        for i in range(n_views)
    ]

    # Build Laplacian pyramids for each view & Gaussian pyramids for each view's normalized weight
    lap_pyrs = [build_laplacian_pyramid(img, levels) for img in filled_uvs]
    w_pyrs = [build_gaussian_pyramid(norm_w[i].astype(np.float32), levels) for i in range(n_views)]

    blended_pyr: list[np.ndarray] = []
    for lvl in range(levels + 1):
        # High-frequency levels use slightly sharper (squared) weights to prevent ghosting;
        # coarse base levels use smooth linear weights to eliminate seams.
        gamma = 1.6 if lvl < levels else 1.0
        lvl_w = [np.power(np.clip(w_pyrs[i][lvl], 0.0, 1.0), gamma) for i in range(n_views)]
        lvl_w_sum = np.maximum(sum(lvl_w), 1e-6)
        lvl_acc = np.zeros_like(lap_pyrs[0][lvl], dtype=np.float64)
        for i in range(n_views):
            lvl_acc += lap_pyrs[i][lvl].astype(np.float64) * (lvl_w[i] / lvl_w_sum)[..., None]
        blended_pyr.append(lvl_acc.astype(np.float32))

    fused = np.clip(reconstruct_laplacian_pyramid(blended_pyr), 0.0, 1.0)
    fused = np.where(valid_any[..., None], fused, 0.0)
    vis_conf = np.clip(np.max(w_stack, axis=0), 0.0, 1.0)
    dom = np.where(valid_any, np.argmax(w_stack, axis=0), -1).astype(np.int32)
    return (
        np.asarray(fused, dtype=np.float32),
        np.asarray(vis_conf, dtype=np.float32),
        dom,
    )


def super_resolve_video_uv(
    fused_uv: np.ndarray,
    per_frame_uvs: list[np.ndarray],
    per_frame_weights: list[np.ndarray],
    visibility_mask: np.ndarray,
    *,
    detail_boost: float = 0.25,
) -> np.ndarray:
    """Multi-frame Huber-anchored sub-pixel UV detail enhancement for video Neutral Bank."""
    if len(per_frame_uvs) < 3:
        return np.asarray(fused_uv, dtype=np.float32)

    base = np.asarray(fused_uv, dtype=np.float64)
    # Compute weighted high-frequency residual across sharp frames with Huber clipping
    low_base = separable_gaussian(base, sigma=1.2)
    hf_accum = np.zeros_like(base, dtype=np.float64)
    w_accum = np.zeros(base.shape[:2], dtype=np.float64)
    huber_delta = 0.04

    for uv_i, w_i in zip(per_frame_uvs, per_frame_weights, strict=True):
        arr = np.asarray(uv_i, dtype=np.float64)
        w = np.asarray(w_i, dtype=np.float64)
        hf = arr - separable_gaussian(arr, sigma=1.2)
        diff = hf - (base - low_base)
        abs_d = np.abs(diff)
        huber_w = np.where(abs_d <= huber_delta, 1.0, huber_delta / np.maximum(abs_d, 1e-6))
        eff_w = (w * w)[..., None] * huber_w
        hf_accum += eff_w * hf
        w_accum += w * w

    valid = (np.asarray(visibility_mask, dtype=np.float64) > 0.2) & (w_accum > 1e-5)
    hf_consensus = np.where(valid[..., None], hf_accum / np.maximum(w_accum[..., None], 1e-6), 0.0)
    enhanced = np.where(valid[..., None], base + detail_boost * hf_consensus, base)
    return np.asarray(np.clip(enhanced, 0.0, 1.0), dtype=np.float32)


def bake_multiview_facial_uv(
    keyframes: list[FaceKeyframe],
    fit_state: FaceFitState,
    *,
    resolution: int = 256,
    grazing_exponent: float = 2.5,
    enable_video_sr: bool = False,
) -> UVBakeResult:
    """End-to-end Stage 3 multi-view/video photometric UV baking."""
    fit_by_idx = {ff.frame_index: ff for ff in fit_state.frame_fits}
    uv_cache = build_static_uv_raster_cache(fit_state.faces, fit_state.uvs, resolution)
    per_uvs: list[np.ndarray] = []
    per_ws: list[np.ndarray] = []
    world_nrm_accum = np.zeros((resolution, resolution, 3), dtype=np.float64)
    valid_mesh_union = np.zeros((resolution, resolution), dtype=np.bool_)

    for kf in keyframes:
        ff = fit_by_idx.get(kf.frame_index)
        if ff is None:
            continue
        uv_rgb, w_map, nrm_uv, valid_m = project_frame_to_uv(
            kf,
            ff,
            fit_state.faces,
            fit_state.uvs,
            resolution=resolution,
            grazing_exponent=grazing_exponent,
            uv_cache=uv_cache,
        )
        per_uvs.append(uv_rgb)
        per_ws.append(w_map)
        world_nrm_accum += nrm_uv.astype(np.float64) * np.maximum(w_map, 1e-3)[..., None]
        valid_mesh_union |= valid_m

    if not per_uvs:
        raise ValueError("No matching fitted keyframes available for UV baking.")

    fused, vis_conf, dom = fuse_multiview_uv_laplacian(per_uvs, per_ws)
    if enable_video_sr and len(per_uvs) >= 3:
        fused = super_resolve_video_uv(fused, per_uvs, per_ws, vis_conf)

    n_norms = np.linalg.norm(world_nrm_accum, axis=-1, keepdims=True)
    world_nrm = np.where(
        n_norms > 1e-6,
        world_nrm_accum / np.maximum(n_norms, 1e-6),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )

    return UVBakeResult(
        raw_baked_uv=fused,
        visibility_mask=vis_conf,
        world_normal_uv=np.asarray(world_nrm, dtype=np.float32),
        uv_valid_mesh_mask=valid_mesh_union,
        dominant_view_idx=dom,
        per_frame_uvs=per_uvs,
        per_frame_weights=per_ws,
    )

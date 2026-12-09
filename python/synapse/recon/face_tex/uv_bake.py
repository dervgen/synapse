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

import hashlib
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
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
        a0 = p0_v[loc, 0].astype(np.float32, copy=False)
        b0 = p0_v[loc, 1].astype(np.float32, copy=False)
        a1 = p1_v[loc, 0].astype(np.float32, copy=False)
        b1 = p1_v[loc, 1].astype(np.float32, copy=False)
        a2 = p2_v[loc, 0].astype(np.float32, copy=False)
        b2 = p2_v[loc, 1].astype(np.float32, copy=False)
        inv_a = inv_a_v[loc].astype(np.float32, copy=False)

        xx = rx.astype(np.float32)
        yy = ry.astype(np.float32)
        w0 = ((a1 - xx) * (b2 - yy) - (b1 - yy) * (a2 - xx)) * inv_a
        w1 = ((a2 - xx) * (b0 - yy) - (b2 - yy) * (a0 - xx)) * inv_a
        w2 = np.float32(1.0) - w0 - w1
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


_STATIC_UV_RASTER_CACHE_MAX = 4
_STATIC_UV_RASTER_CACHE: OrderedDict[
    tuple[int, tuple[int, ...], tuple[int, ...], bytes], StaticUVRasterCache
] = OrderedDict()


def clear_static_uv_raster_cache() -> None:
    """Clear in-process LRU cache of static UV rasterization tables."""
    _STATIC_UV_RASTER_CACHE.clear()


def _static_uv_cache_key(
    faces: np.ndarray, uvs: np.ndarray, resolution: int
) -> tuple[int, tuple[int, ...], tuple[int, ...], bytes]:
    f_c = np.ascontiguousarray(faces, dtype=np.int32)
    uv_c = np.ascontiguousarray(uvs, dtype=np.float32)
    h = hashlib.blake2b(digest_size=16)
    h.update(f_c.tobytes())
    h.update(uv_c.tobytes())
    return (
        int(resolution),
        tuple(int(d) for d in f_c.shape),
        tuple(int(d) for d in uv_c.shape),
        h.digest(),
    )


def build_static_uv_raster_cache(
    faces: np.ndarray,
    uvs: np.ndarray,
    resolution: int,
    *,
    use_cache: bool = True,
    use_native: bool = True,
) -> StaticUVRasterCache:
    """Rasterize static ``(faces, uvs)`` once into a reusable barycentric UV texel cache.

    Delegates to ``aether_geo.rasterize_uv_barycentric_grid`` (RFC 0127) when
    available and ``use_native=True``, with transparent pure-NumPy fallback.
    """
    cache_key: tuple[int, tuple[int, ...], tuple[int, ...], bytes] | None = None
    if use_cache:
        cache_key = _static_uv_cache_key(faces, uvs, resolution)
        cached = _STATIC_UV_RASTER_CACHE.get(cache_key)
        if cached is not None:
            _STATIC_UV_RASTER_CACHE.move_to_end(cache_key)
            return cached

    if use_native and resolution >= 8:
        geo = get_aether_geo()
        native_fn = getattr(geo, "rasterize_uv_barycentric_grid", None) if geo is not None else None
        if native_fn is not None:
            f_i32 = np.ascontiguousarray(faces, dtype=np.int32)
            uv_f32 = np.ascontiguousarray(uvs, dtype=np.float32)
            raw = native_fn(f_i32, uv_f32, int(resolution))
            valid_rows = np.asarray(raw["valid_rows"], dtype=np.int32)
            valid_cols = np.asarray(raw["valid_cols"], dtype=np.int32)
            valid_mask = np.zeros((resolution, resolution), dtype=np.bool_)
            if valid_rows.size > 0:
                valid_mask[valid_rows, valid_cols] = True
            result = StaticUVRasterCache(
                resolution=int(resolution),
                valid_mask=valid_mask,
                valid_rows=valid_rows,
                valid_cols=valid_cols,
                v0_idx=np.asarray(raw["v0"], dtype=np.int32),
                v1_idx=np.asarray(raw["v1"], dtype=np.int32),
                v2_idx=np.asarray(raw["v2"], dtype=np.int32),
                w0=np.asarray(raw["w0"], dtype=np.float32),
                w1=np.asarray(raw["w1"], dtype=np.float32),
                w2=np.asarray(raw["w2"], dtype=np.float32),
            )
            if cache_key is not None:
                _STATIC_UV_RASTER_CACHE[cache_key] = result
                while len(_STATIC_UV_RASTER_CACHE) > _STATIC_UV_RASTER_CACHE_MAX:
                    _STATIC_UV_RASTER_CACHE.popitem(last=False)
            return result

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
        w0_grid[ry, rx] = bw0.astype(np.float32, copy=False)
        w1_grid[ry, rx] = bw1.astype(np.float32, copy=False)
        w2_grid[ry, rx] = bw2.astype(np.float32, copy=False)

    valid_mask = tri_id_grid >= 0
    rows, cols = np.nonzero(valid_mask)
    t_ids = tri_id_grid[rows, cols]
    result = StaticUVRasterCache(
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
    if cache_key is not None:
        _STATIC_UV_RASTER_CACHE[cache_key] = result
        while len(_STATIC_UV_RASTER_CACHE) > _STATIC_UV_RASTER_CACHE_MAX:
            _STATIC_UV_RASTER_CACHE.popitem(last=False)
    return result


def sample_cached_uv_geometry(
    vertices: np.ndarray,
    normals: np.ndarray,
    cache: StaticUVRasterCache,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate 3D positions & unit world normals onto UV grid via ``StaticUVRasterCache``."""
    res = cache.resolution
    v = np.asarray(vertices, dtype=np.float32)
    n = np.asarray(normals, dtype=np.float32)

    pos_uv = np.zeros((res, res, 3), dtype=np.float32)
    nrm_uv = np.zeros((res, res, 3), dtype=np.float32)
    nrm_uv[..., 2] = np.float32(1.0)
    if cache.valid_rows.size > 0:
        bw0 = cache.w0[:, None]
        bw1 = cache.w1[:, None]
        bw2 = cache.w2[:, None]

        pos_m = v[cache.v0_idx]
        pos_m *= bw0
        pos_m += v[cache.v1_idx] * bw1
        pos_m += v[cache.v2_idx] * bw2

        nrm_m = n[cache.v0_idx]
        nrm_m *= bw0
        nrm_m += n[cache.v1_idx] * bw1
        nrm_m += n[cache.v2_idx] * bw2
        norms = np.linalg.norm(nrm_m, axis=-1, keepdims=True)
        valid_n = norms[..., 0] > 1e-6
        nrm_m[valid_n] /= norms[valid_n]
        if not np.all(valid_n):
            nrm_m[~valid_n] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        pos_uv[cache.valid_rows, cache.valid_cols] = pos_m
        nrm_uv[cache.valid_rows, cache.valid_cols] = nrm_m

    return pos_uv, nrm_uv, cache.valid_mask.copy()


def rasterize_uv_geometry(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize 3D positions & world normals into the ``(R, R)`` UV grid."""
    cache = build_static_uv_raster_cache(faces, uvs, resolution, use_cache=False)
    return sample_cached_uv_geometry(vertices, normals, cache)


def _bilinear_sample_image(img: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Vectorized bilinear sample of ``(H, W)`` or ``(H, W, C)`` at pixel coordinates ``(px, py)``."""
    arr = np.asarray(img, dtype=np.float32)
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[..., None]
    h, w, c = arr.shape
    fx = np.clip(np.asarray(px, dtype=np.float32), 0.0, float(w - 1))
    fy = np.clip(np.asarray(py, dtype=np.float32), 0.0, float(h - 1))
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]
    omx = np.float32(1.0) - wx
    omy = np.float32(1.0) - wy
    val = arr[y0, x0] * (omx * omy)
    val += arr[y0, x1] * (wx * omy)
    val += arr[y1, x0] * (omx * wy)
    val += arr[y1, x1] * (wx * wy)
    if is_2d:
        return np.asarray(val[..., 0], dtype=np.float32)
    return np.asarray(val.reshape(*px.shape, c), dtype=np.float32)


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

    uv_rgb_out = np.zeros((resolution, resolution, 3), dtype=np.float32)
    norm_w_out = np.zeros((resolution, resolution), dtype=np.float32)
    v_rows, v_cols = np.nonzero(valid_mesh)
    if v_rows.size == 0:
        return uv_rgb_out, norm_w_out, np.asarray(nrm_uv, dtype=np.float32), valid_mesh

    r_mat = w2c[:3, :3].astype(np.float32)
    t_vec = w2c[:3, 3].astype(np.float32)
    fx_k = np.float32(cam_k[0, 0])
    fy_k = np.float32(cam_k[1, 1])
    cx_k = np.float32(cam_k[0, 2])
    cy_k = np.float32(cam_k[1, 2])

    pts_v = pos_uv[v_rows, v_cols].astype(np.float32, copy=False)
    cam_pts = pts_v @ r_mat.T
    cam_pts += t_vec[None, :]
    depth = cam_pts[:, 2]
    safe_z = np.maximum(depth, np.float32(1e-4))
    px = fx_k * (cam_pts[:, 0] / safe_z) + cx_k
    py = fy_k * (-cam_pts[:, 1] / safe_z) + cy_k

    # 2. Grazing angle attenuation max(0, n_cam . view_dir)^alpha (only Z component needed)
    nrm_v = nrm_uv[v_rows, v_cols].astype(np.float32, copy=False)
    cam_nrm_z = nrm_v @ r_mat[2]
    facing_sign = np.float32(1.0 if near_is_larger_z else -1.0)
    ndotv = np.clip(facing_sign * cam_nrm_z, np.float32(0.0), np.float32(1.0))

    in_img = (
        (px >= 1.0)
        & (px <= float(w - 2))
        & (py >= 1.0)
        & (py <= float(h - 2))
        & (depth > 0.05)
        & (ndotv > 1e-4)
    )
    if not np.any(in_img):
        return uv_rgb_out, norm_w_out, np.asarray(nrm_uv, dtype=np.float32), valid_mesh

    sel_idx = np.flatnonzero(in_img)
    px_s = px[sel_idx]
    py_s = py[sel_idx]
    depth_s = depth[sel_idx]
    ix = np.clip(np.rint(px_s).astype(np.int32), 0, w - 1)
    iy = np.clip(np.rint(py_s).astype(np.int32), 0, h - 1)
    front_z = zbuf[iy, ix].astype(np.float32, copy=False)
    if near_is_larger_z:
        vis_z = (depth_s >= (front_z - np.float32(z_occlusion_tol_m))) & np.isfinite(front_z)
    else:
        vis_z = (depth_s <= (front_z + np.float32(z_occlusion_tol_m))) & np.isfinite(front_z)
    if not np.any(vis_z):
        return uv_rgb_out, norm_w_out, np.asarray(nrm_uv, dtype=np.float32), valid_mesh

    vis_idx = sel_idx[vis_z]
    px_f = px[vis_idx]
    py_f = py[vis_idx]
    w_grazing = np.power(ndotv[vis_idx], np.float32(grazing_exponent))

    # 3. Clean skin semantic parsing mask weight (zeros out glasses, hair, hands, cloth)
    w_parse = np.clip(_bilinear_sample_image(keyframe.clean_skin_mask, px_f, py_f), 0.0, 1.0)

    # 4. Sample RGB & exposure/highlight clipping penalty + frame sharpness factor
    rgb_f = _bilinear_sample_image(keyframe.image_linear, px_f, py_f)
    lum = (
        np.float32(0.2126) * rgb_f[:, 0]
        + np.float32(0.7152) * rgb_f[:, 1]
        + np.float32(0.0722) * rgb_f[:, 2]
    )
    rgb_max = np.max(rgb_f, axis=-1)
    sat = (rgb_max - np.min(rgb_f, axis=-1)) / np.maximum(rgb_max, np.float32(1e-6))
    # Penalize specular blown-out hotspots and crushed black shadows (skin-tone safe floor)
    w_exposure = np.where((lum > 0.92) & (sat < 0.16), np.float32(0.05), np.float32(1.0))
    w_exposure = np.where(lum < 0.008, np.float32(0.10), w_exposure)

    sharp_scale = np.float32(np.clip(0.5 + 25.0 * keyframe.sharpness_score, 0.5, 2.0))
    total_w = w_grazing * w_parse * w_exposure * sharp_scale
    w_max = max(float(np.max(total_w)), 1e-6)
    norm_w = np.clip(total_w / np.float32(max(w_max, 1.0)), np.float32(0.0), np.float32(1.0))

    keep = norm_w > np.float32(1e-4)
    if np.any(keep):
        final_rows = v_rows[vis_idx[keep]]
        final_cols = v_cols[vis_idx[keep]]
        uv_rgb_out[final_rows, final_cols] = rgb_f[keep]
        norm_w_out[final_rows, final_cols] = norm_w[keep]

    return (
        uv_rgb_out,
        norm_w_out,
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
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seam-free multi-band Laplacian pyramid UV fusion across views (G-FT04).

    Low-frequency bands blend smoothly across views via normalized Gaussian weight
    pyramids (eliminating exposure/WB seams), while high-frequency bands preserve
    crisp pore/skin detail weighted toward the highest-confidence near-frontal views.
    Delegates to ``aether_geo.laplacian_pyramid_fuse_rgb32f`` (RFC 0127) when
    available and ``use_native=True``, with transparent pure-NumPy fallback.
    """
    n_views = len(per_frame_uvs)
    if n_views == 0:
        raise ValueError("Cannot fuse 0 UV projections.")
    if n_views == 1:
        w = np.clip(np.asarray(per_frame_weights[0], dtype=np.float32), 0.0, 1.0)
        dom = np.where(w > 1e-4, 0, -1).astype(np.int32)
        return np.asarray(per_frame_uvs[0], dtype=np.float32), w, dom

    res_h, res_w = per_frame_uvs[0].shape[:2]
    levels = min(n_levels, max(1, int(np.floor(np.log2(max(res_h, 8)))) - 2))

    if use_native and res_h == res_w and 8 <= res_h <= 4096:
        geo = get_aether_geo()
        native_fn = getattr(geo, "laplacian_pyramid_fuse_rgb32f", None) if geo is not None else None
        if native_fn is not None:
            uv_stack = np.ascontiguousarray(
                np.stack([np.asarray(u, dtype=np.float32) for u in per_frame_uvs], axis=0),
                dtype=np.float32,
            )
            w_stack = np.ascontiguousarray(
                np.stack([np.asarray(w, dtype=np.float32) for w in per_frame_weights], axis=0),
                dtype=np.float32,
            )
            raw = native_fn(uv_stack, w_stack, int(levels))
            return (
                np.asarray(raw["fused_rgb"], dtype=np.float32),
                np.asarray(raw["vis_conf"], dtype=np.float32),
                np.asarray(raw["dominant_view"], dtype=np.int32),
            )

    # First compute smooth weighted-average base to fill invisible pixels inside each view
    # so zero-valued holes never bleed dark halos across Laplacian pyramid levels!
    w_stack = np.stack([np.asarray(w, dtype=np.float32) for w in per_frame_weights], axis=0)
    uv_stack = np.stack([np.asarray(u, dtype=np.float32) for u in per_frame_uvs], axis=0)
    w_sum = np.sum(w_stack, axis=0)
    valid_any = w_sum > np.float32(1e-5)
    base_avg = np.zeros_like(uv_stack[0], dtype=np.float32)
    for i in range(n_views):
        base_avg += uv_stack[i] * w_stack[i][..., None]
    base_avg /= np.maximum(w_sum[..., None], np.float32(1e-6))
    base_avg[~valid_any] = np.float32(0.0)

    # Sharpness-boosted weights for high-frequency detail selection vs smooth weights for low-frequency
    norm_w = w_stack / np.maximum(w_sum[None, ...], np.float32(1e-6))
    filled_uvs = [
        np.where((w_stack[i] > np.float32(1e-4))[..., None], uv_stack[i], base_avg)
        for i in range(n_views)
    ]

    # Build Laplacian pyramids for each view & Gaussian pyramids for each view's normalized weight
    lap_pyrs = [build_laplacian_pyramid(img, levels) for img in filled_uvs]
    w_pyrs = [build_gaussian_pyramid(norm_w[i], levels) for i in range(n_views)]

    blended_pyr: list[np.ndarray] = []
    for lvl in range(levels + 1):
        # High-frequency levels use slightly sharper (squared) weights to prevent ghosting;
        # coarse base levels use smooth linear weights to eliminate seams.
        gamma = np.float32(1.6 if lvl < levels else 1.0)
        lvl_w = [
            np.power(np.clip(w_pyrs[i][lvl], np.float32(0.0), np.float32(1.0)), gamma)
            for i in range(n_views)
        ]
        lvl_w_sum = np.maximum(sum(lvl_w), np.float32(1e-6))
        lvl_acc = np.zeros_like(lap_pyrs[0][lvl], dtype=np.float32)
        for i in range(n_views):
            lvl_acc += lap_pyrs[i][lvl] * (lvl_w[i] / lvl_w_sum)[..., None]
        blended_pyr.append(lvl_acc)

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
    world_nrm_accum = np.zeros((resolution, resolution, 3), dtype=np.float32)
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
        world_nrm_accum += nrm_uv * np.maximum(w_map, np.float32(1e-3))[..., None]
        valid_mesh_union |= valid_m

    if not per_uvs:
        raise ValueError("No matching fitted keyframes available for UV baking.")

    fused, vis_conf, dom = fuse_multiview_uv_laplacian(per_uvs, per_ws)
    if enable_video_sr and len(per_uvs) >= 3:
        fused = super_resolve_video_uv(fused, per_uvs, per_ws, vis_conf)

    n_norms = np.linalg.norm(world_nrm_accum, axis=-1, keepdims=True)
    world_nrm = np.where(
        n_norms > np.float32(1e-6),
        world_nrm_accum / np.maximum(n_norms, np.float32(1e-6)),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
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

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Shared leaf UV barycentric grid rasterizer cache (PLAN-0239).

Leaf helper inside ``synapse.recon.face_tex`` with zero intra-package imports so
``topology``, ``auricular_fit``, and ``uv_bake`` share a single UV barycentric
rasterizer (delegating to ``aether_geo.rasterize_uv_barycentric_grid`` when present)
without introducing file-level import cycles.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo


@dataclass(frozen=True)
class StaticUVRasterCache:
    """Precomputed static UV-space triangle barycentric lookup for fixed-topology baking."""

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
    """Rasterize static ``(faces, uvs)`` once into a reusable barycentric UV texel cache."""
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

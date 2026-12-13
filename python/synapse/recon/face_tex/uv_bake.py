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

from dataclasses import dataclass

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
from synapse.recon.face_tex._uv_raster_cache import StaticUVRasterCache as StaticUVRasterCache
from synapse.recon.face_tex._uv_raster_cache import (
    _iter_rasterized_triangle_chunks as _iter_rasterized_triangle_chunks,
)
from synapse.recon.face_tex._uv_raster_cache import (
    build_static_uv_raster_cache as build_static_uv_raster_cache,
)
from synapse.recon.face_tex._uv_raster_cache import (
    clear_static_uv_raster_cache as clear_static_uv_raster_cache,
)
from synapse.recon.face_tex._uv_raster_cache import rasterize_uv_geometry as rasterize_uv_geometry
from synapse.recon.face_tex._uv_raster_cache import (
    sample_cached_uv_geometry as sample_cached_uv_geometry,
)
from synapse.recon.face_tex.fitting import _project_points
from synapse.recon.face_tex.schemas import FaceFitState, FaceFrameFit, FaceKeyframe
from synapse.render_core.pyramid import (
    build_gaussian_pyramid,
    build_laplacian_pyramid,
    reconstruct_laplacian_pyramid,
    separable_gaussian,
)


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

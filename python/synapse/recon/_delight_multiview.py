"""Multi-view UV texel-space de-lighting and seam-blending helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from synapse.recon._delight_color_ops import (
    ColorSpaceDesc,
    _delta_e_00,
    _ensure_linear,
    _project_mesh_to_view,
    _rgb_to_lab,
)
from synapse.recon._delight_sh_ops import (
    _build_chromaticity_mask,
    _normalize_normals,
    _pseudo_normal_map,
    _solve_sh_irradiance,
    evaluate_spherical_harmonics_basis,
)
from synapse.recon.types import CameraExtrinsics, DelightResult, MeshGeometry


def delight_multiview_albedo(
    frames: np.ndarray,
    cameras: list[CameraExtrinsics],
    mesh: MeshGeometry,
    shading_model: str = "sh2",
    texture_resolution: int | None = None,
    *,
    foundary_client: Any = None,
    color_space: str | ColorSpaceDesc | None = None,
) -> DelightResult:
    """Multi-view albedo de-lighting via UV texel-space inverse rendering."""
    if foundary_client is not None:
        resp = foundary_client.infer(
            "open_delight",
            inputs={
                "num_views": int(np.asarray(frames).shape[0]),
                "shading_model": shading_model,
            },
            params={"texture_resolution": texture_resolution},
        )
        outputs = getattr(resp, "outputs", {})
        if isinstance(outputs, dict) and "albedo" in outputs:
            albedo_out = np.asarray(outputs["albedo"], dtype=np.float32)
            shading_out = np.asarray(
                outputs.get("shading", np.ones_like(albedo_out)),
                dtype=np.float32,
            )
            specular_out = np.asarray(
                outputs.get("specular", np.zeros_like(albedo_out)),
                dtype=np.float32,
            )
            sh_out = np.asarray(
                outputs.get("ambient_sh", np.zeros((9, 3), dtype=np.float64)),
                dtype=np.float64,
            )
            return DelightResult(
                albedo=albedo_out,
                shading=shading_out,
                specular=specular_out,
                ambient_sh=sh_out,
                delta_e_residual=float(outputs.get("delta_e_residual", 0.0)),
            )
    is_uint8 = np.asarray(frames).dtype == np.uint8
    effective_cs: str | ColorSpaceDesc = (
        color_space
        if color_space is not None
        else (ColorSpaceDesc.srgb() if is_uint8 else ColorSpaceDesc.linear_srgb())
    )
    frames_arr = np.asarray(frames, dtype=np.float64)
    if is_uint8:
        frames_arr = frames_arr / 255.0

    frames_arr = _ensure_linear(frames_arr, color_space=effective_cs)

    n_views = frames_arr.shape[0]
    h, w = frames_arr.shape[1], frames_arr.shape[2]

    mesh_uvs = getattr(mesh, "uvs", None)
    if texture_resolution is not None and texture_resolution > 0:
        out_h = out_w = int(texture_resolution)
    else:
        out_h, out_w = h, w

    mesh_normals = getattr(mesh, "normals", None)
    if mesh_normals is None or (hasattr(mesh_normals, "__len__") and len(mesh_normals) == 0):
        from synapse.recon.geometry import compute_normals as _cn

        mesh_normals = _cn(mesh.vertices, mesh.faces)

    mesh_verts = np.asarray(mesh.vertices, dtype=np.float64)
    mesh_nrms = np.asarray(mesh_normals, dtype=np.float64)

    albedo_uv_accum = np.zeros((out_h, out_w, 3), dtype=np.float64)
    shading_uv_accum = np.zeros((out_h, out_w, 3), dtype=np.float64)
    radiance_uv_accum = np.zeros((out_h, out_w, 3), dtype=np.float64)
    weight_uv_accum = np.zeros((out_h, out_w, 1), dtype=np.float64)

    per_view_sh_coeffs = []

    for vi in range(n_views):
        frame_rgb = frames_arr[vi]
        cam = cameras[vi] if vi < len(cameras) else cameras[-1]

        proj_normal, proj_weight, proj_valid = _project_mesh_to_view(
            mesh_verts,
            mesh_nrms,
            cam,
            h,
            w,
            faces=getattr(mesh, "faces", None),
        )

        has_projection = np.sum(proj_valid) > (h * w * 0.01)
        if has_projection:
            normal_map = proj_normal
            view_weight = proj_weight
        else:
            normal_map = _pseudo_normal_map(frame_rgb)
            view_weight = np.ones((h, w, 1), dtype=np.float64)

        nrm_vec = _normalize_normals(normal_map)
        chroma_mask = _build_chromaticity_mask(frame_rgb)

        flat_nrm = nrm_vec.reshape(-1, 3)
        flat_mask = chroma_mask.reshape(-1)

        view_lum = (
            0.2126 * frame_rgb[..., 0] + 0.7152 * frame_rgb[..., 1] + 0.0722 * frame_rgb[..., 2]
        )
        flat_view_lum = view_lum.reshape(-1)
        median_view_lum = float(
            np.median(flat_view_lum[flat_mask]) if np.any(flat_mask) else np.median(flat_view_lum)
        )
        median_view_lum = max(median_view_lum, 1e-6)
        normalized_view_lum = flat_view_lum / median_view_lum

        safe_lum = np.clip(view_lum, 1e-6, None)[..., np.newaxis]
        chrominance = frame_rgb / safe_lum

        sh_lum_coeffs_view = _solve_sh_irradiance(
            flat_nrm,
            normalized_view_lum,
            flat_mask,
            max_samples=2048,
        )

        sh_coeffs_view = np.column_stack(
            [
                sh_lum_coeffs_view * median_view_lum,
                sh_lum_coeffs_view * median_view_lum,
                sh_lum_coeffs_view * median_view_lum,
            ]
        )
        per_view_sh_coeffs.append(sh_coeffs_view)

        basis_full = evaluate_spherical_harmonics_basis(flat_nrm)
        sh_shading_scalar = (basis_full @ sh_lum_coeffs_view).reshape(h, w)
        sh_shading_abs = sh_shading_scalar * median_view_lum

        eps = 0.02
        e_max = 20.0
        sh_shading_clamped = np.clip(sh_shading_abs, eps, e_max)
        view_shading = np.stack([sh_shading_clamped] * 3, axis=-1)

        albedo_lum = view_lum / sh_shading_clamped
        view_albedo = chrominance * albedo_lum[..., np.newaxis]

        w_map = view_weight[..., 0]

        if mesh_uvs is not None and len(mesh_uvs) > 0 and has_projection:
            uv_map = _rasterize_uv_map(
                mesh_verts,
                mesh_uvs,
                getattr(mesh, "faces", None),
                cam,
                h,
                w,
            )
            uv_u = uv_map[..., 0]
            uv_v = uv_map[..., 1]
            tx = np.clip((uv_u * (out_w - 1)).astype(np.intp), 0, out_w - 1)
            ty = np.clip((uv_v * (out_h - 1)).astype(np.intp), 0, out_h - 1)

            valid_pixels = proj_valid & (w_map > 0.01)
            flat_tx = tx[valid_pixels].ravel()
            flat_ty = ty[valid_pixels].ravel()
            flat_w = w_map[valid_pixels].ravel()
            flat_albedo = view_albedo[valid_pixels]
            flat_shading = view_shading[valid_pixels]
            flat_radiance = frame_rgb[valid_pixels]
            flat_uv_idx = flat_ty * out_w + flat_tx

            albedo_uv_flat = albedo_uv_accum.reshape(-1, 3)
            shading_uv_flat = shading_uv_accum.reshape(-1, 3)
            radiance_uv_flat = radiance_uv_accum.reshape(-1, 3)
            weight_uv_flat = weight_uv_accum.reshape(-1, 1)

            for c in range(3):
                np.add.at(albedo_uv_flat[:, c], flat_uv_idx, flat_w * flat_albedo[:, c])
                np.add.at(shading_uv_flat[:, c], flat_uv_idx, flat_w * flat_shading[:, c])
                np.add.at(radiance_uv_flat[:, c], flat_uv_idx, flat_w * flat_radiance[:, c])
            np.add.at(weight_uv_flat[:, 0], flat_uv_idx, flat_w)
        else:
            valid_pixels = w_map > 0.01
            if np.any(valid_pixels):
                yy, xx = np.where(valid_pixels)
                tx = np.clip((xx / max(w - 1, 1) * (out_w - 1)).astype(np.intp), 0, out_w - 1)
                ty = np.clip((yy / max(h - 1, 1) * (out_h - 1)).astype(np.intp), 0, out_h - 1)
                flat_uv_idx = ty * out_w + tx
                flat_w = w_map[valid_pixels].ravel()

                albedo_uv_flat = albedo_uv_accum.reshape(-1, 3)
                shading_uv_flat = shading_uv_accum.reshape(-1, 3)
                radiance_uv_flat = radiance_uv_accum.reshape(-1, 3)
                weight_uv_flat = weight_uv_accum.reshape(-1, 1)

                for c in range(3):
                    np.add.at(
                        albedo_uv_flat[:, c], flat_uv_idx, flat_w * view_albedo[valid_pixels][:, c]
                    )
                    np.add.at(
                        shading_uv_flat[:, c],
                        flat_uv_idx,
                        flat_w * view_shading[valid_pixels][:, c],
                    )
                    np.add.at(
                        radiance_uv_flat[:, c], flat_uv_idx, flat_w * frame_rgb[valid_pixels][:, c]
                    )
                np.add.at(weight_uv_flat[:, 0], flat_uv_idx, flat_w)

    safe_weight = np.clip(weight_uv_accum, 1e-8, None)
    avg_albedo_uv = albedo_uv_accum / safe_weight

    observed = weight_uv_accum[..., 0] > 1e-8
    if np.any(~observed) and np.any(observed):
        for _ in range(8):
            new_albedo = np.copy(avg_albedo_uv)
            new_observed = np.copy(observed)
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                shifted_obs = np.zeros_like(observed)
                if dy == -1:
                    shifted_obs[:-1] = observed[1:]
                elif dy == 1:
                    shifted_obs[1:] = observed[:-1]
                elif dx == -1:
                    shifted_obs[:, :-1] = observed[:, 1:]
                elif dx == 1:
                    shifted_obs[:, 1:] = observed[:, :-1]

                fill_mask = (~observed) & shifted_obs
                if np.any(fill_mask):
                    shifted_albedo = np.zeros_like(avg_albedo_uv)
                    if dy == -1:
                        shifted_albedo[:-1] = avg_albedo_uv[1:]
                    elif dy == 1:
                        shifted_albedo[1:] = avg_albedo_uv[:-1]
                    elif dx == -1:
                        shifted_albedo[:, :-1] = avg_albedo_uv[:, 1:]
                    elif dx == 1:
                        shifted_albedo[:, 1:] = avg_albedo_uv[:, :-1]
                    new_albedo[fill_mask] = shifted_albedo[fill_mask]
                    new_observed |= fill_mask
            avg_albedo_uv = new_albedo
            observed = new_observed

    if is_uint8:
        avg_albedo_uv = np.clip(avg_albedo_uv, 0.0, 1.0)
    else:
        avg_albedo_uv = np.clip(avg_albedo_uv, 0.0, None)
    avg_albedo_uv = avg_albedo_uv.astype(np.float32)

    avg_shading_uv = np.clip(shading_uv_accum / safe_weight, 0.0, 20.0).astype(np.float32)
    avg_radiance_uv = np.clip(radiance_uv_accum / safe_weight, 0.0, None)

    relit_uv = avg_albedo_uv.astype(np.float64) * avg_shading_uv.astype(np.float64)
    specular_uv = np.maximum(0.0, avg_radiance_uv - relit_uv).astype(np.float32)

    if per_view_sh_coeffs:
        ambient_sh = np.mean(per_view_sh_coeffs, axis=0)
    else:
        ambient_sh = np.zeros((9, 3), dtype=np.float64)

    relit_clamped = np.clip(relit_uv, 0.0, 1.0)
    observed_clamped = np.clip(avg_radiance_uv, 0.0, 1.0)
    lab_relit = _rgb_to_lab(relit_clamped, is_linear=True)
    lab_observed = _rgb_to_lab(observed_clamped, is_linear=True)
    obs_mask = weight_uv_accum[..., 0] > 1e-8
    if np.any(obs_mask):
        delta_e = float(np.mean(_delta_e_00(lab_relit[obs_mask], lab_observed[obs_mask])))
    else:
        delta_e = float(np.mean(_delta_e_00(lab_relit, lab_observed)))

    return DelightResult(
        albedo=avg_albedo_uv,
        shading=avg_shading_uv,
        specular=specular_uv,
        ambient_sh=ambient_sh,
        delta_e_residual=delta_e,
    )


def _rasterize_uv_map(
    verts: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray | None,
    camera: CameraExtrinsics,
    h: int,
    w: int,
) -> np.ndarray:
    """Rasterize mesh UV coordinates into screen space."""
    uv_map = np.zeros((h, w, 2), dtype=np.float64)
    depth_buf = np.full((h, w), np.inf, dtype=np.float64)

    if faces is None or len(faces) == 0:
        return uv_map

    T = np.asarray(camera.transform, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]

    fx = fy = float(max(h, w))
    cx, cy = w / 2.0, h / 2.0

    pts_cam = (R @ verts.T).T + t

    f_arr = np.asarray(faces, dtype=np.int64)
    uv_arr = np.asarray(uvs, dtype=np.float64)

    tri_list: list[tuple[int, int, int]] = []
    if f_arr.ndim == 2:
        if f_arr.shape[1] == 4:
            for q in f_arr:
                d02 = float(np.linalg.norm(verts[q[0]] - verts[q[2]]))
                d13 = float(np.linalg.norm(verts[q[1]] - verts[q[3]]))
                if d02 <= d13:
                    tri_list.append((int(q[0]), int(q[1]), int(q[2])))
                    tri_list.append((int(q[0]), int(q[2]), int(q[3])))
                else:
                    tri_list.append((int(q[1]), int(q[2]), int(q[3])))
                    tri_list.append((int(q[1]), int(q[3]), int(q[0])))
        elif f_arr.shape[1] >= 3:
            for tri in f_arr:
                tri_list.append((int(tri[0]), int(tri[1]), int(tri[2])))

    def _proj(p: np.ndarray) -> tuple[float, float, float]:
        z = max(float(p[2]), 0.01)
        return fx * float(p[0]) / z + cx, fy * float(p[1]) / z + cy, z

    for i0, i1, i2 in tri_list:
        p0, p1, p2 = pts_cam[i0], pts_cam[i1], pts_cam[i2]
        if p0[2] <= 0.01 and p1[2] <= 0.01 and p2[2] <= 0.01:
            continue

        sx0, sy0, z0 = _proj(p0)
        sx1, sy1, z1 = _proj(p1)
        sx2, sy2, z2 = _proj(p2)

        min_x = max(0, int(min(sx0, sx1, sx2)))
        max_x = min(w - 1, int(max(sx0, sx1, sx2)) + 1)
        min_y = max(0, int(min(sy0, sy1, sy2)))
        max_y = min(h - 1, int(max(sy0, sy1, sy2)) + 1)

        if min_x > max_x or min_y > max_y:
            continue

        area = abs((sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0))
        if area < 0.01:
            continue

        raster_area = (max_x - min_x + 1) * (max_y - min_y + 1)
        step = max(1, int(np.sqrt(raster_area / 8192)))

        denom = (sy1 - sy2) * (sx0 - sx2) + (sx2 - sx1) * (sy0 - sy2)
        if abs(denom) < 1e-8:
            continue
        inv_denom = 1.0 / denom

        uv0 = uv_arr[min(i0, len(uv_arr) - 1)] if len(uv_arr) > 0 else np.zeros(2)
        uv1 = uv_arr[min(i1, len(uv_arr) - 1)] if len(uv_arr) > 0 else np.zeros(2)
        uv2 = uv_arr[min(i2, len(uv_arr) - 1)] if len(uv_arr) > 0 else np.zeros(2)

        for py in range(min_y, max_y + 1, step):
            for px_i in range(min_x, max_x + 1, step):
                px_f, py_f = float(px_i) + 0.5, float(py) + 0.5
                lam0 = ((sy1 - sy2) * (px_f - sx2) + (sx2 - sx1) * (py_f - sy2)) * inv_denom
                lam1 = ((sy2 - sy0) * (px_f - sx2) + (sx0 - sx2) * (py_f - sy2)) * inv_denom
                lam2 = 1.0 - lam0 - lam1
                if lam0 < -0.001 or lam1 < -0.001 or lam2 < -0.001:
                    continue
                z_interp = lam0 * z0 + lam1 * z1 + lam2 * z2
                if z_interp < depth_buf[py, px_i]:
                    depth_buf[py, px_i] = z_interp
                    uv_interp = lam0 * uv0 + lam1 * uv1 + lam2 * uv2
                    uv_map[py, px_i] = uv_interp

    has_uv = np.any(uv_map != 0.0, axis=-1)
    if np.any(~has_uv) and np.any(has_uv):
        for _ in range(4):
            new_uv = np.copy(uv_map)
            new_has = np.copy(has_uv)
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                shifted_has = np.zeros_like(has_uv)
                if dy == -1:
                    shifted_has[:-1] = has_uv[1:]
                elif dy == 1:
                    shifted_has[1:] = has_uv[:-1]
                elif dx == -1:
                    shifted_has[:, :-1] = has_uv[:, 1:]
                elif dx == 1:
                    shifted_has[:, 1:] = has_uv[:, :-1]
                fill = (~has_uv) & shifted_has
                if np.any(fill):
                    shifted_uv = np.zeros_like(uv_map)
                    if dy == -1:
                        shifted_uv[:-1] = uv_map[1:]
                    elif dy == 1:
                        shifted_uv[1:] = uv_map[:-1]
                    elif dx == -1:
                        shifted_uv[:, :-1] = uv_map[:, 1:]
                    elif dx == 1:
                        shifted_uv[:, 1:] = uv_map[:, :-1]
                    new_uv[fill] = shifted_uv[fill]
                    new_has |= fill
            uv_map = new_uv
            has_uv = new_has

    return uv_map


def blend_multiview_seams(
    views: list[np.ndarray] | np.ndarray,
    masks: list[np.ndarray] | np.ndarray | None = None,
    *,
    foundary_client: Any = None,
    feather_width: int = 8,
) -> tuple[np.ndarray, float]:
    """Graph-Cut minimum-cost view seam stitching and feather blending (PR-199)."""
    arr = np.asarray(views, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] == 0:
        raise ValueError(f"Expected (N, H, W, 3) views array, got {arr.shape}")

    n_views, h, w, _ = arr.shape
    if n_views == 1:
        return arr[0].copy(), 0.0

    if foundary_client is not None:
        resp = foundary_client.infer(
            "open_delight",
            inputs={"operation": "graph_cut_seam_blend", "num_views": n_views},
            params={"feather_width": feather_width},
        )
        outputs = getattr(resp, "outputs", {})
        if isinstance(outputs, dict) and "blended" in outputs:
            blended_remote = np.asarray(outputs["blended"], dtype=np.float32)
            return blended_remote, float(outputs.get("seam_delta_e00", 0.0))

    from synapse.bridge.aether_bridge import get_aether_geo

    geo_mod = get_aether_geo()
    if geo_mod is not None and hasattr(geo_mod, "graph_cut_seam_blend"):
        native_out = geo_mod.graph_cut_seam_blend(arr, int(feather_width))
        blended_native = np.asarray(native_out[0], dtype=np.float32)
        seam_de = float(native_out[1]) if len(native_out) > 1 else 0.0
        return blended_native, seam_de

    canvas = arr[0].astype(np.float64).copy()
    seam_delta_es: list[float] = []
    half_band = max(1, feather_width // 2)

    for v_idx in range(1, n_views):
        next_view = arr[v_idx].astype(np.float64)
        mask_next = (
            np.asarray(masks[v_idx], dtype=bool)
            if masks is not None and v_idx < len(masks)
            else np.ones((h, w), dtype=bool)
        )

        energy = np.sum((canvas - next_view) ** 2, axis=-1)
        energy = np.where(mask_next, energy, 1e6)

        dp = np.empty((h, w), dtype=np.float64)
        back = np.zeros((h, w), dtype=np.int32)
        dp[0] = energy[0]
        for y in range(1, h):
            prev_row = dp[y - 1]
            for x in range(w):
                x0 = max(0, x - 1)
                x1 = min(w - 1, x + 1)
                best_offset = int(np.argmin(prev_row[x0 : x1 + 1]))
                bx = x0 + best_offset
                dp[y, x] = energy[y, x] + prev_row[bx]
                back[y, x] = bx

        seam_x = np.zeros(h, dtype=np.int32)
        seam_x[-1] = int(np.argmin(dp[-1]))
        for y in range(h - 2, -1, -1):
            seam_x[y] = back[y + 1, seam_x[y + 1]]

        xs = np.arange(w, dtype=np.float64)[np.newaxis, :]
        dist_to_seam = (xs - seam_x[:, np.newaxis]) / float(half_band)
        alpha = 0.5 * (1.0 - np.cos(np.pi * np.clip((dist_to_seam + 1.0) * 0.5, 0.0, 1.0)))
        alpha = np.where(mask_next, alpha, 0.0)

        blended_pair = (1.0 - alpha[..., np.newaxis]) * canvas + alpha[..., np.newaxis] * next_view

        seam_band = (np.abs(xs - seam_x[:, np.newaxis]) <= max(1, min(half_band, 2))) & mask_next
        if np.any(seam_band):
            ref_strip = np.where(
                alpha[..., np.newaxis] < 0.5,
                np.clip(canvas, 0.0, 1.0),
                np.clip(next_view, 0.0, 1.0),
            )
            lab_b = _rgb_to_lab(np.clip(blended_pair[seam_band], 0.0, 1.0), is_linear=True)
            lab_r = _rgb_to_lab(ref_strip[seam_band], is_linear=True)
            seam_delta_es.append(float(np.mean(_delta_e_00(lab_b, lab_r))))

        canvas = blended_pair

    mean_seam_de = float(np.mean(seam_delta_es)) if seam_delta_es else 0.0
    return np.clip(canvas, 0.0, None).astype(np.float32), mean_seam_de

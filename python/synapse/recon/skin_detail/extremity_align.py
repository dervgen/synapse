# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Dual-modality extremity UV alignment & multi-view Z-buffer fusion (SYN-RFC-0080 PR-EX02).

Supports:
- Mode A (``align_extremity_dual_pose_piecewise_tps``): Piecewise bone-guided rigid/similarity
  pre-alignment per digit/ankle segment followed by local TPS residual warp (reusing
  ``fit_tps_2d`` / ``eval_tps_2d`` / ``warp_image_tps`` from ``dual_pose_align.py``) to prevent
  cross-finger or cross-toe ghosting under large flexion angles.
- Mode B (``fuse_multiview_extremity_uv``): ``@aether//geo`` native probe with fail-closed
  ``strict_native=True`` -> ``BackendUnavailableError`` (exit code 30, ``NEG-EX07``), and
  pure vectorized NumPy Z-buffer + grazing-angle ``cos^gamma(theta)`` multi-view UV fusion.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
from synapse.errors import BackendUnavailableError
from synapse.recon.skin_detail.dual_pose_align import eval_tps_2d, fit_tps_2d, warp_image_tps
from synapse.recon.skin_detail.extremity_contracts import ExtremityDomain

_HAND_SEGMENTS: tuple[tuple[int, ...], ...] = (
    (0, 1, 5, 9, 13, 17),  # palm
    (1, 2, 3, 4),  # thumb
    (5, 6, 7, 8),  # index
    (9, 10, 11, 12),  # middle
    (13, 14, 15, 16),  # ring
    (17, 18, 19, 20),  # pinky
)

_FOOT_SEGMENTS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),  # ankle & heel
    (0, 1, 4, 6, 8),  # midfoot / dorsum
    (4, 9, 14, 19),  # hallux
    (5, 10, 15, 20),  # toe index
    (6, 11, 16, 21),  # toe middle
    (7, 12, 17, 22),  # toe ring
    (8, 13, 18, 23),  # toe pinky
)


@dataclass(frozen=True)
class PiecewiseTPSAlignmentResult:
    """Result of piecewise bone-guided rigid + TPS dual-pose registration."""

    warped_image: np.ndarray
    mapping_uv: np.ndarray
    segment_count: int
    max_landmark_error_uv: float


@dataclass(frozen=True)
class MultiViewCameraSpec:
    """Single calibrated camera view for Mode-B multi-view UV photometric fusion."""

    view_id: str
    image_rgb: np.ndarray  # (H, W, 3) float32 [0, 1] or uint8
    extrinsic_w2c: np.ndarray  # (4, 4) float64 world-to-camera matrix
    intrinsic_k: np.ndarray  # (3, 3) float64 pinhole intrinsics


@dataclass(frozen=True)
class MultiViewUVFusionResult:
    """Result of Z-buffer + grazing-angle weighted multi-view UV texture fusion."""

    fused_rgb: np.ndarray  # (H_uv, W_uv, 3) float32 [0, 1]
    coverage_mask: np.ndarray  # (H_uv, W_uv) bool
    weight_sum: np.ndarray  # (H_uv, W_uv) float32
    used_native: bool
    view_count: int


def _fit_similarity_2d(
    src_pts: np.ndarray, dst_pts: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit 2D rigid/similarity transform ``dst ≈ s * R @ (src - c_src) + c_dst``."""
    c_src = np.mean(src_pts, axis=0)
    c_dst = np.mean(dst_pts, axis=0)
    x = src_pts - c_src[None, :]
    y = dst_pts - c_dst[None, :]
    var_x = float(np.sum(x * x))
    if var_x < 1e-12:
        return np.eye(2, dtype=np.float64), 1.0, c_src, c_dst
    cov = y.T @ x
    u_mat, s_vals, vt_mat = np.linalg.svd(cov)
    det_sign = 1.0 if float(np.linalg.det(u_mat @ vt_mat)) >= 0.0 else -1.0
    d_mat = np.diag([1.0, det_sign])
    rot = u_mat @ d_mat @ vt_mat
    scale = float(np.clip(np.sum(s_vals * np.array([1.0, det_sign])) / var_x, 0.35, 2.5))
    return rot, scale, c_src, c_dst


def _apply_similarity_2d(
    pts: np.ndarray,
    rot: np.ndarray,
    scale: float,
    c_src: np.ndarray,
    c_dst: np.ndarray,
) -> np.ndarray:
    return np.asarray((scale * ((pts - c_src[None, :]) @ rot.T)) + c_dst[None, :], dtype=np.float64)


def _min_distance_to_polyline(
    grid_uv: np.ndarray,
    seg_pts: np.ndarray,
) -> np.ndarray:
    """Vectorized Euclidean distance from ``grid_uv (M, 2)`` to polyline ``seg_pts (K, 2)``."""
    if seg_pts.shape[0] == 1:
        diff = grid_uv - seg_pts[0:1, :]
        return np.asarray(np.sqrt(np.sum(diff * diff, axis=-1)), dtype=np.float64)
    min_d2 = np.full(grid_uv.shape[0], np.inf, dtype=np.float64)
    for k in range(seg_pts.shape[0] - 1):
        a = seg_pts[k]
        b = seg_pts[k + 1]
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-12:
            d2 = np.sum((grid_uv - a[None, :]) ** 2, axis=-1)
        else:
            t = np.clip(((grid_uv - a[None, :]) @ ab) / ab2, 0.0, 1.0)
            proj = a[None, :] + t[:, None] * ab[None, :]
            d2 = np.sum((grid_uv - proj) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2)
    return np.asarray(np.sqrt(np.maximum(min_d2, 0.0)), dtype=np.float64)


def _bilinear_sample(image: np.ndarray, mapped_uv: np.ndarray) -> np.ndarray:
    """Vectorized bilinear image sampling with edge clamping."""
    h, w, _ = image.shape
    sx = np.clip(mapped_uv[..., 0] * (w - 1), 0.0, float(w - 1))
    sy = np.clip(mapped_uv[..., 1] * (h - 1), 0.0, float(h - 1))
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (sx - x0)[..., None].astype(np.float32)
    fy = (sy - y0)[..., None].astype(np.float32)
    warped = (
        image[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + image[y0, x1] * fx * (1.0 - fy)
        + image[y1, x0] * (1.0 - fx) * fy
        + image[y1, x1] * fx * fy
    )
    return np.asarray(warped, dtype=np.float32)


def align_extremity_dual_pose_piecewise_tps(
    flexed_image: np.ndarray,
    neutral_landmarks_norm: np.ndarray,
    flexed_landmarks_norm: np.ndarray,
    *,
    domain: ExtremityDomain = "hand_full",
    regularization: float = 1e-3,
    blend_sigma_uv: float = 0.016,
) -> PiecewiseTPSAlignmentResult:
    """Align ``flexed_image`` into neutral UV via piecewise bone-guided rigid + TPS warp.

    Each digit/ankle chain receives an independent rigid/similarity pre-alignment plus
    local TPS residual, blended sharply via Voronoi-distance weights so flexing one
    finger/toe never ghosts or shears neighboring digits.
    """
    img = np.asarray(flexed_image, dtype=np.float32)
    if img.ndim == 2:
        img = img[..., None]
        squeeze = True
    elif img.ndim == 3:
        squeeze = False
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {img.shape}.")

    neu = np.asarray(neutral_landmarks_norm, dtype=np.float64)
    flx = np.asarray(flexed_landmarks_norm, dtype=np.float64)
    if neu.ndim != 2 or neu.shape[1] != 2 or flx.shape != neu.shape:
        raise ValueError(
            f"Expected matching (N, 2) landmark arrays, got {neu.shape} vs {flx.shape}."
        )

    h, w, c = img.shape
    if domain == "hand_full" and neu.shape[0] == 21:
        segments: tuple[tuple[int, ...], ...] = _HAND_SEGMENTS
    elif domain == "foot_ankle" and neu.shape[0] == 24:
        segments = _FOOT_SEGMENTS
    else:
        # Generic fallback delegates directly to v1 global TPS warp.
        warped_fb = warp_image_tps(img, neu, flx, regularization=regularization)
        uu, vv = np.meshgrid(
            np.linspace(0.0, 1.0, w, dtype=np.float64),
            np.linspace(0.0, 1.0, h, dtype=np.float64),
        )
        wx, wy = fit_tps_2d(neu, flx, regularization=regularization)
        lm_pred = eval_tps_2d(neu, neu, wx, wy)
        lm_err = float(np.max(np.linalg.norm(lm_pred - flx, axis=-1)))
        mapping_uv = np.stack([uu, vv], axis=-1).astype(np.float32)
        out_img = warped_fb[..., 0] if squeeze else warped_fb.reshape(h, w, c)
        return PiecewiseTPSAlignmentResult(
            warped_image=out_img,
            mapping_uv=mapping_uv,
            segment_count=1,
            max_landmark_error_uv=lm_err,
        )

    # Fit per-segment rigid/similarity pre-alignment + local TPS residual.
    seg_models: list[
        tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for seg_indices in segments:
        idx_arr = np.asarray(seg_indices, dtype=np.int64)
        src_s = neu[idx_arr]
        dst_s = flx[idx_arr]
        rot, scale, c_src, c_dst = _fit_similarity_2d(src_s, dst_s)
        pre_s = _apply_similarity_2d(src_s, rot, scale, c_src, c_dst)
        res_s = dst_s - pre_s
        wx, wy = fit_tps_2d(src_s, res_s, regularization=regularization)
        seg_models.append((src_s, rot, scale, c_src, c_dst, wx, wy))

    def _eval_piecewise(query_uv: np.ndarray) -> np.ndarray:
        m = query_uv.shape[0]
        s_cnt = len(seg_models)
        dists = np.empty((s_cnt, m), dtype=np.float64)
        preds = np.empty((s_cnt, m, 2), dtype=np.float64)
        for si, (src_s, rot, scale, c_src, c_dst, wx, wy) in enumerate(seg_models):
            dists[si] = _min_distance_to_polyline(query_uv, src_s)
            base_pred = _apply_similarity_2d(query_uv, rot, scale, c_src, c_dst)
            res_pred = eval_tps_2d(query_uv, src_s, wx, wy)
            # Attenuate local TPS residual smoothly outside the segment to avoid extrapolation blowup.
            decay = np.exp(-0.5 * (dists[si] / 0.14) ** 2)[:, None]
            preds[si] = base_pred + res_pred * decay
        d_min = np.min(dists, axis=0, keepdims=True)
        sigma = max(float(blend_sigma_uv), 1e-4)
        weights = np.exp(-0.5 * ((dists - d_min) / sigma) ** 2)
        weights /= np.maximum(np.sum(weights, axis=0, keepdims=True), 1e-12)
        return np.asarray(np.sum(weights[:, :, None] * preds, axis=0), dtype=np.float64)

    # Evaluate on 1/4-res grid for large plates and upsample bilinearly.
    step = 4 if max(h, w) >= 256 else 1
    gh = (h + step - 1) // step + 1
    gw = (w + step - 1) // step + 1
    u_c = np.linspace(0.0, 1.0, gw, dtype=np.float64)
    v_c = np.linspace(0.0, 1.0, gh, dtype=np.float64)
    uu_c, vv_c = np.meshgrid(u_c, v_c)
    mapped_c = _eval_piecewise(np.stack([uu_c.ravel(), vv_c.ravel()], axis=-1)).reshape(gh, gw, 2)

    if step > 1:
        y_idx = np.linspace(0.0, gh - 1.0, h, dtype=np.float64)
        x_idx = np.linspace(0.0, gw - 1.0, w, dtype=np.float64)
        y0 = np.floor(y_idx).astype(np.int64)
        x0 = np.floor(x_idx).astype(np.int64)
        y1 = np.minimum(y0 + 1, gh - 1)
        x1 = np.minimum(x0 + 1, gw - 1)
        wy_f = (y_idx - y0)[:, None, None]
        wx_f = (x_idx - x0)[None, :, None]
        top = mapped_c[y0][:, x0] * (1.0 - wx_f) + mapped_c[y0][:, x1] * wx_f
        bot = mapped_c[y1][:, x0] * (1.0 - wx_f) + mapped_c[y1][:, x1] * wx_f
        mapped = top * (1.0 - wy_f) + bot * wy_f
    else:
        mapped = mapped_c[:h, :w]

    warped = _bilinear_sample(img, mapped)
    lm_pred = _eval_piecewise(neu)
    lm_err = float(np.max(np.linalg.norm(lm_pred - flx, axis=-1)))

    out_img = warped[..., 0] if squeeze else warped.reshape(h, w, c)
    return PiecewiseTPSAlignmentResult(
        warped_image=out_img,
        mapping_uv=mapped.astype(np.float32),
        segment_count=len(segments),
        max_landmark_error_uv=lm_err,
    )


def _normalize_view_rgb(image: np.ndarray) -> np.ndarray:
    raw = np.asarray(image)
    is_u8 = raw.dtype == np.uint8
    arr = raw.astype(np.float32)
    if is_u8:
        arr = arr / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.shape[2] > 3:
        arr = arr[..., :3]
    return np.asarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)


def fuse_multiview_extremity_uv(
    *,
    views: Sequence[MultiViewCameraSpec],
    uv_positions_3d: np.ndarray,
    uv_normals_3d: np.ndarray,
    uv_valid_mask: np.ndarray | None = None,
    grazing_gamma: float = 2.0,
    depth_tolerance_m: float = 0.005,
    strict_native: bool = False,
) -> MultiViewUVFusionResult:
    """Fuse multi-view extremity photography into canonical UV via Z-buffer + ``cos^gamma(theta)``.

    Enforces ``NEG-EX07``: when ``strict_native=True`` and ``@aether//geo`` is unavailable,
    immediately raises ``BackendUnavailableError`` (exit code ``30``).
    """
    native_geo = get_aether_geo()
    if strict_native and native_geo is None:
        raise BackendUnavailableError(
            "NEG-EX07 violation: strict_native=True requires native aether_geo kernel "
            "for multi-view extremity UV fusion, which is not available in this environment.",
            agent_fix_hint="Run `just build-native` on ubuntu24 or pass strict_native=False.",
        )

    pos = np.asarray(uv_positions_3d, dtype=np.float64)
    nrm = np.asarray(uv_normals_3d, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[2] != 3 or nrm.shape != pos.shape:
        raise ValueError(
            f"Expected matching (H, W, 3) uv_positions_3d and uv_normals_3d, got {pos.shape} vs {nrm.shape}."
        )
    if not views:
        raise ValueError("At least one MultiViewCameraSpec is required for multi-view UV fusion.")

    h_uv, w_uv, _ = pos.shape
    valid_2d = (
        np.asarray(uv_valid_mask, dtype=bool)
        if uv_valid_mask is not None
        else np.ones((h_uv, w_uv), dtype=bool)
    )
    if valid_2d.shape != (h_uv, w_uv):
        raise ValueError(f"uv_valid_mask shape {valid_2d.shape} != ({h_uv}, {w_uv}).")

    pos_flat = pos.reshape(-1, 3)
    nrm_norms = np.linalg.norm(nrm.reshape(-1, 3), axis=-1, keepdims=True)
    nrm_flat = nrm.reshape(-1, 3) / np.maximum(nrm_norms, 1e-8)
    valid_flat = valid_2d.ravel()

    accum_rgb = np.zeros((h_uv * w_uv, 3), dtype=np.float64)
    accum_w = np.zeros(h_uv * w_uv, dtype=np.float64)
    gamma = max(float(grazing_gamma), 0.1)
    tol_m = max(float(depth_tolerance_m), 1e-5)

    for view in views:
        img = _normalize_view_rgb(view.image_rgb)
        img_h, img_w, _ = img.shape
        ext = np.asarray(view.extrinsic_w2c, dtype=np.float64)
        k_mat = np.asarray(view.intrinsic_k, dtype=np.float64)
        if ext.shape != (4, 4) or k_mat.shape != (3, 3):
            raise ValueError(
                f"View '{view.view_id}' has invalid camera matrices: ext={ext.shape}, K={k_mat.shape}."
            )
        rot = ext[:3, :3]
        trans = ext[:3, 3]
        cam_pos_w = -(rot.T @ trans)

        # Transform UV world positions to camera space.
        p_cam = (pos_flat @ rot.T) + trans[None, :]
        z_cam = p_cam[:, 2]

        # Grazing-angle cosine between world surface normal and camera ray.
        view_vec = cam_pos_w[None, :] - pos_flat
        view_dist = np.linalg.norm(view_vec, axis=-1, keepdims=True)
        view_dir = view_vec / np.maximum(view_dist, 1e-8)
        cos_theta = np.sum(nrm_flat * view_dir, axis=-1)

        proj = p_cam @ k_mat.T
        safe_z = np.where(z_cam > 1e-4, z_cam, 1.0)
        px = proj[:, 0] / safe_z
        py = proj[:, 1] / safe_z

        in_frustum = (
            valid_flat
            & (z_cam > 1e-4)
            & (cos_theta > 0.05)
            & (px >= 0.0)
            & (px <= float(img_w - 1))
            & (py >= 0.0)
            & (py <= float(img_h - 1))
        )
        vis_idx = np.flatnonzero(in_frustum)
        if vis_idx.size == 0:
            continue

        px_v = px[vis_idx]
        py_v = py[vis_idx]
        z_v = z_cam[vis_idx]
        px_i = np.clip(np.rint(px_v).astype(np.int64), 0, img_w - 1)
        py_i = np.clip(np.rint(py_v).astype(np.int64), 0, img_h - 1)

        # Vectorized Z-buffer occlusion test.
        zbuf = np.full((img_h, img_w), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (py_i, px_i), z_v)
        unoccluded = z_v <= (zbuf[py_i, px_i] + tol_m)
        if not np.any(unoccluded):
            continue

        u_idx = vis_idx[unoccluded]
        px_u = px_v[unoccluded]
        py_u = py_v[unoccluded]

        # Vectorized bilinear lookup from view image.
        x0 = np.floor(px_u).astype(np.int64)
        y0 = np.floor(py_u).astype(np.int64)
        x1 = np.minimum(x0 + 1, img_w - 1)
        y1 = np.minimum(y0 + 1, img_h - 1)
        fx = (px_u - x0)[:, None]
        fy = (py_u - y0)[:, None]
        sampled = (
            img[y0, x0] * (1.0 - fx) * (1.0 - fy)
            + img[y0, x1] * fx * (1.0 - fy)
            + img[y1, x0] * (1.0 - fx) * fy
            + img[y1, x1] * fx * fy
        )

        weights = np.power(np.clip(cos_theta[u_idx], 0.0, 1.0), gamma)
        accum_rgb[u_idx] += sampled * weights[:, None]
        accum_w[u_idx] += weights

    coverage = (accum_w > 1e-6).reshape(h_uv, w_uv)
    fused = np.zeros((h_uv * w_uv, 3), dtype=np.float32)
    covered_flat = accum_w > 1e-6
    fused[covered_flat] = (accum_rgb[covered_flat] / accum_w[covered_flat, None]).astype(np.float32)

    return MultiViewUVFusionResult(
        fused_rgb=np.clip(fused.reshape(h_uv, w_uv, 3), 0.0, 1.0),
        coverage_mask=coverage,
        weight_sum=accum_w.reshape(h_uv, w_uv).astype(np.float32),
        used_native=native_geo is not None,
        view_count=len(views),
    )

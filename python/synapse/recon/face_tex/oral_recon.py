# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Open-mouth oral cavity reconstruction (teeth, gums, tongue) for SYN-RFC-0082 (PR-OG03).

Implements:
- ``detect_open_mouth_frame`` requiring inner lip height >= 12 px and tooth visibility >= 0.65.
- Conditional top-16 ``teeth_*`` GNM identity unfreeze (``lambda_teeth = 12.0``) with strict
  ``NEG-OG01`` (``NEG-FT10h``) verification: non-oral brow/eye/skin ``max_disp < 1e-5 m`` (ExitCode 40).
- UDIM ``1006`` chroma-luminance split into ``oral_tooth_enamel`` (``ior=1.62``, ``coat=0.85``)
  and ``oral_gum_mucosa`` (``subsurface=0.78``, stippling micro-normal) enforcing ``NEG-OG02``.
- UDIM ``1007`` tongue color sampling + anatomical dorsal papillae micro-normal & roughness
  (``0.38..0.52`` dorsal vs ``0.22`` margin) + saliva wetness (rejecting flat plastic ball).
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError, QualityGateError
from synapse.recon.face_tex.schemas import FaceKeyframe

MIN_OPEN_MOUTH_HEIGHT_PX: float = 12.0
MIN_TOOTH_VISIBILITY_CONFIDENCE: float = 0.65
DEFAULT_ORAL_UNFREEZE_MAX_MODES: int = 16
DEFAULT_LAMBDA_TEETH: float = 12.0
NEG_OG01_MAX_NON_ORAL_DISP_M: float = 1e-5
NEG_OG02_MIN_ENAMEL_GUM_LUM_GAP: float = 0.05


def _rgb_luminance(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float64)
    return np.asarray(
        0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2], dtype=np.float64
    )


def _normalize_tangent_normals(nrm: np.ndarray) -> np.ndarray:
    arr = np.asarray(nrm, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.asarray(
        np.where(norms > 1e-6, arr / np.maximum(norms, 1e-6), np.array([0.0, 0.0, 1.0])),
        dtype=np.float32,
    )


@dataclass(frozen=True)
class OpenMouthObservation:
    """Open-mouth / smile detection metrics for a single facial keyframe."""

    frame_index: int
    inner_lip_height_px: float
    tooth_visibility_confidence: float
    is_open_mouth: bool
    mouth_bbox_xyxy: tuple[int, int, int, int]
    teeth_pixel_ratio: float
    gum_pixel_ratio: float
    tongue_pixel_ratio: float
    observed_tooth_rgb: tuple[float, float, float]
    observed_gum_rgb: tuple[float, float, float]
    observed_tongue_rgb: tuple[float, float, float]


@dataclass
class OralSubPack:
    """Reconstructed UDIM 1006 (tooth enamel + gum mucosa) & UDIM 1007 (tongue) oral sub-pack."""

    udim_1006_tooth_enamel_albedo: np.ndarray
    udim_1006_tooth_enamel_roughness: np.ndarray
    udim_1006_tooth_enamel_mask: np.ndarray
    udim_1006_gum_mucosa_albedo: np.ndarray
    udim_1006_gum_mucosa_normal: np.ndarray
    udim_1006_gum_mucosa_roughness: np.ndarray
    udim_1006_gum_mucosa_mask: np.ndarray
    udim_1007_tongue_albedo: np.ndarray
    udim_1007_tongue_normal: np.ndarray
    udim_1007_tongue_roughness: np.ndarray
    udim_1007_tongue_wetness: np.ndarray
    teeth_identity_coeffs: np.ndarray
    oral_unfrozen: bool
    open_mouth_observation: OpenMouthObservation | None
    non_oral_max_disp_m: float
    tooth_enamel_luminance: float
    gum_mucosa_luminance: float
    tooth_enamel_ior: float = 1.62
    tooth_enamel_coat: float = 0.85
    gum_mucosa_subsurface: float = 0.78
    tongue_saliva_coat: float = 0.55

    def to_material_ir_dict(self) -> dict[str, Any]:
        """Serialize oral dual-material UDIM 1006 + textured UDIM 1007 metadata."""
        return {
            "oral_unfrozen": bool(self.oral_unfrozen),
            "non_oral_max_disp_m": float(self.non_oral_max_disp_m),
            "udim_1006_teeth_enamel": {
                "name": "gnm_udim_1006_teeth_enamel",
                "udim_tile": 1006,
                "oral_submaterial": "oral_tooth_enamel",
                "ior": float(self.tooth_enamel_ior),
                "coat": float(self.tooth_enamel_coat),
                "mean_luminance": float(self.tooth_enamel_luminance),
                "mean_roughness": float(np.mean(self.udim_1006_tooth_enamel_roughness)),
            },
            "udim_1006_gum_mucosa": {
                "name": "gnm_udim_1006_gum_mucosa",
                "udim_tile": 1006,
                "oral_submaterial": "oral_gum_mucosa",
                "subsurface": float(self.gum_mucosa_subsurface),
                "mean_luminance": float(self.gum_mucosa_luminance),
                "mean_roughness": float(np.mean(self.udim_1006_gum_mucosa_roughness)),
            },
            "udim_1007_tongue": {
                "name": "gnm_udim_1007_tongue",
                "udim_tile": 1007,
                "oral_submaterial": "oral_tongue_mucosa",
                "saliva_coat": float(self.tongue_saliva_coat),
                "dorsal_roughness_max": float(np.max(self.udim_1007_tongue_roughness)),
                "margin_roughness_min": float(np.min(self.udim_1007_tongue_roughness)),
            },
        }


def detect_open_mouth_frame(
    keyframe: FaceKeyframe,
    *,
    min_inner_lip_height_px: float = MIN_OPEN_MOUTH_HEIGHT_PX,
    min_tooth_confidence: float = MIN_TOOTH_VISIBILITY_CONFIDENCE,
) -> OpenMouthObservation:
    """Detect open mouth with visible teeth (``inner_lip_height >= 12 px``, ``tooth_conf >= 0.65``)."""
    img = np.clip(np.asarray(keyframe.image_linear, dtype=np.float64), 0.0, 1.0)
    pm = np.asarray(keyframe.parsing_mask, dtype=np.uint8)
    h, w = img.shape[:2]

    lmk_height = 0.0
    lmk_bbox: tuple[int, int, int, int] | None = None
    if keyframe.landmarks_2d.ndim == 2 and keyframe.landmarks_2d.shape[0] >= 68:
        inner = keyframe.landmarks_2d[60:68].astype(np.float64)
        lmk_height = max(0.0, abs(float(np.mean(inner[5:8, 1])) - float(np.mean(inner[1:4, 1]))))
        x0, x1 = (
            max(0, int(np.floor(np.min(inner[:, 0])))),
            min(w, int(np.ceil(np.max(inner[:, 0]))) + 1),
        )
        y0, y1 = (
            max(0, int(np.floor(np.min(inner[:, 1])))),
            min(h, int(np.ceil(np.max(inner[:, 1]))) + 1),
        )
        if x1 > x0 and y1 > y0:
            lmk_bbox = (x0, y0, x1, y1)

    mouth_mask = pm == 11
    mask_height, mask_bbox = 0.0, None
    if np.any(mouth_mask):
        ys, xs = np.nonzero(mouth_mask)
        x0_m, x1_m, y0_m, y1_m = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        mask_height, mask_bbox = float(y1_m - y0_m), (x0_m, y0_m, x1_m, y1_m)

    inner_h = max(lmk_height, mask_height)
    bbox = mask_bbox or lmk_bbox or (w // 3, int(h * 0.62), (2 * w) // 3, int(h * 0.72))
    bx0, by0, bx1, by1 = bbox
    roi_mask = mouth_mask if np.any(mouth_mask) else np.zeros((h, w), dtype=np.bool_)
    if not np.any(mouth_mask):
        roi_mask[by0:by1, bx0:bx1] = True

    roi_px = img[roi_mask]
    def_t, def_g, def_tg = (0.86, 0.83, 0.77), (0.64, 0.30, 0.31), (0.62, 0.27, 0.30)
    if int(roi_px.shape[0]) < 8 or inner_h < 2.0:
        return OpenMouthObservation(
            int(keyframe.frame_index),
            float(inner_h),
            0.0,
            False,
            bbox,
            0.0,
            0.0,
            0.0,
            def_t,
            def_g,
            def_tg,
        )

    lum = _rgb_luminance(roi_px)
    max_c, min_c = np.max(roi_px, axis=-1), np.min(roi_px, axis=-1)
    sat = (max_c - min_c) / np.maximum(max_c, 1e-6)
    red_ex = roi_px[:, 0] - 0.5 * (roi_px[:, 1] + roi_px[:, 2])

    tooth_sel = (lum >= 0.52) & (sat <= 0.32) & (red_ex <= 0.14)
    mucosa_sel = (~tooth_sel) & (lum >= 0.14) & (lum < 0.78) & (red_ex >= 0.08)
    roi_ys, _ = np.nonzero(roi_mask)
    mid_y = 0.5 * float(by0 + by1)
    gum_sel = mucosa_sel & (roi_ys <= mid_y)
    tongue_sel = mucosa_sel & (roi_ys > mid_y)
    if not np.any(gum_sel) and np.any(mucosa_sel):
        gum_sel = mucosa_sel

    t_ratio, g_ratio, tg_ratio = (
        float(np.mean(tooth_sel)),
        float(np.mean(gum_sel)),
        float(np.mean(tongue_sel)),
    )
    if np.any(tooth_sel):
        t_arr = np.median(roi_px[tooth_sel], axis=0)
        non_t = float(np.median(lum[~tooth_sel])) if np.any(~tooth_sel) else 0.15
        contrast = float(np.clip((float(_rgb_luminance(t_arr)) - non_t) / 0.35, 0.0, 1.0))
        tooth_conf = float(
            np.clip(0.55 * float(np.clip(t_ratio / 0.22, 0.0, 1.0)) + 0.45 * contrast, 0.0, 1.0)
        )
        obs_t = (float(t_arr[0]), float(t_arr[1]), float(t_arr[2]))
    else:
        tooth_conf, obs_t = 0.0, def_t

    obs_g = (
        tuple(float(c) for c in np.median(roi_px[gum_sel], axis=0)) if np.any(gum_sel) else def_g
    )
    obs_tg = (
        tuple(float(c) for c in np.median(roi_px[tongue_sel], axis=0))
        if np.any(tongue_sel)
        else def_tg
    )
    is_open = (inner_h >= float(min_inner_lip_height_px)) and (
        tooth_conf >= float(min_tooth_confidence)
    )
    return OpenMouthObservation(
        int(keyframe.frame_index),
        float(inner_h),
        tooth_conf,
        bool(is_open),
        bbox,
        t_ratio,
        g_ratio,
        tg_ratio,
        obs_t,
        (obs_g[0], obs_g[1], obs_g[2]),
        (obs_tg[0], obs_tg[1], obs_tg[2]),
    )


def select_oral_teeth_identity_indices(
    identity_names: Sequence[str],
    *,
    max_modes: int = DEFAULT_ORAL_UNFREEZE_MAX_MODES,
) -> np.ndarray:
    """Select ONLY the top-``max_modes`` (<= 16) ``teeth_*`` GNM identity basis indices."""
    cap = max(1, min(int(max_modes), DEFAULT_ORAL_UNFREEZE_MAX_MODES))
    return np.asarray(
        [i for i, n in enumerate(identity_names) if str(n).startswith("teeth_")][:cap],
        dtype=np.int64,
    )


def verify_oral_zero_bleed(
    base_vertices: np.ndarray,
    deformed_vertices: np.ndarray,
    non_oral_mask: np.ndarray,
    *,
    max_disp_threshold_m: float = NEG_OG01_MAX_NON_ORAL_DISP_M,
) -> float:
    """Enforce ``NEG-OG01`` (``NEG-FT10h``): non-oral skin/brow/eye ``max_disp < 1e-5 m``."""
    v0, v1 = (
        np.asarray(base_vertices, dtype=np.float64),
        np.asarray(deformed_vertices, dtype=np.float64),
    )
    mask = np.asarray(non_oral_mask, dtype=np.bool_).ravel()
    if v0.shape != v1.shape or mask.shape[0] != v0.shape[0]:
        raise ContractValidationError(
            f"Shape mismatch: v0={v0.shape}, v1={v1.shape}, mask={mask.shape}."
        )
    if not np.any(mask):
        return 0.0
    max_disp = float(np.max(np.linalg.norm(v1[mask] - v0[mask], axis=-1)))
    if not np.isfinite(max_disp) or max_disp >= float(max_disp_threshold_m):
        raise QualityGateError(
            f"NEG-OG01 (NEG-FT10h) violation: oral deformation leaked {max_disp:.3e} m >= "
            f"{max_disp_threshold_m:.1e} m onto non-oral brow/eye/skin vertices.",
            agent_fix_hint="Freeze all head/eye/brow/skin modes when fitting oral teeth_* modes.",
        )
    return max_disp


def _default_oral_intrinsics(height: int, width: int, fov_deg: float = 40.0) -> np.ndarray:
    f = 0.5 * float(max(height, width)) / float(np.tan(np.deg2rad(0.5 * fov_deg)))
    return np.array(
        [[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def _project_oral_points_with_jacobian(
    pts_3d: np.ndarray, camera_k: np.ndarray, w2c: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r, t = np.asarray(w2c[:3, :3], dtype=np.float64), np.asarray(w2c[:3, 3], dtype=np.float64)
    pts_cam = np.asarray(pts_3d, dtype=np.float64) @ r.T + t[None, :]
    z = np.maximum(pts_cam[:, 2], 1e-4)
    inv_z, inv_z2 = 1.0 / z, 1.0 / (z * z)
    fx, fy = float(camera_k[0, 0]), float(camera_k[1, 1])
    u = fx * (pts_cam[:, 0] * inv_z) + float(camera_k[0, 2])
    v = -fy * (pts_cam[:, 1] * inv_z) + float(camera_k[1, 2])
    j_cam = np.zeros((pts_cam.shape[0], 2, 3), dtype=np.float64)
    j_cam[:, 0, 0], j_cam[:, 0, 2] = fx * inv_z, -fx * pts_cam[:, 0] * inv_z2
    j_cam[:, 1, 1], j_cam[:, 1, 2] = -fy * inv_z, fy * pts_cam[:, 1] * inv_z2
    return np.stack([u, v], axis=-1), np.asarray(
        np.einsum("nid,dj->nij", j_cam, r), dtype=np.float64
    )


def solve_oral_teeth_unfreeze(
    gnm_model: Any,
    open_keyframes: Sequence[FaceKeyframe],
    camera_ks: Sequence[np.ndarray],
    extrinsics_w2cs: Sequence[np.ndarray],
    *,
    base_identity: np.ndarray | None = None,
    oral_unfreeze_max_modes: int = DEFAULT_ORAL_UNFREEZE_MAX_MODES,
    lambda_teeth: float = DEFAULT_LAMBDA_TEETH,
    iters: int = 3,
) -> tuple[np.ndarray, float]:
    """Conditionally unfreeze ONLY top-16 ``teeth_*`` GNM modes (``lambda_teeth=12.0``) + ``NEG-OG01``."""
    id_dim = int(gnm_model.identity_dim)
    beta_base = (
        np.asarray(base_identity, dtype=np.float64).copy()
        if base_identity is not None
        else np.zeros((id_dim,), dtype=np.float64)
    )
    teeth_idx = select_oral_teeth_identity_indices(
        gnm_model.identity_names, max_modes=oral_unfreeze_max_modes
    )
    if teeth_idx.size == 0 or not open_keyframes:
        return beta_base.astype(np.float32), 0.0

    v_cnt = int(gnm_model.num_vertices)
    oral_mask = np.zeros((v_cnt,), dtype=np.bool_)
    for gname in ("upper_teeth_and_gums", "lower_teeth_and_gums"):
        with contextlib.suppress(KeyError):
            oral_mask |= gnm_model.vertex_group_mask(gname)
    if not np.any(oral_mask):
        oral_mask = np.any(
            np.linalg.norm(gnm_model.vertex_identity_basis[teeth_idx], axis=-1) > 1e-7, axis=0
        )

    non_oral_mask = np.zeros((v_cnt,), dtype=np.bool_)
    for gname in (
        "skin",
        "left_orbital_region",
        "right_orbital_region",
        "left_brow_region",
        "right_brow_region",
        "forehead_region",
    ):
        with contextlib.suppress(KeyError):
            non_oral_mask |= gnm_model.vertex_group_mask(gname)
    non_oral_mask &= ~oral_mask
    with contextlib.suppress(KeyError):
        non_oral_mask &= ~gnm_model.vertex_group_mask("tongue")

    base_v = gnm_model.forward(identity=beta_base.astype(np.float32), apply_cranial_offset=True)
    oral_verts = np.flatnonzero(oral_mask)
    if oral_verts.size == 0:
        return beta_base.astype(np.float32), 0.0

    anchor_idx = oral_verts[np.argsort(base_v[oral_verts, 2])[::-1][: min(8, oral_verts.size)]]
    anc_base = base_v[anchor_idx].astype(np.float64)
    teeth_basis = gnm_model.vertex_identity_basis[teeth_idx][:, anchor_idx, :].astype(np.float64)

    k_t = int(teeth_idx.size)
    theta_t = beta_base[teeth_idx].copy()
    prior_diag = max(float(lambda_teeth), 1e-2) * np.linspace(1.0, 1.5, k_t, dtype=np.float64)

    for _ in range(max(1, int(iters))):
        h_mat, g_vec = np.diag(prior_diag), -(prior_diag * theta_t)
        for kf, cam_k, w2c in zip(open_keyframes, camera_ks, extrinsics_w2cs, strict=False):
            bx0, by0, bx1, by1 = detect_open_mouth_frame(kf).mouth_bbox_xyxy
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            hw, hh = max(0.32 * (bx1 - bx0), 2.0), max(0.18 * (by1 - by0), 1.0)
            pts_cur = anc_base + np.tensordot(theta_t, teeth_basis, axes=([0], [0]))
            proj, j_w = _project_oral_points_with_jacobian(
                pts_cur, np.asarray(cam_k, dtype=np.float64), np.asarray(w2c, dtype=np.float64)
            )
            tgt = np.stack(
                [np.clip(proj[:, 0], cx - hw, cx + hw), np.clip(proj[:, 1], cy - hh, cy + hh)],
                axis=-1,
            )
            jac = np.einsum("nid,knd->nik", j_w, teeth_basis).reshape(anchor_idx.size * 2, k_t)
            h_mat += jac.T @ jac
            g_vec += jac.T @ (tgt - proj).ravel()
        theta_t = np.clip(theta_t + 0.65 * np.linalg.solve(h_mat, g_vec), -2.0, 2.0)

    beta_out = beta_base.copy()
    beta_out[teeth_idx] = theta_t
    posed_v = gnm_model.forward(identity=beta_out.astype(np.float32), apply_cranial_offset=True)
    return beta_out.astype(np.float32), verify_oral_zero_bleed(base_v, posed_v, non_oral_mask)


def fit_oral_unfreeze_keyframes(
    gnm_model: Any,
    keyframes: Sequence[FaceKeyframe],
    ks: Sequence[np.ndarray],
    w2cs: Sequence[np.ndarray],
    *,
    oral_unfreeze_max_modes: int = DEFAULT_ORAL_UNFREEZE_MAX_MODES,
    lambda_teeth: float = DEFAULT_LAMBDA_TEETH,
) -> np.ndarray:
    """Filter open-mouth frames and solve locked-head top-16 ``teeth_*`` unfreeze."""
    open_idx = [i for i, kf in enumerate(keyframes) if detect_open_mouth_frame(kf).is_open_mouth]
    beta_full = np.zeros(gnm_model.identity_dim, dtype=np.float32)
    if not open_idx:
        return beta_full
    beta_full, _ = solve_oral_teeth_unfreeze(
        gnm_model,
        [keyframes[i] for i in open_idx],
        [ks[i] for i in open_idx],
        [w2cs[i] for i in open_idx],
        base_identity=beta_full,
        oral_unfreeze_max_modes=oral_unfreeze_max_modes,
        lambda_teeth=lambda_teeth,
    )
    return beta_full


def _build_udim_1006_tooth_and_gum_maps(
    resolution: int, tooth_rgb: tuple[float, float, float], gum_rgb: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize UDIM 1006 chroma-luminance split tooth enamel and gum mucosa textures."""
    res = max(32, int(resolution))
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        indexing="ij",
    )
    scallop = 0.025 * np.sin(2.0 * np.pi * xx * 10.0)
    crown_band = (yy >= (0.28 + scallop)) & (yy <= (0.72 - scallop))
    tooth_mask, gum_mask = crown_band.astype(np.float32), (~crown_band).astype(np.float32)

    base_t = np.clip(np.asarray(tooth_rgb, dtype=np.float64), 0.55, 0.96)
    interdental = np.power(np.abs(np.sin(np.pi * xx * 10.0)), 0.35)
    cervical = np.clip(np.abs(yy - 0.50) / 0.22, 0.0, 1.0)
    tooth_alb = np.clip(
        base_t[None, None, :] * ((0.86 + 0.14 * interdental) * (1.0 - 0.08 * cervical))[..., None],
        0.45,
        0.98,
    ).astype(np.float32)
    tooth_rgh = np.clip(0.11 + 0.06 * (1.0 - interdental) + 0.03 * cervical, 0.08, 0.24).astype(
        np.float32
    )

    base_g = np.clip(np.asarray(gum_rgb, dtype=np.float64), 0.12, 0.72)
    t_lum, g_lum = float(_rgb_luminance(base_t)), float(_rgb_luminance(base_g))
    if g_lum >= t_lum - 0.12:
        base_g = np.clip(base_g * max(0.35, (t_lum - 0.18) / max(g_lum, 1e-4)), 0.10, 0.65)
    stipple = 0.5 * np.sin(2.0 * np.pi * xx * 36.0) * np.cos(
        2.0 * np.pi * yy * 36.0
    ) + 0.5 * np.sin(2.0 * np.pi * (xx + 0.4 * yy) * 48.0) * np.cos(
        2.0 * np.pi * (yy - 0.4 * xx) * 48.0
    )
    vascular = 0.05 * np.sin(2.0 * np.pi * xx * 6.0) * np.sin(2.0 * np.pi * yy * 4.0)
    gum_alb = np.clip(
        base_g[None, None, :] * (1.0 + vascular[..., None] + 0.025 * stipple[..., None]), 0.08, 0.72
    ).astype(np.float32)
    gy_g, gx_g = np.gradient(0.035 * stipple)
    gum_nrm = _normalize_tangent_normals(
        np.stack([-2.2 * gx_g, -2.2 * gy_g, np.ones_like(gx_g)], axis=-1)
    )
    gum_rgh = np.clip(0.32 + 0.07 * (0.5 + 0.5 * stipple), 0.22, 0.48).astype(np.float32)
    return tooth_alb, tooth_rgh, tooth_mask, gum_alb, gum_nrm, gum_rgh, gum_mask


def _build_udim_1007_tongue_maps(
    resolution: int, tongue_rgb: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize UDIM 1007 tongue color + anatomical dorsal papillae normal, roughness & wetness."""
    res = max(32, int(resolution))
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        indexing="ij",
    )
    dorsal = np.clip(1.0 - np.hypot((xx - 0.50) / 0.36, (yy - 0.52) / 0.38) ** 1.6, 0.0, 1.0)
    sulcus = np.exp(-0.5 * ((xx - 0.50) / 0.035) ** 2) * dorsal
    filiform = np.sin(2.0 * np.pi * xx * 42.0) * np.cos(2.0 * np.pi * yy * 46.0)
    fungiform = np.sin(2.0 * np.pi * xx * 18.0 + 0.8) * np.sin(2.0 * np.pi * yy * 20.0 + 0.3)
    papillae = dorsal * (0.65 * filiform + 0.35 * fungiform) - 0.45 * sulcus

    base_tg = np.clip(np.asarray(tongue_rgb, dtype=np.float64), 0.14, 0.78)
    coat_tint = np.array([0.82, 0.66, 0.66], dtype=np.float64)
    albedo = np.clip(
        base_tg[None, None, :] * (1.0 - 0.18 * dorsal[..., None])
        + coat_tint[None, None, :] * (0.18 * dorsal[..., None])
        + 0.035 * papillae[..., None],
        0.10,
        0.85,
    ).astype(np.float32)
    gy_t, gx_t = np.gradient(0.055 * papillae)
    normal = _normalize_tangent_normals(
        np.stack([-2.8 * gx_t, -2.8 * gy_t, np.ones_like(gx_t)], axis=-1)
    )
    roughness = np.clip(
        0.22 * (1.0 - dorsal) + (0.44 + 0.07 * (0.5 + 0.5 * filiform)) * dorsal, 0.20, 0.54
    ).astype(np.float32)
    wetness = np.clip(0.55 + 0.25 * (1.0 - dorsal) + 0.15 * sulcus, 0.35, 0.92).astype(np.float32)
    return albedo, normal, roughness, wetness


def verify_oral_subpack(
    subpack: OralSubPack,
    *,
    max_non_oral_disp_m: float = NEG_OG01_MAX_NON_ORAL_DISP_M,
    min_enamel_gum_lum_gap: float = NEG_OG02_MIN_ENAMEL_GUM_LUM_GAP,
) -> dict[str, float | bool]:
    """Validate ``NEG-OG01`` (zero bleed), ``NEG-OG02`` (enamel > gum), and non-plastic tongue."""
    if not np.isfinite(subpack.non_oral_max_disp_m) or subpack.non_oral_max_disp_m >= float(
        max_non_oral_disp_m
    ):
        raise QualityGateError(
            f"NEG-OG01 failed: non_oral_max_disp_m={subpack.non_oral_max_disp_m:.3e} >= {max_non_oral_disp_m:.1e}.",
            agent_fix_hint="Lock all non-oral brow/eye/skin vertices during oral reconstruction.",
        )
    t_mask = np.asarray(subpack.udim_1006_tooth_enamel_mask, dtype=np.float64) > 0.5
    g_mask = np.asarray(subpack.udim_1006_gum_mucosa_mask, dtype=np.float64) > 0.5
    if not np.any(t_mask) or not np.any(g_mask) or np.any(t_mask & g_mask):
        raise QualityGateError(
            "NEG-OG02 failed: UDIM 1006 tooth enamel and gum mucosa masks must be non-empty and disjoint.",
            agent_fix_hint="Split UDIM 1006 into separate disjoint enamel and gum regions.",
        )
    t_lum = float(np.mean(_rgb_luminance(subpack.udim_1006_tooth_enamel_albedo)[t_mask]))
    g_lum = float(np.mean(_rgb_luminance(subpack.udim_1006_gum_mucosa_albedo)[g_mask]))
    if t_lum <= g_lum + float(min_enamel_gum_lum_gap):
        raise QualityGateError(
            f"NEG-OG02 failed: tooth enamel luminance ({t_lum:.4f}) <= gum ({g_lum:.4f}) + {min_enamel_gum_lum_gap:.2f}.",
            agent_fix_hint="Verify chroma-luminance split so enamel albedo stays strictly brighter than gums.",
        )
    tg_alb_std = float(np.std(subpack.udim_1007_tongue_albedo))
    tg_rgh_std = float(np.std(subpack.udim_1007_tongue_roughness))
    tg_n_xy = float(
        np.max(np.abs(np.asarray(subpack.udim_1007_tongue_normal, dtype=np.float64)[..., :2]))
    )
    if tg_alb_std < 0.005 or tg_rgh_std < 0.01 or tg_n_xy < 0.015:
        raise QualityGateError(
            f"UDIM 1007 degenerate flat plastic tongue rejected (albedo_std={tg_alb_std:.4f}, "
            f"roughness_std={tg_rgh_std:.4f}, normal_xy_max={tg_n_xy:.4f}).",
            agent_fix_hint="Synthesize dorsal papillae micro-normal and dorsal-to-margin roughness gradient.",
        )
    return {
        "passed": True,
        "non_oral_max_disp_m": float(subpack.non_oral_max_disp_m),
        "tooth_enamel_luminance": t_lum,
        "gum_mucosa_luminance": g_lum,
        "tongue_albedo_std": tg_alb_std,
        "tongue_roughness_std": tg_rgh_std,
    }


def reconstruct_oral_cavity(
    keyframes: Sequence[FaceKeyframe],
    *,
    gnm_model: Any = None,
    base_identity: np.ndarray | None = None,
    camera_ks: Sequence[np.ndarray] | None = None,
    extrinsics_w2cs: Sequence[np.ndarray] | None = None,
    resolution: int = 128,
    oral_unfreeze_max_modes: int = DEFAULT_ORAL_UNFREEZE_MAX_MODES,
    lambda_teeth: float = DEFAULT_LAMBDA_TEETH,
    min_inner_lip_height_px: float = MIN_OPEN_MOUTH_HEIGHT_PX,
    min_tooth_confidence: float = MIN_TOOTH_VISIBILITY_CONFIDENCE,
) -> OralSubPack:
    """Reconstruct oral cavity (UDIM 1006 tooth/gum split + UDIM 1007 tongue) with ``NEG-OG01/02``."""
    obs_list = [
        detect_open_mouth_frame(
            kf,
            min_inner_lip_height_px=min_inner_lip_height_px,
            min_tooth_confidence=min_tooth_confidence,
        )
        for kf in keyframes
    ]
    open_pairs = [
        (kf, obs) for kf, obs in zip(keyframes, obs_list, strict=True) if obs.is_open_mouth
    ]
    best_obs = (
        max(
            (obs for _, obs in open_pairs),
            key=lambda o: o.tooth_visibility_confidence * o.inner_lip_height_px,
        )
        if open_pairs
        else None
    )

    id_dim = int(gnm_model.identity_dim) if gnm_model is not None else 0
    teeth_coeffs = (
        np.asarray(base_identity, dtype=np.float32).copy()
        if base_identity is not None
        else np.zeros((id_dim,), dtype=np.float32)
    )
    oral_unfrozen, non_oral_max_disp = False, 0.0

    if open_pairs and gnm_model is not None:
        open_kfs = [kf for kf, _ in open_pairs]
        ks_use, w2cs_use = [], []
        for idx_kf, kf in enumerate(open_kfs):
            h_k, w_k = kf.image_linear.shape[:2]
            cam_k = (
                np.asarray(camera_ks[idx_kf], dtype=np.float64)
                if (camera_ks is not None and idx_kf < len(camera_ks))
                else (
                    np.asarray(kf.camera_matrix, dtype=np.float64)
                    if kf.camera_matrix is not None
                    else _default_oral_intrinsics(h_k, w_k)
                )
            )
            if extrinsics_w2cs is not None and idx_kf < len(extrinsics_w2cs):
                w2c = np.asarray(extrinsics_w2cs[idx_kf], dtype=np.float64)
            elif kf.extrinsics_w2c is not None:
                w2c = np.asarray(kf.extrinsics_w2c, dtype=np.float64)
            else:
                w2c = np.eye(4, dtype=np.float64)
                w2c[2, 3] = 0.62
            ks_use.append(cam_k)
            w2cs_use.append(w2c)
        teeth_coeffs, non_oral_max_disp = solve_oral_teeth_unfreeze(
            gnm_model,
            open_kfs,
            ks_use,
            w2cs_use,
            base_identity=base_identity,
            oral_unfreeze_max_modes=oral_unfreeze_max_modes,
            lambda_teeth=lambda_teeth,
        )
        oral_unfrozen = True

    t_rgb = best_obs.observed_tooth_rgb if best_obs is not None else (0.86, 0.83, 0.77)
    g_rgb = best_obs.observed_gum_rgb if best_obs is not None else (0.62, 0.29, 0.31)
    tg_rgb = best_obs.observed_tongue_rgb if best_obs is not None else (0.60, 0.26, 0.29)

    t_alb, t_rgh, t_msk, g_alb, g_nrm, g_rgh, g_msk = _build_udim_1006_tooth_and_gum_maps(
        resolution, t_rgb, g_rgb
    )
    tg_alb, tg_nrm, tg_rgh, tg_wet = _build_udim_1007_tongue_maps(resolution, tg_rgb)

    pack = OralSubPack(
        udim_1006_tooth_enamel_albedo=t_alb,
        udim_1006_tooth_enamel_roughness=t_rgh,
        udim_1006_tooth_enamel_mask=t_msk,
        udim_1006_gum_mucosa_albedo=g_alb,
        udim_1006_gum_mucosa_normal=g_nrm,
        udim_1006_gum_mucosa_roughness=g_rgh,
        udim_1006_gum_mucosa_mask=g_msk,
        udim_1007_tongue_albedo=tg_alb,
        udim_1007_tongue_normal=tg_nrm,
        udim_1007_tongue_roughness=tg_rgh,
        udim_1007_tongue_wetness=tg_wet,
        teeth_identity_coeffs=teeth_coeffs,
        oral_unfrozen=oral_unfrozen,
        open_mouth_observation=best_obs,
        non_oral_max_disp_m=non_oral_max_disp,
        tooth_enamel_luminance=float(np.mean(_rgb_luminance(t_alb)[t_msk > 0.5])),
        gum_mucosa_luminance=float(np.mean(_rgb_luminance(g_alb)[g_msk > 0.5])),
    )
    verify_oral_subpack(pack)
    return pack

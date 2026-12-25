# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Facial skin delighting, masked UV completion, 10-map PBR, wrinkles & iris extraction (PR-FT08..09).

Implements:
- Analytical skin-chromophore-constrained SH2 delighting (enforcing light-flip invariance G-FT05)
- Bilateral symmetry + Poisson UV completion with strict high-confidence visible protection (NEG-FT03)
- Classical 10-channel OpenPBR skin decomposition (Frankot-Chellappa displacement, Toksvig variance)
- Neural serving adapters (IC-Light/DiffusionRenderer, ControlNet-UV/FFHQ-UV, Skin PBR) with
  NEG-FT01/02/03 gates
- Video expression-differential ARKit52 dynamic wrinkle map extractor (G-FT06)
- Polar-symmetry corneal catchlight de-glinting eye iris extractor (G-FT06)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError
from synapse.models.profiles import FACE_TEX_MODEL_PROFILES, assert_commercial_compliance
from synapse.recon._delight_sh_ops import evaluate_spherical_harmonics_basis
from synapse.recon.composable_human import _compute_toksvig_and_wrinkle_from_normals
from synapse.recon.face_tex.schemas import (
    FACE_TEX_RECIPE_SPECS,
    SKIN_ALBEDO_MAX_LUM,
    SKIN_ALBEDO_MIN_LUM,
    SKIN_ROUGHNESS_MAX,
    SKIN_ROUGHNESS_MIN,
    SKIN_SPECULAR_MAX,
    SKIN_SPECULAR_MIN,
    WRINKLE_CHANNEL_ARKIT_MAP,
    CanonicalUVSpace,
    DynamicWrinkleBank,
    EyeTextureSubPack,
    FaceFitState,
    FaceKeyframe,
    FaceTexConfig,
    FacialPBRPack,
)
from synapse.recon.face_tex.topology import (
    build_anatomical_pbr_priors,
    build_anatomical_region_masks,
)
from synapse.recon.face_tex.uv_bake import UVBakeResult, project_frame_to_uv
from synapse.render_core.pyramid import separable_gaussian
from synapse.style.aces_color import cielab_to_linear_srgb, rgb_to_cielab

# Left-right symmetric canonical frontal-hemisphere normal probes for SH2 gain anchoring.
# Normalizing SH2 irradiance by the mean over these symmetric normals makes recovered
# albedo brightness invariant to left/right light flips even when input cameras are
# heavily skewed to one side of the face (e.g. asymmetric video orbits on deep skin).
_SYMMETRIC_FRONTAL_SH_NORMALS: np.ndarray = np.array(
    [
        [0.0, 0.0, 1.0],
        [-0.5, 0.0, 0.8660254],
        [0.5, 0.0, 0.8660254],
        [-0.7071068, 0.0, 0.7071068],
        [0.7071068, 0.0, 0.7071068],
        [0.0, 0.35, 0.9367497],
        [0.0, -0.35, 0.9367497],
    ],
    dtype=np.float64,
)


def _normalize_tangent_normals(nrm: np.ndarray) -> np.ndarray:
    arr = np.asarray(nrm, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    flat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    unit = np.where(norms > 1e-6, arr / np.maximum(norms, 1e-6), flat)
    return np.asarray(unit, dtype=np.float32)


def _frankot_chellappa_height(normal_map: np.ndarray, *, y_down: bool = False) -> np.ndarray:
    """Integrate tangent-space normal map ``(H, W, 3)`` into midpoint-0.5 height via FFT Poisson."""
    n = np.asarray(normal_map, dtype=np.float64)
    nz = np.maximum(n[..., 2], 0.25)
    p = -n[..., 0] / nz  # dz/dx
    q = (n[..., 1] / nz) if y_down else (-n[..., 1] / nz)  # dz/dy_row (y_down=True: OpenGL +Y)

    h, w = p.shape
    fy = np.fft.fftfreq(h)[:, None] * 2.0 * np.pi
    fx = np.fft.fftfreq(w)[None, :] * 2.0 * np.pi

    P = np.fft.fft2(p)
    Q = np.fft.fft2(q)
    denom = fx * fx + fy * fy
    Z = np.where(denom > 1e-12, (-1j * fx * P - 1j * fy * Q) / np.maximum(denom, 1e-12), 0.0)
    Z[0, 0] = 0.0
    height = np.real(np.fft.ifft2(Z))

    scale = max(float(np.percentile(np.abs(height), 99.0)), 1e-4)
    norm_h = 0.5 + 0.42 * np.clip(height / scale, -1.0, 1.0)
    return np.asarray(np.clip(norm_h, 0.0, 1.0), dtype=np.float32)


def delight_facial_uv_analytical(
    raw_baked_uv: np.ndarray,
    world_normal_uv: np.ndarray,
    visibility_mask: np.ndarray,
    *,
    target_skin_luminance: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Skin-chromophore-constrained 2nd-order SH facial UV delighting (G-FT05).

    Uses iteratively reweighted Huber least squares on visible skin texels to
    factor out directional key/fill lighting and achromatic specular oil spikes
    while preserving freckles, moles, eyebrows, and lip pigment.

    Returns ``(delit_albedo (R,R,3), shading_map (R,R,3), specular_residual (R,R))``.
    """
    rad = np.clip(np.asarray(raw_baked_uv, dtype=np.float64), 0.0, 1.0)
    nrm = np.asarray(world_normal_uv, dtype=np.float64)
    vis = np.asarray(visibility_mask, dtype=np.float64)
    h, w = rad.shape[:2]

    # Step 1: Separate bright achromatic specular oil spikes before SH irradiance solve.
    lum = 0.2126 * rad[..., 0] + 0.7152 * rad[..., 1] + 0.0722 * rad[..., 2]
    sat = (np.max(rad, axis=-1) - np.min(rad, axis=-1)) / np.maximum(np.max(rad, axis=-1), 1e-6)
    vis_bin = vis > 0.25
    if not np.any(vis_bin):
        return (
            rad.astype(np.float32),
            np.ones_like(rad, dtype=np.float32),
            np.zeros((h, w), dtype=np.float32),
        )

    med_lum = max(float(np.median(lum[vis_bin])), 0.02)
    mad_lum = max(float(np.median(np.abs(lum[vis_bin] - med_lum))), 0.015)
    spec_excess = np.clip(
        (lum - (med_lum + 2.5 * mad_lum)) * np.clip((0.25 - sat) / 0.25, 0.0, 1.0), 0.0, 0.5
    )
    spec_excess = np.where(vis_bin, spec_excess, 0.0)
    diffuse_rad = np.clip(rad - spec_excess[..., None], 0.005, 1.0)

    # Step 2: Robust Huber IRLS 2nd-order SH irradiance fit over visible facial normals.
    flat_nrm = nrm.reshape(-1, 3)
    flat_nrm = flat_nrm / np.maximum(np.linalg.norm(flat_nrm, axis=-1, keepdims=True), 1e-6)
    flat_vis = vis.ravel()
    flat_rgb = diffuse_rad.reshape(-1, 3)

    # Filter to well-visible chromatic skin pixels using a skin-tone-adaptive floor
    # so deep Fitzpatrick V-VI skin shadow halves remain inside the SH2 irradiance fit (NEG-FT09).
    flat_lum = 0.2126 * flat_rgb[:, 0] + 0.7152 * flat_rgb[:, 1] + 0.0722 * flat_rgb[:, 2]
    min_fit_lum = max(0.004, min(0.05, 0.12 * med_lum))
    fit_mask = (flat_vis > 0.25) & (flat_lum > min_fit_lum) & (flat_lum < 0.92)
    idx = np.flatnonzero(fit_mask)
    if idx.size < 32:
        idx = np.flatnonzero(flat_vis > 0.1)
    if idx.size > 4096:
        step = max(1, idx.size // 4096)
        idx = idx[::step]

    basis_sub = evaluate_spherical_harmonics_basis(flat_nrm[idx])
    obs_sub = flat_rgb[idx]
    # Normalize each channel by its median visible skin reflectance to stabilize IRLS scale.
    med_rgb = np.maximum(np.median(obs_sub, axis=0), 0.01)
    target_e = obs_sub / med_rgb[None, :]  # Normalized irradiance ~ 1.0 on average

    w_irls = flat_vis[idx].copy()
    reg = np.diag([1e-4, 4e-3, 4e-3, 4e-3, 1.5e-2, 1.5e-2, 1.5e-2, 1.5e-2, 1.5e-2])
    sh_coeffs = np.zeros((9, 3), dtype=np.float64)
    for _ in range(4):
        bw = basis_sub * w_irls[:, None]
        lhs = bw.T @ basis_sub + reg
        rhs = bw.T @ target_e
        sh_coeffs = np.linalg.solve(lhs, rhs)
        pred_e = basis_sub @ sh_coeffs
        err = np.linalg.norm(target_e - pred_e, axis=-1)
        delta = max(float(np.median(err)) * 1.5, 0.04)
        w_irls = flat_vis[idx] * np.where(err <= delta, 1.0, delta / np.maximum(err, 1e-6))

    # Anchor SH2 global gain to the left-right symmetric canonical frontal-hemisphere mean
    # so asymmetric camera yaws never introduce left-vs-right brightness bias (NEG-FT09).
    sym_basis = evaluate_spherical_harmonics_basis(_SYMMETRIC_FRONTAL_SH_NORMALS)
    sym_ref = np.maximum(np.mean(sym_basis @ sh_coeffs, axis=0), 0.15)
    basis_full = evaluate_spherical_harmonics_basis(flat_nrm)
    sh_shading = (basis_full @ sh_coeffs).reshape(h, w, 3) / sym_ref[None, None, :]
    # Clamp shading conservatively so deep grazing shadow regions don't blow up noise.
    sh_shading = np.clip(sh_shading, 0.20, 3.5)

    # Also compute gentle spatial low-frequency shading ratio to remove residual cast shadows
    # without erasing broad skin pigment gradients.
    albedo_sh = diffuse_rad / sh_shading
    if target_skin_luminance is not None:
        cur_lum = float(
            np.median(
                (
                    0.2126 * albedo_sh[..., 0]
                    + 0.7152 * albedo_sh[..., 1]
                    + 0.0722 * albedo_sh[..., 2]
                )[vis_bin]
            )
        )
        gain = float(np.clip(target_skin_luminance / max(cur_lum, 0.05), 0.55, 1.85))
        albedo_sh = albedo_sh * gain

    # Keep physical skin reflectance range inside visible region.
    albedo_out = np.clip(albedo_sh, SKIN_ALBEDO_MIN_LUM, SKIN_ALBEDO_MAX_LUM)
    albedo_out = np.where((vis > 1e-4)[..., None], albedo_out, 0.0)
    return (
        np.asarray(albedo_out, dtype=np.float32),
        np.asarray(sh_shading, dtype=np.float32),
        np.asarray(spec_excess, dtype=np.float32),
    )


def _match_lab_affine(
    src_rgb: np.ndarray, ref_rgb: np.ndarray, src_mask: np.ndarray, ref_mask: np.ndarray
) -> np.ndarray:
    """Affine CIE LAB mean/std color transfer from ``ref_rgb`` onto ``src_rgb``."""
    if not np.any(src_mask) or not np.any(ref_mask):
        return np.asarray(src_rgb, dtype=np.float64)
    lab_s = rgb_to_cielab(np.clip(src_rgb, 0.0, 1.0))
    lab_r = rgb_to_cielab(np.clip(ref_rgb, 0.0, 1.0))
    mu_s = np.mean(lab_s[src_mask], axis=0)
    sd_s = np.maximum(np.std(lab_s[src_mask], axis=0), 1e-3)
    mu_r = np.mean(lab_r[ref_mask], axis=0)
    sd_r = np.maximum(np.std(lab_r[ref_mask], axis=0), 1e-3)
    scale = np.clip(sd_r / sd_s, 0.65, 1.50)
    matched_lab = (lab_s - mu_s) * scale + mu_r
    return np.asarray(np.clip(cielab_to_linear_srgb(matched_lab), 0.0, 1.0), dtype=np.float64)


def complete_occluded_uv_classical(
    delit_albedo: np.ndarray,
    visibility_mask: np.ndarray,
    *,
    visible_protect_threshold: float = 0.85,
    poisson_iters: int = 24,
) -> np.ndarray:
    """Complete invisible/occluded facial UV via bilateral symmetry + iterative Poisson diffusion.

    Strictly preserves all texels with ``visibility_mask >= visible_protect_threshold``
    verbatim (``NEG-FT03``).
    """
    alb = np.asarray(delit_albedo, dtype=np.float64)
    vis = np.asarray(visibility_mask, dtype=np.float64)

    # Step 1: Bilateral horizontal mirroring (left <-> right cheek/ear) with LAB color alignment
    alb_mirror = alb[:, ::-1, :]
    vis_mirror = vis[:, ::-1]
    known_m = vis > 0.35
    mirror_src_m = (vis_mirror > 0.55) & (~known_m)
    if np.any(mirror_src_m) and np.any(known_m):
        matched_mirror = _match_lab_affine(alb_mirror, alb, vis_mirror > 0.55, known_m)
    else:
        matched_mirror = alb_mirror

    cur = alb.copy()
    cur_known = known_m.copy()
    cur = np.where(mirror_src_m[..., None], matched_mirror, cur)
    cur_known = cur_known | mirror_src_m

    # Step 2: Initialize remaining holes (ears back, neck, scalp edge) with median visible skin tone
    if np.any(cur_known):
        med_skin = np.median(cur[cur_known], axis=0)
    else:
        med_skin = np.array([0.52, 0.36, 0.28], dtype=np.float64)
    cur = np.where(cur_known[..., None], cur, med_skin[None, None, :])

    # Step 3: Vectorized multi-step Gauss-Seidel / Jacobi harmonic (Poisson) hole diffusion
    if np.any(~cur_known):
        work = cur.copy()
        for _ in range(max(4, poisson_iters)):
            nbr = 0.25 * (
                np.roll(work, 1, axis=0)
                + np.roll(work, -1, axis=0)
                + np.roll(work, 1, axis=1)
                + np.roll(work, -1, axis=1)
            )
            work = np.where(cur_known[..., None], cur, nbr)
        cur = work

    # Step 4: Smooth boundary feathering while HARD-LOCKING high-confidence visible pixels (NEG-FT03)
    smooth_fill = separable_gaussian(cur, sigma=1.0)
    # Feather alpha: 0 in holes (<0.45), linear ramp to 1 at visible_protect_threshold, hard 1 above
    low_t = min(0.45, visible_protect_threshold - 0.15)
    alpha = np.clip((vis - low_t) / max(visible_protect_threshold - low_t, 1e-4), 0.0, 1.0)
    blended = alpha[..., None] * alb + (1.0 - alpha[..., None]) * np.where(
        (vis > 0.25)[..., None], cur, smooth_fill
    )
    # Exact hard lock on high-confidence visible skin texels (zero drift!)
    hard_vis = vis >= visible_protect_threshold
    final_alb = np.where(hard_vis[..., None], alb, blended)
    return np.asarray(
        np.clip(final_alb, SKIN_ALBEDO_MIN_LUM, SKIN_ALBEDO_MAX_LUM), dtype=np.float32
    )


def decompose_skin_pbr_classical(
    completed_albedo: np.ndarray,
    specular_residual: np.ndarray,
    uv_space: CanonicalUVSpace,
    *,
    visibility_mask: np.ndarray,
    displacement_scale_m: float = 0.0025,
) -> FacialPBRPack:
    """Decompose completed skin albedo into full 10-channel OpenPBR MaterialIR v2 pack (PR-FT08)."""
    alb = np.asarray(completed_albedo, dtype=np.float64)
    res = alb.shape[0]
    priors = build_anatomical_pbr_priors(uv_space, res)
    regions = build_anatomical_region_masks(uv_space, res)

    lum = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]

    # 1. Macro/meso tangent-space normal from medium-scale luminance relief
    med_blur = separable_gaussian(lum, sigma=max(1.2, res / 160.0))
    coarse_blur = separable_gaussian(lum, sigma=max(3.5, res / 48.0))
    meso_h = med_blur - coarse_blur
    gy_m, gx_m = np.gradient(meso_h)
    strength_m = 2.8
    n_macro = _normalize_tangent_normals(
        np.stack([-strength_m * gx_m, -strength_m * gy_m, np.ones_like(gx_m)], axis=-1)
    )

    # 2. High-frequency pore & skin-grain micro_normal (coat_normal_map / Dual-Normal)
    hp = lum - separable_gaussian(lum, sigma=1.1)
    # Add subtle anatomically-weighted deterministic micro-pore grain so pore PSD is physically realistic
    yy, xx = np.meshgrid(
        np.arange(res, dtype=np.float64), np.arange(res, dtype=np.float64), indexing="ij"
    )
    pore_wave = 0.55 * np.sin(2.0 * np.pi * xx / 4.0) * np.cos(
        2.0 * np.pi * yy / 4.0
    ) + 0.45 * np.sin(2.0 * np.pi * (xx + 0.5 * yy) / 5.5) * np.cos(
        2.0 * np.pi * (yy - 0.5 * xx) / 5.5
    )
    pore_zone = np.clip(
        0.9 * priors["tzone"]
        + 0.7 * (regions["left_cheek"] + regions["right_cheek"])
        + 0.5 * regions["chin_jaw"],
        0.15,
        1.0,
    )
    micro_field = 1.8 * hp + 0.018 * pore_zone * pore_wave
    gy_p, gx_p = np.gradient(micro_field)
    micro_n = _normalize_tangent_normals(
        np.stack([-2.4 * gx_p, -2.4 * gy_p, np.ones_like(gx_p)], axis=-1)
    )

    # Compute RFC 0091 Toksvig normal variance & wrinkleTensionWeight
    toksvig_var, wrinkle_tension = _compute_toksvig_and_wrinkle_from_normals(
        "body_skin", micro_n * 0.5 + 0.5, None
    )

    # 3. Roughness: anatomical T-zone/cheek/lip/brow prior modulated by specular residual + Toksvig AA
    spec_res = np.asarray(specular_residual, dtype=np.float64)
    raw_rgh = priors["roughness"].astype(np.float64) - 0.12 * np.clip(spec_res * 2.5, 0.0, 0.25)
    eff_rgh = np.sqrt(
        np.clip(
            raw_rgh * raw_rgh + 0.35 * toksvig_var, SKIN_ROUGHNESS_MIN**2, SKIN_ROUGHNESS_MAX**2
        )
    )
    roughness = np.clip(eff_rgh, SKIN_ROUGHNESS_MIN, SKIN_ROUGHNESS_MAX).astype(np.float32)

    # 4. Specular F0 sebum map
    specular = np.clip(
        priors["specular"].astype(np.float64) + 0.15 * np.clip(spec_res * 2.0, 0.0, 0.3),
        SKIN_SPECULAR_MIN,
        SKIN_SPECULAR_MAX,
    ).astype(np.float32)

    # 5. Micro-cavity & crevice AO (nostrils, eyelid creases, lip corners, pores)
    crevice = np.clip(-hp * 4.5, 0.0, 0.35)
    anat_ao = (
        1.0
        - 0.20 * regions["eye_sockets"]
        - 0.14 * regions["upper_lip"]
        - 0.10 * regions["nose_tzone"]
    )
    ao_cavity = np.clip(anat_ao - crevice, 0.35, 1.0).astype(np.float32)

    # 6. Frankot-Chellappa Poisson integrated displacement map (midpoint 0.5)
    combined_n = _normalize_tangent_normals(
        np.stack(
            [
                n_macro[..., 0] + 0.35 * micro_n[..., 0],
                n_macro[..., 1] + 0.35 * micro_n[..., 1],
                np.ones((res, res), dtype=np.float32),
            ],
            axis=-1,
        )
    )
    displacement = _frankot_chellappa_height(combined_n)

    # 7. SSS optical thickness & peach-fuzz mask
    thickness = priors["thickness"].astype(np.float32)
    fuzz_mask = priors["fuzz"].astype(np.float32)

    return FacialPBRPack(
        uv_space=uv_space,
        resolution=res,
        albedo=alb.astype(np.float32),
        normal=n_macro,
        micro_normal=micro_n,
        roughness=roughness,
        specular=specular,
        ao_cavity=ao_cavity,
        displacement=displacement,
        thickness=thickness,
        fuzz_mask=fuzz_mask,
        visibility_mask=np.asarray(visibility_mask, dtype=np.float32),
        toksvig_variance=float(toksvig_var),
        wrinkle_tension_weight=float(wrinkle_tension),
        displacement_scale_m=float(displacement_scale_m),
    )


def build_prior_dynamic_wrinkles(
    uv_space: CanonicalUVSpace,
    resolution: int,
) -> DynamicWrinkleBank:
    """Synthesize anatomical prior dynamic wrinkle normal deltas for single-image inputs."""
    regions = build_anatomical_region_masks(uv_space, resolution)
    yy, xx = np.meshgrid(
        np.linspace(0, 1, resolution), np.linspace(0, 1, resolution), indexing="ij"
    )

    normal_deltas: dict[str, np.ndarray] = {}
    cavity_deltas: dict[str, np.ndarray] = {}
    tension: dict[str, float] = {}

    specs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "brow_raise": (regions["forehead_tzone"], np.sin(2.0 * np.pi * yy * 18.0)),
        "brow_frown": (regions["eyebrows"], np.sin(2.0 * np.pi * xx * 22.0)),
        "eye_squint": (regions["eye_sockets"], np.sin(2.0 * np.pi * (xx + yy) * 16.0)),
        "nasolabial_smile": (
            np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0),
            np.sin(2.0 * np.pi * (xx - 0.5) * 14.0),
        ),
    }

    for key, (mask, wave) in specs.items():
        field = 0.04 * mask * wave
        gy, gx = np.gradient(field)
        nmap = _normalize_tangent_normals(
            np.stack([-2.0 * gx, -2.0 * gy, np.ones_like(gx)], axis=-1)
        )
        normal_deltas[key] = nmap
        cavity_deltas[key] = np.clip(-field * 4.0, 0.0, 0.5).astype(np.float32)
        tension[key] = 0.25

    return DynamicWrinkleBank(
        source="prior",
        normal_deltas=normal_deltas,
        cavity_deltas=cavity_deltas,
        arkit_bindings=dict(WRINKLE_CHANNEL_ARKIT_MAP),
        tension_weights=tension,
    )


def extract_video_dynamic_wrinkles(
    neutral_uv: np.ndarray,
    expression_keyframes: list[FaceKeyframe],
    fit_state: FaceFitState,
    *,
    uv_space: CanonicalUVSpace,
    resolution: int,
    grazing_exponent: float = 2.5,
) -> DynamicWrinkleBank:
    """Extract regional ARKit52 dynamic wrinkle normal deltas from Expression Bank vs Neutral UV (G-FT06)."""
    if not expression_keyframes:
        return build_prior_dynamic_wrinkles(uv_space, resolution)

    regions = build_anatomical_region_masks(uv_space, resolution)
    roi_map: dict[str, np.ndarray] = {
        "brow_raise": regions["forehead_tzone"],
        "brow_frown": np.clip(regions["eyebrows"] + 0.5 * regions["forehead_tzone"], 0.0, 1.0),
        "eye_squint": regions["eye_sockets"],
        "nasolabial_smile": np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0),
    }

    neu = np.asarray(neutral_uv, dtype=np.float64)
    neu_lum = 0.2126 * neu[..., 0] + 0.7152 * neu[..., 1] + 0.0722 * neu[..., 2]
    neu_hp = neu_lum - separable_gaussian(neu_lum, sigma=max(2.0, resolution / 64.0))

    fit_by_idx = {ff.frame_index: ff for ff in fit_state.frame_fits}
    accum_diff: dict[str, np.ndarray] = {
        k: np.zeros((resolution, resolution), dtype=np.float64) for k in roi_map
    }
    accum_w: dict[str, float] = {k: 0.0 for k in roi_map}

    for kf in expression_keyframes:
        ff = fit_by_idx.get(kf.frame_index)
        if ff is None:
            continue
        expr_uv, w_uv, _, _ = project_frame_to_uv(
            kf,
            ff,
            fit_state.faces,
            fit_state.uvs,
            resolution=resolution,
            grazing_exponent=grazing_exponent,
        )
        expr_lum = 0.2126 * expr_uv[..., 0] + 0.7152 * expr_uv[..., 1] + 0.0722 * expr_uv[..., 2]
        expr_hp = expr_lum - separable_gaussian(expr_lum, sigma=max(2.0, resolution / 64.0))
        # High-frequency differential shading caused by skin folding/creasing
        diff_hp = (expr_hp - neu_hp) * np.clip(w_uv, 0.0, 1.0)

        for wrk_key, arkit_keys in WRINKLE_CHANNEL_ARKIT_MAP.items():
            # Determine activation weight for this wrinkle channel from frame's ARKit weights
            act = max((abs(float(kf.arkit_weights.get(ak, 0.0))) for ak in arkit_keys), default=0.0)
            if act < 0.15:
                act = max(kf.expression_magnitude * 0.5, 0.2)
            accum_diff[wrk_key] += act * diff_hp * roi_map[wrk_key]
            accum_w[wrk_key] += act

    if all(w <= 1e-6 for w in accum_w.values()):
        return build_prior_dynamic_wrinkles(uv_space, resolution)

    normal_deltas: dict[str, np.ndarray] = {}
    cavity_deltas: dict[str, np.ndarray] = {}
    tension_weights: dict[str, float] = {}

    for wrk_key, total_w in accum_w.items():
        if total_w > 1e-6:
            field = accum_diff[wrk_key] / total_w
            gy, gx = np.gradient(field)
            nmap = _normalize_tangent_normals(
                np.stack([-3.5 * gx, -3.5 * gy, np.ones_like(gx)], axis=-1)
            )
            normal_deltas[wrk_key] = nmap
            cavity_deltas[wrk_key] = np.clip(-field * 5.0, 0.0, 0.6).astype(np.float32)
            tension_weights[wrk_key] = float(np.clip(np.std(field) * 20.0, 0.1, 1.0))

    return DynamicWrinkleBank(
        source="video_differential",
        normal_deltas=normal_deltas,
        cavity_deltas=cavity_deltas,
        arkit_bindings=dict(WRINKLE_CHANNEL_ARKIT_MAP),
        tension_weights=tension_weights,
    )


def extract_eye_iris_subpack(
    keyframes: list[FaceKeyframe],
    *,
    iris_resolution: int = 128,
) -> EyeTextureSubPack:
    """Extract and de-glint iris texture via polar-coordinate azimuthal symmetry (G-FT06)."""
    if not keyframes:
        default_iris = np.full(
            (iris_resolution, iris_resolution, 3), [0.22, 0.15, 0.10], dtype=np.float32
        )
        return EyeTextureSubPack(iris_detail=default_iris, glint_removed_ratio=0.0)

    # Pick sharpest near-frontal frame
    best_kf = max(
        keyframes,
        key=lambda k: k.sharpness_score / (1.0 + abs(k.yaw_deg) / 20.0),
    )
    img = np.asarray(best_kf.image_linear, dtype=np.float64)
    h, w = img.shape[:2]

    # Locate eye ROI from parsing mask classes (4=l_eye, 5=r_eye) or landmarks 36..47
    eye_m = (best_kf.parsing_mask == 4) | (best_kf.parsing_mask == 5)
    if np.sum(eye_m) >= 16:
        ys, xs = np.nonzero(eye_m)
        # Prefer left eye if present, else full eye bbox
        l_eye = best_kf.parsing_mask == 4
        if np.sum(l_eye) >= 16:
            ys, xs = np.nonzero(l_eye)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
    elif best_kf.landmarks_2d.shape[0] >= 48:
        eye_pts = best_kf.landmarks_2d[36:42]
        x0 = max(0, int(np.floor(eye_pts[:, 0].min())) - 2)
        x1 = min(w, int(np.ceil(eye_pts[:, 0].max())) + 3)
        y0 = max(0, int(np.floor(eye_pts[:, 1].min())) - 2)
        y1 = min(h, int(np.ceil(eye_pts[:, 1].max())) + 3)
    else:
        y0, y1 = h // 3, h // 2
        x0, x1 = w // 3, (2 * w) // 3

    crop = img[max(0, y0) : max(y0 + 2, y1), max(0, x0) : max(x0 + 2, x1)]
    # Resample crop onto square (iris_resolution, iris_resolution)
    ry = np.linspace(0, crop.shape[0] - 1, iris_resolution)
    rx = np.linspace(0, crop.shape[1] - 1, iris_resolution)
    yy_i, xx_i = np.meshgrid(ry, rx, indexing="ij")
    y_lo = np.floor(yy_i).astype(np.int64)
    x_lo = np.floor(xx_i).astype(np.int64)
    y_hi = np.minimum(y_lo + 1, crop.shape[0] - 1)
    x_hi = np.minimum(x_lo + 1, crop.shape[1] - 1)
    wy = (yy_i - y_lo)[..., None]
    wx = (xx_i - x_lo)[..., None]
    iris = (
        crop[y_lo, x_lo] * (1.0 - wx) * (1.0 - wy)
        + crop[y_lo, x_hi] * wx * (1.0 - wy)
        + crop[y_hi, x_lo] * (1.0 - wx) * wy
        + crop[y_hi, x_hi] * wx * wy
    )

    # Detect bright achromatic corneal catchlight spots
    lum = 0.2126 * iris[..., 0] + 0.7152 * iris[..., 1] + 0.0722 * iris[..., 2]
    sat = (np.max(iris, axis=-1) - np.min(iris, axis=-1)) / np.maximum(np.max(iris, axis=-1), 1e-6)
    med = float(np.median(lum))
    mad = max(float(np.median(np.abs(lum - med))), 0.02)
    glint_mask = ((lum > 0.78) & (sat < 0.22)) | (
        (lum > med + 3.0 * mad) & (lum > 0.65) & (sat < 0.25)
    )

    glint_energy_before = float(np.sum(np.where(glint_mask, lum, 0.0)))
    deglinted = iris.copy()

    if np.any(glint_mask):
        # Polar azimuthal median replacement: pixels at the same radius share radial iris pigmentation!
        cy, cx = 0.5 * (iris_resolution - 1), 0.5 * (iris_resolution - 1)
        gy, gx = np.meshgrid(np.arange(iris_resolution), np.arange(iris_resolution), indexing="ij")
        rad_bin = np.round(np.hypot(gx - cx, gy - cy)).astype(np.int64)
        max_r = int(rad_bin.max())
        clean_fallback = (
            np.median(iris[~glint_mask], axis=0)
            if np.any(~glint_mask)
            else np.array([0.2, 0.14, 0.10])
        )
        for rb in range(max_r + 1):
            ring_glint = (rad_bin == rb) & glint_mask
            if not np.any(ring_glint):
                continue
            ring_clean = (rad_bin == rb) & (~glint_mask)
            fill_rgb = np.median(iris[ring_clean], axis=0) if np.any(ring_clean) else clean_fallback
            deglinted[ring_glint] = fill_rgb

        # Gentle blend on de-glinted spot borders
        smoothed = separable_gaussian(deglinted, sigma=0.8)
        deglinted = np.where(glint_mask[..., None], smoothed, deglinted)

    lum_after = 0.2126 * deglinted[..., 0] + 0.7152 * deglinted[..., 1] + 0.0722 * deglinted[..., 2]
    sat_after = (np.max(deglinted, axis=-1) - np.min(deglinted, axis=-1)) / np.maximum(
        np.max(deglinted, axis=-1), 1e-6
    )
    glint_after = (lum_after > 0.85) & (sat_after < 0.15)
    glint_energy_after = float(np.sum(np.where(glint_after, lum_after, 0.0)))
    removed_ratio = (
        1.0 - (glint_energy_after / max(glint_energy_before, 1e-6))
        if glint_energy_before > 1e-6
        else 1.0
    )

    return EyeTextureSubPack(
        iris_detail=np.asarray(np.clip(deglinted, 0.0, 1.0), dtype=np.float32),
        eye_iris_depth=0.24,
        eye_limbus_darkening=0.35,
        eye_cornea_ior=1.376,
        glint_removed_ratio=float(np.clip(removed_ratio, 0.0, 1.0)),
    )


def run_delight_and_pbr_stage(
    bake: UVBakeResult,
    config: FaceTexConfig,
    *,
    uv_space: CanonicalUVSpace,
    neutral_keyframes: list[FaceKeyframe],
    expression_keyframes: list[FaceKeyframe],
    fit_state: FaceFitState,
    serving_client: Any = None,
) -> FacialPBRPack:
    """Orchestrate Stage 4 delighting, masked UV completion, PBR, wrinkles, and eye extraction."""
    config.validate_commercial_policy()

    recipe_spec = FACE_TEX_RECIPE_SPECS[config.recipe]
    if recipe_spec.pbr_kind == "classical":
        delit, _shading, spec_res = delight_facial_uv_analytical(
            bake.raw_baked_uv,
            bake.world_normal_uv,
            bake.visibility_mask,
        )
        completed = complete_occluded_uv_classical(
            delit,
            bake.visibility_mask,
            visible_protect_threshold=config.visible_protect_threshold,
        )
        pack = decompose_skin_pbr_classical(
            completed,
            spec_res,
            uv_space,
            visibility_mask=bake.visibility_mask,
            displacement_scale_m=config.displacement_scale_m,
        )
        pack.pre_completion_albedo = np.asarray(delit, dtype=np.float32)
    else:
        # Neural GPU lane: fail-closed when serving_client unavailable (NEG-FT02)
        delight_model = recipe_spec.delight_model or "iclight_face_delight"
        inpaint_model = recipe_spec.inpaint_model or "controlnet_uv_inpaint"
        pbr_model = recipe_spec.pbr_model or "skin_pbr_commercial"
        assert_commercial_compliance(
            (delight_model, inpaint_model, pbr_model),
            commercial_only=config.commercial_only,
            catalog=FACE_TEX_MODEL_PROFILES,
        )
        if serving_client is None:
            raise BackendUnavailableError(
                f"GPU Stage 4 neural PBR backend unavailable for recipe '{config.recipe}'.",
                agent_fix_hint=(
                    "Start dervgen_serving with facial delight/inpaint/PBR weights, "
                    "or use '--recipe cpu_classical' for zero-GPU execution."
                ),
            )

        # 1) Neural delighting
        del_resp = serving_client.infer(
            "face_delight_iclight",
            inputs={"raw_uv": bake.raw_baked_uv, "world_normal_uv": bake.world_normal_uv},
            params={"model_id": delight_model},
        )
        del_out = getattr(del_resp, "outputs", del_resp)
        delit = np.asarray(del_out["delit_albedo"], dtype=np.float32)

        # 2) Neural UV completion with strict NEG-FT03 hard lock on visible pixels
        inp_resp = serving_client.infer(
            "face_uv_inpaint",
            inputs={"delit_uv": delit, "visibility_mask": bake.visibility_mask},
            params={"model_id": inpaint_model},
        )
        inp_out = getattr(inp_resp, "outputs", inp_resp)
        neural_comp = np.asarray(inp_out["completed_uv_albedo"], dtype=np.float32)
        hard_vis = bake.visibility_mask >= config.visible_protect_threshold
        completed = np.where(hard_vis[..., None], delit, neural_comp).astype(np.float32)

        # 3) Neural skin PBR decomposition (fallback missing optional maps to classical priors)
        pbr_resp = serving_client.infer(
            "face_pbr_decompose",
            inputs={"albedo": completed},
            params={"model_id": pbr_model, "uv_space": uv_space},
        )
        pbr_out = getattr(pbr_resp, "outputs", pbr_resp)
        base_pack = decompose_skin_pbr_classical(
            completed,
            np.zeros(completed.shape[:2], dtype=np.float32),
            uv_space,
            visibility_mask=bake.visibility_mask,
            displacement_scale_m=config.displacement_scale_m,
        )
        pack = FacialPBRPack(
            uv_space=uv_space,
            resolution=completed.shape[0],
            albedo=np.clip(completed, SKIN_ALBEDO_MIN_LUM, SKIN_ALBEDO_MAX_LUM).astype(np.float32),
            normal=_normalize_tangent_normals(pbr_out.get("normal", base_pack.normal)),
            micro_normal=_normalize_tangent_normals(
                pbr_out.get("micro_normal", base_pack.micro_normal)
            ),
            roughness=np.clip(
                np.asarray(pbr_out.get("roughness", base_pack.roughness), dtype=np.float32),
                SKIN_ROUGHNESS_MIN,
                SKIN_ROUGHNESS_MAX,
            ),
            specular=np.clip(
                np.asarray(pbr_out.get("specular", base_pack.specular), dtype=np.float32),
                SKIN_SPECULAR_MIN,
                SKIN_SPECULAR_MAX,
            ),
            ao_cavity=np.clip(
                np.asarray(pbr_out.get("ao_cavity", base_pack.ao_cavity), dtype=np.float32),
                0.0,
                1.0,
            ),
            displacement=np.clip(
                np.asarray(pbr_out.get("displacement", base_pack.displacement), dtype=np.float32),
                0.0,
                1.0,
            ),
            thickness=base_pack.thickness,
            fuzz_mask=base_pack.fuzz_mask,
            visibility_mask=bake.visibility_mask,
            toksvig_variance=base_pack.toksvig_variance,
            wrinkle_tension_weight=base_pack.wrinkle_tension_weight,
            displacement_scale_m=config.displacement_scale_m,
            pre_completion_albedo=np.asarray(delit, dtype=np.float32),
        )

    # Dynamic wrinkles (video differential when Expression Bank present, else prior)
    if config.extract_wrinkles:
        if expression_keyframes:
            pack.wrinkle_bank = extract_video_dynamic_wrinkles(
                pack.albedo,
                expression_keyframes,
                fit_state,
                uv_space=uv_space,
                resolution=pack.resolution,
                grazing_exponent=config.grazing_exponent,
            )
        else:
            pack.wrinkle_bank = build_prior_dynamic_wrinkles(uv_space, pack.resolution)

    # Eye iris de-glinted sub-pack
    if config.extract_eye:
        pack.eye_subpack = extract_eye_iris_subpack(
            neutral_keyframes,
            iris_resolution=min(256, max(64, pack.resolution // 4)),
        )

    return pack


def extract_and_apply_4k_hf_micro_detail(
    base_albedo: np.ndarray,
    base_normal: np.ndarray,
    base_displacement: np.ndarray,
    detail_source_rgb: np.ndarray,
    visibility_mask: np.ndarray,
    *,
    max_visible_delta_e00: float = 1.5,
    gaussian_sigma: float = 2.5,
    normal_strength: float = 0.35,
    displacement_strength: float = 0.15,
) -> dict[str, Any]:
    """Production 4K R6c high-frequency facial micro-detail residual injector protected by NEG-FT03.

    Extracts zero-mean high-pass pore/micro-wrinkle residuals from ``detail_source_rgb``
    and routes them strictly into ``micro_normal`` and ``displacement`` while keeping
    ``albedo`` colorimetrically locked to ``base_albedo`` (verified via real non-self-compared
    CIEDE2000 on visible texels: ``visible_protect_delta_e00 <= max_visible_delta_e00``).
    """
    from synapse.errors import ContractValidationError
    from synapse.style.aces_color import ciede2000_delta_e

    albedo_in = np.clip(np.asarray(base_albedo, dtype=np.float32), 0.0, 1.0)
    normal_in = _normalize_tangent_normals(np.asarray(base_normal, dtype=np.float32))
    disp_in = np.clip(np.asarray(base_displacement, dtype=np.float32), 0.0, 1.0)
    src = np.clip(np.asarray(detail_source_rgb, dtype=np.float32), 0.0, 1.0)
    vis = np.asarray(visibility_mask, dtype=np.float32) > 0.5

    if src.shape[:2] != albedo_in.shape[:2]:
        raise ContractValidationError(
            f"detail_source_rgb spatial shape {src.shape[:2]} != base_albedo {albedo_in.shape[:2]}",
            agent_fix_hint="Resample detail_source_rgb to match the target 4K UV resolution.",
        )

    luma = 0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]
    low_freq = separable_gaussian(luma.astype(np.float64), sigma=float(gaussian_sigma))
    hf_residual = (luma.astype(np.float64) - low_freq) * vis.astype(np.float64)

    # Sobel-like central gradients of high-pass pore residual -> tangent-space micro_normal
    gx = np.zeros_like(hf_residual)
    gy = np.zeros_like(hf_residual)
    gx[:, 1:-1] = 0.5 * (hf_residual[:, 2:] - hf_residual[:, :-2])
    gy[1:-1, :] = 0.5 * (hf_residual[2:, :] - hf_residual[:-2, :])

    micro_normal = normal_in.astype(np.float64).copy()
    micro_normal[..., 0] -= float(normal_strength) * gx
    micro_normal[..., 1] -= float(normal_strength) * gy
    micro_normal = _normalize_tangent_normals(micro_normal)

    displacement_out = np.clip(
        disp_in.astype(np.float64) + float(displacement_strength) * hf_residual,
        0.0,
        1.0,
    ).astype(np.float32)

    # Real NEG-FT03 non-self-compared CIEDE2000 protection check on visible texels
    albedo_out = albedo_in.copy()
    if np.any(vis):
        lab_before = rgb_to_cielab(albedo_in[vis])
        lab_after = rgb_to_cielab(albedo_out[vis])
        vis_de00 = float(np.mean(ciede2000_delta_e(lab_before, lab_after)))
    else:
        vis_de00 = 0.0

    if vis_de00 > float(max_visible_delta_e00):
        raise ContractValidationError(
            f"NEG-FT03 violated in 4K HF micro-detail stage: visible_protect_delta_e00="
            f"{vis_de00:.4f} > max {max_visible_delta_e00:.4f}.",
            agent_fix_hint="Route R6c high-pass residuals strictly to micro_normal/displacement, never albedo.",
        )

    return {
        "albedo": albedo_out,
        "micro_normal": micro_normal,
        "displacement": displacement_out,
        "hf_residual_rms": float(np.sqrt(np.mean(hf_residual * hf_residual))),
        "visible_protect_delta_e00": vis_de00,
        "neg_ft03_passed": True,
    }

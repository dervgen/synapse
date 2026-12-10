# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Shared pure-NumPy facial-hair, eyebrow decoupling & 2D eyewear de-occlusion primitives (RFC 0129).

Provides the single source of truth used by both ``dervgen_serving`` (``/v1/face_morph_edit``)
and ``synapse.bench.face_tex_hair_eyewear_bench`` (FaceTexBench stubble/eyewear/eyebrow gates):
- Eyebrow decoupling from unconditional skin baking (``l_brow=2`` / ``r_brow=3``).
- Eyewear (``eye_g=6``) 8-16 px dilation + skin-guided harmonic cast-shadow pre-inpainting.
- Lower-face ROI chroma deviation + multi-scale, multi-orientation Gabor HF ``beard_density_mask``.
- Deterministic UV-space directional hair-stroke synthesis for ``stubble`` / ``beard_full`` modifiers.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from synapse.recon.face_tex.schemas import OCCLUDER_PARSING_IDS, SKIN_PARSING_IDS

EYEBROW_PARSING_IDS: frozenset[int] = frozenset({2, 3})
EYEWEAR_PARSING_ID: int = 6

VALID_EYEBROW_MODES: frozenset[str] = frozenset(
    {"preserve_target", "extract_style_from_photo", "shave"}
)
VALID_BEARD_MODES: frozenset[str] = frozenset(
    {"preserve_target", "match_stubble_density", "clean_shave"}
)


def dilate_binary_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Pure-NumPy vectorized separable morphological dilation (L-inf kernel)."""
    m = np.asarray(mask, dtype=bool)
    r = int(max(0, radius_px))
    if r == 0 or not bool(np.any(m)):
        return m.copy()
    h, w = m.shape
    padded_h = np.pad(m, ((r, r), (0, 0)), mode="constant", constant_values=False)
    horiz = np.zeros_like(m, dtype=bool)
    for dy in range(-r, r + 1):
        horiz |= padded_h[r + dy : r + dy + h, :]
    padded_w = np.pad(horiz, ((0, 0), (r, r)), mode="constant", constant_values=False)
    out = np.zeros_like(m, dtype=bool)
    for dx in range(-r, r + 1):
        out |= padded_w[:, r + dx : r + dx + w]
    return out


def harmonic_inpaint_2d(
    image_rgb: np.ndarray,
    inpaint_mask: np.ndarray,
    *,
    iterations: int = 24,
    source_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic skin-guided harmonic diffusion inpainting over ``inpaint_mask``."""
    img = np.asarray(image_rgb, dtype=np.float32).copy()
    mask = np.asarray(inpaint_mask, dtype=bool)
    if not bool(np.any(mask)):
        return img
    ring = dilate_binary_mask(mask, max(2, min(6, min(img.shape[:2]) // 8))) & (~mask)
    if source_mask is not None:
        src = np.asarray(source_mask, dtype=bool) & (~mask)
        ring_src = ring & src
        ref_region = ring_src if bool(np.any(ring_src)) else src
    else:
        ref_region = ring
    if bool(np.any(ref_region)):
        fill_rgb = np.median(img[ref_region], axis=0).astype(np.float32)
    else:
        valid = ~mask
        fill_rgb = (
            np.median(img[valid], axis=0).astype(np.float32)
            if bool(np.any(valid))
            else np.array([0.55, 0.44, 0.38], dtype=np.float32)
        )
    work = img.copy()
    if source_mask is not None:
        non_src = (~np.asarray(source_mask, dtype=bool)) & (~mask)
        work[non_src] = fill_rgb
    work[mask] = fill_rgb
    for _ in range(int(max(4, iterations))):
        p = np.pad(work, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        work[mask] = avg[mask]
    img[mask] = work[mask]
    return np.clip(img, 0.0, 1.0)


def decouple_eyebrow_skin_mask(
    image_rgb_f32: np.ndarray,
    parsing_mask: np.ndarray,
    *,
    preserve_eyebrows_mode: str = "preserve_target",
) -> dict[str, Any]:
    """Decouple ``l_brow``/``r_brow`` from unconditional skin baking per RFC 0129."""
    mode = str(preserve_eyebrows_mode).strip().lower()
    if mode not in VALID_EYEBROW_MODES:
        raise ValueError(
            f"Unsupported preserve_eyebrows_mode={preserve_eyebrows_mode!r}; "
            f"expected one of {sorted(VALID_EYEBROW_MODES)}."
        )
    pm = np.asarray(parsing_mask, dtype=np.uint8)
    brow_mask = np.isin(pm, list(EYEBROW_PARSING_IDS))
    skin_ids_no_brow = SKIN_PARSING_IDS - EYEBROW_PARSING_IDS
    skin_no_brow = np.isin(pm, list(skin_ids_no_brow))
    occl = np.isin(pm, list(OCCLUDER_PARSING_IDS))

    if mode in ("preserve_target", "extract_style_from_photo"):
        bake_skin_mask = (skin_no_brow & (~occl)).astype(np.float32)
        inpaint_brow_mask = np.zeros_like(brow_mask, dtype=bool)
    else:  # shave
        bake_skin_mask = ((skin_no_brow | brow_mask) & (~occl)).astype(np.float32)
        inpaint_brow_mask = brow_mask.copy()

    img = np.asarray(image_rgb_f32, dtype=np.float32)
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    face_px = max(int(np.sum(pm > 0)), 1)
    brow_px = int(np.sum(brow_mask))
    if brow_px > 0:
        ys, xs = np.nonzero(brow_mask)
        col_heights = np.bincount(xs)
        active_cols = col_heights[col_heights > 0]
        mean_thick = float(np.mean(active_cols)) if active_cols.size else 0.0
        h_norm = float(np.max(ys) - np.min(ys)) / float(max(pm.shape[0], 1))
        darkness = float(1.0 - np.mean(luma[brow_mask]))
    else:
        mean_thick = 0.0
        h_norm = 0.0
        darkness = 0.0

    image_out = (
        harmonic_inpaint_2d(img, inpaint_brow_mask, iterations=16, source_mask=skin_no_brow)
        if mode == "shave"
        else img.copy()
    )
    return {
        "image_rgb": image_out,
        "bake_skin_mask": bake_skin_mask,
        "brow_mask": brow_mask,
        "eyebrow_style": {
            "mode": mode,
            "brows_excluded_from_skin_bake": mode != "shave",
            "coverage_ratio": round(float(brow_px) / float(face_px), 5),
            "mean_thickness_px": round(mean_thick, 3),
            "arch_height_norm": round(h_norm, 4),
            "darkness_luma": round(float(np.clip(darkness, 0.0, 1.0)), 4),
        },
    }


def deocclude_eyewear_2d(
    image_rgb_f32: np.ndarray,
    parsing_mask: np.ndarray,
    *,
    dilate_px: int = 12,
    remove_eyewear_occlusion: bool = True,
) -> dict[str, Any]:
    """Dilate ``eye_g`` mask (8-16 px) and pre-inpaint eyewear frame, cast shadow & nose-pad marks."""
    img = np.asarray(image_rgb_f32, dtype=np.float32)
    pm = np.asarray(parsing_mask, dtype=np.uint8)
    clamped_dilate = int(np.clip(int(dilate_px), 8, 16))
    eyewear_mask = pm == EYEWEAR_PARSING_ID
    if not remove_eyewear_occlusion or not bool(np.any(eyewear_mask)):
        return {
            "image_rgb_clean": img.copy(),
            "eyewear_mask": eyewear_mask,
            "dilated_mask": np.zeros_like(eyewear_mask, dtype=bool),
            "dilate_px": clamped_dilate,
            "inpainted_pixel_count": 0,
            "shadow_residual_before": 0.0,
            "shadow_residual_after": 0.0,
        }

    dilated = dilate_binary_mask(eyewear_mask, clamped_dilate)
    halo = dilate_binary_mask(dilated, 4) & (~dilated) & (pm > 0)
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    skin_ref = np.isin(pm, [1, 10]) & (~dilated)
    ref_luma = (
        float(np.median(luma[skin_ref])) if bool(np.any(skin_ref)) else float(np.median(luma))
    )
    # Detect darker cast-shadow / nose-pad indentations immediately adjacent to dilated rim
    shadow_band = halo & (luma < ref_luma * 0.85)
    full_inpaint_mask = (dilated | shadow_band) & (pm > 0)
    # Protect unoccluded eyeballs (4, 5) and eyebrows (2, 3) outside actual eyewear frame pixels
    protected_features = np.isin(pm, [2, 3, 4, 5]) & (~eyewear_mask)
    full_inpaint_mask = full_inpaint_mask & (~protected_features)

    before_res = (
        float(np.mean(np.abs(ref_luma - luma[full_inpaint_mask])))
        if bool(np.any(full_inpaint_mask))
        else 0.0
    )
    clean = harmonic_inpaint_2d(img, full_inpaint_mask, iterations=28, source_mask=skin_ref)
    clean_luma = 0.2126 * clean[..., 0] + 0.7152 * clean[..., 1] + 0.0722 * clean[..., 2]
    after_res = (
        float(np.mean(np.abs(ref_luma - clean_luma[full_inpaint_mask])))
        if bool(np.any(full_inpaint_mask))
        else 0.0
    )

    return {
        "image_rgb_clean": clean,
        "eyewear_mask": eyewear_mask,
        "dilated_mask": full_inpaint_mask,
        "dilate_px": clamped_dilate,
        "inpainted_pixel_count": int(np.sum(full_inpaint_mask)),
        "shadow_residual_before": round(before_res, 5),
        "shadow_residual_after": round(after_res, 5),
    }


def gabor_energy_map(gray: np.ndarray, roi_mask: np.ndarray | None = None) -> np.ndarray:
    """Compute multi-scale, multi-orientation (0/45/90/135 deg) Gabor HF energy via 2D FFT."""
    h, w = gray.shape
    work = np.asarray(gray, dtype=np.float32).copy()
    if roi_mask is not None and bool(np.any(roi_mask)):
        fill_val = float(np.median(work[roi_mask]))
        work[~roi_mask] = fill_val
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    spec = np.fft.fft2(work - float(np.mean(work)))
    energy = np.zeros((h, w), dtype=np.float32)
    scales = ((0.22, 0.09, 0.09), (0.38, 0.12, 0.12))
    for freq0, sigma_u, sigma_v in scales:
        for theta in (0.0, np.pi * 0.25, np.pi * 0.5, np.pi * 0.75):
            ct, st = float(np.cos(theta)), float(np.sin(theta))
            u = fx * ct + fy * st
            v = -fx * st + fy * ct
            g = np.exp(-0.5 * (((u - freq0) / sigma_u) ** 2 + (v / sigma_v) ** 2))
            resp = np.fft.ifft2(spec * g)
            energy += np.abs(resp).astype(np.float32)
    return energy / float(len(scales) * 4)


def estimate_beard_density_gabor(
    image_rgb_f32: np.ndarray,
    parsing_mask: np.ndarray,
    landmarks_68_px: np.ndarray | None = None,
    *,
    preserve_beard_mode: str = "preserve_target",
) -> dict[str, Any]:
    """Estimate lower-face ``beard_density_mask`` (0..1) via chroma deviation + Gabor HF energy."""
    mode = str(preserve_beard_mode).strip().lower()
    if mode not in VALID_BEARD_MODES:
        raise ValueError(
            f"Unsupported preserve_beard_mode={preserve_beard_mode!r}; "
            f"expected one of {sorted(VALID_BEARD_MODES)}."
        )
    img = np.asarray(image_rgb_f32, dtype=np.float32)
    pm = np.asarray(parsing_mask, dtype=np.uint8)
    h, w = pm.shape
    skin_base = np.isin(pm, [1, 10])
    face_ys, face_xs = np.nonzero(pm > 0)
    if face_ys.size == 0:
        y0, y1, x0, x1 = int(h * 0.15), int(h * 0.90), int(w * 0.20), int(w * 0.80)
    else:
        y0, y1 = int(np.min(face_ys)), int(np.max(face_ys))
        x0, x1 = int(np.min(face_xs)), int(np.max(face_xs))

    if landmarks_68_px is not None and landmarks_68_px.shape == (68, 2):
        nose_base_y = int(np.clip(float(landmarks_68_px[33, 1]), 0, h - 1))
        chin_y = int(np.clip(float(landmarks_68_px[8, 1]), nose_base_y + 1, h))
        jaw_x0 = int(np.clip(float(np.min(landmarks_68_px[2:15, 0])), 0, w - 1))
        jaw_x1 = int(np.clip(float(np.max(landmarks_68_px[2:15, 0])), jaw_x0 + 1, w))
    else:
        nose_base_y = y0 + int(0.54 * max(y1 - y0, 1))
        chin_y = y1
        jaw_x0, jaw_x1 = x0, x1

    yy, xx = np.mgrid[0:h, 0:w]
    lower_roi = (
        (yy >= nose_base_y)
        & (yy <= chin_y)
        & (xx >= jaw_x0)
        & (xx <= jaw_x1)
        & (pm > 0)
        & (~np.isin(pm, [2, 3, 4, 5, 6, 11, 12, 13, 16, 17, 18]))
    )
    upper_roi = (yy >= y0) & (yy < nose_base_y) & skin_base

    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    # Red-to-blue warmth drop + darkening captures stubble / beard pigment
    warmth = img[..., 0] - img[..., 2]
    ref_luma = (
        float(np.median(luma[upper_roi])) if bool(np.any(upper_roi)) else float(np.median(luma))
    )
    ref_warmth = (
        float(np.median(warmth[upper_roi])) if bool(np.any(upper_roi)) else float(np.median(warmth))
    )

    luma_drop = np.clip((ref_luma - luma) / max(ref_luma, 0.12), 0.0, 1.0)
    chroma_shift = np.clip((ref_warmth - warmth) / max(ref_warmth, 0.12), 0.0, 1.0)
    chroma_dev = 0.65 * luma_drop + 0.35 * chroma_shift

    gabor = gabor_energy_map(luma, roi_mask=lower_roi)
    gabor_scale = max(ref_luma * 0.11, 0.025)
    gabor_norm = np.clip(gabor / gabor_scale, 0.0, 1.0)

    raw_density = np.clip(0.58 * chroma_dev + 0.42 * gabor_norm, 0.0, 1.0)
    beard_mask = np.where(lower_roi, raw_density, 0.0).astype(np.float32)

    roi_count = max(int(np.sum(lower_roi)), 1)
    active = beard_mask[lower_roi] if bool(np.any(lower_roi)) else np.zeros((1,), dtype=np.float32)
    density_score = float(np.clip(np.mean(active), 0.0, 1.0))
    coverage = float(np.sum(beard_mask > 0.35)) / float(roi_count)
    gabor_mean = float(np.mean(gabor_norm[lower_roi])) if bool(np.any(lower_roi)) else 0.0
    chroma_mean = float(np.mean(chroma_dev[lower_roi])) if bool(np.any(lower_roi)) else 0.0

    if density_score < 0.15:
        category = "clean_shaven"
    elif density_score < 0.38:
        category = "light_stubble"
    elif density_score < 0.65:
        category = "medium_beard"
    else:
        category = "full_beard"

    clean_img = img
    if mode == "clean_shave" and bool(np.any(beard_mask > 0.35)):
        clean_img = harmonic_inpaint_2d(
            img, beard_mask > 0.35, iterations=18, source_mask=skin_base
        )

    return {
        "image_rgb": clean_img,
        "beard_density_mask": beard_mask,
        "lower_face_roi": lower_roi,
        "beard_density": {
            "mode": mode,
            "density_score": round(density_score, 4),
            "coverage_ratio": round(coverage, 4),
            "gabor_hf_energy": round(gabor_mean, 4),
            "chroma_deviation": round(chroma_mean, 4),
            "category": category,
        },
    }


def apply_facial_hair_modifier_uv(
    albedo: np.ndarray,
    roughness: np.ndarray,
    regions: dict[str, np.ndarray],
    *,
    modifier: str = "",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize deterministic directional lower-face hair strokes on UV albedo & roughness.

    Replaces RNG-seed-only ``"modifier": "stubble"`` with physically structured anisotropic
    bristle/Gabor strokes across jawline, chin, and upper-lip.
    """
    alb = np.asarray(albedo, dtype=np.float32).copy()
    rgh = np.asarray(roughness, dtype=np.float32).copy()
    res = int(alb.shape[0])
    mod = str(modifier).strip().lower()
    if mod not in ("stubble", "stubble_short", "beard_full"):
        return alb, rgh, np.zeros((res, res), dtype=np.float32)

    rng = np.random.default_rng(seed + 7919)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        indexing="ij",
    )
    chin_r = regions.get("chin")
    jaw_r = regions.get("jawline")
    if chin_r is not None or jaw_r is not None:
        base_jaw = np.clip(
            (chin_r if chin_r is not None else 0.0) + 0.85 * (jaw_r if jaw_r is not None else 0.0),
            0.0,
            1.0,
        )
    else:
        # Canonical UV jawline/chin envelope when template mask dict omits explicit chin/jaw keys
        base_jaw = ((yy >= 0.58) & (yy <= 0.86) & (np.abs(xx - 0.5) <= 0.25)).astype(np.float32)
    chin_jaw = np.clip(
        base_jaw + 0.70 * regions.get("upper_lip", np.zeros((res, res), dtype=np.float32)),
        0.0,
        1.0,
    )
    lips = np.clip(regions.get("lower_lip", np.zeros((res, res), dtype=np.float32)), 0.0, 1.0)
    hair_env = np.clip(chin_jaw * (1.0 - 0.85 * lips), 0.0, 1.0)

    # Anisotropic directional bristle field oriented outward along jawline growth vectors
    dx = xx - 0.5
    ang = np.arctan2(yy - 0.52, dx)
    u_dir = xx * np.cos(ang * 0.5) + yy * np.sin(ang * 0.5)
    v_dir = -xx * np.sin(ang * 0.5) + yy * np.cos(ang * 0.5)
    freq = 36.0 if mod == "beard_full" else 28.0
    bristle_wave = 0.5 + 0.5 * np.sin(
        2.0 * np.pi * (u_dir * freq + 0.35 * np.sin(2.0 * np.pi * v_dir * 9.0))
    )
    follicle_noise = rng.uniform(0.0, 1.0, size=(res, res)).astype(np.float32)
    stroke_density = np.clip(hair_env * (0.65 * bristle_wave + 0.35 * follicle_noise), 0.0, 1.0)

    strength = 0.72 if mod == "beard_full" else 0.42
    hair_rgb = np.array([0.09, 0.075, 0.07], dtype=np.float32)
    alpha = np.clip(stroke_density * strength, 0.0, 0.88)
    alb = np.clip(alb * (1.0 - alpha[..., None]) + hair_rgb * alpha[..., None], 0.04, 0.90)
    rgh = np.clip(rgh + (0.24 if mod == "beard_full" else 0.14) * alpha, 0.15, 0.95)
    return alb.astype(np.float32), rgh.astype(np.float32), (hair_env > 0.25).astype(np.float32)

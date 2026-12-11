# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""3-layer cosmetics vs. bare-skin spectral/chroma decoupler (SYN-RFC-0083 §2.3)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from synapse.errors import ContractValidationError, QualityGateError
from synapse.recon.gravity_dermal.contracts import (
    MakeupDecoupleConfig,
    MakeupDecouplePack,
    MakeupLayerMeta,
)

# Canonical Fitzpatrick I-VI reference sRGB skin anchors (strictly for deterministic test/bench synthesis)
FITZPATRICK_SKIN_RGB: dict[int, tuple[float, float, float]] = {
    1: (0.88, 0.74, 0.66),
    2: (0.81, 0.65, 0.55),
    3: (0.71, 0.54, 0.43),
    4: (0.57, 0.40, 0.30),
    5: (0.41, 0.27, 0.19),
    6: (0.26, 0.17, 0.13),
}


def _box_blur_2d(img: NDArray[np.float32], radius: int = 2) -> NDArray[np.float32]:
    """Separable edge-padded box blur in pure NumPy."""
    if radius <= 0:
        return img.copy()
    k = 2 * radius + 1
    out = np.asarray(img, dtype=np.float32)
    # Horizontal pass
    pad_x = np.pad(out, ((0, 0), (radius, radius)) + ((0, 0),) * (out.ndim - 2), mode="edge")
    csum_x = np.cumsum(pad_x, axis=1, dtype=np.float64)
    zeros_x = np.zeros((pad_x.shape[0], 1, *pad_x.shape[2:]), dtype=np.float64)
    csum_x = np.concatenate([zeros_x, csum_x], axis=1)
    tmp = (csum_x[:, k:] - csum_x[:, :-k]) / float(k)
    # Vertical pass
    pad_y = np.pad(tmp, ((radius, radius), (0, 0)) + ((0, 0),) * (out.ndim - 2), mode="edge")
    csum_y = np.cumsum(pad_y, axis=0, dtype=np.float64)
    zeros_y = np.zeros((1, pad_y.shape[1], *pad_y.shape[2:]), dtype=np.float64)
    csum_y = np.concatenate([zeros_y, csum_y], axis=0)
    res = (csum_y[k:, :] - csum_y[:-k, :]) / float(k)
    return res.astype(np.float32)


def composite_makeup_layers(
    bare_skin_rgb: NDArray[np.float32],
    foundation_rgba: NDArray[np.float32],
    eye_makeup_rgba: NDArray[np.float32],
    lipstick_rgba: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Alpha-composite foundation -> eye_makeup -> lipstick over bare skin."""
    cur = np.clip(np.asarray(bare_skin_rgb, dtype=np.float32), 0.0, 1.0)
    for layer in (foundation_rgba, eye_makeup_rgba, lipstick_rgba):
        a = np.clip(layer[..., 3:4], 0.0, 1.0)
        rgb = np.clip(layer[..., :3], 0.0, 1.0)
        cur = rgb * a + cur * (1.0 - a)
    return np.clip(cur, 0.0, 1.0).astype(np.float32)


def compute_psnr_db(img_a: NDArray[np.float32], img_b: NDArray[np.float32]) -> float:
    """Compute image PSNR in dB for float32 RGB arrays in ``[0, 1]``."""
    diff = np.asarray(img_a, dtype=np.float64) - np.asarray(img_b, dtype=np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def _relative_chroma(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    """Scale-invariant chromaticity vector ``rgb / (sum(rgb) + eps)``."""
    s = np.sum(rgb, axis=-1, keepdims=True) + 1e-5
    return (rgb / s).astype(np.float32)


def decouple_makeup_layers(
    observed_rgb: NDArray[np.float32],
    *,
    lip_mask: NDArray[np.bool_],
    eye_mask: NDArray[np.bool_],
    foundation_mask: NDArray[np.bool_],
    bare_ref_mask: NDArray[np.bool_],
    config: MakeupDecoupleConfig | None = None,
    expect_bare_skin: bool = False,
    raise_on_quality_fail: bool = False,
) -> MakeupDecouplePack:
    """Decompose observed facial RGB into bare skin + 3 RGBA cosmetics layers (SYN-RFC-0083 §2.3).

    Uses subject-relative chromaticity and high-frequency pore statistics from ``bare_ref_mask``
    so Fitzpatrick I-VI dark skin and natural skin tones never trigger false-positive stripping.
    """
    cfg = config or MakeupDecoupleConfig()
    obs = np.asarray(observed_rgb, dtype=np.float32)
    if obs.ndim != 3 or obs.shape[2] != 3 or not np.all(np.isfinite(obs)):
        raise ContractValidationError(
            "observed_rgb must be finite float32 (H, W, 3).",
            agent_fix_hint="Provide an (H, W, 3) RGB texture normalized to [0, 1].",
        )
    obs = np.clip(obs, 0.0, 1.0)
    h, w, _ = obs.shape
    for name, m in (
        ("lip_mask", lip_mask),
        ("eye_mask", eye_mask),
        ("foundation_mask", foundation_mask),
        ("bare_ref_mask", bare_ref_mask),
    ):
        if m.shape != (h, w):
            raise ContractValidationError(
                f"{name} shape {m.shape} != observed_rgb spatial shape {(h, w)}.",
                agent_fix_hint="Provide boolean masks matching observed_rgb (H, W).",
            )

    bare_ref = np.asarray(bare_ref_mask, dtype=np.bool_)
    if not np.any(bare_ref):
        raise ContractValidationError(
            "bare_ref_mask must contain at least one reference bare-skin pixel.",
            agent_fix_hint="Supply a non-empty bare_ref_mask (e.g. forehead/neck reference zone).",
        )

    lip_m = np.asarray(lip_mask, dtype=np.bool_)
    eye_m = np.asarray(eye_mask, dtype=np.bool_)
    fnd_m = np.asarray(foundation_mask, dtype=np.bool_)

    # Subject-relative bare skin statistics (Fitzpatrick-invariant)
    ref_pixels = obs[bare_ref]
    skin_mean = np.mean(ref_pixels, axis=0).astype(np.float32)  # (3,)
    skin_std = np.std(ref_pixels, axis=0).astype(np.float32) + 1e-4
    skin_lum = float(0.299 * skin_mean[0] + 0.587 * skin_mean[1] + 0.114 * skin_mean[2])
    skin_chroma = _relative_chroma(skin_mean[None, None, :])[0, 0]

    # High-frequency micro-pore residual on reference zone vs entire image
    obs_low = _box_blur_2d(obs, radius=2)
    obs_hf = obs - obs_low
    obs_hf_energy = np.sqrt(np.mean(obs_hf * obs_hf, axis=-1) + 1e-10).astype(np.float32)

    obs_chroma = _relative_chroma(obs)
    obs_lum = (0.299 * obs[..., 0] + 0.587 * obs[..., 1] + 0.114 * obs[..., 2]).astype(np.float32)
    chroma_dist = np.linalg.norm(obs_chroma - skin_chroma[None, None, :], axis=-1).astype(
        np.float32
    )
    rel_lum_ratio = (obs_lum / max(skin_lum, 0.05)).astype(np.float32)

    bare_skin = obs.copy()
    lipstick_rgba = np.zeros((h, w, 4), dtype=np.float32)
    eye_makeup_rgba = np.zeros((h, w, 4), dtype=np.float32)
    foundation_rgba = np.zeros((h, w, 4), dtype=np.float32)

    # 1) Lipstick separation inside lip_mask:
    # Natural bare lips have mild redness shift (~0.04..0.06 chroma_dist); lipstick adds stronger chroma or pigment shift
    natural_lip_rgb = np.clip(
        skin_mean * np.array([1.02, 0.85, 0.84], dtype=np.float32), 0.02, 0.98
    )
    nat_lip_chroma = _relative_chroma(natural_lip_rgb[None, None, :])[0, 0]
    lip_chroma_delta = np.linalg.norm(obs_chroma - nat_lip_chroma[None, None, :], axis=-1)
    lip_rgb_delta = np.linalg.norm(obs - natural_lip_rgb[None, None, :], axis=-1)
    # Require clear excess above natural lip mucosa + subject variance
    lip_thresh = max(0.055, float(np.linalg.norm(skin_std)) * 1.8)
    lip_excess = np.maximum(0.0, lip_chroma_delta - 0.045) + 0.6 * np.maximum(
        0.0, lip_rgb_delta - lip_thresh
    )
    lip_alpha = np.where(lip_m, np.clip(lip_excess * 3.2, 0.0, 0.92), 0.0).astype(np.float32)
    lip_alpha = np.where(lip_alpha < 0.08, 0.0, lip_alpha).astype(np.float32)
    if np.any(lip_alpha > 0.0):
        # Preserve exact observed color under alpha compositing: obs = a*pigment + (1-a)*bare
        bare_lip_target = np.clip(natural_lip_rgb[None, None, :] + 0.35 * obs_hf, 0.0, 1.0).astype(
            np.float32
        )
        active = lip_alpha > 0.0
        a_exp = lip_alpha[..., None]
        # Solve exact pigment RGB clamped to [0, 1], then adjust bare_skin so composite == obs exactly
        pigment = np.clip(
            (obs - (1.0 - a_exp) * bare_lip_target) / np.maximum(a_exp, 1e-4), 0.0, 1.0
        )
        bare_solved = np.clip((obs - a_exp * pigment) / np.maximum(1.0 - a_exp, 1e-4), 0.0, 1.0)
        lipstick_rgba[..., :3] = np.where(active[..., None], pigment, 0.0)
        lipstick_rgba[..., 3] = lip_alpha
        bare_skin = np.where(active[..., None], bare_solved, bare_skin)

    # 2) Eye makeup separation inside eye_mask (eyeliner / eyeshadow / mascara):
    # Relative luminance drop or vivid chromatic eyeshadow compared to subject's bare reference
    eye_dark_drop = np.maximum(0.0, 0.80 - rel_lum_ratio)
    eye_chroma_pop = np.maximum(0.0, chroma_dist - 0.065)
    eye_score = 2.4 * eye_dark_drop + 3.5 * eye_chroma_pop
    eye_alpha = np.where(eye_m & ~lip_m, np.clip(eye_score, 0.0, 0.92), 0.0).astype(np.float32)
    eye_alpha = np.where(eye_alpha < 0.08, 0.0, eye_alpha).astype(np.float32)
    if np.any(eye_alpha > 0.0):
        active = eye_alpha > 0.0
        a_exp = eye_alpha[..., None]
        bare_eye_target = np.clip(skin_mean[None, None, :] * 0.96 + 0.5 * obs_hf, 0.0, 1.0).astype(
            np.float32
        )
        pigment = np.clip(
            (obs - (1.0 - a_exp) * bare_eye_target) / np.maximum(a_exp, 1e-4), 0.0, 1.0
        )
        bare_solved = np.clip((obs - a_exp * pigment) / np.maximum(1.0 - a_exp, 1e-4), 0.0, 1.0)
        eye_makeup_rgba[..., :3] = np.where(active[..., None], pigment, 0.0)
        eye_makeup_rgba[..., 3] = eye_alpha
        bare_skin = np.where(active[..., None], bare_solved, bare_skin)

    # 3) Foundation separation inside foundation_mask (excluding lip & eye makeup pixels):
    # Detects matte pore-smoothing veil + scale-invariant tonal veil relative to bare_ref_mask
    fnd_zone = fnd_m & ~lip_m & ~eye_m
    local_hf = _box_blur_2d(obs_hf_energy, radius=2)
    ref_local_hf = float(np.median(local_hf[bare_ref]))
    ref_local_hf_p10 = float(np.percentile(local_hf[bare_ref], 10))
    smooth_ratio = np.clip(
        (ref_local_hf_p10 - local_hf) / max(ref_local_hf, 1e-4), 0.0, 1.0
    ).astype(np.float32)
    skin_norm = max(float(np.linalg.norm(skin_mean)), 0.12)
    rel_skin_std = float(np.linalg.norm(skin_std)) / skin_norm
    rel_tone_shift = (np.linalg.norm(obs - skin_mean[None, None, :], axis=-1) / skin_norm).astype(
        np.float32
    )
    tone_excess = np.maximum(0.0, rel_tone_shift - max(0.06, rel_skin_std * 2.4))
    # Require clear scale-invariant tonal shift or spatially-coherent pore-blur veil
    fnd_score = np.where(
        (tone_excess > 0.015) | (smooth_ratio > 0.22),
        np.clip(2.4 * tone_excess + 1.15 * np.maximum(0.0, smooth_ratio - 0.15), 0.0, 0.82),
        0.0,
    )
    fnd_alpha = np.where(fnd_zone, fnd_score, 0.0).astype(np.float32)
    fnd_alpha = np.where(fnd_alpha < 0.08, 0.0, fnd_alpha).astype(np.float32)
    if np.any(fnd_alpha > 0.0):
        active = fnd_alpha > 0.0
        a_exp = fnd_alpha[..., None]
        bare_fnd_target = np.clip(skin_mean[None, None, :] + obs_hf, 0.0, 1.0).astype(np.float32)
        pigment = np.clip(
            (obs - (1.0 - a_exp) * bare_fnd_target) / np.maximum(a_exp, 1e-4), 0.0, 1.0
        )
        bare_solved = np.clip((obs - a_exp * pigment) / np.maximum(1.0 - a_exp, 1e-4), 0.0, 1.0)
        foundation_rgba[..., :3] = np.where(active[..., None], pigment, 0.0)
        foundation_rgba[..., 3] = fnd_alpha
        bare_skin = np.where(active[..., None], bare_solved, bare_skin)

    # Reconstruct bare pore tangent-space normal & hemoglobin erythema proxy map
    bare_lum = (
        0.299 * bare_skin[..., 0] + 0.587 * bare_skin[..., 1] + 0.114 * bare_skin[..., 2]
    ).astype(np.float32)
    pore_hf = bare_lum - _box_blur_2d(bare_lum, radius=1)
    gy, gx = np.gradient(pore_hf.astype(np.float64))
    nx_n = (-gx * 4.0).astype(np.float32)
    ny_n = (-gy * 4.0).astype(np.float32)
    nz_n = np.ones_like(nx_n, dtype=np.float32)
    inv_norm = 1.0 / np.sqrt(nx_n * nx_n + ny_n * ny_n + nz_n * nz_n + 1e-10)
    bare_pore_normal = np.stack([nx_n * inv_norm, ny_n * inv_norm, nz_n * inv_norm], axis=-1)

    # Hemoglobin proxy: log(R / G) normalized to [0, 1] (Fitzpatrick-robust erythema index)
    hemo_raw = np.log(np.maximum(bare_skin[..., 0], 1e-3) / np.maximum(bare_skin[..., 1], 1e-3))
    bare_hemoglobin = np.clip((hemo_raw - 0.05) / 0.65, 0.0, 1.0).astype(np.float32)

    # Dermal imprint seed mask: local dark micro-indentation prior inside bare skin
    dermal_seed = np.clip(np.maximum(0.0, -pore_hf) * 6.0, 0.0, 1.0).astype(np.float32)

    # Alpha-composite verification (NEG-AV83-05)
    reconstructed = composite_makeup_layers(
        bare_skin, foundation_rgba, eye_makeup_rgba, lipstick_rgba
    )
    psnr_db = compute_psnr_db(reconstructed, obs)

    def _layer_meta(
        name: str,
        rgba: NDArray[np.float32],
        transfer: float,
        water_sol: float,
        oil_sol: float,
    ) -> MakeupLayerMeta:
        a = rgba[..., 3]
        cov = float(np.mean(a > 0.05) * 100.0)
        mean_a = float(np.mean(a[a > 0.05])) if np.any(a > 0.05) else 0.0
        return MakeupLayerMeta(
            layer_name="lipstick"
            if name == "lipstick"
            else ("eye_makeup" if name == "eye_makeup" else "foundation"),
            coverage_pct=cov,
            mean_alpha=mean_a,
            transfer_coeff=transfer,
            water_solubility=water_sol,
            oil_solubility=oil_sol,
        )

    layers = [
        _layer_meta(
            "lipstick",
            lipstick_rgba,
            cfg.lipstick_transfer_coeff,
            0.15,
            0.75,
        ),
        _layer_meta(
            "eye_makeup",
            eye_makeup_rgba,
            0.25,
            cfg.eye_water_solubility,
            cfg.eye_oil_solubility,
        ),
        _layer_meta(
            "foundation",
            foundation_rgba,
            0.35,
            cfg.foundation_sweat_erosion,
            0.55,
        ),
    ]
    union_makeup = (
        (lipstick_rgba[..., 3] > 0.05)
        | (eye_makeup_rgba[..., 3] > 0.05)
        | (foundation_rgba[..., 3] > 0.05)
    )
    total_cov_pct = float(np.mean(union_makeup) * 100.0)

    violations: list[str] = []
    if psnr_db < cfg.min_recon_psnr_db:
        violations.append(
            f"NEG-AV83-05: makeup composite reconstruction PSNR {psnr_db:.2f} dB < "
            f"{cfg.min_recon_psnr_db:.1f} dB."
        )
    if expect_bare_skin and total_cov_pct >= cfg.max_bare_false_positive_pct:
        violations.append(
            f"NEG-AV83-05: bare-skin Fitzpatrick-{cfg.fitzpatrick_type} false makeup coverage "
            f"{total_cov_pct:.2f}% >= {cfg.max_bare_false_positive_pct:.1f}%."
        )

    pack = MakeupDecouplePack(
        character_id=cfg.character_id,
        fitzpatrick_type=cfg.fitzpatrick_type,
        bare_skin_rgb=bare_skin.astype(np.float32),
        bare_pore_normal=bare_pore_normal.astype(np.float32),
        bare_hemoglobin_map=bare_hemoglobin.astype(np.float32),
        lipstick_rgba=lipstick_rgba,
        eye_makeup_rgba=eye_makeup_rgba,
        foundation_rgba=foundation_rgba,
        dermal_imprint_seed_mask=dermal_seed,
        reconstructed_rgb=reconstructed,
        recon_psnr_db=psnr_db,
        total_makeup_coverage_pct=total_cov_pct,
        layers=layers,
        violations=violations,
        passed=len(violations) == 0,
    )
    if raise_on_quality_fail and not pack.passed:
        raise QualityGateError(
            "; ".join(violations),
            agent_fix_hint="Inspect bare_ref_mask placement and Fitzpatrick chromaticity tolerance.",
            details=pack.to_summary_dict(),
        )
    return pack


def synthesize_face_makeup_probe(
    fitzpatrick_type: int = 3,
    *,
    apply_makeup: bool = True,
    size: int = 64,
    seed: int = 42,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
]:
    """Generate deterministic Fitzpatrick I-VI facial texture & masks for tests/benchmarks."""
    fp = max(1, min(6, int(fitzpatrick_type)))
    base_rgb = np.array(FITZPATRICK_SKIN_RGB[fp], dtype=np.float32)
    rng = np.random.default_rng(seed + fp * 17)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    # Realistic pore grain + subtle physiological shading
    pores = rng.standard_normal((size, size, 1)).astype(np.float32) * 0.014
    img = np.clip(base_rgb[None, None, :] + pores, 0.02, 0.98).astype(np.float32)

    bare_ref_mask = (yy >= 0.08) & (yy <= 0.24) & (xx >= 0.25) & (xx <= 0.75)
    eye_mask = (((xx - 0.34) / 0.10) ** 2 + ((yy - 0.42) / 0.05) ** 2 <= 1.0) | (
        ((xx - 0.66) / 0.10) ** 2 + ((yy - 0.42) / 0.05) ** 2 <= 1.0
    )
    lip_mask = (((xx - 0.50) / 0.15) ** 2 + ((yy - 0.72) / 0.06) ** 2) <= 1.0
    foundation_mask = (
        (yy >= 0.45) & (yy <= 0.85) & (xx >= 0.18) & (xx <= 0.82) & ~eye_mask & ~lip_mask
    )

    # Natural bare lips (subtle mucosa hue shift)
    nat_lip = np.clip(base_rgb * np.array([1.02, 0.85, 0.84], dtype=np.float32), 0.02, 0.98)
    img = np.where(
        lip_mask[..., None], np.clip(nat_lip[None, None, :] + 0.5 * pores, 0.02, 0.98), img
    )

    if apply_makeup:
        # Apply vivid crimson lipstick, dark eyeliner/shadow, and matte brightening foundation
        lip_pigment = np.array([0.78, 0.12, 0.18], dtype=np.float32)
        eye_pigment = np.array([0.09, 0.07, 0.11], dtype=np.float32)
        fnd_pigment = np.clip(base_rgb * np.array([1.14, 1.10, 1.06], dtype=np.float32), 0.05, 0.96)
        img = np.where(
            foundation_mask[..., None],
            0.55 * fnd_pigment[None, None, :] + 0.45 * _box_blur_2d(img, radius=2),
            img,
        )
        img = np.where(eye_mask[..., None], 0.72 * eye_pigment[None, None, :] + 0.28 * img, img)
        img = np.where(lip_mask[..., None], 0.78 * lip_pigment[None, None, :] + 0.22 * img, img)

    return (
        np.clip(img, 0.0, 1.0).astype(np.float32),
        lip_mask,
        eye_mask,
        foundation_mask,
        bare_ref_mask,
    )


__all__ = [
    "FITZPATRICK_SKIN_RGB",
    "composite_makeup_layers",
    "compute_psnr_db",
    "decouple_makeup_layers",
    "synthesize_face_makeup_probe",
]

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Extremity dual-pose skin, callus & nail PBR baker (SYN-RFC-0080 PR-EX03).

Extends the SYN-RFC-0079 3-band baker to 5-finger hands, fingernails/toenails
(``kNailKeratin``), and foot/ankle/plantar/heel anatomy with:
- Partitioned delighting preserving natural palm/plantar vs dorsal pigment contrast (``NEG-EX05``).
- Piecewise bone-guided rigid + TPS dual-pose registration (``extremity_align.py``).
- Thin dorsal skin (``0.42..0.52``) vs thick heel/plantar callus (``0.62..0.88``) roughness
  differentiation (``NEG-EX04``) and zero-fuzz glabrous/nail enforcement (``NEG-EX02``).
- Dorsal extensor tendon micro-displacement and physically clamped displacement (``NEG-EX06``).
- Integrated ``NailPBRSubPack`` baking (``nail_pbr.py``) and fail-closed verification.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
from synapse.errors import BackendUnavailableError
from synapse.io.png import decode_png_strict, write_png_stdlib
from synapse.recon.face_tex.delight_pbr import _frankot_chellappa_height
from synapse.recon.skin_detail.baker import (
    delight_skin_plate,
    estimate_foreground_skin_mask,
    rnm_inverse_delta,
)
from synapse.recon.skin_detail.extremity_align import align_extremity_dual_pose_piecewise_tps
from synapse.recon.skin_detail.extremity_contracts import (
    MAX_NAIL_RIDGE_MM,
    ExtremityDomain,
    ExtremityReferenceProvenance,
    ExtremityWrinkleBankSpec,
    ExtremityWrinkleBindingSpec,
    default_foot_ankle_wrinkle_bindings,
    default_full_hand_wrinkle_bindings,
    domain_displacement_ceiling_mm,
)
from synapse.recon.skin_detail.extremity_ingest import (
    ExtremityAnatomicalMasks,
    Foot24Landmarks,
    Hand21Landmarks,
    build_extremity_region_mask_atlases,
    canonical_foot_24_landmarks,
    canonical_hand_21_landmarks,
    load_extremity_landmarks_json,
)
from synapse.recon.skin_detail.extremity_verifier import (
    ExtremityVerificationReport,
    verify_extremity_skin_arrays,
)
from synapse.recon.skin_detail.nail_pbr import NailPBRBakeResult, bake_nail_pbr_subpack
from synapse.render_core.color_eotf import (
    linear_rgb_to_rec709_luminance,
    linear_to_srgb,
    srgb_to_linear,
    srgb_to_rec709_luminance,
)
from synapse.render_core.pyramid import separable_gaussian


@dataclass(frozen=True)
class ExtremityBakeConfig:
    """Configuration for SYN-RFC-0080 extremity skin, callus & nail PBR baking."""

    anatomical_domain: ExtremityDomain = "hand_full"
    side: Literal["l", "r"] = "l"
    displacement_max_mm: float = 1.6
    nail_ridge_max_mm: float = 0.18
    micro_pore_tiling: float = 24.0
    micro_pore_strength: float = 0.35
    normal_strength: float = 6.0
    delta_gain: float = 4.2
    tendon_displacement_mm: float = 0.35
    bake_nails: bool = True
    strict_native: bool = False
    provenance: ExtremityReferenceProvenance = field(default_factory=ExtremityReferenceProvenance)


@dataclass(frozen=True)
class ExtremityBakeResult:
    """Baked extremity skin bank, optional nail sub-pack, and verification report."""

    bank: ExtremityWrinkleBankSpec
    nail_result: NailPBRBakeResult | None
    verification: ExtremityVerificationReport
    bank_json_path: Path | None
    output_dir: Path
    delit_albedo: np.ndarray
    base_normal: np.ndarray
    compress_normal: np.ndarray
    stretch_normal: np.ndarray
    micro_pore_normal: np.ndarray
    compress_cavity: np.ndarray
    displacement_mm: np.ndarray
    roughness_map: np.ndarray
    fuzz_mask_map: np.ndarray
    region_mask_atlases: list[np.ndarray]
    anatomical_masks: ExtremityAnatomicalMasks

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "passed": self.verification.passed,
            "exit_code": self.verification.exit_code,
            "anatomical_domain": self.bank.anatomical_domain,
            "side": self.bank.side,
            "bank_json_path": str(self.bank_json_path) if self.bank_json_path else None,
            "output_dir": str(self.output_dir),
            "displacement_max_mm": self.bank.displacement_max_mm,
            "binding_count": len(self.bank.bindings),
            "mask_atlas_count": len(self.bank.region_mask_maps),
            "nail_subpack": self.nail_result.to_summary_dict() if self.nail_result else None,
            "verification": self.verification.to_dict(),
        }


def _to_rgb01(image: np.ndarray) -> np.ndarray:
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


def _luminance(rgb01: np.ndarray) -> np.ndarray:
    return np.asarray(srgb_to_rec709_luminance(rgb01), dtype=np.float32)


def _height_to_tangent_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert top-down image heightfield to canonical OpenGL +Y tangent-space normal map."""
    h = np.asarray(height, dtype=np.float32)
    gy, gx = np.gradient(h)
    nx = -gx * float(strength)
    ny = gy * float(strength)
    nz = np.ones_like(h, dtype=np.float32)
    n = np.stack([nx, ny, nz], axis=-1)
    norms = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.asarray(n / np.maximum(norms, 1e-6), dtype=np.float32)


def _encode_normal_uint8(normal_xyz: np.ndarray) -> np.ndarray:
    n = np.clip(normal_xyz * 0.5 + 0.5, 0.0, 1.0)
    return np.asarray(np.round(n * 255.0), dtype=np.uint8)


def _encode_gray_rgb_uint8(scalar01: np.ndarray) -> np.ndarray:
    clamped = np.clip(np.asarray(scalar01, dtype=np.float32), 0.0, 1.0)
    return np.asarray(np.round(np.repeat(clamped[..., None], 3, axis=-1) * 255.0), dtype=np.uint8)


def delight_extremity_skin_plate(
    rgb01: np.ndarray,
    *,
    glabrous_mask: np.ndarray,
    dorsum_mask: np.ndarray,
    foreground_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Partitioned delighting preserving natural palm/plantar vs dorsal pigment contrast.

    Removes low-frequency directional illumination separately within the glabrous
    (palm/plantar/heel) and dorsal skin partitions via normalized Gaussian convolution
    so natural hypopigmented palm/plantar contrast is preserved across Fitzpatrick I-VI
    (``NEG-EX05``). Falls back to ``delight_skin_plate`` when no glabrous partition exists.
    """
    rgb = _to_rgb01(rgb01)
    g_w = np.clip(np.asarray(glabrous_mask, dtype=np.float32), 0.0, 1.0)
    d_w = np.clip(np.asarray(dorsum_mask, dtype=np.float32), 0.0, 1.0)
    if foreground_mask is not None:
        fg = np.clip(np.asarray(foreground_mask, dtype=np.float32), 0.0, 1.0)
        g_w = g_w * fg
        d_w = d_w * fg

    has_glab = float(np.sum(g_w > 0.35)) >= 16.0
    has_dors = float(np.sum(d_w > 0.35)) >= 16.0
    if not (has_glab and has_dors):
        return delight_skin_plate(rgb)

    rgb_lin = srgb_to_linear(rgb).astype(np.float32)
    lum = linear_rgb_to_rec709_luminance(rgb_lin).astype(np.float32)
    sigma = max(min(lum.shape[0], lum.shape[1]) / 10.0, 4.0)

    def _partition_gain(weight: np.ndarray) -> np.ndarray:
        w_sum = max(float(np.sum(weight)), 1e-4)
        target_mean = float(np.sum(lum * weight)) / w_sum
        w_blur = np.maximum(separable_gaussian(weight, sigma), 1e-4)
        illum = np.maximum(separable_gaussian(lum * weight, sigma) / w_blur, 0.004)
        return np.asarray(np.clip(target_mean / illum, 0.35, 2.8), dtype=np.float32)

    gain_g = _partition_gain(g_w)
    d_pure = np.where(g_w < 0.25, np.maximum(d_w, 1.0 - g_w), 0.0).astype(np.float32)
    gain_d = _partition_gain(d_pure)
    blend = np.clip((g_w - 0.15) / 0.55, 0.0, 1.0)
    gain = blend * gain_g + (1.0 - blend) * gain_d
    delit_lin = np.clip(rgb_lin * gain[..., None], 0.0, 1.0)
    return np.asarray(np.clip(linear_to_srgb(delit_lin), 0.0, 1.0), dtype=np.float32)


def _build_extremity_roughness_and_fuzz(
    *,
    hf_detail: np.ndarray,
    masks: ExtremityAnatomicalMasks,
    domain: ExtremityDomain,
    fg_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize anatomically stratified roughness (NEG-EX04) and zero-glabrous fuzz (NEG-EX02)."""
    hf_norm = np.clip(hf_detail * 3.5, -0.04, 0.04).astype(np.float32)
    g = masks.glabrous_mask
    c = masks.callus_mask
    n = masks.nail_plate_mask
    d = masks.dorsum_mask

    # Base thin dorsal skin roughness in [0.42, 0.52].
    thin_rough = np.clip(0.47 + hf_norm, 0.42, 0.52)
    # Glabrous palm/plantar arch skin roughness in [0.58, 0.68].
    glab_rough = np.clip(0.63 + hf_norm * 1.2, 0.58, 0.68)
    # Thick heel/ball keratin callus roughness in [0.62, 0.88] (guarantees delta >= 0.12 vs dorsum).
    callus_rough = np.clip(0.78 + hf_norm * 2.0, 0.62, 0.88)
    # Smooth keratin nail plate roughness in [0.18, 0.28].
    nail_rough = np.clip(0.22 + hf_norm * 0.5, 0.18, 0.28)

    rough = thin_rough.copy()
    rough = rough * (1.0 - g) + glab_rough * g
    if domain == "foot_ankle":
        rough = rough * (1.0 - c) + callus_rough * c
    rough = rough * (1.0 - n) + nail_rough * n
    rough = np.clip(rough, 0.15, 0.92).astype(np.float32)

    # Fuzz mask: fine vellus hair on dorsal thin skin, STRICTLY ZERO on glabrous/callus/nail.
    non_hairy = (g > 0.15) | (n > 0.08) | (c > 0.15)
    dorsal_fuzz = np.clip((0.35 + 0.15 * d + hf_norm) * fg_mask, 0.0, 0.65)
    fuzz = np.where(non_hairy, 0.0, dorsal_fuzz * np.clip(1.0 - g - n - c, 0.0, 1.0)).astype(
        np.float32
    )
    return rough, fuzz


def _default_elbow_knee_bindings(side: Literal["l", "r"]) -> list[ExtremityWrinkleBindingSpec]:
    return [
        ExtremityWrinkleBindingSpec(
            region="elbow_inner_crease",
            bone_name=f"forearm_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=120.0,
            full_stretch_deg=-10.0,
            mask_channel=0,
            mask_atlas_index=0,
            compress_gain=1.15,
            stretch_gain=0.90,
            driver_mode="hybrid_max",
        ),
        ExtremityWrinkleBindingSpec(
            region="elbow_outer_fold",
            bone_name=f"forearm_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=-15.0,
            full_stretch_deg=120.0,
            mask_channel=1,
            mask_atlas_index=0,
            compress_gain=1.05,
            stretch_gain=1.00,
            driver_mode="hybrid_max",
        ),
        ExtremityWrinkleBindingSpec(
            region="knee_posterior",
            bone_name=f"shin_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=125.0,
            full_stretch_deg=-5.0,
            mask_channel=2,
            mask_atlas_index=0,
            compress_gain=1.20,
            stretch_gain=0.90,
            driver_mode="hybrid_max",
        ),
        ExtremityWrinkleBindingSpec(
            region="knee_patellar",
            bone_name=f"shin_{side}",
            rotation_axis=0,
            rest_angle_deg=0.0,
            full_compress_deg=-10.0,
            full_stretch_deg=125.0,
            mask_channel=3,
            mask_atlas_index=0,
            compress_gain=1.05,
            stretch_gain=1.05,
            driver_mode="hybrid_max",
        ),
    ]


def bake_extremity_skin_detail(
    *,
    neutral_plate_rgb: np.ndarray,
    flexed_plate_rgb: np.ndarray,
    output_dir: str | Path,
    config: ExtremityBakeConfig | None = None,
    neutral_landmarks: Hand21Landmarks | Foot24Landmarks | np.ndarray | None = None,
    flexed_landmarks: Hand21Landmarks | Foot24Landmarks | np.ndarray | None = None,
    bindings: Sequence[ExtremityWrinkleBindingSpec] | None = None,
    anatomical_masks: ExtremityAnatomicalMasks | None = None,
    reference_albedo_rgb01: np.ndarray | None = None,
) -> ExtremityBakeResult:
    """Bake dual-pose extremity skin, callus & nail PBR maps into an ``ExtremityWrinkleBankSpec``."""
    cfg = config or ExtremityBakeConfig()

    # NEG-EX07: Fail-closed native kernel check when strict_native=True.
    if cfg.strict_native and get_aether_geo() is None:
        raise BackendUnavailableError(
            "NEG-EX07 violation: strict_native=True requires native aether_geo kernel, "
            "which is not available in this environment.",
            agent_fix_hint="Run `just build-native` on ubuntu24 or set strict_native=False.",
        )

    # NEG-EX06: Physical displacement & nail ridge ceiling checks.
    ceiling = domain_displacement_ceiling_mm(cfg.anatomical_domain)
    if (
        not math.isfinite(cfg.displacement_max_mm)
        or cfg.displacement_max_mm < 0.0
        or cfg.displacement_max_mm > ceiling
    ):
        raise ValueError(
            f"NEG-EX06 violation: displacement_max_mm={cfg.displacement_max_mm} must be in "
            f"[0, {ceiling}] mm for domain='{cfg.anatomical_domain}'."
        )
    if (
        not math.isfinite(cfg.nail_ridge_max_mm)
        or cfg.nail_ridge_max_mm < 0.0
        or cfg.nail_ridge_max_mm > MAX_NAIL_RIDGE_MM
    ):
        raise ValueError(
            f"NEG-EX06 violation: nail_ridge_max_mm={cfg.nail_ridge_max_mm} must be in "
            f"[0, {MAX_NAIL_RIDGE_MM}] mm."
        )

    neu_rgb = _to_rgb01(neutral_plate_rgb)
    flx_rgb = _to_rgb01(flexed_plate_rgb)
    if flx_rgb.shape[:2] != neu_rgb.shape[:2]:
        raise ValueError(
            f"Neutral plate shape {neu_rgb.shape[:2]} != flexed plate shape {flx_rgb.shape[:2]}."
        )
    h, w = neu_rgb.shape[:2]

    # Resolve bindings & landmarks.
    if bindings is not None:
        resolved_bindings = list(bindings)
    elif cfg.anatomical_domain == "foot_ankle":
        resolved_bindings = default_foot_ankle_wrinkle_bindings(side=cfg.side)
    elif cfg.anatomical_domain == "hand_full":
        resolved_bindings = default_full_hand_wrinkle_bindings(side=cfg.side)
    else:
        resolved_bindings = _default_elbow_knee_bindings(side=cfg.side)

    neu_lm_arr: np.ndarray | None = None
    flx_lm_arr: np.ndarray | None = None
    if neutral_landmarks is not None:
        neu_lm_arr = (
            neutral_landmarks.as_array()
            if isinstance(neutral_landmarks, (Hand21Landmarks, Foot24Landmarks))
            else np.asarray(neutral_landmarks, dtype=np.float64)
        )
    elif cfg.anatomical_domain == "hand_full":
        neu_lm_arr = canonical_hand_21_landmarks(cfg.side, "neutral").as_array()
    elif cfg.anatomical_domain == "foot_ankle":
        neu_lm_arr = canonical_foot_24_landmarks(cfg.side, "neutral").as_array()

    if flexed_landmarks is not None:
        flx_lm_arr = (
            flexed_landmarks.as_array()
            if isinstance(flexed_landmarks, (Hand21Landmarks, Foot24Landmarks))
            else np.asarray(flexed_landmarks, dtype=np.float64)
        )

    # Mode A piecewise bone-guided rigid + TPS alignment when paired landmarks are given.
    if neu_lm_arr is not None and flx_lm_arr is not None:
        flx_aligned = align_extremity_dual_pose_piecewise_tps(
            flx_rgb,
            neu_lm_arr,
            flx_lm_arr,
            domain=cfg.anatomical_domain,
        ).warped_image
    else:
        flx_aligned = flx_rgb

    masks = (
        anatomical_masks
        if anatomical_masks is not None
        else build_extremity_region_mask_atlases(
            height=h,
            width=w,
            domain=cfg.anatomical_domain,
            side=cfg.side,
            landmarks=neu_lm_arr,
            bindings=resolved_bindings,
        )
    )

    fg_neu = estimate_foreground_skin_mask(neu_rgb)
    fg_flx = estimate_foreground_skin_mask(flx_aligned)
    fg_overlap = fg_neu * fg_flx
    if float(np.mean(fg_overlap)) < 0.03:
        fg_overlap = fg_neu

    delit_neu = delight_extremity_skin_plate(
        neu_rgb,
        glabrous_mask=masks.glabrous_mask,
        dorsum_mask=masks.dorsum_mask,
        foreground_mask=fg_neu,
    )
    delit_flx = delight_extremity_skin_plate(
        flx_aligned,
        glabrous_mask=masks.glabrous_mask,
        dorsum_mask=masks.dorsum_mask,
        foreground_mask=fg_flx,
    )

    lum_neu = _luminance(delit_neu)
    lum_flx = _luminance(delit_flx)

    # 3-band albedo-invariant frequency decomposition in linear light (18% mid-gray reference)
    # (reusing separable_gaussian & Frankot-Chellappa).
    neu_low = separable_gaussian(lum_neu, 6.0)
    neu_scale = 0.18 / np.maximum(neu_low, 0.03)
    neu_mid = (separable_gaussian(lum_neu, 1.5) - neu_low) * neu_scale
    neu_hf = (lum_neu - separable_gaussian(lum_neu, 1.5)) * neu_scale

    flx_low = separable_gaussian(lum_flx, 6.0)
    flx_scale = 0.18 / np.maximum(flx_low, 0.03)
    flx_mid = (separable_gaussian(lum_flx, 1.5) - flx_low) * flx_scale

    base_normal = _height_to_tangent_normal(neu_mid * fg_neu, strength=cfg.normal_strength)
    micro_pore_normal = _height_to_tangent_normal(
        neu_hf * fg_neu * (1.0 - masks.nail_plate_mask),
        strength=cfg.normal_strength * 1.4,
    )

    diff_mid = (flx_mid - neu_mid) * fg_overlap
    compress_height = np.minimum(diff_mid, 0.0) * float(cfg.delta_gain)
    stretch_height = np.maximum(diff_mid, 0.0) * float(cfg.delta_gain)

    flex_comp_n = _height_to_tangent_normal(
        neu_mid * fg_neu + compress_height, strength=cfg.normal_strength
    )
    flex_str_n = _height_to_tangent_normal(
        neu_mid * fg_neu + stretch_height, strength=cfg.normal_strength
    )
    compress_normal = rnm_inverse_delta(flex_comp_n, base_normal)
    stretch_normal = rnm_inverse_delta(flex_str_n, base_normal)

    groove_depth = np.clip(-compress_height * 4.5, 0.0, 0.78)
    compress_cavity = (1.0 - groove_depth).astype(np.float32)

    # Poisson height integration + dorsal extensor tendon micro-displacement, clamped to NEG-EX06.
    height_01 = _frankot_chellappa_height(base_normal, y_down=True)
    base_disp_mm = ((height_01 - 0.5) * 2.0 * float(cfg.displacement_max_mm) * 0.85).astype(
        np.float32
    )
    tendon_lift_mm = (masks.tendon_mask * float(cfg.tendon_displacement_mm) * fg_neu).astype(
        np.float32
    )
    displacement_mm = np.clip(
        base_disp_mm + tendon_lift_mm,
        -float(cfg.displacement_max_mm),
        float(cfg.displacement_max_mm),
    ).astype(np.float32)

    roughness_map, fuzz_mask_map = _build_extremity_roughness_and_fuzz(
        hf_detail=neu_hf,
        masks=masks,
        domain=cfg.anatomical_domain,
        fg_mask=fg_neu,
    )

    masked_atlases = [
        (
            np.asarray(atlas * fg_overlap[..., None], dtype=np.float32)
            if float(np.mean(fg_overlap)) < 0.95
            else atlas
        )
        for atlas in masks.region_mask_atlases
    ]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    write_png_stdlib(out_path / "delit_albedo.png", np.round(delit_neu * 255.0).astype(np.uint8))
    write_png_stdlib(out_path / "base_normal.png", _encode_normal_uint8(base_normal))
    write_png_stdlib(
        out_path / "wrinkle_compress_normal.png", _encode_normal_uint8(compress_normal)
    )
    write_png_stdlib(out_path / "wrinkle_stretch_normal.png", _encode_normal_uint8(stretch_normal))
    write_png_stdlib(out_path / "micro_pore_normal.png", _encode_normal_uint8(micro_pore_normal))
    write_png_stdlib(
        out_path / "wrinkle_compress_cavity.png", _encode_gray_rgb_uint8(compress_cavity)
    )
    write_png_stdlib(out_path / "roughness.png", _encode_gray_rgb_uint8(roughness_map))
    write_png_stdlib(out_path / "fuzz_mask.png", _encode_gray_rgb_uint8(fuzz_mask_map))
    np.save(out_path / "displacement_mm.npy", displacement_mm)
    np.savez_compressed(
        out_path / "anatomical_masks.npz",
        glabrous_mask=masks.glabrous_mask,
        nail_plate_mask=masks.nail_plate_mask,
        callus_mask=masks.callus_mask,
        dorsum_mask=masks.dorsum_mask,
        tendon_mask=masks.tendon_mask,
    )

    atlas_filenames: list[str] = []
    for idx, atlas in enumerate(masked_atlases):
        fname = f"region_mask_{idx}.png"
        write_png_stdlib(
            out_path / fname, np.round(np.clip(atlas, 0.0, 1.0) * 255.0).astype(np.uint8)
        )
        atlas_filenames.append(fname)

    nail_result: NailPBRBakeResult | None = None
    if cfg.bake_nails and float(np.max(masks.nail_plate_mask)) >= 0.30:
        nail_result = bake_nail_pbr_subpack(
            plate_rgb01=neu_rgb,
            nail_plate_mask=masks.nail_plate_mask,
            growth_axis_uv=masks.nail_growth_axis_uv,
            output_dir=out_path,
            ridge_max_mm=cfg.nail_ridge_max_mm,
        )

    bank = ExtremityWrinkleBankSpec(
        anatomical_domain=cfg.anatomical_domain,
        side=cfg.side,
        compress_normal_map="wrinkle_compress_normal.png",
        stretch_normal_map="wrinkle_stretch_normal.png",
        compress_cavity_map="wrinkle_compress_cavity.png",
        micro_pore_normal_map="micro_pore_normal.png",
        base_normal_map="base_normal.png",
        displacement_map="displacement_mm.npy",
        delit_albedo_map="delit_albedo.png",
        roughness_map="roughness.png",
        fuzz_mask_map="fuzz_mask.png",
        micro_pore_tiling=cfg.micro_pore_tiling,
        micro_pore_strength=cfg.micro_pore_strength,
        displacement_max_mm=cfg.displacement_max_mm,
        region_mask_maps=atlas_filenames,
        bindings=resolved_bindings,
        nail_subpack=nail_result.spec if nail_result is not None else None,
        provenance=cfg.provenance,
    )

    bank_json_path = out_path / "extremity_wrinkle_bank.json"
    bank_json_path.write_text(
        json.dumps(bank.to_aether_wire_dict(), indent=2) + "\n",
        encoding="utf-8",
    )

    verification = verify_extremity_skin_arrays(
        bank=bank,
        compress_normal=compress_normal,
        stretch_normal=stretch_normal,
        delit_albedo_rgb01=delit_neu,
        reference_albedo_rgb01=reference_albedo_rgb01,
        roughness_map=roughness_map,
        fuzz_mask_map=fuzz_mask_map,
        displacement_mm=displacement_mm,
        region_mask_atlases=masked_atlases,
        glabrous_mask=masks.glabrous_mask,
        nail_plate_mask=masks.nail_plate_mask,
        callus_mask=masks.callus_mask,
        dorsum_mask=masks.dorsum_mask,
        nail_micro_normal=nail_result.nail_micro_normal if nail_result is not None else None,
    )

    return ExtremityBakeResult(
        bank=bank,
        nail_result=nail_result,
        verification=verification,
        bank_json_path=bank_json_path,
        output_dir=out_path,
        delit_albedo=delit_neu,
        base_normal=base_normal,
        compress_normal=compress_normal,
        stretch_normal=stretch_normal,
        micro_pore_normal=micro_pore_normal,
        compress_cavity=compress_cavity,
        displacement_mm=displacement_mm,
        roughness_map=roughness_map,
        fuzz_mask_map=fuzz_mask_map,
        region_mask_atlases=masked_atlases,
        anatomical_masks=masks,
    )


def bake_extremity_from_files(
    *,
    neutral_plate_path: str | Path,
    flexed_plate_path: str | Path,
    output_dir: str | Path,
    config: ExtremityBakeConfig | None = None,
    landmarks_json_path: str | Path | None = None,
) -> ExtremityBakeResult:
    """Load neutral & flexed PNG plates (plus optional 21/24-pt landmarks JSON) and bake."""
    cfg = config or ExtremityBakeConfig()
    neu = decode_png_strict(Path(neutral_plate_path)).pixels
    flx = decode_png_strict(Path(flexed_plate_path)).pixels
    neu_lm: Hand21Landmarks | Foot24Landmarks | None = None
    flx_lm: Hand21Landmarks | Foot24Landmarks | None = None
    if landmarks_json_path is not None:
        neu_lm, flx_lm = load_extremity_landmarks_json(
            landmarks_json_path, cfg.anatomical_domain, side=cfg.side
        )
    return bake_extremity_skin_detail(
        neutral_plate_rgb=neu,
        flexed_plate_rgb=flx,
        output_dir=output_dir,
        config=cfg,
        neutral_landmarks=neu_lm,
        flexed_landmarks=flx_lm,
    )

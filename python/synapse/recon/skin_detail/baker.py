# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Dual-pose 3-band skin micro-wrinkle & joint crease baker (SYN-RFC-0079 PR-SW04).

Reuses ``synapse.render_core.pyramid.separable_gaussian`` and
``synapse.recon.face_tex.delight_pbr._frankot_chellappa_height`` to decompose
paired neutral/flexed macro skin plates into:
1. De-lit albedo (flat lighting, left/right balanced for ``NEG-SW03``).
2. ``base_normal`` + tileable ``micro_pore_normal`` (50-200 um high-pass detail).
3. Dual-state ``compress_normal_map`` (deepened flexed creases) &
   ``stretch_normal_map`` (taut flattened knuckle ridges) verified against ``NEG-SW04``.
4. ``compress_cavity_map`` + linear ``displacement`` field clamped to ``NEG-SW07``.
5. 4-channel ``region_mask_rgba`` (R=MCP, G=PIP, B=DIP, A=Palmar) + ``skin_wrinkle_bank.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
from synapse.errors import BackendUnavailableError
from synapse.io.png import decode_png_strict, write_png_stdlib
from synapse.recon.face_tex.delight_pbr import _frankot_chellappa_height
from synapse.recon.skin_detail.contracts import (
    MAX_BODY_SKIN_DISPLACEMENT_MM,
    MAX_HAND_SKIN_DISPLACEMENT_MM,
    JointWrinkleBindingSpec,
    SkinWrinkleBankSpec,
    default_body_wrinkle_bindings,
    default_hand_wrinkle_bindings,
)
from synapse.recon.skin_detail.dual_pose_align import warp_image_tps
from synapse.recon.skin_detail.verifier import (
    SkinWrinkleVerificationReport,
    verify_skin_wrinkle_arrays,
)
from synapse.render_core.color_eotf import (
    linear_rgb_to_rec709_luminance,
    linear_to_srgb,
    srgb_to_linear,
    srgb_to_rec709_luminance,
)
from synapse.render_core.pyramid import separable_gaussian


@dataclass(frozen=True)
class SkinDetailBakeConfig:
    """Configuration for dual-pose 3-band skin micro-wrinkle baking."""

    anatomical_domain: Literal["hand", "body"] = "hand"
    side: Literal["l", "r"] = "l"
    displacement_max_mm: float = 1.6
    micro_pore_tiling: float = 24.0
    micro_pore_strength: float = 0.35
    normal_strength: float = 6.0
    delta_gain: float = 4.0
    strict_native: bool = False


@dataclass(frozen=True)
class SkinDetailBakeResult:
    """Baked skin micro-wrinkle bank, output paths, and fail-closed verification report."""

    bank: SkinWrinkleBankSpec
    verification: SkinWrinkleVerificationReport
    bank_json_path: Path | None
    output_dir: Path
    delit_albedo: np.ndarray
    base_normal: np.ndarray
    compress_normal: np.ndarray
    stretch_normal: np.ndarray
    micro_pore_normal: np.ndarray
    compress_cavity: np.ndarray
    displacement_mm: np.ndarray
    region_mask_rgba: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "passed": self.verification.passed,
            "exit_code": self.verification.exit_code,
            "bank_json_path": str(self.bank_json_path) if self.bank_json_path else None,
            "output_dir": str(self.output_dir),
            "displacement_max_mm": self.bank.displacement_max_mm,
            "binding_count": len(self.bank.bindings),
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
    return np.clip(arr, 0.0, 1.0)


def _luminance(rgb01: np.ndarray) -> np.ndarray:
    return np.asarray(srgb_to_rec709_luminance(rgb01), dtype=np.float32)


def delight_skin_plate(rgb01: np.ndarray) -> np.ndarray:
    """Remove low-frequency directional illumination while preserving skin chromophore tone."""
    rgb_lin = srgb_to_linear(np.clip(np.asarray(rgb01, dtype=np.float32), 0.0, 1.0)).astype(
        np.float32
    )
    lum = linear_rgb_to_rec709_luminance(rgb_lin).astype(np.float32)
    sigma = max(min(lum.shape[0], lum.shape[1]) / 12.0, 4.0)
    illum = np.maximum(separable_gaussian(lum, sigma), 0.004)
    target_mean = float(np.mean(lum))
    gain = np.clip(target_mean / illum, 0.35, 2.8)
    delit_lin = np.clip(rgb_lin * gain[..., None], 0.0, 1.0)
    # Enforce subtle half-field white balance to suppress directional cast (NEG-SW03).
    mid = delit_lin.shape[1] // 2
    if mid > 0:
        d_lum = linear_rgb_to_rec709_luminance(delit_lin).astype(np.float32)
        l_mean = float(np.mean(d_lum[:, :mid]))
        r_mean = float(np.mean(d_lum[:, mid:]))
        avg = 0.5 * (l_mean + r_mean)
        if l_mean > 1e-4 and r_mean > 1e-4:
            ramp = np.linspace(avg / l_mean, avg / r_mean, delit_lin.shape[1], dtype=np.float32)
            delit_lin = np.clip(delit_lin * ramp[None, :, None], 0.0, 1.0)
    return np.asarray(np.clip(linear_to_srgb(delit_lin), 0.0, 1.0), dtype=np.float32)


def _height_to_tangent_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert top-down image heightfield to canonical OpenGL +Y tangent-space normal map.

    In top-down image coordinates (row 0 = top), ``gy = dh/dy_down = -dh/dY_up``, so
    canonical OpenGL +Y normal is ``(-dh/dx, -dh/dY_up, 1) = (-gx, +gy, 1)``.
    """
    h = np.asarray(height, dtype=np.float32)
    gy, gx = np.gradient(h)
    nx = -gx * float(strength)
    ny = gy * float(strength)
    nz = np.ones_like(h, dtype=np.float32)
    n = np.stack([nx, ny, nz], axis=-1)
    norms = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.asarray(n / np.maximum(norms, 1e-6), dtype=np.float32)


def rnm_inverse_delta(target_n: np.ndarray, base_n: np.ndarray) -> np.ndarray:
    """Compute exact inverse RNM tangent-space normal delta rotating ``base_n`` to ``target_n``.

    Applies the conjugate tangent-space basis rotation ``inv_base = (-bx, -by, bz)``
    via ``aether.geo.blend_normal_rnm(inv_base, target_n)`` (with an identical
    pure-NumPy RNM fallback when native ``aether.geo`` is unavailable) so that
    ``blend_normal_rnm(base_n, rnm_inverse_delta(target_n, base_n)) == target_n``.
    """
    b = np.asarray(base_n, dtype=np.float32)
    t = np.asarray(target_n, dtype=np.float32)
    b_norms = np.linalg.norm(b, axis=-1, keepdims=True)
    t_norms = np.linalg.norm(t, axis=-1, keepdims=True)
    unit_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    b_unit = np.where(b_norms > 1e-6, b / np.maximum(b_norms, 1e-6), unit_z)
    t_unit = np.where(t_norms > 1e-6, t / np.maximum(t_norms, 1e-6), unit_z)
    inv_base = np.ascontiguousarray(
        np.stack([-b_unit[..., 0], -b_unit[..., 1], b_unit[..., 2]], axis=-1),
        dtype=np.float32,
    )
    t_contig = np.ascontiguousarray(t_unit, dtype=np.float32)
    geo = get_aether_geo()
    if geo is not None and callable(getattr(geo, "blend_normal_rnm", None)):
        return np.asarray(geo.blend_normal_rnm(inv_base, t_contig), dtype=np.float32)
    # Exact RNM fallback matching aether.geo.blend_normal_rnm(inv_base, target_n).
    rt = np.stack([inv_base[..., 0], inv_base[..., 1], inv_base[..., 2] + 1.0], axis=-1)
    ru = np.stack([-t_contig[..., 0], -t_contig[..., 1], t_contig[..., 2]], axis=-1)
    dot_tu = np.sum(rt * ru, axis=-1, keepdims=True)
    out = rt * dot_tu - ru * rt[..., 2:3]
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return np.asarray(
        np.where(norms > 1e-6, out / np.maximum(norms, 1e-6), unit_z),
        dtype=np.float32,
    )


def _encode_normal_uint8(normal_xyz: np.ndarray) -> np.ndarray:
    n = np.clip(normal_xyz * 0.5 + 0.5, 0.0, 1.0)
    return np.asarray(np.round(n * 255.0), dtype=np.uint8)


def _build_default_hand_region_mask_rgba(h: int, w: int) -> np.ndarray:
    """Generate canonical 4-channel hand joint mask (R=MCP, G=PIP, B=DIP, A=Palmar)."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    mcp = np.exp(-0.5 * ((yy - 0.30) / 0.10) ** 2) * (xx >= 0.0)
    pip = np.exp(-0.5 * ((yy - 0.55) / 0.10) ** 2) * (xx >= 0.0)
    dip = np.exp(-0.5 * ((yy - 0.78) / 0.09) ** 2) * (xx >= 0.0)
    palmar = np.exp(-0.5 * ((yy - 0.18) / 0.14) ** 2) * np.exp(-0.5 * ((xx - 0.50) / 0.35) ** 2)
    rgba = np.stack([mcp, pip, dip, palmar], axis=-1)
    return np.asarray(np.clip(rgba, 0.0, 1.0), dtype=np.float32)


def estimate_foreground_skin_mask(
    rgb01: np.ndarray, *, bg_dist_threshold: float = 0.055
) -> np.ndarray:
    """Detect uniform studio backdrop (e.g. #808080 macro plates) and return soft [0, 1] skin mask.

    For full-frame UV sheets with no uniform studio border, returns an all-ones mask so
    existing UV-space pipelines remain unchanged.
    """
    h, w, _ = rgb01.shape
    border_pixels = np.concatenate(
        [rgb01[0, :, :], rgb01[-1, :, :], rgb01[:, 0, :], rgb01[:, -1, :]],
        axis=0,
    )
    bg_color = np.median(border_pixels, axis=0)
    # Only treat border as a studio backdrop when it is achromatic (gray/white/black);
    # full-frame UV skin textures have warm R>B chromophore chroma and must stay unmasked.
    bg_chroma = float(np.max(bg_color) - np.min(bg_color))
    if bg_chroma > 0.06:
        return np.ones((h, w), dtype=np.float32)

    border_dists = np.linalg.norm(border_pixels - bg_color[None, :], axis=-1)
    uniform_border_ratio = float(np.mean(border_dists < bg_dist_threshold))
    if uniform_border_ratio < 0.45:
        return np.ones((h, w), dtype=np.float32)

    dists = np.linalg.norm(rgb01 - bg_color[None, None, :], axis=-1)
    fg = (dists >= bg_dist_threshold).astype(np.float32)
    # Erode 2 px via Gaussian threshold to exclude silhouette-edge gradient spikes.
    eroded = (separable_gaussian(fg, 1.5) >= 0.85).astype(np.float32)
    fg_ratio = float(np.mean(eroded))
    if fg_ratio < 0.05 or fg_ratio > 0.92:
        return np.ones((h, w), dtype=np.float32)
    return np.asarray(eroded, dtype=np.float32)


def bake_dual_pose_skin_detail(
    *,
    neutral_plate_rgb: np.ndarray,
    flexed_plate_rgb: np.ndarray,
    output_dir: str | Path,
    config: SkinDetailBakeConfig | None = None,
    neutral_landmarks_norm: np.ndarray | None = None,
    flexed_landmarks_norm: np.ndarray | None = None,
    bindings: list[JointWrinkleBindingSpec] | None = None,
    region_mask_rgba: np.ndarray | None = None,
) -> SkinDetailBakeResult:
    """Bake dual-pose (neutral + flexed) macro skin plates into a verified ``SkinWrinkleBankSpec``."""
    cfg = config or SkinDetailBakeConfig()

    # NEG-SW08: Fail-closed native kernel check when strict_native=True.
    if cfg.strict_native and get_aether_geo() is None:
        raise BackendUnavailableError(
            "NEG-SW08 violation: strict_native=True requires native aether_geo kernel, "
            "which is not installed in this environment.",
            agent_fix_hint="Run `just build-native` on ubuntu24/ubuntu-dev2 or set strict_native=False.",
        )

    ceiling = (
        MAX_HAND_SKIN_DISPLACEMENT_MM
        if cfg.anatomical_domain == "hand"
        else MAX_BODY_SKIN_DISPLACEMENT_MM
    )
    if cfg.displacement_max_mm > ceiling or cfg.displacement_max_mm < 0.0:
        raise ValueError(
            f"NEG-SW07 violation: displacement_max_mm={cfg.displacement_max_mm} "
            f"must be in [0, {ceiling}] mm for domain='{cfg.anatomical_domain}'."
        )

    neu_rgb = _to_rgb01(neutral_plate_rgb)
    flx_rgb = _to_rgb01(flexed_plate_rgb)
    if flx_rgb.shape[:2] != neu_rgb.shape[:2]:
        raise ValueError(
            f"Neutral plate shape {neu_rgb.shape[:2]} != flexed plate shape {flx_rgb.shape[:2]}."
        )

    if neutral_landmarks_norm is not None and flexed_landmarks_norm is not None:
        flx_aligned = warp_image_tps(flx_rgb, neutral_landmarks_norm, flexed_landmarks_norm)
    else:
        flx_aligned = flx_rgb

    delit_neu = delight_skin_plate(neu_rgb)
    delit_flx = delight_skin_plate(flx_aligned)

    # Detect foreground skin overlap so uniform studio backdrop (#808080) never dilutes
    # dual-state angular deltas or pollutes region masks.
    fg_neu = estimate_foreground_skin_mask(neu_rgb)
    fg_flx = estimate_foreground_skin_mask(flx_aligned)
    fg_overlap = fg_neu * fg_flx
    if float(np.mean(fg_overlap)) < 0.03:
        fg_overlap = fg_neu

    lum_neu = _luminance(delit_neu)
    lum_flx = _luminance(delit_flx)

    # 3-band albedo-invariant frequency decomposition in linear light (18% mid-gray reference):
    # Dividing linear radiance contrast by local low-frequency albedo ``low`` removes
    # melanin reflectance scale so Fitzpatrick I-VI skin tones yield consistent crease normals.
    neu_low = separable_gaussian(lum_neu, 6.0)
    neu_scale = 0.18 / np.maximum(neu_low, 0.03)
    neu_mid = (separable_gaussian(lum_neu, 1.5) - neu_low) * neu_scale
    neu_hf = (lum_neu - separable_gaussian(lum_neu, 1.5)) * neu_scale

    flx_low = separable_gaussian(lum_flx, 6.0)
    flx_scale = 0.18 / np.maximum(flx_low, 0.03)
    flx_mid = (separable_gaussian(lum_flx, 1.5) - flx_low) * flx_scale

    base_normal = _height_to_tangent_normal(neu_mid * fg_neu, strength=cfg.normal_strength)
    micro_pore_normal = _height_to_tangent_normal(
        neu_hf * fg_neu, strength=cfg.normal_strength * 1.4
    )

    # Flexed vs neutral mid-frequency crease differential:
    # Darkened valleys (lum_flx < lum_neu) -> compression folds;
    # Brightened/flattened ridges (lum_flx > lum_neu) -> stretch flattening.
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

    # Compress cavity map (1.0 = flat skin, <1.0 = occluded fold groove).
    groove_depth = np.clip(-compress_height * 4.5, 0.0, 0.75)
    compress_cavity = (1.0 - groove_depth).astype(np.float32)

    # Poisson height integration via FaceTex Frankot-Chellappa solver (top-down OpenGL +Y normals), clamped to NEG-SW07 ceiling.
    height_01 = _frankot_chellappa_height(base_normal, y_down=True)
    displacement_mm = ((height_01 - 0.5) * 2.0 * float(cfg.displacement_max_mm)).astype(np.float32)
    displacement_mm = np.clip(displacement_mm, -cfg.displacement_max_mm, cfg.displacement_max_mm)

    h, w = lum_neu.shape
    mask_rgba = (
        np.clip(np.asarray(region_mask_rgba, dtype=np.float32), 0.0, 1.0)
        if region_mask_rgba is not None
        else _build_default_hand_region_mask_rgba(h, w)
    )
    if float(np.mean(fg_overlap)) < 0.95:
        mask_rgba = np.asarray(mask_rgba * fg_overlap[..., None], dtype=np.float32)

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
        out_path / "wrinkle_compress_cavity.png",
        np.round(np.repeat(compress_cavity[..., None], 3, axis=-1) * 255.0).astype(np.uint8),
    )
    write_png_stdlib(
        out_path / "region_mask_0.png",
        np.round(mask_rgba * 255.0).astype(np.uint8),
    )
    np.save(out_path / "displacement_mm.npy", displacement_mm)

    resolved_bindings = (
        list(bindings)
        if bindings is not None
        else (
            default_body_wrinkle_bindings(side=cfg.side)
            if cfg.anatomical_domain == "body"
            else default_hand_wrinkle_bindings(side=cfg.side)
        )
    )
    bank = SkinWrinkleBankSpec(
        compress_normal_map="wrinkle_compress_normal.png",
        stretch_normal_map="wrinkle_stretch_normal.png",
        compress_cavity_map="wrinkle_compress_cavity.png",
        micro_pore_normal_map="micro_pore_normal.png",
        base_normal_map="base_normal.png",
        displacement_map="displacement_mm.npy",
        delit_albedo_map="delit_albedo.png",
        micro_pore_tiling=cfg.micro_pore_tiling,
        micro_pore_strength=cfg.micro_pore_strength,
        displacement_max_mm=cfg.displacement_max_mm,
        region_mask_maps=["region_mask_0.png"],
        bindings=resolved_bindings,
    )

    bank_json_path = out_path / "skin_wrinkle_bank.json"
    wire_payload = bank.to_aether_wire_dict()
    wire_payload["baseNormalMap"] = bank.base_normal_map
    wire_payload["displacementMap"] = bank.displacement_map
    wire_payload["delitAlbedoMap"] = bank.delit_albedo_map
    bank_json_path.write_text(json.dumps(wire_payload, indent=2) + "\n", encoding="utf-8")

    verification = verify_skin_wrinkle_arrays(
        bank=bank,
        compress_normal=compress_normal,
        stretch_normal=stretch_normal,
        delit_albedo_rgb01=delit_neu,
        region_mask_rgba=mask_rgba,
    )

    return SkinDetailBakeResult(
        bank=bank,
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
        region_mask_rgba=mask_rgba,
    )


def bake_dual_pose_from_files(
    *,
    neutral_plate_path: str | Path,
    flexed_plate_path: str | Path,
    output_dir: str | Path,
    config: SkinDetailBakeConfig | None = None,
    landmarks_json_path: str | Path | None = None,
) -> SkinDetailBakeResult:
    """Load neutral & flexed PNG macro plates (plus optional 21-pt landmarks) and bake."""
    neu = decode_png_strict(Path(neutral_plate_path)).pixels
    flx = decode_png_strict(Path(flexed_plate_path)).pixels
    neu_lm: np.ndarray | None = None
    flx_lm: np.ndarray | None = None
    if landmarks_json_path is not None and Path(landmarks_json_path).is_file():
        lm_data = json.loads(Path(landmarks_json_path).read_text(encoding="utf-8"))
        if "neutral" in lm_data and "flexed" in lm_data:
            neu_lm = np.asarray(lm_data["neutral"], dtype=np.float64)
            flx_lm = np.asarray(lm_data["flexed"], dtype=np.float64)
    return bake_dual_pose_skin_detail(
        neutral_plate_rgb=neu,
        flexed_plate_rgb=flx,
        output_dir=output_dir,
        config=config,
        neutral_landmarks_norm=neu_lm,
        flexed_landmarks_norm=flx_lm,
    )

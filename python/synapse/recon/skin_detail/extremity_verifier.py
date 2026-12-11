# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Fail-closed verifier for SYN-RFC-0080 extremity skin & nail PBR banks (NEG-EX02..07)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.io.png import decode_png_strict
from synapse.recon.skin_detail.extremity_contracts import (
    MAX_NAIL_RIDGE_MM,
    ExtremityWrinkleBankSpec,
    domain_displacement_ceiling_mm,
)
from synapse.recon.skin_detail.verifier import (
    MIN_TANGENT_NORMAL_MEAN_Z,
    compute_dual_state_angular_diff_deg,
    decode_tangent_normal_png,
)
from synapse.style.aces_color import ciede2000_delta_e, rgb_to_lab

MAX_GLABROUS_FUZZ_MEAN: float = 0.01
MIN_EXTREMITY_DUAL_ANGLE_DEG: float = 3.5
MIN_CALLUS_DORSUM_ROUGHNESS_DELTA: float = 0.12
MAX_EXTREMITY_DELIT_DELTA_E00: float = 4.0
MIN_PALM_DORSAL_CONTRAST_RATIO: float = 0.02
MIN_NAIL_NORMAL_MEAN_Z: float = 0.96


@dataclass(frozen=True)
class ExtremityVerificationReport:
    """Deterministic fail-closed report enforcing ``NEG-EX02`` through ``NEG-EX07``."""

    passed: bool
    exit_code: int
    compress_mean_z: float
    stretch_mean_z: float
    dual_state_mean_angle_deg: float
    glabrous_fuzz_mean: float | None
    callus_dorsum_roughness_delta: float | None
    delit_delta_e00: float | None
    palm_dorsal_luma_contrast: float | None
    nail_normal_mean_z: float | None
    displacement_max_mm: float
    nail_ridge_max_mm: float | None
    violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "compress_mean_z": round(self.compress_mean_z, 5),
            "stretch_mean_z": round(self.stretch_mean_z, 5),
            "dual_state_mean_angle_deg": round(self.dual_state_mean_angle_deg, 4),
            "glabrous_fuzz_mean": (
                round(self.glabrous_fuzz_mean, 5) if self.glabrous_fuzz_mean is not None else None
            ),
            "callus_dorsum_roughness_delta": (
                round(self.callus_dorsum_roughness_delta, 5)
                if self.callus_dorsum_roughness_delta is not None
                else None
            ),
            "delit_delta_e00": (
                round(self.delit_delta_e00, 4) if self.delit_delta_e00 is not None else None
            ),
            "palm_dorsal_luma_contrast": (
                round(self.palm_dorsal_luma_contrast, 5)
                if self.palm_dorsal_luma_contrast is not None
                else None
            ),
            "nail_normal_mean_z": (
                round(self.nail_normal_mean_z, 5) if self.nail_normal_mean_z is not None else None
            ),
            "displacement_max_mm": round(self.displacement_max_mm, 4),
            "nail_ridge_max_mm": (
                round(self.nail_ridge_max_mm, 4) if self.nail_ridge_max_mm is not None else None
            ),
            "violations": list(self.violations),
        }


def _luminance(rgb01: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb01, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return np.asarray(
            0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2], dtype=np.float64
        )
    return np.asarray(arr.reshape(arr.shape[0], arr.shape[1]), dtype=np.float64)


def _decode_scalar_png(path: Path) -> np.ndarray:
    raw = decode_png_strict(path).pixels.astype(np.float32) / 255.0
    if raw.ndim == 3:
        return np.asarray(raw[..., 0], dtype=np.float32)
    return np.asarray(raw, dtype=np.float32)


def _compute_active_region_mask(
    region_mask_atlases: Sequence[np.ndarray] | None,
) -> np.ndarray | None:
    if not region_mask_atlases:
        return None
    combined: np.ndarray | None = None
    for atlas in region_mask_atlases:
        arr = np.asarray(atlas, dtype=np.float32)
        atlas_max = np.max(arr, axis=-1) if arr.ndim == 3 else arr
        combined = atlas_max if combined is None else np.maximum(combined, atlas_max)
    if combined is None:
        return None
    return np.asarray(combined > 0.15, dtype=bool)


def verify_extremity_skin_arrays(
    *,
    bank: ExtremityWrinkleBankSpec,
    compress_normal: np.ndarray,
    stretch_normal: np.ndarray,
    delit_albedo_rgb01: np.ndarray | None = None,
    reference_albedo_rgb01: np.ndarray | None = None,
    roughness_map: np.ndarray | None = None,
    fuzz_mask_map: np.ndarray | None = None,
    displacement_mm: np.ndarray | None = None,
    region_mask_atlases: Sequence[np.ndarray] | None = None,
    glabrous_mask: np.ndarray | None = None,
    nail_plate_mask: np.ndarray | None = None,
    callus_mask: np.ndarray | None = None,
    dorsum_mask: np.ndarray | None = None,
    nail_micro_normal: np.ndarray | None = None,
    require_palm_dorsal_contrast: bool = False,
) -> ExtremityVerificationReport:
    """Verify baked extremity PBR arrays against ``NEG-EX02`` through ``NEG-EX07``."""
    contract_violations: list[str] = []
    quality_violations: list[str] = []

    # NEG-EX06: Physical displacement & nail ridge ceilings.
    ceiling = domain_displacement_ceiling_mm(bank.anatomical_domain)
    if not math.isfinite(bank.displacement_max_mm) or bank.displacement_max_mm > ceiling:
        contract_violations.append(
            f"NEG-EX06: bank displacement_max_mm ({bank.displacement_max_mm:.3f}) > {ceiling:.2f} mm."
        )
    if displacement_mm is not None:
        max_disp = float(np.max(np.abs(np.asarray(displacement_mm, dtype=np.float64))))
        if not math.isfinite(max_disp) or max_disp > ceiling + 1e-4:
            contract_violations.append(
                f"NEG-EX06: displacement_mm max magnitude ({max_disp:.3f} mm) exceeds "
                f"ceiling ({ceiling:.2f} mm) for domain '{bank.anatomical_domain}'."
            )

    nail_ridge_mm = float(bank.nail_subpack.ridge_max_mm) if bank.nail_subpack is not None else None
    if nail_ridge_mm is not None and (
        not math.isfinite(nail_ridge_mm) or nail_ridge_mm > MAX_NAIL_RIDGE_MM
    ):
        contract_violations.append(
            f"NEG-EX06: nail ridge_max_mm ({nail_ridge_mm:.3f} mm) > {MAX_NAIL_RIDGE_MM:.2f} mm."
        )

    # NEG-EX07: External generative reference provenance lock.
    if bank.provenance.is_external_generative and bank.provenance.training_allowed:
        contract_violations.append(
            "NEG-EX07: external generative plate provenance MUST set training_allowed=False."
        )

    # Tangent normal integrity.
    comp_z = float(np.mean(compress_normal[..., 2]))
    str_z = float(np.mean(stretch_normal[..., 2]))
    if not math.isfinite(comp_z) or comp_z < MIN_TANGENT_NORMAL_MEAN_Z:
        quality_violations.append(
            f"NEG-EX03: compress_normal mean Z ({comp_z:.4f}) < {MIN_TANGENT_NORMAL_MEAN_Z}."
        )
    if not math.isfinite(str_z) or str_z < MIN_TANGENT_NORMAL_MEAN_Z:
        quality_violations.append(
            f"NEG-EX03: stretch_normal mean Z ({str_z:.4f}) < {MIN_TANGENT_NORMAL_MEAN_Z}."
        )

    # NEG-EX02: Glabrous palm/plantar/heel & nail regions MUST have fuzz_mask mean <= 0.01.
    glabrous_fuzz_mean: float | None = None
    if fuzz_mask_map is not None:
        fuzz = np.asarray(fuzz_mask_map, dtype=np.float64)
        zero_fuzz_region = np.zeros(fuzz.shape, dtype=bool)
        if glabrous_mask is not None:
            zero_fuzz_region |= np.asarray(glabrous_mask, dtype=np.float32) > 0.5
        if nail_plate_mask is not None:
            zero_fuzz_region |= np.asarray(nail_plate_mask, dtype=np.float32) > 0.5
        if callus_mask is not None:
            zero_fuzz_region |= np.asarray(callus_mask, dtype=np.float32) > 0.5
        if np.any(zero_fuzz_region):
            glabrous_fuzz_mean = float(np.mean(fuzz[zero_fuzz_region]))
            if not math.isfinite(glabrous_fuzz_mean) or glabrous_fuzz_mean > MAX_GLABROUS_FUZZ_MEAN:
                quality_violations.append(
                    f"NEG-EX02: glabrous/nail fuzz_mask mean ({glabrous_fuzz_mean:.4f}) "
                    f"> {MAX_GLABROUS_FUZZ_MEAN:.2f} (vellus hair forbidden on glabrous/nail zones)."
                )

    # NEG-EX03: Dual-state angular difference >= 3.5 deg in active regions.
    active_mask = _compute_active_region_mask(region_mask_atlases)
    dual_angle_deg = compute_dual_state_angular_diff_deg(
        compress_normal, stretch_normal, active_mask=active_mask
    )
    if not math.isfinite(dual_angle_deg) or dual_angle_deg < MIN_EXTREMITY_DUAL_ANGLE_DEG:
        quality_violations.append(
            f"NEG-EX03: compress vs stretch mean angular diff ({dual_angle_deg:.2f} deg) "
            f"< {MIN_EXTREMITY_DUAL_ANGLE_DEG:.1f} deg (degenerate static normal map)."
        )

    # NEG-EX04: Callus vs dorsum roughness anatomical monotonicity (>= 0.12 for foot_ankle).
    callus_delta: float | None = None
    if roughness_map is not None and callus_mask is not None and dorsum_mask is not None:
        rough = np.asarray(roughness_map, dtype=np.float64)
        c_sel = np.asarray(callus_mask, dtype=np.float32) > 0.5
        d_sel = np.asarray(dorsum_mask, dtype=np.float32) > 0.5
        if np.any(c_sel) and np.any(d_sel):
            callus_delta = float(np.mean(rough[c_sel]) - np.mean(rough[d_sel]))
            if bank.anatomical_domain == "foot_ankle" and (
                not math.isfinite(callus_delta) or callus_delta < MIN_CALLUS_DORSUM_ROUGHNESS_DELTA
            ):
                quality_violations.append(
                    f"NEG-EX04: heel/plantar callus minus dorsum roughness delta "
                    f"({callus_delta:.4f}) < {MIN_CALLUS_DORSUM_ROUGHNESS_DELTA:.2f}."
                )

    # NEG-EX05: Fitzpatrick I-VI delighting ΔE2000 <= 4.0 and palm/dorsal contrast preserved.
    delit_de00: float | None = None
    palm_dorsal_contrast: float | None = None
    if delit_albedo_rgb01 is not None:
        delit_rgb = np.clip(np.asarray(delit_albedo_rgb01, dtype=np.float64), 0.0, 1.0)
        if reference_albedo_rgb01 is not None:
            ref_rgb = np.clip(np.asarray(reference_albedo_rgb01, dtype=np.float64), 0.0, 1.0)
            lab_pred = rgb_to_lab(delit_rgb, is_linear=False)
            lab_ref = rgb_to_lab(ref_rgb, is_linear=False)
            de_map = ciede2000_delta_e(lab_pred, lab_ref)
            if active_mask is not None and np.any(active_mask):
                delit_de00 = float(np.mean(de_map[active_mask]))
            else:
                delit_de00 = float(np.mean(de_map))
            if not math.isfinite(delit_de00) or delit_de00 > MAX_EXTREMITY_DELIT_DELTA_E00:
                quality_violations.append(
                    f"NEG-EX05: delit albedo CIEDE2000 ({delit_de00:.3f}) "
                    f"> {MAX_EXTREMITY_DELIT_DELTA_E00:.1f}."
                )

        if glabrous_mask is not None and dorsum_mask is not None:
            g_sel = np.asarray(glabrous_mask, dtype=np.float32) > 0.5
            d_sel = np.asarray(dorsum_mask, dtype=np.float32) > 0.5
            if np.any(g_sel) and np.any(d_sel):
                lum_delit = _luminance(delit_rgb)
                palm_dorsal_contrast = float(np.mean(lum_delit[g_sel]) - np.mean(lum_delit[d_sel]))
                ref_contrast = 0.0
                if reference_albedo_rgb01 is not None:
                    lum_ref = _luminance(reference_albedo_rgb01)
                    ref_contrast = float(np.mean(lum_ref[g_sel]) - np.mean(lum_ref[d_sel]))
                if ref_contrast >= 0.04 and palm_dorsal_contrast < max(
                    0.5 * ref_contrast, MIN_PALM_DORSAL_CONTRAST_RATIO
                ):
                    quality_violations.append(
                        f"NEG-EX05: palm/plantar vs dorsal contrast flattened "
                        f"({palm_dorsal_contrast:.4f} vs ref {ref_contrast:.4f})."
                    )
                elif (
                    require_palm_dorsal_contrast
                    and palm_dorsal_contrast < MIN_PALM_DORSAL_CONTRAST_RATIO
                ):
                    quality_violations.append(
                        f"NEG-EX05: palm/plantar vs dorsal luminance contrast "
                        f"({palm_dorsal_contrast:.4f}) < {MIN_PALM_DORSAL_CONTRAST_RATIO:.2f}."
                    )

    # Nail micro-normal Z-mean check (>= 0.96).
    nail_mean_z: float | None = None
    if nail_micro_normal is not None:
        n_arr = np.asarray(nail_micro_normal, dtype=np.float64)
        if nail_plate_mask is not None and np.any(np.asarray(nail_plate_mask) > 0.25):
            nail_mean_z = float(np.mean(n_arr[..., 2][np.asarray(nail_plate_mask) > 0.25]))
        else:
            nail_mean_z = float(np.mean(n_arr[..., 2]))
        if not math.isfinite(nail_mean_z) or nail_mean_z < MIN_NAIL_NORMAL_MEAN_Z:
            quality_violations.append(
                f"Nail micro-normal mean Z ({nail_mean_z:.4f}) < {MIN_NAIL_NORMAL_MEAN_Z:.2f}."
            )

    all_violations = tuple(contract_violations + quality_violations)
    passed = len(all_violations) == 0
    if passed:
        exit_code = 0
    elif contract_violations:
        exit_code = 10
    else:
        exit_code = 40

    return ExtremityVerificationReport(
        passed=passed,
        exit_code=exit_code,
        compress_mean_z=comp_z,
        stretch_mean_z=str_z,
        dual_state_mean_angle_deg=dual_angle_deg,
        glabrous_fuzz_mean=glabrous_fuzz_mean,
        callus_dorsum_roughness_delta=callus_delta,
        delit_delta_e00=delit_de00,
        palm_dorsal_luma_contrast=palm_dorsal_contrast,
        nail_normal_mean_z=nail_mean_z,
        displacement_max_mm=float(bank.displacement_max_mm),
        nail_ridge_max_mm=nail_ridge_mm,
        violations=all_violations,
    )


def verify_extremity_bank_file(bank_json_path: str | Path) -> ExtremityVerificationReport:
    """Load ``extremity_wrinkle_bank.json`` and verify all serialized maps on disk."""
    p = Path(bank_json_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if "schemaVersion" in raw:
        bank = ExtremityWrinkleBankSpec.from_aether_wire_dict(raw)
    else:
        bank = ExtremityWrinkleBankSpec.model_validate(raw)

    base_dir = p.parent
    comp_n = decode_tangent_normal_png(base_dir / bank.compress_normal_map)
    str_n = decode_tangent_normal_png(base_dir / bank.stretch_normal_map)

    delit_rgb: np.ndarray | None = None
    if bank.delit_albedo_map and (base_dir / bank.delit_albedo_map).is_file():
        delit_rgb = (
            decode_png_strict(base_dir / bank.delit_albedo_map).pixels.astype(np.float32) / 255.0
        )

    rough_map: np.ndarray | None = None
    if bank.roughness_map and (base_dir / bank.roughness_map).is_file():
        rough_map = _decode_scalar_png(base_dir / bank.roughness_map)

    fuzz_map: np.ndarray | None = None
    if bank.fuzz_mask_map and (base_dir / bank.fuzz_mask_map).is_file():
        fuzz_map = _decode_scalar_png(base_dir / bank.fuzz_mask_map)

    disp_mm: np.ndarray | None = None
    if bank.displacement_map and (base_dir / bank.displacement_map).is_file():
        disp_mm = np.asarray(
            np.load(base_dir / bank.displacement_map, allow_pickle=False), dtype=np.float32
        )

    atlases: list[np.ndarray] = []
    for rel in bank.region_mask_maps:
        ap = base_dir / rel
        if ap.is_file():
            atlases.append(decode_png_strict(ap).pixels.astype(np.float32) / 255.0)

    nail_n: np.ndarray | None = None
    if (
        bank.nail_subpack is not None
        and bank.nail_subpack.nail_micro_normal_map
        and (base_dir / bank.nail_subpack.nail_micro_normal_map).is_file()
    ):
        nail_n = decode_tangent_normal_png(base_dir / bank.nail_subpack.nail_micro_normal_map)

    glabrous_mask: np.ndarray | None = None
    nail_mask: np.ndarray | None = None
    callus_mask: np.ndarray | None = None
    dorsum_mask: np.ndarray | None = None
    masks_npz = base_dir / "anatomical_masks.npz"
    if masks_npz.is_file():
        with np.load(masks_npz, allow_pickle=False) as loaded:
            if "glabrous_mask" in loaded:
                glabrous_mask = np.asarray(loaded["glabrous_mask"], dtype=np.float32)
            if "nail_plate_mask" in loaded:
                nail_mask = np.asarray(loaded["nail_plate_mask"], dtype=np.float32)
            if "callus_mask" in loaded:
                callus_mask = np.asarray(loaded["callus_mask"], dtype=np.float32)
            if "dorsum_mask" in loaded:
                dorsum_mask = np.asarray(loaded["dorsum_mask"], dtype=np.float32)

    return verify_extremity_skin_arrays(
        bank=bank,
        compress_normal=comp_n,
        stretch_normal=str_n,
        delit_albedo_rgb01=delit_rgb,
        roughness_map=rough_map,
        fuzz_mask_map=fuzz_map,
        displacement_mm=disp_mm,
        region_mask_atlases=atlases,
        glabrous_mask=glabrous_mask,
        nail_plate_mask=nail_mask,
        callus_mask=callus_mask,
        dorsum_mask=dorsum_mask,
        nail_micro_normal=nail_n,
    )

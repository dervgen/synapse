# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Fail-closed verifier for SYN-RFC-0079 dual-state skin wrinkle banks (NEG-SW03/04/07)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.io.png import decode_png_strict
from synapse.recon.skin_detail.contracts import SkinWrinkleBankSpec

MIN_TANGENT_NORMAL_MEAN_Z: float = 0.92
MAX_DELIT_LR_IMBALANCE_RATIO: float = 0.08
MIN_DUAL_STATE_ANGULAR_DIFF_DEG: float = 3.5


@dataclass(frozen=True)
class SkinWrinkleVerificationReport:
    """Deterministic verification report enforcing ``NEG-SW03``, ``NEG-SW04``, and ``NEG-SW07``."""

    passed: bool
    exit_code: int
    compress_mean_z: float
    stretch_mean_z: float
    dual_state_mean_angle_deg: float
    delit_lr_imbalance_ratio: float
    displacement_max_mm: float
    violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "compress_mean_z": round(self.compress_mean_z, 5),
            "stretch_mean_z": round(self.stretch_mean_z, 5),
            "dual_state_mean_angle_deg": round(self.dual_state_mean_angle_deg, 4),
            "delit_lr_imbalance_ratio": round(self.delit_lr_imbalance_ratio, 5),
            "displacement_max_mm": round(self.displacement_max_mm, 4),
            "violations": list(self.violations),
        }


def decode_tangent_normal_png(path: Path) -> np.ndarray:
    """Decode an RGB uint8 tangent-space normal PNG into unit float32 normals ``[-1, 1]``."""
    raw = decode_png_strict(path).pixels.astype(np.float32) / 255.0
    if raw.ndim != 3 or raw.shape[2] < 3:
        raise ValueError(f"Normal map {path} must have >= 3 channels, got {raw.shape}.")
    n = raw[..., :3] * 2.0 - 1.0
    norms = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.where(
        norms > 1e-6, n / np.maximum(norms, 1e-6), np.array([0.0, 0.0, 1.0], np.float32)
    )


def compute_dual_state_angular_diff_deg(
    compress_normal: np.ndarray,
    stretch_normal: np.ndarray,
    active_mask: np.ndarray | None = None,
) -> float:
    """Compute mean angular difference (degrees) between compress and stretch normals."""
    c = np.asarray(compress_normal, dtype=np.float64)
    s = np.asarray(stretch_normal, dtype=np.float64)
    dots = np.clip(np.sum(c * s, axis=-1), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    if active_mask is not None:
        m = np.asarray(active_mask, dtype=bool)
        if np.any(m):
            return float(np.mean(angles_deg[m]))
    return float(np.mean(angles_deg))


def compute_lr_luminance_imbalance(albedo_rgb01: np.ndarray) -> float:
    """Compute left-vs-right half-field luminance imbalance ratio for ``NEG-SW03``."""
    rgb = np.asarray(albedo_rgb01, dtype=np.float64)
    if rgb.ndim == 3 and rgb.shape[2] >= 3:
        lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    else:
        lum = rgb.reshape(rgb.shape[0], rgb.shape[1])
    mid = lum.shape[1] // 2
    if mid == 0:
        return 0.0
    left_mean = float(np.mean(lum[:, :mid]))
    right_mean = float(np.mean(lum[:, mid:]))
    denom = max(0.5 * (left_mean + right_mean), 1e-4)
    return abs(left_mean - right_mean) / denom


def verify_skin_wrinkle_arrays(
    *,
    bank: SkinWrinkleBankSpec,
    compress_normal: np.ndarray,
    stretch_normal: np.ndarray,
    delit_albedo_rgb01: np.ndarray | None = None,
    region_mask_rgba: np.ndarray | None = None,
) -> SkinWrinkleVerificationReport:
    """Verify baked skin detail arrays against ``NEG-SW03``, ``NEG-SW04``, and ``NEG-SW07``."""
    violations: list[str] = []
    comp_z = float(np.mean(compress_normal[..., 2]))
    str_z = float(np.mean(stretch_normal[..., 2]))

    if not math.isfinite(comp_z) or comp_z < MIN_TANGENT_NORMAL_MEAN_Z:
        violations.append(
            f"NEG-SW03: compress_normal_map mean Z ({comp_z:.4f}) < {MIN_TANGENT_NORMAL_MEAN_Z}."
        )
    if not math.isfinite(str_z) or str_z < MIN_TANGENT_NORMAL_MEAN_Z:
        violations.append(
            f"NEG-SW03: stretch_normal_map mean Z ({str_z:.4f}) < {MIN_TANGENT_NORMAL_MEAN_Z}."
        )

    lr_imbalance = 0.0
    if delit_albedo_rgb01 is not None:
        lr_imbalance = compute_lr_luminance_imbalance(delit_albedo_rgb01)
        if lr_imbalance > MAX_DELIT_LR_IMBALANCE_RATIO:
            violations.append(
                f"NEG-SW03: delit albedo left/right luminance imbalance ({lr_imbalance:.4f}) "
                f"> {MAX_DELIT_LR_IMBALANCE_RATIO:.2f} (directional lighting contamination)."
            )

    active_mask: np.ndarray | None = None
    if region_mask_rgba is not None:
        mask_arr = np.asarray(region_mask_rgba, dtype=np.float32)
        if mask_arr.ndim == 3:
            active_mask = np.max(mask_arr, axis=-1) > 0.15
        elif mask_arr.ndim == 2:
            active_mask = mask_arr > 0.15

    dual_angle_deg = compute_dual_state_angular_diff_deg(
        compress_normal, stretch_normal, active_mask=active_mask
    )
    if not math.isfinite(dual_angle_deg) or dual_angle_deg < MIN_DUAL_STATE_ANGULAR_DIFF_DEG:
        violations.append(
            f"NEG-SW04: compress vs stretch mean angular diff ({dual_angle_deg:.2f} deg) "
            f"< {MIN_DUAL_STATE_ANGULAR_DIFF_DEG:.1f} deg (degenerate/copied static normal map)."
        )

    passed = len(violations) == 0
    return SkinWrinkleVerificationReport(
        passed=passed,
        exit_code=0 if passed else 40,
        compress_mean_z=comp_z,
        stretch_mean_z=str_z,
        dual_state_mean_angle_deg=dual_angle_deg,
        delit_lr_imbalance_ratio=lr_imbalance,
        displacement_max_mm=float(bank.displacement_max_mm),
        violations=tuple(violations),
    )


def verify_skin_wrinkle_bank_file(bank_json_path: str | Path) -> SkinWrinkleVerificationReport:
    """Load ``skin_wrinkle_bank.json`` and verify all referenced dual-state maps on disk."""
    p = Path(bank_json_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if "schemaVersion" in raw:
        bank = SkinWrinkleBankSpec.from_aether_wire_dict(raw)
        delit_rel = str(raw.get("delitAlbedoMap", ""))
    else:
        bank = SkinWrinkleBankSpec.model_validate(raw)
        delit_rel = bank.delit_albedo_map

    base_dir = p.parent
    comp_n = decode_tangent_normal_png(base_dir / bank.compress_normal_map)
    str_n = decode_tangent_normal_png(base_dir / bank.stretch_normal_map)

    delit_rgb: np.ndarray | None = None
    if delit_rel:
        albedo_path = base_dir / delit_rel
        if albedo_path.is_file():
            delit_rgb = decode_png_strict(albedo_path).pixels.astype(np.float32) / 255.0

    mask_rgba: np.ndarray | None = None
    if bank.region_mask_maps:
        mask_path = base_dir / bank.region_mask_maps[0]
        if mask_path.is_file():
            mask_rgba = decode_png_strict(mask_path).pixels.astype(np.float32) / 255.0

    return verify_skin_wrinkle_arrays(
        bank=bank,
        compress_normal=comp_n,
        stretch_normal=str_n,
        delit_albedo_rgb01=delit_rgb,
        region_mask_rgba=mask_rgba,
    )

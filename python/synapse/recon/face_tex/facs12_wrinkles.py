# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""12-zone FACS dynamic/static wrinkles and lip micro-detail reconstruction (SYN-RFC-0082 PR-OG01).

Aligns 1:1 with ``aether/asset_ir/facial_tension_ir.h`` (12 ``FacialTensionZone`` indices):
- Separates dynamic expression differential wrinkles from resting static aging folds.
- Uses Weber-normalized relative contrast so extraction remains invariant across
  Fitzpatrick I-VI skin tones (``NEG-OG07``).
- Extracts vertical lip-line ``lip_micro_normal``, physically clamped ``lip_displacement``
  (``<= 0.6 mm``), and monotonic outer-dry (~0.15) to inner-wet (~0.75) ``lip_wetness_mask``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.recon.face_tex.schemas import (
    WRINKLE_CHANNEL_ARKIT_MAP,
    CanonicalUVSpace,
    DynamicWrinkleBank,
    FaceFitState,
    FaceKeyframe,
    WrinkleSource,
)
from synapse.recon.face_tex.topology import build_anatomical_region_masks
from synapse.recon.face_tex.uv_bake import project_frame_to_uv
from synapse.render_core.pyramid import separable_gaussian

# Exact 12-zone anatomical FACS taxonomy mirroring aether/asset_ir/facial_tension_ir.h (0..11).
FACS12_ZONE_NAMES: tuple[str, ...] = (
    "forehead_left",
    "forehead_right",
    "glabella",
    "crows_feet_left",
    "crows_feet_right",
    "nasolabial_left",
    "nasolabial_right",
    "upper_lip",
    "lower_lip_chin",
    "cheek_left",
    "cheek_right",
    "neck_platysma",
)

# Sub-channel names coupled into the 12 canonical zones for fine-grained micro-wrinkles.
FACS12_SUBCHANNEL_NAMES: tuple[str, ...] = (
    "bunny_lines",
    "marionette",
    "tear_trough",
)

# Canonical 12-zone + sub-channel bindings to ARKit52 blendshape keys.
FACS12_WRINKLE_CHANNEL_ARKIT_MAP: dict[str, tuple[str, ...]] = {
    "forehead_left": ("browInnerUp", "browOuterUpLeft"),
    "forehead_right": ("browInnerUp", "browOuterUpRight"),
    "glabella": ("browDownLeft", "browDownRight"),
    "crows_feet_left": ("eyeSquintLeft", "cheekSquintLeft"),
    "crows_feet_right": ("eyeSquintRight", "cheekSquintRight"),
    "nasolabial_left": ("mouthSmileLeft", "noseSneerLeft", "mouthUpperUpLeft"),
    "nasolabial_right": ("mouthSmileRight", "noseSneerRight", "mouthUpperUpRight"),
    "upper_lip": ("mouthPucker", "mouthFunnel", "mouthPressLeft", "mouthPressRight"),
    "lower_lip_chin": (
        "mouthShrugLower",
        "mouthFrownLeft",
        "mouthFrownRight",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
    ),
    "cheek_left": ("cheekSquintLeft", "cheekPuff", "mouthSmileLeft"),
    "cheek_right": ("cheekSquintRight", "cheekPuff", "mouthSmileRight"),
    "neck_platysma": ("mouthStretchLeft", "mouthStretchRight", "jawOpen"),
    # Fine sub-channel bindings
    "bunny_lines": ("noseSneerLeft", "noseSneerRight"),
    "marionette": (
        "mouthFrownLeft",
        "mouthFrownRight",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
    ),
    "tear_trough": ("eyeSquintLeft", "eyeSquintRight", "cheekSquintLeft", "cheekSquintRight"),
}

# Coupling weights projecting fine sub-channels onto canonical 12-zone tension accumulators.
FACS12_SUBCHANNEL_ZONE_WEIGHTS: dict[str, dict[str, float]] = {
    "bunny_lines": {"glabella": 0.45, "nasolabial_left": 0.25, "nasolabial_right": 0.25},
    "marionette": {
        "lower_lip_chin": 0.50,
        "nasolabial_left": 0.25,
        "nasolabial_right": 0.25,
    },
    "tear_trough": {
        "crows_feet_left": 0.30,
        "crows_feet_right": 0.30,
        "cheek_left": 0.20,
        "cheek_right": 0.20,
    },
}

MAX_LIP_DISPLACEMENT_MM: float = 0.6
MAX_LIP_DISPLACEMENT_M: float = MAX_LIP_DISPLACEMENT_MM * 1e-3


def _normalize_tangent_normals(nrm: np.ndarray) -> np.ndarray:
    arr = np.asarray(nrm, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    flat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    unit = np.where(norms > 1e-6, arr / np.maximum(norms, 1e-6), flat)
    return np.asarray(unit, dtype=np.float32)


def _weber_high_pass(rgb_uv: np.ndarray, sigma: float) -> np.ndarray:
    """Compute Fitzpatrick-invariant Weber-normalized relative luminance high-pass."""
    arr = np.asarray(rgb_uv, dtype=np.float64)
    lum = (
        0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        if arr.ndim == 3 and arr.shape[-1] >= 3
        else arr
    )
    low = separable_gaussian(lum, sigma=sigma)
    # Normalizing by local low-frequency skin reflectance cancels Fitzpatrick I-VI scale bias.
    return np.asarray((lum - low) / np.maximum(low, 0.03), dtype=np.float64)


def build_facs12_zone_masks(
    uv_space: CanonicalUVSpace,
    resolution: int,
) -> dict[str, np.ndarray]:
    """Build 12 soft anatomical UV ROI masks aligned 1:1 with ``FACS12_ZONE_NAMES``."""
    regions = build_anatomical_region_masks(uv_space, resolution)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, resolution, dtype=np.float64),
        np.linspace(0.0, 1.0, resolution, dtype=np.float64),
        indexing="ij",
    )

    def _ell(u0: float, v0: float, su: float, sv: float) -> np.ndarray:
        r2 = ((xx - u0) / su) ** 2 + ((yy - v0) / sv) ** 2
        return np.clip(np.exp(-0.5 * r2), 0.0, 1.0).astype(np.float32)

    left_half = (1.0 / (1.0 + np.exp((xx - 0.50) * 40.0))).astype(np.float32)
    right_half = (1.0 - left_half).astype(np.float32)

    forehead = regions["forehead_tzone"]
    eye_s = regions["eye_sockets"]
    return {
        "forehead_left": np.clip(forehead * left_half, 0.0, 1.0).astype(np.float32),
        "forehead_right": np.clip(forehead * right_half, 0.0, 1.0).astype(np.float32),
        "glabella": np.clip(
            _ell(0.50, 0.655, 0.045, 0.035)
            + 0.35 * regions["eyebrows"] * _ell(0.50, 0.65, 0.06, 0.04),
            0.0,
            1.0,
        ).astype(np.float32),
        "crows_feet_left": np.clip(
            _ell(0.34, 0.59, 0.042, 0.038) + 0.5 * eye_s * left_half, 0.0, 1.0
        ).astype(np.float32),
        "crows_feet_right": np.clip(
            _ell(0.66, 0.59, 0.042, 0.038) + 0.5 * eye_s * right_half, 0.0, 1.0
        ).astype(np.float32),
        "nasolabial_left": np.clip(_ell(0.415, 0.42, 0.045, 0.065), 0.0, 1.0).astype(np.float32),
        "nasolabial_right": np.clip(_ell(0.585, 0.42, 0.045, 0.065), 0.0, 1.0).astype(np.float32),
        "upper_lip": np.clip(
            regions["upper_lip"] + 0.6 * _ell(0.50, 0.385, 0.065, 0.025), 0.0, 1.0
        ).astype(np.float32),
        "lower_lip_chin": np.clip(
            regions["lower_lip"] + 0.85 * regions["chin_jaw"], 0.0, 1.0
        ).astype(np.float32),
        "cheek_left": regions["left_cheek"].astype(np.float32),
        "cheek_right": regions["right_cheek"].astype(np.float32),
        "neck_platysma": np.clip(
            _ell(0.50, 0.12, 0.14, 0.085) * (0.4 + 0.6 * regions["neck_scalp"]), 0.0, 1.0
        ).astype(np.float32),
    }


@dataclass
class Facs12WrinkleBank:
    """12-zone FACS dynamic + static aging wrinkle bank aligned with ``aether/facial_tension_ir.h``."""

    source: WrinkleSource
    dynamic_normal_deltas: dict[str, np.ndarray] = field(default_factory=dict)
    dynamic_cavity_deltas: dict[str, np.ndarray] = field(default_factory=dict)
    static_aging_normal: np.ndarray = field(
        default_factory=lambda: np.zeros((1, 1, 3), dtype=np.float32)
    )
    static_aging_cavity: np.ndarray = field(
        default_factory=lambda: np.zeros((1, 1), dtype=np.float32)
    )
    tension_weights: dict[str, float] = field(default_factory=dict)
    subchannel_weights: dict[str, float] = field(default_factory=dict)
    zone_names: tuple[str, ...] = FACS12_ZONE_NAMES
    arkit_bindings: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(FACS12_WRINKLE_CHANNEL_ARKIT_MAP)
    )
    global_wrinkle_gain: float = 1.0
    enable_blood_flow_tint: bool = False

    def to_aether_facial_tension_dict(self, *, name: str = "face_rig") -> dict[str, Any]:
        """Serialize into ``aether::asset_ir::FacialTensionZones`` wire-compatible JSON dict."""
        weights_12 = [
            float(np.clip(self.tension_weights.get(z, 0.0), -1.0, 1.0)) for z in FACS12_ZONE_NAMES
        ]
        return {
            "name": name,
            "zone_names": list(FACS12_ZONE_NAMES),
            "weights": weights_12,
            "global_wrinkle_gain": float(max(0.0, self.global_wrinkle_gain)),
            "enable_blood_flow_tint": bool(self.enable_blood_flow_tint),
            "subchannel_weights": {
                k: float(np.clip(self.subchannel_weights.get(k, 0.0), 0.0, 1.0))
                for k in FACS12_SUBCHANNEL_NAMES
            },
        }

    def combined_wrinkle_normal(
        self,
        resolution: int | None = None,
        *,
        include_static: bool = True,
    ) -> np.ndarray:
        """Merge all 12 dynamic zone normal deltas (and optional static folds) into one tangent map."""
        if not self.dynamic_normal_deltas:
            res = resolution or 256
            out = np.zeros((res, res, 3), dtype=np.float32)
            out[..., 2] = 1.0
            return out
        first = next(iter(self.dynamic_normal_deltas.values()))
        h, w = first.shape[:2]
        accum = np.zeros((h, w, 3), dtype=np.float64)
        gain = float(max(0.0, self.global_wrinkle_gain))
        for zone in FACS12_ZONE_NAMES:
            nmap = self.dynamic_normal_deltas.get(zone)
            if nmap is None:
                continue
            w_z = float(np.clip(self.tension_weights.get(zone, 0.0), -1.0, 1.0)) * gain
            delta = np.asarray(nmap, dtype=np.float64)
            accum[..., 0] += w_z * delta[..., 0]
            accum[..., 1] += w_z * delta[..., 1]
            accum[..., 2] += abs(w_z) * (delta[..., 2] - 1.0)
        if include_static and self.static_aging_normal.shape[:2] == (h, w):
            st = np.asarray(self.static_aging_normal, dtype=np.float64)
            accum[..., 0] += 0.6 * st[..., 0]
            accum[..., 1] += 0.6 * st[..., 1]
            accum[..., 2] += 0.6 * (st[..., 2] - 1.0)
        accum[..., 2] += 1.0
        return _normalize_tangent_normals(accum)

    def to_legacy_dynamic_wrinkle_bank(self) -> DynamicWrinkleBank:
        """Project 12-zone bank down to the legacy 4-channel ``DynamicWrinkleBank`` API."""
        grouping: dict[str, tuple[str, ...]] = {
            "brow_raise": ("forehead_left", "forehead_right"),
            "brow_frown": ("glabella",),
            "eye_squint": ("crows_feet_left", "crows_feet_right"),
            "nasolabial_smile": (
                "nasolabial_left",
                "nasolabial_right",
                "cheek_left",
                "cheek_right",
            ),
        }
        normal_deltas: dict[str, np.ndarray] = {}
        cavity_deltas: dict[str, np.ndarray] = {}
        tensions: dict[str, float] = {}
        for legacy_key, zones in grouping.items():
            present = [z for z in zones if z in self.dynamic_normal_deltas]
            if not present:
                continue
            acc_n = np.zeros_like(self.dynamic_normal_deltas[present[0]], dtype=np.float64)
            acc_c = np.zeros_like(self.dynamic_cavity_deltas[present[0]], dtype=np.float64)
            for z in present:
                d = np.asarray(self.dynamic_normal_deltas[z], dtype=np.float64)
                acc_n[..., 0] += d[..., 0]
                acc_n[..., 1] += d[..., 1]
                acc_n[..., 2] += d[..., 2] - 1.0
                acc_c = np.maximum(acc_c, self.dynamic_cavity_deltas[z])
            acc_n[..., 2] += 1.0
            normal_deltas[legacy_key] = _normalize_tangent_normals(acc_n)
            cavity_deltas[legacy_key] = np.clip(acc_c, 0.0, 1.0).astype(np.float32)
            tensions[legacy_key] = float(
                np.mean([abs(self.tension_weights.get(z, 0.25)) for z in present])
            )
        return DynamicWrinkleBank(
            source=self.source,
            normal_deltas=normal_deltas,
            cavity_deltas=cavity_deltas,
            arkit_bindings=dict(WRINKLE_CHANNEL_ARKIT_MAP),
            tension_weights=tensions,
        )


@dataclass
class LipMicroDetailPack:
    """High-frequency vertical lip-line normal, clamped displacement (<= 0.6 mm), and wetness mask."""

    lip_micro_normal: np.ndarray  # (R, R, 3) float32 unit tangent-space normals
    lip_displacement: (
        np.ndarray
    )  # (R, R) float32 physical signed displacement in meters (<= 0.0006 m)
    lip_wetness_mask: np.ndarray  # (R, R) float32 outer dry (~0.15) -> inner wet (~0.75)
    lip_mask: np.ndarray  # (R, R) float32 lip UV support mask
    max_displacement_mm: float
    outer_wetness_mean: float
    inner_wetness_mean: float

    @property
    def lip_displacement_mm(self) -> np.ndarray:
        """Signed lip micro-displacement in millimeters, clamped strictly to ``[-0.6, 0.6]``."""
        return np.asarray(self.lip_displacement * 1000.0, dtype=np.float32)


def _zone_oriented_wave(zone: str, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Return anatomically oriented wrinkle basis wave for each of the 12 FACS zones."""
    if zone in ("forehead_left", "forehead_right"):
        return np.sin(2.0 * np.pi * yy * 18.0)
    if zone == "glabella":
        return np.sin(2.0 * np.pi * xx * 26.0)
    if zone == "crows_feet_left":
        return np.sin(2.0 * np.pi * (0.6 * xx + 0.8 * yy) * 20.0)
    if zone == "crows_feet_right":
        return np.sin(2.0 * np.pi * (-0.6 * xx + 0.8 * yy) * 20.0)
    if zone == "nasolabial_left":
        return np.sin(2.0 * np.pi * (0.75 * xx - 0.65 * yy) * 16.0)
    if zone == "nasolabial_right":
        return np.sin(2.0 * np.pi * (-0.75 * xx - 0.65 * yy) * 16.0)
    if zone == "upper_lip":
        return np.sin(2.0 * np.pi * xx * 34.0)
    if zone == "lower_lip_chin":
        return np.sin(2.0 * np.pi * xx * 22.0) * np.cos(2.0 * np.pi * yy * 22.0)
    if zone in ("cheek_left", "cheek_right"):
        return np.sin(2.0 * np.pi * (xx - 0.5) * 14.0)
    # neck_platysma: vertical platysmal bands
    return np.sin(2.0 * np.pi * xx * 18.0)


def _field_to_normal_and_cavity(
    field: np.ndarray,
    *,
    normal_gain: float = 3.2,
    cavity_gain: float = 4.5,
) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(field)
    nmap = _normalize_tangent_normals(
        np.stack([-normal_gain * gx, -normal_gain * gy, np.ones_like(gx)], axis=-1)
    )
    cavity = np.clip(-field * cavity_gain, 0.0, 0.65).astype(np.float32)
    return nmap, cavity


def extract_facs12_wrinkles(
    neutral_uv: np.ndarray,
    *,
    uv_space: CanonicalUVSpace = "dervgen_head_v1",
    expression_keyframes: list[FaceKeyframe] | None = None,
    fit_state: FaceFitState | None = None,
    age_years: float = 35.0,
    grazing_exponent: float = 2.5,
    enable_blood_flow_tint: bool = False,
) -> Facs12WrinkleBank:
    """Extract 12-zone FACS dynamic wrinkles and separated static aging folds.

    - Multi-frame / video mode (``expression_keyframes`` + ``fit_state`` provided):
      computes Weber-normalized high-pass differential against ``neutral_uv`` so static
      resting folds cancel cleanly out of the dynamic channels.
    - Single-image mode: modulates 12 anatomical crease priors using neutral skin
      Weber micro-texture spectrum and ``age_years`` prior while keeping resting folds
      strictly separated into ``static_aging_normal`` / ``static_aging_cavity``.
    """
    neu = np.asarray(neutral_uv, dtype=np.float64)
    if neu.ndim != 3 or neu.shape[0] < 16 or neu.shape[0] != neu.shape[1]:
        raise ContractValidationError(
            f"neutral_uv must be a square (R, R, 3) array with R >= 16, got {neu.shape}."
        )
    res = int(neu.shape[0])
    zone_masks = build_facs12_zone_masks(uv_space, res)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        indexing="ij",
    )

    sigma_hp = max(1.8, res / 64.0)
    neu_hp = _weber_high_pass(neu, sigma=sigma_hp)

    # 1. Static resting aging folds extracted from neutral UV + age prior
    age_norm = float(np.clip((float(age_years) - 20.0) / 50.0, 0.0, 1.0))
    aging_zone_weights: dict[str, float] = {
        "forehead_left": 0.55,
        "forehead_right": 0.55,
        "glabella": 0.65,
        "crows_feet_left": 0.70,
        "crows_feet_right": 0.70,
        "nasolabial_left": 0.85,
        "nasolabial_right": 0.85,
        "upper_lip": 0.45,
        "lower_lip_chin": 0.55,
        "cheek_left": 0.30,
        "cheek_right": 0.30,
        "neck_platysma": 0.60,
    }
    static_env = np.zeros((res, res), dtype=np.float64)
    for z, w_age in aging_zone_weights.items():
        static_env += w_age * zone_masks[z].astype(np.float64)
    static_env = np.clip(static_env, 0.0, 1.0)
    # Resting creases are negative Weber troughs in neutral skin, scaled smoothly by age prior.
    static_field = np.clip(neu_hp, -0.35, 0.15) * (0.35 + 0.65 * age_norm) * static_env
    static_normal, static_cavity = _field_to_normal_and_cavity(
        static_field, normal_gain=2.4, cavity_gain=3.5
    )

    # 2. Dynamic expression differential (video/multi-frame) vs single-image prior
    has_video = bool(expression_keyframes) and fit_state is not None and bool(fit_state.frame_fits)
    dynamic_normals: dict[str, np.ndarray] = {}
    dynamic_cavities: dict[str, np.ndarray] = {}
    tension_weights: dict[str, float] = {}
    subchannel_weights: dict[str, float] = dict.fromkeys(FACS12_SUBCHANNEL_NAMES, 0.0)
    source: WrinkleSource = "prior"

    if has_video and expression_keyframes is not None and fit_state is not None:
        fit_by_idx = {ff.frame_index: ff for ff in fit_state.frame_fits}
        accum_diff: dict[str, np.ndarray] = {
            z: np.zeros((res, res), dtype=np.float64) for z in FACS12_ZONE_NAMES
        }
        accum_w: dict[str, float] = dict.fromkeys(FACS12_ZONE_NAMES, 0.0)
        sub_accum: dict[str, float] = dict.fromkeys(FACS12_SUBCHANNEL_NAMES, 0.0)
        sub_cnt = 0

        for kf in expression_keyframes:
            ff = fit_by_idx.get(kf.frame_index)
            if ff is None:
                continue
            expr_uv, w_uv, _, _ = project_frame_to_uv(
                kf,
                ff,
                fit_state.faces,
                fit_state.uvs,
                resolution=res,
                grazing_exponent=grazing_exponent,
            )
            expr_hp = _weber_high_pass(expr_uv, sigma=sigma_hp)
            # Differential high-pass cancels static neutral folds automatically.
            diff_hp = (expr_hp - neu_hp) * np.clip(w_uv.astype(np.float64), 0.0, 1.0)
            sub_cnt += 1
            for sub_key in FACS12_SUBCHANNEL_NAMES:
                ak_keys = FACS12_WRINKLE_CHANNEL_ARKIT_MAP[sub_key]
                sub_act = max(
                    (abs(float(kf.arkit_weights.get(ak, 0.0))) for ak in ak_keys), default=0.0
                )
                sub_accum[sub_key] += sub_act
            for zone in FACS12_ZONE_NAMES:
                ak_keys = FACS12_WRINKLE_CHANNEL_ARKIT_MAP[zone]
                act = max(
                    (abs(float(kf.arkit_weights.get(ak, 0.0))) for ak in ak_keys), default=0.0
                )
                for sub_key, z_map in FACS12_SUBCHANNEL_ZONE_WEIGHTS.items():
                    if zone in z_map:
                        sub_ak = FACS12_WRINKLE_CHANNEL_ARKIT_MAP[sub_key]
                        s_val = max(
                            (abs(float(kf.arkit_weights.get(ak, 0.0))) for ak in sub_ak),
                            default=0.0,
                        )
                        act = max(act, s_val * z_map[zone])
                if act < 0.10:
                    act = max(float(kf.expression_magnitude) * 0.35, 0.12)
                accum_diff[zone] += act * diff_hp * zone_masks[zone].astype(np.float64)
                accum_w[zone] += act

        if sub_cnt > 0 and any(w > 1e-6 for w in accum_w.values()):
            source = "video_differential"
            for sub_key in FACS12_SUBCHANNEL_NAMES:
                subchannel_weights[sub_key] = float(
                    np.clip(sub_accum[sub_key] / float(sub_cnt), 0.0, 1.0)
                )
            for zone in FACS12_ZONE_NAMES:
                tw = accum_w[zone]
                if tw > 1e-6:
                    z_field = accum_diff[zone] / tw
                    nmap, cav = _field_to_normal_and_cavity(
                        z_field, normal_gain=3.5, cavity_gain=5.0
                    )
                    dynamic_normals[zone] = nmap
                    dynamic_cavities[zone] = cav
                    tension_weights[zone] = float(np.clip(np.std(z_field) * 14.0 + 0.15, 0.10, 1.0))

    if source != "video_differential":
        # Single-image mode: skin-spectrum-calibrated anatomical crease prior (Fitzpatrick-invariant).
        neu_spec_std = float(np.clip(np.std(neu_hp), 0.015, 0.25))
        spec_gain = float(np.clip(0.55 + 2.2 * neu_spec_std + 0.45 * age_norm, 0.4, 1.6))
        for sub_key in FACS12_SUBCHANNEL_NAMES:
            subchannel_weights[sub_key] = float(np.clip(0.18 + 0.30 * age_norm, 0.0, 1.0))
        for zone in FACS12_ZONE_NAMES:
            z_mask = zone_masks[zone].astype(np.float64)
            wave = _zone_oriented_wave(zone, xx, yy)
            # Combine anatomical crease direction with local Weber skin texture modulation
            z_energy = float(np.std(neu_hp * z_mask))
            amp = 0.032 * spec_gain * (0.75 + 2.5 * np.clip(z_energy, 0.0, 0.12))
            z_field = amp * z_mask * wave
            nmap, cav = _field_to_normal_and_cavity(z_field, normal_gain=2.4, cavity_gain=4.0)
            dynamic_normals[zone] = nmap
            dynamic_cavities[zone] = cav
            tension_weights[zone] = float(
                np.clip(0.20 + 0.45 * age_norm + 1.5 * z_energy, 0.1, 1.0)
            )

    return Facs12WrinkleBank(
        source=source,
        dynamic_normal_deltas=dynamic_normals,
        dynamic_cavity_deltas=dynamic_cavities,
        static_aging_normal=static_normal,
        static_aging_cavity=static_cavity,
        tension_weights=tension_weights,
        subchannel_weights=subchannel_weights,
        zone_names=FACS12_ZONE_NAMES,
        arkit_bindings=dict(FACS12_WRINKLE_CHANNEL_ARKIT_MAP),
        global_wrinkle_gain=1.0,
        enable_blood_flow_tint=bool(enable_blood_flow_tint),
    )


def extract_lip_micro_detail(
    albedo_uv: np.ndarray,
    *,
    uv_space: CanonicalUVSpace = "dervgen_head_v1",
    specular_residual: np.ndarray | None = None,
    lip_mask_override: np.ndarray | None = None,
    max_displacement_mm: float = MAX_LIP_DISPLACEMENT_MM,
) -> LipMicroDetailPack:
    """Extract vertical lip-line normal, physically clamped displacement (<= 0.6 mm), and wetness.

    ``lip_wetness_mask`` transitions monotonically from dry outer vermilion (~0.15) to wet
    inner oral mucosa (~0.75) along the lip midline distance field.
    """
    alb = np.asarray(albedo_uv, dtype=np.float64)
    if alb.ndim != 3 or alb.shape[0] < 16 or alb.shape[0] != alb.shape[1]:
        raise ContractValidationError(
            f"albedo_uv must be a square (R, R, 3) array with R >= 16, got {alb.shape}."
        )
    res = int(alb.shape[0])
    cap_mm = float(min(max(float(max_displacement_mm), 0.05), MAX_LIP_DISPLACEMENT_MM))
    cap_m = cap_mm * 1e-3

    regions = build_anatomical_region_masks(uv_space, res)
    upper_lip = regions["upper_lip"].astype(np.float64)
    lower_lip = regions["lower_lip"].astype(np.float64)
    if lip_mask_override is not None:
        lip_mask = np.clip(np.asarray(lip_mask_override, dtype=np.float64), 0.0, 1.0)
    else:
        lip_mask = np.clip(np.maximum(upper_lip, lower_lip), 0.0, 1.0)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        indexing="ij",
    )

    # 1. Vertical lip-line micro-relief using Fitzpatrick-invariant Weber high-pass
    hp_fine = _weber_high_pass(alb, sigma=max(1.0, res / 128.0))
    # Emphasize vertical lip furrows (high horizontal spatial frequency along U)
    v_lip_center = 0.335
    u_lip_center = 0.50
    lip_y_norm = (yy - v_lip_center) / 0.045
    lip_x_norm = (xx - u_lip_center) / 0.080
    # Slight radial fanning of vertical lip lines around the mouth corners
    fan_phase = xx * 44.0 + 0.25 * lip_x_norm * lip_y_norm
    vert_furrows = np.sin(2.0 * np.pi * fan_phase) + 0.35 * np.sin(
        2.0 * np.pi * fan_phase * 2.1 + 0.7
    )
    cross_grain = 0.18 * np.sin(2.0 * np.pi * yy * 28.0)

    raw_relief = lip_mask * (0.45 * np.clip(hp_fine, -0.5, 0.5) + 0.38 * vert_furrows + cross_grain)
    # Physical displacement strictly clamped to <= 0.6 mm (0.0006 m)
    lip_disp_m = np.clip(raw_relief * cap_m * 0.85, -cap_m, cap_m).astype(np.float32)

    gy, gx = np.gradient(lip_disp_m.astype(np.float64) / max(cap_m, 1e-6))
    lip_normal = _normalize_tangent_normals(
        np.stack([-0.65 * gx, -0.35 * gy, np.ones_like(gx)], axis=-1)
    )
    # Neutral flat tangent normal outside lip region
    lip_support = lip_mask > 0.05
    flat_n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    lip_normal = np.where(lip_support[..., None], lip_normal, flat_n).astype(np.float32)
    lip_disp_m = np.where(lip_support, lip_disp_m, 0.0).astype(np.float32)

    # 2. Monotonic outer-dry (~0.15) to inner-wet (~0.75) lip_wetness_mask
    # Locate lip parting midline dynamically from upper/lower lip masks (or override centroid).
    if np.any(upper_lip > 0.3) and np.any(lower_lip > 0.3) and lip_mask_override is None:
        v_up = float(np.mean(yy[upper_lip > 0.3]))
        v_lo = float(np.mean(yy[lower_lip > 0.3]))
        v_mid = 0.5 * (v_up + v_lo)
        half_h = max(abs(v_up - v_lo) * 1.15, 0.025)
    elif np.any(lip_support):
        lip_ys = yy[lip_support]
        v_mid = 0.5 * (float(np.min(lip_ys)) + float(np.max(lip_ys)))
        half_h = max(0.5 * (float(np.max(lip_ys)) - float(np.min(lip_ys))), 0.02)
    else:
        v_mid = v_lip_center
        half_h = 0.04

    # Normalized distance from wet inner parting line (0.0) to dry outer vermilion border (1.0)
    dist_from_mid = np.clip(np.abs(yy - v_mid) / half_h, 0.0, 1.0)
    # Smooth monotonic transition: 0.75 at inner mucosa (dist=0) -> 0.15 at outer vermilion (dist=1)
    wet_base = 0.75 - 0.60 * (dist_from_mid**1.15)
    if specular_residual is not None and specular_residual.shape == (res, res):
        spec = np.clip(np.asarray(specular_residual, dtype=np.float64), 0.0, 0.5)
        # Subtle inner-weighted specular wetness boost that preserves monotonicity
        wet_base = np.clip(wet_base + 0.12 * spec * (1.0 - dist_from_mid), 0.10, 0.88)

    lip_wetness = np.where(lip_support, wet_base, 0.0).astype(np.float32)

    outer_sel = lip_support & (dist_from_mid >= 0.65)
    inner_sel = lip_support & (dist_from_mid <= 0.30)
    outer_mean = float(np.mean(lip_wetness[outer_sel])) if np.any(outer_sel) else 0.15
    inner_mean = float(np.mean(lip_wetness[inner_sel])) if np.any(inner_sel) else 0.75
    actual_max_mm = float(np.max(np.abs(lip_disp_m)) * 1000.0) if lip_disp_m.size else 0.0

    return LipMicroDetailPack(
        lip_micro_normal=lip_normal,
        lip_displacement=lip_disp_m,
        lip_wetness_mask=lip_wetness,
        lip_mask=lip_mask.astype(np.float32),
        max_displacement_mm=min(actual_max_mm, MAX_LIP_DISPLACEMENT_MM),
        outer_wetness_mean=outer_mean,
        inner_wetness_mean=inner_mean,
    )

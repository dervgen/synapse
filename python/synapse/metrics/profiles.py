"""3-Tier quality gate profiles with 16-metric threshold evaluation.

Defines three gate profiles (``track_b_video``, ``track_a_asset``,
``rsi_promotion``) with increasing strictness, plus the gate evaluation
logic that compares measured metrics against profile thresholds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "COUTURE_OPTICS_THRESHOLDS",
    "DYNAMIC_4D_THRESHOLDS",
    "FACE_GEN_4K_THRESHOLDS",
    "METRIC_ALIASES",
    "RSI_PROMOTION",
    "RSI_PROMOTION_TARGET",
    "TRACK_A_ASSET",
    "TRACK_B_VIDEO",
    "DomainThresholdName",
    "GateProfileName",
    "GateVerdict",
    "GateViolation",
    "evaluate_gate",
    "evaluate_metrics_gate",
    "get_domain_thresholds",
    "get_profile_thresholds",
    "normalize_metric_dict",
]

# ── Public type alias ────────────────────────────────────────────────
GateProfileName = Literal[
    "track_b_video",
    "track_a_asset",
    "rsi_promotion",
    "rsi_promotion_target",
]
DomainThresholdName = Literal[
    "face_gen_4k",
    "couture_optics",
    "dynamic_4d",
]

# Direction constants
_LOWER = "lower_is_better"
_HIGHER = "higher_is_better"

# Each entry: (threshold, direction)
# direction tells the gate whether the metric is "lower_is_better" or
# "higher_is_better".  For lower_is_better the measured value must be
# <= threshold; for higher_is_better it must be >= threshold.

_METRIC_DIRECTIONS: dict[str, str] = {
    # Temporal
    "temporal_warp_error": _LOWER,
    "flicker_score": _LOWER,
    "fvd": _LOWER,
    # FGPP fidelity
    "depth_rmse_m": _LOWER,
    "scale_invariant_depth_error": _LOWER,
    "normal_angular_error_deg": _LOWER,
    "flow_endpoint_error_px": _LOWER,
    "silhouette_iou": _HIGHER,
    # Roundtrip
    "chamfer_mm": _LOWER,
    "f_score_1mm": _HIGHER,
    "volume_breathing_pct": _LOWER,
    "foot_sliding_cm": _LOWER,
    "bone_length_drift_pct": _LOWER,
    "albedo_delta_e00": _LOWER,
    # Style consistency
    "border_ring_ciede2000": _LOWER,
    "light_dir_error_deg": _LOWER,
    # Roundtrip (additional)
    "f_score_5mm": _HIGHER,
    "watertight_pct": _HIGHER,
    "is_watertight": _HIGHER,
    "non_manifold_edges": _LOWER,
    "non_manifold_edges_count": _LOWER,
    "non_manifold_vertices_count": _LOWER,
    "uv_area_distortion_ratio": _LOWER,
    "uv_stretch": _LOWER,
    "seam_discontinuity_deg": _LOWER,
    "texel_density_variance": _LOWER,
    "discrete_mean_curvature_variance": _LOWER,
    "surface_roughness_var": _LOWER,
    "add_s_norm": _LOWER,
    "reprojection_error_px": _LOWER,
    "dino_cosine_sim": _HIGHER,
    "lpips_vgg": _LOWER,
    "patch_lpips": _LOWER,
    # Image quality & Synapse-Bench scenario aliases
    "psnr_db": _HIGHER,
    "ssim": _HIGHER,
    "ciede2000": _LOWER,
    "lpips": _LOWER,
    "style_color_de": _LOWER,
    "style_light_error_deg": _LOWER,
    "histogram_intersection": _HIGHER,
    # SYN-RFC-0076 / PR-EV02 domain-specific fine-grained metrics
    "identity_drift_core_vs_blind": _LOWER,
    "hf_micro_detail_snr": _HIGHER,
    "albedo_hf_leak_ratio": _LOWER,
    "uv_seam_sss_chromatic_err": _LOWER,
    "transmission_dispersion_energy_err": _LOWER,
    "anisotropy_direction_consistency": _HIGHER,
    "dynamic_cloth_penetration_mm": _LOWER,
    "hair_temporal_flicker_score": _LOWER,
    "multi_subject_clearance_err_mm": _LOWER,
    "viseme_jaw_consistency": _HIGHER,
}

# Bidirectional metric name aliases between scenario JSONs and canonical profiles
METRIC_ALIASES: dict[str, str] = {
    "style_color_de": "border_ring_ciede2000",
    "style_light_error_deg": "light_dir_error_deg",
    "psnr": "psnr_db",
    "non_manifold_edges_count": "non_manifold_edges",
    "uv_stretch": "uv_area_distortion_ratio",
}

# ── Profile threshold tables ────────────────────────────────────────

TRACK_B_VIDEO: dict[str, float] = {
    "temporal_warp_error": 0.020,
    "flicker_score": 0.025,
    "fvd": 300.0,
    "depth_rmse_m": 0.05,
    "scale_invariant_depth_error": 0.30,
    "normal_angular_error_deg": 15.0,
    "flow_endpoint_error_px": 4.0,
    "silhouette_iou": 0.85,
    "chamfer_mm": 8.0,
    "f_score_1mm": 0.40,
    "volume_breathing_pct": 5.0,
    "foot_sliding_cm": 0.5,
    "bone_length_drift_pct": 5.0,
    "albedo_delta_e00": 5.0,
    "border_ring_ciede2000": 3.0,
    "light_dir_error_deg": 20.0,
    "dino_cosine_sim": 0.75,
    "lpips_vgg": 0.25,
}

TRACK_A_ASSET: dict[str, float] = {
    "temporal_warp_error": 0.015,
    "flicker_score": 0.020,
    "fvd": 150.0,
    "depth_rmse_m": 0.04,
    "scale_invariant_depth_error": 0.10,
    "normal_angular_error_deg": 12.0,
    "flow_endpoint_error_px": 2.0,
    "silhouette_iou": 0.88,
    "chamfer_mm": 5.0,
    "f_score_1mm": 0.70,
    "volume_breathing_pct": 3.0,
    "foot_sliding_cm": 0.3,
    "bone_length_drift_pct": 2.0,
    "albedo_delta_e00": 2.5,
    "border_ring_ciede2000": 2.5,
    "light_dir_error_deg": 10.0,
    "dino_cosine_sim": 0.85,
    "lpips_vgg": 0.15,
    "non_manifold_edges": 0.0,
    "f_score_5mm": 0.85,
    "watertight_pct": 100.0,
    "uv_area_distortion_ratio": 1.5,
    "seam_discontinuity_deg": 5.0,
    "texel_density_variance": 0.3,
}

RSI_PROMOTION: dict[str, float] = {
    "temporal_warp_error": 0.015,
    "flicker_score": 0.018,
    "fvd": 50.0,
    "depth_rmse_m": 0.03,
    "scale_invariant_depth_error": 0.05,
    "normal_angular_error_deg": 12.0,
    "flow_endpoint_error_px": 1.0,
    "silhouette_iou": 0.90,
    "chamfer_mm": 4.0,
    "f_score_1mm": 0.90,
    "volume_breathing_pct": 2.5,
    "foot_sliding_cm": 0.2,
    "bone_length_drift_pct": 0.5,
    "albedo_delta_e00": 2.5,
    "border_ring_ciede2000": 2.0,
    "light_dir_error_deg": 5.0,
    "dino_cosine_sim": 0.88,
    "lpips_vgg": 0.12,
    "non_manifold_edges": 0.0,
    "f_score_5mm": 0.95,
    "watertight_pct": 100.0,
    "uv_area_distortion_ratio": 1.4,
    "seam_discontinuity_deg": 4.0,
    "texel_density_variance": 0.25,
}

RSI_PROMOTION_TARGET: dict[str, float] = {
    "temporal_warp_error": 0.015,
    "flicker_score": 0.008,
    "fvd": 50.0,
    "depth_rmse_m": 0.02,
    "scale_invariant_depth_error": 0.05,
    "normal_angular_error_deg": 5.0,
    "flow_endpoint_error_px": 1.0,
    "silhouette_iou": 0.97,
    "chamfer_mm": 1.0,
    "f_score_1mm": 0.90,
    "volume_breathing_pct": 1.5,
    "foot_sliding_cm": 0.1,
    "bone_length_drift_pct": 0.5,
    "albedo_delta_e00": 2.0,
    "border_ring_ciede2000": 1.5,
    "light_dir_error_deg": 5.0,
    "dino_cosine_sim": 0.92,
    "lpips_vgg": 0.08,
    "non_manifold_edges": 0.0,
    "f_score_5mm": 0.98,
    "watertight_pct": 100.0,
    "uv_area_distortion_ratio": 1.2,
    "seam_discontinuity_deg": 2.0,
    "texel_density_variance": 0.15,
}

_PROFILES: dict[GateProfileName, dict[str, float]] = {
    "track_b_video": TRACK_B_VIDEO,
    "track_a_asset": TRACK_A_ASSET,
    "rsi_promotion": RSI_PROMOTION,
    "rsi_promotion_target": RSI_PROMOTION_TARGET,
}


def _normalize_profile_name(profile: str) -> GateProfileName:
    """Resolve case-insensitive profile name or raise ValueError (fail-closed)."""
    norm = profile.strip().lower()
    if norm not in _PROFILES:
        valid = ", ".join(sorted(_PROFILES.keys()))
        raise ValueError(f"Unknown gate profile {profile!r}. Valid profiles: {valid}.")
    return norm


def get_profile_thresholds(profile: GateProfileName | str) -> dict[str, float]:
    """Return a copy of the threshold table for *profile*."""
    norm = _normalize_profile_name(profile)
    return dict(_PROFILES[norm])


# ── Isolated domain-specific threshold tables (SYN-RFC-0076 / RV-469-03) ──
# Kept strictly separate from TRACK_B_VIDEO / TRACK_A_ASSET / RSI_PROMOTION so
# generic evaluate_bundle(strict_coverage=True) runs never fail on domain keys.

FACE_GEN_4K_THRESHOLDS: dict[str, float] = {
    "identity_drift_core_vs_blind": 0.15,
    "hf_micro_detail_snr": 6.0,
    "albedo_hf_leak_ratio": 0.20,
    "uv_seam_sss_chromatic_err": 2.5,
}

COUTURE_OPTICS_THRESHOLDS: dict[str, float] = {
    "transmission_dispersion_energy_err": 0.18,
    "anisotropy_direction_consistency": 0.85,
}

DYNAMIC_4D_THRESHOLDS: dict[str, float] = {
    "dynamic_cloth_penetration_mm": 2.0,
    "hair_temporal_flicker_score": 0.06,
    "multi_subject_clearance_err_mm": 5.0,
    "viseme_jaw_consistency": 0.75,
}

_DOMAIN_THRESHOLDS: dict[DomainThresholdName, dict[str, float]] = {
    "face_gen_4k": FACE_GEN_4K_THRESHOLDS,
    "couture_optics": COUTURE_OPTICS_THRESHOLDS,
    "dynamic_4d": DYNAMIC_4D_THRESHOLDS,
}


def get_domain_thresholds(domain: DomainThresholdName | str) -> dict[str, float]:
    """Return a copy of the isolated domain-specific threshold table for *domain*."""
    norm = domain.strip().lower()
    if norm not in _DOMAIN_THRESHOLDS:
        valid = ", ".join(sorted(_DOMAIN_THRESHOLDS.keys()))
        raise ValueError(f"Unknown domain threshold table {domain!r}. Valid domains: {valid}.")
    return dict(_DOMAIN_THRESHOLDS[norm])


# ── Data classes ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class GateViolation:
    """A single metric threshold violation."""

    metric_name: str
    measured: float
    threshold: float
    direction: str


@dataclass(frozen=True)
class GateVerdict:
    """Result of evaluating measured metrics against a gate profile."""

    passed: bool
    profile: GateProfileName
    violations: list[GateViolation] = field(default_factory=list)
    measured: dict[str, float] = field(default_factory=dict)


# ── Evaluation entry-point ───────────────────────────────────────────


def _extract_metric_value(raw_val: Any) -> float:
    """Extract a scalar float from a raw metric value or result container (e.g. ``FVDResult``)."""
    if isinstance(raw_val, bool):
        return 1.0 if raw_val else 0.0
    if isinstance(raw_val, (int, float)):
        return float(raw_val)
    for attr in ("value", "fvd", "score"):
        candidate = getattr(raw_val, attr, None)
        if candidate is not None and not callable(candidate):
            return float(candidate)
    return float(raw_val)


def normalize_metric_dict(raw: Mapping[str, float]) -> dict[str, float]:
    """Normalize a raw metric dictionary onto canonical SSOT keys and scales.

    Does not mutate *raw*.  Performs:

    1. Scalar extraction (handling ``bool``, numeric types, and result
       containers such as ``FVDResult``, while preserving ``fvd_is_proxy``
       when a proxy ``FVDResult`` is supplied).
    2. Bidirectional alias propagation across :data:`METRIC_ALIASES`
       (including ``uv_stretch`` ↔ ``uv_area_distortion_ratio``).
    3. Explicit ``100.0x`` scale conversion between ``is_watertight``
       (``[0.0, 1.0]``) and ``watertight_pct`` (``[0.0, 100.0]``), clamped to
       valid bounds for finite values while preserving ``NaN``/``Inf`` so
       fail-closed gates still catch non-finite measurements.
    """
    normalized: dict[str, float] = {}
    for key, raw_val in raw.items():
        if getattr(raw_val, "is_proxy_metric", False):
            if key == "fvd":
                normalized["fvd_is_proxy"] = 1.0
            elif key == "dino_cosine_sim":
                normalized["dino_is_proxy"] = 1.0
            elif key == "lpips_vgg":
                normalized["lpips_vgg_is_proxy"] = 1.0
        if isinstance(raw_val, str):
            try:
                normalized[key] = float(raw_val)
            except ValueError:
                continue
        else:
            normalized[key] = _extract_metric_value(raw_val)

    # Bidirectional alias propagation (same-scale aliases)
    for alias, canonical in METRIC_ALIASES.items():
        if alias in normalized and canonical not in normalized:
            normalized[canonical] = normalized[alias]
        elif canonical in normalized and alias not in normalized:
            normalized[alias] = normalized[canonical]

    # Explicit 100x scale bridge: is_watertight [0, 1] <-> watertight_pct [0, 100]
    if "is_watertight" in normalized and "watertight_pct" not in normalized:
        wt_unit = normalized["is_watertight"]
        normalized["watertight_pct"] = (
            max(0.0, min(100.0, wt_unit * 100.0)) if math.isfinite(wt_unit) else wt_unit
        )
    elif "watertight_pct" in normalized and "is_watertight" not in normalized:
        wt_pct = normalized["watertight_pct"]
        normalized["is_watertight"] = (
            max(0.0, min(1.0, wt_pct / 100.0)) if math.isfinite(wt_pct) else wt_pct
        )

    return normalized


def evaluate_metrics_gate(
    measured: dict[str, Any],
    profile: GateProfileName | str,
    scenario_overrides: dict[str, float] | None = None,
) -> GateVerdict:
    """Evaluate *measured* metrics against the thresholds of *profile*.

    Args:
        measured: Mapping of metric name to measured value.
        profile: One of ``"track_b_video"``, ``"track_a_asset"``,
            ``"rsi_promotion"``, ``"rsi_promotion_target"`` (case-insensitive).
        scenario_overrides: Optional per-metric threshold overrides that
            take precedence over the profile defaults.

    Returns:
        A :class:`GateVerdict` indicating pass/fail and listing all
        violations.
    """
    norm_profile = _normalize_profile_name(profile)
    thresholds = dict(_PROFILES[norm_profile])  # shallow copy
    if scenario_overrides:
        thresholds.update(scenario_overrides)

    # Resolve bidirectional aliases in thresholds so overrides using alias
    # names (e.g. "style_color_de") supersede their canonical counterpart
    # (e.g. "border_ring_ciede2000") and vice versa.
    resolved_thresholds: dict[str, float] = {}
    for name, thresh in thresholds.items():
        resolved_thresholds[name] = thresh
        # If this key has an alias counterpart, propagate the threshold
        if name in METRIC_ALIASES:
            canonical = METRIC_ALIASES[name]
            # Only override if the canonical was not explicitly set by the
            # user's scenario_overrides
            if canonical not in thresholds or (scenario_overrides and name in scenario_overrides):
                resolved_thresholds[canonical] = thresh
        else:
            # Check reverse: is this a canonical name with an alias?
            for alias, canonical in METRIC_ALIASES.items():
                if canonical == name and alias not in thresholds:
                    resolved_thresholds[alias] = thresh

    # Normalize measured metrics (aliases + 100x is_watertight<->watertight_pct bridge)
    # without mutating caller dict.
    resolved_measured = normalize_metric_dict(measured)

    seen_canonical: set[str] = set()
    violations: list[GateViolation] = []
    for name, thresh in resolved_thresholds.items():
        canonical_name = METRIC_ALIASES.get(name, name)
        if canonical_name in seen_canonical:
            continue
        if name not in resolved_measured:
            continue
        raw_val = resolved_measured[name]
        # Reject non-neural proxy metrics on production neural gates (FVD, DINOv2, LPIPS-VGG)
        proxy_flag_key: str | None = None
        if canonical_name == "fvd":
            proxy_flag_key = "fvd_is_proxy"
        elif canonical_name == "dino_cosine_sim":
            proxy_flag_key = "dino_is_proxy"
        elif canonical_name == "lpips_vgg":
            proxy_flag_key = "lpips_vgg_is_proxy"

        if proxy_flag_key is not None and (
            getattr(raw_val, "is_proxy_metric", False)
            or float(resolved_measured.get(proxy_flag_key, 0.0)) > 0.5
        ):
            seen_canonical.add(canonical_name)
            violations.append(
                GateViolation(
                    metric_name=name,
                    measured=float("nan"),
                    threshold=thresh,
                    direction=_METRIC_DIRECTIONS.get(name, _LOWER),
                )
            )
            continue
        value = _extract_metric_value(raw_val)
        direction = _METRIC_DIRECTIONS.get(name, _LOWER)
        violated = False
        if (
            not math.isfinite(value)
            or (direction == _LOWER and value > thresh)
            or (direction == _HIGHER and value < thresh)
        ):
            violated = True
        if violated:
            seen_canonical.add(canonical_name)
            violations.append(
                GateViolation(
                    metric_name=name,
                    measured=value,
                    threshold=thresh,
                    direction=direction,
                )
            )

    return GateVerdict(
        passed=len(violations) == 0,
        profile=norm_profile,
        violations=violations,
        measured=dict(measured),
    )


def evaluate_gate(
    measured: dict[str, float],
    profile: GateProfileName | str = "rsi_promotion",
    required_keys: list[str] | tuple[str, ...] = (),
    scenario_overrides: dict[str, float] | None = None,
) -> GateVerdict:
    """Fail-closed gate evaluator with mandatory key and NaN/Inf enforcement.

    Unlike :func:`evaluate_metrics_gate` (which skips absent optional metrics),
    ``evaluate_gate`` treats any missing key in *required_keys* as an explicit
    violation so callers cannot pass by omitting metrics.
    """
    norm_profile = _normalize_profile_name(profile)
    normalized_measured = normalize_metric_dict(measured)
    verdict = evaluate_metrics_gate(
        measured=normalized_measured,
        profile=norm_profile,
        scenario_overrides=scenario_overrides,
    )
    thresholds = dict(_PROFILES[norm_profile])
    if scenario_overrides:
        thresholds.update(scenario_overrides)

    resolved_keys = set(normalized_measured.keys())

    violations = list(verdict.violations)
    existing_names = {v.metric_name for v in violations}
    for req in required_keys:
        if req not in resolved_keys and req not in existing_names:
            violations.append(
                GateViolation(
                    metric_name=req,
                    measured=float("nan"),
                    threshold=thresholds.get(req, 0.0),
                    direction=_METRIC_DIRECTIONS.get(req, _LOWER),
                )
            )

    return GateVerdict(
        passed=len(violations) == 0,
        profile=norm_profile,
        violations=violations,
        measured=dict(measured),
    )

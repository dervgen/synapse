"""Map StyleDescriptor to engine-compatible formats.

Provides conversions to StyleProfile v2.0.0 dict format, YAML/JSON
serialisation, and engine light override parameter generation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from synapse.errors import BackendUnavailableError
from synapse.style.descriptor import StyleDescriptor


def to_style_profile_dict(desc: StyleDescriptor) -> dict[str, Any]:
    """Convert a StyleDescriptor to StyleProfile v2.0.0 dict format.

    Args:
        desc: Extracted style descriptor.

    Returns:
        Nested dict conforming to ``style_profile.v2.0.0`` schema.
    """
    return {
        "schema_version": "style_profile.v2.0.0",
        "metadata": {
            "working_colorspace": desc.working_colorspace,
        },
        "shading_config": {
            "key_light_direction": desc.key_light_dir_world,
            "key_light_color": desc.key_light_rgb,
            "ambient_ratio": desc.ambient_ratio,
        },
        "post_process_config": {
            "color_temp_kelvin": desc.color_temp_kelvin,
            "tint": desc.tint,
            "exposure_ev": desc.exposure_ev,
            "contrast": desc.contrast,
            "saturation": desc.saturation,
            "grain_sigma": desc.grain_sigma,
            "vignette_strength": desc.vignette_strength,
            "tone_curve_lut_1d": desc.tone_curve_lut_1d,
        },
    }


def save_style_profile_yaml(
    desc: StyleDescriptor,
    path: str | Path,
) -> Path:
    """Save a StyleDescriptor as a YAML file (or JSON file if path ends with .json).

    Args:
        desc: Extracted style descriptor.
        path: Output file path.

    Returns:
        Path to the written file.

    Raises:
        BackendUnavailableError: If PyYAML is required but not installed.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = to_style_profile_dict(desc)

    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(d, indent=2, allow_nan=False), encoding="utf-8")
        return p

    try:
        import yaml

        p.write_text(yaml.dump(d, default_flow_style=False), encoding="utf-8")
    except ImportError as err:
        raise BackendUnavailableError(
            f"PyYAML is not installed to write '{p}': {err}",
            agent_fix_hint="Install PyYAML via 'pip install pyyaml' to write YAML files.",
        ) from err

    return p


def to_aether_style_profile_v21(
    desc: StyleDescriptor,
    *,
    profile_id: str = "pbr_cinematic",
    name: str = "PBR Cinematic",
    preset_id: str = "pbr_cinematic",
) -> dict[str, Any]:
    """Convert a ``StyleDescriptor`` into a 4-layer ``aether::style::StyleProfile`` v2.1.0 dict."""
    clamped_exposure = float(max(-8.0, min(8.0, desc.exposure_ev)))
    clamped_contrast = float(max(0.0, min(4.0, desc.contrast)))
    clamped_saturation = float(max(0.0, min(10.0, desc.saturation)))
    clamped_grain = float(max(0.0, min(1.0, desc.grain_sigma)))
    clamped_vignette = float(max(0.0, min(2.0, desc.vignette_strength)))
    return {
        "schema_version": "2.1.0",
        "id": profile_id,
        "name": name,
        "preset_id": preset_id,
        "working_colorspace": desc.working_colorspace,
        "shading": {
            "model": "default_lit",
            "light_bands": 4,
            "band_smoothness": 0.05,
            "shadow_tint": [0.75, 0.78, 0.88],
            "specular_mode": "physical",
            "key_light_dir_world": list(desc.key_light_dir_world),
            "key_light_rgb": list(desc.key_light_rgb),
            "ambient_ratio": float(desc.ambient_ratio),
        },
        "material_remap": {
            "global": {
                "saturation_boost": 0.0,
                "metallic_clamp": {"min": 0.0, "max": 1.0},
                "roughness_in": {"min": 0.0, "max": 1.0},
                "roughness_out": {"min": 0.0, "max": 1.0},
                "emission_scale": 1.0,
            },
            "category_overrides": [],
        },
        "post_process": {
            "tonemap": {
                "op": "aces",
                "exposure": clamped_exposure,
            },
            "color_grading": {
                "lut_path": "",
                "contrast": clamped_contrast,
                "color_temp_kelvin": float(desc.color_temp_kelvin),
                "tint": float(desc.tint),
                "saturation": clamped_saturation,
            },
            "film_grain": {
                "enabled": clamped_grain > 0.0,
                "intensity": clamped_grain,
            },
            "vignette": {
                "enabled": clamped_vignette > 0.0,
                "intensity": clamped_vignette,
            },
            "tone_curve_lut_1d": desc.tone_curve_lut_1d,
        },
        "animation_stepping": {
            "mode": "smooth",
            "custom_fps": 24.0,
            "enable_smear_frames": False,
            "suppress_motion_vectors": False,
        },
        "environment_modifier": {
            "wind_turbulence_scale": 1.0,
            "particle_density_scale": 1.0,
            "fog_density_override": -1.0,
        },
        "audio_modifier": {
            "eq_preset": "bypass",
            "grain_noise_level": 0.0,
            "bandpass": {"low_cutoff_hz": 20.0, "high_cutoff_hz": 20000.0},
        },
        "transition": {
            "default_duration_ms": 500,
            "easing": "sigmoid",
        },
    }


def from_aether_style_profile_v21(profile: dict[str, Any]) -> StyleDescriptor:
    """Project a 4-layer ``aether::style::StyleProfile`` v2.1.0 dict into ``StyleDescriptor``."""
    shading = profile.get("shading") or {}
    post = profile.get("post_process") or {}
    grading = post.get("color_grading") or {}
    tonemap = post.get("tonemap") or {}
    grain = post.get("film_grain") or {}
    vignette = post.get("vignette") or {}

    vignette_val = (
        float(max(0.0, min(1.0, float(vignette.get("intensity", 0.0)))))
        if bool(vignette.get("enabled", False))
        else 0.0
    )
    grain_val = (
        float(max(0.0, float(grain.get("intensity", 0.0))))
        if bool(grain.get("enabled", False))
        else 0.0
    )
    return StyleDescriptor(
        schema_version=str(profile.get("schema_version", "2.1.0")),
        working_colorspace=str(profile.get("working_colorspace", "ACEScg")),
        color_temp_kelvin=float(grading.get("color_temp_kelvin", 6500.0)),
        tint=float(grading.get("tint", 0.0)),
        exposure_ev=float(tonemap.get("exposure", 0.0)),
        contrast=float(max(0.0, min(4.0, float(grading.get("contrast", 1.0))))),
        saturation=float(max(0.0, min(10.0, float(grading.get("saturation", 1.0))))),
        key_light_dir_world=list(shading.get("key_light_dir_world", [0.0, 1.0, 0.0])),
        key_light_rgb=list(shading.get("key_light_rgb", [1.0, 1.0, 1.0])),
        ambient_ratio=float(shading.get("ambient_ratio", 0.2)),
        grain_sigma=grain_val,
        vignette_strength=vignette_val,
        tone_curve_lut_1d=post.get("tone_curve_lut_1d"),
    )


def to_engine_light_overrides(desc: StyleDescriptor) -> dict[str, Any]:
    """Generate engine-compatible light override parameters.

    Args:
        desc: Extracted style descriptor.

    Returns:
        Dict with ``directional_light``, ``ambient_light``, and
        ``exposure`` keys suitable for engine scene override injection.
    """
    directional_intensity = float(max(0.0, 1.0 - desc.ambient_ratio))
    ambient_intensity = float(max(0.0, desc.ambient_ratio))
    return {
        "directional_light": {
            "direction": desc.key_light_dir_world,
            "color": desc.key_light_rgb,
            "intensity": directional_intensity,
        },
        "ambient_light": {
            "color": [1.0, 1.0, 1.0],
            "intensity": ambient_intensity,
        },
        "exposure": {
            "ev_compensation": desc.exposure_ev,
        },
    }

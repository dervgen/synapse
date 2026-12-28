# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0129 Split-Plane serving model profiles (PLAN-0207 PR-207-07)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from synapse.models._plan0236_profiles import register_plan0236_model_profiles

if TYPE_CHECKING:
    from synapse.models.profiles import ModelProfileV1

# EU-27 ISO 3166-1 alpha-2 member country codes (Tencent HY-Motion 1.0 License §1(l), §5(c))
EU_27_ISO_CODES: frozenset[str] = frozenset(
    {
        "AT",
        "BE",
        "BG",
        "HR",
        "CY",
        "CZ",
        "DK",
        "EE",
        "FI",
        "FR",
        "DE",
        "GR",
        "HU",
        "IE",
        "IT",
        "LV",
        "LT",
        "LU",
        "MT",
        "NL",
        "PL",
        "PT",
        "RO",
        "SK",
        "SI",
        "ES",
        "SE",
    }
)

HY_MOTION_EXCLUDED_TERRITORIES: frozenset[str] = frozenset(
    {"EU", "EEA", "UK", "GB", "KR"} | EU_27_ISO_CODES
)


def build_clip_embed_profile(profile_cls: type[ModelProfileV1]) -> ModelProfileV1:
    """Return the canonical commercial-safe ModelProfileV1 for ``clip_embed`` (RFC 0128)."""
    return profile_cls(
        model_id="clip_embed",
        family="visual_embedding",
        display_name="OpenAI CLIP ViT-B/32 Text & Image Embedding (MIT)",
        model_repo="openai/clip-vit-base-patch32",
        input_modalities=("text", "single_image", "multi_view"),
        nvme_gb=0.6,
        min_vram_gb=2.0,
        supports_offload=True,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=1,
        outputs=("embedding",),
    )


def build_face_morph_edit_profile(profile_cls: type[ModelProfileV1]) -> ModelProfileV1:
    """Return the canonical commercial-safe ModelProfileV1 for ``face_morph_edit``."""
    return profile_cls(
        model_id="face_morph_edit",
        family="face_morph_edit",
        display_name="RFC 0129 Split-Plane Photo-Guided Face Morph Edit (Apache-2.0)",
        model_repo="google/gnm-v3",
        input_modalities=("single_image", "multi_view"),
        nvme_gb=1.2,
        min_vram_gb=6.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=4,
        outputs=(
            "delta_positions_b64",
            "albedo_png_b64",
            "normal_png_b64",
            "roughness_png_b64",
            "omni_diff_report",
        ),
    )


def build_nonverbal_audio_synth_profile(profile_cls: type[ModelProfileV1]) -> ModelProfileV1:
    """Return the canonical commercial-safe ModelProfileV1 for ``nonverbal_audio_synth``."""
    return profile_cls(
        model_id="nonverbal_audio_synth",
        family="audio_physio",
        display_name="SYN-RFC-0083 Paralinguistic Nonverbal Audio Synthesizer (Apache-2.0)",
        model_repo="dervgen/paralinguistic-audio-synth-v1",
        input_modalities=("text", "paralinguistic_tags"),
        nvme_gb=1.8,
        min_vram_gb=4.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=2,
        outputs=("waveform_48khz_b64", "sample_rate_hz", "clock_locked", "physio_track"),
    )


def build_audio_to_viseme_profile(profile_cls: type[ModelProfileV1]) -> ModelProfileV1:
    """Return the canonical commercial-safe ModelProfileV1 for ``audio_to_viseme`` (RFC 0145)."""
    return profile_cls(
        model_id="audio_to_viseme",
        family="audio_physio",
        display_name="RFC 0145 48kHz Audio2Viseme 52-ARKit & Tongue-Hyoid (Apache-2.0)",
        model_repo="dervgen/audio-to-viseme-52-v1",
        input_modalities=("audio_48khz", "facial_rig"),
        nvme_gb=1.6,
        min_vram_gb=4.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=2,
        outputs=("audio_viseme52_track_ir", "sample_rate_hz", "clock_locked"),
    )


def build_fauna_pose_recon_profile(profile_cls: type[ModelProfileV1]) -> ModelProfileV1:
    """Return the canonical commercial-safe ModelProfileV1 for ``fauna_pose_recon`` (RFC 0145)."""
    return profile_cls(
        model_id="fauna_pose_recon",
        family="fauna_recon",
        display_name="RFC 0145 Fauna 3D Pose, Mesh & Dual-Layer CurveGroom (Apache-2.0)",
        model_repo="dervgen/fauna-pose-recon-v1",
        input_modalities=("video_scan", "multi_view"),
        nvme_gb=3.2,
        min_vram_gb=8.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=4,
        outputs=("fauna_glb", "curve_groom_v2_bundle", "fauna_motion_track"),
    )


def build_compositional_scene_recon_profile(profile_cls: type[ModelProfileV1]) -> ModelProfileV1:
    """Return the canonical commercial-safe ModelProfileV1 for ``compositional_scene_recon``."""
    return profile_cls(
        model_id="compositional_scene_recon",
        family="compositional_scene",
        display_name="RFC 0145 Compositional Everyday Multi-Object & Articulated Scene (MIT)",
        model_repo="dervgen/compositional-scene-recon-v1",
        input_modalities=("single_image", "multi_view", "video_scan"),
        nvme_gb=6.4,
        min_vram_gb=16.0,
        supports_offload=True,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=8,
        outputs=("scene_stage_ir_v3", "articulated_mechanisms", "ext_wgp_affordance"),
    )


def register_extra_model_profiles(
    target: dict[str, ModelProfileV1],
    profile_cls: type[ModelProfileV1],
) -> None:
    """Register post-v8.0 extension model profiles without growing profiles.py LOC."""
    target["face_morph_edit"] = build_face_morph_edit_profile(profile_cls)
    target["nonverbal_audio_synth"] = build_nonverbal_audio_synth_profile(profile_cls)
    target["audio_to_viseme"] = build_audio_to_viseme_profile(profile_cls)
    target["fauna_pose_recon"] = build_fauna_pose_recon_profile(profile_cls)
    target["compositional_scene_recon"] = build_compositional_scene_recon_profile(profile_cls)
    register_plan0236_model_profiles(target, profile_cls)

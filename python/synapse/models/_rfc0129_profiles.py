# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0129 Split-Plane serving model profiles (PLAN-0207 PR-207-07)."""

from __future__ import annotations

from typing import TYPE_CHECKING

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

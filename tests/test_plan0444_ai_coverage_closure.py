"""AI-domain coverage closure for orchestration, render_core, reverse, training & skip hygiene.

Covers PLAN-0444 PR-444-11 / NEG-444-11 plus post-delivery zero-trust review hardening.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from synapse.errors import ContractValidationError
from synapse.orchestration.provider_router import (
    CLOUD_CLOSED_PROVIDERS,
    ProviderRouter,
)
from synapse.render_core.color_eotf import (
    linear_rgb_to_rec709_luminance,
    linear_to_srgb,
    linear_to_srgb_scalar,
    srgb_to_linear,
    srgb_to_linear_scalar,
    srgb_to_rec709_luminance,
    srgb_u8_rec709_luminance_scalar,
)
from synapse.reverse.genre_profiles import (
    CANONICAL_GROUPS,
    GENRE_PROFILE_IDS,
    canonical_group_for_concept,
    enrich_concept_entry,
)
from synapse.training.bucketing import (
    FrameBucketKey,
    FrameBucketSampler,
    auto_tune_lora_config,
    select_training_mixed_precision,
    snap_to_frame_bucket,
)


class TestProviderRouterClosedAndCommercialPolicy:
    """Verify cloud-vs-GPU execution plane isolation and commercial firewall (NEG-444-11)."""

    def test_closed_cloud_providers_never_allocate_gpu_slots(self) -> None:
        router = ProviderRouter()
        assert len(CLOUD_CLOSED_PROVIDERS) >= 5
        for pid in ("gemini-4-hydrogen", "gemini-4-pro", "deepseek-cloud"):
            decision = router.resolve(pid, commercial_only=True)
            assert decision.execution_plane == "cloud_http"
            assert decision.gpu_slots_allocated == 0
            assert decision.commercial_allowed is True
            with pytest.raises(ContractValidationError):
                router.resolve(pid, require_gpu_slot=True, commercial_only=True)

        decisions, all_commercial = router.plan_pipeline(
            ["gemini-4-pro", "deepseek-cloud"], commercial_only=True
        )
        assert len(decisions) == 2
        assert all_commercial is True

    def test_neg44411_unknown_model_fails_closed(self) -> None:
        router = ProviderRouter()
        with pytest.raises(ContractValidationError):
            router.resolve("nonexistent-unregistered-model-probe", commercial_only=True)
        with pytest.raises(ContractValidationError):
            router.plan_pipeline([], commercial_only=True)


class TestRenderCoreColorEOTF:
    """Verify exact IEC 61966-2-1 sRGB EOTF/OETF round-trip and Rec.709 luminance."""

    def test_scalar_roundtrip_and_odd_symmetry(self) -> None:
        for val in (0.0, 0.01, 0.04045, 0.18, 0.5, 1.0, -0.25):
            lin = srgb_to_linear_scalar(val)
            back = linear_to_srgb_scalar(lin)
            tol = 1e-6 if math.isclose(val, 0.04045, abs_tol=1e-9) else 1e-12
            assert math.isclose(back, val, abs_tol=tol)
        assert math.isclose(srgb_to_linear_scalar(-0.5), -srgb_to_linear_scalar(0.5), abs_tol=1e-12)

    def test_vector_roundtrip_and_rec709_luminance(self) -> None:
        samples = np.array([0.0, 0.02, 0.04045, 0.25, 0.75, 1.0], dtype=np.float64)
        lin = srgb_to_linear(samples)
        reconstructed = linear_to_srgb(lin)
        assert np.allclose(reconstructed, samples, atol=1e-12)

        white_luma = srgb_u8_rec709_luminance_scalar(255, 255, 255)
        black_luma = srgb_u8_rec709_luminance_scalar(0, 0, 0)
        assert math.isclose(white_luma, 1.0, abs_tol=1e-9)
        assert black_luma == 0.0

        rgb_lin = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        luma = linear_rgb_to_rec709_luminance(rgb_lin)
        assert np.allclose(luma, [0.2126, 0.7152, 0.0722], atol=1e-12)

        luma_srgb = srgb_to_rec709_luminance(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
        assert np.allclose(luma_srgb, [1.0, 0.0], atol=1e-12)


class TestReverseGenreProfiles:
    """Verify reverse-world taxonomy mapping and enrichment (synapse.reverse)."""

    def test_canonical_group_mapping_and_book_override(self) -> None:
        assert "general_fiction" in GENRE_PROFILE_IDS
        assert len(CANONICAL_GROUPS) == 8
        assert canonical_group_for_concept("power_system", "金丹期") == "power_tier"
        assert canonical_group_for_concept("geography", "星域") == "spatial_scope"
        assert canonical_group_for_concept("concept", "《大罗剑典》") == "artifact_doc"
        assert canonical_group_for_concept("unknown_cat", "misc") == "lore_event"

    def test_enrich_concept_entry_sets_taxonomy_and_tags(self) -> None:
        entry: dict[str, object] = {
            "category": "item_class",
            "canonical_term": "曲速引擎",
        }
        enriched = enrich_concept_entry(entry, active_profiles=["scifi_cosmic", "general_fiction"])
        assert enriched["canonical_group"] == "artifact_doc"
        assert enriched["sub_kind"] == "tech_hardware"
        assert enriched["genre_tags"] == ["scifi_cosmic"]


class TestTrainingBucketingAndAutoTune:
    """Verify Wan-VAE 8px / 4k+1 bucketing and VRAM-aware LoRA auto-tuning (synapse.training)."""

    def test_snap_to_frame_bucket_and_homogeneous_sampler(self) -> None:
        snapped = snap_to_frame_bucket(485, 839, 19)
        assert snapped == FrameBucketKey(height=480, width=832, num_frames=17)
        assert (snapped.num_frames - 1) % 4 == 0

        with pytest.raises(ValueError, match="spatial_multiple"):
            snap_to_frame_bucket(480, 832, 17, spatial_multiple=0)

        samples = [
            {"sample_id": "a", "height": 480, "width": 832, "num_frames": 17},
            {"sample_id": "b", "height": 482, "width": 834, "num_frames": 18},
            {"sample_id": "c", "height": 720, "width": 1280, "num_frames": 25},
        ]
        sampler = FrameBucketSampler(samples, batch_size=2, shuffle=False)
        counts = sampler.bucket_counts()
        assert counts[FrameBucketKey(480, 832, 17)] == 2
        assert counts[FrameBucketKey(720, 1280, 25)] == 1

    def test_auto_tune_lora_config_vram_tiers_and_fail_closed(self) -> None:
        low_vram = auto_tune_lora_config("motion", vram_gb=16.0, compute_capability=(7, 5))
        assert low_vram.use_qlora is True
        assert low_vram.quantization_bits == 4
        assert low_vram.mixed_precision == "fp16"
        assert low_vram.max_frames_bucket == 49
        assert low_vram.lr_temporal > low_vram.lr_spatial

        high_vram = auto_tune_lora_config("style", vram_gb=80.0, compute_capability=(9, 0))
        assert high_vram.use_qlora is False
        assert high_vram.quantization_bits == 16
        assert high_vram.mixed_precision == "bf16"
        assert high_vram.rank == 64

        assert select_training_mixed_precision((7, 5)) == "fp16"
        assert select_training_mixed_precision((8, 9)) == "bf16"

        with pytest.raises(ValueError, match="vram_gb must be positive"):
            auto_tune_lora_config("style", vram_gb=0.0)


class TestSkipHygieneGuard:
    """Lock zero unconditional @pytest.mark.skip decorators across synapse tests."""

    def test_no_unconditional_pytest_mark_skip(self) -> None:
        tests_dir = Path(__file__).resolve().parent
        unconditional: list[str] = []
        for path in sorted(tests_dir.glob("test_*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                for dec in node.decorator_list:
                    target = dec.func if isinstance(dec, ast.Call) else dec
                    if (
                        isinstance(target, ast.Attribute)
                        and target.attr == "skip"
                        and isinstance(target.value, ast.Attribute)
                        and target.value.attr == "mark"
                    ):
                        unconditional.append(f"{path.name}:{node.lineno} ({node.name})")
        assert unconditional == [], (
            f"Unconditional @pytest.mark.skip forbidden (use skipif/env guard or remove): {unconditional}"
        )

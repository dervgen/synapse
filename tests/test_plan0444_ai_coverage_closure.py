"""AI-domain coverage closure for orchestration & render_core (PLAN-0444 PR-444-11 / NEG-444-11)."""

from __future__ import annotations

import math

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

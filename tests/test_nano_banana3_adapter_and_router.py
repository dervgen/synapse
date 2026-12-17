# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for Wave P2A: ProviderRouter NB3 registration, NEG-EV01/03 firewalls, and v1beta NB3 adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.adapters.nano_banana3 import (
    NB3_MIN_TIMEOUT_MS,
    NB3_MODEL_ID,
    GoogleGenAINanoBanana3Transport,
    MockNanoBanana3Transport,
    NanoBanana3Adapter,
    NB3ReferenceImage,
    NB3RequestSpec,
    build_nb3_interactions_payload,
)
from synapse.errors import (
    AntiDistillationViolationError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    QualityGateError,
)
from synapse.io.png import decode_png_strict, encode_png_stdlib
from synapse.models.decontam import assert_no_same_family_judge
from synapse.models.spdx import (
    assert_anti_distillation_policy,
    assert_commercial_training_license,
)
from synapse.orchestration.provider_router import CLOUD_CLOSED_PROVIDERS, ProviderRouter


def _make_rgb_png(h: int = 32, w: int = 32, rgb: tuple[int, int, int] = (140, 110, 90)) -> bytes:
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:] = rgb
    return encode_png_stdlib(img)


def test_provider_router_registers_gemini_nano_banana_3_and_zero_gpu_slots() -> None:
    """RQ-05: gemini-nano-banana-3 routes to cloud_http with 0 GPU slots & commercial inference."""
    assert NB3_MODEL_ID in CLOUD_CLOSED_PROVIDERS
    spec = CLOUD_CLOSED_PROVIDERS[NB3_MODEL_ID]
    assert spec.vendor == "google"
    assert spec.endpoint_env_var == "DERVGEN_AI_GATEWAY_URL"
    assert spec.commercial_allowed is True

    router = ProviderRouter()
    decision = router.resolve(NB3_MODEL_ID, commercial_only=True)
    assert decision.execution_plane == "cloud_http"
    assert decision.gpu_slots_allocated == 0
    assert decision.commercial_allowed is True
    assert decision.model_id == NB3_MODEL_ID

    # Closed cloud API must NEVER claim a local/Foundary GPU slot (NEG-186-01)
    with pytest.raises(ContractValidationError) as exc_gpu:
        router.resolve(NB3_MODEL_ID, require_gpu_slot=True)
    assert exc_gpu.value.exit_code == ExitCode.CONTRACT_ERROR


def test_spdx_and_decontam_block_gemini_nano_banana_3_distillation_and_self_judge() -> None:
    """NEG-EV01 & NEG-241-07a: gemini-nano-banana-3 is unconditionally banned from training (Exit 42) & self-judging."""
    for model_id in (
        "gemini-nano-banana-3",
        "gemini-nano-banana-2.1",
        "models/gemini-nano-banana-3",
    ):
        for commercial_only in (True, False):
            with pytest.raises(AntiDistillationViolationError) as exc_train:
                assert_commercial_training_license(
                    license_spdx="Apache-2.0",
                    source_model_id=model_id,
                    commercial_only=commercial_only,
                    context="rsi_lora_trainer",
                )
            assert exc_train.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
            assert int(exc_train.value.exit_code) == 42

        with pytest.raises(AntiDistillationViolationError) as exc_distill:
            assert_anti_distillation_policy(
                license_spdx="Google-Commercial-API",
                source_model_id=model_id,
                target_model_family="hy_motion_derivative",
                context="dpo_dataset_builder",
            )
        assert exc_distill.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
        assert int(exc_distill.value.exit_code) == 42

    # Same-family judge (gemini-4-neon judging gemini-nano-banana-3 without physical anchor) -> Exit 40
    with pytest.raises(QualityGateError) as exc_judge:
        assert_no_same_family_judge(
            "gemini-nano-banana-3",
            "gemini-4-neon",
            has_physical_anchor=False,
        )
    assert exc_judge.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # Cross-family judge (qwen2.5-vl) passes cleanly
    assert_no_same_family_judge("gemini-nano-banana-3", "qwen2.5-vl", has_physical_anchor=False)


def test_nb3_payload_sanitization_strips_banned_params_and_blocks_invalid_config() -> None:
    """NB3-FIX-04: strips temperature/top_p/top_k/seed/max_output_tokens; blocks 'low' & '512'."""
    payload = build_nb3_interactions_payload(
        NB3RequestSpec(
            task_mode="generate",
            prompt="Macro skin texture reference",
            image_size="4K",
            thinking_level="medium",
            extra_params={
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "seed": 42,
                "max_output_tokens": 4096,
            },
        )
    )
    assert payload.api_version == "v1beta"
    assert payload.timeout_ms >= NB3_MIN_TIMEOUT_MS
    assert set(payload.stripped_banned_params) == {
        "max_output_tokens",
        "seed",
        "temperature",
        "top_k",
        "top_p",
    }
    gen_cfg = payload.request_body["generation_config"]
    assert gen_cfg == {"thinking_level": "medium"}

    # thinking_level='low' rejected with ExitCode 10
    with pytest.raises(ContractValidationError) as exc_low:
        build_nb3_interactions_payload(NB3RequestSpec(prompt="test", thinking_level="low"))
    assert exc_low.value.exit_code == ExitCode.CONTRACT_ERROR

    # image_size='512' rejected with ExitCode 10
    with pytest.raises(ContractValidationError) as exc_512:
        build_nb3_interactions_payload(NB3RequestSpec(prompt="test", image_size="512"))
    assert exc_512.value.exit_code == ExitCode.CONTRACT_ERROR

    # > 14 reference images rejected with ExitCode 10
    png = _make_rgb_png(16, 16)
    with pytest.raises(ContractValidationError) as exc_refs:
        build_nb3_interactions_payload(
            NB3RequestSpec(
                prompt="too many refs",
                references=tuple(NB3ReferenceImage(png_bytes=png) for _ in range(15)),
            )
        )
    assert exc_refs.value.exit_code == ExitCode.CONTRACT_ERROR


def test_nb3_layer_decomposition_upscale_and_svg_layering_guardrails() -> None:
    """NB3-FIX-02/04 & NB3-OPT-06: verify Layer Decomp, Upscale, and SVG Layering rules."""
    png_small = _make_rgb_png(32, 32)
    png_2k = _make_rgb_png(1536, 1536)

    # 1. Layer decomposition rejects background='transparent' and enforces auto + no-crop
    with pytest.raises(ContractValidationError):
        build_nb3_interactions_payload(
            NB3RequestSpec(
                task_mode="layer_decomposition",
                prompt="Split into layers",
                background="transparent",
                aspect_ratio="1:1",
            )
        )
    ld = build_nb3_interactions_payload(
        NB3RequestSpec(
            task_mode="layer_decomposition",
            prompt="Split hair and mannequin head",
            aspect_ratio="1:1",
        )
    )
    assert ld.api_version == "v1beta"
    assert ld.request_body["response_format"]["background"] == "auto"
    assert ld.request_body["response_format"]["mime_type"] == "image/png"
    assert ld.request_body["generation_config"]["thinking_level"] == "high"
    assert "do not re-center" in ld.request_body["input"][-1]["text"].lower()

    # transparent + image/jpeg fails closed
    with pytest.raises(ContractValidationError):
        build_nb3_interactions_payload(
            NB3RequestSpec(
                task_mode="generate",
                prompt="icon",
                background="transparent",
                mime_type="image/jpeg",
            )
        )

    # 2. Upscale forbids prompt, aspect_ratio, tools, and 1K -> 8K jump
    with pytest.raises(ContractValidationError):
        build_nb3_interactions_payload(
            NB3RequestSpec(
                task_mode="upscale",
                prompt="make sharper",
                aspect_ratio=None,
                image_size="4K",
                references=(NB3ReferenceImage(png_bytes=png_small),),
            )
        )
    with pytest.raises(ContractValidationError):
        build_nb3_interactions_payload(
            NB3RequestSpec(
                task_mode="upscale",
                prompt="",
                aspect_ratio="1:1",
                image_size="4K",
                references=(NB3ReferenceImage(png_bytes=png_small),),
            )
        )
    with pytest.raises(ContractValidationError):
        build_nb3_interactions_payload(
            NB3RequestSpec(
                task_mode="upscale",
                prompt="",
                aspect_ratio=None,
                image_size="8K",
                references=(NB3ReferenceImage(png_bytes=png_small),),
            )
        )
    up_ok = build_nb3_interactions_payload(
        NB3RequestSpec(
            task_mode="upscale",
            prompt="",
            aspect_ratio=None,
            image_size="8K",
            references=(NB3ReferenceImage(png_bytes=png_2k),),
        )
    )
    assert up_ok.api_version == "v1beta"
    assert up_ok.request_body["generation_config"]["image_config"] == {"task": "upscale"}
    assert "aspect_ratio" not in up_ok.request_body["response_format"]

    # 3. SVG layering forbids previous_interaction_id, tools, and thinking_level='minimal'
    with pytest.raises(ContractValidationError):
        build_nb3_interactions_payload(
            NB3RequestSpec(
                task_mode="svg_layering",
                prompt="lace border",
                previous_interaction_id="prev_123",
            )
        )
    with pytest.raises(ContractValidationError):
        build_nb3_interactions_payload(
            NB3RequestSpec(
                task_mode="svg_layering",
                prompt="lace border",
                thinking_level="minimal",
            )
        )
    svg_transport = MockNanoBanana3Transport(
        response_images=[png_small],
        svg_xml="<svg xmlns='http://www.w3.org/2000/svg'><g id='lace'/></svg>",
    )
    svg_art = NanoBanana3Adapter(transport=svg_transport, sleep_fn=lambda _: None).invoke(
        NB3RequestSpec(
            task_mode="svg_layering", prompt="lace vector decal", thinking_level="medium"
        )
    )
    assert svg_art.svg_xml is not None and "<svg" in svg_art.svg_xml
    assert len(svg_art.images_png) == 1
    assert svg_art.provenance["training_allowed"] is False


def test_nb3_hard_mask_visible_lock_retry_after_backoff_and_missing_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NB3-FIX-01 & P2A: hard_mask enforces <=2K, locks outside pixels, and honors Retry-After."""
    base_arr = np.full((32, 32, 3), [135, 105, 88], dtype=np.uint8)
    mask_2d = np.zeros((32, 32), dtype=np.uint8)
    mask_2d[8:24, 8:24] = 255
    # Simulate NB3 returning global color drift (+22 red everywhere) + edited patch inside mask
    edited_arr = base_arr.copy()
    edited_arr[..., 0] = np.clip(edited_arr[..., 0].astype(np.int16) + 22, 0, 255).astype(np.uint8)
    edited_arr[8:24, 8:24] = [60, 180, 95]

    base_png = encode_png_stdlib(base_arr)
    mask_png = encode_png_stdlib(mask_2d)  # 2D grayscale color_type=0!
    edited_png = encode_png_stdlib(edited_arr)

    # Dimension mismatch fails closed (ExitCode 10)
    with pytest.raises(ContractValidationError):
        build_nb3_interactions_payload(
            NB3RequestSpec(
                task_mode="hard_mask",
                prompt="inpaint blind region",
                references=(
                    NB3ReferenceImage(png_bytes=base_png, reference_type="base_image"),
                    NB3ReferenceImage(png_bytes=_make_rgb_png(16, 16), reference_type="mask"),
                ),
            )
        )

    # Defensive >2K cap fails closed when enabled
    big_png = _make_rgb_png(2050, 2050)
    with pytest.raises(ContractValidationError):
        build_nb3_interactions_payload(
            NB3RequestSpec(
                task_mode="hard_mask",
                prompt="inpaint",
                references=(
                    NB3ReferenceImage(png_bytes=big_png, reference_type="base_image"),
                    NB3ReferenceImage(png_bytes=big_png, reference_type="mask"),
                ),
            )
        )

    # Execute with 2 transient 429 failures (explicit Retry-After=2.5s then fallback exponential 2.0s)
    transport = MockNanoBanana3Transport(
        response_images=[edited_png],
        transient_failures=[2.5, None],
    )
    adapter = NanoBanana3Adapter(
        transport=transport,
        max_retries=3,
        base_backoff_s=1.0,
        sleep_fn=lambda _: None,
    )
    art = adapter.invoke(
        NB3RequestSpec(
            task_mode="hard_mask",
            prompt="complete UV blind region",
            references=(
                NB3ReferenceImage(png_bytes=base_png, reference_type="base_image"),
                NB3ReferenceImage(png_bytes=mask_png, reference_type="mask"),
            ),
            extra_params={"seed": 7, "temperature": 0.5},
        )
    )
    assert art.attempts == 3
    assert adapter.backoff_delays_recorded == [2.5, 2.0]
    assert art.api_version == "v1beta"
    assert art.visible_locked_applied is True
    assert art.unmasked_drift_delta_e00 == 0.0
    assert (
        art.pre_lock_unmasked_drift_delta_e00 is not None
        and art.pre_lock_unmasked_drift_delta_e00 > 2.0
    )
    assert art.provenance["training_allowed"] is False
    assert art.provenance["gpu_slots_allocated"] == 0

    # Verify returned PNG has 100% locked original pixels outside mask and edited pixels inside mask
    out_p = tmp_path / "locked.png"
    out_p.write_bytes(art.images_png[0])
    out_dec = decode_png_strict(out_p, enforce_min_resolution=False)
    assert tuple(int(c) for c in out_dec.pixels[0, 0]) == (135, 105, 88)
    assert tuple(int(c) for c in out_dec.pixels[12, 12]) == (60, 180, 95)

    # Verify live transport fails closed (ExitCode 30) when GEMINI_API_KEY is unset
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(BackendUnavailableError) as exc_key:
        GoogleGenAINanoBanana3Transport().send(transport.received_payloads[0])
    assert exc_key.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

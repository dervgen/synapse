# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""SYN-RFC-0083 stateless serving adapter for ``nonverbal_audio_synth`` (service #43)."""

from __future__ import annotations

import os
from typing import Any

from synapse.audio_physio.contracts import (
    PARALINGUISTIC_TAGS,
    STANDARD_AUDIO_SAMPLE_RATE_HZ,
)
from synapse.models.spdx import is_commercial_spdx_license

from dervgen_serving._adapters.base import (
    AdapterMetadata,
    BaseServingAdapter,
    ServiceWeightsUnavailableError,
)


class NonverbalAudioSynthAdapter(BaseServingAdapter):
    """Commercial-safe paralinguistic nonverbal audio synthesizer adapter (SYN-RFC-0083).

    Enforces ``NEG-AV83-06``:
      - Rejects non-commercial weight licenses under ``commercial_only=True`` (HTTP 403 / Exit 10).
      - Strictly fails closed with ``ServiceWeightsUnavailableError`` (HTTP 503 / Exit 30)
        when real neural weights or an external worker are absent — never fabricates sine waves.
    """

    meta = AdapterMetadata(
        service_name="nonverbal_audio_synth",
        model_repo="dervgen/paralinguistic-audio-synth-v1",
        role="audio_physio",
        min_vram_gb=4,
    )
    license_id = "Apache-2.0"
    commercial_allowed = True
    requires_torch = False
    runtime_tier = "experimental_worker_only"

    def runtime_ready(self) -> bool:
        """Ready only when an explicit worker binary/endpoint or CAS checkpoint exists."""
        if os.environ.get("DERVGEN_AUDIO_WORKER_NONVERBAL_SYNTH", "").strip():
            return True
        return self._base_runtime_ready()

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so readiness probes stay consistent."""
        return self.runtime_ready()

    @staticmethod
    def _validate_request_tags(inputs: dict[str, Any]) -> list[str]:
        raw_tags = inputs.get("tags", [])
        if raw_tags is None:
            return []
        if not isinstance(raw_tags, list):
            raise ValueError("inputs.tags must be a list of paralinguistic tag strings.")
        validated: list[str] = []
        valid_set = set(PARALINGUISTIC_TAGS)
        for item in raw_tags:
            tag = str(item).strip().strip("[]").lower()
            if tag not in valid_set:
                raise ValueError(
                    f"Unsupported paralinguistic tag {item!r}; allowed: {sorted(valid_set)}."
                )
            validated.append(tag)
        return validated

    def _assert_weight_license_clean(self, params: dict[str, Any]) -> None:
        """Enforce NEG-AV83-06 commercial SPDX clean-room on requested weight_license."""
        commercial_only = bool(params.get("commercial_only", True)) and not (
            bool(params.get("allow_non_commercial", False)) or self.allow_non_commercial
        )
        req_license = str(params.get("weight_license", self.license_id)).strip() or self.license_id
        if commercial_only and not is_commercial_spdx_license(req_license):
            from dervgen_serving._studio.security import CommercialLicenseViolationError

            raise CommercialLicenseViolationError(
                f"NEG-AV83-06: non-commercial audio weight license '{req_license}' is blocked "
                "under commercial_only policy.",
                agent_fix_hint=(
                    "Use an Apache-2.0 / MIT / BSD paralinguistic audio model checkpoint, "
                    "or pass allow_non_commercial=True for internal research runs."
                ),
                details={
                    "rule_id": "NEG-AV83-06",
                    "service": self.meta.service_name,
                    "weight_license": req_license,
                    "commercial_allowed": False,
                },
            )

    def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Validate policy & tags, then dispatch to live runner or fail closed (Exit 30)."""
        self.assert_commercial_policy(params)
        self._assert_weight_license_clean(params)
        self._validate_request_tags(inputs)
        if self._runner is not None:
            return self._runner(inputs, params)
        if self._synthetic_reference_allowed(params) and not self.runtime_ready():
            return self._mark_mock_output(self._infer_synthetic(inputs, params))
        strict_prod = bool(params.get("strict_production", False)) or (
            os.environ.get("SYNAPSE_STRICT_PRODUCTION", "").strip() == "1"
            and os.environ.get("SYNAPSE_ALLOW_EXPERIMENTAL", "").strip() != "1"
            and not bool(params.get("allow_experimental", False))
        )
        if strict_prod and not self.runtime_ready():
            from synapse.errors import NotImplementedStageError

            raise NotImplementedStageError(
                "NEG-239-02: nonverbal_audio_synth is experimental_worker_only and unimplemented "
                "without an external worker in strict production mode (exit_code=50).",
                agent_fix_hint=(
                    "Configure DERVGEN_AUDIO_WORKER_NONVERBAL_SYNTH or unset strict_production."
                ),
                details={"service": self.meta.service_name, "runtime_tier": self.runtime_tier},
            )
        if not self.runtime_ready():
            raise ServiceWeightsUnavailableError(
                "NEG-AV83-06: nonverbal_audio_synth real weights are unavailable in CAS; "
                "synthetic sine-wave fallback is strictly prohibited (fail-closed Exit 30).",
                agent_fix_hint=(
                    "Stage commercial-safe weights into CAS or set "
                    "DERVGEN_AUDIO_WORKER_NONVERBAL_SYNTH before invoking nonverbal_audio_synth."
                ),
            )
        return super().infer(inputs, params)

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        raise ServiceWeightsUnavailableError(
            "NEG-AV83-06: nonverbal_audio_synth requires a configured neural runner or worker; "
            "no fallback waveform synthesis is permitted.",
            agent_fix_hint="Configure a live audio runner or worker for nonverbal_audio_synth.",
        )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Contract-only test stub (explicitly tagged is_mock=True, zero fake sine audio)."""
        tags = self._validate_request_tags(inputs)
        _ = params
        return {
            "service": self.meta.service_name,
            "sample_rate_hz": STANDARD_AUDIO_SAMPLE_RATE_HZ,
            "clock_locked": True,
            "tags": tags,
            "waveform_48khz_b64": "",
            "license_id": self.license_id,
            "commercial_allowed": True,
            "weights_loaded": False,
            "is_mock": True,
        }


__all__ = ["NonverbalAudioSynthAdapter"]

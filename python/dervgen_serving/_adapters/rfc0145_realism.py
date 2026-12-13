# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0145 / PLAN-0240 commercial clean-room stateless serving adapters (services #44..46).

Adapters:
  - ``audio_to_viseme`` (4 GiB, Apache-2.0): 48 kHz phase-locked AudioViseme52 + tongue/hyoid
  - ``fauna_pose_recon`` (8 GiB, Apache-2.0): quadruped/avian 3D skeleton, mesh & dual-layer groom
  - ``compositional_scene_recon`` (16 GiB, MIT): multi-object everyday scene & articulated axes

Strictly enforces:
  - ``NEG-240-04``: commercial SPDX allowlist firewall (rejects NC/research weights).
  - ``NEG-240-05``: Fail-Closed Exit 30 (``ServiceWeightsUnavailableError``) when real weights
    are unavailable under ``strict_real`` / production mode (zero DSP/ellipsoid mock fallback).
  - ``NEG-240-12``: zero imports from ``synapse.{training,rl,rsi}``.
"""

from __future__ import annotations

import os
from typing import Any

from synapse.models.spdx import is_commercial_spdx_license

from dervgen_serving._adapters.base import (
    AdapterMetadata,
    BaseServingAdapter,
    ServiceWeightsUnavailableError,
)


class _Rfc0145CleanRoomAdapter(BaseServingAdapter):
    """Shared commercial SPDX & Fail-Closed Exit 30 guard for RFC 0145 adapters."""

    commercial_allowed = True
    requires_torch = False
    worker_env_var: str = ""

    def runtime_ready(self) -> bool:
        """Ready only when an explicit worker endpoint/binary or CAS weights exist."""
        if self.worker_env_var and os.environ.get(self.worker_env_var, "").strip():
            return True
        return self._base_runtime_ready()

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so readiness probes stay consistent."""
        return self.runtime_ready()

    def _assert_weight_license_clean(self, params: dict[str, Any]) -> None:
        commercial_only = bool(params.get("commercial_only", True)) and not (
            bool(params.get("allow_non_commercial", False)) or self.allow_non_commercial
        )
        req_license = str(params.get("weight_license", self.license_id)).strip() or self.license_id
        if commercial_only and not is_commercial_spdx_license(req_license):
            from dervgen_serving._studio.security import CommercialLicenseViolationError

            raise CommercialLicenseViolationError(
                f"NEG-240-04: non-commercial weight license '{req_license}' is blocked for "
                f"'{self.meta.service_name}' under commercial_only policy.",
                agent_fix_hint=(
                    f"Use an Apache-2.0 / MIT / BSD checkpoint for {self.meta.service_name}, "
                    "or pass allow_non_commercial=True for internal research only."
                ),
                details={
                    "rule_id": "NEG-240-04",
                    "service": self.meta.service_name,
                    "weight_license": req_license,
                    "commercial_allowed": False,
                },
            )

    def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Enforce SPDX firewall, then dispatch to live runner or fail closed (Exit 30)."""
        self.assert_commercial_policy(params)
        self._assert_weight_license_clean(params)
        strict_real = bool(params.get("strict_real", False)) or bool(
            getattr(self, "strict_real_3d", False)
        )
        if self._runner is not None:
            return self._runner(inputs, params)
        if (
            not strict_real
            and self._synthetic_reference_allowed(params)
            and not self.runtime_ready()
        ):
            return self._mark_mock_output(self._infer_synthetic(inputs, params))
        if not self.runtime_ready():
            raise ServiceWeightsUnavailableError(
                f"NEG-240-05: {self.meta.service_name} real weights are unavailable in CAS; "
                "DSP/ellipsoid fallback is strictly prohibited (fail-closed Exit 30).",
                agent_fix_hint=(
                    f"Stage commercial-safe weights into CAS or set {self.worker_env_var} "
                    f"before invoking {self.meta.service_name}."
                ),
            )
        return super().infer(inputs, params)

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        raise ServiceWeightsUnavailableError(
            f"NEG-240-05: {self.meta.service_name} requires a configured neural runner or worker; "
            "no synthetic fallback is permitted.",
            agent_fix_hint=f"Configure a live GPU runner or worker for {self.meta.service_name}.",
        )


class AudioToVisemeAdapter(_Rfc0145CleanRoomAdapter):
    """48 kHz phase-locked Audio2Viseme 52-ARKit + 6-DoF tongue/hyoid adapter (Apache-2.0)."""

    meta = AdapterMetadata(
        service_name="audio_to_viseme",
        model_repo="dervgen/audio-to-viseme-52-v1",
        role="audio_physio",
        min_vram_gb=4,
    )
    license_id = "Apache-2.0"
    worker_env_var = "DERVGEN_WORKER_AUDIO_TO_VISEME"

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        return {
            "service": self.meta.service_name,
            "sample_rate_hz": 48000,
            "fps_num": 24,
            "fps_den": 1,
            "frames": [],
            "license_id": self.license_id,
            "commercial_allowed": True,
            "weights_loaded": False,
            "is_mock": True,
        }


class FaunaPoseReconAdapter(_Rfc0145CleanRoomAdapter):
    """Quadruped/avian 3D pose, mesh & dual-layer CurveGroom adapter (Apache-2.0)."""

    meta = AdapterMetadata(
        service_name="fauna_pose_recon",
        model_repo="dervgen/fauna-pose-recon-v1",
        role="mocap",
        min_vram_gb=8,
    )
    license_id = "Apache-2.0"
    worker_env_var = "DERVGEN_WORKER_FAUNA_POSE_RECON"

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        return {
            "service": self.meta.service_name,
            "species_archetype": str(params.get("species_archetype", "quadruped_canine")),
            "joint_count": 40,
            "license_id": self.license_id,
            "commercial_allowed": True,
            "weights_loaded": False,
            "is_mock": True,
        }


class CompositionalSceneReconAdapter(_Rfc0145CleanRoomAdapter):
    """Multi-object everyday compositional scene & articulated mechanism adapter (MIT)."""

    meta = AdapterMetadata(
        service_name="compositional_scene_recon",
        model_repo="dervgen/compositional-scene-recon-v1",
        role="gen3d",
        min_vram_gb=16,
    )
    license_id = "MIT"
    worker_env_var = "DERVGEN_WORKER_COMPOSITIONAL_SCENE_RECON"

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        return {
            "service": self.meta.service_name,
            "objects": [],
            "articulated_mechanisms": [],
            "license_id": self.license_id,
            "commercial_allowed": True,
            "weights_loaded": False,
            "is_mock": True,
        }


__all__ = [
    "AudioToVisemeAdapter",
    "CompositionalSceneReconAdapter",
    "FaunaPoseReconAdapter",
]

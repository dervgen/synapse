"""ProviderRouter: strict separation of closed cloud APIs vs self-hosted GPU models (RFC 0116).

Enforces DESIGN-0116-01 / NEG-186-01 / NEG-186-02:
- Closed-source cloud reasoning/vision APIs (e.g. ``gemini-4-hydrogen``,
  ``gemini-4-pro``, ``deepseek-cloud``) execute strictly over HTTP proxy with
  ``gpu_slots_allocated = 0`` and may NEVER claim a local/Foundary GPU slot.
- Self-hosted GPU models in ``STUDIO_MODEL_PROFILES`` route to ``foundary_gpu``.
- Commercial compliance is computed as an authoritative logical-AND across every
  selected model and provider in a pipeline plan.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from synapse.errors import ContractValidationError
from synapse.models.profiles import STUDIO_MODEL_PROFILES, ModelProfileV1

ExecutionPlane = Literal["cloud_http", "foundary_gpu"]


@dataclass(frozen=True, slots=True)
class CloudProviderSpec:
    """Metadata for a closed-source cloud API endpoint (zero local GPU slots)."""

    provider_id: str
    vendor: str
    endpoint_env_var: str
    commercial_allowed: bool = True
    license_id: str = "Commercial-API-ToS"
    supports_multimodal_vision: bool = True


CLOUD_CLOSED_PROVIDERS: dict[str, CloudProviderSpec] = {
    "gemini-4-hydrogen": CloudProviderSpec(
        provider_id="gemini-4-hydrogen",
        vendor="google",
        endpoint_env_var="DERVGEN_GEMINI_ENDPOINT",
        commercial_allowed=True,
        license_id="Google-Commercial-API",
        supports_multimodal_vision=True,
    ),
    "gemini-4-pro": CloudProviderSpec(
        provider_id="gemini-4-pro",
        vendor="google",
        endpoint_env_var="DERVGEN_GEMINI_ENDPOINT",
        commercial_allowed=True,
        license_id="Google-Commercial-API",
        supports_multimodal_vision=True,
    ),
    "deepseek-cloud": CloudProviderSpec(
        provider_id="deepseek-cloud",
        vendor="deepseek",
        endpoint_env_var="DERVGEN_DEEPSEEK_ENDPOINT",
        commercial_allowed=True,
        license_id="DeepSeek-Commercial-API",
        supports_multimodal_vision=False,
    ),
}

COMMERCIAL_SAFE_ALTERNATIVE_PROFILES: dict[str, ModelProfileV1] = {
    "delight_open": ModelProfileV1(
        model_id="delight_open",
        family="intrinsic_delight",
        display_name="OpenDelight Intrinsic PBR De-Lighter (Commercial-Safe)",
        model_repo="dervgen/open-delight-pbr-v1",
        input_modalities=("multi_view", "video"),
        nvme_gb=8.5,
        min_vram_gb=12.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=8,
        outputs=("albedo", "roughness", "metallic", "normal", "env_radiance"),
    ),
    "wham_comm": ModelProfileV1(
        model_id="wham_comm",
        family="world_mocap",
        display_name="WHAM Commercial World-Space Motion Estimator",
        model_repo="dervgen/wham-commercial-v1",
        input_modalities=("video",),
        nvme_gb=4.2,
        min_vram_gb=10.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=6,
        outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
}


@dataclass(frozen=True, slots=True)
class ProviderRouteDecision:
    """Resolved execution plan for a single model or cloud provider."""

    model_id: str
    execution_plane: ExecutionPlane
    gpu_slots_allocated: int
    min_vram_gb: float
    commercial_allowed: bool
    license_id: str
    endpoint_hint: str


class ProviderRouter:
    """Routes RFC 0116 model requests across cloud HTTP proxies and Foundary GPU slots."""

    def __init__(
        self,
        *,
        cloud_providers: Mapping[str, CloudProviderSpec] | None = None,
        local_profiles: Mapping[str, ModelProfileV1] | None = None,
    ) -> None:
        self._cloud: dict[str, CloudProviderSpec] = dict(
            cloud_providers if cloud_providers is not None else CLOUD_CLOSED_PROVIDERS
        )
        self._local: dict[str, ModelProfileV1] = (
            dict(local_profiles)
            if local_profiles is not None
            else {**STUDIO_MODEL_PROFILES, **COMMERCIAL_SAFE_ALTERNATIVE_PROFILES}
        )

    def resolve(
        self,
        model_id: str,
        *,
        require_gpu_slot: bool = False,
        commercial_only: bool = True,
    ) -> ProviderRouteDecision:
        """Resolve a model or cloud provider into a deterministic route decision.

        Raises :class:`ContractValidationError` (ExitCode 10) if:
        - A closed-source cloud API is requested with ``require_gpu_slot=True``.
        - The model/provider is unknown.
        - ``commercial_only=True`` and ``commercial_allowed`` is False.
        """
        key = model_id.strip().lower()
        cloud_spec = self._cloud.get(key)
        if cloud_spec is not None:
            if require_gpu_slot:
                raise ContractValidationError(
                    f"Closed-source cloud provider {key!r} must NOT allocate a local/Foundary GPU slot.",
                    agent_fix_hint=(
                        "Route closed cloud APIs through ProviderRouter cloud_http plane with "
                        "require_gpu_slot=False, or switch to self-hosted 'deepseek-v4' / 'wan4_open'."
                    ),
                    details={"model_id": key, "commercial_allowed": cloud_spec.commercial_allowed},
                )
            if commercial_only and not cloud_spec.commercial_allowed:
                raise ContractValidationError(
                    f"Cloud provider {key!r} is not approved for commercial_only execution "
                    f"(license={cloud_spec.license_id}).",
                    agent_fix_hint="Select a commercial-approved provider or disable --commercial-only.",
                    details={"model_id": key, "commercial_allowed": False},
                )
            return ProviderRouteDecision(
                model_id=key,
                execution_plane="cloud_http",
                gpu_slots_allocated=0,
                min_vram_gb=0.0,
                commercial_allowed=cloud_spec.commercial_allowed,
                license_id=cloud_spec.license_id,
                endpoint_hint=f"env:{cloud_spec.endpoint_env_var}",
            )

        local_prof = self._local.get(key)
        if local_prof is not None:
            if commercial_only and not local_prof.commercial_allowed:
                raise ContractValidationError(
                    f"Commercial-only policy blocked non-commercial model {key!r} "
                    f"(license={local_prof.license_id}).",
                    agent_fix_hint=(
                        "Replace non-commercial models (e.g. hunyuan3d, diffusion_renderer, "
                        "gvhmr_motion) with commercial-safe profiles (trellis2, wan4_open, "
                        "vdm_upscaler_8k) or omit --commercial-only for internal research."
                    ),
                    details={
                        "model_id": key,
                        "license_id": local_prof.license_id,
                        "commercial_allowed": False,
                    },
                )
            return ProviderRouteDecision(
                model_id=key,
                execution_plane="foundary_gpu",
                gpu_slots_allocated=1,
                min_vram_gb=local_prof.min_vram_gb,
                commercial_allowed=local_prof.commercial_allowed,
                license_id=local_prof.license_id,
                endpoint_hint=f"foundary://serving/{key}",
            )

        raise ContractValidationError(
            f"Unknown model or cloud provider {model_id!r}.",
            agent_fix_hint=(
                "Choose a registered STUDIO_MODEL_PROFILES entry or CLOUD_CLOSED_PROVIDERS ID."
            ),
            details={"model_id": model_id, "commercial_allowed": False},
        )

    def plan_pipeline(
        self,
        model_ids: Sequence[str],
        *,
        commercial_only: bool = True,
    ) -> tuple[list[ProviderRouteDecision], bool]:
        """Resolve an ordered pipeline model list and compute logical-AND commercial compliance."""
        if not model_ids:
            raise ContractValidationError(
                "Pipeline model_ids list must not be empty.",
                agent_fix_hint="Provide at least one model ID (e.g. wan4_open, trellis2).",
            )
        decisions: list[ProviderRouteDecision] = []
        commercial_and = True
        for mid in model_ids:
            dec = self.resolve(mid, require_gpu_slot=False, commercial_only=commercial_only)
            decisions.append(dec)
            commercial_and = commercial_and and dec.commercial_allowed
        return decisions, commercial_and

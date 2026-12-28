"""ProviderRouter: strict separation of closed cloud APIs vs self-hosted GPU models (RFC 0116).

Enforces DESIGN-0116-01 / NEG-186-01 / NEG-186-02 / PR-M91-04:
- Closed-source cloud reasoning/vision APIs (e.g. ``gemini-4-hydrogen``,
  ``gemini-4-pro``, ``deepseek-cloud``) execute strictly over HTTP proxy with
  ``gpu_slots_allocated = 0`` and may NEVER claim a local/Foundary GPU slot.
- Self-hosted GPU models across ``STUDIO_MODEL_PROFILES``,
  ``COMMERCIAL_SAFE_ALTERNATIVE_PROFILES``, ``FACE_TEX_MODEL_PROFILES``, and
  ``DOMAIN_AND_LEGACY_MODEL_PROFILES`` route to ``foundary_gpu`` with zero
  commercial-firewall blind spots across every domain.
- Under ``commercial_only=True``, non-commercial models either deterministically
  substitute an explicit commercial-safe alternative (when
  ``allow_commercial_substitution=True`` and a commercial alternative exists) or
  fail closed with :class:`~synapse.errors.ContractValidationError` (ExitCode 10).
- Commercial compliance is computed as an authoritative logical-AND across every
  selected model and provider in a pipeline plan.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from synapse.errors import ContractValidationError
from synapse.models.profiles import (
    COMMERCIAL_SAFE_ALTERNATIVE_PROFILES as COMMERCIAL_SAFE_ALTERNATIVE_PROFILES,
)
from synapse.models.profiles import (
    DOMAIN_AND_LEGACY_MODEL_PROFILES as DOMAIN_AND_LEGACY_MODEL_PROFILES,
)
from synapse.models.profiles import (
    FACE_TEX_MODEL_PROFILES,
    MOTION_GEN_MODEL_PROFILES,
    STUDIO_MODEL_PROFILES,
    ModelProfileV1,
    assert_restricted_community_policy,
)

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
    legacy_endpoint_env_var: str = ""


CLOUD_CLOSED_PROVIDERS: dict[str, CloudProviderSpec] = {
    "gemini-4-hydrogen": CloudProviderSpec(
        provider_id="gemini-4-hydrogen",
        vendor="google",
        endpoint_env_var="DERVGEN_AI_GATEWAY_URL",
        commercial_allowed=True,
        license_id="Google-Commercial-API",
        supports_multimodal_vision=True,
        legacy_endpoint_env_var="DERVGEN_GEMINI_ENDPOINT",
    ),
    "gemini-4-pro": CloudProviderSpec(
        provider_id="gemini-4-pro",
        vendor="google",
        endpoint_env_var="DERVGEN_AI_GATEWAY_URL",
        commercial_allowed=True,
        license_id="Google-Commercial-API",
        supports_multimodal_vision=True,
        legacy_endpoint_env_var="DERVGEN_GEMINI_ENDPOINT",
    ),
    "gemini-nano-banana-3": CloudProviderSpec(
        provider_id="gemini-nano-banana-3",
        vendor="google",
        endpoint_env_var="DERVGEN_AI_GATEWAY_URL",
        commercial_allowed=True,
        license_id="Google-Commercial-API",
        supports_multimodal_vision=True,
        legacy_endpoint_env_var="DERVGEN_GEMINI_ENDPOINT",
    ),
    "deepseek-cloud": CloudProviderSpec(
        provider_id="deepseek-cloud",
        vendor="deepseek",
        endpoint_env_var="DERVGEN_AI_GATEWAY_URL",
        commercial_allowed=True,
        license_id="DeepSeek-Commercial-API",
        supports_multimodal_vision=False,
        legacy_endpoint_env_var="DERVGEN_DEEPSEEK_ENDPOINT",
    ),
    "qwen4-max": CloudProviderSpec(
        provider_id="qwen4-max",
        vendor="alibaba_dashscope",
        endpoint_env_var="DERVGEN_AI_GATEWAY_URL",
        commercial_allowed=True,
        license_id="Proprietary-Cloud-API",
        supports_multimodal_vision=True,
        legacy_endpoint_env_var="DERVGEN_DASHSCOPE_ENDPOINT",
    ),
    "minimax-m4": CloudProviderSpec(
        provider_id="minimax-m4",
        vendor="minimax",
        endpoint_env_var="DERVGEN_AI_GATEWAY_URL",
        commercial_allowed=True,
        license_id="Proprietary-Cloud-API",
        supports_multimodal_vision=True,
        legacy_endpoint_env_var="DERVGEN_MINIMAX_ENDPOINT",
    ),
    "veo": CloudProviderSpec(
        provider_id="veo",
        vendor="google",
        endpoint_env_var="VEO_API_TOKEN",
        commercial_allowed=True,
        license_id="Google-Commercial-API",
        supports_multimodal_vision=True,
    ),
    "kling1.5": CloudProviderSpec(
        provider_id="kling1.5",
        vendor="kuaishou",
        endpoint_env_var="KLING_API_TOKEN",
        commercial_allowed=True,
        license_id="Kling-Commercial-API",
        supports_multimodal_vision=True,
    ),
    "seedance2.5": CloudProviderSpec(
        provider_id="seedance2.5",
        vendor="bytedance",
        endpoint_env_var="SEEDANCE_API_TOKEN",
        commercial_allowed=True,
        license_id="Seedance-Commercial-API",
        supports_multimodal_vision=True,
    ),
}

# Authoritative same-modal mapping from non-commercial models to commercial-safe substitutes.
# Used ONLY when ``allow_commercial_substitution=True`` under ``commercial_only=True``.
# Models with NO same-modal commercial substitute (e.g. ``hamer``, ``composable_human``,
# ``dust3r_sam2``) intentionally fail closed with ContractValidationError (ExitCode 10).
COMMERCIAL_SAFE_SUBSTITUTIONS: Mapping[str, str] = MappingProxyType(
    {
        # Studio RFC-0099 / RFC-0116 NC models
        "diffusion_renderer": "delight_open",
        "diffusion_renderer_cosmos_7b": "delight_open",
        "gvhmr_motion": "wham_comm",
        "hunyuan3d": "trellis2",
        # FaceTex SYN-RFC-0072 NC models
        "vhap_flame_fit": "gnm_v3_head",
        "smirk_flame_fit": "gnm_v3_head",
        "ffhq_uv_inpaint": "controlnet_uv_inpaint",
        "hifi3d_pbr_skin": "skin_pbr_commercial",
        "arcface_r100": "dinov2_embed",
        # Legacy RFC-0094 & Domain Recon NC models
        "wham": "wham_comm",
        "gvhmr": "wham_comm",
        "motion_extract": "wham_comm",
        "smirk": "face_landmark_ba",
        "decloth": "human_parsing",
        "hunyuan3d_part": "classical_geometry_part_split",
        "hairstep_strand_v1": "classical_orientation_strand_solver",
    }
)


def build_default_local_profiles() -> dict[str, ModelProfileV1]:
    """Build the unified routing profile catalog spanning Studio, FaceTex, MotionGen, Domain, and Legacy models."""
    return {
        **DOMAIN_AND_LEGACY_MODEL_PROFILES,
        **FACE_TEX_MODEL_PROFILES,
        **MOTION_GEN_MODEL_PROFILES,
        **STUDIO_MODEL_PROFILES,
        **COMMERCIAL_SAFE_ALTERNATIVE_PROFILES,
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
    substituted_from: str | None = None
    legacy_endpoint_hint: str = ""


class ProviderRouter:
    """Routes model requests across cloud HTTP proxies and Foundary GPU slots with zero NC blind spots."""

    def __init__(
        self,
        *,
        cloud_providers: Mapping[str, CloudProviderSpec] | None = None,
        local_profiles: Mapping[str, ModelProfileV1] | None = None,
        commercial_only: bool = True,
        allow_commercial_substitution: bool = False,
        commercial_substitutions: Mapping[str, str] | None = None,
    ) -> None:
        self._cloud: dict[str, CloudProviderSpec] = dict(
            cloud_providers if cloud_providers is not None else CLOUD_CLOSED_PROVIDERS
        )
        self._local: dict[str, ModelProfileV1] = (
            dict(local_profiles) if local_profiles is not None else build_default_local_profiles()
        )
        self._commercial_only: bool = bool(commercial_only)
        self._allow_commercial_substitution: bool = bool(allow_commercial_substitution)
        self._substitutions: dict[str, str] = dict(
            commercial_substitutions
            if commercial_substitutions is not None
            else COMMERCIAL_SAFE_SUBSTITUTIONS
        )

    @property
    def local_profiles(self) -> Mapping[str, ModelProfileV1]:
        """Read-only view of all merged local GPU model profiles."""
        return MappingProxyType(self._local)

    def resolve(
        self,
        model_id: str,
        *,
        require_gpu_slot: bool = False,
        commercial_only: bool | None = None,
        allow_commercial_substitution: bool | None = None,
        territory: str | None = None,
        mau_estimate: int | None = None,
        allow_restricted_community: bool = False,
    ) -> ProviderRouteDecision:
        """Resolve a model or cloud provider into a deterministic route decision.

        Raises :class:`ContractValidationError` (ExitCode 10) if:
        - A closed-source cloud API is requested with ``require_gpu_slot=True``.
        - The model/provider is unknown.
        - ``commercial_only=True`` and ``commercial_allowed`` is False (unless
          ``allow_commercial_substitution=True`` and an explicit commercial-safe
          alternative is registered and verified ``commercial_allowed=True``).
        """
        enforce_commercial = (
            self._commercial_only if commercial_only is None else bool(commercial_only)
        )
        allow_sub = (
            self._allow_commercial_substitution
            if allow_commercial_substitution is None
            else bool(allow_commercial_substitution)
        )

        key = model_id.strip().lower()
        cloud_spec = self._cloud.get(key) or self._cloud.get(key.replace("_", "-"))
        if cloud_spec is not None:
            key = cloud_spec.provider_id
            if require_gpu_slot:
                raise ContractValidationError(
                    f"Closed-source cloud provider {key!r} must NOT allocate a local/Foundary GPU slot.",
                    agent_fix_hint=(
                        "Route closed cloud APIs through ProviderRouter cloud_http plane with "
                        "require_gpu_slot=False, or switch to self-hosted 'deepseek-v4' / 'wan4_open'."
                    ),
                    details={"model_id": key, "commercial_allowed": cloud_spec.commercial_allowed},
                )
            if enforce_commercial and not cloud_spec.commercial_allowed:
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
                legacy_endpoint_hint=(
                    f"env:{cloud_spec.legacy_endpoint_env_var}"
                    if cloud_spec.legacy_endpoint_env_var
                    else ""
                ),
            )

        norm_local_key = key.replace("-", "_").replace(".", "_")
        local_prof = self._local.get(key) or self._local.get(norm_local_key)
        if local_prof is not None:
            resolved_key = key if key in self._local else local_prof.model_id
            if enforce_commercial and not local_prof.commercial_allowed:
                alt_id = self._substitutions.get(resolved_key)
                alt_prof = self._local.get(alt_id) if alt_id else None
                if allow_sub and alt_id and alt_prof is not None and alt_prof.commercial_allowed:
                    return ProviderRouteDecision(
                        model_id=alt_id,
                        execution_plane="foundary_gpu",
                        gpu_slots_allocated=1,
                        min_vram_gb=alt_prof.min_vram_gb,
                        commercial_allowed=True,
                        license_id=alt_prof.license_id,
                        endpoint_hint=f"foundary://serving/{alt_id}",
                        substituted_from=resolved_key,
                    )

                details: dict[str, object] = {
                    "model_id": resolved_key,
                    "license_id": local_prof.license_id,
                    "commercial_allowed": False,
                }
                if alt_id and alt_prof is not None and alt_prof.commercial_allowed:
                    details["commercial_alternative"] = alt_id
                    fix_hint = (
                        f"Replace non-commercial model {resolved_key!r} with commercial-safe "
                        f"alternative {alt_id!r} (or pass allow_commercial_substitution=True), "
                        "or omit --commercial-only for internal research."
                    )
                else:
                    fix_hint = (
                        f"No commercial-safe substitution is available for non-commercial model "
                        f"{resolved_key!r}; select a commercial-approved model profile or omit "
                        "--commercial-only for internal research."
                    )
                raise ContractValidationError(
                    f"Commercial-only policy blocked non-commercial model {resolved_key!r} "
                    f"(license={local_prof.license_id}).",
                    agent_fix_hint=fix_hint,
                    details=details,
                )
            assert_restricted_community_policy(
                local_prof,
                commercial_only=enforce_commercial,
                territory=territory,
                mau_estimate=mau_estimate,
                allow_restricted_community=allow_restricted_community,
            )
            return ProviderRouteDecision(
                model_id=resolved_key,
                execution_plane="foundary_gpu",
                gpu_slots_allocated=1,
                min_vram_gb=local_prof.min_vram_gb,
                commercial_allowed=local_prof.commercial_allowed,
                license_id=local_prof.license_id,
                endpoint_hint=f"foundary://serving/{resolved_key}",
            )

        raise ContractValidationError(
            f"Unknown model or cloud provider {model_id!r}.",
            agent_fix_hint=(
                "Choose a registered model profile (STUDIO/FACE_TEX/DOMAIN/COMMERCIAL_SAFE) "
                "or CLOUD_CLOSED_PROVIDERS ID."
            ),
            details={"model_id": model_id, "commercial_allowed": False},
        )

    def plan_pipeline(
        self,
        model_ids: Sequence[str],
        *,
        commercial_only: bool | None = None,
        allow_commercial_substitution: bool | None = None,
        territory: str | None = None,
        mau_estimate: int | None = None,
        allow_restricted_community: bool = False,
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
            dec = self.resolve(
                mid,
                require_gpu_slot=False,
                commercial_only=commercial_only,
                allow_commercial_substitution=allow_commercial_substitution,
                territory=territory,
                mau_estimate=mau_estimate,
                allow_restricted_community=allow_restricted_community,
            )
            decisions.append(dec)
            commercial_and = commercial_and and dec.commercial_allowed
        return decisions, commercial_and

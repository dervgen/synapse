"""synapse.adapters — Lazy-loading package for 3D bridges and legacy video adapters.

Exports are resolved lazily via PEP 562 ``__getattr__`` (PR-M105-05) so importing
3D-only components such as ``SceneLayerNb3Bridge`` or ``NanoBanana3Adapter`` never
loads legacy video modules (``wan``, ``vace``, ``cloud``, ``scheduler``,
``spatial_memory``, ``lora``, ``mock``, ``wan_diffusers``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from synapse.adapters._registry import create_adapter, list_adapters
    from synapse.adapters.base import (
        AdapterTier,
        PreparedConditionPayload,
        VideoGenerationConfig,
        VideoModelAdapter,
        VideoResult,
        register_adapter,
    )
    from synapse.adapters.cloud import (
        CloudApiTransport,
        DegradedSegment,
        HttpCloudTransport,
        KlingAdapter,
        MockCloudTransport,
        SeedanceAdapter,
        VeoAdapter,
        degrade_fgpp_for_blackbox,
    )
    from synapse.adapters.lora import (
        LoRAManifest,
        LoRAPatchHook,
        MultiLoRAManager,
        patch_wan_adapter_with_lora,
    )
    from synapse.adapters.mock import DefectInjectionConfig, MockVideoAdapter
    from synapse.adapters.nano_banana3 import (
        NB3_BANNED_PARAMS,
        NB3_GATEWAY_TOKEN_ENV,
        NB3_GATEWAY_URL_ENV,
        NB3_GEMINI_ENDPOINT_ENV,
        NB3_MODEL_ID,
        GatewayNB3Provider,
        GoogleGenAINanoBanana3Transport,
        MockNanoBanana3Transport,
        MockNB3Provider,
        NanoBanana3Adapter,
        NanoBanana3Transport,
        NB3RateLimitError,
        NB3ReferenceImage,
        NB3RequestSpec,
        NB3ResponseArtifact,
        NB3SanitizedPayload,
        OfficialAPINB3Provider,
        build_nb3_interactions_payload,
        create_nb3_provider,
    )
    from synapse.adapters.scene_layer_nb3_bridge import (
        EditMode,
        SceneLayerNb3Bridge,
        SceneLayerNb3Request,
        SceneLayerNb3Result,
        SettlerFn,
        verify_unmasked_zero_drift,
    )
    from synapse.adapters.scheduler import (
        CausalWindowPlan,
        ConditionScheduler,
        DiscontinuityDetector,
        ReanchorRequest,
        ScheduledWindow,
        WindowSlice,
        compute_latent_flow_operator,
        cross_dissolve_pixels,
        fuse_overlapping_latents,
        inject_spatial_memory_control,
    )
    from synapse.adapters.spatial_memory import (
        SpatialMemory,
        SpatialMemoryConfig,
        SpatialPointCloud,
        compute_reference_consistency_score,
        depth_to_world_points,
    )
    from synapse.adapters.vace import (
        ConditionMode,
        MockVaceBackend,
        VaceAdapter,
        VaceBackendTransport,
        VaceTaskMode,
        VCUPayload,
    )
    from synapse.adapters.wan import (
        FoundaryHttpTransport,
        LocalCallableBackend,
        WanAdapter,
        WanBackendTransport,
    )
    from synapse.adapters.wan_diffusers import DiffusersWanBackend

_BASE_EXPORTS = frozenset(
    {
        "AdapterTier",
        "PreparedConditionPayload",
        "VideoGenerationConfig",
        "VideoModelAdapter",
        "VideoResult",
        "register_adapter",
    }
)
_REGISTRY_EXPORTS = frozenset({"create_adapter", "list_adapters"})
_CLOUD_EXPORTS = frozenset(
    {
        "CloudApiTransport",
        "DegradedSegment",
        "HttpCloudTransport",
        "KlingAdapter",
        "MockCloudTransport",
        "SeedanceAdapter",
        "VeoAdapter",
        "degrade_fgpp_for_blackbox",
    }
)
_LORA_EXPORTS = frozenset(
    {
        "LoRAManifest",
        "LoRAPatchHook",
        "MultiLoRAManager",
        "patch_wan_adapter_with_lora",
    }
)
_MOCK_EXPORTS = frozenset({"DefectInjectionConfig", "MockVideoAdapter"})
_NB3_EXPORTS = frozenset(
    {
        "NB3_BANNED_PARAMS",
        "NB3_GATEWAY_TOKEN_ENV",
        "NB3_GATEWAY_URL_ENV",
        "NB3_GEMINI_ENDPOINT_ENV",
        "NB3_MODEL_ID",
        "GatewayNB3Provider",
        "GoogleGenAINanoBanana3Transport",
        "MockNanoBanana3Transport",
        "MockNB3Provider",
        "NanoBanana3Adapter",
        "NanoBanana3Transport",
        "NB3RateLimitError",
        "NB3ReferenceImage",
        "NB3RequestSpec",
        "NB3ResponseArtifact",
        "NB3SanitizedPayload",
        "OfficialAPINB3Provider",
        "build_nb3_interactions_payload",
        "create_nb3_provider",
    }
)
_SCENE_LAYER_EXPORTS = frozenset(
    {
        "EditMode",
        "SceneLayerNb3Bridge",
        "SceneLayerNb3Request",
        "SceneLayerNb3Result",
        "SettlerFn",
        "verify_unmasked_zero_drift",
    }
)
_SCHEDULER_EXPORTS = frozenset(
    {
        "CausalWindowPlan",
        "ConditionScheduler",
        "DiscontinuityDetector",
        "ReanchorRequest",
        "ScheduledWindow",
        "WindowSlice",
        "compute_latent_flow_operator",
        "cross_dissolve_pixels",
        "fuse_overlapping_latents",
        "inject_spatial_memory_control",
    }
)
_SPATIAL_MEMORY_EXPORTS = frozenset(
    {
        "SpatialMemory",
        "SpatialMemoryConfig",
        "SpatialPointCloud",
        "compute_reference_consistency_score",
        "depth_to_world_points",
    }
)
_VACE_EXPORTS = frozenset(
    {
        "ConditionMode",
        "MockVaceBackend",
        "VaceAdapter",
        "VaceBackendTransport",
        "VaceTaskMode",
        "VCUPayload",
    }
)
_WAN_EXPORTS = frozenset(
    {
        "FoundaryHttpTransport",
        "LocalCallableBackend",
        "WanAdapter",
        "WanBackendTransport",
    }
)
_WAN_DIFFUSERS_EXPORTS = frozenset({"DiffusersWanBackend"})


def __getattr__(name: str) -> Any:
    if name in _SCENE_LAYER_EXPORTS:
        from synapse.adapters import scene_layer_nb3_bridge

        return getattr(scene_layer_nb3_bridge, name)
    if name in _NB3_EXPORTS:
        from synapse.adapters import nano_banana3

        return getattr(nano_banana3, name)
    if name in _REGISTRY_EXPORTS:
        from synapse.adapters import _registry

        return getattr(_registry, name)
    if name in _BASE_EXPORTS:
        from synapse.adapters import base

        return getattr(base, name)
    if name in _MOCK_EXPORTS:
        from synapse.adapters import mock

        return getattr(mock, name)
    if name in _CLOUD_EXPORTS:
        from synapse.adapters import cloud

        return getattr(cloud, name)
    if name in _LORA_EXPORTS:
        from synapse.adapters import lora

        return getattr(lora, name)
    if name in _SCHEDULER_EXPORTS:
        from synapse.adapters import scheduler

        return getattr(scheduler, name)
    if name in _SPATIAL_MEMORY_EXPORTS:
        from synapse.adapters import spatial_memory

        return getattr(spatial_memory, name)
    if name in _VACE_EXPORTS:
        from synapse.adapters import vace

        return getattr(vace, name)
    if name in _WAN_EXPORTS:
        from synapse.adapters import wan

        return getattr(wan, name)
    if name in _WAN_DIFFUSERS_EXPORTS:
        from synapse.adapters import wan_diffusers

        return getattr(wan_diffusers, name)
    raise AttributeError(f"module 'synapse.adapters' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "NB3_BANNED_PARAMS",
    "NB3_GATEWAY_TOKEN_ENV",
    "NB3_GATEWAY_URL_ENV",
    "NB3_GEMINI_ENDPOINT_ENV",
    "NB3_MODEL_ID",
    "AdapterTier",
    "CausalWindowPlan",
    "CloudApiTransport",
    "ConditionMode",
    "ConditionScheduler",
    "DefectInjectionConfig",
    "DegradedSegment",
    "DiffusersWanBackend",
    "DiscontinuityDetector",
    "EditMode",
    "FoundaryHttpTransport",
    "GatewayNB3Provider",
    "GoogleGenAINanoBanana3Transport",
    "HttpCloudTransport",
    "KlingAdapter",
    "LoRAManifest",
    "LoRAPatchHook",
    "LocalCallableBackend",
    "MockCloudTransport",
    "MockNB3Provider",
    "MockNanoBanana3Transport",
    "MockVaceBackend",
    "MockVideoAdapter",
    "MultiLoRAManager",
    "NB3RateLimitError",
    "NB3ReferenceImage",
    "NB3RequestSpec",
    "NB3ResponseArtifact",
    "NB3SanitizedPayload",
    "NanoBanana3Adapter",
    "NanoBanana3Transport",
    "OfficialAPINB3Provider",
    "PreparedConditionPayload",
    "ReanchorRequest",
    "SceneLayerNb3Bridge",
    "SceneLayerNb3Request",
    "SceneLayerNb3Result",
    "ScheduledWindow",
    "SeedanceAdapter",
    "SettlerFn",
    "SpatialMemory",
    "SpatialMemoryConfig",
    "SpatialPointCloud",
    "VCUPayload",
    "VaceAdapter",
    "VaceBackendTransport",
    "VaceTaskMode",
    "VeoAdapter",
    "VideoGenerationConfig",
    "VideoModelAdapter",
    "VideoResult",
    "WanAdapter",
    "WanBackendTransport",
    "WindowSlice",
    "build_nb3_interactions_payload",
    "compute_latent_flow_operator",
    "compute_reference_consistency_score",
    "create_adapter",
    "create_nb3_provider",
    "cross_dissolve_pixels",
    "degrade_fgpp_for_blackbox",
    "depth_to_world_points",
    "fuse_overlapping_latents",
    "inject_spatial_memory_control",
    "list_adapters",
    "patch_wan_adapter_with_lora",
    "register_adapter",
    "verify_unmasked_zero_drift",
]

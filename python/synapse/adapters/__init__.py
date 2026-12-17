"""synapse.adapters — Video generation model adapters.

This package provides the ``VideoModelAdapter`` plugin interface and a
global registry for discovering and instantiating adapters by name.

The ``MockVideoAdapter`` is always available and registered at import
time for deterministic CPU-only testing.
"""

from __future__ import annotations

from synapse.adapters.base import (
    AdapterTier,
    PreparedConditionPayload,
    VideoGenerationConfig,
    VideoModelAdapter,
    VideoResult,
    create_adapter,
    list_adapters,
    register_adapter,
)

# Import cloud module to trigger @register_adapter side-effects.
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

# Import lora subpackage for LoRA manifest, manager and patcher.
from synapse.adapters.lora import (
    LoRAManifest,
    LoRAPatchHook,
    MultiLoRAManager,
    patch_wan_adapter_with_lora,
)

# Import mock module to trigger @register_adapter side-effect.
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

# Import vace module to trigger @register_adapter side-effect.
from synapse.adapters.vace import (
    ConditionMode,
    MockVaceBackend,
    VaceAdapter,
    VaceBackendTransport,
    VaceTaskMode,
    VCUPayload,
)

# Import wan module to trigger @register_adapter side-effect.
from synapse.adapters.wan import (
    FoundaryHttpTransport,
    LocalCallableBackend,
    WanAdapter,
    WanBackendTransport,
)
from synapse.adapters.wan_diffusers import DiffusersWanBackend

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

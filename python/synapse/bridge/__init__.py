"""Bridge subpackage: upstream ``@aether`` / ``caelum`` / ``fulgur`` & ``foundary`` FFI.

This package provides:

- :mod:`synapse.bridge.aether_bridge` — Tier-0 lazy bridge to ``@aether`` native
  metrics, color, geometry, animation, and compression extensions.
- :mod:`synapse.bridge.caelum_bridge` — Tier-0 lazy bridge to optional ``caelum-core``
  MC diagnostics and PyOpenColorIO transforms.
- :mod:`synapse.bridge.fulgur_bridge` — Tier-0 fail-closed bridge to optional ``fulgur``
  headless GPU/Lavapipe AOV readback (explicitly rejects ``Backend.NULL``).
- :mod:`synapse.bridge.foundary_client` — Pydantic request/response models
  and abstract transport for the ``foundary`` container inference services.
- :mod:`synapse.bridge.hitl` — HITL (Human-In-The-Loop) 15-minute circuit
  breaker and ``CommandIR`` data collection records.
"""

from __future__ import annotations

from synapse.bridge.aether_bridge import (
    get_aether_animation,
    get_aether_compress,
    get_aether_geo,
    get_aether_metrics,
    has_aether_animation,
    has_aether_color,
    has_aether_compress,
    has_aether_geo,
    has_aether_metrics,
    native_acescg_to_linear,
    native_compact_mesh,
    native_compare_hdr_frames,
    native_compute_ciede2000,
    native_compute_flip,
    native_compute_hausdorff,
    native_compute_masked_psnr,
    native_compute_psnr,
    native_compute_ssim,
    native_compute_tiled_psnr,
    native_cryptomatte_name_hash_u32,
    native_evaluate_sh_basis,
    native_evaluate_sh_irradiance,
    native_generate_heatmap,
    native_linear_to_acescg,
    native_linear_to_srgb,
    native_load_mesh,
    native_rotate_sh,
    native_simplify_mesh,
    native_srgb_to_linear,
    native_tonemap_image,
)
from synapse.bridge.aether_geo_worker_client import (
    FMESH_MAGIC,
    FMESH_VERSION,
    AetherGeoWorkerClient,
    FMeshData,
    read_fmesh_bin,
    write_fmesh_bin,
)
from synapse.bridge.backend import (
    MockVgBackend,
    VgBackend,
    enforce_distillation_geometry_gate,
    get_recon_backend,
    register_recon_backend,
)
from synapse.bridge.caelum_bridge import (
    apply_ocio_transform,
    compute_outlier_clipped_relmse,
    decompose_noise_and_bias,
    detect_fireflies,
    has_caelum,
    has_caelum_metrics,
    has_caelum_ocio,
    has_firefly_detector,
)
from synapse.bridge.diffusion_renderer import (
    DiffRendererMode,
    DiffusionRendererTransport,
    DualTrackComparisonResult,
    FoundaryDiffusionRendererBackend,
    GBufferResult,
    MockDiffusionRendererBackend,
    RelitResult,
    compare_inverse_rendering_tracks,
    fgpp_channels_to_gbuffer_inputs,
    gbuffer_to_fgpp_channels,
)
from synapse.bridge.foundary_client import (
    FOUNDARY_SERVICE_NAMES,
    FoundaryClient,
    FoundaryJobStatus,
    FoundaryRequest,
    FoundaryResponse,
    FoundaryServiceName,
    FoundaryTransport,
    HttpFoundaryTransport,
    MockFoundaryTransport,
)
from synapse.bridge.fulgur_bridge import (
    FulgurHeadlessAovProvider,
    FulgurPreviewTelemetry,
    compile_stage_for_fulgur_preview,
    has_fulgur,
    render_gaussian_splats,
    show_program_via_fulgur,
)
from synapse.bridge.hitl import (
    CommandIRRecord,
    FallbackAction,
    OperatorIdentity,
    PersistentHitlLedger,
)
from synapse.bridge.sam2_transport import (
    FoundarySAM2Backend,
    MockSAM2Backend,
    SAM2FrameResult,
    SAM2InstanceMask,
    SAM2Prompt,
    SAM2PromptType,
    SAM2SequenceResult,
    SAM2Transport,
    compute_mask_iou,
    fuse_sam2_cryptomatte,
)

# SynapseReconBackend lives in synapse.recon.backend (Tier 2);
# bridge is Tier 0, so it is lazy re-exported via __getattr__.


def __getattr__(name: str) -> object:
    if name == "SynapseReconBackend":
        from synapse.bridge.backend import __getattr__ as _backend_getattr

        return _backend_getattr(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FMESH_MAGIC",
    "FMESH_VERSION",
    "FOUNDARY_SERVICE_NAMES",
    "AetherGeoWorkerClient",
    "CommandIRRecord",
    "DiffRendererMode",
    "DiffusionRendererTransport",
    "DualTrackComparisonResult",
    "FMeshData",
    "FallbackAction",
    "FoundaryClient",
    "FoundaryDiffusionRendererBackend",
    "FoundaryJobStatus",
    "FoundaryRequest",
    "FoundaryResponse",
    "FoundarySAM2Backend",
    "FoundaryServiceName",
    "FoundaryTransport",
    "FulgurHeadlessAovProvider",
    "FulgurPreviewTelemetry",
    "GBufferResult",
    "HttpFoundaryTransport",
    "MockDiffusionRendererBackend",
    "MockFoundaryTransport",
    "MockSAM2Backend",
    "MockVgBackend",
    "OperatorIdentity",
    "PersistentHitlLedger",
    "RelitResult",
    "SAM2FrameResult",
    "SAM2InstanceMask",
    "SAM2Prompt",
    "SAM2PromptType",
    "SAM2SequenceResult",
    "SAM2Transport",
    "SynapseReconBackend",
    "VgBackend",
    "apply_ocio_transform",
    "compare_inverse_rendering_tracks",
    "compile_stage_for_fulgur_preview",
    "compute_mask_iou",
    "compute_outlier_clipped_relmse",
    "decompose_noise_and_bias",
    "detect_fireflies",
    "enforce_distillation_geometry_gate",
    "fgpp_channels_to_gbuffer_inputs",
    "fuse_sam2_cryptomatte",
    "gbuffer_to_fgpp_channels",
    "get_aether_animation",
    "get_aether_compress",
    "get_aether_geo",
    "get_aether_metrics",
    "get_recon_backend",
    "has_aether_animation",
    "has_aether_color",
    "has_aether_compress",
    "has_aether_geo",
    "has_aether_metrics",
    "has_caelum",
    "has_caelum_metrics",
    "has_caelum_ocio",
    "has_firefly_detector",
    "has_fulgur",
    "native_acescg_to_linear",
    "native_compact_mesh",
    "native_compare_hdr_frames",
    "native_compute_ciede2000",
    "native_compute_flip",
    "native_compute_hausdorff",
    "native_compute_masked_psnr",
    "native_compute_psnr",
    "native_compute_ssim",
    "native_compute_tiled_psnr",
    "native_cryptomatte_name_hash_u32",
    "native_evaluate_sh_basis",
    "native_evaluate_sh_irradiance",
    "native_generate_heatmap",
    "native_linear_to_acescg",
    "native_linear_to_srgb",
    "native_load_mesh",
    "native_rotate_sh",
    "native_simplify_mesh",
    "native_srgb_to_linear",
    "native_tonemap_image",
    "read_fmesh_bin",
    "register_recon_backend",
    "render_gaussian_splats",
    "show_program_via_fulgur",
    "write_fmesh_bin",
]

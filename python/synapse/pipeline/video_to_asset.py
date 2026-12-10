"""RFC 0116 video-to-asset 4-stage pipeline facade (decomposed in PR-M95-03)."""

from __future__ import annotations

from synapse.bridge.http_security import safe_urlopen as safe_urlopen
from synapse.errors import AssetNotFoundError as AssetNotFoundError
from synapse.errors import BackendUnavailableError as BackendUnavailableError
from synapse.errors import CircuitBreakerError as CircuitBreakerError
from synapse.errors import ContractValidationError as ContractValidationError
from synapse.errors import NotImplementedStageError as NotImplementedStageError
from synapse.orchestration.provider_router import ProviderRouter as ProviderRouter
from synapse.pipeline._v2a_ingest import (
    HttpDonorVaultConnector as HttpDonorVaultConnector,
)
from synapse.pipeline._v2a_ingest import (
    HttpRenderFarmConnector as HttpRenderFarmConnector,
)
from synapse.pipeline._v2a_ingest import (
    RenderFarmConnector as RenderFarmConnector,
)
from synapse.pipeline._v2a_ingest import (
    _stage1_foundary_and_vault as _stage1_foundary_and_vault,
)
from synapse.pipeline._v2a_reconstruct import (
    _run_aether_geo_worker as _run_aether_geo_worker,
)
from synapse.pipeline._v2a_reconstruct import (
    _stage2_and_3_sculpt_bake as _stage2_and_3_sculpt_bake,
)
from synapse.pipeline._v2a_reconstruct import (
    _stage4_render_farm_submit as _stage4_render_farm_submit,
)
from synapse.pipeline._v2a_runner import (
    run_video_to_asset as run_video_to_asset,
)
from synapse.pipeline._v2a_schemas import (
    _ARRAY_EXTS as _ARRAY_EXTS,
)
from synapse.pipeline._v2a_schemas import (
    _IMAGE_EXTS as _IMAGE_EXTS,
)
from synapse.pipeline._v2a_schemas import (
    _VALID_STAGES as _VALID_STAGES,
)
from synapse.pipeline._v2a_schemas import (
    _VIDEO_EXTS as _VIDEO_EXTS,
)
from synapse.pipeline._v2a_schemas import (
    STAGE2_TIMEOUT_LIMIT_S as STAGE2_TIMEOUT_LIMIT_S,
)
from synapse.pipeline._v2a_schemas import (
    DonorVaultConnector as DonorVaultConnector,
)
from synapse.pipeline._v2a_schemas import (
    _build_foundary_inputs as _build_foundary_inputs,
)
from synapse.pipeline._v2a_schemas import (
    _check_service_health as _check_service_health,
)
from synapse.pipeline._v2a_schemas import (
    _compute_input_sha256 as _compute_input_sha256,
)
from synapse.pipeline._v2a_schemas import (
    _encode_ndarray_wire as _encode_ndarray_wire,
)
from synapse.pipeline._v2a_schemas import (
    _expand_single_frame_to_views as _expand_single_frame_to_views,
)
from synapse.pipeline._v2a_schemas import (
    _extract_embedding_from_outputs as _extract_embedding_from_outputs,
)
from synapse.pipeline._v2a_schemas import (
    _http_json_request as _http_json_request,
)
from synapse.pipeline._v2a_schemas import (
    _load_array_frames as _load_array_frames,
)
from synapse.pipeline._v2a_schemas import (
    _load_single_image_rgb as _load_single_image_rgb,
)
from synapse.pipeline._v2a_schemas import (
    _load_video_frames as _load_video_frames,
)
from synapse.pipeline._v2a_schemas import (
    _normalize_rgb_frame as _normalize_rgb_frame,
)
from synapse.pipeline._v2a_schemas import (
    _parse_models as _parse_models,
)
from synapse.pipeline._v2a_schemas import (
    _resolve_cloud_endpoint as _resolve_cloud_endpoint,
)
from synapse.pipeline._v2a_schemas import (
    _try_decode_keyframes_optional as _try_decode_keyframes_optional,
)
from synapse.pipeline._v2a_schemas import (
    _write_json_artifact as _write_json_artifact,
)
from synapse.pipeline._v2a_schemas import (
    decode_keyframes_for_probe as decode_keyframes_for_probe,
)
from synapse.pipeline._v2a_schemas import (
    plan_video_to_asset as plan_video_to_asset,
)
from synapse.pipeline._v2a_schemas import (
    probe_video_to_asset as probe_video_to_asset,
)
from synapse.recon.donor_probe_router import EMBEDDING_DIM as EMBEDDING_DIM
from synapse.recon.donor_probe_router import NUM_CLAY_VIEWS as NUM_CLAY_VIEWS
from synapse.recon.donor_probe_router import DonorCandidate as DonorCandidate
from synapse.recon.donor_probe_router import MorphDistortionReport as MorphDistortionReport
from synapse.recon.donor_probe_router import ProbeBackend as ProbeBackend
from synapse.recon.donor_probe_router import (
    _resolve_dinov2_weights_source as _resolve_dinov2_weights_source,
)
from synapse.recon.donor_probe_router import extract_8view_clay_probe as extract_8view_clay_probe
from synapse.recon.donor_probe_router import (
    route_donor_initialization as route_donor_initialization,
)

__all__ = [
    "STAGE2_TIMEOUT_LIMIT_S",
    "DonorVaultConnector",
    "HttpDonorVaultConnector",
    "HttpRenderFarmConnector",
    "RenderFarmConnector",
    "decode_keyframes_for_probe",
    "plan_video_to_asset",
    "probe_video_to_asset",
    "run_video_to_asset",
]

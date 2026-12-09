"""Studio 3D/Face/Video/Motion serving adapters facade (decomposed into dervgen_serving._studio in PR-M95-03; zero Python loops)."""

from __future__ import annotations

from synapse.errors import ContractValidationError as ContractValidationError
from synapse.models.profiles import FACE_TEX_MODEL_PROFILES as FACE_TEX_MODEL_PROFILES
from synapse.orchestration.provider_router import (
    COMMERCIAL_SAFE_ALTERNATIVE_PROFILES as COMMERCIAL_SAFE_ALTERNATIVE_PROFILES,
)

from dervgen_serving._adapters.base import AdapterMetadata as AdapterMetadata
from dervgen_serving._adapters.base import BaseServingAdapter as BaseServingAdapter
from dervgen_serving._adapters.base import (
    ServiceWeightsUnavailableError as ServiceWeightsUnavailableError,
)
from dervgen_serving._studio.base_3d import (
    STUDIO_RUNTIME_TIERS as STUDIO_RUNTIME_TIERS,
)
from dervgen_serving._studio.base_3d import (
    Base3DModelAdapter as Base3DModelAdapter,
)
from dervgen_serving._studio.base_3d import (
    _make_studio_adapter_class as _make_studio_adapter_class,
)
from dervgen_serving._studio.concept_3d import (
    FACE_TEX_SERVING_SPECS as FACE_TEX_SERVING_SPECS,
)
from dervgen_serving._studio.concept_3d import (
    STUDIO_ADAPTER_CLASSES as STUDIO_ADAPTER_CLASSES,
)
from dervgen_serving._studio.concept_3d import (
    ComposableHumanAdapter as ComposableHumanAdapter,
)
from dervgen_serving._studio.concept_3d import (
    Dust3rSam2Adapter as Dust3rSam2Adapter,
)
from dervgen_serving._studio.concept_3d import (
    FluxConceptAdapter as FluxConceptAdapter,
)
from dervgen_serving._studio.concept_3d import (
    Hunyuan3DAdapter as Hunyuan3DAdapter,
)
from dervgen_serving._studio.concept_3d import (
    InstantMeshAdapter as InstantMeshAdapter,
)
from dervgen_serving._studio.concept_3d import (
    MvAdapterICLightAdapter as MvAdapterICLightAdapter,
)
from dervgen_serving._studio.concept_3d import (
    Trellis2Adapter as Trellis2Adapter,
)
from dervgen_serving._studio.concept_3d import (
    TripoSGAdapter as TripoSGAdapter,
)
from dervgen_serving._studio.concept_3d import (
    _make_face_tex_adapter_class as _make_face_tex_adapter_class,
)
from dervgen_serving._studio.dispatch_3d import (
    ReconModelRunnerRegistry as ReconModelRunnerRegistry,
)
from dervgen_serving._studio.dispatch_3d import (
    _validate_single_weight_tensor as _validate_single_weight_tensor,
)
from dervgen_serving._studio.dispatch_3d import (
    depth_map_to_watertight_mesh as depth_map_to_watertight_mesh,
)
from dervgen_serving._studio.dispatch_native import (
    _dispatch_dust3r_package as _dispatch_dust3r_package,
)
from dervgen_serving._studio.dispatch_native import (
    _dispatch_hunyuan3d_package as _dispatch_hunyuan3d_package,
)
from dervgen_serving._studio.dispatch_native import (
    _dispatch_instantmesh_package as _dispatch_instantmesh_package,
)
from dervgen_serving._studio.dispatch_native import (
    _dispatch_mediapipe_package as _dispatch_mediapipe_package,
)
from dervgen_serving._studio.dispatch_native import (
    _dispatch_mv_adapter_iclight_package as _dispatch_mv_adapter_iclight_package,
)
from dervgen_serving._studio.dispatch_native import (
    _dispatch_trellis2_package as _dispatch_trellis2_package,
)
from dervgen_serving._studio.dispatch_native import (
    _dispatch_triposg_package as _dispatch_triposg_package,
)
from dervgen_serving._studio.dispatch_native import (
    _extract_pil_image_for_3d as _extract_pil_image_for_3d,
)
from dervgen_serving._studio.dispatch_native import (
    _invoke_native_3d_package as _invoke_native_3d_package,
)
from dervgen_serving._studio.dispatch_native import (
    _normalize_upstream_3d_output as _normalize_upstream_3d_output,
)
from dervgen_serving._studio.face_tex import (
    FACE_TEX_ADAPTER_CLASSES as FACE_TEX_ADAPTER_CLASSES,
)
from dervgen_serving._studio.face_tex import (
    RFC0116_SERVING_SPECS as RFC0116_SERVING_SPECS,
)
from dervgen_serving._studio.face_tex import (
    RFC0116_WORKER_SPECS as RFC0116_WORKER_SPECS,
)
from dervgen_serving._studio.face_tex import (
    FaceGnmFitServingAdapter as FaceGnmFitServingAdapter,
)
from dervgen_serving._studio.rfc0116_motion import (
    RFC0116_ADAPTER_CLASSES as RFC0116_ADAPTER_CLASSES,
)
from dervgen_serving._studio.rfc0116_motion import (
    GvhmrMotionAdapter as GvhmrMotionAdapter,
)
from dervgen_serving._studio.rfc0116_motion import (
    WhamCommercialAdapter as WhamCommercialAdapter,
)
from dervgen_serving._studio.rfc0116_motion import (
    _BaseWorldMotionAdapter as _BaseWorldMotionAdapter,
)
from dervgen_serving._studio.rfc0116_motion import (
    _validate_and_extract_motion_signal as _validate_and_extract_motion_signal,
)
from dervgen_serving._studio.rfc0116_video import (
    DiffusionRendererAdapter as DiffusionRendererAdapter,
)
from dervgen_serving._studio.rfc0116_video import (
    OpenDelightAdapter as OpenDelightAdapter,
)
from dervgen_serving._studio.rfc0116_video import (
    Rfc0116ServingAdapter as Rfc0116ServingAdapter,
)
from dervgen_serving._studio.rfc0116_video import (
    VdmUpscaler8kAdapter as VdmUpscaler8kAdapter,
)
from dervgen_serving._studio.rfc0116_video import (
    Wan4OpenAdapter as Wan4OpenAdapter,
)
from dervgen_serving._studio.rfc0116_video import (
    _BaseIntrinsicDelightAdapter as _BaseIntrinsicDelightAdapter,
)
from dervgen_serving._studio.rfc0116_video import (
    _decode_4d_rgb_batch as _decode_4d_rgb_batch,
)
from dervgen_serving._studio.rfc0116_video import (
    _decode_optional_scalar_map as _decode_optional_scalar_map,
)
from dervgen_serving._studio.security import (
    _REAL_WEIGHT_GLOBS as _REAL_WEIGHT_GLOBS,
)
from dervgen_serving._studio.security import (
    _RECON_MODEL_SPECS as _RECON_MODEL_SPECS,
)
from dervgen_serving._studio.security import (
    COMMERCIAL_SAFE_ALTERNATIVES as COMMERCIAL_SAFE_ALTERNATIVES,
)
from dervgen_serving._studio.security import (
    CommercialLicenseViolationError as CommercialLicenseViolationError,
)
from dervgen_serving._studio.security import (
    ModelWeightsInvalidError as ModelWeightsInvalidError,
)
from dervgen_serving._studio.security import (
    ProgressCallback as ProgressCallback,
)
from dervgen_serving._studio.security import (
    Real3DRuntimeUnavailableError as Real3DRuntimeUnavailableError,
)
from dervgen_serving._studio.security import (
    ReconModelRunnerSpec as ReconModelRunnerSpec,
)
from dervgen_serving._studio.security import (
    ReconRunnerCallable as ReconRunnerCallable,
)
from dervgen_serving._studio.security import (
    SubprocessWorkerSpec as SubprocessWorkerSpec,
)
from dervgen_serving._studio.security import (
    UnsafeImagePathError as UnsafeImagePathError,
)
from dervgen_serving._studio.security import (
    UntrustedWorkerCommandError as UntrustedWorkerCommandError,
)
from dervgen_serving._studio.security import (
    _allowed_input_roots_for_adapter as _allowed_input_roots_for_adapter,
)
from dervgen_serving._studio.security import (
    _decode_rgb_image_for_native as _decode_rgb_image_for_native,
)
from dervgen_serving._studio.security import (
    _derive_landmarks_from_parsing_mask as _derive_landmarks_from_parsing_mask,
)
from dervgen_serving._studio.security import (
    _dispatch_diffusers_package as _dispatch_diffusers_package,
)
from dervgen_serving._studio.security import (
    _dispatch_transformers_package as _dispatch_transformers_package,
)
from dervgen_serving._studio.security import (
    _extract_mesh_from_payload as _extract_mesh_from_payload,
)
from dervgen_serving._studio.security import (
    _invoke_isolated_worker as _invoke_isolated_worker,
)
from dervgen_serving._studio.security import (
    _reject_untrusted_worker_cmd as _reject_untrusted_worker_cmd,
)
from dervgen_serving._studio.security import (
    _resolve_safe_image_path as _resolve_safe_image_path,
)
from dervgen_serving._studio.security import (
    _resolve_safe_output_path as _resolve_safe_output_path,
)
from dervgen_serving._studio.security import (
    _select_cuda_device_and_dtype as _select_cuda_device_and_dtype,
)
from dervgen_serving._studio.security import (
    _to_pil_or_rgb as _to_pil_or_rgb,
)
from dervgen_serving._studio.security import (
    _validate_runner_output_payload as _validate_runner_output_payload,
)
from dervgen_serving._studio.security import (
    _validate_single_output_array as _validate_single_output_array,
)
from dervgen_serving._studio.security import (
    validate_finite_mesh as validate_finite_mesh,
)
from dervgen_serving.cas import compute_sha256 as compute_sha256
from dervgen_serving.cas import verify_blob_sha256 as verify_blob_sha256
from dervgen_serving.schemas import STUDIO_MODEL_PROFILES as STUDIO_MODEL_PROFILES
from dervgen_serving.schemas import ModelProfileV1 as ModelProfileV1
from dervgen_serving.schemas import decode_ndarray as decode_ndarray
from dervgen_serving.schemas import encode_ndarray as encode_ndarray

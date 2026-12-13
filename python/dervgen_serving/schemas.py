"""Typed Pydantic wire models and JSON array helpers for dervgen_serving."""

from __future__ import annotations

import base64
import math
import zlib
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field
from synapse.models.profiles import (
    ARKIT52_NAMES as ARKIT52_NAMES,
)
from synapse.models.profiles import (
    FACE_TEX_MODEL_PROFILES as FACE_TEX_MODEL_PROFILES,
)
from synapse.models.profiles import (
    MOTION_GEN_MODEL_PROFILES as MOTION_GEN_MODEL_PROFILES,
)
from synapse.models.profiles import (
    STUDIO_MODEL_PROFILES as STUDIO_MODEL_PROFILES,
)
from synapse.models.profiles import (
    WEARABLE_PART_LABELS as WEARABLE_PART_LABELS,
)
from synapse.models.profiles import (
    ModelProfileV1 as ModelProfileV1,
)

DEFAULT_MAX_DECODED_ARRAY_BYTES: int = 256 * 1024 * 1024  # 256 MiB decompression-bomb ceiling

SERVING_SERVICES: tuple[str, ...] = (
    # Core RFC 0060 / 0093 / 0094 services (12)
    "sam2",
    "human_parsing",
    "trellis",
    "wham",
    "unirig",
    "gvhmr",
    "hamer",
    "smirk",
    "multi_hmr",
    "buddi",
    "mv_adapter",
    "decloth",
    # RFC 0099 Web 3D Studio multi-model superset (8 additional services -> 9 families / 10 Studio profiles)
    "flux",
    "instantmesh",
    "triposg",
    "trellis2",
    "hunyuan3d",
    "dust3r_sam2",
    "composable_human",
    "mv_adapter_iclight",
    # SYN-RFC-0072 Facial PBR Texture Reconstruction services (6 services)
    "face_parsing",
    "face_flame_fit",
    "face_gnm_fit",
    "face_delight_iclight",
    "face_uv_inpaint",
    "face_pbr_decompose",
    # RFC 0116 / PLAN-0196 Video-to-Asset serving adapters & commercial-safe alternatives (6 services + alias)
    "wan4_open",
    "vdm_upscaler_8k",
    "diffusion_renderer",
    "gvhmr_motion",
    "delight_open",
    "open_delight",
    "wham_comm",
    # SYN-RFC-0073 / RFC 0120 Cinema Couture & Video Motion Extraction services (PLAN-0195 PR-195-06)
    "couture_synth",
    "motion_extract",
    # RFC 0124 / RFC 0128 OmniMorph & Catalog embedding services
    "face_landmark_ba",
    "clip_embed",
    "dinov2_embed",
    "arcface_r100",
    # SYN-RFC-0075 Tencent HY-Motion 1.0 Text-to-Motion services (community-restricted)
    "hy_motion_1_0",
    "hy_motion_1_0_lite",
    # RFC 0129 Split-Plane photo-guided face morph edit (Apache-2.0, zero Node/MCP)
    "face_morph_edit",
    # SYN-RFC-0083 Paralinguistic nonverbal audio synthesis (Apache-2.0, fail-closed Exit 30)
    "nonverbal_audio_synth",
    # RFC 0145 / PLAN-0240 Human, Fauna & Everyday Compositional Scene Realism (3 commercial clean-room services -> 46)
    "audio_to_viseme",
    "fauna_pose_recon",
    "compositional_scene_recon",
)


# ModelProfileV1, STUDIO_MODEL_PROFILES, ARKIT52_NAMES, and WEARABLE_PART_LABELS
# are defined in Tier-1 ``synapse.models.profiles`` and re-exported above.


class ServingRequest(BaseModel):
    """Unified request envelope consumed by ``POST /v1/{service}``."""

    service: str
    job_id: str = ""
    inputs: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    fauna_archetype: str | None = None


class ServingResponse(BaseModel):
    """Unified response envelope returned by ``POST /v1/{service}``."""

    status: Literal["ok", "error"] = "ok"
    service: str = ""
    outputs: dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""
    elapsed_seconds: float = 0.0


class ServingJobStatus(BaseModel):
    """Asynchronous job state returned by ``/v1/{service}/jobs`` and ``/v1/jobs/{job_id}``."""

    job_id: str
    service: str
    state: Literal["queued", "running", "succeeded", "failed"] = "queued"
    progress: float = 0.0
    outputs: dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""


class PostProcessRequestV1(BaseModel):
    """RFC 0100 / RFC 0101 typed post-processing request options (backward compatible when fauna_archetype=None)."""

    model_id: str = "trellis2"
    preset: str = "game_ready"
    policy: str | None = None
    target_faces: int | None = None
    texture_resolution: int = 2048
    gutter_px: int = 8
    export_formats: tuple[str, ...] = ("glb",)
    generate_lods: bool = True
    fauna_archetype: str | None = None
    body_length_m: float = 2.0
    enforce_x_symmetry: bool = True
    seal_boundary_holes: bool | None = None


class RigOutputV1(BaseModel):
    """PLAN-0141 PR-141-04b + PLAN-0142 PR-142-13 full skeleton + skinning output wire contract for UniRig."""

    schema_version: Literal["rig_output_v1"] = "rig_output_v1"
    skeleton_kind: Literal["humanoid", "general"] = "humanoid"
    num_joints: int
    joint_names: list[str]
    bone_parents: list[int]
    joint_positions: Any
    inverse_bind_matrices: Any
    bone_indices: Any
    bone_weights: Any
    exported_glb_path: str | None = None
    fauna_archetype: str | None = None
    archetype_hint: str | None = None
    rig_mode: Literal["humanoid_4pose", "general_articulated"] | None = None
    fauna_prior: dict[str, Any] | None = None


class VisualJevAdapterSpecV1(BaseModel):
    """RFC 0106 vLLM LoRA critic adapter serving metadata aligned with Foundary recipes."""

    schema_version: Literal["visual_jev_adapter_v1"] = "visual_jev_adapter_v1"
    adapter_name: str = "visual_jev"
    base_recipes: tuple[str, ...] = ("qwen2.5-vl-7b", "qwen2.5-vl-72b")
    max_lora_rank: int = 32
    max_images_per_prompt: int = 8
    sampling_preset: str = "visual_jev_logprobs"
    top_logprobs: int = 5
    max_tokens: int = 1
    temperature: float = 0.0
    calibration_profile_uri: str | None = None


class DiffusionRendererParamsV1(BaseModel):
    """PLAN-M88 PR-M88-04 4D bidirectional DiffusionRenderer / OpenDelight request params."""

    mode: Literal["inverse", "forward"] = "inverse"
    commercial_only: bool | None = None
    allow_non_commercial: bool = False
    strict_real_3d: bool | None = None
    allow_mock: bool = False


class HyMotionParamsV1(BaseModel):
    """SYN-RFC-0075 request parameters for ``/v1/hy_motion_1_0`` and ``/v1/hy_motion_1_0_lite``."""

    duration_sec: float = Field(default=4.0, ge=0.67, le=12.0)
    fps: float = Field(default=30.0, ge=30.0, le=30.0)
    seed: int = Field(default=42, ge=0)
    cfg_scale: float = Field(default=5.0, ge=1.0, le=12.0)
    num_steps: int = Field(default=50, ge=10, le=100)
    disable_prompt_engineering: bool = True
    apply_zero_slip_ik: bool = True
    return_format: Literal["o6dp", "kinematics"] = "kinematics"
    commercial_only: bool | None = None
    allow_non_commercial: bool = False
    allow_restricted_community: bool = False
    territory: str | None = None
    mau_estimate: int | None = None
    strict_real_3d: bool | None = None
    allow_mock: bool = False


VISUAL_JEV_SERVING_METADATA: VisualJevAdapterSpecV1 = VisualJevAdapterSpecV1()


def encode_ndarray(arr: np.ndarray) -> dict[str, Any]:
    """Encode a NumPy array as zlib-compressed base64 JSON envelope."""
    contiguous = np.ascontiguousarray(arr)
    compressed = zlib.compress(contiguous.tobytes(), level=3)
    return {
        "__ndarray__": True,
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "encoding": "zlib_b64",
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def decode_ndarray(
    value: Any,
    *,
    dtype: Any = None,
    max_bytes: int = DEFAULT_MAX_DECODED_ARRAY_BYTES,
) -> np.ndarray:
    """Decode either a compact ``encode_ndarray`` envelope or raw nested list.

    Enforces a streaming ``max_bytes`` decompression ceiling (default 256 MiB)
    and exact ``prod(shape) * itemsize`` byte-length validation to block zlib
    decompression bombs and malformed shape metadata.
    """
    if isinstance(value, np.ndarray):
        return value.astype(dtype, copy=False) if dtype is not None else value
    if isinstance(value, dict) and value.get("__ndarray__"):
        if max_bytes <= 0:
            raise ValueError("ERR_NDARRAY_DECOMPRESS_LIMIT: max_bytes must be positive.")
        raw_shape = value.get("shape")
        if not isinstance(raw_shape, (list, tuple)):
            raise ValueError(
                "ERR_NDARRAY_SHAPE_INVALID: 'shape' must be a list of non-negative ints."
            )
        shape = tuple(int(d) for d in raw_shape)
        if any(d < 0 for d in shape):
            raise ValueError(f"ERR_NDARRAY_SHAPE_INVALID: negative dimension in shape {shape}.")
        src_dtype = np.dtype(str(value["dtype"]))
        expected_bytes = int(math.prod(shape)) * int(src_dtype.itemsize)
        if expected_bytes > max_bytes:
            raise ValueError(
                f"ERR_NDARRAY_DECOMPRESS_LIMIT: declared array size {expected_bytes} bytes "
                f"exceeds ceiling {max_bytes} bytes."
            )
        raw_b64 = str(value["data"])
        compressed = base64.b64decode(raw_b64.encode("ascii"))
        decompressor = zlib.decompressobj()
        raw_bytes = decompressor.decompress(compressed, max_bytes + 1)
        if len(raw_bytes) > max_bytes or decompressor.unconsumed_tail:
            raise ValueError(
                f"ERR_NDARRAY_DECOMPRESS_LIMIT: decompressed payload exceeds ceiling {max_bytes} bytes."
            )
        tail = decompressor.flush()
        if len(raw_bytes) + len(tail) > max_bytes:
            raise ValueError(
                f"ERR_NDARRAY_DECOMPRESS_LIMIT: decompressed payload exceeds ceiling {max_bytes} bytes."
            )
        raw_bytes += tail
        if len(raw_bytes) != expected_bytes:
            raise ValueError(
                f"ERR_NDARRAY_SHAPE_INVALID: decompressed size {len(raw_bytes)} bytes != "
                f"expected {expected_bytes} bytes for shape={shape}, dtype={src_dtype}."
            )
        arr = np.frombuffer(raw_bytes, dtype=src_dtype).reshape(shape).copy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr
    return np.asarray(value, dtype=dtype)

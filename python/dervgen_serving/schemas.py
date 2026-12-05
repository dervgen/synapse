"""Typed Pydantic wire models and JSON array helpers for dervgen_serving."""

from __future__ import annotations

import base64
import zlib
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

SERVING_SERVICES: tuple[str, ...] = (
    # Legacy RFC 0060 / 0093 / 0094 services (12 preserved 100% backward-compatible)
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
)


class ModelProfileV1(BaseModel):
    """Structured multi-3D model capability profile (RFC 0099 DESIGN-0099-02 §1)."""

    model_id: str
    family: str
    display_name: str
    model_repo: str
    input_modalities: tuple[str, ...]
    nvme_gb: float
    min_vram_gb: float
    supports_offload: bool
    license_id: str
    commercial_allowed: bool
    base_credits: int
    outputs: tuple[str, ...]


STUDIO_MODEL_PROFILES: dict[str, ModelProfileV1] = {
    "flux": ModelProfileV1(
        model_id="flux",
        family="concept_2d",
        display_name="FLUX.1-Schnell",
        model_repo="black-forest-labs/FLUX.1-schnell",
        input_modalities=("text",),
        nvme_gb=12.0,
        min_vram_gb=10.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=2,
        outputs=("concept_images_4", "alpha_mask"),
    ),
    "instantmesh": ModelProfileV1(
        model_id="instantmesh",
        family="fast_lrm",
        display_name="InstantMesh LRM",
        model_repo="TencentARC/InstantMesh",
        input_modalities=("single_image", "multi_view"),
        nvme_gb=4.5,
        min_vram_gb=9.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=5,
        outputs=("coarse_mesh_glb", "coarse_texture"),
    ),
    "triposg": ModelProfileV1(
        model_id="triposg",
        family="sdf_dit",
        display_name="TripoSG (SDF-DiT)",
        model_repo="VAST-AI/TripoSG",
        input_modalities=("single_image", "text"),
        nvme_gb=6.8,
        min_vram_gb=12.8,
        supports_offload=True,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=8,
        outputs=("mesh_glb", "sdf_field"),
    ),
    "trellis": ModelProfileV1(
        model_id="trellis",
        family="trellis",
        display_name="TRELLIS (v1 Base)",
        model_repo="microsoft/TRELLIS-image-large",
        input_modalities=("text", "single_image"),
        nvme_gb=9.2,
        min_vram_gb=15.2,
        supports_offload=True,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=10,
        outputs=("mesh_glb", "pbr_maps"),
    ),
    "trellis2": ModelProfileV1(
        model_id="trellis2",
        family="trellis",
        display_name="TRELLIS.2 (PBR Native)",
        model_repo="microsoft/TRELLIS.2-large",
        input_modalities=("text", "single_image", "multi_view"),
        nvme_gb=14.5,
        min_vram_gb=18.0,
        supports_offload=False,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=12,
        outputs=("pbr_mesh_glb", "albedo", "normal", "roughness_metallic"),
    ),
    "hunyuan3d": ModelProfileV1(
        model_id="hunyuan3d",
        family="hunyuan3d",
        display_name="Hunyuan3D-2 (Shape+Paint)",
        model_repo="tencent/Hunyuan3D-2",
        input_modalities=("text", "single_image", "multi_view"),
        nvme_gb=16.0,
        min_vram_gb=19.5,
        supports_offload=False,
        license_id="Tencent-Hunyuan-Community",
        commercial_allowed=False,
        base_credits=15,
        outputs=("pbr_mesh_glb", "pbr_2k_4k"),
    ),
    "dust3r_sam2": ModelProfileV1(
        model_id="dust3r_sam2",
        family="video_sfm",
        display_name="DUSt3R + Metric3D + SAM2",
        model_repo="naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt",
        input_modalities=("multi_view", "video_scan"),
        nvme_gb=5.5,
        min_vram_gb=13.5,
        supports_offload=True,
        license_id="CC-BY-NC-4.0",
        commercial_allowed=False,
        base_credits=10,
        outputs=("camera_poses", "masks", "metric_mesh_glb"),
    ),
    "composable_human": ModelProfileV1(
        model_id="composable_human",
        family="digital_human",
        display_name="Composable Human (RFC 0093)",
        model_repo="dervgen/composable-human-v1",
        input_modalities=("single_image", "video_scan"),
        nvme_gb=8.5,
        min_vram_gb=17.5,
        supports_offload=False,
        license_id="Ecosystem-Hybrid",
        commercial_allowed=False,
        base_credits=20,
        outputs=("split_human_glb", "wearable_manifest", "arkit52"),
    ),
    "mv_adapter_iclight": ModelProfileV1(
        model_id="mv_adapter_iclight",
        family="pbr_retex",
        display_name="MV-Adapter + IC-Light",
        model_repo="huanngzh/mv-adapter",
        input_modalities=("retexture",),
        nvme_gb=9.0,
        min_vram_gb=13.8,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=8,
        outputs=("delit_albedo", "normal_map", "roughness_map", "metallic_map"),
    ),
    "unirig": ModelProfileV1(
        model_id="unirig",
        family="auto_rig",
        display_name="UniRig Auto-Rigging",
        model_repo="VAST-AI/UniRig",
        input_modalities=("mesh",),
        nvme_gb=4.2,
        min_vram_gb=9.8,
        supports_offload=True,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=4,
        outputs=("rigged_glb", "skeleton_joints", "skin_weights"),
    ),
}

ARKIT52_NAMES: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

# 15-class HumanApparelParser taxonomy (RFC 0093 DESIGN-0093-01 section 2.1)
WEARABLE_PART_LABELS: tuple[str, ...] = (
    "background",       # 0
    "body_skin",        # 1
    "hair_scalp",       # 2
    "hair_accessory",   # 3
    "apparel_inner",    # 4
    "apparel_mid",      # 5
    "apparel_outer",    # 6
    "hosiery",          # 7
    "footwear",         # 8
    "necklace",         # 9
    "bracelet",         # 10
    "anklet",           # 11
    "brooch",           # 12
    "earring_or_ring",  # 13
    "gloves",           # 14
)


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


def decode_ndarray(value: Any, *, dtype: Any = None) -> np.ndarray:
    """Decode either a compact ``encode_ndarray`` envelope or raw nested list."""
    if isinstance(value, np.ndarray):
        return value.astype(dtype, copy=False) if dtype is not None else value
    if isinstance(value, dict) and value.get("__ndarray__"):
        raw_b64 = str(value["data"])
        raw_bytes = zlib.decompress(base64.b64decode(raw_b64.encode("ascii")))
        arr = np.frombuffer(raw_bytes, dtype=np.dtype(str(value["dtype"]))).reshape(
            tuple(int(d) for d in value["shape"])
        ).copy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr
    return np.asarray(value, dtype=dtype)

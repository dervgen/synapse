"""Tier-1 canonical Studio 3D model profiles & shared human/wearable taxonomies.

Single source of truth consumed by both ``synapse`` (Tier 2 ``recon``, Tier 3
``training``) and the downstream ``dervgen_serving`` package, guaranteeing a
strictly one-way ``dervgen_serving -> synapse`` dependency graph with zero
cross-package circular imports or constant duplication.
"""

from __future__ import annotations

from pydantic import BaseModel

__all__ = [
    "ARKIT52_NAMES",
    "STUDIO_MODEL_PROFILES",
    "WEARABLE_PART_LABELS",
    "ModelProfileV1",
]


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

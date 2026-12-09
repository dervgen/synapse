"""Tier-1 canonical Studio 3D model profiles & shared human/wearable taxonomies.

Single source of truth consumed by both ``synapse`` (Tier 2 ``recon``, Tier 3
``training``) and the downstream ``dervgen_serving`` package, guaranteeing a
strictly one-way ``dervgen_serving -> synapse`` dependency graph with zero
cross-package circular imports or constant duplication.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel

from synapse.errors import ContractValidationError

__all__ = [
    "ARKIT52_NAMES",
    "COMMERCIAL_SAFE_ALTERNATIVE_PROFILES",
    "DOMAIN_AND_LEGACY_MODEL_PROFILES",
    "EU_27_ISO_CODES",
    "FACE_TEX_MODEL_PROFILES",
    "HY_MOTION_EXCLUDED_TERRITORIES",
    "MOTION_GEN_MODEL_PROFILES",
    "STUDIO_MODEL_PROFILES",
    "WEARABLE_PART_LABELS",
    "ModelProfileV1",
    "assert_commercial_compliance",
    "assert_restricted_community_policy",
]

# EU-27 ISO 3166-1 alpha-2 member country codes (Tencent HY-Motion 1.0 License §1(l), §5(c))
EU_27_ISO_CODES: frozenset[str] = frozenset(
    {
        "AT",
        "BE",
        "BG",
        "HR",
        "CY",
        "CZ",
        "DK",
        "EE",
        "FI",
        "FR",
        "DE",
        "GR",
        "HU",
        "IE",
        "IT",
        "LV",
        "LT",
        "LU",
        "MT",
        "NL",
        "PL",
        "PT",
        "RO",
        "SK",
        "SI",
        "ES",
        "SE",
    }
)

HY_MOTION_EXCLUDED_TERRITORIES: frozenset[str] = frozenset(
    {"EU", "EEA", "UK", "GB", "KR"} | EU_27_ISO_CODES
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
    excluded_territories: tuple[str, ...] = ()
    max_mau: int | None = None
    forbid_cross_model_training: bool = False
    requires_restricted_community_opt_in: bool = False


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
    "wan4_open": ModelProfileV1(
        model_id="wan4_open",
        family="video_gen",
        display_name="Wan 4 Open (Self-Hosted Video-to-Multiview)",
        model_repo="Wan-AI/Wan4-Open",
        input_modalities=("text", "single_image", "video"),
        nvme_gb=18.0,
        min_vram_gb=16.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=12,
        outputs=("multiview_video_frames", "camera_trajectory"),
    ),
    "diffusion_renderer": ModelProfileV1(
        model_id="diffusion_renderer",
        family="intrinsic_delight",
        display_name="DiffusionRenderer (Physical De-Lighting, Research-NC)",
        model_repo="nvidia/DiffusionRenderer",
        input_modalities=("multi_view", "video"),
        nvme_gb=11.0,
        min_vram_gb=14.0,
        supports_offload=True,
        license_id="Research-NC",
        commercial_allowed=False,
        base_credits=10,
        outputs=("albedo", "roughness", "metallic", "normal", "env_radiance"),
    ),
    "gvhmr_motion": ModelProfileV1(
        model_id="gvhmr_motion",
        family="world_mocap",
        display_name="GVHMR (World-Space Motion Estimator, Research-NC)",
        model_repo="zju3dv/GVHMR",
        input_modalities=("video",),
        nvme_gb=4.8,
        min_vram_gb=10.0,
        supports_offload=True,
        license_id="Research-NC",
        commercial_allowed=False,
        base_credits=6,
        outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
    "vdm_upscaler_8k": ModelProfileV1(
        model_id="vdm_upscaler_8k",
        family="vdm_upscale",
        display_name="VDM 8K Displacement Upscaler",
        model_repo="dervgen/vdm-upscaler-8k",
        input_modalities=("displacement_map", "normal_map"),
        nvme_gb=6.4,
        min_vram_gb=12.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=8,
        outputs=("displacement_8k_exr", "vdm_8k_exr"),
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
    "background",  # 0
    "body_skin",  # 1
    "hair_scalp",  # 2
    "hair_accessory",  # 3
    "apparel_inner",  # 4
    "apparel_mid",  # 5
    "apparel_outer",  # 6
    "hosiery",  # 7
    "footwear",  # 8
    "necklace",  # 9
    "bracelet",  # 10
    "anklet",  # 11
    "brooch",  # 12
    "earring_or_ring",  # 13
    "gloves",  # 14
)

# Facial PBR texture reconstruction model profiles (SYN-RFC-0072 §2.1 & §6.1)
FACE_TEX_MODEL_PROFILES: dict[str, ModelProfileV1] = {
    "mediapipe_face_landmarker": ModelProfileV1(
        model_id="mediapipe_face_landmarker",
        family="face_detect_landmark",
        display_name="MediaPipe Face Landmarker (478 pts + ARKit52)",
        model_repo="google/mediapipe-face-landmarker-v2",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.04,
        min_vram_gb=0.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=1,
        outputs=("landmarks_478", "arkit52_weights", "head_pose"),
    ),
    "segformer_face_parsing": ModelProfileV1(
        model_id="segformer_face_parsing",
        family="face_parsing",
        display_name="SegFormer-B2 19-Class Face Parsing",
        model_repo="jonathandinu/face-parsing",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.11,
        min_vram_gb=1.2,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=1,
        outputs=("parsing_19class", "clean_skin_mask", "occluder_mask"),
    ),
    "iclight_face_delight": ModelProfileV1(
        model_id="iclight_face_delight",
        family="face_delight",
        display_name="IC-Light / DiffusionRenderer Facial Delight",
        model_repo="lllyasviel/ic-light",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=4.2,
        min_vram_gb=8.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=4,
        outputs=("delit_albedo", "irradiance_sh"),
    ),
    "controlnet_uv_inpaint": ModelProfileV1(
        model_id="controlnet_uv_inpaint",
        family="face_uv_inpaint",
        display_name="ControlNet-UV Masked Facial Inpainter",
        model_repo="dervgen/controlnet-face-uv-inpaint-v1",
        input_modalities=("uv_map",),
        nvme_gb=5.8,
        min_vram_gb=10.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=5,
        outputs=("completed_uv_albedo",),
    ),
    "skin_pbr_commercial": ModelProfileV1(
        model_id="skin_pbr_commercial",
        family="face_pbr_decompose",
        display_name="OpenSkin PBR & Pore Micro-Normal Estimator",
        model_repo="dervgen/openskin-pbr-2k-v1",
        input_modalities=("uv_map",),
        nvme_gb=2.4,
        min_vram_gb=7.5,
        supports_offload=True,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=4,
        outputs=("micro_normal", "roughness", "specular", "displacement", "ao_cavity"),
    ),
    "gnm_v3_head": ModelProfileV1(
        model_id="gnm_v3_head",
        family="face_3dmm_fit",
        display_name="Google GNM v3.0 Parametric Head (Apache-2.0)",
        model_repo="google/gnm-v3",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.06,
        min_vram_gb=0.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=1,
        outputs=("gnm_identity_100", "gnm_expr_383", "gnm_joints_4", "gnm_udim_7"),
    ),
    "vhap_flame_fit": ModelProfileV1(
        model_id="vhap_flame_fit",
        family="face_3dmm_fit",
        display_name="VHAP Multi-Frame Photometric FLAME 2023 BA",
        model_repo="ShenhanQian/VHAP",
        input_modalities=("multi_view", "video"),
        nvme_gb=1.6,
        min_vram_gb=8.0,
        supports_offload=True,
        license_id="FLAME-NonCommercial",
        commercial_allowed=False,
        base_credits=6,
        outputs=("flame_identity", "flame_expr", "flame_pose", "camera_poses"),
    ),
    "smirk_flame_fit": ModelProfileV1(
        model_id="smirk_flame_fit",
        family="face_3dmm_fit",
        display_name="MICA + SMIRK Single-Image FLAME Regressor",
        model_repo="georgeretsi/smirk",
        input_modalities=("single_image",),
        nvme_gb=1.4,
        min_vram_gb=6.5,
        supports_offload=True,
        license_id="FLAME-NonCommercial",
        commercial_allowed=False,
        base_credits=4,
        outputs=("flame_identity", "flame_expr", "flame_pose"),
    ),
    "ffhq_uv_inpaint": ModelProfileV1(
        model_id="ffhq_uv_inpaint",
        family="face_uv_inpaint",
        display_name="FFHQ-UV / Relightify Canonical UV Completer",
        model_repo="csbhr/FFHQ-UV",
        input_modalities=("uv_map",),
        nvme_gb=3.2,
        min_vram_gb=9.0,
        supports_offload=True,
        license_id="NonCommercial-Research",
        commercial_allowed=False,
        base_credits=5,
        outputs=("completed_uv_albedo", "delit_albedo"),
    ),
    "hifi3d_pbr_skin": ModelProfileV1(
        model_id="hifi3d_pbr_skin",
        family="face_pbr_decompose",
        display_name="HiFi3D++ / ID2PBR 4K Skin Pore & Reflectance",
        model_repo="tencent-ailab/hifi3dface",
        input_modalities=("uv_map",),
        nvme_gb=4.6,
        min_vram_gb=11.5,
        supports_offload=True,
        license_id="NonCommercial-Research",
        commercial_allowed=False,
        base_credits=8,
        outputs=("albedo", "normal", "micro_normal", "roughness", "specular", "displacement"),
    ),
    "arcface_r100": ModelProfileV1(
        model_id="arcface_r100",
        family="face_identity",
        display_name="InsightFace ArcFace ResNet-100 Identity Encoder",
        model_repo="insightface/buffalo_l",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.32,
        min_vram_gb=1.5,
        supports_offload=True,
        license_id="InsightFace-NonCommercial",
        commercial_allowed=False,
        base_credits=1,
        outputs=("identity_embedding_512",),
    ),
}


# Text-to-3D Human Motion generation model profiles (SYN-RFC-0075 / HY-Motion 1.0)
MOTION_GEN_MODEL_PROFILES: dict[str, ModelProfileV1] = {
    "hy_motion_1_0": ModelProfileV1(
        model_id="hy_motion_1_0",
        family="text_to_motion",
        display_name="Tencent HY-Motion 1.0 (1.0B DiT Flow Matching)",
        model_repo="Tencent-Hunyuan/HY-Motion-1.0",
        input_modalities=("text",),
        nvme_gb=20.5,
        min_vram_gb=26.0,
        supports_offload=True,
        license_id="Tencent-HY-Motion-1.0-Community",
        commercial_allowed=False,
        base_credits=12,
        outputs=("o6dp_201d", "smpl22_kinematics", "composable_human_glb"),
        excluded_territories=tuple(sorted(HY_MOTION_EXCLUDED_TERRITORIES)),
        max_mau=1_000_000,
        forbid_cross_model_training=True,
        requires_restricted_community_opt_in=True,
    ),
    "hy_motion_1_0_lite": ModelProfileV1(
        model_id="hy_motion_1_0_lite",
        family="text_to_motion",
        display_name="Tencent HY-Motion 1.0 Lite (0.46B DiT, L4 Sequential Offload)",
        model_repo="Tencent-Hunyuan/HY-Motion-1.0",
        input_modalities=("text",),
        nvme_gb=18.5,
        min_vram_gb=20.5,
        supports_offload=True,
        license_id="Tencent-HY-Motion-1.0-Community",
        commercial_allowed=False,
        base_credits=8,
        outputs=("o6dp_201d", "smpl22_kinematics", "composable_human_glb"),
        excluded_territories=tuple(sorted(HY_MOTION_EXCLUDED_TERRITORIES)),
        max_mau=1_000_000,
        forbid_cross_model_training=True,
        requires_restricted_community_opt_in=True,
    ),
}


def assert_restricted_community_policy(
    profile: ModelProfileV1,
    *,
    commercial_only: bool = True,
    territory: str | None = None,
    mau_estimate: int | None = None,
    allow_restricted_community: bool = False,
) -> None:
    """Enforce territory, MAU, and community opt-in rules for restricted licenses (NEG-HM01).

    Raises :class:`~synapse.errors.ContractValidationError` (ExitCode 10) on any violation.
    """
    if commercial_only and not profile.commercial_allowed:
        raise ContractValidationError(
            f"Commercial-only policy blocked non-commercial model {profile.model_id!r} "
            f"(license={profile.license_id}).",
            agent_fix_hint=(
                "Use a commercial-approved model or disable commercial_only with explicit "
                "restricted-community opt-in and non-excluded territory."
            ),
            details={
                "model_id": profile.model_id,
                "license_id": profile.license_id,
                "commercial_allowed": False,
            },
        )

    if profile.requires_restricted_community_opt_in and not allow_restricted_community:
        raise ContractValidationError(
            f"Restricted community model {profile.model_id!r} ({profile.license_id}) requires "
            "explicit allow_restricted_community=True opt-in (NEG-HM01).",
            agent_fix_hint=(
                "Pass allow_restricted_community=True and an allowed ISO territory code "
                "(outside EU-27/UK/GB/KR) for compliant non-commercial/community execution."
            ),
            details={
                "model_id": profile.model_id,
                "license_id": profile.license_id,
                "commercial_allowed": profile.commercial_allowed,
            },
        )

    if profile.excluded_territories:
        excluded = {t.strip().upper() for t in profile.excluded_territories if t.strip()}
        norm_terr = (territory or "").strip().upper()
        if not norm_terr:
            raise ContractValidationError(
                f"Model {profile.model_id!r} ({profile.license_id}) requires an explicit "
                "ISO territory declaration because EU-27/UK/GB/KR are excluded (NEG-HM01).",
                agent_fix_hint=(
                    "Pass territory=<ISO-3166-1-alpha-2> (e.g. 'US', 'SG', 'JP', 'CN') "
                    "outside the excluded jurisdictions."
                ),
                details={
                    "model_id": profile.model_id,
                    "license_id": profile.license_id,
                    "commercial_allowed": profile.commercial_allowed,
                },
            )
        if norm_terr in excluded:
            raise ContractValidationError(
                f"Territory {norm_terr!r} is excluded by {profile.license_id} for model "
                f"{profile.model_id!r} (EU-27, UK/GB, KR prohibited; NEG-HM01).",
                agent_fix_hint=(
                    "Do not execute or distribute this model in excluded jurisdictions; "
                    "select an Apache-2.0/MIT alternative."
                ),
                details={
                    "model_id": profile.model_id,
                    "license_id": profile.license_id,
                    "territory": norm_terr,
                    "commercial_allowed": profile.commercial_allowed,
                },
            )

    if (
        profile.max_mau is not None
        and mau_estimate is not None
        and int(mau_estimate) > int(profile.max_mau)
    ):
        raise ContractValidationError(
            f"MAU estimate {mau_estimate} exceeds {profile.license_id} ceiling "
            f"({profile.max_mau:,}) for model {profile.model_id!r} (NEG-HM01).",
            agent_fix_hint=(
                "Obtain written commercial authorization from the licensor "
                "(hunyuan3d@tencent.com) or disable this model for >1M MAU products."
            ),
            details={
                "model_id": profile.model_id,
                "license_id": profile.license_id,
                "mau_estimate": int(mau_estimate),
                "max_mau": int(profile.max_mau),
                "commercial_allowed": profile.commercial_allowed,
            },
        )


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

# Domain recon, couture, serving alias, and legacy RFC-0060/0093/0094/0120/0124 profiles
# merged into ProviderRouter so commercial_only=True has zero blind spots across all domains.
DOMAIN_AND_LEGACY_MODEL_PROFILES: dict[str, ModelProfileV1] = {
    # Legacy RFC-0060 / 0093 / 0094 / 0120 / 0124 serving adapters
    "sam2": ModelProfileV1(
        model_id="sam2",
        family="segmentation",
        display_name="SAM 2.1 Hiera Large Segmentation",
        model_repo="facebook/sam2.1-hiera-large",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.9,
        min_vram_gb=6.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=2,
        outputs=("masks", "scores", "boxes"),
    ),
    "human_parsing": ModelProfileV1(
        model_id="human_parsing",
        family="human_parsing",
        display_name="HumanApparelParser 15-Class Segmentation",
        model_repo="dervgen/human-apparel-parser-v1",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.6,
        min_vram_gb=4.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=2,
        outputs=("part_masks", "wearable_labels"),
    ),
    "wham": ModelProfileV1(
        model_id="wham",
        family="world_mocap",
        display_name="WHAM World-Space Motion Estimator (MIT)",
        model_repo="yohanshin/WHAM",
        input_modalities=("video",),
        nvme_gb=3.2,
        min_vram_gb=8.0,
        supports_offload=True,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=5,
        outputs=("world_motion", "camera_poses"),
    ),
    "gvhmr": ModelProfileV1(
        model_id="gvhmr",
        family="world_mocap",
        display_name="GVHMR Legacy World-Space Motion Adapter (Research-NC)",
        model_repo="zju3dv/GVHMR",
        input_modalities=("video",),
        nvme_gb=4.8,
        min_vram_gb=10.0,
        supports_offload=True,
        license_id="NonCommercial-Research",
        commercial_allowed=False,
        base_credits=6,
        outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
    "hamer": ModelProfileV1(
        model_id="hamer",
        family="hand_mesh_recovery",
        display_name="HaMeR Hand Mesh Recovery (MANO-NonCommercial)",
        model_repo="geopavlakos/hamer",
        input_modalities=("single_image", "video"),
        nvme_gb=2.5,
        min_vram_gb=8.0,
        supports_offload=True,
        license_id="MANO-NonCommercial",
        commercial_allowed=False,
        base_credits=4,
        outputs=("hand_vertices", "hand_joints"),
    ),
    "smirk": ModelProfileV1(
        model_id="smirk",
        family="face_3dmm_fit",
        display_name="SMIRK Legacy FLAME Expression Regressor (FLAME-NonCommercial)",
        model_repo="georgeretsi/smirk",
        input_modalities=("single_image", "video"),
        nvme_gb=1.4,
        min_vram_gb=6.5,
        supports_offload=True,
        license_id="FLAME-NonCommercial",
        commercial_allowed=False,
        base_credits=4,
        outputs=("flame_identity", "flame_expr", "flame_pose"),
    ),
    "multi_hmr": ModelProfileV1(
        model_id="multi_hmr",
        family="multi_person_hmr",
        display_name="Multi-HMR Multi-Person Body Regressor",
        model_repo="naver/multi-hmr",
        input_modalities=("single_image", "video"),
        nvme_gb=3.0,
        min_vram_gb=10.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=5,
        outputs=("body_poses", "body_shapes"),
    ),
    "buddi": ModelProfileV1(
        model_id="buddi",
        family="social_pose_prior",
        display_name="BUDDI Two-Person Interaction Prior",
        model_repo="dervgen/buddi-prior-v1",
        input_modalities=("single_image", "video"),
        nvme_gb=1.8,
        min_vram_gb=6.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=4,
        outputs=("interaction_poses",),
    ),
    "mv_adapter": ModelProfileV1(
        model_id="mv_adapter",
        family="pbr_retex",
        display_name="MV-Adapter Multi-View Texture Generator",
        model_repo="huanngzh/mv-adapter",
        input_modalities=("retexture", "multi_view"),
        nvme_gb=7.5,
        min_vram_gb=12.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=7,
        outputs=("multiview_albedo", "uv_texture"),
    ),
    "decloth": ModelProfileV1(
        model_id="decloth",
        family="garment_separation",
        display_name="DeCloth Garment-Body Separation (NonCommercial-Research)",
        model_repo="research/decloth",
        input_modalities=("single_image", "multi_view"),
        nvme_gb=3.6,
        min_vram_gb=10.0,
        supports_offload=True,
        license_id="NonCommercial-Research",
        commercial_allowed=False,
        base_credits=6,
        outputs=("garment_mesh", "undressed_body"),
    ),
    "couture_synth": ModelProfileV1(
        model_id="couture_synth",
        family="cinema_couture",
        display_name="Cinema Couture Garment Pattern & Drape Synthesizer",
        model_repo="dervgen/couture-synth-v1",
        input_modalities=("single_image", "multi_view", "text"),
        nvme_gb=4.5,
        min_vram_gb=10.0,
        supports_offload=True,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=8,
        outputs=("garment_mesh_glb", "sewing_patterns", "pbr_fabric"),
    ),
    "motion_extract": ModelProfileV1(
        model_id="motion_extract",
        family="world_mocap",
        display_name="Video Motion Extraction Orchestrator (GVHMR Research-NC)",
        model_repo="zju3dv/GVHMR",
        input_modalities=("video",),
        nvme_gb=2.0,
        min_vram_gb=16.0,
        supports_offload=True,
        license_id="NonCommercial-Research",
        commercial_allowed=False,
        base_credits=4,
        outputs=("skeleton_kinematics", "camera_trajectory"),
    ),
    "face_landmark_ba": ModelProfileV1(
        model_id="face_landmark_ba",
        family="face_3dmm_fit",
        display_name="Commercial Multi-View Facial Landmark Bundle Adjustment",
        model_repo="dervgen/face-landmark-ba-v1",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.5,
        min_vram_gb=2.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=2,
        outputs=("landmarks_68", "camera_poses", "arkit52_weights"),
    ),
    "dinov2_embed": ModelProfileV1(
        model_id="dinov2_embed",
        family="visual_embedding",
        display_name="DINOv2 ViT-B/14 Visual Descriptor (Apache-2.0)",
        model_repo="facebook/dinov2-base",
        input_modalities=("single_image", "multi_view"),
        nvme_gb=0.35,
        min_vram_gb=2.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=1,
        outputs=("embedding_768", "patch_tokens"),
    ),
    "open_delight": ModelProfileV1(
        model_id="open_delight",
        family="intrinsic_delight",
        display_name="OpenDelight Intrinsic PBR De-Lighter Alias (Commercial-Safe)",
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
    # FaceTex serving route aliases (backed by commercial FACE_TEX_MODEL_PROFILES entries)
    "face_parsing": ModelProfileV1(
        model_id="face_parsing",
        family="face_parsing",
        display_name="Face Parsing Serving Route (SegFormer-B2)",
        model_repo="jonathandinu/face-parsing",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.11,
        min_vram_gb=1.2,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=1,
        outputs=("landmarks_2d", "parsing_mask"),
    ),
    "face_flame_fit": ModelProfileV1(
        model_id="face_flame_fit",
        family="face_detect_landmark",
        display_name="Face Landmark Fitting Serving Route (MediaPipe Apache-2.0)",
        model_repo="google/mediapipe-face-landmarker-v2",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.04,
        min_vram_gb=0.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=1,
        outputs=("identity_coeffs", "frame_fits"),
    ),
    "face_gnm_fit": ModelProfileV1(
        model_id="face_gnm_fit",
        family="face_3dmm_fit",
        display_name="Face GNM v3.0 Parametric Fitting Serving Route (Apache-2.0)",
        model_repo="google/gnm-v3",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=0.06,
        min_vram_gb=0.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=1,
        outputs=("identity_coeffs", "frame_fits"),
    ),
    "face_delight_iclight": ModelProfileV1(
        model_id="face_delight_iclight",
        family="face_delight",
        display_name="Face Delight Serving Route (IC-Light Apache-2.0)",
        model_repo="lllyasviel/ic-light",
        input_modalities=("single_image", "multi_view", "video"),
        nvme_gb=4.2,
        min_vram_gb=8.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=4,
        outputs=("delit_albedo",),
    ),
    "face_uv_inpaint": ModelProfileV1(
        model_id="face_uv_inpaint",
        family="face_uv_inpaint",
        display_name="Face UV Inpaint Serving Route (ControlNet-UV Apache-2.0)",
        model_repo="dervgen/controlnet-face-uv-inpaint-v1",
        input_modalities=("uv_map",),
        nvme_gb=5.8,
        min_vram_gb=10.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=5,
        outputs=("completed_uv_albedo",),
    ),
    "face_pbr_decompose": ModelProfileV1(
        model_id="face_pbr_decompose",
        family="face_pbr_decompose",
        display_name="Face PBR Decompose Serving Route (OpenSkin MIT)",
        model_repo="dervgen/openskin-pbr-2k-v1",
        input_modalities=("uv_map",),
        nvme_gb=2.4,
        min_vram_gb=7.5,
        supports_offload=True,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=4,
        outputs=("normal", "micro_normal", "roughness", "specular"),
    ),
    # Domain ReconBench / Hair / Apparel / Footwear / Jewelry / MeshGen profiles
    "trellis2_4b": ModelProfileV1(
        model_id="trellis2_4b",
        family="trellis",
        display_name="TRELLIS.2-4B Native PBR 3D Generator (MIT)",
        model_repo="microsoft/TRELLIS.2-4B",
        input_modalities=("text", "single_image", "multi_view"),
        nvme_gb=16.5,
        min_vram_gb=20.0,
        supports_offload=False,
        license_id="MIT",
        commercial_allowed=True,
        base_credits=14,
        outputs=("pbr_mesh_glb", "albedo", "normal", "roughness_metallic"),
    ),
    "hunyuan3d_part": ModelProfileV1(
        model_id="hunyuan3d_part",
        family="part_decomposition",
        display_name="Hunyuan3D-Part Multi-Part Refiner (Tencent-Hunyuan-Community)",
        model_repo="tencent/Hunyuan3D-Part",
        input_modalities=("single_image", "multi_view", "mesh"),
        nvme_gb=12.0,
        min_vram_gb=16.0,
        supports_offload=False,
        license_id="Tencent-Hunyuan-Community",
        commercial_allowed=False,
        base_credits=12,
        outputs=("part_meshes_glb", "part_labels"),
    ),
    "hairstep_strand_v1": ModelProfileV1(
        model_id="hairstep_strand_v1",
        family="hair_groom",
        display_name="HairStep / NeuralHaircut Strand Solver (NonCommercial-Research)",
        model_repo="research/hairstep-strand-v1",
        input_modalities=("single_image", "multi_view"),
        nvme_gb=3.5,
        min_vram_gb=10.0,
        supports_offload=True,
        license_id="NonCommercial-Research",
        commercial_allowed=False,
        base_credits=8,
        outputs=("hair_strands_abc", "orientation_map"),
    ),
    "diffusion_renderer_cosmos_7b": ModelProfileV1(
        model_id="diffusion_renderer_cosmos_7b",
        family="intrinsic_delight",
        display_name="DiffusionRenderer Cosmos-7B De-Lighter (Research-NC)",
        model_repo="nvidia/DiffusionRenderer-Cosmos-7B",
        input_modalities=("multi_view", "video"),
        nvme_gb=15.0,
        min_vram_gb=20.0,
        supports_offload=True,
        license_id="Research-NC",
        commercial_allowed=False,
        base_credits=14,
        outputs=("albedo", "roughness", "metallic", "normal", "env_radiance"),
    ),
    "meshanything_v2": ModelProfileV1(
        model_id="meshanything_v2",
        family="autoregressive_retopo",
        display_name="MeshAnything V2 Artist-Created Mesh Generator (Research-NC)",
        model_repo="buaacyw/MeshAnythingV2",
        input_modalities=("mesh", "point_cloud"),
        nvme_gb=4.0,
        min_vram_gb=12.0,
        supports_offload=True,
        license_id="Research-NC",
        commercial_allowed=False,
        base_credits=8,
        outputs=("artist_mesh_glb",),
    ),
    "classical_orientation_strand_solver": ModelProfileV1(
        model_id="classical_orientation_strand_solver",
        family="hair_groom",
        display_name="Classical Scalp-Guided Orientation Hair Strand Solver (Apache-2.0)",
        model_repo="dervgen/classical-strand-solver-v1",
        input_modalities=("single_image", "multi_view", "mesh"),
        nvme_gb=0.05,
        min_vram_gb=0.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=1,
        outputs=("hair_strands_abc",),
    ),
    "classical_geometry_part_split": ModelProfileV1(
        model_id="classical_geometry_part_split",
        family="part_decomposition",
        display_name="Classical Curvature & Connected-Component Part Splitter (Apache-2.0)",
        model_repo="dervgen/classical-part-split-v1",
        input_modalities=("mesh",),
        nvme_gb=0.02,
        min_vram_gb=0.5,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=1,
        outputs=("part_meshes_glb", "part_labels"),
    ),
    "wan2.1": ModelProfileV1(
        model_id="wan2.1",
        family="video_gen",
        display_name="Wan 2.1 (Self-Hosted Open Video Generation, Apache-2.0)",
        model_repo="Wan-AI/Wan2.1-T2V-14B",
        input_modalities=("text", "single_image", "video", "fgpp"),
        nvme_gb=28.0,
        min_vram_gb=16.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=12,
        outputs=("video_frames",),
    ),
    "vace": ModelProfileV1(
        model_id="vace",
        family="video_gen",
        display_name="Wan VACE (Self-Hosted Video Editing & Control, Apache-2.0)",
        model_repo="Wan-AI/Wan2.1-VACE-14B",
        input_modalities=("text", "single_image", "video", "fgpp"),
        nvme_gb=28.0,
        min_vram_gb=16.0,
        supports_offload=True,
        license_id="Apache-2.0",
        commercial_allowed=True,
        base_credits=12,
        outputs=("video_frames",),
    ),
}


def assert_commercial_compliance(
    model_ids: Sequence[str],
    *,
    commercial_only: bool = True,
    catalog: Mapping[str, ModelProfileV1] | None = None,
) -> None:
    """Enforce commercial license gate across studio, facial, and motion model catalogs (NEG-FT01).

    Raises :class:`~synapse.errors.ContractValidationError` (ExitCode 10) if
    ``commercial_only`` is enabled and any requested model is unknown or marked
    ``commercial_allowed=False``.
    """
    if not commercial_only:
        return

    merged: dict[str, ModelProfileV1]
    if catalog is not None:
        merged = dict(catalog)
    else:
        merged = {
            **DOMAIN_AND_LEGACY_MODEL_PROFILES,
            **FACE_TEX_MODEL_PROFILES,
            **MOTION_GEN_MODEL_PROFILES,
            **STUDIO_MODEL_PROFILES,
            **COMMERCIAL_SAFE_ALTERNATIVE_PROFILES,
        }

    violations: list[str] = []
    for mid in model_ids:
        prof = merged.get(mid)
        if prof is None:
            violations.append(f"{mid} (unknown profile)")
        elif not prof.commercial_allowed:
            violations.append(f"{mid} (license={prof.license_id})")

    if violations:
        raise ContractValidationError(
            "Commercial-only policy blocked non-commercial or unregistered model(s): "
            + ", ".join(violations),
            agent_fix_hint=(
                "Use '--recipe cpu_classical' or '--recipe gpu_commercial' with commercial-safe "
                "models, or omit '--commercial-only' for internal research evaluation."
            ),
        )

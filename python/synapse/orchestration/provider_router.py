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


CLOUD_CLOSED_PROVIDERS: dict[str, CloudProviderSpec] = {
    "gemini-4-hydrogen": CloudProviderSpec(
        provider_id="gemini-4-hydrogen",
        vendor="google",
        endpoint_env_var="DERVGEN_GEMINI_ENDPOINT",
        commercial_allowed=True,
        license_id="Google-Commercial-API",
        supports_multimodal_vision=True,
    ),
    "gemini-4-pro": CloudProviderSpec(
        provider_id="gemini-4-pro",
        vendor="google",
        endpoint_env_var="DERVGEN_GEMINI_ENDPOINT",
        commercial_allowed=True,
        license_id="Google-Commercial-API",
        supports_multimodal_vision=True,
    ),
    "deepseek-cloud": CloudProviderSpec(
        provider_id="deepseek-cloud",
        vendor="deepseek",
        endpoint_env_var="DERVGEN_DEEPSEEK_ENDPOINT",
        commercial_allowed=True,
        license_id="DeepSeek-Commercial-API",
        supports_multimodal_vision=False,
    ),
}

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
}

# Authoritative mapping from non-commercial models to commercial-safe substitutes.
# Used ONLY when ``allow_commercial_substitution=True`` under ``commercial_only=True``.
COMMERCIAL_SAFE_SUBSTITUTIONS: Mapping[str, str] = MappingProxyType(
    {
        # Studio RFC-0099 / RFC-0116 NC models
        "diffusion_renderer": "delight_open",
        "diffusion_renderer_cosmos_7b": "delight_open",
        "gvhmr_motion": "wham_comm",
        "hunyuan3d": "trellis2",
        "dust3r_sam2": "trellis2",
        "composable_human": "trellis2",
        # FaceTex SYN-RFC-0072 NC models
        "vhap_flame_fit": "gnm_v3_head",
        "smirk_flame_fit": "gnm_v3_head",
        "ffhq_uv_inpaint": "controlnet_uv_inpaint",
        "hifi3d_pbr_skin": "skin_pbr_commercial",
        "arcface_r100": "dinov2_embed",
        # Legacy RFC-0094 & Domain Recon NC models
        "gvhmr": "wham_comm",
        "motion_extract": "wham_comm",
        "smirk": "face_landmark_ba",
        "hamer": "wham_comm",
        "decloth": "human_parsing",
        "hunyuan3d_part": "classical_geometry_part_split",
        "hairstep_strand_v1": "trellis2_4b",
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
        cloud_spec = self._cloud.get(key)
        if cloud_spec is not None:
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
            )

        local_prof = self._local.get(key)
        if local_prof is not None:
            if enforce_commercial and not local_prof.commercial_allowed:
                alt_id = self._substitutions.get(key)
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
                        substituted_from=key,
                    )

                details: dict[str, object] = {
                    "model_id": key,
                    "license_id": local_prof.license_id,
                    "commercial_allowed": False,
                }
                if alt_id and alt_prof is not None and alt_prof.commercial_allowed:
                    details["commercial_alternative"] = alt_id
                    fix_hint = (
                        f"Replace non-commercial model {key!r} with commercial-safe alternative "
                        f"{alt_id!r} (or pass allow_commercial_substitution=True), or omit "
                        "--commercial-only for internal research."
                    )
                else:
                    fix_hint = (
                        f"No commercial-safe substitution is available for non-commercial model "
                        f"{key!r}; select a commercial-approved model profile or omit "
                        "--commercial-only for internal research."
                    )
                raise ContractValidationError(
                    f"Commercial-only policy blocked non-commercial model {key!r} "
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
                model_id=key,
                execution_plane="foundary_gpu",
                gpu_slots_allocated=1,
                min_vram_gb=local_prof.min_vram_gb,
                commercial_allowed=local_prof.commercial_allowed,
                license_id=local_prof.license_id,
                endpoint_hint=f"foundary://serving/{key}",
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

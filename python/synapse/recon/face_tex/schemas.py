# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Strongly-typed schemas and MaterialIR v2 mappings for FaceTexRecon-v1 (SYN-RFC-0072)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from synapse.errors import ContractValidationError
from synapse.models.profiles import FACE_TEX_MODEL_PROFILES, assert_commercial_compliance

FaceInputModality = Literal["single_image", "multi_view", "video"]
FaceTexRecipe = Literal[
    "cpu_classical",
    "cpu_gnm",
    "gpu_commercial",
    "gpu_commercial_gnm",
    "gpu_sota_research",
]
CanonicalUVSpace = Literal[
    "dervgen_head_v1",
    "gnm_v3",
    "flame_2023",
    "mpfb2_head",
    "metahuman_compat",
]
NormalConvention = Literal["opengl_plus_y", "directx_minus_y"]
WrinkleSource = Literal["video_differential", "prior", "none"]

# 19-class CelebAMask-HQ semantic face parsing taxonomy (SYN-RFC-0072 §2.1).
FACE_PARSING_LABELS: tuple[str, ...] = (
    "background",  # 0
    "skin",  # 1
    "l_brow",  # 2
    "r_brow",  # 3
    "l_eye",  # 4
    "r_eye",  # 5
    "eye_g",  # 6  (eyeglasses -> occluder)
    "l_ear",  # 7
    "r_ear",  # 8
    "ear_r",  # 9  (earring -> occluder)
    "nose",  # 10
    "mouth",  # 11 (interior mouth/teeth -> occluder for skin albedo)
    "u_lip",  # 12
    "l_lip",  # 13
    "neck",  # 14
    "neck_l",  # 15 (necklace -> occluder)
    "cloth",  # 16 (occluder)
    "hair",  # 17 (occluder)
    "hat",  # 18 (occluder)
)

SKIN_PARSING_IDS: frozenset[int] = frozenset({1, 2, 3, 7, 8, 10, 12, 13, 14})
OCCLUDER_PARSING_IDS: frozenset[int] = frozenset({0, 6, 9, 11, 15, 16, 17, 18})
EYE_PARSING_IDS: frozenset[int] = frozenset({4, 5})

# 12 canonical anatomical UV region identifiers.
FACE_UV_REGIONS: tuple[str, ...] = (
    "forehead_tzone",
    "nose_tzone",
    "left_cheek",
    "right_cheek",
    "eye_sockets",
    "upper_lip",
    "lower_lip",
    "eyebrows",
    "chin_jaw",
    "left_ear",
    "right_ear",
    "neck_scalp",
)

# Regional dynamic wrinkle maps bound to canonical ARKit52 channels.
WRINKLE_CHANNEL_ARKIT_MAP: dict[str, tuple[str, ...]] = {
    "brow_raise": ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    "brow_frown": ("browDownLeft", "browDownRight"),
    "eye_squint": ("eyeSquintLeft", "eyeSquintRight", "cheekSquintLeft", "cheekSquintRight"),
    "nasolabial_smile": ("mouthSmileLeft", "mouthSmileRight", "noseSneerLeft", "noseSneerRight"),
}

# 1:1 mapping from FacialPBRPack channel keys to aether/asset_ir/material_ir.h MaterialIR v2 slots.
MATERIAL_IR_SKIN_TEXTURE_SLOTS: dict[str, str] = {
    "albedo": "base_color_map",
    "normal": "normal_map",
    "micro_normal": "coat_normal_map",
    "roughness": "metallic_roughness_map",
    "ao_cavity": "ao_map",
    "displacement": "displacement_map",
    "thickness": "thickness_map",
    "fuzz_mask": "fuzz_mask_map",
    "wrinkle_map": "wrinkle_map",
}

MATERIAL_IR_EYE_TEXTURE_SLOTS: dict[str, str] = {
    "iris_detail": "iris_detail_map",
}


class FaceTexRecipeSpec(BaseModel):
    """Declarative execution descriptor for each facial texture reconstruction recipe lane."""

    recipe: FaceTexRecipe
    requires_serving: bool
    parser_kind: Literal["cpu", "serving"]
    default_fitter_single: str
    default_fitter_multiview: str
    pbr_kind: Literal["classical", "serving"]
    delight_model: str | None = None
    inpaint_model: str | None = None
    pbr_model: str | None = None
    required_models: tuple[str, ...] = ()


# Single source of truth for Stage 1..4 recipe dispatch & commercial license checks.
FACE_TEX_RECIPE_SPECS: dict[FaceTexRecipe, FaceTexRecipeSpec] = {
    "cpu_classical": FaceTexRecipeSpec(
        recipe="cpu_classical",
        requires_serving=False,
        parser_kind="cpu",
        default_fitter_single="landmark_pca_ba",
        default_fitter_multiview="landmark_pca_ba",
        pbr_kind="classical",
        required_models=(),
    ),
    "cpu_gnm": FaceTexRecipeSpec(
        recipe="cpu_gnm",
        requires_serving=False,
        parser_kind="cpu",
        default_fitter_single="gnm_ba",
        default_fitter_multiview="gnm_ba",
        pbr_kind="classical",
        required_models=("gnm_v3_head",),
    ),
    "gpu_commercial": FaceTexRecipeSpec(
        recipe="gpu_commercial",
        requires_serving=True,
        parser_kind="serving",
        default_fitter_single="mediapipe_ba",
        default_fitter_multiview="mediapipe_ba",
        pbr_kind="serving",
        delight_model="iclight_face_delight",
        inpaint_model="controlnet_uv_inpaint",
        pbr_model="skin_pbr_commercial",
        required_models=(
            "mediapipe_face_landmarker",
            "segformer_face_parsing",
            "iclight_face_delight",
            "controlnet_uv_inpaint",
            "skin_pbr_commercial",
        ),
    ),
    "gpu_commercial_gnm": FaceTexRecipeSpec(
        recipe="gpu_commercial_gnm",
        requires_serving=True,
        parser_kind="serving",
        default_fitter_single="face_gnm_fit",
        default_fitter_multiview="face_gnm_fit",
        pbr_kind="serving",
        delight_model="iclight_face_delight",
        inpaint_model="controlnet_uv_inpaint",
        pbr_model="skin_pbr_commercial",
        required_models=(
            "mediapipe_face_landmarker",
            "segformer_face_parsing",
            "gnm_v3_head",
            "iclight_face_delight",
            "controlnet_uv_inpaint",
            "skin_pbr_commercial",
        ),
    ),
    "gpu_sota_research": FaceTexRecipeSpec(
        recipe="gpu_sota_research",
        requires_serving=True,
        parser_kind="serving",
        default_fitter_single="mica_smirk",
        default_fitter_multiview="vhap_flame",
        pbr_kind="serving",
        delight_model="ffhq_uv_inpaint",
        inpaint_model="ffhq_uv_inpaint",
        pbr_model="hifi3d_pbr_skin",
        required_models=(
            "vhap_flame_fit",
            "smirk_flame_fit",
            "ffhq_uv_inpaint",
            "hifi3d_pbr_skin",
            "arcface_r100",
        ),
    ),
}

# Models invoked per recipe lane (derived from FACE_TEX_RECIPE_SPECS).
RECIPE_REQUIRED_MODELS: dict[FaceTexRecipe, tuple[str, ...]] = {
    recipe: spec.required_models for recipe, spec in FACE_TEX_RECIPE_SPECS.items()
}

# Skin physical reflectance and normal bounds (SYN-RFC-0072 §5.1 & NEG-FT04).
SKIN_ALBEDO_MIN_LUM: float = 0.04
SKIN_ALBEDO_MAX_LUM: float = 0.85
SKIN_ROUGHNESS_MIN: float = 0.22
SKIN_ROUGHNESS_MAX: float = 0.88
SKIN_SPECULAR_MIN: float = 0.25
SKIN_SPECULAR_MAX: float = 0.75
NORMAL_UNIT_TOLERANCE: float = 0.05


class CanonicalUVSpec(BaseModel):
    """Metadata describing a canonical facial UV layout."""

    uv_space: CanonicalUVSpace = "dervgen_head_v1"
    license_id: str = "Apache-2.0"
    commercial_allowed: bool = True
    udim_tile: int = 1001
    face_core_uv_area_ratio: float = Field(default=0.60, ge=0.1, le=1.0)
    default_resolution: int = 2048


CANONICAL_UV_SPECS: dict[CanonicalUVSpace, CanonicalUVSpec] = {
    "dervgen_head_v1": CanonicalUVSpec(
        uv_space="dervgen_head_v1",
        license_id="Apache-2.0",
        commercial_allowed=True,
        udim_tile=1001,
        face_core_uv_area_ratio=0.62,
        default_resolution=2048,
    ),
    "gnm_v3": CanonicalUVSpec(
        uv_space="gnm_v3",
        license_id="Apache-2.0",
        commercial_allowed=True,
        udim_tile=1001,
        face_core_uv_area_ratio=0.65,
        default_resolution=2048,
    ),
    "flame_2023": CanonicalUVSpec(
        uv_space="flame_2023",
        license_id="FLAME-NonCommercial",
        commercial_allowed=False,
        udim_tile=1001,
        face_core_uv_area_ratio=0.58,
        default_resolution=2048,
    ),
    "mpfb2_head": CanonicalUVSpec(
        uv_space="mpfb2_head",
        license_id="CC0-1.0",
        commercial_allowed=True,
        udim_tile=1001,
        face_core_uv_area_ratio=0.60,
        default_resolution=2048,
    ),
    "metahuman_compat": CanonicalUVSpec(
        uv_space="metahuman_compat",
        license_id="Apache-2.0",
        commercial_allowed=True,
        udim_tile=1001,
        face_core_uv_area_ratio=0.64,
        default_resolution=4096,
    ),
}


class FaceTexConfig(BaseModel):
    """Configuration for FaceTexturePipeline execution (SYN-RFC-0072 §6)."""

    modality: FaceInputModality = "single_image"
    recipe: FaceTexRecipe = "cpu_classical"
    uv_space: CanonicalUVSpace = "dervgen_head_v1"
    resolution: int = Field(default=2048, ge=64, le=4096)
    normal_convention: NormalConvention = "opengl_plus_y"
    input_color_space: str = "linear_srgb"
    commercial_only: bool = True
    extract_wrinkles: bool = True
    extract_eye: bool = True
    export_exr: bool = False
    gutter_px: int = Field(default=16, ge=0, le=64)
    max_neutral_keyframes: int = Field(default=12, ge=1, le=64)
    max_expr_keyframes: int = Field(default=8, ge=0, le=32)
    min_face_size_px: int = Field(default=64, ge=32, le=512)
    identity_min_cosine: float = Field(default=0.45, ge=-1.0, le=1.0)
    grazing_exponent: float = Field(default=2.5, ge=0.5, le=8.0)
    visible_protect_threshold: float = Field(default=0.85, ge=0.5, le=1.0)
    displacement_scale_m: float = Field(default=0.0025, ge=0.0, le=0.05)
    fitting_backend: str | None = None
    gnm_weights_path: str | None = None
    serving_url: str | None = None
    extra_models: tuple[str, ...] = ()

    @field_validator("resolution")
    @classmethod
    def _validate_power_of_two(cls, value: int) -> int:
        if value <= 0 or (value & (value - 1)) != 0:
            raise ValueError(f"resolution must be a power of two in [64, 4096], got {value}")
        return value

    @field_validator("input_color_space")
    @classmethod
    def _validate_input_color_space(cls, value: str) -> str:
        norm = str(value).strip().lower()
        if norm not in {"linear", "linear_srgb", "srgb", "acescg"}:
            raise ValueError(
                f"Unsupported input_color_space={value!r}; expected one of 'linear', 'linear_srgb', 'srgb', 'acescg'."
            )
        return norm

    def required_model_ids(self) -> tuple[str, ...]:
        """Return deduplicated model IDs required by this recipe & extra overrides."""
        ordered: list[str] = []
        for mid in (*RECIPE_REQUIRED_MODELS[self.recipe], *self.extra_models):
            if mid not in ordered:
                ordered.append(mid)
        return tuple(ordered)

    def validate_commercial_policy(self) -> None:
        """Enforce NEG-FT01 commercial license policy across models and target UV space."""
        if not self.commercial_only:
            return
        uv_spec = CANONICAL_UV_SPECS[self.uv_space]
        if not uv_spec.commercial_allowed:
            raise ContractValidationError(
                f"Commercial-only policy blocked non-commercial UV space '{self.uv_space}' "
                f"(license={uv_spec.license_id}).",
                agent_fix_hint=(
                    "Use '--uv-space dervgen_head_v1', 'gnm_v3', 'mpfb2_head', or "
                    "'metahuman_compat' for commercial builds, or omit '--commercial-only' "
                    "for research runs."
                ),
            )
        assert_commercial_compliance(
            self.required_model_ids(),
            commercial_only=True,
            catalog=FACE_TEX_MODEL_PROFILES,
        )


@dataclass
class FaceKeyframe:
    """Ingested and parsed frame selected for Neutral or Expression bank."""

    frame_index: int
    image_linear: np.ndarray  # (H, W, 3) float32 linear RGB/ACEScg
    landmarks_2d: np.ndarray  # (N_lmk, 2) float32 pixel coordinates
    parsing_mask: np.ndarray  # (H, W) uint8 in 0..18
    clean_skin_mask: np.ndarray  # (H, W) float32 in [0, 1]
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    sharpness_score: float
    visibility_score: float
    expression_magnitude: float
    bank: Literal["neutral", "expression"] = "neutral"
    arkit_weights: dict[str, float] = field(default_factory=dict)
    identity_embedding: np.ndarray | None = None  # (D,) float32 L2-normalized
    camera_matrix: np.ndarray | None = None  # Optional (3, 3) K
    extrinsics_w2c: np.ndarray | None = None  # Optional (4, 4) world-to-camera


@dataclass
class FaceFrameFit:
    """Per-keyframe 3D head fit state."""

    frame_index: int
    posed_vertices: np.ndarray  # (V, 3) float32 world-space vertices
    vertex_normals: np.ndarray  # (V, 3) float32 unit normals
    camera_k: np.ndarray  # (3, 3) float32 intrinsics
    extrinsics_w2c: np.ndarray  # (4, 4) float32 world-to-camera
    expression_coeffs: np.ndarray  # (K_exp,) float32
    sh2_coeffs: np.ndarray  # (9, 3) float32 SH2 irradiance
    reproj_err_px: float
    joint_rotations: np.ndarray | None = None  # Optional (J, 3) float32 axis-angle
    model_translation: np.ndarray | None = None  # Optional (3,) float32 root translation


@dataclass
class FaceFitState:
    """Multi-frame identity-locked 3DMM/FLAME head fitting output."""

    backend_id: str
    internal_uv_space: CanonicalUVSpace
    identity_coeffs: np.ndarray  # (K_id,) float32 shared across all frames
    faces: np.ndarray  # (F, 3) int32
    uvs: np.ndarray  # (V, 2) float32
    frame_fits: list[FaceFrameFit] = field(default_factory=list)
    mean_reproj_err_px: float = 0.0


@dataclass
class DynamicWrinkleBank:
    """Regional dynamic expression wrinkle maps bound to ARKit52 channels."""

    source: WrinkleSource
    normal_deltas: dict[str, np.ndarray] = field(default_factory=dict)  # region -> (R, R, 3) f32
    cavity_deltas: dict[str, np.ndarray] = field(default_factory=dict)  # region -> (R, R) f32
    arkit_bindings: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(WRINKLE_CHANNEL_ARKIT_MAP)
    )
    tension_weights: dict[str, float] = field(default_factory=dict)

    def combined_wrinkle_normal(self, resolution: int | None = None) -> np.ndarray:
        """Merge regional wrinkle normal deltas into a single tangent-space wrinkle_map."""
        if not self.normal_deltas:
            res = resolution or 256
            out = np.zeros((res, res, 3), dtype=np.float32)
            out[..., 2] = 1.0
            return out

        first = next(iter(self.normal_deltas.values()))
        h, w = first.shape[:2]
        accum = np.zeros((h, w, 3), dtype=np.float64)
        for region, nmap in self.normal_deltas.items():
            weight = float(self.tension_weights.get(region, 1.0))
            delta = np.asarray(nmap, dtype=np.float64)
            accum[..., 0] += weight * delta[..., 0]
            accum[..., 1] += weight * delta[..., 1]
            accum[..., 2] += weight * (delta[..., 2] - 1.0)
        accum[..., 2] += 1.0
        norms = np.linalg.norm(accum, axis=-1, keepdims=True)
        unit = accum / np.maximum(norms, 1e-6)
        return np.asarray(unit, dtype=np.float32)


@dataclass
class EyeTextureSubPack:
    """De-glinted eye iris & corneal optical sub-pack (MaterialCategory::kEye)."""

    iris_detail: np.ndarray  # (E, E, 3) float32 linear RGB
    eye_iris_depth: float = 0.24
    eye_limbus_darkening: float = 0.35
    eye_cornea_ior: float = 1.376
    glint_removed_ratio: float = 0.0


@dataclass
class FacialPBRPack:
    """Full 10+1 channel facial PBR texture pack aligned 1:1 with MaterialIR v2."""

    uv_space: CanonicalUVSpace
    resolution: int
    albedo: np.ndarray  # (R, R, 3) float32 linear ACEScg/RGB
    normal: np.ndarray  # (R, R, 3) float32 tangent-space [-1, 1]
    micro_normal: np.ndarray  # (R, R, 3) float32 pore tangent-space [-1, 1]
    roughness: np.ndarray  # (R, R) float32 in [0, 1]
    specular: np.ndarray  # (R, R) float32 in [0, 1]
    ao_cavity: np.ndarray  # (R, R) float32 in [0, 1]
    displacement: np.ndarray  # (R, R) float32 midpoint 0.5
    thickness: np.ndarray  # (R, R) float32 SSS optical thickness in [0, 1]
    fuzz_mask: np.ndarray  # (R, R) float32 peach-fuzz density in [0, 1]
    visibility_mask: np.ndarray  # (R, R) float32 baked observation confidence in [0, 1]
    wrinkle_bank: DynamicWrinkleBank = field(
        default_factory=lambda: DynamicWrinkleBank(source="none")
    )
    eye_subpack: EyeTextureSubPack | None = None
    normal_convention: NormalConvention = "opengl_plus_y"
    toksvig_variance: float = 0.045
    wrinkle_tension_weight: float = 0.25
    displacement_scale_m: float = 0.0025
    gutter_px: int = 16
    pre_completion_albedo: np.ndarray | None = None
    lip_micro_normal: np.ndarray | None = None
    lip_displacement: np.ndarray | None = None
    lip_wetness_mask: np.ndarray | None = None
    facs12_tension_weights: dict[str, float] | None = None
    oral_subpack: Any = None

    def to_material_ir_v2_dict(
        self,
        texture_paths: dict[str, str],
        *,
        material_name: str = "face_skin_reconstructed",
    ) -> dict[str, Any]:
        """Serialize into an aether/asset_ir/material_ir.h MaterialIR v2-compatible JSON dict."""

        def _tex_ref(key: str, color_space: str) -> dict[str, Any]:
            return {
                "path": texture_paths.get(key, ""),
                "uv_channel": 0,
                "texture_index": -1,
                "color_space": color_space,
            }

        eff_roughness = float(
            np.sqrt(np.clip(float(np.mean(self.roughness)) ** 2 + self.toksvig_variance, 0.04, 1.0))
        )
        skin_mat: dict[str, Any] = {
            "schema_version": 2,
            "name": material_name,
            "material_category": 1,
            "material_category_name": "Skin",
            "uv_space": self.uv_space,
            "normal_convention": self.normal_convention,
            "base_color_map": _tex_ref("albedo", "LinearACEScg"),
            "normal_map": _tex_ref("normal", "Linear"),
            "coat_normal_map": _tex_ref("micro_normal", "Linear"),
            "metallic_roughness_map": _tex_ref("roughness", "Linear"),
            "ao_map": _tex_ref("ao_cavity", "Linear"),
            "displacement_map": _tex_ref("displacement", "Linear"),
            "thickness_map": _tex_ref("thickness", "Linear"),
            "fuzz_mask_map": _tex_ref("fuzz_mask", "Linear"),
            "wrinkle_map": _tex_ref("wrinkle_map", "Linear"),
            "base_color_factor": [1.0, 1.0, 1.0, 1.0],
            "metallic_factor": 0.0,
            "roughness_factor": eff_roughness,
            "subsurface": 1.0,
            "subsurface_color": [0.95, 0.45, 0.30],
            "subsurface_radius": [0.012, 0.0045, 0.0022],
            "specular": float(np.clip(np.mean(self.specular), 0.0, 1.0)),
            "specular_ior_level": 0.5,
            "specular_dual_lobe_mix": 0.35,
            "specular_aa_strength": float(np.clip(0.25 + self.toksvig_variance * 2.0, 0.0, 1.0)),
            "coat": 0.12,
            "coat_roughness": 0.25,
            "coat_normal_scale": 1.0,
            "sheen": 0.22,
            "sheen_roughness": 0.65,
            "displacement_scale": float(self.displacement_scale_m),
            "displacement_bias": 0.5,
            "wrinkle_tension_weight": float(np.clip(self.wrinkle_tension_weight, 0.0, 1.0)),
            "medium_priority": 25,
            "udim_tile_set_index": -1,
            "extras": {
                "toksvig_variance": float(self.toksvig_variance),
                "wrinkle_source": self.wrinkle_bank.source,
                "wrinkle_arkit_bindings": {
                    k: list(v) for k, v in self.wrinkle_bank.arkit_bindings.items()
                },
                "specular_map_path": texture_paths.get("specular", ""),
                "gutter_px": int(self.gutter_px),
            },
        }
        if self.lip_micro_normal is not None:
            skin_mat["extras"]["lip_micro_normal_path"] = texture_paths.get("lip_micro_normal", "")
        if self.lip_displacement is not None:
            skin_mat["extras"]["lip_displacement_path"] = texture_paths.get("lip_displacement", "")
        if self.lip_wetness_mask is not None:
            skin_mat["extras"]["lip_wetness_mask_path"] = texture_paths.get("lip_wetness_mask", "")
        if self.facs12_tension_weights is not None:
            skin_mat["extras"]["facs12_tension_weights"] = {
                str(k): float(v) for k, v in self.facs12_tension_weights.items()
            }

        payload: dict[str, Any] = {
            "schema_version": 2,
            "skin_material": skin_mat,
        }
        if self.oral_subpack is not None and hasattr(self.oral_subpack, "to_material_ir_dict"):
            payload["oral_materials"] = self.oral_subpack.to_material_ir_dict()
        if self.eye_subpack is not None:
            payload["eye_material"] = {
                "schema_version": 2,
                "name": f"{material_name}_eye",
                "material_category": 2,
                "material_category_name": "Eye",
                "iris_detail_map": _tex_ref("iris_detail", "LinearACEScg"),
                "eye_iris_depth": float(self.eye_subpack.eye_iris_depth),
                "eye_limbus_darkening": float(self.eye_subpack.eye_limbus_darkening),
                "eye_cornea_ior": float(self.eye_subpack.eye_cornea_ior),
                "roughness_factor": 0.05,
                "metallic_factor": 0.0,
                "coat": 1.0,
                "coat_roughness": 0.02,
                "coat_ior": float(self.eye_subpack.eye_cornea_ior),
            }
        return payload


@dataclass
class FaceTexQualityReport:
    """Self-audit quality metrics produced at the end of a reconstruction run."""

    passed: bool
    albedo_phys_range_pass: float
    normal_unit_err: float
    uv_valid_coverage: float
    visible_protect_delta_e00: float
    uv_seam_discontinuity_ratio: float
    tzone_roughness_contrast: float
    violations: list[str] = field(default_factory=list)


@dataclass
class FaceTexResult:
    """End-to-end FaceTexturePipeline result."""

    config: FaceTexConfig
    pbr_pack: FacialPBRPack
    fit_state: FaceFitState
    neutral_keyframe_count: int
    expr_keyframe_count: int
    stage_timings_sec: dict[str, float] = field(default_factory=dict)
    quality_report: FaceTexQualityReport | None = None
    output_paths: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

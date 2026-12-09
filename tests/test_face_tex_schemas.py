# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for FaceTexRecon-v1 schemas, MaterialIR v2 mapping, and commercial policy (PR-FT01)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from synapse.errors import ContractValidationError, ExitCode
from synapse.models.profiles import FACE_TEX_MODEL_PROFILES, assert_commercial_compliance
from synapse.recon.face_tex.schemas import (
    CANONICAL_UV_SPECS,
    FACE_PARSING_LABELS,
    FACE_TEX_RECIPE_SPECS,
    FACE_UV_REGIONS,
    MATERIAL_IR_SKIN_TEXTURE_SLOTS,
    RECIPE_REQUIRED_MODELS,
    WRINKLE_CHANNEL_ARKIT_MAP,
    DynamicWrinkleBank,
    EyeTextureSubPack,
    FaceFrameFit,
    FaceTexConfig,
    FacialPBRPack,
)


def test_face_parsing_and_uv_region_taxonomies() -> None:
    assert len(FACE_PARSING_LABELS) == 19
    assert len(FACE_UV_REGIONS) == 12
    assert set(WRINKLE_CHANNEL_ARKIT_MAP) == {
        "brow_raise",
        "brow_frown",
        "eye_squint",
        "nasolabial_smile",
    }
    assert set(CANONICAL_UV_SPECS) == {
        "dervgen_head_v1",
        "gnm_v3",
        "flame_2023",
        "mpfb2_head",
        "metahuman_compat",
    }
    assert CANONICAL_UV_SPECS["dervgen_head_v1"].commercial_allowed is True
    assert CANONICAL_UV_SPECS["gnm_v3"].commercial_allowed is True
    assert CANONICAL_UV_SPECS["gnm_v3"].license_id == "Apache-2.0"
    assert CANONICAL_UV_SPECS["flame_2023"].commercial_allowed is False


def test_face_tex_config_power_of_two_and_commercial_gate_neg_ft01() -> None:
    cfg_ok = FaceTexConfig(recipe="gpu_commercial", uv_space="dervgen_head_v1", resolution=2048)
    cfg_ok.validate_commercial_policy()

    with pytest.raises(ValidationError):
        FaceTexConfig(resolution=1500)

    # NEG-FT01: research recipe blocked under commercial_only=True
    cfg_research = FaceTexConfig(
        recipe="gpu_sota_research",
        uv_space="dervgen_head_v1",
        commercial_only=True,
    )
    with pytest.raises(ContractValidationError) as exc_info:
        cfg_research.validate_commercial_policy()
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

    # NEG-FT01: non-commercial UV space blocked under commercial_only=True
    cfg_flame = FaceTexConfig(
        recipe="cpu_classical",
        uv_space="flame_2023",
        commercial_only=True,
    )
    with pytest.raises(ContractValidationError) as exc_flame:
        cfg_flame.validate_commercial_policy()
    assert exc_flame.value.exit_code == ExitCode.CONTRACT_ERROR

    # Allowed when commercial_only=False
    cfg_research_allowed = FaceTexConfig(
        recipe="gpu_sota_research",
        uv_space="flame_2023",
        commercial_only=False,
    )
    cfg_research_allowed.validate_commercial_policy()


def test_face_tex_model_profiles_catalog_and_compliance() -> None:
    assert len(FACE_TEX_MODEL_PROFILES) == 11
    commercial_ids = [k for k, v in FACE_TEX_MODEL_PROFILES.items() if v.commercial_allowed]
    research_ids = [k for k, v in FACE_TEX_MODEL_PROFILES.items() if not v.commercial_allowed]
    assert len(commercial_ids) == 6
    assert len(research_ids) == 5
    assert "gnm_v3_head" in commercial_ids
    assert FACE_TEX_MODEL_PROFILES["gnm_v3_head"].license_id == "Apache-2.0"

    assert_commercial_compliance(commercial_ids, commercial_only=True)
    with pytest.raises(ContractValidationError):
        assert_commercial_compliance(research_ids[:1], commercial_only=True)
    with pytest.raises(ContractValidationError):
        assert_commercial_compliance(["nonexistent_model_xyz"], commercial_only=True)


def test_face_tex_recipe_specs_and_gnm_lanes_commercial_compliance() -> None:
    assert set(FACE_TEX_RECIPE_SPECS) == {
        "cpu_classical",
        "cpu_gnm",
        "gpu_commercial",
        "gpu_commercial_gnm",
        "gpu_sota_research",
    }
    assert set(RECIPE_REQUIRED_MODELS) == set(FACE_TEX_RECIPE_SPECS)
    assert FACE_TEX_RECIPE_SPECS["cpu_gnm"].requires_serving is False
    assert FACE_TEX_RECIPE_SPECS["cpu_gnm"].parser_kind == "cpu"
    assert FACE_TEX_RECIPE_SPECS["cpu_gnm"].pbr_kind == "classical"
    assert FACE_TEX_RECIPE_SPECS["gpu_commercial_gnm"].requires_serving is True
    assert FACE_TEX_RECIPE_SPECS["gpu_commercial_gnm"].default_fitter_single == "face_gnm_fit"

    # Both GNM recipes pass strict commercial-only validation
    for recipe in ("cpu_gnm", "gpu_commercial_gnm"):
        cfg = FaceTexConfig(recipe=recipe, uv_space="gnm_v3", commercial_only=True)
        cfg.validate_commercial_policy()

    # FaceFrameFit optional kinematic fields default to None and accept arrays
    fit = FaceFrameFit(
        frame_index=0,
        posed_vertices=np.zeros((4, 3), dtype=np.float32),
        vertex_normals=np.zeros((4, 3), dtype=np.float32),
        camera_k=np.eye(3, dtype=np.float32),
        extrinsics_w2c=np.eye(4, dtype=np.float32),
        expression_coeffs=np.zeros((8,), dtype=np.float32),
        sh2_coeffs=np.zeros((9, 3), dtype=np.float32),
        reproj_err_px=0.5,
        joint_rotations=np.zeros((4, 3), dtype=np.float32),
        model_translation=np.zeros((3,), dtype=np.float32),
    )
    assert fit.joint_rotations is not None and fit.joint_rotations.shape == (4, 3)
    assert fit.model_translation is not None and fit.model_translation.shape == (3,)


def test_facial_pbr_pack_material_ir_v2_serialization() -> None:
    res = 64
    flat_n = np.zeros((res, res, 3), dtype=np.float32)
    flat_n[..., 2] = 1.0
    pack = FacialPBRPack(
        uv_space="dervgen_head_v1",
        resolution=res,
        albedo=np.full((res, res, 3), 0.45, dtype=np.float32),
        normal=flat_n.copy(),
        micro_normal=flat_n.copy(),
        roughness=np.full((res, res), 0.42, dtype=np.float32),
        specular=np.full((res, res), 0.48, dtype=np.float32),
        ao_cavity=np.ones((res, res), dtype=np.float32),
        displacement=np.full((res, res), 0.5, dtype=np.float32),
        thickness=np.full((res, res), 0.35, dtype=np.float32),
        fuzz_mask=np.full((res, res), 0.25, dtype=np.float32),
        visibility_mask=np.ones((res, res), dtype=np.float32),
        wrinkle_bank=DynamicWrinkleBank(
            source="video_differential",
            normal_deltas={"brow_raise": flat_n.copy()},
            tension_weights={"brow_raise": 0.6},
        ),
        eye_subpack=EyeTextureSubPack(
            iris_detail=np.full((32, 32, 3), 0.3, dtype=np.float32),
            glint_removed_ratio=0.92,
        ),
    )

    tex_paths = {
        k: f"textures/{k}.png" for k in [*MATERIAL_IR_SKIN_TEXTURE_SLOTS, "specular", "iris_detail"]
    }
    ir = pack.to_material_ir_v2_dict(tex_paths)

    assert ir["schema_version"] == 2
    skin = ir["skin_material"]
    assert skin["material_category"] == 1
    assert skin["material_category_name"] == "Skin"
    for pack_key, ir_slot in MATERIAL_IR_SKIN_TEXTURE_SLOTS.items():
        assert skin[ir_slot]["path"] == tex_paths[pack_key]
    assert skin["extras"]["wrinkle_source"] == "video_differential"
    assert ir["eye_material"]["material_category"] == 2
    assert ir["eye_material"]["iris_detail_map"]["path"] == tex_paths["iris_detail"]

    combined = pack.wrinkle_bank.combined_wrinkle_normal(resolution=res)
    assert combined.shape == (res, res, 3)
    assert np.allclose(np.linalg.norm(combined, axis=-1), 1.0, atol=1e-4)

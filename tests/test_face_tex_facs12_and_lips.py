# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for SYN-RFC-0082 PR-OG01: 12-zone FACS wrinkles, lip micro-detail & FacialPBRPack v2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from synapse.models.profiles import ARKIT52_NAMES
from synapse.recon.face_tex.facs12_wrinkles import (
    FACS12_SUBCHANNEL_NAMES,
    FACS12_WRINKLE_CHANNEL_ARKIT_MAP,
    FACS12_ZONE_NAMES,
    MAX_LIP_DISPLACEMENT_MM,
    extract_facs12_wrinkles,
    extract_lip_micro_detail,
)
from synapse.recon.face_tex.fitting import _default_intrinsics, _euler_yxz_to_matrix
from synapse.recon.face_tex.packager import export_facial_pbr_pack
from synapse.recon.face_tex.schemas import (
    FaceFitState,
    FaceFrameFit,
    FaceKeyframe,
    FacialPBRPack,
)
from synapse.recon.face_tex.topology import build_canonical_head_template


def test_facs12_zone_taxonomy_matches_aether_facial_tension_ir() -> None:
    expected = (
        "forehead_left",
        "forehead_right",
        "glabella",
        "crows_feet_left",
        "crows_feet_right",
        "nasolabial_left",
        "nasolabial_right",
        "upper_lip",
        "lower_lip_chin",
        "cheek_left",
        "cheek_right",
        "neck_platysma",
    )
    assert expected == FACS12_ZONE_NAMES
    assert len(FACS12_ZONE_NAMES) == 12
    arkit_set = set(ARKIT52_NAMES)
    for key in (*FACS12_ZONE_NAMES, *FACS12_SUBCHANNEL_NAMES):
        assert key in FACS12_WRINKLE_CHANNEL_ARKIT_MAP
        bound = FACS12_WRINKLE_CHANNEL_ARKIT_MAP[key]
        assert len(bound) >= 1
        assert all(ak in arkit_set for ak in bound), f"Invalid ARKit52 key in {key}: {bound}"


def test_facs12_single_image_separates_dynamic_and_static_aging_folds() -> None:
    res = 64
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    # Neutral skin with fine static creases
    creases = 0.04 * np.sin(2.0 * np.pi * yy * 16.0) * np.cos(2.0 * np.pi * xx * 10.0)
    skin_uv = np.clip(
        np.stack([0.55 + creases, 0.39 + 0.8 * creases, 0.30 + 0.7 * creases], axis=-1),
        0.04,
        0.90,
    ).astype(np.float32)

    bank_young = extract_facs12_wrinkles(skin_uv, uv_space="dervgen_head_v1", age_years=22.0)
    bank_older = extract_facs12_wrinkles(skin_uv, uv_space="dervgen_head_v1", age_years=65.0)

    assert bank_young.source == "prior"
    assert set(bank_young.dynamic_normal_deltas) == set(FACS12_ZONE_NAMES)
    assert set(bank_young.tension_weights) == set(FACS12_ZONE_NAMES)

    # Static aging fold amplitude grows monotonically with age prior
    static_young = float(np.mean(np.abs(bank_young.static_aging_normal[..., :2])))
    static_older = float(np.mean(np.abs(bank_older.static_aging_normal[..., :2])))
    assert static_older > static_young

    # Wire serialization aligns 1:1 with aether::asset_ir::FacialTensionZones
    wire = bank_older.to_aether_facial_tension_dict(name="hero_face")
    assert len(wire["weights"]) == 12
    assert wire["zone_names"] == list(FACS12_ZONE_NAMES)
    assert all(-1.0 <= w <= 1.0 for w in wire["weights"])

    # Legacy 4-channel projection remains valid and unit-length
    legacy = bank_older.to_legacy_dynamic_wrinkle_bank()
    assert set(legacy.normal_deltas) == {
        "brow_raise",
        "brow_frown",
        "eye_squint",
        "nasolabial_smile",
    }
    combined = bank_older.combined_wrinkle_normal()
    assert combined.shape == (res, res, 3)
    assert np.allclose(np.linalg.norm(combined, axis=-1), 1.0, atol=1e-4)


def test_facs12_video_differential_extracts_expression_wrinkles() -> None:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=20, lon_steps=28)
    res = 64
    h, w = 96, 96
    cam_k = _default_intrinsics(h, w).astype(np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = _euler_yxz_to_matrix(0.0, 0.0, 0.0).astype(np.float32)
    w2c[2, 3] = 0.55

    neutral_uv = np.full((res, res, 3), [0.54, 0.38, 0.29], dtype=np.float32)
    yy, _xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    expr_img = np.clip(
        np.stack(
            [
                0.54 + 0.07 * np.sin(2.0 * np.pi * yy * 18.0),
                0.38 + 0.06 * np.sin(2.0 * np.pi * yy * 18.0),
                0.29 + 0.05 * np.sin(2.0 * np.pi * yy * 18.0),
            ],
            axis=-1,
        ),
        0.05,
        0.95,
    ).astype(np.float32)
    kf = FaceKeyframe(
        frame_index=1,
        image_linear=expr_img,
        landmarks_2d=np.zeros((68, 2), dtype=np.float32),
        parsing_mask=np.ones((h, w), dtype=np.uint8),
        clean_skin_mask=np.ones((h, w), dtype=np.float32),
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        sharpness_score=0.08,
        visibility_score=0.95,
        expression_magnitude=0.85,
        bank="expression",
        arkit_weights={
            "browInnerUp": 0.9,
            "browOuterUpLeft": 0.85,
            "noseSneerLeft": 0.7,
            "mouthFrownLeft": 0.6,
            "eyeSquintLeft": 0.8,
        },
        camera_matrix=cam_k,
        extrinsics_w2c=w2c,
    )
    fit_state = FaceFitState(
        backend_id="landmark_pca_ba",
        internal_uv_space="dervgen_head_v1",
        identity_coeffs=np.zeros((8,), dtype=np.float32),
        faces=tpl.faces,
        uvs=tpl.uvs,
        frame_fits=[
            FaceFrameFit(
                frame_index=1,
                posed_vertices=tpl.vertices,
                vertex_normals=tpl.normals,
                camera_k=cam_k,
                extrinsics_w2c=w2c,
                expression_coeffs=np.zeros((8,), dtype=np.float32),
                sh2_coeffs=np.zeros((9, 3), dtype=np.float32),
                reproj_err_px=0.5,
            )
        ],
    )

    bank = extract_facs12_wrinkles(
        neutral_uv,
        uv_space="dervgen_head_v1",
        expression_keyframes=[kf],
        fit_state=fit_state,
    )
    assert bank.source == "video_differential"
    assert set(bank.dynamic_normal_deltas) == set(FACS12_ZONE_NAMES)
    assert bank.subchannel_weights["bunny_lines"] > 0.5
    assert bank.subchannel_weights["marionette"] > 0.5
    assert bank.subchannel_weights["tear_trough"] > 0.5


def test_lip_micro_detail_clamping_and_monotonic_wetness() -> None:
    res = 128
    albedo = np.full((res, res, 3), [0.58, 0.36, 0.34], dtype=np.float32)
    # Requesting an oversized displacement cap (2.5 mm) must still clamp strictly <= 0.6 mm
    lip = extract_lip_micro_detail(albedo, uv_space="dervgen_head_v1", max_displacement_mm=2.5)

    assert lip.lip_micro_normal.shape == (res, res, 3)
    assert np.allclose(np.linalg.norm(lip.lip_micro_normal, axis=-1), 1.0, atol=1e-4)
    assert float(np.max(np.abs(lip.lip_displacement))) <= (MAX_LIP_DISPLACEMENT_MM * 1e-3) + 1e-7
    assert lip.max_displacement_mm <= MAX_LIP_DISPLACEMENT_MM + 1e-6

    # Monotonic wetness gradient: dry outer vermilion (~0.15) < wet inner mucosa (~0.75)
    assert 0.10 <= lip.outer_wetness_mean <= 0.35
    assert 0.60 <= lip.inner_wetness_mean <= 0.88
    assert lip.inner_wetness_mean > lip.outer_wetness_mean + 0.35

    # Vertical column slice along lip center U=0.5 transitions monotonically toward midline
    col = lip.lip_wetness_mask[:, res // 2]
    active_rows = np.flatnonzero(col > 0.01)
    assert active_rows.size >= 4
    peak_idx = int(active_rows[int(np.argmax(col[active_rows]))])
    # Moving outward from peak_idx toward outer borders decreases wetness monotonically
    upper_half = col[active_rows[0] : peak_idx + 1]
    lower_half = col[peak_idx : active_rows[-1] + 1]
    assert np.all(np.diff(upper_half) >= -1e-4)
    assert np.all(np.diff(lower_half) <= 1e-4)


def test_neg_og07_fitzpatrick_i_to_vi_wrinkle_and_lip_fairness() -> None:
    """NEG-OG07: Weber-normalized 12-zone wrinkles stay fair across Fitzpatrick I-VI skin tones."""
    res = 64
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    rel_crease = 0.08 * np.sin(2.0 * np.pi * yy * 14.0) * np.cos(2.0 * np.pi * xx * 10.0)

    fitzpatrick_albedos = [
        (0.76, 0.60, 0.52),  # Type I
        (0.66, 0.50, 0.41),  # Type II
        (0.55, 0.39, 0.30),  # Type III
        (0.42, 0.28, 0.20),  # Type IV
        (0.28, 0.17, 0.12),  # Type V
        (0.14, 0.08, 0.06),  # Type VI
    ]
    mean_tensions: list[float] = []
    lip_wet_gaps: list[float] = []
    for rgb in fitzpatrick_albedos:
        base = np.array(rgb, dtype=np.float64)[None, None, :]
        skin_uv = np.clip(base * (1.0 + rel_crease[..., None]), 0.04, 0.85).astype(np.float32)
        bank = extract_facs12_wrinkles(skin_uv, uv_space="dervgen_head_v1", age_years=40.0)
        mean_tensions.append(float(np.mean(list(bank.tension_weights.values()))))
        lip = extract_lip_micro_detail(skin_uv, uv_space="dervgen_head_v1")
        lip_wet_gaps.append(lip.inner_wetness_mean - lip.outer_wetness_mean)

    # Spread across all 6 Fitzpatrick phototypes stays tightly bounded
    assert (max(mean_tensions) - min(mean_tensions)) < 0.05
    assert (max(lip_wet_gaps) - min(lip_wet_gaps)) < 0.02


def test_facial_pbr_pack_v2_optional_fields_export(tmp_path: Path) -> None:
    res = 64
    flat_n = np.zeros((res, res, 3), dtype=np.float32)
    flat_n[..., 2] = 1.0
    alb = np.full((res, res, 3), [0.52, 0.37, 0.29], dtype=np.float32)
    bank = extract_facs12_wrinkles(alb, uv_space="dervgen_head_v1")
    lip = extract_lip_micro_detail(alb, uv_space="dervgen_head_v1")

    pack = FacialPBRPack(
        uv_space="dervgen_head_v1",
        resolution=res,
        albedo=alb,
        normal=flat_n.copy(),
        micro_normal=flat_n.copy(),
        roughness=np.full((res, res), 0.45, dtype=np.float32),
        specular=np.full((res, res), 0.45, dtype=np.float32),
        ao_cavity=np.ones((res, res), dtype=np.float32),
        displacement=np.full((res, res), 0.5, dtype=np.float32),
        thickness=np.full((res, res), 0.35, dtype=np.float32),
        fuzz_mask=np.full((res, res), 0.2, dtype=np.float32),
        visibility_mask=np.ones((res, res), dtype=np.float32),
        lip_micro_normal=lip.lip_micro_normal,
        lip_displacement=lip.lip_displacement,
        lip_wetness_mask=lip.lip_wetness_mask,
        facs12_tension_weights=bank.tension_weights,
    )

    out_paths = export_facial_pbr_pack(pack, tmp_path / "pack_out")
    assert Path(out_paths["lip_micro_normal"]).is_file()
    assert Path(out_paths["lip_displacement"]).is_file()
    assert Path(out_paths["lip_wetness_mask"]).is_file()

    mat_ir = json.loads(Path(out_paths["material_ir_v2"]).read_text(encoding="utf-8"))
    extras = mat_ir["skin_material"]["extras"]
    assert len(extras["facs12_tension_weights"]) == 12
    assert extras["lip_wetness_mask_path"].endswith("face_lip_wetness_mask.png")

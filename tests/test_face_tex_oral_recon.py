# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for SYN-RFC-0082 PR-OG03: Open-mouth oral recon, GNM teeth unfreeze & split materials."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.errors import ExitCode, QualityGateError
from synapse.recon._human_materials import (
    build_gnm_oral_split_materials,
    build_gnm_udim_material_descriptors,
)
from synapse.recon.face_tex.fitting import GnmNumpyBaFitter, _default_intrinsics
from synapse.recon.face_tex.gnm_model import GnmHeadModel
from synapse.recon.face_tex.oral_recon import (
    detect_open_mouth_frame,
    reconstruct_oral_cavity,
    verify_oral_subpack,
    verify_oral_zero_bleed,
)
from synapse.recon.face_tex.schemas import FaceKeyframe, FaceTexConfig


def _make_synthetic_gnm_with_oral_modes(
    tmp_path: Path,
    *,
    inject_brow_bleed_m: float = 0.0,
) -> tuple[GnmHeadModel, Path]:
    """Synthetic GNM model with isolated skin, brow/eye, upper/lower teeth, tongue & 20 teeth_* modes."""
    # 0..3: brow/eye/skin, 4..7: teeth_and_gums, 8..10: tongue
    verts = np.array(
        [
            [-0.04, 0.30, 0.10],  # 0: left brow/eye
            [0.04, 0.30, 0.10],  # 1: right brow/eye
            [-0.03, 0.22, 0.11],  # 2: skin lip left
            [0.03, 0.22, 0.11],  # 3: skin lip right
            [-0.02, 0.23, 0.095],  # 4: upper tooth left
            [0.02, 0.23, 0.095],  # 5: upper tooth right
            [-0.02, 0.21, 0.092],  # 6: lower tooth left
            [0.02, 0.21, 0.092],  # 7: lower tooth right
            [-0.01, 0.22, 0.080],  # 8: tongue left
            [0.01, 0.22, 0.080],  # 9: tongue right
            [0.00, 0.22, 0.090],  # 10: tongue tip
        ],
        dtype=np.float32,
    )
    joints = np.array(
        [[0.0, 0.14, 0.0], [0.0, 0.21, 0.02], [0.03, 0.30, 0.09], [-0.03, 0.30, 0.09]],
        dtype=np.float32,
    )
    # 4 head_* identity modes + 20 teeth_* identity modes (strictly isolated unless bleed injected)
    n_head = 4
    n_teeth = 20
    n_id = n_head + n_teeth
    id_basis = np.zeros((n_id, 11, 3), dtype=np.float32)
    for k in range(n_head):
        id_basis[k, 0:4, k % 3] = 0.008
    for k in range(n_teeth):
        # Strictly act on teeth vertices 4..7
        id_basis[n_head + k, 4:8, k % 3] = 0.006 / (1.0 + 0.1 * k)
    if inject_brow_bleed_m > 0.0:
        # Fault injection for NEG-OG01: bleed teeth_000 onto brow/eye vertex 0
        id_basis[n_head, 0, 1] = float(inject_brow_bleed_m)

    expr_basis = np.zeros((3, 11, 3), dtype=np.float32)
    expr_basis[0, 0, 1] = 0.008
    expr_basis[1, [2, 3], 1] = -0.008
    expr_basis[2, 8:11, 2] = 0.012

    skin_w = np.zeros((4, 11), dtype=np.float32)
    skin_w[1, :] = 1.0
    tris = np.array(
        [
            [0, 2, 1],
            [1, 2, 3],
            [4, 6, 5],
            [5, 6, 7],
            [8, 9, 10],
        ],
        dtype=np.int32,
    )
    tri_uvs = np.array(
        [
            [[0.2, 0.8], [0.3, 0.4], [0.8, 0.8]],
            [[0.8, 0.8], [0.3, 0.4], [0.7, 0.4]],
            [[0.2, 0.6], [0.2, 0.3], [0.8, 0.6]],
            [[0.8, 0.6], [0.2, 0.3], [0.8, 0.3]],
            [[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]],
        ],
        dtype=np.float32,
    )
    vg = np.array(
        [
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],  # skin
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # left_orbital_region
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # right_orbital_region
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # left_brow_region
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # right_brow_region
            [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0],  # upper_teeth_and_gums
            [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # lower_teeth_and_gums
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],  # tongue
        ],
        dtype=np.float32,
    )
    id_names = [f"head_{i:03d}" for i in range(n_head)] + [f"teeth_{i:03d}" for i in range(n_teeth)]
    npz_path = tmp_path / f"synth_oral_{int(inject_brow_bleed_m * 1e6)}.npz"
    np.savez(
        npz_path,
        version=np.array("3.0"),
        variant=np.array("head"),
        template_vertex_positions=verts,
        template_joint_positions=joints,
        vertex_identity_basis=id_basis,
        joint_identity_basis=np.zeros((n_id, 4, 3), dtype=np.float32),
        expression_basis=expr_basis,
        identity_names=np.array(id_names),
        joint_names=np.array(["neck", "head", "left_eye", "right_eye"]),
        expression_names=np.array(["left_eye_region_000", "lower_face_region_000", "tongue_000"]),
        joint_parent_indices=np.array([-1, 0, 1, 1], dtype=np.int32),
        skinning_weights=skin_w,
        triangles=tris,
        triangle_uvs=tri_uvs,
        vertex_groups=vg,
        vertex_group_names=np.array(
            [
                "skin",
                "left_orbital_region",
                "right_orbital_region",
                "left_brow_region",
                "right_brow_region",
                "upper_teeth_and_gums",
                "lower_teeth_and_gums",
                "tongue",
            ]
        ),
    )
    return GnmHeadModel.from_npz(npz_path, verify_sha256=False), npz_path


def _make_mouth_keyframe(
    *,
    open_mouth: bool,
    skin_rgb: tuple[float, float, float] = (0.55, 0.39, 0.30),
    frame_index: int = 0,
) -> FaceKeyframe:
    h, w = 128, 128
    img = np.full((h, w, 3), skin_rgb, dtype=np.float32)
    pm = np.ones((h, w), dtype=np.uint8)
    lmk = np.full((68, 2), [64.0, 64.0], dtype=np.float32)

    if open_mouth:
        # Open mouth ROI: 20 px height (>= 12 px) with bright teeth, pink gums & tongue
        y0, y1, x0, x1 = 76, 96, 44, 84
        pm[y0:y1, x0:x1] = 11  # mouth interior
        img[y0 : y0 + 5, x0:x1] = [0.64, 0.30, 0.32]  # upper gum mucosa
        img[y0 + 5 : y0 + 13, x0 + 2 : x1 - 2] = [0.89, 0.86, 0.80]  # bright tooth enamel
        img[y0 + 13 : y1, x0 + 4 : x1 - 4] = [0.60, 0.25, 0.28]  # tongue interior
        # Inner lip landmarks 60..67 spanning 20 px vertically
        lmk[60:64] = [[44, 86], [56, 76], [64, 76], [72, 76]]
        lmk[64:68] = [[84, 86], [72, 96], [64, 96], [56, 96]]
    else:
        # Closed lips: 3 px inner height
        lmk[60:64] = [[44, 85], [56, 84], [64, 84], [72, 84]]
        lmk[64:68] = [[84, 85], [72, 87], [64, 87], [56, 87]]

    cam_k = _default_intrinsics(h, w).astype(np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[2, 3] = 0.58
    return FaceKeyframe(
        frame_index=frame_index,
        image_linear=img,
        landmarks_2d=lmk,
        parsing_mask=pm,
        clean_skin_mask=(pm == 1).astype(np.float32),
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        sharpness_score=0.08,
        visibility_score=0.95,
        expression_magnitude=0.7 if open_mouth else 0.05,
        camera_matrix=cam_k,
        extrinsics_w2c=w2c,
    )


def test_open_mouth_detection_and_closed_mouth_skip(tmp_path: Path) -> None:
    model, _ = _make_synthetic_gnm_with_oral_modes(tmp_path)
    kf_closed = _make_mouth_keyframe(open_mouth=False)
    kf_open = _make_mouth_keyframe(open_mouth=True)

    obs_closed = detect_open_mouth_frame(kf_closed)
    assert obs_closed.is_open_mouth is False
    assert obs_closed.inner_lip_height_px < 12.0

    obs_open = detect_open_mouth_frame(kf_open)
    assert obs_open.is_open_mouth is True
    assert obs_open.inner_lip_height_px >= 12.0
    assert obs_open.tooth_visibility_confidence >= 0.65

    # Closed mouth keeps teeth_identity_coeffs strictly frozen (all zeros)
    pack_closed = reconstruct_oral_cavity([kf_closed], gnm_model=model, resolution=64)
    assert pack_closed.oral_unfrozen is False
    assert np.all(pack_closed.teeth_identity_coeffs == 0.0)
    assert pack_closed.tooth_enamel_luminance > pack_closed.gum_mucosa_luminance + 0.05


def test_open_mouth_oral_recon_unfreeze_and_split_materials(tmp_path: Path) -> None:
    model, npz_path = _make_synthetic_gnm_with_oral_modes(tmp_path)
    kf_open = _make_mouth_keyframe(open_mouth=True)

    # 1. GnmNumpyBaFitter conditional unfreeze: ONLY top-16 teeth_* modes may move, head/expr locked
    cfg = FaceTexConfig(
        modality="single_image",
        recipe="cpu_gnm",
        uv_space="gnm_v3",
        gnm_weights_path=str(npz_path),
    )
    fitter_oral = GnmNumpyBaFitter(
        gnm_weights_path=npz_path,
        verify_sha256=False,
        allow_oral_unfreeze=True,
        oral_unfreeze_max_modes=16,
        lambda_teeth=12.0,
    )
    state_oral = fitter_oral.fit([kf_open], cfg)
    # Head modes [0:4] strictly locked to 0.0; teeth modes beyond top-16 [20:24] strictly locked to 0.0
    assert np.all(state_oral.identity_coeffs[:4] == 0.0)
    assert np.all(state_oral.identity_coeffs[20:] == 0.0)
    assert all(np.all(ff.expression_coeffs == 0.0) for ff in state_oral.frame_fits)

    # 2. Full oral cavity reconstruction (UDIM 1006 enamel/gum split + UDIM 1007 tongue papillae)
    oral = reconstruct_oral_cavity([kf_open], gnm_model=model, resolution=64)
    assert oral.oral_unfrozen is True
    assert oral.non_oral_max_disp_m < 1e-5  # NEG-OG01
    assert oral.tooth_enamel_ior == pytest.approx(1.62)
    assert oral.tooth_enamel_coat == pytest.approx(0.85)
    assert oral.gum_mucosa_subsurface == pytest.approx(0.78)
    assert oral.tooth_enamel_luminance > oral.gum_mucosa_luminance + 0.05  # NEG-OG02

    # Tongue roughness: rough dorsal papillae (0.38..0.52) > smooth wet margin (~0.22)
    dorsal_r = float(oral.udim_1007_tongue_roughness[32, 32])
    margin_r = float(oral.udim_1007_tongue_roughness[2, 2])
    assert 0.38 <= dorsal_r <= 0.54
    assert margin_r <= 0.25
    assert dorsal_r > margin_r + 0.15

    # 3. _human_materials dual-split builder preserves legacy 7-material builder AND adds 8-mat split
    mats_legacy = build_gnm_udim_material_descriptors()
    assert len(mats_legacy) == 7
    mats_split = build_gnm_oral_split_materials(oral_subpack=oral)
    assert len(mats_split) == 8
    names = [m["name"] for m in mats_split]
    assert "gnm_udim_1006_teeth_enamel" in names
    assert "gnm_udim_1006_gum_mucosa" in names
    assert "gnm_udim_1007_tongue" in names
    enamel_m = next(m for m in mats_split if m["name"] == "gnm_udim_1006_teeth_enamel")
    gum_m = next(m for m in mats_split if m["name"] == "gnm_udim_1006_gum_mucosa")
    assert enamel_m["ior"] == pytest.approx(1.62)
    assert enamel_m["coat"] == pytest.approx(0.85)
    assert gum_m["subsurface"] == pytest.approx(0.78)


def test_neg_og01_og02_and_flat_tongue_fault_injection(tmp_path: Path) -> None:
    # 1. NEG-OG01 fault injection: bleeding non-oral displacement >= 1e-5 m MUST raise ExitCode 40
    base_v = np.zeros((6, 3), dtype=np.float32)
    deformed_v = base_v.copy()
    deformed_v[0, 1] = 5e-4  # 0.5 mm bleed onto brow vertex
    non_oral = np.array([True, True, False, False, False, False])
    with pytest.raises(QualityGateError) as exc_og01:
        verify_oral_zero_bleed(base_v, deformed_v, non_oral)
    assert exc_og01.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # Also test end-to-end bleed injection via faulty GNM teeth basis
    bleed_model, _ = _make_synthetic_gnm_with_oral_modes(tmp_path, inject_brow_bleed_m=0.02)
    kf_open = _make_mouth_keyframe(open_mouth=True)
    # Shift the open mouth parsing mask & image pixels right by 28 px so theta_t must move
    kf_open.parsing_mask = np.roll(kf_open.parsing_mask, shift=28, axis=1)
    kf_open.image_linear = np.roll(kf_open.image_linear, shift=28, axis=1)
    kf_open.landmarks_2d[60:68, 0] += 28.0
    with pytest.raises(QualityGateError) as exc_bleed:
        reconstruct_oral_cavity([kf_open], gnm_model=bleed_model, resolution=64)
    assert exc_bleed.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # 2. NEG-OG02 fault injection: tooth darker than gums MUST raise ExitCode 40
    valid_pack = reconstruct_oral_cavity([_make_mouth_keyframe(open_mouth=True)], resolution=64)
    valid_pack.udim_1006_tooth_enamel_albedo[:] = 0.20
    valid_pack.udim_1006_gum_mucosa_albedo[:] = 0.70
    with pytest.raises(QualityGateError) as exc_og02:
        verify_oral_subpack(valid_pack)
    assert exc_og02.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # 3. Degenerate flat plastic-ball tongue MUST raise ExitCode 40
    plastic_pack = reconstruct_oral_cavity([_make_mouth_keyframe(open_mouth=True)], resolution=64)
    plastic_pack.udim_1007_tongue_albedo[:] = [0.65, 0.30, 0.32]
    plastic_pack.udim_1007_tongue_roughness[:] = 0.22
    plastic_pack.udim_1007_tongue_normal[:] = [0.0, 0.0, 1.0]
    with pytest.raises(QualityGateError) as exc_tongue:
        verify_oral_subpack(plastic_pack)
    assert exc_tongue.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_neg_og07_open_mouth_detection_fair_across_fitzpatrick_tones() -> None:
    """NEG-OG07: Open-mouth detection works equally well across Fitzpatrick I-VI skin tones."""
    skin_tones = [
        (0.76, 0.60, 0.52),
        (0.55, 0.39, 0.30),
        (0.32, 0.19, 0.13),
        (0.14, 0.08, 0.06),
    ]
    confs = [
        detect_open_mouth_frame(
            _make_mouth_keyframe(open_mouth=True, skin_rgb=rgb)
        ).tooth_visibility_confidence
        for rgb in skin_tones
    ]
    assert all(c >= 0.65 for c in confs)
    assert (max(confs) - min(confs)) < 0.05

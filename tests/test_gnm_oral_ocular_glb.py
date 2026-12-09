# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & real-weight tests for 7-UDIM GNM oral/ocular GLB export & GnmExpressionBridge (PR-GNM06)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import AssetNotFoundError
from synapse.models.profiles import ARKIT52_NAMES
from synapse.recon.composable_human import (
    build_gnm_udim_material_descriptors,
    export_gnm_head_glb,
    inspect_glb_summary,
)
from synapse.recon.face_tex.gnm_model import (
    GnmHeadModel,
    load_gnm_head_model,
    resolve_gnm_weights_path,
)
from synapse.recon.face_tex.gnm_rig_bridge import GnmExpressionBridge
from synapse.recon.face_tex.schemas import FacialPBRPack
from synapse.recon.viseme_performance import (
    STANDARD_VISEMES,
    VisemeTrackConfig,
    WordTiming,
    build_wgp21_performance_track,
    project_performance_track_to_gnm_expressions,
)


def test_build_gnm_udim_material_descriptors_all_7_tiles() -> None:
    mats = build_gnm_udim_material_descriptors()
    assert len(mats) == 7
    tiles = [m["udim_tile"] for m in mats]
    assert tiles == [1001, 1002, 1003, 1004, 1005, 1006, 1007]
    # Strictly reuses existing Layer-0 MaterialCategory enum values (0=GenericDielectric, 1=Skin, 2=Eye)
    assert all(m["material_category"] in (0, 1, 2) for m in mats)
    assert mats[2]["alpha_mode"] == "BLEND"  # left eye cornea
    assert mats[4]["alpha_mode"] == "BLEND"  # right eye cornea


def _make_synthetic_gnm_for_glb(tmp_path: Path) -> GnmHeadModel:
    """Minimal synthetic GNM model with skin + tongue groups & isolated blocks."""
    verts = np.array(
        [
            [-0.04, 0.30, 0.10],  # 0: left eye/brow
            [0.04, 0.30, 0.10],  # 1: right eye/brow
            [-0.03, 0.22, 0.11],  # 2: lip left
            [0.03, 0.22, 0.11],  # 3: lip right
            [-0.01, 0.23, 0.08],  # 4: tongue base
            [0.01, 0.23, 0.08],  # 5: tongue mid
            [0.00, 0.23, 0.10],  # 6: tongue tip
        ],
        dtype=np.float32,
    )
    joints = np.array(
        [[0.0, 0.14, 0.0], [0.0, 0.21, 0.02], [0.03, 0.30, 0.09], [-0.03, 0.30, 0.09]],
        dtype=np.float32,
    )
    expr_basis = np.zeros((5, 7, 3), dtype=np.float32)
    expr_basis[0, 0, 1] = 0.01  # left_eye_region_000
    expr_basis[1, 1, 1] = 0.01  # right_eye_region_000
    expr_basis[2, [2, 3], 1] = -0.01  # lower_face_region_000
    expr_basis[3, [4, 5, 6], 2] = 0.015  # tongue_000 (+Z protrude)
    expr_basis[4, [4, 5, 6], 1] = 0.012  # tongue_001 (+Y elevate)

    skin_w = np.zeros((4, 7), dtype=np.float32)
    skin_w[1, :] = 1.0
    tris = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6]], dtype=np.int32)
    tri_uvs = np.array(
        [
            [[0.2, 0.8], [0.3, 0.4], [0.8, 0.8]],
            [[0.8, 0.8], [0.3, 0.4], [0.7, 0.4]],
            [[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]],
        ],
        dtype=np.float32,
    )
    vg = np.array(
        [
            [1, 1, 1, 1, 0, 0, 0],  # skin
            [0, 0, 0, 0, 1, 1, 1],  # tongue
            [1, 0, 0, 0, 0, 0, 0],  # left_orbital_region
            [0, 1, 0, 0, 0, 0, 0],  # right_orbital_region
            [0, 0, 1, 1, 0, 0, 0],  # upper_lip_region
        ],
        dtype=np.float32,
    )
    npz_path = tmp_path / "synth_gnm.npz"
    np.savez(
        npz_path,
        version=np.array("3.0"),
        variant=np.array("head"),
        template_vertex_positions=verts,
        template_joint_positions=joints,
        vertex_identity_basis=np.zeros((2, 7, 3), dtype=np.float32),
        joint_identity_basis=np.zeros((2, 4, 3), dtype=np.float32),
        expression_basis=expr_basis,
        identity_names=np.array(["head_000", "head_001"]),
        joint_names=np.array(["neck", "head", "left_eye", "right_eye"]),
        expression_names=np.array(
            [
                "left_eye_region_000",
                "right_eye_region_000",
                "lower_face_region_000",
                "tongue_000",
                "tongue_001",
            ]
        ),
        joint_parent_indices=np.array([-1, 0, 1, 1], dtype=np.int32),
        skinning_weights=skin_w,
        triangles=tris,
        triangle_uvs=tri_uvs,
        vertex_groups=vg,
        vertex_group_names=np.array(
            ["skin", "tongue", "left_orbital_region", "right_orbital_region", "upper_lip_region"]
        ),
    )
    return GnmHeadModel.from_npz(npz_path, verify_sha256=False)


def test_synthetic_gnm_bridge_and_glb_export(tmp_path: Path) -> None:
    model = _make_synthetic_gnm_for_glb(tmp_path)
    bridge = GnmExpressionBridge.from_model(model)
    assert bridge.viseme15_to_gnm_expr.shape == (15, 5)
    assert bridge.arkit52_to_gnm_expr.shape == (52, 5)
    assert bridge.gnm_expr_to_arkit52.shape == (5, 52)

    # Export GLB with ARKit52 morph targets + skin texture embedding
    res = 32
    flat_n = np.zeros((res, res, 3), dtype=np.float32)
    flat_n[..., 2] = 1.0
    pack = FacialPBRPack(
        uv_space="gnm_v3",
        resolution=res,
        albedo=np.full((res, res, 3), 0.5, dtype=np.float32),
        normal=flat_n,
        micro_normal=flat_n.copy(),
        roughness=np.full((res, res), 0.45, dtype=np.float32),
        specular=np.full((res, res), 0.45, dtype=np.float32),
        ao_cavity=np.ones((res, res), dtype=np.float32),
        displacement=np.full((res, res), 0.5, dtype=np.float32),
        thickness=np.full((res, res), 0.35, dtype=np.float32),
        fuzz_mask=np.zeros((res, res), dtype=np.float32),
        visibility_mask=np.ones((res, res), dtype=np.float32),
    )
    glb_out = tmp_path / "synth_gnm_head.glb"
    meta = export_gnm_head_glb(
        model,
        glb_out,
        pbr_pack=pack,
        include_arkit52_morphs=True,
        embed_skin_textures=True,
    )
    assert glb_out.is_file()
    assert meta["primitive_count"] == 2
    assert meta["embedded_skin_texture"] is True
    summary = inspect_glb_summary(glb_out)
    assert summary["submesh_count"] == 2
    assert summary["skin_count"] == 1
    assert summary["has_u16_joints"] is True
    assert summary["morph_target_count"] == 52
    assert summary["morph_target_counts_match_primitives"] is True
    assert summary["morph_target_names"] == list(ARKIT52_NAMES)


def _try_resolve_real_gnm() -> Path | None:
    try:
        return resolve_gnm_weights_path(verify_sha256=True)
    except AssetNotFoundError:
        return None


@pytest.mark.external_data
def test_real_gnm_7_udim_glb_and_neg_ft10h_tongue_isolation(tmp_path: Path) -> None:
    """Real gnm_head.npz 7-UDIM GLB (35,324 tris, 52 morphs) + NEG-FT10h zero eye/brow bleed."""
    real_path = _try_resolve_real_gnm()
    if real_path is None:
        pytest.skip("Official gnm_head.npz not present in local CAS cache")

    model = load_gnm_head_model(real_path, verify_sha256=True)
    bridge = GnmExpressionBridge.from_model(model)
    assert bridge.viseme15_to_gnm_expr.shape == (15, 383)
    assert bridge.arkit52_to_gnm_expr.shape == (52, 383)
    assert bridge.gnm_expr_to_arkit52.shape == (383, 52)

    # NEG-FT10h: tongue visemes (TH, DD, RR, nn) and ARKit tongueOut move tongue >= 2mm
    # and cause strictly < 1e-5 m bleed on eye/brow/forehead vertices!
    base_v = model.forward(apply_cranial_offset=True)
    tongue_mask = model.vertex_group_mask("tongue")
    upper_face_mask = model.vertex_group_mask(
        "left_orbital_region",
        "right_orbital_region",
        "left_brow_region",
        "right_brow_region",
        "forehead_region",
    )

    for tok in ("TH", "DD", "RR", "nn"):
        vis_w = np.zeros(len(STANDARD_VISEMES), dtype=np.float32)
        vis_w[STANDARD_VISEMES.index(tok)] = 1.0
        expr = bridge.visemes_to_expression(vis_w)
        # Eye & pupil blocks must be identically 0.0
        assert np.all(expr[bridge.block_indices["left_eye"]] == 0.0)
        assert np.all(expr[bridge.block_indices["right_eye"]] == 0.0)
        assert np.all(expr[bridge.block_indices["pupils"]] == 0.0)
        posed_v = model.forward(expression=expr, apply_cranial_offset=True)
        disp = np.linalg.norm(posed_v - base_v, axis=-1)
        tongue_max_m = float(np.max(disp[tongue_mask]))
        upper_bleed_m = float(np.max(disp[upper_face_mask]))
        assert tongue_max_m >= 0.002, f"Viseme {tok} tongue motion too small: {tongue_max_m:.6f} m"
        assert upper_bleed_m < 1e-5, f"NEG-FT10h eye/brow bleed for {tok}: {upper_bleed_m:.3e} m"

    # WGP 2.1 PerformanceTrack -> GNM expression trajectory projection
    words = [
        WordTiming("this", 0.05, 0.30, 0.7),
        WordTiming("red", 0.32, 0.55, 0.8),
        WordTiming("dog", 0.57, 0.80, 0.75),
    ]
    track = build_wgp21_performance_track(words, VisemeTrackConfig(fps=30))
    gnm_traj = project_performance_track_to_gnm_expressions(track, bridge)
    assert gnm_traj.ndim == 2 and gnm_traj.shape[1] == 383
    assert np.all(np.isfinite(gnm_traj))
    assert float(np.max(np.abs(gnm_traj[:, bridge.block_indices["tongue"]]))) > 0.05
    assert float(np.max(np.abs(gnm_traj[:, bridge.block_indices["left_eye"]]))) == 0.0

    # Full 7-UDIM GLB export with 52 ARKit morph targets
    glb_path = tmp_path / "gnm_v3_full_7udim.glb"
    meta = export_gnm_head_glb(model, glb_path, include_arkit52_morphs=True)
    assert meta["udim_tiles"] == [1001, 1002, 1003, 1004, 1005, 1006, 1007]
    assert meta["primitive_count"] == 7
    assert meta["total_triangles"] == 35324
    assert meta["morph_target_count"] == 52

    summary = inspect_glb_summary(glb_path)
    assert summary["submesh_count"] == 7
    assert summary["skin_count"] == 1
    assert summary["has_u16_joints"] is True
    assert summary["morph_target_count"] == 52
    assert summary["morph_target_counts_match_primitives"] is True

    # Verify every primitive's TEXCOORD_0 lies strictly in [0, 1]^2
    raw = glb_path.read_bytes()
    json_len, _ = struct.unpack("<II", raw[12:20])
    doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len + 8
    for prim in doc["meshes"][0]["primitives"]:
        uv_acc = doc["accessors"][prim["attributes"]["TEXCOORD_0"]]
        uv_bv = doc["bufferViews"][uv_acc["bufferView"]]
        uv_arr = np.frombuffer(
            raw[
                bin_off + uv_bv["byteOffset"] : bin_off + uv_bv["byteOffset"] + uv_bv["byteLength"]
            ],
            dtype=np.float32,
        ).reshape(-1, 2)
        assert float(np.min(uv_arr)) >= 0.0 and float(np.max(uv_arr)) <= 1.0

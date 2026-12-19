"""Tests for PR-HM05: ComposableHuman 65-bone retargeting, morph weights, and GNM Head fusion."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from synapse.bridge.fulgur_anim_bridge import has_fulgur_anim_capi
from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode
from synapse.mocap.glb_anim_injector import (
    _parse_glb_chunks,
    _read_accessor,
    inject_motion_into_glb,
)
from synapse.mocap.human_motion_fusion import (
    HYMOTION_COMMUNITY_LICENSE_ID,
    _build_procedural_humanoid65_glb,
    quat_slerp_xyzw,
)
from synapse.mocap.hymotion_codec import (
    build_synthetic_o6dp_walk_fixture,
    decode_o6dp_to_kinematics,
)
from synapse.mocap.retargeting import build_humanoid65_rig_spec, retarget_motion_to_rig
from synapse.recon.composable_human import (
    NeckHeadBlendConfig,
    blend_neck_head_kinematics,
    export_body_with_gnm_head_glb,
    export_hymotion_composable_glb,
    load_external_wooden_template,
)
from synapse.recon.face_tex.gnm_model import GnmHeadModel, load_gnm_head_model


def _axis_angle_quat_xyzw(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    half = 0.5 * angle_rad
    s = math.sin(half)
    c = math.cos(half)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, c], dtype=np.float64)


def _make_7udim_synthetic_gnm(tmp_path: Path) -> GnmHeadModel:
    """Create a synthetic GNM v3.0 head model populating all 7 UDIM tiles (1001..1007)."""
    n_tiles = 7
    n_verts = n_tiles * 3  # 21 vertices, 1 triangle per UDIM tile
    verts = np.zeros((n_verts, 3), dtype=np.float32)
    tris = np.zeros((n_tiles, 3), dtype=np.int32)
    tri_uvs = np.zeros((n_tiles, 3, 2), dtype=np.float32)

    for t_i in range(n_tiles):
        z_off = 0.08 + 0.005 * t_i
        verts[3 * t_i + 0] = [-0.03, 0.25, z_off]
        verts[3 * t_i + 1] = [0.03, 0.25, z_off]
        verts[3 * t_i + 2] = [0.00, 0.30, z_off]
        tris[t_i] = [3 * t_i, 3 * t_i + 1, 3 * t_i + 2]
        tri_uvs[t_i] = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]]

    joints = np.array(
        [
            [0.0, 0.14, 0.0],
            [0.0, 0.21, 0.02],
            [0.03, 0.28, 0.08],
            [-0.03, 0.28, 0.08],
        ],
        dtype=np.float32,
    )
    vg_names = [
        "skin",
        "left_eye",
        "right_eye",
        "eye_interiors",
        "eye_exteriors",
        "upper_teeth_and_gums",
        "lower_teeth_and_gums",
        "tongue",
    ]
    vg = np.zeros((len(vg_names), n_verts), dtype=np.float32)
    # Tile 1001: skin -> verts 0..2
    vg[0, 0:3] = 1.0
    # Tile 1002: left_eye & eye_interiors -> verts 3..5
    vg[1, 3:6] = 1.0
    vg[3, 3:6] = 1.0
    # Tile 1003: left_eye & eye_exteriors -> verts 6..8
    vg[1, 6:9] = 1.0
    vg[4, 6:9] = 1.0
    # Tile 1004: right_eye & eye_interiors -> verts 9..11
    vg[2, 9:12] = 1.0
    vg[3, 9:12] = 1.0
    # Tile 1005: right_eye & eye_exteriors -> verts 12..14
    vg[2, 12:15] = 1.0
    vg[4, 12:15] = 1.0
    # Tile 1006: upper_teeth_and_gums / lower_teeth_and_gums -> verts 15..17
    vg[5, 15:18] = 1.0
    vg[6, 15:18] = 1.0
    # Tile 1007: tongue -> verts 18..20
    vg[7, 18:21] = 1.0

    expr_basis = np.zeros((3, n_verts, 3), dtype=np.float32)
    expr_basis[0, 0:3, 1] = 0.01
    expr_basis[1, 15:18, 1] = -0.008
    expr_basis[2, 18:21, 2] = 0.012

    skin_w = np.zeros((4, n_verts), dtype=np.float32)
    skin_w[1, :] = 1.0

    npz_path = tmp_path / "synth_gnm_7udim.npz"
    np.savez(
        npz_path,
        version=np.array("3.0"),
        variant=np.array("head"),
        template_vertex_positions=verts,
        template_joint_positions=joints,
        vertex_identity_basis=np.zeros((2, n_verts, 3), dtype=np.float32),
        joint_identity_basis=np.zeros((2, 4, 3), dtype=np.float32),
        expression_basis=expr_basis,
        identity_names=np.array(["head_000", "head_001"]),
        joint_names=np.array(["neck", "head", "left_eye", "right_eye"]),
        expression_names=np.array(["left_eye_region_000", "lower_face_region_000", "tongue_000"]),
        joint_parent_indices=np.array([-1, 0, 1, 1], dtype=np.int32),
        skinning_weights=skin_w,
        triangles=tris,
        triangle_uvs=tri_uvs,
        vertex_groups=vg,
        vertex_group_names=np.array(vg_names),
    )
    return load_gnm_head_model(npz_path, verify_sha256=False)


class TestGlbMorphWeightsInjection:
    """Verify glTF 2.0 target.path='weights' animation injection and contract validation."""

    def test_inject_morph_weights_channel_and_reject_mismatches(self, tmp_path: Path) -> None:
        base_glb = _build_procedural_humanoid65_glb(
            tmp_path / "body_morph.glb", include_arkit52_morphs=True
        )
        o6dp = build_synthetic_o6dp_walk_fixture(num_frames=30)
        kin_smpl = decode_o6dp_to_kinematics(o6dp)
        kin65 = retarget_motion_to_rig(
            kin_smpl,
            build_humanoid65_rig_spec(),
            backend="fulgur" if has_fulgur_anim_capi() else "python_oracle",
        ).kinematics

        mw = np.zeros((30, 52), dtype=np.float32)
        mw[:, 0] = np.linspace(0.0, 1.0, 30, dtype=np.float32)
        mw[:, 17] = 0.5

        out_glb = tmp_path / "animated_morph.glb"
        res = inject_motion_into_glb(
            base_glb,
            kin65,
            out_glb,
            morph_weights=mw,
            morph_target_node_name="composable_human_body",
        )
        assert res["has_morph_weights"] is True
        assert res["morph_weight_channel_targets"] == 52
        assert res["animated_joint_count"] == 65

        doc, bin_data = _parse_glb_chunks(out_glb)
        anim = doc["animations"][0]
        weight_ch = [c for c in anim["channels"] if c["target"]["path"] == "weights"]
        assert len(weight_ch) == 1
        sampler = anim["samplers"][weight_ch[0]["sampler"]]
        decoded_mw = _read_accessor(doc, bin_data, sampler["output"]).reshape(30, 52)
        np.testing.assert_allclose(decoded_mw, mw, atol=1e-6)

        # Wrong target count -> ExitCode 10
        with pytest.raises(ContractValidationError) as exc_bad_m:
            inject_motion_into_glb(
                base_glb,
                kin65,
                tmp_path / "bad_m.glb",
                morph_weights=np.zeros((30, 10), dtype=np.float32),
            )
        assert int(exc_bad_m.value.exit_code) == int(ExitCode.CONTRACT_ERROR)

        # Wrong frame count -> ExitCode 10
        with pytest.raises(ContractValidationError) as exc_bad_t:
            inject_motion_into_glb(
                base_glb,
                kin65,
                tmp_path / "bad_t.glb",
                morph_weights=np.zeros((15, 52), dtype=np.float32),
            )
        assert int(exc_bad_t.value.exit_code) == int(ExitCode.CONTRACT_ERROR)


class TestComposableHumanGnmFusion:
    """Verify G-HM03 (65-bone + 7-UDIM GNM Head + ARKit52) and single-authority neck/head."""

    def test_export_hymotion_composable_glb_zero_fbxsdkpy(self, tmp_path: Path) -> None:
        o6dp = build_synthetic_o6dp_walk_fixture(num_frames=36)
        kin = decode_o6dp_to_kinematics(o6dp)
        out_glb = tmp_path / "hymotion_body.glb"

        res = export_hymotion_composable_glb(
            kin,
            out_glb,
            retarget_backend="fulgur" if has_fulgur_anim_capi() else "python_oracle",
        )
        assert out_glb.is_file()
        assert res["animated_joint_count"] == 65
        assert res["frame_count"] == 36
        assert res["provenance"] == "hy_motion_1_0_lite"
        assert res["license_id"] == HYMOTION_COMMUNITY_LICENSE_ID
        assert "fbxsdkpy" not in sys.modules

        doc, _ = _parse_glb_chunks(out_glb)
        assert doc["asset"]["extras"]["motion_provenance"] == "hy_motion_1_0_lite"
        assert doc["asset"]["extras"]["motion_license_id"] == HYMOTION_COMMUNITY_LICENSE_ID

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
    def test_single_authority_neck_head_slerp_and_lower_body_invariance(self, alpha: float) -> None:
        o6dp = build_synthetic_o6dp_walk_fixture(num_frames=24)
        kin_smpl = decode_o6dp_to_kinematics(o6dp)
        body65 = retarget_motion_to_rig(
            kin_smpl,
            build_humanoid65_rig_spec(),
            backend="fulgur" if has_fulgur_anim_capi() else "python_oracle",
        ).kinematics
        assert body65.joint_rotations_xyzw is not None

        t_count = body65.frame_count
        gnm_neck = np.repeat(_axis_angle_quat_xyzw((0.0, 1.0, 0.0), 0.35)[None, :], t_count, axis=0)
        gnm_head = np.repeat(
            _axis_angle_quat_xyzw((1.0, 0.0, 0.0), -0.25)[None, :], t_count, axis=0
        )

        cfg = NeckHeadBlendConfig(gnm_neck_weight=alpha, gnm_head_weight=alpha)
        assert math.isclose(cfg.body_neck_weight + cfg.gnm_neck_weight, 1.0, abs_tol=1e-12)
        assert math.isclose(cfg.body_head_weight + cfg.gnm_head_weight, 1.0, abs_tol=1e-12)

        fused = blend_neck_head_kinematics(
            body65,
            gnm_neck_rotations_xyzw=gnm_neck,
            gnm_head_rotations_xyzw=gnm_head,
            blend_config=cfg,
        )
        assert fused.joint_rotations_xyzw is not None

        neck_i = body65.joint_names.index("neck")
        head_i = body65.joint_names.index("head")
        expected_neck = quat_slerp_xyzw(body65.joint_rotations_xyzw[:, neck_i, :], gnm_neck, alpha)
        expected_head = quat_slerp_xyzw(body65.joint_rotations_xyzw[:, head_i, :], gnm_head, alpha)

        # Up to quaternion sign (q == -q on SO(3))
        dots_neck = np.abs(
            np.sum(fused.joint_rotations_xyzw[:, neck_i, :] * expected_neck, axis=-1)
        )
        dots_head = np.abs(
            np.sum(fused.joint_rotations_xyzw[:, head_i, :] * expected_head, axis=-1)
        )
        assert float(np.min(dots_neck)) >= 1.0 - 1e-5
        assert float(np.min(dots_head)) >= 1.0 - 1e-5

        # Lower-body joints must be invariant to <= 1e-6 m regardless of alpha
        lower_names = {
            "pelvis",
            "thigh_l",
            "shin_l",
            "ankle_l",
            "foot_l",
            "thigh_r",
            "shin_r",
            "ankle_r",
            "foot_r",
        }
        lower_idxs = [i for i, n in enumerate(body65.joint_names) if n in lower_names]
        max_lower_diff = float(
            np.max(
                np.abs(
                    fused.joint_positions[:, lower_idxs, :]
                    - body65.joint_positions[:, lower_idxs, :]
                )
            )
        )
        assert max_lower_diff <= 1e-6

    def test_export_body_with_gnm_head_7udim_and_arkit52_glb(self, tmp_path: Path) -> None:
        gnm_model = _make_7udim_synthetic_gnm(tmp_path)
        o6dp = build_synthetic_o6dp_walk_fixture(num_frames=30)
        kin_smpl = decode_o6dp_to_kinematics(o6dp)

        arkit52 = np.zeros((30, 52), dtype=np.float32)
        arkit52[:, 0] = np.linspace(0.0, 0.9, 30, dtype=np.float32)  # eyeBlinkLeft
        arkit52[:, 24] = np.linspace(0.1, 0.7, 30, dtype=np.float32)  # jawOpen

        eye_l = np.repeat(_axis_angle_quat_xyzw((0.0, 1.0, 0.0), 0.12)[None, :], 30, axis=0)
        eye_r = np.repeat(_axis_angle_quat_xyzw((0.0, 1.0, 0.0), 0.12)[None, :], 30, axis=0)

        out_glb = tmp_path / "fused_human_gnm.glb"
        from synapse.recon._human_glb_io import export_gnm_head_glb

        report = export_body_with_gnm_head_glb(
            kin_smpl,
            gnm_model,
            out_glb,
            arkit52_weights=arkit52,
            eye_rotations_xyzw=(eye_l, eye_r),
            blend_config=NeckHeadBlendConfig(gnm_neck_weight=0.0, gnm_head_weight=0.25),
            retarget_backend="fulgur" if has_fulgur_anim_capi() else "python_oracle",
            head_exporter=export_gnm_head_glb,
        )
        assert out_glb.is_file()
        assert report["body_joint_count"] == 65
        assert report["gnm_primitive_count"] == 7
        assert report["gnm_udim_tiles"] == [1001, 1002, 1003, 1004, 1005, 1006, 1007]
        assert report["arkit52_target_count"] == 52
        assert report["animated_eye_joints"] == 2
        assert report["lower_body_max_pos_diff_m"] <= 1e-6
        assert report["max_bone_length_drift_mm"] <= 0.02
        assert report["clamped_foot_slip_cm_s"] <= 0.5

        # Inspect binary GLB structure directly
        doc, bin_data = _parse_glb_chunks(out_glb)
        nodes = doc["nodes"]
        node_names = [str(nd.get("name", "")) for nd in nodes]

        # GNM mesh has 7 UDIM primitives (1001..1007), each with 52 ARKit morph targets
        gnm_mesh = next(m for m in doc["meshes"] if m.get("name") == "gnm_v3_head")
        assert len(gnm_mesh["primitives"]) == 7
        tiles = [int(p["extras"]["udim_tile"]) for p in gnm_mesh["primitives"]]
        assert tiles == [1001, 1002, 1003, 1004, 1005, 1006, 1007]
        assert all(len(p["targets"]) == 52 for p in gnm_mesh["primitives"])

        # GNM local neck & head are NOT animated (zero double rotation), while eyes ARE animated
        anim = doc["animations"][0]
        animated_rot_nodes = {
            node_names[int(c["target"]["node"])]
            for c in anim["channels"]
            if c["target"]["path"] == "rotation"
        }
        assert "neck" in animated_rot_nodes
        assert "head" in animated_rot_nodes
        assert "gnm_neck" not in animated_rot_nodes
        assert "gnm_head" not in animated_rot_nodes
        assert "gnm_left_eye" in animated_rot_nodes
        assert "gnm_right_eye" in animated_rot_nodes

        # Verify 52-target weights channel values match input ARKit52 curve
        weight_ch = [c for c in anim["channels"] if c["target"]["path"] == "weights"]
        assert len(weight_ch) == 1
        assert node_names[int(weight_ch[0]["target"]["node"])] == "gnm_head_mesh"
        w_acc = anim["samplers"][weight_ch[0]["sampler"]]["output"]
        decoded_w = _read_accessor(doc, bin_data, w_acc).reshape(30, 52)
        np.testing.assert_allclose(decoded_w, arkit52, atol=1e-6)

        # Verify GNM root is mounted under Humanoid65 head node
        head_node = next(nd for nd in nodes if nd.get("name") == "head")
        gnm_mesh_idx = node_names.index("gnm_head_mesh")
        assert gnm_mesh_idx in (head_node.get("children") or [])

    def test_invalid_blend_weight_rejected(self) -> None:
        with pytest.raises(ContractValidationError) as exc_info:
            NeckHeadBlendConfig(gnm_neck_weight=1.2)
        assert int(exc_info.value.exit_code) == int(ExitCode.CONTRACT_ERROR)


class TestExternalWoodenTemplateLoader:
    """Verify NEG-HM04: external dump_wooden reader, bounds checks, and license tagging."""

    def test_load_valid_binary_and_npz_wooden_template(self, tmp_path: Path) -> None:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)

        bin_dir = tmp_path / "wooden_bin"
        bin_dir.mkdir()
        (bin_dir / "vertices.bin").write_bytes(verts.astype("<f4").tobytes())
        (bin_dir / "faces.bin").write_bytes(faces.astype("<i4").tobytes())
        (bin_dir / "meta.json").write_text(json.dumps({"source": "dump_wooden"}), encoding="utf-8")

        asset = load_external_wooden_template(bin_dir)
        assert asset.license_id == HYMOTION_COMMUNITY_LICENSE_ID
        assert asset.commercial_allowed is False
        assert asset.vertices.shape == (3, 3)
        assert asset.faces.shape == (1, 3)

        npz_dir = tmp_path / "wooden_npz"
        npz_dir.mkdir()
        np.savez(npz_dir / "wooden_template.npz", vertices=verts, faces=faces)
        asset_npz = load_external_wooden_template(npz_dir)
        assert asset_npz.commercial_allowed is False
        assert asset_npz.license_id == HYMOTION_COMMUNITY_LICENSE_ID

    def test_reject_missing_corrupted_oob_and_nan_wooden(self, tmp_path: Path) -> None:
        # Missing dir -> ExitCode 20
        with pytest.raises(AssetNotFoundError) as exc_missing:
            load_external_wooden_template(tmp_path / "does_not_exist")
        assert int(exc_missing.value.exit_code) == 20

        # Truncated vertices.bin -> ExitCode 10
        bad_trunc = tmp_path / "bad_trunc"
        bad_trunc.mkdir()
        (bad_trunc / "vertices.bin").write_bytes(b"\x00\x01\x02\x03\x04")
        (bad_trunc / "faces.bin").write_bytes(np.array([[0, 1, 2]], dtype="<i4").tobytes())
        with pytest.raises(ContractValidationError) as exc_trunc:
            load_external_wooden_template(bad_trunc)
        assert int(exc_trunc.value.exit_code) == int(ExitCode.CONTRACT_ERROR)

        # Out-of-bounds triangle index -> ExitCode 10
        bad_oob = tmp_path / "bad_oob"
        bad_oob.mkdir()
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f4")
        (bad_oob / "vertices.bin").write_bytes(verts.tobytes())
        (bad_oob / "faces.bin").write_bytes(np.array([[0, 1, 99]], dtype="<i4").tobytes())
        with pytest.raises(ContractValidationError) as exc_oob:
            load_external_wooden_template(bad_oob)
        assert int(exc_oob.value.exit_code) == int(ExitCode.CONTRACT_ERROR)

        # NaN vertices -> ExitCode 10
        bad_nan = tmp_path / "bad_nan"
        bad_nan.mkdir()
        verts_nan = verts.copy()
        verts_nan[0, 0] = np.nan
        (bad_nan / "vertices.bin").write_bytes(verts_nan.tobytes())
        (bad_nan / "faces.bin").write_bytes(np.array([[0, 1, 2]], dtype="<i4").tobytes())
        with pytest.raises(ContractValidationError) as exc_nan:
            load_external_wooden_template(bad_nan)
        assert int(exc_nan.value.exit_code) == int(ExitCode.CONTRACT_ERROR)

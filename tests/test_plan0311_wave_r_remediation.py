# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0311 Wave R (`PR-311R-03`) remediation regression tests for all 7 verified findings."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from synapse.cli._recon_dispatch import _cmd_recon_extract_motion
from synapse.errors import ContractValidationError
from synapse.fgpp.frame import CameraConvention, CameraParams, FGPPFrame, FGPPSequence
from synapse.io.glb import parse_glb_chunks, read_glb_accessor, write_glb_chunks
from synapse.mocap.glb_anim_injector import inject_motion_into_glb
from synapse.mocap.motion_extract import MotionExtractionResult
from synapse.mocap.retargeting import extract_glb_skeleton_spec
from synapse.mocap.types import CameraExtrinsics, CameraTrajectory, MocapKinematics
from synapse.recon.gltf_splat import (
    KHR_GS_EXTENSION,
    KHR_GS_SPZ_EXTENSION,
    convert_3dgs_cloud_convention,
    export_gltf_gaussian_splat,
)
from synapse.recon.gs_quantizer import GaussianSplatCloud
from synapse.recon.muscle_detail.contracts import (
    MuscleTissueIRBundle,
    PoseSpaceRbfTargetSpec,
)
from synapse.render_core.camera_math import look_at, view_matrix_from_pose
from synapse.render_core.coord_bridge import (
    CoordConvention,
    canonical_w2c_to_opencv,
    with_coord_system,
)

_HAS_AETHER = importlib.util.find_spec("aether") is not None


def _quat_xyzw_to_rot3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_wxyz_to_rot3(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return _quat_xyzw_to_rot3(np.array([x, y, z, w], dtype=np.float64))


def _build_rigged_glb_for_anim(
    out_path: Path,
    *,
    armature_scale: list[float] | None = None,
    armature_rotation: list[float] | None = None,
) -> Path:
    """Create a minimal rigged 2-joint GLB suitable for animation injection & USD export."""
    pos = np.array(
        [
            [-0.25, 0.0, 0.25],
            [0.25, 0.0, 0.25],
            [0.25, 0.5, 0.25],
            [-0.25, 0.5, 0.25],
        ],
        dtype=np.float32,
    )
    nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint16)
    joints0 = np.zeros((4, 4), dtype=np.uint16)
    weights0 = np.zeros((4, 4), dtype=np.float32)
    weights0[:, 0] = 1.0
    ibms = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 2, axis=0)
    ibms_cm = np.transpose(ibms, (0, 2, 1)).reshape(2, 16)

    bin_data = bytearray()
    bvs: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []

    def _push(arr: np.ndarray, comp: int, typ: str, target: int | None = None) -> int:
        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        raw = np.ascontiguousarray(arr).tobytes()
        bv_i = len(bvs)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": len(bin_data), "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        bvs.append(bv)
        bin_data.extend(raw)
        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        acc_i = len(accs)
        accs.append(
            {"bufferView": bv_i, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
        )
        return acc_i

    pos_acc = _push(pos, 5126, "VEC3", 34962)
    nrm_acc = _push(nrm, 5126, "VEC3", 34962)
    j0_acc = _push(joints0, 5123, "VEC4", 34962)
    w0_acc = _push(weights0, 5126, "VEC4", 34962)
    idx_acc = _push(tris.reshape(-1), 5123, "SCALAR", 34963)
    ibm_acc = _push(ibms_cm, 5126, "MAT4")

    arm_node: dict[str, Any] = {"name": "Armature", "children": [2]}
    if armature_scale is not None:
        arm_node["scale"] = armature_scale
    if armature_rotation is not None:
        arm_node["rotation"] = armature_rotation

    nodes = [
        {"name": "HeroMesh", "mesh": 0, "skin": 0},
        arm_node,
        {"name": "pelvis", "translation": [0.0, 0.9, 0.0], "children": [3]},
        {"name": "spine1", "translation": [0.0, 0.2, 0.0]},
    ]
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": nodes,
        "skins": [{"joints": [2, 3], "inverseBindMatrices": ibm_acc}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": nrm_acc,
                            "JOINTS_0": j0_acc,
                            "WEIGHTS_0": w0_acc,
                        },
                        "indices": idx_acc,
                    }
                ]
            }
        ],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": bvs,
        "accessors": accs,
    }
    return write_glb_chunks(out_path, doc, bytes(bin_data))


# ---------------------------------------------------------------------------
# Defect 1 [P0]: PoseSpaceRbfTargetSpec wire JSON parity with aether@0.55.0 C++
# ---------------------------------------------------------------------------


def test_rbf_target_wire_json_emits_wxyz_and_accepts_both_formats() -> None:
    """PoseSpaceRbfTargetSpec keeps reference_quat_xyzw in Python and bridges referenceQuatWxyz on wire."""
    s45 = math.sin(math.pi / 4.0)
    c45 = math.cos(math.pi / 4.0)
    # 90 deg rotation around +Y: xyzw = (0, sin(45), 0, cos(45))
    q_xyzw = (0.0, s45, 0.0, c45)
    q_wxyz = [c45, 0.0, s45, 0.0]

    spec = PoseSpaceRbfTargetSpec(
        name="deltoid_y90",
        driver_bone_index=5,
        target_index=2,
        reference_quat_xyzw=q_xyzw,
    )
    wire = spec.to_aether_wire_dict()
    assert "referenceQuatWxyz" in wire
    assert "referenceQuatXyzw" not in wire
    np.testing.assert_allclose(wire["referenceQuatWxyz"], q_wxyz, atol=1e-7)

    # Bundle wire dict must also emit referenceQuatWxyz for nested RBF targets
    bundle = MuscleTissueIRBundle(character_id="hero_rbf", rbf_targets=[spec])
    bundle_wire = bundle.to_aether_wire_dict()
    assert "referenceQuatWxyz" in bundle_wire["rbfTargets"][0]
    assert "referenceQuatXyzw" not in bundle_wire["rbfTargets"][0]
    np.testing.assert_allclose(bundle_wire["rbfTargets"][0]["referenceQuatWxyz"], q_wxyz, atol=1e-7)

    # Round-trip from referenceQuatWxyz wire dict
    restored_from_wxyz = PoseSpaceRbfTargetSpec.from_aether_wire_dict(wire)
    np.testing.assert_allclose(restored_from_wxyz.reference_quat_xyzw, q_xyzw, atol=1e-7)
    restored_bundle = MuscleTissueIRBundle.from_aether_wire_dict(bundle_wire)
    np.testing.assert_allclose(
        restored_bundle.rbf_targets[0].reference_quat_xyzw, q_xyzw, atol=1e-7
    )

    # Backwards-compatible acceptance of referenceQuatXyzw on input
    wire_xyzw = dict(wire)
    wire_xyzw.pop("referenceQuatWxyz")
    wire_xyzw["referenceQuatXyzw"] = list(q_xyzw)
    restored_from_xyzw = PoseSpaceRbfTargetSpec.from_aether_wire_dict(wire_xyzw)
    np.testing.assert_allclose(restored_from_xyzw.reference_quat_xyzw, q_xyzw, atol=1e-7)


@pytest.mark.skipif(
    not (_HAS_AETHER and importlib.util.find_spec("aether.asset_ir") is not None),
    reason="aether.asset_ir Python control-plane retired per RFC 0168; C++ JSON parity covered by aether C-ABI/Go tests",
)
def test_rbf_target_wire_json_aether_cpp_roundtrip_parity() -> None:
    """Round-trip non-identity 90 deg Y RBF target through aether.asset_ir C++ JSON serializer."""
    import aether.asset_ir as aether_ir

    s45 = math.sin(math.pi / 4.0)
    c45 = math.cos(math.pi / 4.0)
    q_xyzw = (0.0, s45, 0.0, c45)
    q_wxyz = [c45, 0.0, s45, 0.0]

    spec = PoseSpaceRbfTargetSpec(
        name="biceps_y90_cpp_rt",
        driver_bone_index=7,
        target_index=1,
        reference_quat_xyzw=q_xyzw,
        gaussian_radius_rad=0.65,
        activation_threshold=0.05,
        attack_tau_sec=0.03,
        release_tau_sec=0.12,
        stiffness_boost_gain=2.5,
    )
    # Seed a valid empty SceneIR JSON via C++ serializer, inject Synapse RBF wire dict
    base_scene = aether_ir.SceneIR()
    scene_payload = json.loads(base_scene.to_json())
    scene_payload["poseSpaceRbfTargets"] = [spec.to_aether_wire_dict()]

    # C++ deserialize -> C++ re-serialize must preserve exact non-identity quaternion!
    parsed_scene = aether_ir.SceneIR.from_json(json.dumps(scene_payload))
    reserialized = json.loads(parsed_scene.to_json())
    assert "poseSpaceRbfTargets" in reserialized
    assert len(reserialized["poseSpaceRbfTargets"]) == 1
    cpp_rbf_wire = reserialized["poseSpaceRbfTargets"][0]
    assert cpp_rbf_wire["name"] == "biceps_y90_cpp_rt"
    np.testing.assert_allclose(cpp_rbf_wire["referenceQuatWxyz"], q_wxyz, atol=1e-6)

    # Parse C++ JSON back into Synapse Pydantic contract
    roundtripped = PoseSpaceRbfTargetSpec.from_aether_wire_dict(cpp_rbf_wire)
    np.testing.assert_allclose(roundtripped.reference_quat_xyzw, q_xyzw, atol=1e-6)


# ---------------------------------------------------------------------------
# Defect 2 [P1]: Reflected GLB animation injection refl_conj (armature_det_sign < 0)
# ---------------------------------------------------------------------------


def test_inject_motion_into_reflected_glb_preserves_plus_90_deg_y_world_rotation(
    tmp_path: Path,
) -> None:
    """Armature scale=[-1, 1, 1] + +90 deg Y world root rotation evaluates back to +90 deg Y."""
    src_glb = _build_rigged_glb_for_anim(
        tmp_path / "reflected_arm.glb",
        armature_scale=[-1.0, 1.0, 1.0],
    )
    s45 = math.sin(math.pi / 4.0)
    c45 = math.cos(math.pi / 4.0)
    q_world_plus90y = np.array([0.0, s45, 0.0, c45], dtype=np.float32)
    q_ident = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    kin = MocapKinematics(
        frame_count=2,
        joint_names=["pelvis", "spine1"],
        parent_indices=[-1, 0],
        joint_positions=np.zeros((2, 2, 3), dtype=np.float32),
        joint_rotations_xyzw=np.array(
            [[q_world_plus90y, q_ident], [q_world_plus90y, q_ident]], dtype=np.float32
        ),
        root_translations=np.array([[0.0, 0.9, 0.0], [0.1, 0.9, 0.0]], dtype=np.float32),
        fps=30.0,
    )
    out_glb = tmp_path / "reflected_animated.glb"
    inject_motion_into_glb(src_glb, kin, out_glb)

    doc, bin_data = parse_glb_chunks(out_glb)
    anim = doc["animations"][0]
    root_node_id = 2  # pelvis
    rot_sampler_idx = next(
        ch["sampler"]
        for ch in anim["channels"]
        if ch["target"]["node"] == root_node_id and ch["target"]["path"] == "rotation"
    )
    rot_acc_idx = int(anim["samplers"][rot_sampler_idx]["output"])
    q_loc_frames = read_glb_accessor(bin_data, doc["bufferViews"], doc["accessors"][rot_acc_idx])
    q_loc = q_loc_frames[0].astype(np.float64)

    # 1. Exact glTF hierarchy evaluation: S_arm @ R(q_loc) @ S_arm^{-1} == R_y(+90 deg)
    s_arm = np.diag([-1.0, 1.0, 1.0])
    r_eval = s_arm @ _quat_xyzw_to_rot3(q_loc) @ s_arm
    r_expected_plus90y = _quat_xyzw_to_rot3(q_world_plus90y.astype(np.float64))
    r_wrong_minus90y = _quat_xyzw_to_rot3(np.array([0.0, -s45, 0.0, c45], dtype=np.float64))
    np.testing.assert_allclose(r_eval, r_expected_plus90y, atol=1e-5)
    assert float(np.linalg.norm(r_eval - r_wrong_minus90y)) > 1.0

    # 2. Rest-pose round-trip through extract_glb_skeleton_spec recovers +90 deg Y
    doc_eval = json.loads(json.dumps(doc))
    doc_eval["nodes"][root_node_id]["rotation"] = [float(v) for v in q_loc]
    eval_glb = write_glb_chunks(tmp_path / "reflected_eval.glb", doc_eval, bin_data)
    rig_eval = extract_glb_skeleton_spec(eval_glb)
    root_j = rig_eval.parent_indices.index(-1)
    q_rec = rig_eval.rest_local_rotations_xyzw[root_j].astype(np.float64)
    np.testing.assert_allclose(_quat_xyzw_to_rot3(q_rec), r_expected_plus90y, atol=1e-5)


# ---------------------------------------------------------------------------
# Defect 3 [P1]: convert_3dgs_cloud_convention non-OpenCV scales/units & SH guard
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_AETHER, reason="aether-py>=0.55.0 required")
def test_convert_3dgs_blender_anisotropic_scales_unreal_units_and_sh_fail_closed() -> None:
    """Verify BLENDER_Z_UP [1,2,10] scale permutation, UNREAL_LH_Z_UP_CM 100x scale, and SH fail-closed."""
    # 1. BLENDER_Z_UP anisotropic ellipsoid [1, 2, 10] with identity AND non-identity rotation
    q_rot_wxyz = np.array([[1.0, 0.0, 0.0, 0.0], [0.8, 0.2, -0.3, 0.4]], dtype=np.float32)
    q_rot_wxyz /= np.linalg.norm(q_rot_wxyz, axis=-1, keepdims=True)
    cloud_bl = GaussianSplatCloud(
        xyz=np.array([[1.0, 2.0, 3.0], [-0.5, 0.4, 1.2]], dtype=np.float32),
        sh_dc=np.zeros((2, 3), dtype=np.float32),
        sh_rest=None,
        scales=np.array([[1.0, 2.0, 10.0], [1.0, 2.0, 10.0]], dtype=np.float32),
        rotations=q_rot_wxyz,
        opacities=np.array([0.8, 0.7], dtype=np.float32),
    )
    cloud_can = convert_3dgs_cloud_convention(
        cloud_bl, CoordConvention.BLENDER_Z_UP, CoordConvention.DERVGEN_CANONICAL
    )
    # For identity rotation: Blender Z (10) -> Canonical Y (10), Blender Y (2) -> Canonical Z (2)
    np.testing.assert_allclose(cloud_can.scales[0], [1.0, 10.0, 2.0], atol=1e-5)

    # Exact 3D covariance invariance Sigma_can == B @ Sigma_bl @ B^T for BOTH Gaussians!
    with with_coord_system(CoordConvention.BLENDER_Z_UP) as cf_bl:
        b_bl = np.asarray(cf_bl.convention.basis_rows, dtype=np.float64).reshape((3, 3))
    for i in range(2):
        r_bl = _quat_wxyz_to_rot3(cloud_bl.rotations[i])
        s_bl = np.diag(cloud_bl.scales[i].astype(np.float64) ** 2)
        sigma_bl = r_bl @ s_bl @ r_bl.T

        r_can = _quat_wxyz_to_rot3(cloud_can.rotations[i])
        s_can = np.diag(cloud_can.scales[i].astype(np.float64) ** 2)
        sigma_can = r_can @ s_can @ r_can.T
        np.testing.assert_allclose(sigma_can, b_bl @ sigma_bl @ b_bl.T, atol=1e-4)

    # Round-trip back to BLENDER_Z_UP restores [1, 2, 10]
    cloud_bl_rt = convert_3dgs_cloud_convention(
        cloud_can, CoordConvention.DERVGEN_CANONICAL, CoordConvention.BLENDER_Z_UP
    )
    np.testing.assert_allclose(cloud_bl_rt.scales, cloud_bl.scales, atol=1e-5)

    # 2. UNREAL_LH_Z_UP_CM (0.01 m/unit -> 100x scale + axis permutation)
    cloud_ue = convert_3dgs_cloud_convention(
        cloud_can, CoordConvention.DERVGEN_CANONICAL, CoordConvention.UNREAL_LH_Z_UP_CM
    )
    with with_coord_system(CoordConvention.UNREAL_LH_Z_UP_CM) as cf_ue:
        b_ue = np.asarray(cf_ue.convention.basis_rows, dtype=np.float64).reshape((3, 3))
        mpu_ue = float(cf_ue.convention.meters_per_unit)
    assert mpu_ue == pytest.approx(0.01)
    expected_ue_scales = (cloud_can.scales[0].astype(np.float64) @ np.abs(b_ue)) / mpu_ue
    np.testing.assert_allclose(cloud_ue.scales[0], expected_ue_scales, rtol=1e-5, atol=1e-4)
    # Sorted singular scales must be exactly 100x [1, 2, 10] -> [100, 200, 1000]
    np.testing.assert_allclose(np.sort(cloud_ue.scales[0]), [100.0, 200.0, 1000.0], rtol=1e-5)

    # Covariance invariance under left-handed Unreal cm conversion
    for i in range(2):
        r_can = _quat_wxyz_to_rot3(cloud_can.rotations[i])
        sigma_can = r_can @ np.diag(cloud_can.scales[i].astype(np.float64) ** 2) @ r_can.T
        r_ue = _quat_wxyz_to_rot3(cloud_ue.rotations[i])
        sigma_ue = r_ue @ np.diag(cloud_ue.scales[i].astype(np.float64) ** 2) @ r_ue.T
        expected_sigma_ue = (b_ue.T @ sigma_can @ b_ue) / (mpu_ue**2)
        np.testing.assert_allclose(sigma_ue, expected_sigma_ue, rtol=1e-4, atol=1e-2)

    # Round-trip UNREAL_LH_Z_UP_CM -> DERVGEN_CANONICAL restores original meter scales
    cloud_can_rt = convert_3dgs_cloud_convention(
        cloud_ue, CoordConvention.UNREAL_LH_Z_UP_CM, CoordConvention.DERVGEN_CANONICAL
    )
    np.testing.assert_allclose(cloud_can_rt.scales, cloud_can.scales, rtol=1e-5, atol=1e-5)

    # 3. Fail-closed on non-empty sh_rest outside {DERVGEN_CANONICAL, OPENCV}
    cloud_with_sh = GaussianSplatCloud(
        xyz=cloud_bl.xyz,
        sh_dc=cloud_bl.sh_dc,
        sh_rest=np.ones((2, 3, 3), dtype=np.float32) * 0.1,
        scales=cloud_bl.scales,
        rotations=cloud_bl.rotations,
        opacities=cloud_bl.opacities,
    )
    with pytest.raises(ContractValidationError, match="Wigner-D"):
        convert_3dgs_cloud_convention(
            cloud_with_sh, CoordConvention.BLENDER_Z_UP, CoordConvention.DERVGEN_CANONICAL
        )
    with pytest.raises(ContractValidationError, match="Wigner-D"):
        convert_3dgs_cloud_convention(
            cloud_with_sh, CoordConvention.DERVGEN_CANONICAL, CoordConvention.UNREAL_LH_Z_UP_CM
        )


# ---------------------------------------------------------------------------
# Defect 4 [P1]: _recon_dispatch converts OPENCV trajectory before USDA export
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_AETHER, reason="aether-py>=0.55.0 required")
def test_recon_dispatch_extract_motion_converts_opencv_trajectory_before_usda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_cmd_recon_extract_motion must convert OPENCV-tagged camera_trajectory to canonical before USDA export."""
    hero_glb = _build_rigged_glb_for_anim(tmp_path / "hero.glb")
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"\x00" * 16)

    eye = np.array([0.0, 1.4, 3.2], dtype=np.float64)
    w2c_canon = look_at(eye, np.array([0.0, 0.9, 0.0], dtype=np.float64))
    w2c_cv = canonical_w2c_to_opencv(w2c_canon)

    traj_cv = CameraTrajectory(
        frame_count=2,
        intrinsics={
            "fx": 500.0,
            "fy": 500.0,
            "cx": 320.0,
            "cy": 240.0,
            "width": 640.0,
            "height": 480.0,
        },
        extrinsics=[
            CameraExtrinsics(
                frame=i,
                transform=w2c_cv.copy(),
                position=eye.copy(),
                rotation_matrix=w2c_cv[:3, :3].copy(),
                yaw_rad=0.0,
                convention=CoordConvention.OPENCV,
            )
            for i in range(2)
        ],
        convention=CoordConvention.OPENCV,
    )
    kin = MocapKinematics(
        frame_count=2,
        joint_names=["pelvis", "spine1"],
        parent_indices=[-1, 0],
        joint_positions=np.array(
            [[[0.0, 0.9, 0.0], [0.0, 1.1, 0.0]], [[0.0, 0.9, 0.0], [0.0, 1.1, 0.0]]],
            dtype=np.float32,
        ),
        joint_rotations_xyzw=np.broadcast_to(
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (2, 2, 4)
        ).copy(),
        root_translations=np.array([[0.0, 0.9, 0.0], [0.0, 0.9, 0.0]], dtype=np.float32),
        fps=30.0,
    )

    def _fake_extract_video_motion(
        video_path: Path, *, output_dir: Path | None = None, config: Any = None
    ) -> MotionExtractionResult:
        _ = (video_path, output_dir, config)
        return MotionExtractionResult(
            kinematics=kin,
            camera_trajectory=traj_cv,
            backend="gvhmr",
            camera_mode="static",
            elapsed_seconds=0.01,
        )

    import synapse.mocap.motion_extract as me_mod

    monkeypatch.setattr(me_mod, "extract_video_motion", _fake_extract_video_motion)

    out_dir = tmp_path / "motion_out"
    args = argparse.Namespace(
        video=str(fake_video),
        output=str(out_dir),
        backend="gvhmr",
        camera_mode="auto",
        fps=None,
        max_frames=None,
        strict_slip_gate=False,
        allow_mock=True,
        hero_glb=str(hero_glb),
        retarget_backend="python_oracle",
    )
    payload = _cmd_recon_extract_motion(args)
    assert payload["dual_export"]["usd_valid"] is True
    usda_path = Path(payload["dual_export"]["output_usda"])
    assert usda_path.is_file()
    assert 'def Camera "MainCamera"' in usda_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Defect 5 [P2]: camera_math.view_matrix_from_pose flat [9] det <= 0 guard
# ---------------------------------------------------------------------------


def test_view_matrix_from_pose_rejects_reflected_flat9_rotation() -> None:
    """Native aether_geo fast-path and fallback must both reject flat [9] matrices with det <= 0."""
    refl_flat9 = np.diag([-1.0, 1.0, 1.0]).flatten(order="F")
    with pytest.raises(ContractValidationError, match="det > 0"):
        view_matrix_from_pose(np.zeros(3), refl_flat9, rotation_space="w2c")
    with pytest.raises(ContractValidationError, match="det > 0"):
        view_matrix_from_pose(np.zeros(3), refl_flat9, rotation_space="c2w")


# ---------------------------------------------------------------------------
# Defect 6 [P2]: gltf_splat extensionsRequired includes KHR_GS_SPZ_EXTENSION
# ---------------------------------------------------------------------------


def test_gltf_splat_extensions_required_matches_spz_compression_flag(tmp_path: Path) -> None:
    """compress_spz=True must include KHR_GS_SPZ_EXTENSION in extensionsRequired."""
    cloud = GaussianSplatCloud(
        xyz=np.array([[0.1, 0.2, 0.3], [-0.2, 0.4, -0.1]], dtype=np.float32),
        sh_dc=np.full((2, 3), 0.2, dtype=np.float32),
        sh_rest=None,
        scales=np.full((2, 3), 0.05, dtype=np.float32),
        rotations=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (2, 1)),
        opacities=np.array([0.9, 0.6], dtype=np.float32),
    )

    spz_glb, _ = export_gltf_gaussian_splat(cloud, tmp_path / "spz.glb", compress_spz=True)
    doc_spz, _ = parse_glb_chunks(spz_glb)
    assert doc_spz["extensionsRequired"] == [KHR_GS_EXTENSION, KHR_GS_SPZ_EXTENSION]
    assert doc_spz["extensionsUsed"] == [KHR_GS_EXTENSION, KHR_GS_SPZ_EXTENSION]

    raw_glb, _ = export_gltf_gaussian_splat(cloud, tmp_path / "raw.glb", compress_spz=False)
    doc_raw, _ = parse_glb_chunks(raw_glb)
    assert doc_raw["extensionsRequired"] == [KHR_GS_EXTENSION]
    assert doc_raw["extensionsUsed"] == [KHR_GS_EXTENSION]


# ---------------------------------------------------------------------------
# Defect 7 [P2]: FGPP infinite-far standard-Z Vulkan preserves recovered z_near
# ---------------------------------------------------------------------------


def test_fgpp_infinite_far_standard_z_vulkan_preserves_z_near(tmp_path: Path) -> None:
    """When p22 == -1 and p23 == -z_near under VULKAN_RH_ZO, keep z_near and set z_far=100000.0."""
    z_near = 0.35
    cam = CameraParams(
        fx=500.0,
        fy=500.0,
        cx=320.0,
        cy=240.0,
        width=640,
        height=480,
        z_near=z_near,
        z_far=1000.0,
        depth_range="zero_to_one",
        depth_direction="standard_z",
    )
    seq = FGPPSequence(
        frames=[FGPPFrame(camera=cam, depth=np.ones((4, 4), dtype=np.float32))],
        fps=24.0,
        scene_id="vk_inf_far_stdz",
    )
    meta_path = seq.save_metadata(tmp_path)
    meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))

    # Replace projection matrix with infinite-far standard-Z Vulkan (p22 = -1, p23 = -z_near)
    proj_inf = cam.projection_matrix()
    proj_inf[2, 2] = -1.0
    proj_inf[2, 3] = -z_near
    assert (
        CameraConvention.detect(proj_inf, depth_range="zero_to_one")
        == CameraConvention.VULKAN_RH_ZO
    )

    meta_raw.pop("z_near_meters", None)
    meta_raw["frames"][0].pop("camera", None)
    meta_raw["frames"][0]["proj_matrix_col_major"] = cast(
        list[float], proj_inf.T.reshape(-1).tolist()
    )
    meta_path.write_text(json.dumps(meta_raw), encoding="utf-8")

    reloaded = FGPPSequence.load_metadata(tmp_path)
    rec_cam = reloaded.frames[0].camera
    assert rec_cam.z_near == pytest.approx(z_near, rel=1e-6)
    assert rec_cam.z_far == pytest.approx(100000.0, rel=1e-6)

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0311 PR-311-03 & NEG-311-03 coordinate, 3DGS SPZ v2, FGPP, mesh, UV & animation tests."""

from __future__ import annotations

import gzip
import importlib.util
import json
import math
import re
import struct
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from synapse.errors import ContractValidationError, CoordConventionMismatchError, ExitCode
from synapse.fgpp.frame import CameraConvention, CameraParams, FGPPFrame, FGPPSequence
from synapse.io.glb import write_glb_chunks
from synapse.io.png import decode_png_strict
from synapse.mocap._fk_math import forward_kinematics_positions, topological_joint_order
from synapse.mocap.bvh_loader import _extract_proper_rotation_so3, _mat3_to_q
from synapse.mocap.combat_tracking import (
    _basis_from_segment,
    _quat_xyzw_to_rot_matrix,
    _rot_matrix_to_quat_xyzw,
    estimate_multi_weapon_6dof,
)
from synapse.mocap.glb_anim_injector import extract_glb_skinned_mesh
from synapse.mocap.retargeting import extract_glb_skeleton_spec
from synapse.mocap.types import CameraExtrinsics, CameraTrajectory, MeshGeometry
from synapse.morph.glb_io import make_revolve_glass_mesh
from synapse.morph.renderer import PinholeCameraPose, _camera_basis
from synapse.recon.face_tex.delight_pbr import _frankot_chellappa_height
from synapse.recon.face_tex.packager import export_facial_pbr_pack
from synapse.recon.face_tex.schemas import FacialPBRPack
from synapse.recon.gltf_splat import (
    SPZ_HEADER_FMT,
    SPZ_MAGIC,
    SPZ_VERSION,
    convert_3dgs_cloud_convention,
    decode_spz_payload,
    encode_spz_payload,
    export_gltf_gaussian_splat,
    load_gltf_gaussian_splat,
    load_ply_3dgs,
    save_ply_3dgs,
)
from synapse.recon.gs_quantizer import GaussianSplatCloud
from synapse.recon.io import export_recon_fgpp_sequence
from synapse.recon.muscle_detail.contracts import MuscleFiberSpec, PoseSpaceRbfTargetSpec
from synapse.recon.muscle_detail.fiber_fitter import extract_pose_space_rbf_targets
from synapse.recon.skin_detail.baker import _height_to_tangent_normal
from synapse.recon.trellis2 import _generate_mock_mesh
from synapse.recon.usd_packager import UsdPackageSpec, build_rfc0058_usda
from synapse.render_core.camera_math import look_at, view_matrix_from_pose
from synapse.render_core.coord_bridge import (
    CoordConvention,
    canonical_w2c_to_opencv,
    with_coord_system,
)

_HAS_AETHER_COORD = importlib.util.find_spec("aether") is not None


def _signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return float(np.sum(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))) / 6.0)


def _mean_geo_vertex_normal_dot(
    verts: np.ndarray, faces: np.ndarray, v_normals: np.ndarray
) -> float:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    vn = np.asarray(v_normals, dtype=np.float64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    lens = np.linalg.norm(fn, axis=1)
    valid = lens > 1e-10
    fn_unit = fn[valid] / lens[valid, None]
    avg_vn = vn[f[valid, 0]] + vn[f[valid, 1]] + vn[f[valid, 2]]
    avg_vn /= np.maximum(np.linalg.norm(avg_vn, axis=1, keepdims=True), 1e-10)
    return float(np.mean(np.sum(fn_unit * avg_vn, axis=1)))


def _build_minimal_skinned_glb(
    out_path: Path,
    *,
    armature_scale: list[float] | None = None,
    armature_rotation: list[float] | None = None,
    reverse_joint_order: bool = False,
) -> Path:
    """Create a valid minimal rigged unit-cube GLB with configurable ancestor scale & joint order."""
    # Watertight CCW unit cube centered at origin [-0.5, 0.5]^3
    pos = np.array(
        [
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
        ],
        dtype=np.float32,
    )
    nrm = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    tris = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],  # +Z
            [5, 4, 7],
            [5, 7, 6],  # -Z
            [4, 0, 3],
            [4, 3, 7],  # -X
            [1, 5, 6],
            [1, 6, 2],  # +X
            [3, 2, 6],
            [3, 6, 7],  # +Y
            [4, 5, 1],
            [4, 1, 0],  # -Y
        ],
        dtype=np.uint16,
    )
    nv = pos.shape[0]
    # When reverse_joint_order=True, skin.joints = [child_node, root_node] (non-topological!)
    # Vertices bind to the child joint (index 0 if reversed, else index 1)
    target_skin_idx = 0 if reverse_joint_order else 1
    joints0 = np.zeros((nv, 4), dtype=np.uint16)
    joints0[:, 0] = target_skin_idx
    weights0 = np.zeros((nv, 4), dtype=np.float32)
    weights0[:, 0] = 1.0

    # Identity IBMs (2 joints, stored column-major 16 floats each)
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
    nrm_acc = _push(nrm.astype(np.float32), 5126, "VEC3", 34962)
    j0_acc = _push(joints0, 5123, "VEC4", 34962)
    w0_acc = _push(weights0, 5126, "VEC4", 34962)
    idx_acc = _push(tris.reshape(-1), 5123, "SCALAR", 34963)
    ibm_acc = _push(ibms_cm, 5126, "MAT4")

    # Nodes: 0=mesh, 1=Armature, 2=RootJoint, 3=ChildJoint
    arm_node: dict[str, Any] = {"name": "Armature", "children": [2]}
    if armature_scale is not None:
        arm_node["scale"] = armature_scale
    if armature_rotation is not None:
        arm_node["rotation"] = armature_rotation

    nodes = [
        {"name": "SkinnedCube", "mesh": 0, "skin": 0},
        arm_node,
        {"name": "pelvis", "translation": [0.2, 0.5, 0.0], "children": [3]},
        {"name": "spine1", "translation": [0.1, 0.3, 0.0]},
    ]
    skin_joints = [3, 2] if reverse_joint_order else [2, 3]
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": nodes,
        "skins": [{"joints": skin_joints, "inverseBindMatrices": ibm_acc}],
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
# 1. NEG-311-03: Strongly-typed CameraTrajectory(convention=...) & Fail-Closed
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_AETHER_COORD, reason="aether-py>=0.55.0 required")
def test_neg_311_03_opencv_camera_trajectory_rejected_and_converted_via_with_coord_system(
    tmp_path: Path,
) -> None:
    """NEG-311-03: Passing Preset.OPENCV directly to canonical exporter fails closed;
    converting via aether.coord.with_coord_system succeeds cleanly.
    """
    import aether.coord as ac

    eye = np.array([1.2, 1.5, 3.4], dtype=np.float64)
    w2c_canon = look_at(eye, np.array([0.0, 0.5, 0.0], dtype=np.float64))
    w2c_cv = canonical_w2c_to_opencv(w2c_canon)

    ext_cv = CameraExtrinsics(
        frame=0,
        transform=w2c_cv,
        position=eye.copy(),
        rotation_matrix=w2c_cv[:3, :3].copy(),
        yaw_rad=0.0,
        convention=cast(Any, ac.Preset.OPENCV),
    )
    traj_cv = CameraTrajectory(
        frame_count=1,
        intrinsics={"fx": 64.0, "fy": 64.0, "cx": 32.0, "cy": 32.0, "width": 64.0, "height": 64.0},
        extrinsics=[ext_cv],
        convention=cast(Any, ac.Preset.OPENCV),
    )
    assert traj_cv.convention == CoordConvention.OPENCV

    tet_v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    tet_f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    mesh = MeshGeometry(vertices=tet_v, faces=tet_f)

    # Direct pass to canonical OpenUSD exporter MUST raise CoordConventionMismatchError (exit 10)
    with pytest.raises(CoordConventionMismatchError) as exc_usd:
        build_rfc0058_usda(mesh, tmp_path / "usd_fail", camera_trajectory=traj_cv)
    assert exc_usd.value.exit_code == ExitCode.CONTRACT_ERROR
    assert exc_usd.value.expected_convention == "DERVGEN_CANONICAL"
    assert exc_usd.value.actual_convention == "OPENCV"

    # Direct pass to canonical FGPP exporter MUST ALSO raise CoordConventionMismatchError
    frames = np.zeros((1, 16, 16, 3), dtype=np.uint8)
    with pytest.raises(CoordConventionMismatchError) as exc_fgpp:
        export_recon_fgpp_sequence(frames, traj_cv, mesh, tmp_path / "fgpp_fail")
    assert exc_fgpp.value.exit_code == ExitCode.CONTRACT_ERROR

    # Converting explicitly through aether.coord.with_coord_system(Preset.OPENCV) succeeds
    with with_coord_system(ac.Preset.OPENCV) as frame:
        traj_canon = traj_cv.to_convention(ac.Preset.DERVGEN_CANONICAL, frame=frame)

    assert traj_canon.convention == CoordConvention.DERVGEN_CANONICAL
    np.testing.assert_allclose(traj_canon.extrinsics[0].transform, w2c_canon, atol=1e-6)
    np.testing.assert_allclose(traj_canon.extrinsics[0].position, eye, atol=1e-6)

    usda_ok = build_rfc0058_usda(mesh, tmp_path / "usd_ok", camera_trajectory=traj_canon)
    assert usda_ok.is_file()
    assert 'def Camera "MainCamera"' in usda_ok.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. FGPP VULKAN_RH_ZO explicit depth-range metadata (prevents halving z_near)
# ---------------------------------------------------------------------------


def test_fgpp_vulkan_rh_zo_explicit_depth_metadata_prevents_halved_z_near(tmp_path: Path) -> None:
    """Unflipped Vulkan RH_ZO [0, 1] (p11 > 0) must NOT be misclassified as OpenGL [-1, 1]."""
    z_near = 0.25
    z_far = 400.0
    cam_vk = CameraParams(
        fx=600.0,
        fy=600.0,
        cx=320.0,
        cy=240.0,
        width=640,
        height=480,
        z_near=z_near,
        z_far=z_far,
        depth_range="zero_to_one",
        depth_direction="standard_z",
    )
    proj_vk = cam_vk.projection_matrix()
    # Unflipped (negative-height viewport): p11 > 0 and p22 < -1
    assert proj_vk[1, 1] > 0.0
    assert proj_vk[2, 2] < -1.0

    # Explicit depth_range metadata guarantees VULKAN_RH_ZO detection without z_near_hint
    assert (
        CameraConvention.detect(proj_vk, depth_range="zero_to_one") == CameraConvention.VULKAN_RH_ZO
    )
    assert (
        CameraConvention.detect(proj_vk, convention_hint=CameraConvention.VULKAN_RH_ZO)
        == CameraConvention.VULKAN_RH_ZO
    )
    if _HAS_AETHER_COORD:
        import aether.coord as ac

        assert (
            CameraConvention.detect(proj_vk, depth_range=ac.DepthRange.ZERO_TO_ONE)
            == CameraConvention.VULKAN_RH_ZO
        )

    # Save & reload flat metadata (without "camera" dict and without z_near_meters hint!)
    seq = FGPPSequence(
        frames=[FGPPFrame(camera=cam_vk, depth=np.ones((4, 4), dtype=np.float32))],
        fps=24.0,
        scene_id="vk_zo_test",
    )
    meta_path = seq.save_metadata(tmp_path)
    meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_raw["coordinate_system"]["depth_range"] == "zero_to_one"
    assert meta_raw["frames"][0]["projection_convention"] == CameraConvention.VULKAN_RH_ZO

    # Strip full camera sub-dict AND z_near_meters hint to force matrix + depth_range recovery
    meta_raw.pop("z_near_meters", None)
    meta_raw["frames"][0].pop("camera", None)
    meta_path.write_text(json.dumps(meta_raw), encoding="utf-8")

    reloaded = FGPPSequence.load_metadata(tmp_path)
    rec_cam = reloaded.frames[0].camera
    assert rec_cam.depth_range == "zero_to_one"
    assert rec_cam.z_near == pytest.approx(z_near, rel=1e-6)
    assert rec_cam.z_far == pytest.approx(z_far, rel=1e-6)


# ---------------------------------------------------------------------------
# 3. 3DGS log-scale, sigmoid/logit opacity, COLMAP->glTF & Niantic SPZ v2
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_AETHER_COORD, reason="aether-py>=0.55.0 required")
def test_3dgs_ply_log_scale_logit_opacity_colmap_to_gltf_and_spz_v2(tmp_path: Path) -> None:
    """Verify 3DGS .ply log-scale/logit/COLMAP->glTF conversion and Niantic SPZ v2 wire format."""
    # Construct canonical cloud with asymmetric xyz, rotation, SH bands, linear scale & opacity
    xyz_can = np.array([[0.3, 0.7, -0.9], [-0.4, -0.2, 0.6]], dtype=np.float32)
    scales_lin = np.array([[0.02, 0.05, 0.10], [0.01, 0.03, 0.07]], dtype=np.float32)
    opac_lin = np.array([0.85, 0.25], dtype=np.float32)
    rots_can = np.array([[0.8, 0.2, -0.3, 0.4], [0.9, -0.1, 0.2, -0.3]], dtype=np.float32)
    rots_can /= np.linalg.norm(rots_can, axis=-1, keepdims=True)
    sh_dc = np.array([[0.25, -0.15, 0.40], [-0.30, 0.10, 0.20]], dtype=np.float32)
    sh_rest = np.arange(2 * 15 * 3, dtype=np.float32).reshape(2, 15, 3) / 100.0 - 0.4

    cloud = GaussianSplatCloud(
        xyz=xyz_can,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        scales=scales_lin,
        rotations=rots_can,
        opacities=opac_lin,
    )

    # Save to standard Inria 3DGS .ply (COLMAP OpenCV RDF, log-scale, logit-opacity)
    ply_path = save_ply_3dgs(cloud, tmp_path / "colmap.ply")
    # Inspect raw PLY payload directly (without conversions) to prove log/logit/COLMAP encoding
    raw_ply = load_ply_3dgs(
        ply_path,
        source_convention=CoordConvention.DERVGEN_CANONICAL,
        scales_are_log=False,
        opacity_is_logit=False,
    )
    # In raw PLY: positions are COLMAP (x, -y, -z), scales are log(scales_lin), opacity is logit(opac_lin)
    np.testing.assert_allclose(raw_ply.xyz, xyz_can * np.array([1.0, -1.0, -1.0]), atol=1e-6)
    np.testing.assert_allclose(raw_ply.scales, np.log(scales_lin), atol=1e-5)
    np.testing.assert_allclose(raw_ply.opacities, np.log(opac_lin / (1.0 - opac_lin)), atol=1e-5)
    assert raw_ply.sh_rest is not None
    # SH deg 1: (-y, -z, +x) -> indices 0,1 negated, index 2 preserved
    np.testing.assert_allclose(raw_ply.sh_rest[:, 0, :], -sh_rest[:, 0, :], atol=1e-6)
    np.testing.assert_allclose(raw_ply.sh_rest[:, 1, :], -sh_rest[:, 1, :], atol=1e-6)
    np.testing.assert_allclose(raw_ply.sh_rest[:, 2, :], sh_rest[:, 2, :], atol=1e-6)

    # Default load_ply_3dgs converts back to canonical glTF space + linear scale/opacity
    loaded = load_ply_3dgs(ply_path)
    np.testing.assert_allclose(loaded.xyz, xyz_can, atol=1e-6)
    np.testing.assert_allclose(loaded.scales, scales_lin, atol=1e-6)
    np.testing.assert_allclose(loaded.opacities, opac_lin, atol=1e-5)
    assert loaded.sh_rest is not None
    np.testing.assert_allclose(loaded.sh_rest, sh_rest, atol=1e-6)
    dots = np.abs(np.sum(loaded.rotations * rots_can, axis=-1))
    assert np.all(dots >= 1.0 - 1e-5)

    # Exporting raw COLMAP cloud with source_convention=OPENCV + log/logit flags matches canonical GLB
    colmap_glb, _ = export_gltf_gaussian_splat(
        raw_ply,
        tmp_path / "from_colmap.glb",
        compress_spz=False,
        source_convention=CoordConvention.OPENCV,
        scales_are_log=True,
        opacity_is_logit=True,
    )
    from_glb = load_gltf_gaussian_splat(colmap_glb)
    np.testing.assert_allclose(from_glb.xyz, xyz_can, atol=1e-6)
    np.testing.assert_allclose(from_glb.scales, scales_lin, atol=1e-6)
    np.testing.assert_allclose(from_glb.opacities, opac_lin, atol=1e-5)

    # Verify Niantic SPZ v2 binary wire compatibility (gzip + 16-byte NGSP v2 header)
    spz_bytes = encode_spz_payload(cloud)
    assert spz_bytes[:2] == b"\x1f\x8b", "Niantic SPZ v2 payload must be gzip-compressed"
    uncomp = gzip.decompress(spz_bytes)
    magic, version, num_pts, sh_deg, frac_bits, flags, reserved = struct.unpack_from(
        SPZ_HEADER_FMT, uncomp, 0
    )
    assert magic == SPZ_MAGIC
    assert version == SPZ_VERSION
    assert num_pts == 2
    assert sh_deg == 3
    assert frac_bits >= 12
    assert flags == 0 and reserved == 0
    # Exact byte length of Niantic SPZ v2: 16 + N*(9 + 1 + 3 + 3 + 3 + 45)
    assert len(uncomp) == 16 + 2 * (9 + 1 + 3 + 3 + 3 + 45)

    spz_decoded = decode_spz_payload(spz_bytes)
    np.testing.assert_allclose(spz_decoded.xyz, xyz_can, atol=2e-4)
    np.testing.assert_allclose(spz_decoded.opacities, opac_lin, atol=1.0 / 255.0 + 1e-4)
    np.testing.assert_allclose(spz_decoded.scales, scales_lin, rtol=0.08)
    spz_dots = np.abs(np.sum(spz_decoded.rotations * rots_can, axis=-1))
    assert np.all(spz_dots >= 0.999)

    # Ensure convert_3dgs_cloud_convention is an exact involution
    rt_cloud = convert_3dgs_cloud_convention(
        convert_3dgs_cloud_convention(
            cloud, CoordConvention.DERVGEN_CANONICAL, CoordConvention.OPENCV
        ),
        CoordConvention.OPENCV,
        CoordConvention.DERVGEN_CANONICAL,
    )
    np.testing.assert_allclose(rt_cloud.xyz, cloud.xyz, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. CW -> CCW Meshes (signed_volume > 0 & outward normals)
# ---------------------------------------------------------------------------


def test_cw_to_ccw_meshes_positive_signed_volume_and_outward_normals(tmp_path: Path) -> None:
    """morph/glb_io, recon/trellis2, and usd_packager StudioFloor must be CCW outward."""
    # 1. morph/glb_io.py: make_revolve_glass_mesh
    y_norm = np.linspace(0.0, 1.0, 24, dtype=np.float64)
    r_over_h = 0.12 + 0.16 * np.sin(np.pi * y_norm) ** 2
    glass = make_revolve_glass_mesh(y_norm, r_over_h, height_m=0.22, radial_segments=24)
    vol_glass = _signed_volume(glass.positions, glass.indices)
    assert vol_glass > 0.0, (
        f"make_revolve_glass_mesh must have positive signed volume, got {vol_glass}"
    )
    assert glass.normals is not None
    assert _mean_geo_vertex_normal_dot(glass.positions, glass.indices, glass.normals) > 0.95

    if _HAS_AETHER_COORD:
        import aether.coord as ac

        rep_glass = ac.audit_mesh(glass.positions, glass.indices, require_positive_volume=True)
        assert rep_glass.ok, rep_glass.message

    # 2. recon/trellis2.py: _generate_mock_mesh
    sphere = _generate_mock_mesh(subdivisions=16, radius=0.6, open_surface=False)
    vol_sphere = _signed_volume(sphere.vertices, sphere.faces)
    expected_sphere_vol = (4.0 / 3.0) * math.pi * (0.6**3)
    assert vol_sphere > 0.85 * expected_sphere_vol
    assert sphere.normals is not None
    assert _mean_geo_vertex_normal_dot(sphere.vertices, sphere.faces, sphere.normals) > 0.99

    # 3. recon/usd_packager.py: StudioFloor +Y outward normal
    tet_v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    tet_f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    usda_path = build_rfc0058_usda(
        MeshGeometry(vertices=tet_v, faces=tet_f),
        tmp_path / "studio",
        spec=UsdPackageSpec(include_studio_stage=True),
    )
    text = usda_path.read_text(encoding="utf-8")
    floor_block = text.split('def Mesh "StudioFloor"')[1].split("}")[0]
    assert "faceVertexIndices = [0, 3, 2, 1]" in floor_block
    pts_floor = np.array(
        [[-12.0, 0.0, -12.0], [12.0, 0.0, -12.0], [12.0, 0.0, 12.0], [-12.0, 0.0, 12.0]]
    )
    floor_n = np.cross(pts_floor[3] - pts_floor[0], pts_floor[2] - pts_floor[0])
    assert floor_n[1] > 0.0


# ---------------------------------------------------------------------------
# 5. skin_detail OpenGL +Y normal green channel & UV V-flip
# ---------------------------------------------------------------------------


def test_skin_detail_opengl_plus_y_normal_and_uv_v_flips(tmp_path: Path) -> None:
    """Verify skin_detail OpenGL +Y normals, face_tex PNG V-flip, and USD primvars:st 1-v."""
    # 1. skin_detail/baker.py: horizontal bump in top-down image
    h, w = 64, 64
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    height = np.broadcast_to(np.exp(-0.5 * ((yy - 0.5) / 0.12) ** 2), (h, w)).copy()
    nrm = _height_to_tangent_normal(height, strength=4.0)
    # Upper slope (row < 32, physically tilting upward +Y) must have positive green ny > 0!
    assert float(np.mean(nrm[18:28, 32, 1])) > 0.05
    # Lower slope (row > 32, physically tilting downward -Y) must have negative green ny < 0!
    assert float(np.mean(nrm[36:46, 32, 1])) < -0.05
    # Poisson height integration with y_down=True recovers a peak at center > borders
    rec_h = _frankot_chellappa_height(nrm, y_down=True)
    assert float(rec_h[32, 32]) > float(rec_h[4, 32]) + 0.1

    # 2. face_tex/packager.py: bottom-up UV array flips vertically so v=1 (forehead) is PNG row 0
    res = 16
    alb = np.full((res, res, 3), 0.1, dtype=np.float32)
    alb[-2:, :, :] = 0.9  # v ~ 1 (forehead / top of face in bottom-up UV array)
    flat_n = np.zeros((res, res, 3), dtype=np.float32)
    flat_n[..., 2] = 1.0
    pack = FacialPBRPack(
        uv_space="dervgen_head_v1",
        resolution=res,
        albedo=alb,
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
    out_paths = export_facial_pbr_pack(pack, tmp_path / "face_out")
    png_pixels = decode_png_strict(Path(out_paths["albedo"])).pixels
    # Top row (row 0) of PNG must be bright (forehead), bottom row (row -1) dark (chin)
    assert float(np.mean(png_pixels[0, :, :])) > 200.0
    assert float(np.mean(png_pixels[-1, :, :])) < 120.0

    # 3. usd_packager.py: primvars:st flips canonical Top-Left v -> 1 - v (OpenUSD Bottom-Left)
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    uvs_top_left = np.array([[0.25, 0.20], [0.75, 0.10], [0.50, 0.85]], dtype=np.float32)
    usda_path = build_rfc0058_usda(
        MeshGeometry(vertices=verts, faces=faces, uvs=uvs_top_left),
        tmp_path / "usd_uv",
    )
    st_match = re.search(r"primvars:st\s*=\s*\[([^\]]+)\]", usda_path.read_text(encoding="utf-8"))
    assert st_match is not None
    pairs = re.findall(r"\(([0-9.\-]+),\s*([0-9.\-]+)\)", st_match.group(1))
    st_arr = np.array([[float(u), float(v)] for u, v in pairs], dtype=np.float64)
    np.testing.assert_allclose(st_arr[:, 0], uvs_top_left[:, 0], atol=1e-5)
    np.testing.assert_allclose(st_arr[:, 1], 1.0 - uvs_top_left[:, 1], atol=1e-5)


# ---------------------------------------------------------------------------
# 6. Animation & Reflection Safety (det < 0 + Topological Sort + Camera SO(3))
# ---------------------------------------------------------------------------


def test_reflection_safety_retargeting_bvh_glb_injector_and_topological_sort(
    tmp_path: Path,
) -> None:
    """Verify det < 0 handling across retargeting, BVH, glb_anim_injector, and topological FK."""
    # 1. bvh_loader._mat3_to_q & _extract_proper_rotation_so3 on det < 0 reflection matrix
    refl = np.diag([-1.0, 1.0, 1.0])
    r_so3 = _extract_proper_rotation_so3(refl)
    assert math.isclose(float(np.linalg.det(r_so3)), 1.0, abs_tol=1e-9)
    q_refl = _mat3_to_q(refl)
    assert np.all(np.isfinite(q_refl))
    assert math.isclose(float(np.linalg.norm(q_refl)), 1.0, abs_tol=1e-6)
    # Also test pure inversion diag(-1, -1, -1) (det = -1, trace = -3)
    q_inv = _mat3_to_q(np.diag([-1.0, -1.0, -1.0]))
    assert np.all(np.isfinite(q_inv))
    assert math.isclose(float(np.linalg.norm(q_inv)), 1.0, abs_tol=1e-6)

    # 2. retargeting.extract_glb_skeleton_spec preserves negative scale & reflection sign
    glb_refl = _build_minimal_skinned_glb(
        tmp_path / "reflected_non_topo.glb",
        armature_scale=[-2.0, 1.0, 1.0],
        reverse_joint_order=True,
    )
    rig = extract_glb_skeleton_spec(glb_refl)
    assert rig.armature_det_sign == -1.0
    assert rig.armature_scale_xyz == pytest.approx((-2.0, 1.0, 1.0))
    # Root joint translation [0.2, 0.5, 0.0] scaled by (-2, 1, 1) -> (-0.4, 0.5, 0.0) (NOT +0.4!)
    root_idx = rig.parent_indices.index(-1)
    assert float(rig.rest_local_positions[root_idx, 0]) == pytest.approx(-0.4, abs=1e-5)

    # 3. glb_anim_injector.extract_glb_skinned_mesh:
    #    - non-uniform reflected scale S(-2, 1, 1) transforms normals via M^{-T} & flips winding!
    #    - out-of-order joints [spine1, pelvis] are sorted topologically [pelvis, spine1]!
    skinned = extract_glb_skinned_mesh(glb_refl)
    # Topological ordering check: every child has parent index < child index
    for j_i, p_i in enumerate(skinned.rig_spec.parent_indices):
        assert p_i < j_i, f"Joint {j_i} has non-topological parent {p_i}"
    assert skinned.rig_spec.joint_names == ("pelvis", "spine1")
    # Positive signed volume after reflection winding flip (unit cube scaled by 2 -> volume = 2.0)
    vol = _signed_volume(skinned.mesh.vertices, skinned.mesh.faces)
    assert vol == pytest.approx(2.0, abs=1e-4)
    # Inverse-transpose normal check: cube corner normals (±1,±1,±1)/sqrt(3) under S(-2,1,1) ->
    # M^{-T} @ n proportional to (∓0.5, ±1.0, ±1.0), NOT (∓2.0, ±1.0, ±1.0)!
    assert skinned.mesh.normals is not None
    assert (
        _mean_geo_vertex_normal_dot(skinned.mesh.vertices, skinned.mesh.faces, skinned.mesh.normals)
        > 0.85
    )
    # Exact analytical M^{-T} check on all 8 cube corners
    orig_dirs = np.array(
        [
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
        ],
        dtype=np.float64,
    )
    inv_t = np.diag([-0.5, 1.0, 1.0])
    exp_normals = orig_dirs @ inv_t.T
    exp_normals /= np.linalg.norm(exp_normals, axis=1, keepdims=True)
    np.testing.assert_allclose(skinned.mesh.normals, exp_normals, atol=1e-5)

    # 4. Out-of-order FK matches topological FK identically
    parents_rev = [1, -1]
    assert topological_joint_order(parents_rev) == [1, 0]
    rest_rev = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    q90z = np.array([0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)], dtype=np.float32)
    rots_rev = np.array([[[0.0, 0.0, 0.0, 1.0], q90z]], dtype=np.float32)
    root_t = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    fk_rev = forward_kinematics_positions(root_t, rots_rev, parents_rev, rest_rev)
    # Rotating child offset (0, 1, 0) by +90 deg around Z gives (-1, 0, 0)
    np.testing.assert_allclose(fk_rev[0, 0], [-1.0, 0.0, 0.0], atol=1e-5)

    # 5. morph/renderer._camera_basis returns proper SO(3) det == +1 & camera_math rejects det < 0
    _eye, rot = _camera_basis(PinholeCameraPose(yaw_deg=35.0, pitch_deg=-15.0, roll_deg=12.0))
    assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-9)
    with pytest.raises(ContractValidationError):
        view_matrix_from_pose(np.zeros(3), np.diag([-1.0, 1.0, 1.0]))
    # Explicit rotation_space="c2w" transposes rotation cleanly
    r_c2w = _rot_matrix_to_quat_xyzw(rot)
    v_w2c = view_matrix_from_pose(np.array([1.0, 2.0, 3.0]), rot, rotation_space="w2c")
    v_c2w = view_matrix_from_pose(np.array([1.0, 2.0, 3.0]), rot.T, rotation_space="c2w")
    np.testing.assert_allclose(v_w2c, v_c2w, atol=1e-9)
    _ = r_c2w


# ---------------------------------------------------------------------------
# 7. aether@0.55.0 unified xyzw animation & muscle RBF parity
# ---------------------------------------------------------------------------


def test_aether_055_xyzw_animation_and_muscle_rbf_parity() -> None:
    """Verify combat_tracking (sample_subframe_c2_continuous) & muscle RBF use unified xyzw."""
    # Roundtrip _rot_matrix_to_quat_xyzw <-> _quat_xyzw_to_rot_matrix
    rot_seg = _basis_from_segment(np.array([0.0, 1.0, 0.0]), np.array([0.4, 1.3, 0.7]))
    q_xyzw = _rot_matrix_to_quat_xyzw(rot_seg.astype(np.float64))
    np.testing.assert_allclose(_quat_xyzw_to_rot_matrix(q_xyzw), rot_seg, atol=1e-5)

    # Full weapon tracking sequence (exercises live aether.animation.sample_subframe_c2_continuous when present)
    t_cnt = 5
    frames = np.zeros((t_cnt, 16, 16, 3), dtype=np.uint8)
    ts = np.arange(t_cnt, dtype=np.float32) / 60.0
    hilt = np.stack(
        [0.1 * ts, np.ones(t_cnt, dtype=np.float32), np.zeros(t_cnt, dtype=np.float32)], axis=1
    )
    tip = hilt + np.stack(
        [0.6 * np.cos(ts * 2.0), np.full(t_cnt, 0.2, dtype=np.float32), 0.6 * np.sin(ts * 2.0)],
        axis=1,
    )
    res = estimate_multi_weapon_6dof(
        frames,
        {"sword": {"hilt": hilt, "tip": tip, "confidence": np.ones(t_cnt, dtype=np.float32)}},
        weapon_kinds=["sword"],
        fps=60.0,
        subframe_factor=2,
    )
    track = res.tracks["sword"]
    # At every integer keyframe k (subframe index 2*k), recovered rotation MUST match exact segment basis!
    for k in range(t_cnt):
        expected_rot = _basis_from_segment(hilt[k], tip[k])
        np.testing.assert_allclose(track.poses_se3[2 * k, :3, :3], expected_rot, atol=1e-3)

    # PoseSpaceRbfTargetSpec uses reference_quat_xyzw matching aether@0.55 aether.asset_ir
    fib = MuscleFiberSpec(name="biceps_brachii_l", driver_joint_index=2)
    q_input = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.1, 0.2, 0.3, 0.92736185],
        ],
        dtype=np.float64,
    )
    residual = np.array([[0.002, 0.0, 0.0], [0.0, 0.003, 0.0]], dtype=np.float64)
    targets = extract_pose_space_rbf_targets(residual, q_input, [fib])
    assert len(targets) == 1
    assert isinstance(targets[0], PoseSpaceRbfTargetSpec)
    np.testing.assert_allclose(targets[0].reference_quat_xyzw, q_input[2], atol=1e-5)

    if _HAS_AETHER_COORD and importlib.util.find_spec("aether.asset_ir") is not None:
        import aether.asset_ir as aether_ir

        native_spec = aether_ir.PoseSpaceRbfTargetSpec()
        native_spec.name = targets[0].name
        native_spec.driver_bone_index = targets[0].driver_bone_index
        native_spec.reference_quat_xyzw = targets[0].reference_quat_xyzw
        np.testing.assert_allclose(native_spec.reference_quat_xyzw, q_input[2], atol=1e-5)

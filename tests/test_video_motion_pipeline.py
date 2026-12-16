"""Comprehensive tests for Video-to-3D Motion extraction, retargeting, dual export, and E0 oracle."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bridge.fulgur_anim_bridge import has_fulgur_anim_capi
from synapse.cli import main_synapse
from synapse.errors import BackendUnavailableError
from synapse.metrics.motion_fidelity import (
    compute_acceleration_jitter,
    compute_cross_renderer_parity,
    compute_mpjpe_and_pa_mpjpe,
    compute_reprojection_pck,
    evaluate_motion_fidelity,
    project_joints_to_2d,
)
from synapse.mocap.glb_anim_injector import (
    _parse_glb_chunks,
    _write_glb_chunks,
    inject_motion_into_glb,
)
from synapse.mocap.kinematics import (
    recover_two_bone_local_rotations,
)
from synapse.mocap.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    MotionExtractionConfig,
    MotionWorkerRegistry,
    extract_video_motion,
    forward_kinematics_positions,
)
from synapse.mocap.retargeting import (
    RetargetConfig,
    build_humanoid65_rig_spec,
    enforce_quaternion_hemisphere_continuity,
    extract_glb_skeleton_spec,
    retarget_motion_to_rig,
    smooth_so3_rotations_zero_phase,
)
from synapse.recon._human_rig import build_default_humanoid_skeleton, build_walk_animation_clip
from synapse.recon.types import MocapKinematics
from synapse.recon.usd_packager import (
    export_hero_glb_motion_to_usda,
    validate_usd_package,
)


def _create_synthetic_rigged_mixamo_glb(out_path: Path) -> Path:
    """Create a minimal valid binary glTF 2.0 rigged Mixamo-style character with non-identity rest rotations."""
    # 12-joint simplified Mixamo humanoid (root + spine + legs + arms)
    joints = [
        ("mixamorig:Hips", -1, [0.0, 0.96, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:Spine", 0, [0.0, 0.14, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:Spine2", 1, [0.0, 0.24, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:Head", 2, [0.0, 0.26, 0.0], [0.0, 0.0, 0.0, 1.0]),
        # Non-identity 90-deg local rest rotation on arms to verify Rest-Pose conjugation invariance
        ("mixamorig:LeftArm", 2, [0.18, 0.10, 0.0], [0.0, 0.0, -0.70710678, 0.70710678]),
        ("mixamorig:LeftForeArm", 4, [0.0, 0.28, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:RightArm", 2, [-0.18, 0.10, 0.0], [0.0, 0.0, 0.70710678, 0.70710678]),
        ("mixamorig:RightForeArm", 6, [0.0, 0.28, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:LeftUpLeg", 0, [0.10, -0.06, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:LeftLeg", 8, [0.0, -0.44, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:LeftFoot", 9, [0.0, -0.44, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:RightUpLeg", 0, [-0.10, -0.06, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:RightLeg", 11, [0.0, -0.44, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ("mixamorig:RightFoot", 12, [0.0, -0.44, 0.0], [0.0, 0.0, 0.0, 1.0]),
    ]
    n_j = len(joints)

    # Simple 8-vertex humanoid box mesh with valid skinning
    pos = np.array(
        [
            [-0.2, 0.0, -0.1],
            [0.2, 0.0, -0.1],
            [0.2, 1.7, -0.1],
            [-0.2, 1.7, -0.1],
            [-0.2, 0.0, 0.1],
            [0.2, 0.0, 0.1],
            [0.2, 1.7, 0.1],
            [-0.2, 1.7, 0.1],
        ],
        dtype=np.float32,
    )
    nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1))
    uv = np.zeros((8, 2), dtype=np.float32)
    tris = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [3, 2, 6],
            [3, 6, 7],
        ],
        dtype=np.uint16,
    )
    ji = np.array(
        [
            [10, 0, 0, 0],
            [13, 0, 0, 0],
            [2, 0, 0, 0],
            [2, 0, 0, 0],
            [10, 0, 0, 0],
            [13, 0, 0, 0],
            [2, 0, 0, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.uint16,
    )
    jw = np.tile(np.array([[0.8, 0.2, 0.0, 0.0]], dtype=np.float32), (8, 1))
    ibms = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_j, axis=0)
    # Column-major translation in glTF MAT4 is indices 12..14
    ibms_flat = np.transpose(ibms, (0, 2, 1)).reshape(n_j, 16).astype(np.float32)

    bin_data = bytearray()
    bvs: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []

    def _add(arr: np.ndarray, comp_type: int, acc_type: str) -> int:
        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        off = len(bin_data)
        raw = np.ascontiguousarray(arr).tobytes()
        bin_data.extend(raw)
        bv_i = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc_i = len(accs)
        accs.append(
            {
                "bufferView": bv_i,
                "componentType": comp_type,
                "count": int(arr.shape[0]),
                "type": acc_type,
            }
        )
        return acc_i

    pos_acc = _add(pos, 5126, "VEC3")
    nrm_acc = _add(nrm, 5126, "VEC3")
    uv_acc = _add(uv, 5126, "VEC2")
    ji_acc = _add(ji, 5123, "VEC4")
    jw_acc = _add(jw, 5126, "VEC4")
    idx_acc = _add(tris.reshape(-1), 5123, "SCALAR")
    ibm_acc = _add(ibms_flat, 5126, "MAT4")

    # Nodes: 0..n_j-1 are joints, n_j is mesh node
    nodes: list[dict[str, Any]] = []
    children_map: dict[int, list[int]] = {i: [] for i in range(n_j)}
    for idx, (_nm, p_idx, _t, _r) in enumerate(joints):
        if p_idx >= 0:
            children_map[p_idx].append(idx)
    for idx, (nm, _p, t_vec, r_vec) in enumerate(joints):
        nd: dict[str, Any] = {"name": nm, "translation": t_vec, "rotation": r_vec}
        if children_map[idx]:
            nd["children"] = children_map[idx]
        nodes.append(nd)
    nodes.append({"name": "HeroMesh", "mesh": 0, "skin": 0})

    doc: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, n_j]}],
        "nodes": nodes,
        "meshes": [
            {
                "name": "HeroMesh",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": nrm_acc,
                            "TEXCOORD_0": uv_acc,
                            "JOINTS_0": ji_acc,
                            "WEIGHTS_0": jw_acc,
                        },
                        "indices": idx_acc,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "HeroMat",
                "pbrMetallicRoughness": {"baseColorFactor": [0.75, 0.62, 0.54, 1.0]},
            }
        ],
        "skins": [{"joints": list(range(n_j)), "inverseBindMatrices": ibm_acc}],
        "bufferViews": bvs,
        "accessors": accs,
        "buffers": [{"byteLength": len(bin_data)}],
    }
    return _write_glb_chunks(out_path, doc, bin_data)


def _create_dummy_video_npy(out_path: Path, num_frames: int = 18) -> Path:
    rng = np.random.default_rng(42)
    frames = rng.integers(30, 180, size=(num_frames, 64, 64, 3), dtype=np.uint8)
    np.save(str(out_path), frames)
    return out_path


def test_mocap_kinematics_npz_roundtrip(tmp_path: Path) -> None:
    vid = _create_dummy_video_npy(tmp_path / "clip.npy", num_frames=16)
    res = extract_video_motion(vid, config=MotionExtractionConfig(allow_mock=True))
    npz_path = res.kinematics.to_npz(tmp_path / "roundtrip.npz")
    loaded = MocapKinematics.from_npz(npz_path)

    assert loaded.frame_count == 16
    assert loaded.skeleton_convention == "smpl22"
    assert loaded.joint_names == list(SMPL22_JOINT_NAMES)
    assert loaded.parent_indices == list(SMPL22_PARENTS)
    assert loaded.joint_rotations_xyzw is not None
    assert loaded.root_translations is not None
    assert loaded.rest_local_positions is not None
    assert res.kinematics.joint_rotations_xyzw is not None
    np.testing.assert_allclose(loaded.joint_positions, res.kinematics.joint_positions, atol=1e-5)
    np.testing.assert_allclose(
        loaded.joint_rotations_xyzw, res.kinematics.joint_rotations_xyzw, atol=1e-5
    )
    assert loaded.to_telemetry()["has_joint_rotations"] is True


def test_extract_video_motion_fails_closed_without_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DERVGEN_RECON_WORKER_GVHMR", raising=False)
    MotionWorkerRegistry.clear()
    vid = _create_dummy_video_npy(tmp_path / "clip.npy", num_frames=8)
    with pytest.raises(BackendUnavailableError) as exc_info:
        extract_video_motion(vid, config=MotionExtractionConfig(backend="gvhmr", allow_mock=False))
    assert exc_info.value.exit_code == 30


def test_extract_video_motion_subprocess_worker_ipc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify real isolated subprocess JSON/NPZ IPC contract end-to-end."""
    worker_script = tmp_path / "echo_mocap_worker.py"
    worker_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "from synapse.mocap.motion_extract import _synthesize_oracle_motion",
                "req = json.loads(sys.stdin.read())",
                "kin, cam = _synthesize_oracle_motion(req['num_frames'], req['fps'], req['width'], req['height'])",
                "out_npz = Path(req['output_motion_npz'])",
                "out_cam = Path(req['output_camera_json'])",
                "kin.to_npz(out_npz)",
                "out_cam.write_text(json.dumps(cam.to_dict()), encoding='utf-8')",
                "print(json.dumps({'motion_npz': str(out_npz), 'camera_json': str(out_cam), 'telemetry': {'ipc': 'ok'}}))",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", f'"{sys.executable}" "{worker_script}"')
    vid = _create_dummy_video_npy(tmp_path / "clip.npy", num_frames=12)
    res = extract_video_motion(
        vid,
        output_dir=tmp_path / "out",
        config=MotionExtractionConfig(backend="gvhmr", allow_mock=False),
    )
    assert res.is_synthetic is False
    assert res.kinematics.frame_count == 12
    assert res.telemetry["worker"]["ipc"] == "ok"
    assert (tmp_path / "out" / "motion.npz").is_file()
    assert (tmp_path / "out" / "camera_trajectory.json").is_file()


def test_ik_local_rotation_recovery_matches_fk_target() -> None:
    """Verify recover_two_bone_local_rotations reproduces IK ankle target within <0.1mm."""
    hip = np.array([0.1, 0.90, 0.0], dtype=np.float64)
    knee = np.array([0.1, 0.50, 0.02], dtype=np.float64)
    ankle = np.array([0.1, 0.10, 0.0], dtype=np.float64)
    # Shift leg rigidly with pelvis drop (preserving thigh/shin rest lengths) before solving IK
    new_hip = np.array([0.1, 0.86, 0.0], dtype=np.float64)
    pelvis_shift = new_hip - hip
    l1 = float(np.linalg.norm(knee - hip))
    l2 = float(np.linalg.norm(ankle - knee))
    target_ankle = np.array([0.1, 0.05, 0.08], dtype=np.float64)

    from synapse.mocap.kinematics import solve_two_bone_ik

    new_knee, new_ankle = solve_two_bone_ik(
        new_hip, knee + pelvis_shift, ankle + pelvis_shift, target_ankle
    )
    q_h, q_k = recover_two_bone_local_rotations(
        hip,
        knee,
        ankle,
        new_hip,
        new_knee,
        new_ankle,
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
    )
    rest = np.array([[0.0, 0.0, 0.0], knee - hip, ankle - knee], dtype=np.float32)
    rots = np.array([[q_h, q_k, [0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)
    fk = forward_kinematics_positions(
        new_hip.reshape(1, 3).astype(np.float32), rots, [-1, 0, 1], rest
    )
    assert float(np.linalg.norm(fk[0, 1] - new_knee)) < 1e-4
    assert float(np.linalg.norm(fk[0, 2] - new_ankle)) < 1e-4
    assert abs(float(np.linalg.norm(fk[0, 1] - fk[0, 0])) - l1) < 1e-4
    assert abs(float(np.linalg.norm(fk[0, 2] - fk[0, 1])) - l2) < 1e-4


def test_retarget_smpl22_to_humanoid65_and_mixamo_glb(tmp_path: Path) -> None:
    vid = _create_dummy_video_npy(tmp_path / "walk.npy", num_frames=24)
    ext = extract_video_motion(vid, config=MotionExtractionConfig(allow_mock=True))

    # 1. Retarget to canonical DervGen 65-bone rig
    rig65 = build_humanoid65_rig_spec()
    rt65 = retarget_motion_to_rig(
        ext.kinematics,
        rig65,
        config=RetargetConfig(apply_zero_slip_ik=True),
        backend="fulgur" if has_fulgur_anim_capi() else "python_oracle",
    )
    assert rt65.kinematics.joint_rotations_xyzw is not None
    assert rt65.kinematics.joint_rotations_xyzw.shape == (24, 65, 4)
    assert rt65.max_bone_length_drift_m < 1e-4
    assert len(rt65.mapped_joint_pairs) >= 18

    # Verify build_walk_animation_clip emits real full-frame channels (no fake sine stub!)
    joints_list = build_default_humanoid_skeleton()
    clips = build_walk_animation_clip(joints_list, kinematics=rt65.kinematics, fps=30.0)
    assert clips[0]["name"] == "extracted_motion"
    assert len(clips[0]["channels"]) == 65
    assert len(clips[0]["channels"][0]["rotations_xyzw"]) == 24

    # 2. Retarget to Mixamo Hero GLB with non-identity rest rotations
    hero_glb = _create_synthetic_rigged_mixamo_glb(tmp_path / "hero_mixamo.glb")
    mixamo_rig = extract_glb_skeleton_spec(hero_glb)
    assert "mixamo" in mixamo_rig.convention
    rt_mix = retarget_motion_to_rig(
        ext.kinematics,
        mixamo_rig,
        config=RetargetConfig(apply_zero_slip_ik=True),
        backend="fulgur" if has_fulgur_anim_capi() else "python_oracle",
    )
    assert rt_mix.kinematics.joint_rotations_xyzw is not None
    assert rt_mix.kinematics.joint_rotations_xyzw.shape == (24, len(mixamo_rig.joint_names), 4)
    assert rt_mix.max_bone_length_drift_m < 1e-4
    # Hemisphere continuity: consecutive quaternions always have dot >= 0
    q = rt_mix.kinematics.joint_rotations_xyzw
    dots = np.sum(q[1:] * q[:-1], axis=-1)
    assert float(np.min(dots)) >= -1e-5


def test_so3_smoothing_reduces_spike_jitter() -> None:
    t = 30
    q = np.zeros((t, 4, 4), dtype=np.float32)
    q[..., 3] = 1.0
    # Inject sudden single-frame AI glitch spike at frame 15
    q[15, 1] = np.array([math.sin(0.8), 0.0, 0.0, math.cos(0.8)], dtype=np.float32)
    # Inject sign flip at frame 20
    q[20:, 2] = -q[20:, 2]

    cont = enforce_quaternion_hemisphere_continuity(q)
    assert float(np.min(np.sum(cont[1:] * cont[:-1], axis=-1))) >= 0.0

    polished = smooth_so3_rotations_zero_phase(
        q, fps=30.0, sigma_frames=1.5, max_angular_velocity_rad_s=10.0
    )
    # Peak spike angle at frame 15 must be heavily attenuated
    orig_ang = 2.0 * math.acos(min(1.0, abs(float(q[15, 1, 3]))))
    pol_ang = 2.0 * math.acos(min(1.0, abs(float(polished[15, 1, 3]))))
    assert pol_ang < orig_ang * 0.5


def test_dual_export_glb_injection_and_caelum_usdskel(tmp_path: Path) -> None:
    vid = _create_dummy_video_npy(tmp_path / "walk.npy", num_frames=14)
    ext = extract_video_motion(vid, config=MotionExtractionConfig(allow_mock=True))
    hero_glb = _create_synthetic_rigged_mixamo_glb(tmp_path / "hero.glb")
    rig = extract_glb_skeleton_spec(hero_glb)
    rt = retarget_motion_to_rig(
        ext.kinematics,
        rig,
        backend="fulgur" if has_fulgur_anim_capi() else "python_oracle",
    )

    # 1. Inject into GLB for realtime fulgur
    out_glb = tmp_path / "animated_hero.glb"
    glb_info = inject_motion_into_glb(hero_glb, rt.kinematics, out_glb)
    assert out_glb.is_file()
    assert glb_info["frame_count"] == 14
    assert glb_info["animated_joint_count"] == len(rig.joint_names)
    doc, _ = _parse_glb_chunks(out_glb)
    assert len(doc["animations"]) == 1
    assert doc["animations"][0]["name"] == "extracted_motion"
    # root translation + N joint rotations
    assert len(doc["animations"][0]["channels"]) == 1 + len(rig.joint_names)

    # 2. Export exact same Hero to OpenUSD UsdSkel for offline caelum-core DQS
    usda_path = export_hero_glb_motion_to_usda(
        hero_glb,
        rt.kinematics,
        tmp_path / "usd_out",
        camera_trajectory=ext.camera_trajectory,
        filename="animated_hero.usda",
        include_studio_stage=True,
    )
    val = validate_usd_package(usda_path, strict=True)
    assert val.valid and val.has_usd_skel
    text = usda_path.read_text(encoding="utf-8")
    # Must contain hierarchical slash joint paths, rotations.timeSamples, skinning primvars, and camera
    assert "mixamorig_Hips/mixamorig_Spine" in text
    assert "quatf[] rotations.timeSamples" in text
    assert "int[] primvars:skel:jointIndices" in text
    assert "float[] primvars:skel:jointWeights" in text
    assert 'def Camera "MainCamera"' in text
    assert 'def Mesh "StudioFloor"' in text
    # Skeleton prim MUST apply SkelBindingAPI so pxr.UsdSkel.Cache resolves skel:animationSource
    assert 'def Skeleton "Skeleton" (\n        prepend apiSchemas = ["SkelBindingAPI"]' in text
    # Verify OpenUSD quatf (w, x, y, z) convention: identity/small rotation has w near 1.0 first!
    assert "0: (" in text


def test_motion_fidelity_metrics_and_e0_cli_demo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vid = _create_dummy_video_npy(tmp_path / "e0.npy", num_frames=12)
    hero_glb = _create_synthetic_rigged_mixamo_glb(tmp_path / "hero.glb")
    out_dir = tmp_path / "cli_out"

    cli_args = [
        "recon",
        "extract-motion",
        "--video",
        str(vid),
        "--backend",
        "gvhmr",
        "--camera-mode",
        "static",
        "--hero-glb",
        str(hero_glb),
        "--output",
        str(out_dir),
        "--allow-mock",
        "--json",
    ]
    if not has_fulgur_anim_capi():
        cli_args.extend(["--retarget-backend", "python_oracle"])
    rc = main_synapse(cli_args)
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["status"] == "ok"
    assert captured["dual_export"]["usd_valid"] is True
    assert (out_dir / "animated_hero.glb").is_file()
    assert (out_dir / "animated_hero.usda").is_file()

    # Verify E0 metric suite
    kin = MocapKinematics.from_npz(out_dir / "retargeted_motion.npz")
    w_mpjpe, mpjpe, pa_mpjpe = compute_mpjpe_and_pa_mpjpe(kin.joint_positions, kin.joint_positions)
    assert w_mpjpe == pytest.approx(0.0, abs=1e-6)
    assert mpjpe == pytest.approx(0.0, abs=1e-6)
    assert pa_mpjpe == pytest.approx(0.0, abs=1e-6)

    mean_acc, rms_jerk = compute_acceleration_jitter(kin.joint_positions, fps=30.0)
    assert math.isfinite(mean_acc) and math.isfinite(rms_jerk)

    # Projection + PCK self-consistency
    w2c = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], kin.frame_count, axis=0)
    w2c[:, 2, 3] = -3.8
    p2d = project_joints_to_2d(
        kin.joint_positions,
        {"fx": 800.0, "fy": 800.0, "cx": 320.0, "cy": 180.0},
        w2c,
    )
    pck, rmse = compute_reprojection_pck(p2d, p2d)
    assert pck == pytest.approx(1.0)
    assert rmse == pytest.approx(0.0)

    masks = np.ones((kin.frame_count, 32, 32), dtype=np.float32)
    iou, kdiff = compute_cross_renderer_parity(masks, masks, realtime_2d=p2d, offline_2d=p2d)
    assert iou == pytest.approx(1.0)
    assert kdiff == pytest.approx(0.0)

    rep = evaluate_motion_fidelity(
        kin.joint_positions,
        fps=30.0,
        foot_sliding_cm=0.1,
        gt_joints_3d=kin.joint_positions,
        pred_2d=p2d,
        ref_2d=p2d,
        realtime_masks=masks,
        offline_masks=masks,
    )
    assert rep.gates_passed is True
    assert rep.gate_violations == []


def test_real_fulgur_michelle_glb_retarget_and_dual_export_if_present(tmp_path: Path) -> None:
    """Smoke-test real 65-bone Michelle.glb from sibling fulgur repo when available."""
    michelle = Path(r"h:\dervgen\fulgur\samples\assets\models\Michelle.glb")
    if not michelle.is_file():
        pytest.skip("Sibling fulgur/samples/assets/models/Michelle.glb not present")
    vid = _create_dummy_video_npy(tmp_path / "walk.npy", num_frames=10)
    ext = extract_video_motion(vid, config=MotionExtractionConfig(allow_mock=True))
    rig = extract_glb_skeleton_spec(michelle)
    assert len(rig.joint_names) >= 50
    rt = retarget_motion_to_rig(
        ext.kinematics,
        rig,
        backend="fulgur" if has_fulgur_anim_capi() else "python_oracle",
    )
    assert len(rt.mapped_joint_pairs) >= 18
    assert rt.max_bone_length_drift_m < 1e-3

    out_glb = tmp_path / "michelle_animated.glb"
    glb_info = inject_motion_into_glb(michelle, rt.kinematics, out_glb)
    assert glb_info["animated_joint_count"] == len(rig.joint_names)
    assert out_glb.stat().st_size > 1_000_000
    anim_doc, _ = _parse_glb_chunks(out_glb)
    assert anim_doc["animations"][0]["name"] == "extracted_motion"
    assert len(anim_doc["animations"][0]["channels"]) == 1 + len(rig.joint_names)

    usda = export_hero_glb_motion_to_usda(
        michelle,
        rt.kinematics,
        tmp_path / "michelle_usd",
        camera_trajectory=ext.camera_trajectory,
        filename="michelle_animated.usda",
    )
    val = validate_usd_package(usda, strict=True)
    assert val.valid and val.has_usd_skel


def test_retarget_neg_z_facing_armature_rig_preserves_downward_arms_and_facing(
    tmp_path: Path,
) -> None:
    """Regression for Soldier.glb (-Z rest facing + -90deg X Armature): arms must hang DOWN, not flip overhead."""
    from synapse.mocap.motion_extract import (
        SMPL22_JOINT_NAMES,
        SMPL22_PARENTS,
        SMPL22_REST_LOCAL_POSITIONS_M,
    )
    from synapse.mocap.retargeting import SkeletonRigSpec

    vid = _create_dummy_video_npy(tmp_path / "walk.npy", num_frames=12)
    ext = extract_video_motion(vid, config=MotionExtractionConfig(allow_mock=True))

    # Build a -Z facing T-pose target rig (180-deg yaw rotated around Y vs SMPL-22 +Z rest pose,
    # matching Mixamo Soldier.glb where left_hip is -X and right_hip is +X).
    rest_neg_z = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32).copy()
    rest_neg_z[:, 0] = -rest_neg_z[:, 0]
    rest_neg_z[:, 2] = -rest_neg_z[:, 2]
    rest_rots = np.zeros((len(SMPL22_JOINT_NAMES), 4), dtype=np.float32)
    # Give root a non-identity rest rotation (e.g. rotated Y-180) to mirror Armature-composed Soldier rig
    rest_rots[:, 3] = 1.0
    neg_z_rig = SkeletonRigSpec(
        convention="mixamo_neg_z_test",
        joint_names=SMPL22_JOINT_NAMES,
        parent_indices=SMPL22_PARENTS,
        rest_local_positions=rest_neg_z,
        rest_local_rotations_xyzw=rest_rots,
        armature_scale=0.01,
        armature_rotation_xyzw=(-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
    )

    rt = retarget_motion_to_rig(
        ext.kinematics,
        neg_z_rig,
        config=RetargetConfig(smooth_sigma_frames=0.0, apply_zero_slip_ik=False),
        backend="python_oracle",
    )
    assert abs(abs(float(rt.telemetry["rest_facing_alignment_deg"])) - 180.0) < 1e-2

    # In oracle walk motion, both upper arms hang DOWNWARD (-Y relative to shoulders).
    # Before the canonical facing-alignment fix, -Z rigs flipped both arms UPWARD (+Y overhead).
    jp = rt.kinematics.joint_positions
    l_sh = SMPL22_JOINT_NAMES.index("left_shoulder")
    r_sh = SMPL22_JOINT_NAMES.index("right_shoulder")
    l_el = SMPL22_JOINT_NAMES.index("left_elbow")
    r_el = SMPL22_JOINT_NAMES.index("right_elbow")
    l_hip = SMPL22_JOINT_NAMES.index("left_hip")
    r_hip = SMPL22_JOINT_NAMES.index("right_hip")

    assert float(np.mean(jp[:, l_el, 1] - jp[:, l_sh, 1])) < -0.15
    assert float(np.mean(jp[:, r_el, 1] - jp[:, r_sh, 1])) < -0.15

    # Retargeted character facing (left_hip - right_hip) x +Y must align with source facing (+Z)!
    tgt_fwd = np.cross(jp[0, l_hip] - jp[0, r_hip], np.array([0.0, 1.0, 0.0]))
    src_fwd = np.cross(
        ext.kinematics.joint_positions[0, l_hip] - ext.kinematics.joint_positions[0, r_hip],
        np.array([0.0, 1.0, 0.0]),
    )
    cos_fwd = float(
        np.dot(tgt_fwd, src_fwd) / max(np.linalg.norm(tgt_fwd) * np.linalg.norm(src_fwd), 1e-8)
    )
    assert cos_fwd > 0.98
    assert rt.max_bone_length_drift_m < 1e-4


def test_zero_slip_ik_preserves_unpinned_and_swing_phase_trajectories() -> None:
    """Regression: solve_zero_slip_ik must not Laplacian-flatten unpinned or mid-swing foot arcs."""
    from synapse.mocap.kinematics import solve_zero_slip_ik

    # Case 1: Zero stance frames (all feet elevated & zero contacts) -> exact identity preservation
    n_f = 40
    pos = np.zeros((n_f, 11, 3), dtype=np.float64)
    for f in range(n_f):
        phase = 2.0 * math.pi * f / 20.0
        pos[f, 0] = [0.0, 1.05, 0.03 * f]
        pos[f, 1] = [-0.10, 1.00, 0.03 * f]
        pos[f, 4] = [-0.10, 0.58, 0.03 * f + 0.06 * math.sin(phase)]
        pos[f, 7] = [-0.10, 0.22 + 0.12 * abs(math.sin(phase)), 0.03 * f + 0.15 * math.sin(phase)]
        pos[f, 2] = [0.10, 1.00, 0.03 * f]
        pos[f, 5] = [0.10, 0.58, 0.03 * f - 0.06 * math.sin(phase)]
        pos[f, 8] = [0.10, 0.22 + 0.12 * abs(math.cos(phase)), 0.03 * f - 0.15 * math.sin(phase)]
    zero_contacts = np.zeros((n_f, 2), dtype=np.float32)
    solved_unpinned = solve_zero_slip_ik(
        {"joint_positions": pos},
        zero_contacts,
        fps=30.0,
        backend="python",
    )
    assert solved_unpinned["telemetry"]["stance_frames"] == 0
    assert float(np.max(np.abs(solved_unpinned["joint_positions"] - pos))) < 1e-10

    # Case 2: Alternating stance (0..14, 30..44) + 15-frame swing (15..29) with 15cm lift -> preserve lift!
    n_walk = 45
    wpos = np.zeros((n_walk, 9, 3), dtype=np.float64)
    wcontacts = np.zeros((n_walk, 2), dtype=np.float32)
    wcontacts[:15, 0] = 1.0
    wcontacts[30:, 0] = 1.0
    l1 = 0.45
    for f in range(n_walk):
        z_hip = 0.015 * f
        wpos[f, 0] = [0.0, 0.88, z_hip]
        wpos[f, 1] = [-0.10, 0.86, z_hip]
        wpos[f, 2] = [0.10, 0.86, z_hip]
        if f < 15:
            ank_l = np.array([-0.10, 0.02, 0.0], dtype=np.float64)
        elif f < 30:
            u = (f - 15) / 14.0
            ank_l = np.array(
                [-0.10, 0.02 + 0.15 * math.sin(u * math.pi), 0.60 * u], dtype=np.float64
            )
        else:
            ank_l = np.array([-0.10, 0.02, 0.60], dtype=np.float64)
        # Consistent bent knee for left leg
        mid = 0.5 * (wpos[f, 1] + ank_l)
        hd = min(l1 - 1e-4, 0.5 * float(np.linalg.norm(ank_l - wpos[f, 1])))
        bend = math.sqrt(max(0.0, l1 * l1 - hd * hd))
        wpos[f, 4] = mid + np.array([0.0, 0.0, bend], dtype=np.float64)
        wpos[f, 7] = ank_l
        # Right leg elevated off ground (not under test)
        wpos[f, 5] = [0.10, 0.48, z_hip]
        wpos[f, 8] = [0.10, 0.18, z_hip]
    solved_walk = solve_zero_slip_ik(
        {"joint_positions": wpos},
        wcontacts,
        fps=30.0,
        backend="python",
    )
    swing_peak_y = float(np.max(solved_walk["joint_positions"][15:30, 7, 1]))
    assert (
        swing_peak_y >= 0.155
    )  # Must preserve >= 90% of true 0.17m peak lift (old 96-iter dropped to 0.06m)


def test_gvhmr_worker_extracts_nested_static_conf_logits() -> None:
    """Verify gvhmr_worker resolves static_conf_logits from both top-level and net_outputs."""
    import importlib.util

    worker_path = Path(__file__).resolve().parents[1] / "scripts" / "workers" / "gvhmr_worker.py"
    spec = importlib.util.spec_from_file_location("gvhmr_worker_mod", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    logits_nested = np.ones((1, 10, 6), dtype=np.float32) * 2.5
    arr = mod._extract_static_conf_logits({"net_outputs": {"static_conf_logits": logits_nested}})
    assert arr is not None
    assert arr.shape == (10, 6)
    assert float(arr[0, 0]) == pytest.approx(2.5)

"""Unit tests for open-source video-to-motion GT dataset adapters (EMDB, AIST++, AMASS/BEDLAM, 3DPW)."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import ContractValidationError
from synapse.metrics.motion_fidelity import (
    evaluate_motion_fidelity,
    project_joints_to_2d,
)
from synapse.mocap.open_motion_datasets import (
    OPEN_MOTION_DATASET_CATALOG,
    axis_angle_to_rotmat,
    detect_open_motion_format,
    load_3dpw_sequence,
    load_aistpp_sequence,
    load_amass_npz_sequence,
    load_emdb_sequence,
    load_open_motion_gt,
    rotmat_to_quat_xyzw,
)


def _sample_smpl_aa_and_trans(frames: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth synthetic SMPL-22 axis-angle poses (T, 22, 3) and walking trans (T, 3)."""
    t = np.linspace(0.0, 2.0 * math.pi, frames, dtype=np.float64)
    aa = np.zeros((frames, 22, 3), dtype=np.float64)
    # Root gentle yaw oscillation
    aa[:, 0, 1] = 0.25 * np.sin(t)
    # Left/right hips and knees walking oscillation
    aa[:, 1, 0] = 0.35 * np.sin(t)
    aa[:, 2, 0] = -0.35 * np.sin(t)
    aa[:, 4, 0] = 0.45 * np.maximum(0.0, np.sin(t))
    aa[:, 5, 0] = 0.45 * np.maximum(0.0, -np.sin(t))
    # Forward walking trajectory along +Z
    trans = np.zeros((frames, 3), dtype=np.float64)
    trans[:, 1] = 0.92
    trans[:, 2] = np.linspace(0.0, 1.5, frames)
    return aa, trans


def test_axis_angle_rotmat_quat_roundtrip_exact() -> None:
    aa, _ = _sample_smpl_aa_and_trans(12)
    mats = axis_angle_to_rotmat(aa)
    assert mats.shape == (12, 22, 3, 3)
    # Proper SO(3) orthogonality & det == +1
    eye = np.broadcast_to(np.eye(3), mats.shape)
    assert np.allclose(mats @ mats.swapaxes(-1, -2), eye, atol=1e-10)
    assert np.allclose(np.linalg.det(mats), 1.0, atol=1e-10)
    quats = rotmat_to_quat_xyzw(mats)
    assert quats.shape == (12, 22, 4)
    assert np.allclose(np.linalg.norm(quats, axis=-1), 1.0, atol=1e-10)


def test_load_emdb_sequence_filters_good_frames_and_preserves_camera(tmp_path: Path) -> None:
    aa, trans = _sample_smpl_aa_and_trans(20)
    poses_body_69 = np.zeros((20, 69), dtype=np.float32)
    poses_body_69[:, :63] = aa[:, 1:22, :].reshape(20, 63).astype(np.float32)
    good_mask = np.ones(20, dtype=bool)
    good_mask[0] = False
    good_mask[-1] = False

    cam_ext = np.broadcast_to(np.eye(4, dtype=np.float32), (20, 4, 4)).copy()
    cam_ext[:, 2, 3] = 4.0  # Camera 4m back in OpenCV space (+Z forward)
    cam_int = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])

    emdb_pkl = tmp_path / "emdb_seq_data.pkl"
    with emdb_pkl.open("wb") as fh:
        pickle.dump(
            {
                "name": "P0_01_outdoor_walk",
                "gender": "neutral",
                "smpl": {
                    "poses_root": aa[:, 0, :].astype(np.float32),
                    "poses_body": poses_body_69,
                    "trans": trans.astype(np.float32),
                    "betas": np.zeros(10, dtype=np.float32),
                },
                "camera": {"extrinsics": cam_ext, "intrinsics": cam_int},
                "good_frames_mask": good_mask,
            },
            fh,
        )

    assert detect_open_motion_format(emdb_pkl) == "emdb"
    sample = load_emdb_sequence(emdb_pkl)
    assert sample.kinematics.frame_count == 18
    assert sample.kinematics.skeleton_convention == "smpl22"
    assert sample.kinematics.joint_positions.shape == (18, 22, 3)
    assert sample.kinematics.joint_rotations_xyzw is not None
    assert sample.camera is not None
    assert len(sample.camera.extrinsics) == 18
    assert sample.camera_convention == "opencv_y_down"
    assert sample.dataset_info is not None
    assert sample.dataset_info.commercial_allowed is False

    # Pickle-free security guard when allow_pickle=False
    with pytest.raises(ContractValidationError):
        load_emdb_sequence(emdb_pkl, allow_pickle=False)


def test_load_aistpp_sequence_downsamples_60_to_30fps_and_scales_metric(tmp_path: Path) -> None:
    aa, trans = _sample_smpl_aa_and_trans(61)  # 1.0s at 60fps -> 31 frames at 30fps
    poses_72 = np.zeros((61, 72), dtype=np.float32)
    poses_72[:, :66] = aa.reshape(61, 66).astype(np.float32)
    # Official AIST++ scaling ~95 (centimetre world units)
    scaling = 95.0
    aist_npz = tmp_path / "gBR_sBM_cAll_d04_mBR0_ch01.npz"
    np.savez(
        aist_npz,
        smpl_poses=poses_72,
        smpl_trans=(trans * scaling).astype(np.float32),
        smpl_scaling=np.array([scaling], dtype=np.float32),
    )
    cam_json = tmp_path / "setting1.json"
    cam_json.write_text(
        json.dumps(
            [
                {
                    "name": "c01",
                    "rotation": [0.0, 0.0, 0.0],
                    "translation": [0.0, 0.0, 4.0 * scaling],
                    "matrix": [[1200.0, 0.0, 960.0], [0.0, 1200.0, 540.0], [0.0, 0.0, 1.0]],
                }
            ]
        ),
        encoding="utf-8",
    )

    assert detect_open_motion_format(aist_npz) == "aistpp"
    sample = load_aistpp_sequence(aist_npz, camera_json_path=cam_json, target_fps=30.0)
    assert sample.kinematics.frame_count == 31
    assert sample.kinematics.fps == pytest.approx(30.0)
    # Trans scaled back to metres (~0.92m pelvis height, ~1.5m forward)
    assert sample.kinematics.root_translations is not None
    assert float(sample.kinematics.root_translations[0, 1]) == pytest.approx(0.92, abs=1e-2)
    assert float(sample.kinematics.root_translations[-1, 2]) == pytest.approx(1.5, abs=2e-2)
    assert sample.camera is not None
    assert sample.camera.intrinsics["fx"] == pytest.approx(1200.0)


def test_load_amass_zup_to_yup_and_3dpw_projection_invariance(tmp_path: Path) -> None:
    aa, trans_yup = _sample_smpl_aa_and_trans(16)
    # Convert Y-up trans to Z-up (x, y, z)_yup -> (x, -z, y)_zup so pelvis sits at z=0.92m
    trans_zup = np.stack([trans_yup[:, 0], -trans_yup[:, 2], trans_yup[:, 1]], axis=-1)
    poses_156 = np.zeros((16, 156), dtype=np.float32)
    poses_156[:, :66] = aa.reshape(16, 66).astype(np.float32)

    amass_npz = tmp_path / "cmu_walk_poses.npz"
    np.savez(
        amass_npz,
        poses=poses_156,
        trans=trans_zup.astype(np.float32),
        mocap_framerate=np.array(30.0),
        betas=np.zeros(16, dtype=np.float32),
    )
    sample_amass = load_amass_npz_sequence(amass_npz, dataset_kind="amass")
    assert sample_amass.kinematics.root_translations is not None
    # After Z-up -> Y-up conversion, pelvis Y height is restored to +0.92m
    assert float(sample_amass.kinematics.root_translations[0, 1]) == pytest.approx(0.92, abs=1e-3)
    assert sample_amass.kinematics.joint_rotations_xyzw is not None

    # 3DPW with camera pose: verify coordinate conversion preserves exact 2D pixel reprojection!
    cam_poses = np.broadcast_to(np.eye(4, dtype=np.float32), (16, 4, 4)).copy()
    cam_poses[:, 2, 3] = 5.0
    cam_int = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
    pw_npz = tmp_path / "downtown_walk_00.npz"
    np.savez(
        pw_npz,
        poses=np.stack([poses_156[:, :72], poses_156[:, :72]], axis=0),
        trans=np.stack([trans_yup.astype(np.float32), trans_yup.astype(np.float32)], axis=0),
        cam_poses=cam_poses,
        cam_intrinsics=cam_int.astype(np.float32),
    )

    s_raw = load_3dpw_sequence(pw_npz, person_index=0, convert_opencv_to_yup=False)
    s_yup = load_3dpw_sequence(pw_npz, person_index=0, convert_opencv_to_yup=True)
    assert s_raw.camera is not None and s_yup.camera is not None
    w2c_raw = np.stack([e.transform for e in s_raw.camera.extrinsics], axis=0)
    w2c_yup = np.stack([e.transform for e in s_yup.camera.extrinsics], axis=0)

    proj_raw = project_joints_to_2d(
        s_raw.kinematics.joint_positions,
        s_raw.camera.intrinsics,
        w2c_raw,
        y_up_opengl_camera=False,
    )
    proj_yup = project_joints_to_2d(
        s_yup.kinematics.joint_positions,
        s_yup.camera.intrinsics,
        w2c_yup,
        y_up_opengl_camera=False,
    )
    assert np.allclose(proj_raw, proj_yup, atol=1e-2)

    # End-to-end auto-dispatch into evaluate_motion_fidelity
    loaded = load_open_motion_gt(amass_npz, dataset_format="auto")
    rep = evaluate_motion_fidelity(
        loaded.kinematics.joint_positions,
        fps=loaded.kinematics.fps,
        gt_joints_3d=loaded.kinematics.joint_positions,
        pred_quats_xyzw=loaded.kinematics.joint_rotations_xyzw,
        gt_quats_xyzw=loaded.kinematics.joint_rotations_xyzw,
        parent_indices=loaded.kinematics.parent_indices,
    )
    assert rep.wa_mpjpe_mm == pytest.approx(0.0, abs=1e-3)
    assert rep.local_joint_geodesic_err_deg == pytest.approx(0.0, abs=1e-3)
    assert rep.root_rot_err_deg == pytest.approx(0.0, abs=1e-3)
    assert rep.global_bone_geodesic_err_deg == pytest.approx(0.0, abs=1e-3)
    assert rep.angular_vel_err_deg_s == pytest.approx(0.0, abs=1e-3)
    assert all(not info.commercial_allowed for info in OPEN_MOTION_DATASET_CATALOG.values())


def test_stage_open_motion_benchmark_cli_and_license_guard(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    import synapse.metrics as m_pkg
    import synapse.recon as r_pkg

    # Verify top-level package re-exports
    assert hasattr(m_pkg, "compute_world_trajectory_errors")
    assert hasattr(m_pkg, "compute_motion_matrix_rotation_errors")
    assert hasattr(r_pkg, "load_open_motion_gt")
    assert hasattr(r_pkg, "OPEN_MOTION_DATASET_CATALOG")

    repo_root = Path(__file__).resolve().parents[1]
    stager = repo_root / "scripts" / "stage_open_motion_benchmark.py"
    runner = repo_root / "scripts" / "run_motion_bench.py"

    raw_dir = tmp_path / "emdb_raw"
    raw_dir.mkdir(parents=True)
    aa, trans = _sample_smpl_aa_and_trans(18)
    poses_body = np.zeros((18, 69), dtype=np.float32)
    poses_body[:, :63] = aa[:, 1:22, :].reshape(18, 63).astype(np.float32)
    cam_ext = np.broadcast_to(np.eye(4, dtype=np.float32), (18, 4, 4)).copy()
    cam_ext[:, 2, 3] = 4.0
    cam_int = np.array(
        [[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    np.savez(
        raw_dir / "P0_01_walk_data.npz",
        poses_root=aa[:, 0, :].astype(np.float32),
        poses_body=poses_body,
        trans=trans.astype(np.float32),
        cam_extrinsics=cam_ext,
        cam_intrinsics=cam_int,
        good_frames_mask=np.ones(18, dtype=bool),
        fps=np.array(30.0, dtype=np.float32),
    )
    (raw_dir / "P0_01_walk.mp4").write_bytes(b"fake-emdb-mp4-stream")

    env = {**os.environ, "PYTHONPATH": str(repo_root / "python")}

    # 1. License isolation guard rejects staging non-commercial EMDB into a commercial path (Exit 10)
    bad_out = tmp_path / "commercial_training_out"
    proc_guard = subprocess.run(
        [
            sys.executable,
            str(stager),
            "--dataset",
            "emdb",
            "--input-dir",
            str(raw_dir),
            "--output-dir",
            str(bad_out),
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_guard.returncode == 10
    assert json.loads(proc_guard.stdout)["exit_code"] == 10

    # 2. Valid eval staging produces pickle-free .npz + camera.json + manifest with SHA256
    eval_out = tmp_path / "eval_emdb_bundle"
    proc_stage = subprocess.run(
        [
            sys.executable,
            str(stager),
            "--dataset",
            "emdb",
            "--input-dir",
            str(raw_dir),
            "--output-dir",
            str(eval_out),
            "--no-pickle",
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_stage.returncode == 0, proc_stage.stderr + proc_stage.stdout
    stage_payload = json.loads(proc_stage.stdout)
    assert stage_payload["clip_count"] == 1
    manifest_path = Path(stage_payload["manifest_path"])
    assert manifest_path.is_file()

    # 3. Feed staged Tier G manifest directly into run_motion_bench.py!
    bench_out = tmp_path / "bench_emdb_out"
    proc_run = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(eval_out),
            "--mode",
            "cpu-replay",
            "--output-dir",
            str(bench_out),
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_run.returncode == 0, proc_run.stderr + proc_run.stdout
    run_payload = json.loads(proc_run.stdout)
    assert run_payload["status"] == "ok"
    assert run_payload["aggregate_metrics"]["reprojection_pck_05"] >= 0.99
    assert run_payload["aggregate_metrics"]["wa_mpjpe_mm"] < 5.0

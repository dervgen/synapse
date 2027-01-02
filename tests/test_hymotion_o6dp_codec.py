"""Tests for SYN-RFC-0075 pure-NumPy o6dp 201D codec, zero-slip IK, and NEG-HM03/04/06."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode
from synapse.mocap.hymotion_codec import (
    HYMOTION_DEFAULT_LICENSE_ID,
    HYMOTION_MAX_FRAMES,
    HYMOTION_MIN_FRAMES,
    O6DP_DIM,
    HyMotionDecodeConfig,
    HyMotionStats,
    build_synthetic_o6dp_walk_fixture,
    decode_o6dp_array,
    decode_o6dp_to_kinematics,
    denormalize_o6dp,
    encode_kinematics_to_o6dp,
    encode_o6dp_array,
    enforce_quaternion_continuity,
    gaussian_markley_quat_smooth,
    load_hymotion_stats,
    matrix_to_quat_xyzw,
    matrix_to_rotation_6d_row_major,
    normalize_o6dp,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_matrix,
    quat_xyzw_to_wxyz,
    rotation_6d_to_matrix_row_major,
    savgol_smooth_trajectory,
    validate_o6dp_tensor,
)
from synapse.mocap.motion_extract import SMPL22_JOINT_NAMES, SMPL22_PARENTS


class TestO6dpMathAndRotationContract:
    """Verify G-HM01 row-major 6D, WXYZ<->XYZW, Mean/Std mask, and pure-NumPy smoothers."""

    def test_row_major_6d_roundtrip_and_orthogonality(self) -> None:
        rng = np.random.default_rng(42)
        raw_q = rng.standard_normal((16, 22, 4))
        raw_q /= np.linalg.norm(raw_q, axis=-1, keepdims=True)
        mats = quat_xyzw_to_matrix(raw_q)

        # Row-major 6D extracts first TWO ROWS [R[0,:], R[1,:]]
        rot6d = matrix_to_rotation_6d_row_major(mats)
        assert rot6d.shape == (16, 22, 6)
        np.testing.assert_allclose(rot6d[..., :3], mats[..., 0, :], atol=1e-12)
        np.testing.assert_allclose(rot6d[..., 3:], mats[..., 1, :], atol=1e-12)

        recovered = rotation_6d_to_matrix_row_major(rot6d)
        max_err = float(np.max(np.abs(recovered - mats)))
        assert max_err <= 1e-10
        dets = np.linalg.det(recovered)
        np.testing.assert_allclose(dets, 1.0, atol=1e-10)

        # Verify column-major misinterpretation would differ significantly
        col_6d = np.concatenate([mats[..., :, 0], mats[..., :, 1]], axis=-1)
        wrong = rotation_6d_to_matrix_row_major(col_6d)
        assert float(np.max(np.abs(wrong - mats))) > 0.1

    def test_degenerate_6d_fallback_produces_valid_so3(self) -> None:
        bad = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 2.0, 0.0, 0.0],  # collinear
                [0.0, 1.0, 0.0, 0.0, -3.0, 0.0],  # anti-parallel
            ],
            dtype=np.float64,
        )
        mats = rotation_6d_to_matrix_row_major(bad)
        assert bool(np.all(np.isfinite(mats)))
        np.testing.assert_allclose(np.linalg.det(mats), 1.0, atol=1e-10)
        eye = np.broadcast_to(np.eye(3), mats.shape)
        np.testing.assert_allclose(mats @ np.swapaxes(mats, -1, -2), eye, atol=1e-10)

    def test_wxyz_xyzw_and_shepperd_matrix_quat_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        q_xyzw = rng.standard_normal((25, 4))
        q_xyzw /= np.linalg.norm(q_xyzw, axis=-1, keepdims=True)
        q_xyzw[q_xyzw[:, 3] < 0] *= -1.0

        q_wxyz = quat_xyzw_to_wxyz(q_xyzw)
        np.testing.assert_allclose(q_wxyz[:, 0], q_xyzw[:, 3])
        np.testing.assert_allclose(quat_wxyz_to_xyzw(q_wxyz), q_xyzw, atol=1e-12)

        # Include 180-degree rotations around X/Y/Z to hit all Shepperd branches
        special = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        all_q = np.concatenate([q_xyzw, special], axis=0)
        mats = quat_xyzw_to_matrix(all_q)
        rec_q = matrix_to_quat_xyzw(mats)
        rec_mats = quat_xyzw_to_matrix(rec_q)
        assert float(np.max(np.abs(rec_mats - mats))) <= 1e-10

    def test_mean_std_near_zero_mask_and_o6dp_roundtrip(self, tmp_path: Path) -> None:
        raw = build_synthetic_o6dp_walk_fixture(num_frames=60)
        mean = np.mean(raw, axis=0)
        std = np.std(raw, axis=0) + 0.05
        # Mirror official HY-Motion Std.npy where pelvis-local root [135:138] < 1e-3
        std[135:138] = 1e-5
        mean[135:138] = 0.0

        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        np.save(stats_dir / "Mean.npy", mean)
        np.save(stats_dir / "Std.npy", std)
        sha_map = {
            "Mean.npy": hashlib.sha256((stats_dir / "Mean.npy").read_bytes()).hexdigest(),
            "Std.npy": hashlib.sha256((stats_dir / "Std.npy").read_bytes()).hexdigest(),
        }
        (stats_dir / "sha256.json").write_text(json.dumps(sha_map), encoding="utf-8")

        stats = load_hymotion_stats(stats_dir)
        assert not bool(np.any(stats.active_mask[135:138]))

        normed = normalize_o6dp(raw, stats)
        assert bool(np.all(np.isfinite(normed)))
        np.testing.assert_allclose(normed[:, 135:138], 0.0, atol=1e-12)

        denorm = denormalize_o6dp(normed, stats)
        assert float(np.max(np.abs(denorm - raw))) <= 1e-10

        # Full encode -> decode -> encode equivalence <= 1e-5 (G-HM01)
        tr, q, aux = decode_o6dp_array(normed, stats=stats, is_normalized=True)
        re_encoded = encode_o6dp_array(tr, q, aux, stats=stats, normalize=False)
        assert float(np.max(np.abs(re_encoded - raw))) <= 1e-5

    def test_pure_numpy_savgol_and_markley_smoothing(self) -> None:
        t = np.linspace(0.0, 2.0, 60)
        clean = np.stack([np.sin(t), 0.5 * t, np.cos(t)], axis=-1)
        rng = np.random.default_rng(11)
        noisy = clean + rng.normal(0.0, 0.02, size=clean.shape)
        smoothed = savgol_smooth_trajectory(noisy, window=11, polyorder=5)
        assert smoothed.shape == clean.shape
        assert float(np.std(smoothed - clean)) < float(np.std(noisy - clean))

        q_seq = np.zeros((30, 22, 4), dtype=np.float64)
        q_seq[..., 3] = 1.0
        q_seq[15:, 0] *= -1.0  # antipodal sign flip
        q_sm = gaussian_markley_quat_smooth(q_seq, sigma=1.0)
        norms = np.linalg.norm(q_sm, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-10)
        assert float(np.min(np.sum(q_sm[1:] * q_sm[:-1], axis=-1))) > 0.999

    def test_inv12_cross_180_continuity_and_golden_vector(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PLAN-0425 REV-425R-09 / INV-12: cross-180 deg continuity, golden vector & aether SSOT."""
        # 1. Cross-180 deg (170 -> 190 deg around +Y) continuity without per-frame w>=0 clamp
        angles_deg = np.linspace(170.0, 190.0, 10, dtype=np.float64)
        cos_a = np.cos(np.radians(angles_deg))
        sin_a = np.sin(np.radians(angles_deg))
        mats = np.zeros((10, 3, 3), dtype=np.float64)
        mats[:, 0, 0] = cos_a
        mats[:, 0, 2] = sin_a
        mats[:, 1, 1] = 1.0
        mats[:, 2, 0] = -sin_a
        mats[:, 2, 2] = cos_a

        raw_q = matrix_to_quat_xyzw(mats)
        assert raw_q.shape == (10, 4)

        # RED baseline proof: forcing w >= 0 per frame induces an antipodal sign flip (dot < -0.9)
        clamped = raw_q.copy()
        clamped[clamped[:, 3] < 0.0] *= -1.0
        assert float(np.min(np.sum(clamped[1:] * clamped[:-1], axis=-1))) < -0.9

        # GREEN: enforce_quaternion_continuity preserves dot >= 0.99 & SO(3) equivalence for 2D/3D
        flipped_2d = raw_q.copy()
        flipped_2d[1::2] *= -1.0
        unwrapped_2d = enforce_quaternion_continuity(flipped_2d)
        assert unwrapped_2d.shape == (10, 4)
        assert float(np.min(np.sum(unwrapped_2d[1:] * unwrapped_2d[:-1], axis=-1))) >= 0.99
        np.testing.assert_allclose(quat_xyzw_to_matrix(unwrapped_2d), mats, atol=1e-6)

        batched_3d = np.stack([flipped_2d, -flipped_2d], axis=1)
        unwrapped_3d = enforce_quaternion_continuity(batched_3d)
        assert unwrapped_3d.shape == (10, 2, 4)
        for j in range(2):
            dots_j = np.sum(unwrapped_3d[1:, j, :] * unwrapped_3d[:-1, j, :], axis=-1)
            assert float(np.min(dots_j)) >= 0.99
            np.testing.assert_allclose(quat_xyzw_to_matrix(unwrapped_3d[:, j, :]), mats, atol=1e-6)

        # 2. Load INV_12_yz_mirror_and_quat_unwrap golden vector (sibling all-overview or inline mirror)
        inv12 = _load_inv12_golden_vector()
        seq_raw = np.asarray(inv12["sequence_raw_xyzw"], dtype=np.float64)
        expected_unwrapped = np.asarray(inv12["expected_unwrapped_xyzw"], dtype=np.float64)

        actual_2d = enforce_quaternion_continuity(seq_raw)
        np.testing.assert_allclose(actual_2d, expected_unwrapped, atol=1e-6)
        actual_3d = enforce_quaternion_continuity(seq_raw[:, None, :])
        np.testing.assert_allclose(actual_3d[:, 0, :], expected_unwrapped, atol=1e-6)

        # 3. Verify SSOT delegation to aether.coord.unwrap_quaternion_sequence when present
        calls: list[tuple[int, ...]] = []

        def _spy_unwrap(quats_f32: np.ndarray) -> np.ndarray:
            arr = np.ascontiguousarray(quats_f32, dtype=np.float32)
            calls.append(tuple(arr.shape))
            out = arr.copy()
            for t in range(1, out.shape[0]):
                if float(np.dot(out[t], out[t - 1])) < 0.0:
                    out[t] = -out[t]
            return out

        if (
            importlib.util.find_spec("aether") is not None
            and importlib.util.find_spec("aether.coord") is not None
        ):
            real_aether_coord = importlib.import_module("aether.coord")

            real_fn = real_aether_coord.unwrap_quaternion_sequence

            def _wrapped_real(quats_f32: np.ndarray) -> np.ndarray:
                calls.append(tuple(np.asarray(quats_f32).shape))
                return np.asarray(real_fn(quats_f32), dtype=np.float32)

            monkeypatch.setattr(real_aether_coord, "unwrap_quaternion_sequence", _wrapped_real)
        else:
            fake_aether = types.ModuleType("aether")
            fake_coord = types.ModuleType("aether.coord")
            fake_coord.unwrap_quaternion_sequence = _spy_unwrap  # type: ignore[attr-defined]
            fake_aether.coord = fake_coord  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "aether", fake_aether)
            monkeypatch.setitem(sys.modules, "aether.coord", fake_coord)

        delegated_2d = enforce_quaternion_continuity(seq_raw)
        np.testing.assert_allclose(delegated_2d, expected_unwrapped, atol=1e-6)
        delegated_3d = enforce_quaternion_continuity(batched_3d)
        assert delegated_3d.shape == (10, 2, 4)
        assert calls == [(2, 4), (10, 4), (10, 4)]


_INV12_FALLBACK: dict[str, Any] = {
    "sequence_raw_xyzw": [
        [0.0, 0.9961946980917455, 0.0, 0.08715574274765817],
        [0.0, -0.9961946980917455, 0.0, 0.08715574274765817],
    ],
    "expected_unwrapped_xyzw": [
        [0.0, 0.9961946980917455, 0.0, 0.08715574274765817],
        [0.0, 0.9961946980917455, 0.0, -0.08715574274765817],
    ],
}


def _load_inv12_golden_vector() -> dict[str, Any]:
    """Load INV_12_yz_mirror_and_quat_unwrap from sibling all-overview golden file or fallback."""
    repo_root = Path(__file__).resolve().parent.parent
    rel_golden = (
        Path("all-overview") / "schemas" / "golden" / "coordinate_parity_vectors_v2_8.v1.json"
    )
    candidates = [repo_root.parent / rel_golden, repo_root.parent.parent / rel_golden]
    for path in candidates:
        if path.is_file():
            payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            inv12: dict[str, Any] = payload["INV_09_to_14_cases"][
                "INV_12_yz_mirror_and_quat_unwrap"
            ]
            return inv12
    return _INV12_FALLBACK


class TestO6dpZeroSlipIkAndNegativeGates:
    """Verify G-HM02 zero-slip IK, bone-length invariance, NEG-HM03, NEG-HM04, and NEG-HM06."""

    def test_decode_to_kinematics_zero_slip_and_bone_invariance(self) -> None:
        o6dp = build_synthetic_o6dp_walk_fixture(num_frames=90, inject_foot_slip_cm=2.5)
        cfg = HyMotionDecodeConfig(
            apply_smoothing=True,
            align_ground_min_y=True,
            apply_zero_slip_ik=True,
            strict_slip_gate=True,
            max_foot_slide_cm=0.5,
            provenance="hy_motion_1_0_lite",
        )
        kin = decode_o6dp_to_kinematics(o6dp, config=cfg)

        assert kin.frame_count == 90
        assert kin.joint_names == list(SMPL22_JOINT_NAMES)
        assert kin.parent_indices == list(SMPL22_PARENTS)
        assert kin.provenance == "hy_motion_1_0_lite"
        assert kin.license_id == HYMOTION_DEFAULT_LICENSE_ID
        assert kin.joint_rotations_xyzw is not None
        assert kin.root_translations is not None
        assert kin.clamped_foot_slip_cm_s < 0.3

        # Bone length invariance <= 0.02 mm (G-HM02)
        assert kin.rest_local_positions is not None
        max_drift_mm = 0.0
        for j, p in enumerate(kin.parent_indices):
            if p < 0:
                continue
            expected_len = float(np.linalg.norm(kin.rest_local_positions[j]))
            actual_lens = np.linalg.norm(
                kin.joint_positions[:, j, :] - kin.joint_positions[:, p, :], axis=-1
            )
            max_drift_mm = max(
                max_drift_mm, float(np.max(np.abs(actual_lens - expected_len))) * 1e3
            )
        assert max_drift_mm <= 0.02

        # Roundtrip back to o6dp
        re_o6dp = encode_kinematics_to_o6dp(kin)
        assert re_o6dp.shape == (90, O6DP_DIM)
        assert bool(np.all(np.isfinite(re_o6dp)))

    def test_neg_hm03_no_torch_scipy_fbxsdkpy_imported(self) -> None:
        # Ensure hymotion_codec operates in a clean interpreter without heavy/proprietary deps
        import os
        import subprocess
        from pathlib import Path

        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys; "
            "from synapse.mocap.hymotion_codec import build_synthetic_o6dp_walk_fixture, decode_o6dp_to_kinematics; "
            "decode_o6dp_to_kinematics(build_synthetic_o6dp_walk_fixture(num_frames=30)); "
            "assert 'fbxsdkpy' not in sys.modules and 'scipy' not in sys.modules and 'torch' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": str(repo_root / "python")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout

    def test_neg_hm04_missing_or_corrupt_stats_fail_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("SYNAPSE_HYMOTION_STATS_DIR", raising=False)
        monkeypatch.setenv("DERVGEN_CAS_DIR", str(tmp_path / "empty_cas"))
        with pytest.raises(AssetNotFoundError) as exc_miss:
            load_hymotion_stats(tmp_path / "nonexistent")
        assert int(exc_miss.value.exit_code) == 20

        # SHA256 mismatch -> ExitCode 20
        sdir = tmp_path / "bad_sha"
        sdir.mkdir()
        np.save(sdir / "Mean.npy", np.zeros(O6DP_DIM))
        np.save(sdir / "Std.npy", np.ones(O6DP_DIM))
        with pytest.raises(AssetNotFoundError) as exc_sha:
            load_hymotion_stats(sdir, expected_sha256={"Mean.npy": "0" * 64})
        assert int(exc_sha.value.exit_code) == 20

        # Wrong shape -> ExitCode 10
        bad_shape = tmp_path / "bad_shape"
        bad_shape.mkdir()
        np.save(bad_shape / "Mean.npy", np.zeros(10))
        np.save(bad_shape / "Std.npy", np.ones(10))
        with pytest.raises(ContractValidationError) as exc_shp:
            load_hymotion_stats(bad_shape)
        assert exc_shp.value.exit_code == ExitCode.CONTRACT_ERROR

    def test_neg_hm06_frame_bounds_and_non_finite_fail_closed(self) -> None:
        for bad_t in (HYMOTION_MIN_FRAMES - 1, HYMOTION_MAX_FRAMES + 1):
            with pytest.raises(ContractValidationError) as exc:
                validate_o6dp_tensor(np.zeros((bad_t, O6DP_DIM), dtype=np.float32))
            assert exc.value.exit_code == ExitCode.CONTRACT_ERROR

        nan_arr = np.zeros((30, O6DP_DIM), dtype=np.float32)
        nan_arr[5, 10] = float("nan")
        with pytest.raises(ContractValidationError) as exc_nan:
            validate_o6dp_tensor(nan_arr)
        assert exc_nan.value.exit_code == ExitCode.CONTRACT_ERROR

        # Missing stats when is_normalized=True -> ExitCode 10
        with pytest.raises(ContractValidationError):
            decode_o6dp_array(np.zeros((30, O6DP_DIM)), stats=None, is_normalized=True)

        assert HyMotionStats.identity().mean.shape == (O6DP_DIM,)

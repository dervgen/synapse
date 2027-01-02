"""Tests for RFC 0096 PR-133-06: combat deblur and multi-weapon 6DoF pose tracking."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from synapse.cli import main_synapse
from synapse.errors import ContractValidationError, ExitCode
from synapse.mocap.combat_tracking import (
    SUPPORTED_WEAPON_KINDS,
    _basis_from_segment,
    _rot_matrix_to_quat_xyzw,
    build_directional_motion_kernel,
    deblur_combat_frames,
    estimate_multi_weapon_6dof,
)


def _make_blurred_martial_arts_sequence(t_cnt: int = 8, h: int = 64, w: int = 64) -> np.ndarray:
    """Create synthetic motion-blurred weapon swing RGB sequence."""
    sharp = np.zeros((t_cnt, h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[:h, :w]
    for i in range(t_cnt):
        cx = 16 + i * 3
        cy = 32
        blade = (np.abs(yy - cy) <= 1) & (xx >= cx - 6) & (xx <= cx + 8)
        sharp[i, blade] = np.array([0.95, 0.96, 0.98], dtype=np.float32)
    psf = build_directional_motion_kernel(6.0, 0.0, ksize=9)
    blurred = np.zeros_like(sharp)
    pad = psf.shape[0] // 2
    for i in range(t_cnt):
        padded = np.pad(sharp[i], ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        acc = np.zeros((h, w, 3), dtype=np.float32)
        for dy in range(psf.shape[0]):
            for dx in range(psf.shape[1]):
                w_k = float(psf[dy, dx])
                if w_k > 0.0:
                    acc += w_k * padded[dy : dy + h, dx : dx + w]
        blurred[i] = acc
    return np.clip(np.round(blurred * 255.0), 0, 255).astype(np.uint8)


def _make_five_weapon_keypoints(t_cnt: int = 8, fps: float = 60.0) -> dict[str, dict[str, object]]:
    ts = np.arange(t_cnt, dtype=np.float32) / fps
    data: dict[str, dict[str, object]] = {}
    for k_i, kind in enumerate(SUPPORTED_WEAPON_KINDS):
        ang = ts * (2.4 + 0.25 * k_i)
        hilt = np.stack(
            [
                0.25 * np.cos(ang) + 0.5 * k_i,
                np.full(t_cnt, 1.15, dtype=np.float32),
                0.25 * np.sin(ang),
            ],
            axis=1,
        )
        tip = hilt + np.stack(
            [
                0.85 * np.cos(ang + 0.35),
                np.full(t_cnt, 0.25, dtype=np.float32),
                0.85 * np.sin(ang + 0.35),
            ],
            axis=1,
        )
        data[kind] = {
            "hilt": hilt,
            "tip": tip,
            "confidence": np.full(t_cnt, 0.95, dtype=np.float32),
            "chain_length_m": 0.18,
        }
    return data


def test_g133_02_deblur_and_all_five_weapons_6dof(tmp_path: Path) -> None:
    """G133-02: Motion deblur increases sharpness and estimates continuous SE(3) 6DoF tracks."""
    frames = _make_blurred_martial_arts_sequence(t_cnt=8, h=64, w=64)
    deblur = deblur_combat_frames(frames, velocity_px_per_frame=(6.0, 0.0), device="cpu")
    assert deblur.sharpness_after > deblur.sharpness_before
    assert deblur.sharpness_gain > 1.0

    keypoints = _make_five_weapon_keypoints(t_cnt=8, fps=60.0)
    result = estimate_multi_weapon_6dof(
        deblur.frames,
        keypoints,
        weapon_kinds=list(SUPPORTED_WEAPON_KINDS),
        fps=60.0,
        subframe_factor=2,
    )
    assert len(result.tracks) == 5
    for kind in SUPPORTED_WEAPON_KINDS:
        track = result.tracks[kind]
        assert track.poses_se3.shape == (15, 4, 4)
        assert track.is_continuous is True
        dets = np.linalg.det(track.poses_se3[:, :3, :3])
        assert np.allclose(dets, 1.0, atol=1e-4)

    flex = result.tracks["flexible_sword"]
    assert flex.cosserat_nodes is not None
    assert flex.cosserat_nodes.shape == (15, 16, 3)

    nun = result.tracks["nunchaku"]
    assert nun.nunchaku_chain_lengths_m is not None
    assert np.allclose(nun.nunchaku_chain_lengths_m, 0.18, atol=1e-4)

    # CLI demo end-to-end check
    out_dir = tmp_path / "combat_cli"
    cap = io.StringIO()
    with patch("sys.stdout", cap):
        rc = main_synapse(
            [
                "--json",
                "recon",
                "track-combat-weapons",
                "--demo-sequence",
                "--output",
                str(out_dir),
            ]
        )
    assert rc == 0, cap.getvalue()
    payload = json.loads(cap.getvalue().strip())
    assert payload["weapon_count"] == 5
    assert (out_dir / "combat_weapon_tracks.json").is_file()


def test_neg_133_02_zero_kernel_or_masked_keypoints_fail_closed(tmp_path: Path) -> None:
    """NEG-133-02: Zeroed deblur kernel, masked/missing keypoints, or jump spike fail Exit 10."""
    frames = _make_blurred_martial_arts_sequence(t_cnt=6)

    with pytest.raises(ContractValidationError) as exc_zero:
        deblur_combat_frames(frames, blur_kernel=np.zeros((5, 5), dtype=np.float32))
    assert exc_zero.value.exit_code == ExitCode.CONTRACT_ERROR

    keypoints = _make_five_weapon_keypoints(t_cnt=6)
    keypoints["sword"]["confidence"] = np.zeros(6, dtype=np.float32)
    with pytest.raises(ContractValidationError) as exc_mask:
        estimate_multi_weapon_6dof(frames, keypoints, weapon_kinds=["sword"])
    assert exc_mask.value.exit_code == ExitCode.CONTRACT_ERROR

    keypoints_missing: dict[str, dict[str, object]] = {}
    with pytest.raises(ContractValidationError):
        estimate_multi_weapon_6dof(frames, keypoints_missing, weapon_kinds=["nunchaku"])

    # CLI failure when zeroed kernel JSON is passed
    vid_path = tmp_path / "frames.npy"
    np.save(vid_path, frames)
    kp_path = tmp_path / "kp.json"
    kp_serializable = {
        k: {
            "hilt": np.asarray(v["hilt"]).tolist(),
            "tip": np.asarray(v["tip"]).tolist(),
            "confidence": np.asarray(v["confidence"]).tolist(),
        }
        for k, v in _make_five_weapon_keypoints(t_cnt=6).items()
    }
    kp_path.write_text(json.dumps(kp_serializable), encoding="utf-8")
    bad_kernel_path = tmp_path / "zero_kernel.json"
    bad_kernel_path.write_text(
        json.dumps([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), encoding="utf-8"
    )

    cap = io.StringIO()
    with patch("sys.stdout", cap):
        rc = main_synapse(
            [
                "--json",
                "recon",
                "track-combat-weapons",
                "--video",
                str(vid_path),
                "--keypoints-json",
                str(kp_path),
                "--blur-kernel-json",
                str(bad_kernel_path),
                "--output",
                str(tmp_path / "bad_out"),
            ]
        )
    assert rc == int(ExitCode.CONTRACT_ERROR)
    err_payload = json.loads(cap.getvalue().strip())
    assert err_payload["exit_code"] == 10


def test_combat_tracking_cross_180_quaternion_continuity() -> None:
    """PLAN-0425 REV-425R-08/09: weapon swing crossing 180 deg & Shepperd branch unwraps before C2."""
    t_cnt = 12
    frames = np.zeros((t_cnt, 16, 16, 3), dtype=np.uint8)
    angles_rad = np.radians(np.linspace(150.0, 260.0, t_cnt, dtype=np.float64))
    hilt = np.tile(np.array([[0.0, 1.1, 0.0]], dtype=np.float32), (t_cnt, 1))
    tip = hilt + np.stack(
        [
            0.85 * np.sin(angles_rad),
            np.zeros(t_cnt, dtype=np.float64),
            0.85 * np.cos(angles_rad),
        ],
        axis=1,
    ).astype(np.float32)

    # Confirm raw per-frame Shepperd extraction hits a sign flip across the 240 deg trace==0 boundary
    raw_quats = np.stack(
        [
            _rot_matrix_to_quat_xyzw(_basis_from_segment(hilt[i], tip[i]).astype(np.float64))
            for i in range(t_cnt)
        ],
        axis=0,
    )
    assert float(np.min(np.sum(raw_quats[1:] * raw_quats[:-1], axis=-1))) < -0.9

    # Spy aether_anim.sample_subframe_c2_continuous to verify unwrapped quats are fed in
    captured_seqs: list[np.ndarray] = []

    class _SpyAetherAnim:
        def sample_subframe_c2_continuous(
            self,
            seq: list[dict[str, object]],
            t_sec: float,
        ) -> tuple[list[float], list[float]]:
            qs = np.asarray([item["rotation"] for item in seq], dtype=np.float64)
            if not captured_seqs:
                captured_seqs.append(qs)
            ts = np.asarray([float(item["time_sec"]) for item in seq], dtype=np.float64)  # type: ignore[arg-type]
            ps = np.asarray([item["position"] for item in seq], dtype=np.float64)
            idx1 = int(np.searchsorted(ts, t_sec, side="right"))
            idx0 = max(0, idx1 - 1)
            idx1 = min(len(ts) - 1, idx1)
            denom = max(float(ts[idx1] - ts[idx0]), 1e-8)
            alpha = max(0.0, min(1.0, (t_sec - float(ts[idx0])) / denom)) if idx1 != idx0 else 0.0
            # Deliberately do linear interpolation WITHOUT per-pair flip:
            # only succeeds if input seq was already unwrapped!
            qm = (1.0 - alpha) * qs[idx0] + alpha * qs[idx1]
            qm = qm / max(float(np.linalg.norm(qm)), 1e-8)
            pm = (1.0 - alpha) * ps[idx0] + alpha * ps[idx1]
            return pm.tolist(), qm.tolist()

    kp = {"sword": {"hilt": hilt, "tip": tip, "confidence": np.ones(t_cnt, dtype=np.float32)}}
    with patch("synapse.mocap.combat_tracking.get_aether_animation", return_value=_SpyAetherAnim()):
        res_c2 = estimate_multi_weapon_6dof(
            frames,
            kp,
            weapon_kinds=["sword"],
            fps=60.0,
            subframe_factor=2,
        )

    assert len(captured_seqs) == 1
    fed_quats = captured_seqs[0]
    fed_dots = np.sum(fed_quats[1:] * fed_quats[:-1], axis=-1)
    assert float(np.min(fed_dots)) >= 0.9, (
        f"Expected unwrapped quaternion sequence fed into C2 sampler, got min_dot={float(np.min(fed_dots)):.6f}"
    )

    track_c2 = res_c2.tracks["sword"]
    assert track_c2.is_continuous is True
    assert track_c2.max_angular_jump_deg < 10.0
    np.testing.assert_allclose(np.linalg.det(track_c2.poses_se3[:, :3, :3]), 1.0, atol=1e-4)
    for k in range(t_cnt):
        np.testing.assert_allclose(
            track_c2.poses_se3[2 * k, :3, :3],
            _basis_from_segment(hilt[k], tip[k]),
            atol=1e-4,
        )

    # Also verify cross-180 deg (170 -> 190 deg) on CPU fallback path
    ang_180 = np.radians(np.linspace(170.0, 190.0, 10, dtype=np.float64))
    hilt_180 = np.tile(np.array([[0.0, 1.1, 0.0]], dtype=np.float32), (10, 1))
    tip_180 = hilt_180 + np.stack(
        [0.85 * np.sin(ang_180), np.zeros(10, dtype=np.float64), 0.85 * np.cos(ang_180)],
        axis=1,
    ).astype(np.float32)
    with patch("synapse.mocap.combat_tracking.get_aether_animation", return_value=None):
        res_cpu = estimate_multi_weapon_6dof(
            np.zeros((10, 16, 16, 3), dtype=np.uint8),
            {
                "sword": {
                    "hilt": hilt_180,
                    "tip": tip_180,
                    "confidence": np.ones(10, dtype=np.float32),
                }
            },
            weapon_kinds=["sword"],
            fps=60.0,
            subframe_factor=2,
        )
    assert res_cpu.tracks["sword"].is_continuous is True
    assert res_cpu.tracks["sword"].max_angular_jump_deg < 3.0

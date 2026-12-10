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

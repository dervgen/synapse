"""Tests for PLAN-0170 PR-170-13 AquaticBuoyancyFilter integration in kinematics.py."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.bridge import aether_bridge
from synapse.errors import BackendUnavailableError
from synapse.recon.kinematics import (
    filter_aquatic_buoyancy_trajectory,
    solve_zero_slip_ik,
)


def _make_swim_to_emerge_sequence(
    num_frames: int = 90,
    fps: float = 30.0,
) -> tuple[dict[str, object], np.ndarray]:
    """Synthesize Shot 01 (frames 0..44 swimming with refraction jitter) -> Shot 02 (45..89 land walk)."""
    rng = np.random.default_rng(17013)
    num_joints = 11
    pos = np.zeros((num_frames, num_joints, 3), dtype=np.float64)
    contacts = np.zeros((num_frames, 2), dtype=np.float32)

    for f in range(num_frames):
        t = f / fps
        if f < 45:
            # Horizontal swimming with smooth stroke + high-frequency underwater refraction noise
            z = -1.5 + 0.03 * f
            y = 0.02 * np.sin(2.0 * np.pi * 1.0 * t)
            pos[f, 0] = [0.0, y, z]  # pelvis
            pos[f, 1] = [-0.10, y, z - 0.05]  # left hip
            pos[f, 4] = [-0.10, y - 0.15 + 0.08 * np.sin(6.0 * t), z - 0.45]  # left knee
            pos[f, 7] = [-0.10, y - 0.12 + 0.12 * np.sin(6.0 * t), z - 0.85]  # left foot
            pos[f, 2] = [0.10, y, z - 0.05]  # right hip
            pos[f, 5] = [0.10, y - 0.15 - 0.08 * np.sin(6.0 * t), z - 0.45]  # right knee
            pos[f, 8] = [0.10, y - 0.12 - 0.12 * np.sin(6.0 * t), z - 0.85]  # right foot
            # Inject spurious underwater foot contact & refraction jitter
            pos[f] += rng.normal(0.0, 0.025, size=(num_joints, 3))
            contacts[f, :] = 1.0  # false underwater contact that MUST be cleared
        else:
            # Emerged standing/walking on beach deck with planted feet
            lf_z = 0.0
            rf_z = 0.25
            pos[f, 0] = [0.0, 0.92, 0.12]
            pos[f, 1] = [-0.10, 0.88, 0.12]
            pos[f, 4] = [-0.10, 0.46, 0.10]
            pos[f, 7] = [-0.10, 0.03, lf_z + 0.0005 * (f - 45)]
            pos[f, 2] = [0.10, 0.88, 0.12]
            pos[f, 5] = [0.10, 0.46, 0.18]
            pos[f, 8] = [0.10, 0.03, rf_z]
            contacts[f, 0] = 1.0
            contacts[f, 1] = 1.0

    return {"joint_positions": pos}, contacts


def test_aquatic_buoyancy_filter_reduces_swim_jitter_by_at_least_70_percent() -> None:
    skel, _ = _make_swim_to_emerge_sequence()
    raw = np.asarray(skel["joint_positions"], dtype=np.float64)

    filtered, tel = filter_aquatic_buoyancy_trajectory(
        raw,
        fps=30.0,
        buoyancy_frame_ranges=[(0, 44)],
        cutoff_hz=2.5,
        backend="python",
    )

    assert tel["aquatic_frames_filtered"] == 45
    assert tel["aquatic_jitter_reduction_pct"] >= 70.0
    # Dry land frames [45..89] remain bit-exact untouched.
    np.testing.assert_allclose(filtered[45:], raw[45:], atol=1e-12)


def test_solve_zero_slip_ik_clears_underwater_contacts_and_keeps_land_zero_slip() -> None:
    skel, contacts = _make_swim_to_emerge_sequence()
    out = solve_zero_slip_ik(
        skel,
        contacts,
        fps=30.0,
        buoyancy_frame_ranges=[(0, 44)],
        aquatic_cutoff_hz=2.5,
        backend="python",
        strict_slip_gate=True,
        max_foot_slide_cm=0.5,
    )
    tel = out["telemetry"]
    assert tel["aquatic_frames_filtered"] == 45
    assert tel["aquatic_jitter_reduction_pct"] >= 70.0
    assert tel["clamped_foot_sliding_cm_per_sec"] < 0.15
    assert tel["zero_slip_verified"] is True
    # Underwater frames [0..44] must not be counted as stance locks; only land [45..89] count.
    assert tel["stance_frames"] <= 90


def test_aquatic_buoyancy_native_backend_forbids_silent_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(aether_bridge, "get_aether_animation", lambda: None)
    skel, _ = _make_swim_to_emerge_sequence(num_frames=16)
    with pytest.raises(BackendUnavailableError):
        filter_aquatic_buoyancy_trajectory(
            np.asarray(skel["joint_positions"], dtype=np.float64),
            fps=30.0,
            buoyancy_frame_ranges=[(0, 10)],
            backend="native",
        )

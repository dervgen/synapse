"""Tests for PLAN-0170 PR-170-14 PropSurfaceContactIK, NEG-170-03 gate, and 3D finger grasp Pins."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.errors import ContractValidationError
from synapse.physics.skeleton_recovery import recover_hand_towel_grasp_pins
from synapse.recon.tactile_solver import (
    solve_seat_surface_contact_ik,
    solve_towel_wipe_surface_offset_ik,
    validate_surface_penetration_gate,
)


def _make_flat_surface(
    y_level: float,
    nx: int = 10,
    nz: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-0.5, 0.5, nx, dtype=np.float32)
    zs = np.linspace(-0.5, 0.5, nz, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    pts = np.stack([gx.ravel(), np.full(gx.size, y_level, dtype=np.float32), gz.ravel()], axis=-1)
    norms = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (pts.shape[0], 1))
    return pts, norms


def test_seat_surface_contact_ik_under_3mm_and_neg17003_blocks_5mm_penetration() -> None:
    seat_pts, seat_norms = _make_flat_surface(y_level=0.42)
    t = 40
    # Raw noisy mocap pelvis hovering +12 mm and penetrating -8 mm into beach chair sling
    raw_pelvis = np.zeros((t, 3), dtype=np.float32)
    raw_pelvis[:, 1] = 0.42 + np.linspace(-0.008, 0.012, t, dtype=np.float32)

    res = solve_seat_surface_contact_ik(
        raw_pelvis,
        seat_pts,
        seat_norms,
        target_offset_m=0.0,
        max_error_mm=3.0,
        backend="python",
    )
    assert res.max_contact_error_mm < 3.0
    assert res.max_penetration_mm <= 0.1
    assert validate_surface_penetration_gate(res.corrected_pelvis, seat_pts, seat_norms) <= 0.1

    # NEG-170-03: inject 5 mm seat penetration -> MUST be 100% intercepted!
    bad_pelvis = res.corrected_pelvis.copy()
    bad_pelvis[10, 1] -= 0.005
    with pytest.raises(ContractValidationError, match="NEG-170-03"):
        validate_surface_penetration_gate(bad_pelvis, seat_pts, seat_norms, max_penetration_mm=1.0)


def test_towel_wipe_surface_offset_ik_maintains_4_to_6mm_zero_penetration() -> None:
    skin_pts, skin_norms = _make_flat_surface(y_level=0.90)
    t = 50
    hands = np.zeros((t, 3), dtype=np.float32)
    hands[:, 0] = np.linspace(-0.20, 0.20, t, dtype=np.float32)
    # Raw mocap hand dips -4 mm inside forearm skin and lifts +15 mm away
    hands[:, 1] = 0.90 + np.sin(np.linspace(0.0, 6.0, t, dtype=np.float32)) * 0.010

    res = solve_towel_wipe_surface_offset_ik(
        hands,
        skin_pts,
        skin_norms,
        target_offset_mm=5.0,
        min_offset_mm=3.5,
        max_offset_mm=6.5,
        backend="python",
    )
    assert res.penetration_frames == 0
    assert res.min_clearance_mm >= 3.5 - 1e-3
    assert res.max_clearance_mm <= 6.5 + 1e-3
    assert validate_surface_penetration_gate(res.corrected_hands, skin_pts, skin_norms) == 0.0


def test_recover_hand_towel_grasp_pins_zero_slip_and_opposing_pinch() -> None:
    t = 30
    lh = np.stack(
        [
            np.linspace(-0.18, -0.05, t),
            np.full(t, 0.95),
            np.sin(np.linspace(0.0, 3.0, t)) * 0.08,
        ],
        axis=-1,
    ).astype(np.float32)
    rh = lh + np.array([0.28, 0.0, 0.0], dtype=np.float32)

    grasp = recover_hand_towel_grasp_pins(lh, rh, towel_thickness_m=0.005)
    assert grasp.left_fingertips.shape == (t, 5, 3)
    assert grasp.right_fingertips.shape == (t, 5, 3)
    assert grasp.max_pin_slip_mm < 1e-3
    # Thumb sits below towel (-half_thick) and index sits above towel (+half_thick)
    assert float(np.mean(grasp.left_fingertips[:, 1, 1] - grasp.left_fingertips[:, 0, 1])) > 0.004

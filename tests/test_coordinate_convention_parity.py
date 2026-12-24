"""Cross-language coordinate convention parity tests for Synapse (PLAN-0298)."""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest
from synapse.errors import ContractValidationError
from synapse.render_core import coord_bridge
from synapse.render_core.camera_math import (
    look_at,
    ortho_projection_rh_zo,
    perspective_projection_rh_zo,
)
from synapse.render_core.coord_bridge import (
    CANONICAL_COORDINATE_CONVENTION,
    blender_zup_to_canonical,
    canonical_to_blender_zup,
    canonical_w2c_to_opencv,
    is_right_handed_basis,
    opencv_w2c_to_canonical,
)

_HAS_AETHER_COORD = importlib.util.find_spec("aether") is not None


def test_canonical_convention_metadata() -> None:
    assert CANONICAL_COORDINATE_CONVENTION == {
        "handedness": "RightHanded",
        "up": "+Y",
        "forward": "-Z",
        "unit": "meter",
    }


def test_look_at_matches_golden_rh_neg_z_forward() -> None:
    # Golden vector: eye=(0, 2, 5), target=(0, 0, 0), up=(0, 1, 0)
    view = look_at(np.array([0.0, 2.0, 5.0]), np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert view.shape == (4, 4)
    assert math.isclose(float(np.linalg.det(view[:3, :3])), 1.0, abs_tol=1e-9)
    assert is_right_handed_basis(view[:3, :3])

    # Origin must project onto the negative Z axis in camera space (in front of camera).
    origin_cam = view @ np.array([0.0, 0.0, 0.0, 1.0])
    assert abs(origin_cam[0]) < 1e-12
    assert abs(origin_cam[1]) < 1e-12
    assert math.isclose(float(origin_cam[2]), -math.sqrt(29.0), rel_tol=1e-12)


def test_perspective_projection_rh_zo_maps_near_zero_far_one() -> None:
    proj = perspective_projection_rh_zo(
        fov_deg=90.0, width=1600, height=900, z_near=0.1, z_far=100.0
    )
    assert proj.shape == (4, 4)

    # Point on near plane at z = -0.1 maps to NDC z = 0.0
    p_near = proj @ np.array([0.0, 0.0, -0.1, 1.0])
    assert math.isclose(float(p_near[2] / p_near[3]), 0.0, abs_tol=1e-12)

    # Point on far plane at z = -100.0 maps to NDC z = 1.0
    p_far = proj @ np.array([0.0, 0.0, -100.0, 1.0])
    assert math.isclose(float(p_far[2] / p_far[3]), 1.0, abs_tol=1e-12)

    # Mid-frustum point z = -10.0 maps strictly inside (0, 1)
    p_mid = proj @ np.array([0.0, 0.0, -10.0, 1.0])
    z_mid = float(p_mid[2] / p_mid[3])
    assert 0.0 < z_mid < 1.0


def test_ortho_projection_rh_zo_maps_near_zero_far_one() -> None:
    ortho = ortho_projection_rh_zo(-2.0, 2.0, -1.0, 1.0, z_near=0.5, z_far=50.5)
    assert ortho.shape == (4, 4)
    p_near = ortho @ np.array([0.0, 0.0, -0.5, 1.0])
    p_far = ortho @ np.array([0.0, 0.0, -50.5, 1.0])
    assert math.isclose(float(p_near[2]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(p_far[2]), 1.0, abs_tol=1e-12)


@pytest.mark.skipif(not _HAS_AETHER_COORD, reason="aether-py>=0.50.1 required")
def test_opencv_bridge_preserves_handedness_and_roundtrips() -> None:
    basis = coord_bridge.OPENCV_TO_CANONICAL_BASIS
    assert not basis.flags.writeable
    assert math.isclose(float(np.linalg.det(basis)), 1.0, abs_tol=1e-12)
    w2c_canon = look_at(np.array([2.0, 1.0, 4.0]), np.array([0.0, 0.0, 0.0]))
    w2c_cv = canonical_w2c_to_opencv(w2c_canon)
    assert is_right_handed_basis(w2c_cv[:3, :3])
    # Point at origin sits at +Z in OpenCV camera coordinates.
    origin_cv = w2c_cv @ np.array([0.0, 0.0, 0.0, 1.0])
    assert origin_cv[2] > 0.0
    # Roundtrip back to canonical is exact.
    assert np.allclose(opencv_w2c_to_canonical(w2c_cv), w2c_canon, atol=1e-12)


@pytest.mark.skipif(not _HAS_AETHER_COORD, reason="aether-py>=0.50.1 required")
def test_blender_zup_bridge_preserves_handedness_and_roundtrips() -> None:
    basis = coord_bridge.BLENDER_ZUP_TO_CANONICAL_BASIS
    assert not basis.flags.writeable
    assert math.isclose(float(np.linalg.det(basis)), 1.0, abs_tol=1e-12)
    # Blender +Z Up -> Canonical +Y Up; Blender +Y Forward -> Canonical -Z Forward.
    pts_blender = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_canon = blender_zup_to_canonical(pts_blender)
    expected = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(pts_canon, expected, atol=1e-12)
    assert np.allclose(canonical_to_blender_zup(pts_canon), pts_blender, atol=1e-12)

    # 4x4 transform roundtrip preserves det = +1.
    xform = np.eye(4, dtype=np.float64)
    xform[:3, 3] = [1.0, 2.0, 3.0]
    xform_c = blender_zup_to_canonical(xform)
    assert is_right_handed_basis(xform_c[:3, :3])
    assert np.allclose(xform_c[:3, 3], [1.0, 3.0, -2.0], atol=1e-12)
    assert np.allclose(canonical_to_blender_zup(xform_c), xform, atol=1e-12)


def test_rh_zo_rejects_invalid_frustum() -> None:
    with pytest.raises(ContractValidationError):
        perspective_projection_rh_zo(0.0, 100, 100)
    with pytest.raises(ContractValidationError):
        perspective_projection_rh_zo(60.0, 100, 100, z_near=10.0, z_far=5.0)
    with pytest.raises(ContractValidationError):
        ortho_projection_rh_zo(1.0, 1.0, -1.0, 1.0)


def test_neg_315_02_coord_bridge_delegates_to_aether_coord() -> None:
    """NEG-315-02: coord_bridge.py must contain zero hand-rolled basis matrices."""
    from pathlib import Path

    src = (
        Path(__file__).resolve().parent.parent
        / "python"
        / "synapse"
        / "render_core"
        / "coord_bridge.py"
    ).read_text(encoding="utf-8")
    assert "with_coord_system" in src, (
        "coord_bridge must delegate to aether.coord.with_coord_system"
    )
    assert "np.diag([1.0, -1.0, -1.0])" not in src, "NEG-315-02: hand-rolled OpenCV basis forbidden"
    assert "[0.0, 0.0, 1.0]" not in src, "NEG-315-02: hand-rolled Blender Z-Up basis forbidden"

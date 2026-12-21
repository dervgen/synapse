"""Centralized boundary coordinate-system conversions for Synapse (PLAN-0298).

Canonical DervGen world and camera convention
(``all-overview/architecture/coordinate-system-standards.md``):
  - Right-handed Cartesian frame
  - +X Right, +Y Up, -Z Forward
  - 1.0 unit = 1.0 meter
  - CCW front-face winding, [0, 1] clip depth

All conversions between external CV/DCC coordinate frames (OpenCV/COLMAP
``+X Right, +Y Down, +Z Forward`` and Blender ``+X Right, +Y Forward, +Z Up``)
and the canonical DervGen frame MUST pass through this module rather than
duplicating ad-hoc sign flips in downstream pipelines.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from synapse.errors import ContractValidationError

CANONICAL_COORDINATE_CONVENTION: Final[dict[str, str]] = {
    "handedness": "RightHanded",
    "up": "+Y",
    "forward": "-Z",
    "unit": "meter",
}

# Proper right-handed basis change (det = +1): OpenCV (+X Right, +Y Down, +Z Fwd)
# <-> Canonical (+X Right, +Y Up, -Z Fwd). Self-inverse: B @ B = I.
OPENCV_TO_CANONICAL_BASIS: Final[np.ndarray] = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

# Proper right-handed basis change (det = +1): Blender (+X Right, +Y Fwd, +Z Up)
# -> Canonical (+X Right, +Y Up, -Z Fwd): (x, y, z)_blender -> (x, z, -y)_canonical.
BLENDER_ZUP_TO_CANONICAL_BASIS: Final[np.ndarray] = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

CANONICAL_TO_BLENDER_ZUP_BASIS: Final[np.ndarray] = BLENDER_ZUP_TO_CANONICAL_BASIS.T.copy()


def _validate_matrix_4x4(mat: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ContractValidationError(
            f"{name} must have shape (4, 4), got {arr.shape}.",
            agent_fix_hint=f"Pass a finite (4, 4) float matrix for {name}.",
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ContractValidationError(
            f"{name} must contain finite entries.",
            agent_fix_hint=f"Remove NaN/Inf values from {name}.",
        )
    return arr


def is_right_handed_basis(rot3: np.ndarray, *, tol: float = 1e-6) -> bool:
    """Return True iff ``rot3`` is a proper right-handed 3x3 basis with det > 0."""
    arr = np.asarray(rot3, dtype=np.float64)
    if arr.shape != (3, 3) or not bool(np.all(np.isfinite(arr))):
        return False
    return float(np.linalg.det(arr)) > tol


def opencv_w2c_to_canonical(w2c_opencv: np.ndarray) -> np.ndarray:
    """Convert a 4x4 world-to-camera matrix from OpenCV camera axes (+Y Down, +Z Fwd)
    to canonical DervGen camera axes (+Y Up, -Z Fwd) while keeping world coords unchanged.

    Left-multiplies the camera-space rows by ``diag(1, -1, -1, 1)`` (det = +1).
    """
    m = _validate_matrix_4x4(w2c_opencv, "w2c_opencv").copy()
    m[1, :] = -m[1, :]
    m[2, :] = -m[2, :]
    return m


def canonical_w2c_to_opencv(w2c_canonical: np.ndarray) -> np.ndarray:
    """Convert a 4x4 world-to-camera matrix from canonical DervGen camera axes
    (+Y Up, -Z Fwd) to OpenCV camera axes (+Y Down, +Z Fwd).
    """
    return opencv_w2c_to_canonical(w2c_canonical)


def blender_zup_to_canonical(data: np.ndarray) -> np.ndarray:
    """Convert 3D points ``(..., 3)`` or a ``(4, 4)`` world transform from Blender
    Z-Up (``+X Right, +Y Forward, +Z Up``) to canonical DervGen Y-Up
    (``+X Right, +Y Up, -Z Forward``) via a proper rotation (det = +1).
    """
    arr = np.asarray(data, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ContractValidationError(
            "blender_zup_to_canonical expects finite numeric input.",
            agent_fix_hint="Remove NaN/Inf values before converting coordinates.",
        )
    if arr.shape == (4, 4):
        b4 = np.eye(4, dtype=np.float64)
        b4[:3, :3] = BLENDER_ZUP_TO_CANONICAL_BASIS
        return b4 @ arr @ b4.T
    if arr.ndim >= 1 and arr.shape[-1] == 3:
        return arr @ BLENDER_ZUP_TO_CANONICAL_BASIS.T
    raise ContractValidationError(
        f"blender_zup_to_canonical expects shape (..., 3) or (4, 4), got {arr.shape}.",
        agent_fix_hint="Pass 3D vectors (..., 3) or a 4x4 homogeneous transform matrix.",
    )


def canonical_to_blender_zup(data: np.ndarray) -> np.ndarray:
    """Inverse of :func:`blender_zup_to_canonical` (det = +1)."""
    arr = np.asarray(data, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ContractValidationError(
            "canonical_to_blender_zup expects finite numeric input.",
            agent_fix_hint="Remove NaN/Inf values before converting coordinates.",
        )
    if arr.shape == (4, 4):
        b4 = np.eye(4, dtype=np.float64)
        b4[:3, :3] = CANONICAL_TO_BLENDER_ZUP_BASIS
        return b4 @ arr @ b4.T
    if arr.ndim >= 1 and arr.shape[-1] == 3:
        return arr @ CANONICAL_TO_BLENDER_ZUP_BASIS.T
    raise ContractValidationError(
        f"canonical_to_blender_zup expects shape (..., 3) or (4, 4), got {arr.shape}.",
        agent_fix_hint="Pass 3D vectors (..., 3) or a 4x4 homogeneous transform matrix.",
    )

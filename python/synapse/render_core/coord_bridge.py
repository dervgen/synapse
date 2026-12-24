"""Centralized boundary coordinate-system conversions for Synapse (PLAN-0298 / RFC 0160).

Canonical DervGen world and camera convention
(``all-overview/architecture/coordinate-system-standards.md``):
  - Right-handed Cartesian frame
  - +X Right, +Y Up, -Z Forward
  - 1.0 unit = 1.0 meter
  - CCW front-face winding, [0, 1] clip depth

All conversions between external CV/DCC coordinate frames (OpenCV/COLMAP
``+X Right, +Y Down, +Z Forward`` and Blender ``+X Right, +Y Forward, +Z Up``)
and the canonical DervGen frame delegate strictly to ``aether.coord.with_coord_system``
(RFC 0160 ``DEC-0160-01`` / ``NEG-315-02`` — zero hand-rolled basis matrices).
"""

from __future__ import annotations

import functools
import importlib
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from synapse.errors import ContractValidationError

if TYPE_CHECKING:
    OPENCV_TO_CANONICAL_BASIS: NDArray[np.float64]
    BLENDER_ZUP_TO_CANONICAL_BASIS: NDArray[np.float64]
    CANONICAL_TO_BLENDER_ZUP_BASIS: NDArray[np.float64]

__all__ = [
    "BLENDER_ZUP_TO_CANONICAL_BASIS",
    "CANONICAL_COORDINATE_CONVENTION",
    "CANONICAL_TO_BLENDER_ZUP_BASIS",
    "OPENCV_TO_CANONICAL_BASIS",
    "blender_zup_to_canonical",
    "canonical_to_blender_zup",
    "canonical_w2c_to_opencv",
    "get_blender_zup_to_canonical_basis",
    "get_opencv_to_canonical_basis",
    "is_right_handed_basis",
    "opencv_w2c_to_canonical",
]

CANONICAL_COORDINATE_CONVENTION: Final[dict[str, str]] = {
    "handedness": "RightHanded",
    "up": "+Y",
    "forward": "-Z",
    "unit": "meter",
}


def _require_aether_coord() -> Any:
    """Lazy-import ``aether.coord`` (zero cold-import native overhead, Fail-Closed)."""
    try:
        return importlib.import_module("aether.coord")
    except Exception as exc:
        raise ContractValidationError(
            f"aether.coord is required for boundary coordinate conversion: {exc}",
            agent_fix_hint="Install aether-py>=0.50.1 from https://pypi.dervgen.com/simple/.",
        ) from exc


@functools.lru_cache(maxsize=8)
def _basis_matrix_from_aether(preset_name: str) -> NDArray[np.float64]:
    """Query and cache the read-only 3x3 orthogonal basis from ``aether.coord.with_coord_system``."""
    ac = _require_aether_coord()
    preset = getattr(ac.Preset, preset_name)
    with ac.with_coord_system(preset) as cf:
        basis = np.asarray(cf.convention.basis_rows, dtype=np.float64).reshape((3, 3)).copy()
    basis.flags.writeable = False
    return basis


@functools.lru_cache(maxsize=8)
def _basis_matrix_4x4_from_aether(
    preset_name: str, *, transpose: bool = False
) -> NDArray[np.float64]:
    """Cached read-only 4x4 homogeneous basis matrix derived from ``aether.coord``."""
    basis = _basis_matrix_from_aether(preset_name)
    b4 = np.eye(4, dtype=np.float64)
    b4[:3, :3] = basis.T if transpose else basis
    b4.flags.writeable = False
    return b4


def get_opencv_to_canonical_basis() -> NDArray[np.float64]:
    """Return cached read-only 3x3 OpenCV -> Canonical orthogonal basis from ``aether.coord``."""
    return _basis_matrix_from_aether("OPENCV")


def get_blender_zup_to_canonical_basis() -> NDArray[np.float64]:
    """Return cached read-only 3x3 Blender Z-Up -> Canonical orthogonal basis from ``aether.coord``."""
    return _basis_matrix_from_aether("BLENDER_Z_UP")


def __getattr__(name: str) -> Any:
    if name == "OPENCV_TO_CANONICAL_BASIS":
        return get_opencv_to_canonical_basis()
    if name == "BLENDER_ZUP_TO_CANONICAL_BASIS":
        return get_blender_zup_to_canonical_basis()
    if name == "CANONICAL_TO_BLENDER_ZUP_BASIS":
        inv = get_blender_zup_to_canonical_basis().T.copy()
        inv.flags.writeable = False
        return inv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _validate_matrix_4x4(mat: np.ndarray[Any, Any], name: str) -> NDArray[np.float64]:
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


def is_right_handed_basis(rot3: np.ndarray[Any, Any], *, tol: float = 1e-6) -> bool:
    """Return True iff ``rot3`` is a proper right-handed 3x3 basis with det > 0."""
    arr = np.asarray(rot3, dtype=np.float64)
    if arr.shape != (3, 3) or not bool(np.all(np.isfinite(arr))):
        return False
    return float(np.linalg.det(arr)) > tol


def opencv_w2c_to_canonical(w2c_opencv: np.ndarray[Any, Any]) -> NDArray[np.float64]:
    """Convert a 4x4 world-to-camera matrix from OpenCV camera axes (+Y Down, +Z Fwd)
    to canonical DervGen camera axes (+Y Up, -Z Fwd) via ``aether.coord.with_coord_system``.
    """
    m = _validate_matrix_4x4(w2c_opencv, "w2c_opencv")
    b4 = _basis_matrix_4x4_from_aether("OPENCV", transpose=False)
    return np.asarray(b4 @ m, dtype=np.float64)


def canonical_w2c_to_opencv(w2c_canonical: np.ndarray[Any, Any]) -> NDArray[np.float64]:
    """Convert a 4x4 world-to-camera matrix from canonical DervGen camera axes
    (+Y Up, -Z Fwd) to OpenCV camera axes (+Y Down, +Z Fwd) via ``aether.coord``.
    """
    m = _validate_matrix_4x4(w2c_canonical, "w2c_canonical")
    b4 = _basis_matrix_4x4_from_aether("OPENCV", transpose=True)
    return np.asarray(b4 @ m, dtype=np.float64)


def _convert_blender_zup(
    data: np.ndarray[Any, Any], *, to_canonical: bool, fn_name: str
) -> NDArray[np.float64]:
    arr = np.asarray(data, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ContractValidationError(
            f"{fn_name} expects finite numeric input.",
            agent_fix_hint="Remove NaN/Inf values before converting coordinates.",
        )
    if arr.shape == (4, 4):
        b4 = _basis_matrix_4x4_from_aether("BLENDER_Z_UP", transpose=not to_canonical)
        return np.asarray(b4 @ arr @ b4.T, dtype=np.float64)
    if arr.ndim >= 1 and arr.shape[-1] == 3:
        raw_basis = get_blender_zup_to_canonical_basis()
        basis = raw_basis if to_canonical else raw_basis.T
        return np.asarray(arr @ basis.T, dtype=np.float64)
    raise ContractValidationError(
        f"{fn_name} expects shape (..., 3) or (4, 4), got {arr.shape}.",
        agent_fix_hint="Pass 3D vectors (..., 3) or a 4x4 homogeneous transform matrix.",
    )


def blender_zup_to_canonical(data: np.ndarray[Any, Any]) -> NDArray[np.float64]:
    """Convert 3D points ``(..., 3)`` or a ``(4, 4)`` world transform from Blender
    Z-Up to canonical DervGen Y-Up via ``aether.coord.with_coord_system(Preset.BLENDER_Z_UP)``.
    """
    return _convert_blender_zup(data, to_canonical=True, fn_name="blender_zup_to_canonical")


def canonical_to_blender_zup(data: np.ndarray[Any, Any]) -> NDArray[np.float64]:
    """Inverse of :func:`blender_zup_to_canonical` via ``aether.coord.with_coord_system``."""
    return _convert_blender_zup(data, to_canonical=False, fn_name="canonical_to_blender_zup")

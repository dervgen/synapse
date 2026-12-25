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
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from synapse.errors import ContractValidationError, CoordConventionMismatchError

if TYPE_CHECKING:
    OPENCV_TO_CANONICAL_BASIS: NDArray[np.float64]
    BLENDER_ZUP_TO_CANONICAL_BASIS: NDArray[np.float64]
    CANONICAL_TO_BLENDER_ZUP_BASIS: NDArray[np.float64]

__all__ = [
    "BLENDER_ZUP_TO_CANONICAL_BASIS",
    "CANONICAL_COORDINATE_CONVENTION",
    "CANONICAL_TO_BLENDER_ZUP_BASIS",
    "OPENCV_TO_CANONICAL_BASIS",
    "CoordConvention",
    "CoordConventionMismatchError",
    "blender_zup_to_canonical",
    "canonical_to_blender_zup",
    "canonical_w2c_to_opencv",
    "convert_w2c_between_conventions",
    "get_blender_zup_to_canonical_basis",
    "get_opencv_to_canonical_basis",
    "is_right_handed_basis",
    "normalize_coord_convention",
    "opencv_w2c_to_canonical",
    "require_coord_convention",
    "to_aether_preset",
    "with_coord_system",
]


class CoordConvention(StrEnum):
    """Strongly-typed coordinate convention aligned 1:1 with ``aether.coord.Preset``."""

    DERVGEN_CANONICAL = "DERVGEN_CANONICAL"
    BLENDER_Z_UP = "BLENDER_Z_UP"
    UNREAL_LH_Z_UP_CM = "UNREAL_LH_Z_UP_CM"
    UNITY_LH_Y_UP = "UNITY_LH_Y_UP"
    OPENCV = "OPENCV"
    DIRECTX = "DIRECTX"
    WOW = "WOW"
    OPENUSD_DEFAULT_CM = "OPENUSD_DEFAULT_CM"
    VULKAN_NDC = "VULKAN_NDC"
    GLTF2_ASSET = "GLTF2_ASSET"


_CONVENTION_ALIASES: Final[dict[str, CoordConvention]] = {
    "DERVGEN_CANONICAL": CoordConvention.DERVGEN_CANONICAL,
    "DERVGENCANONICAL": CoordConvention.DERVGEN_CANONICAL,
    "CANONICAL": CoordConvention.DERVGEN_CANONICAL,
    "OPENGL_Y_UP": CoordConvention.DERVGEN_CANONICAL,
    "BLENDER_Z_UP": CoordConvention.BLENDER_Z_UP,
    "BLENDERZUP": CoordConvention.BLENDER_Z_UP,
    "UNREAL_LH_Z_UP_CM": CoordConvention.UNREAL_LH_Z_UP_CM,
    "UNREALLHZUPCM": CoordConvention.UNREAL_LH_Z_UP_CM,
    "UNITY_LH_Y_UP": CoordConvention.UNITY_LH_Y_UP,
    "UNITYLHYUP": CoordConvention.UNITY_LH_Y_UP,
    "OPENCV": CoordConvention.OPENCV,
    "OPENCV_Y_DOWN": CoordConvention.OPENCV,
    "COLMAP": CoordConvention.OPENCV,
    "DIRECTX": CoordConvention.DIRECTX,
    "WOW": CoordConvention.WOW,
    "OPENUSD_DEFAULT_CM": CoordConvention.OPENUSD_DEFAULT_CM,
    "OPENUSDDEFAULTCM": CoordConvention.OPENUSD_DEFAULT_CM,
    "VULKAN_NDC": CoordConvention.VULKAN_NDC,
    "VULKANNDC": CoordConvention.VULKAN_NDC,
    "GLTF2_ASSET": CoordConvention.GLTF2_ASSET,
    "GLTF2ASSET": CoordConvention.GLTF2_ASSET,
}


def normalize_coord_convention(convention: Any) -> CoordConvention:
    """Normalize a ``CoordConvention``, ``aether.coord.Preset``, ``CoordConventionV2``, or string."""
    if isinstance(convention, CoordConvention):
        return convention
    if hasattr(convention, "preset") and not isinstance(convention, (str, bytes)):
        convention = convention.preset
    if hasattr(convention, "name") and isinstance(convention.name, str):
        key = convention.name.strip().upper()
        if key in _CONVENTION_ALIASES:
            return _CONVENTION_ALIASES[key]
    if isinstance(convention, str):
        key = convention.strip().upper().replace("-", "_")
        if key in _CONVENTION_ALIASES:
            return _CONVENTION_ALIASES[key]
    raise ContractValidationError(
        f"Unsupported coordinate convention: {convention!r}.",
        agent_fix_hint=(
            "Pass a CoordConvention / aether.coord.Preset enum value such as "
            "CoordConvention.DERVGEN_CANONICAL or CoordConvention.OPENCV."
        ),
    )


def require_coord_convention(
    actual: Any,
    expected: Any = CoordConvention.DERVGEN_CANONICAL,
    *,
    consumer: str = "canonical exporter",
) -> CoordConvention:
    """Fail-closed guard enforcing exact coordinate convention match (NEG-311-03)."""
    act = normalize_coord_convention(actual)
    exp = normalize_coord_convention(expected)
    if act != exp:
        raise CoordConventionMismatchError(
            f"{consumer} requires coordinate convention {exp.value}, but received {act.value}.",
            expected_convention=exp.value,
            actual_convention=act.value,
            details={"consumer": consumer},
        )
    return act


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
            agent_fix_hint="Install aether-py>=0.55.0 from https://pypi.dervgen.com/simple/.",
        ) from exc


def to_aether_preset(convention: Any) -> Any:
    """Resolve a ``CoordConvention`` / preset / string to ``aether.coord.Preset``."""
    conv = normalize_coord_convention(convention)
    ac = _require_aether_coord()
    return getattr(ac.Preset, conv.value)


def with_coord_system(convention: Any) -> Any:
    """Boundary-only context manager delegating directly to ``aether.coord.with_coord_system``."""
    ac = _require_aether_coord()
    if hasattr(convention, "convention") and hasattr(convention, "to_canonical_point"):
        return ac.with_coord_system(convention)
    return ac.with_coord_system(to_aether_preset(convention))


@functools.lru_cache(maxsize=16)
def _basis_matrix_from_aether(preset_name: str) -> NDArray[np.float64]:
    """Query and cache the read-only 3x3 orthogonal basis from ``aether.coord.with_coord_system``."""
    ac = _require_aether_coord()
    preset = getattr(ac.Preset, preset_name)
    with ac.with_coord_system(preset) as cf:
        basis = np.asarray(cf.convention.basis_rows, dtype=np.float64).reshape((3, 3)).copy()
    basis.flags.writeable = False
    return basis


@functools.lru_cache(maxsize=16)
def _basis_matrix_4x4_from_aether(
    preset_name: str, *, transpose: bool = False
) -> NDArray[np.float64]:
    """Cached read-only 4x4 homogeneous basis matrix derived from ``aether.coord``."""
    basis = _basis_matrix_from_aether(preset_name)
    b4 = np.eye(4, dtype=np.float64)
    b4[:3, :3] = basis.T if transpose else basis
    b4.flags.writeable = False
    return b4


def convert_w2c_between_conventions(
    w2c: np.ndarray[Any, Any],
    source: Any,
    target: Any = CoordConvention.DERVGEN_CANONICAL,
    *,
    frame: Any = None,
) -> NDArray[np.float64]:
    """Convert a 4x4 world-to-camera matrix between camera axis conventions via ``aether.coord``.

    If ``frame`` (an ``aether.coord.CoordFrame`` yielded by ``with_coord_system(...)``) is
    supplied, validates that its preset matches the non-canonical endpoint and uses its
    basis rows directly.
    """
    m = _validate_matrix_4x4(w2c, "w2c")
    src = normalize_coord_convention(source)
    dst = normalize_coord_convention(target)
    if src == dst:
        return m.copy()

    if frame is not None:
        frame_conv = normalize_coord_convention(getattr(frame, "preset", frame.convention))
        basis = np.asarray(frame.convention.basis_rows, dtype=np.float64).reshape((3, 3))
        if src == frame_conv and dst == CoordConvention.DERVGEN_CANONICAL:
            b4 = np.eye(4, dtype=np.float64)
            b4[:3, :3] = basis
            return np.asarray(b4 @ m, dtype=np.float64)
        if src == CoordConvention.DERVGEN_CANONICAL and dst == frame_conv:
            b4 = np.eye(4, dtype=np.float64)
            b4[:3, :3] = basis.T
            return np.asarray(b4 @ m, dtype=np.float64)
        raise CoordConventionMismatchError(
            f"CoordFrame preset {frame_conv.value} does not match conversion "
            f"{src.value} -> {dst.value}.",
            expected_convention=src.value
            if dst == CoordConvention.DERVGEN_CANONICAL
            else dst.value,
            actual_convention=frame_conv.value,
        )

    cur = m
    if src != CoordConvention.DERVGEN_CANONICAL:
        b4_to_canon = _basis_matrix_4x4_from_aether(src.value, transpose=False)
        cur = np.asarray(b4_to_canon @ cur, dtype=np.float64)
    if dst != CoordConvention.DERVGEN_CANONICAL:
        b4_from_canon = _basis_matrix_4x4_from_aether(dst.value, transpose=True)
        cur = np.asarray(b4_from_canon @ cur, dtype=np.float64)
    return cur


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

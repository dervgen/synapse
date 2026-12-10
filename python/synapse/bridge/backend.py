# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Common backend interfaces and mock implementations for geometry & material ops."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.fgpp.schema import (
    MIN_CHARACTER_WHITEBOX_VERTICES,
    validate_whitebox_coarseness_floor,
)


class VgBackend(ABC):
    """Abstract interface for geometry / material operations.

    Every concrete backend must implement the five core methods below.
    """

    @abstractmethod
    def delight(
        self,
        albedo: np.ndarray,
        normal: np.ndarray,
        radiance: np.ndarray,
    ) -> np.ndarray:
        """Remove lighting from a radiance image using albedo and normals."""

    @abstractmethod
    def quad_remesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        target_faces: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Remesh a triangle soup into a quad-dominant mesh."""

    @abstractmethod
    def check_manifold(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
    ) -> bool:
        """Check whether a mesh is 2-manifold and watertight."""

    @abstractmethod
    def solve_zero_slip_ik(
        self,
        skeleton_data: dict[str, Any],
        foot_contacts: np.ndarray,
    ) -> dict[str, Any]:
        """Solve zero-slip inverse kinematics for foot contacts."""

    @abstractmethod
    def refine_pose_6dof(
        self,
        vertices: np.ndarray,
        target_points: np.ndarray,
    ) -> np.ndarray:
        """Estimate a rigid 6-DoF alignment transform."""


class MockVgBackend(VgBackend):
    """Mock backend returning passthrough / dummy values for testing."""

    def delight(
        self,
        albedo: np.ndarray,
        normal: np.ndarray,
        radiance: np.ndarray,
    ) -> np.ndarray:
        return albedo

    def quad_remesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        target_faces: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        return vertices, faces

    def check_manifold(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
    ) -> bool:
        return True

    def solve_zero_slip_ik(
        self,
        skeleton_data: dict[str, Any],
        foot_contacts: np.ndarray,
    ) -> dict[str, Any]:
        return skeleton_data

    def refine_pose_6dof(
        self,
        vertices: np.ndarray,
        target_points: np.ndarray,
    ) -> np.ndarray:
        return np.eye(4, dtype=np.float64)


# Tier-0 Registry: Tier 2 (synapse.recon) registers its concrete implementation
# to prevent upward architectural imports from Tier 0 to Tier 2.
_RECON_BACKEND_CLS: type[VgBackend] | None = None
_RECON_BACKEND_FACTORY: Callable[..., VgBackend] | None = None


def register_recon_backend(
    cls: type[VgBackend],
    factory: Callable[..., VgBackend] | None = None,
) -> None:
    """Register the production 3D reconstruction backend from Tier 2."""
    global _RECON_BACKEND_CLS, _RECON_BACKEND_FACTORY
    _RECON_BACKEND_CLS = cls
    _RECON_BACKEND_FACTORY = factory or cls


def get_recon_backend(mock: bool = False) -> VgBackend:
    """Obtain the registered reconstruction backend instance."""
    if mock or os.environ.get("SYNAPSE_VG_MOCK", "") == "1":
        return MockVgBackend()
    if _RECON_BACKEND_FACTORY is not None:
        try:
            return _RECON_BACKEND_FACTORY(mock=mock)
        except TypeError:
            return _RECON_BACKEND_FACTORY()
    from synapse.errors import BackendUnavailableError

    raise BackendUnavailableError(
        "No production 3D reconstruction backend registered. Import 'synapse.recon' or enable mock mode.",
        agent_fix_hint="Import synapse.recon or pass mock=True to use MockVgBackend.",
    )


def __getattr__(name: str) -> object:
    """Resolve registered Tier-2 backend symbols dynamically."""
    if name == "SynapseReconBackend":
        if _RECON_BACKEND_CLS is not None:
            return _RECON_BACKEND_CLS
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}. "
            "SynapseReconBackend is registered by 'synapse.recon'. "
            "Import 'synapse.recon' directly."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_VALID_DISTILLATION_TRACKS: frozenset[str] = frozenset(
    {
        "track_a",
        "track_a_caelum",
        "track_a_pathtracer",
        "track_b_whitebox",
        "track_c_gen3d",
    }
)


def enforce_distillation_geometry_gate(
    track: str,
    has_gen3d_highpoly: bool,
    vertex_count: int,
    has_articulated_limbs: bool,
    is_character: bool,
) -> None:
    """Enforce the Track-B whitebox anti-paradox geometry gate (RFC 0044 §4.1 & §4.4)."""
    if track not in _VALID_DISTILLATION_TRACKS:
        raise ContractValidationError(
            f"Unrecognized distillation track '{track}'. Allowed values: "
            f"{sorted(_VALID_DISTILLATION_TRACKS)}",
            agent_fix_hint=(
                "Pass a canonical track identifier ('track_a', 'track_a_caelum', "
                "'track_b_whitebox', or 'track_c_gen3d')."
            ),
        )

    if track != "track_b_whitebox":
        return

    if not has_gen3d_highpoly:
        raise ContractValidationError(
            "Track-B whitebox proxy must pass generative 3D "
            "reconstruction before texture back-projection",
            agent_fix_hint=(
                "Run foundary TRELLIS/Hunyuan3D reconstruction and "
                "quad_remesh before texture back-projection."
            ),
        )

    if is_character and not validate_whitebox_coarseness_floor(
        vertex_count, has_articulated_limbs, is_character
    ):
        raise ContractValidationError(
            f"Track-B character whitebox proxy failed coarseness floor: "
            f"vertex_count={vertex_count} "
            f"(min={MIN_CHARACTER_WHITEBOX_VERTICES}), "
            f"articulated_limbs={has_articulated_limbs}",
            agent_fix_hint=(
                "Run foundary TRELLIS/Hunyuan3D reconstruction and "
                "quad_remesh before texture back-projection."
            ),
        )


__all__ = [
    "MockVgBackend",
    "SynapseReconBackend",  # noqa: F822  # lazy via __getattr__
    "VgBackend",
    "enforce_distillation_geometry_gate",
    "get_recon_backend",
    "register_recon_backend",
]

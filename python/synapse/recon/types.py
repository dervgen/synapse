"""Data models and schemas for Video-to-3D Inverse Reconstruction & Asset Distillation.

Shared camera, mesh, and motion-capture schemas are hosted in :mod:`synapse.mocap.types`
and re-exported here for full backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from synapse.errors import CoordConventionMismatchError as CoordConventionMismatchError
from synapse.mocap.types import (
    CameraExtrinsics as CameraExtrinsics,
)
from synapse.mocap.types import (
    CameraTrajectory as CameraTrajectory,
)
from synapse.mocap.types import (
    FootContactInterval as FootContactInterval,
)
from synapse.mocap.types import (
    MeshGeometry as MeshGeometry,
)
from synapse.mocap.types import (
    MocapKinematics as MocapKinematics,
)
from synapse.mocap.types import (
    convert_camera_trajectory as convert_camera_trajectory,
)
from synapse.render_core.coord_bridge import CoordConvention as CoordConvention

__all__ = [
    "CameraExtrinsics",
    "CameraTrajectory",
    "CoordConvention",
    "CoordConventionMismatchError",
    "DelightResult",
    "FootContactInterval",
    "MeshGeometry",
    "MocapKinematics",
    "ReconResult",
    "convert_camera_trajectory",
]


@dataclass
class DelightResult:
    """Intrinsic material decomposition result.

    Attributes:
        albedo: Diffuse reflectance (base color), shape (H, W, 3).
        shading: Estimated irradiance / ambient shadow map, shape (H, W, 3) or (H, W, 1).
        specular: Estimated view-dependent specular reflection, shape (H, W, 3).
        ambient_sh: 2nd-order Spherical Harmonics lighting coefficients, shape (9, 3).
        delta_e_residual: Estimated CIELAB Delta-E shadow residual.
    """

    albedo: np.ndarray
    shading: np.ndarray
    specular: np.ndarray
    ambient_sh: np.ndarray
    delta_e_residual: float = 0.0


@dataclass
class ReconResult:
    """Consolidated result from the Stage 3 Inverse Reconstruction pipeline.

    Attributes:
        mesh: Reconstructed watertight/quad-dominant surface geometry.
        camera_trajectory: Solved 6-DoF camera extrinsics & scale.
        kinematics: Distilled kinematic mocap with zero-slip IK.
        delight: Intrinsic albedo decomposition.
        telemetry: Detailed metric telemetry dictionary.
    """

    mesh: MeshGeometry
    camera_trajectory: CameraTrajectory | None = None
    kinematics: MocapKinematics | None = None
    delight: DelightResult | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)

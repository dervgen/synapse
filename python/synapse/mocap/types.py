"""Core motion-capture, camera trajectory, and mesh data schemas (Tier-2 ``synapse.mocap`` SSOT).

Covers camera trajectories, mesh geometry, kinematic mocap with foot-planting IK,
and intrinsic material de-lighting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from synapse.errors import CoordConventionMismatchError
from synapse.render_core.coord_bridge import (
    CoordConvention,
    convert_w2c_between_conventions,
    normalize_coord_convention,
    require_coord_convention,
)


@dataclass
class CameraExtrinsics:
    """6-DoF camera extrinsics for a single frame.

    Attributes:
        frame: 0-indexed frame index.
        transform: 4x4 homogeneous transformation matrix [R | t] (world-to-camera).
        position: 3D camera position in world space (m).
        rotation_matrix: 3x3 rotation matrix in SO(3).
        yaw_rad: Camera yaw orientation in radians.
        convention: Explicit coordinate convention tag (or None for untagged legacy input).
    """

    frame: int
    transform: np.ndarray
    position: np.ndarray
    rotation_matrix: np.ndarray
    yaw_rad: float = 0.0
    convention: CoordConvention | None = None

    def __post_init__(self) -> None:
        if self.convention is not None:
            self.convention = normalize_coord_convention(self.convention)

    def to_dict(self) -> dict[str, Any]:
        """Serialize extrinsics to JSON-serializable dict."""
        payload: dict[str, Any] = {
            "frame": self.frame,
            "transform": self.transform.tolist(),
            "cam_pos_m": [round(float(x), 4) for x in self.position],
            "yaw_rad": round(float(self.yaw_rad), 4),
        }
        if self.convention is not None:
            payload["convention"] = self.convention.value
        return payload


@dataclass
class CameraTrajectory:
    """Solved 6-DoF camera trajectory across a video sequence.

    Attributes:
        frame_count: Number of frames in the sequence.
        intrinsics: Pinhole camera intrinsics (fx, fy, cx, cy).
        extrinsics: List of per-frame CameraExtrinsics.
        metric_scale: Estimated scale alignment factor (to 1:1 metric meters).
        ground_plane_normal: Estimated ground plane normal vector (3,).
        ground_height_m: Estimated ground plane elevation (m).
        reprojection_error_px: Average reprojection error in pixels.
        convention: Explicit :class:`CoordConvention` / ``aether.coord.Preset`` tag.
    """

    frame_count: int
    intrinsics: dict[str, float]
    extrinsics: list[CameraExtrinsics] = field(default_factory=list)
    metric_scale: float = 1.0
    ground_plane_normal: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float32)
    )
    ground_height_m: float = 0.0
    reprojection_error_px: float = 0.0
    convention: CoordConvention = CoordConvention.DERVGEN_CANONICAL

    def __post_init__(self) -> None:
        self.convention = normalize_coord_convention(self.convention)

    def require_convention(
        self,
        expected: CoordConvention | Any = CoordConvention.DERVGEN_CANONICAL,
        *,
        consumer: str = "canonical exporter",
    ) -> CameraTrajectory:
        """Fail-closed check ensuring this trajectory matches *expected* (NEG-311-03)."""
        require_coord_convention(self.convention, expected, consumer=consumer)
        return self

    def to_convention(
        self,
        target: CoordConvention | Any = CoordConvention.DERVGEN_CANONICAL,
        *,
        frame: Any = None,
    ) -> CameraTrajectory:
        """Convert this trajectory to *target* convention via ``aether.coord.with_coord_system``."""
        return convert_camera_trajectory(self, target=target, frame=frame)

    def to_dict(self) -> dict[str, Any]:
        """Serialize trajectory to JSON-compatible dictionary."""
        return {
            "frame_count": self.frame_count,
            "convention": self.convention.value,
            "intrinsics": self.intrinsics,
            "metric_scale_alignment": {
                "metric_scale": round(float(self.metric_scale), 4),
                "ground_plane_normal": [round(float(x), 4) for x in self.ground_plane_normal],
                "ground_height_m": round(float(self.ground_height_m), 4),
                "average_reprojection_error_px": round(float(self.reprojection_error_px), 4),
            },
            "extrinsics": [ext.to_dict() for ext in self.extrinsics],
        }


def convert_camera_trajectory(
    trajectory: CameraTrajectory,
    target: CoordConvention | Any = CoordConvention.DERVGEN_CANONICAL,
    *,
    frame: Any = None,
) -> CameraTrajectory:
    """Convert a :class:`CameraTrajectory` between coordinate conventions via ``aether.coord``."""
    src = normalize_coord_convention(trajectory.convention)
    dst = normalize_coord_convention(target)
    converted_exts: list[CameraExtrinsics] = []
    for ext in trajectory.extrinsics:
        w2c_src = np.asarray(ext.transform, dtype=np.float64).reshape(4, 4)
        w2c_dst = convert_w2c_between_conventions(w2c_src, src, dst, frame=frame)
        rot_dst = w2c_dst[:3, :3].copy()
        trans_dst = w2c_dst[:3, 3].copy()
        pos_dst = -(rot_dst.T @ trans_dst)
        # Forward optical axis in world space: -Z for canonical, +Z for OpenCV.
        fwd_local = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if dst == CoordConvention.OPENCV
            else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        )
        fwd_world = rot_dst.T @ fwd_local
        yaw = float(
            math.atan2(float(fwd_world[0]), float(fwd_world[2]))
            if dst == CoordConvention.OPENCV
            else math.atan2(-float(fwd_world[0]), -float(fwd_world[2]))
        )
        out_dtype = (
            ext.transform.dtype if np.issubdtype(ext.transform.dtype, np.floating) else np.float64
        )
        converted_exts.append(
            CameraExtrinsics(
                frame=ext.frame,
                transform=w2c_dst.astype(out_dtype),
                position=pos_dst.astype(
                    ext.position.dtype
                    if np.issubdtype(ext.position.dtype, np.floating)
                    else np.float64
                ),
                rotation_matrix=rot_dst.astype(
                    ext.rotation_matrix.dtype
                    if np.issubdtype(ext.rotation_matrix.dtype, np.floating)
                    else np.float64
                ),
                yaw_rad=yaw,
                convention=dst,
            )
        )

    return CameraTrajectory(
        frame_count=trajectory.frame_count,
        intrinsics=dict(trajectory.intrinsics),
        extrinsics=converted_exts,
        metric_scale=trajectory.metric_scale,
        ground_plane_normal=trajectory.ground_plane_normal.copy(),
        ground_height_m=trajectory.ground_height_m,
        reprojection_error_px=trajectory.reprojection_error_px,
        convention=dst,
    )


__all__ = [
    "CameraExtrinsics",
    "CameraTrajectory",
    "CoordConvention",
    "CoordConventionMismatchError",
    "FootContactInterval",
    "MeshGeometry",
    "MocapKinematics",
    "convert_camera_trajectory",
]


@dataclass
class MeshGeometry:
    """3D polygon mesh representation.

    Attributes:
        vertices: Vertex positions, shape (V, 3), float32/float64.
        faces: Polygon vertex index array, shape (F, 3) or (F, 4), int32.
        normals: Vertex normal vectors, shape (V, 3).
        uvs: Texture coordinates, shape (V, 2) in [0, 1].
    """

    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None

    @property
    def vertex_count(self) -> int:
        """Total number of vertices."""
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        """Total number of faces."""
        return int(self.faces.shape[0])

    @property
    def is_quad_dominant(self) -> bool:
        """Whether the majority of faces are quadrilaterals."""
        if self.faces.ndim < 2:
            return False
        return bool(self.faces.shape[1] == 4)


@dataclass
class FootContactInterval:
    """Continuous ground-contact interval for a foot effector.

    Attributes:
        foot_index: 0 for left foot, 1 for right foot.
        start_frame: Start frame of stance phase.
        end_frame: End frame of stance phase.
        anchored_pos: Locked ground contact position (x, y, z).
    """

    foot_index: int
    start_frame: int
    end_frame: int
    anchored_pos: np.ndarray


@dataclass
class MocapKinematics:
    """Kinematic motion capture data with joint rotations, root trajectory, and foot slip telemetry.

    Attributes:
        frame_count: Number of frames.
        joint_names: List of skeletal joint names.
        joint_positions: World-space joint 3D coordinates, shape (T, J, 3), Y-up metres.
        foot_contacts: Per-frame foot contact probability/mask, shape (T, 2) [left, right].
        raw_foot_slip_cm_s: Mean horizontal foot slip speed before IK (cm/s).
        clamped_foot_slip_cm_s: Mean horizontal foot slip speed after IK (cm/s).
        max_foot_slip_cm_s: Peak foot slip speed during stance after IK (cm/s).
        raw_sdf_penetration_mm: Max hand-prop/cloth SDF interpenetration (mm).
        resolved_sdf_penetration_mm: Resolved SDF interpenetration (mm).
        joint_rotations_xyzw: Local joint rotations as unit quaternions (x, y, z, w), shape (T, J, 4).
        root_translations: World-space root joint translations, shape (T, 3), Y-up metres.
        parent_indices: Acyclic parent index per joint (-1 for root), length J.
        rest_local_positions: Rest-pose local bone offsets from parent, shape (J, 3), metres.
        fps: Animation sample rate in frames per second.
        skeleton_convention: Source/target topology identifier (e.g. ``smpl22``, ``mixamo65``, ``humanoid65``).
        smpl_betas: Optional SMPL/SMPL-X body shape coefficients, shape (B,).
        provenance: Optional upstream source model identifier (e.g. ``hy_motion_1_0_lite``).
        license_id: Optional SPDX or community license identifier persisted into ``.npz`` metadata.
    """

    frame_count: int
    joint_names: list[str] = field(default_factory=list)
    joint_positions: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0, 3), dtype=np.float32)
    )
    foot_contacts: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    raw_foot_slip_cm_s: float = 0.0
    clamped_foot_slip_cm_s: float = 0.0
    max_foot_slip_cm_s: float = 0.0
    raw_sdf_penetration_mm: float = 0.0
    resolved_sdf_penetration_mm: float = 0.0
    joint_rotations_xyzw: np.ndarray | None = None
    root_translations: np.ndarray | None = None
    parent_indices: list[int] = field(default_factory=list)
    rest_local_positions: np.ndarray | None = None
    fps: float = 30.0
    skeleton_convention: str = "unknown"
    smpl_betas: np.ndarray | None = None
    provenance: str | None = None
    license_id: str | None = None

    def to_telemetry(self) -> dict[str, Any]:
        """Convert kinematics metrics into evaluation telemetry dict."""
        has_rot = (
            self.joint_rotations_xyzw is not None
            and np.asarray(self.joint_rotations_xyzw).ndim == 3
            and int(np.asarray(self.joint_rotations_xyzw).shape[0]) > 0
        )
        joint_count = (
            len(self.joint_names)
            if self.joint_names
            else (
                int(np.asarray(self.joint_rotations_xyzw).shape[1])
                if has_rot and self.joint_rotations_xyzw is not None
                else (
                    int(np.asarray(self.joint_positions).shape[1])
                    if np.asarray(self.joint_positions).ndim == 3
                    else 0
                )
            )
        )
        return {
            "frame_count": self.frame_count,
            "joint_count": joint_count,
            "fps": round(float(self.fps), 3),
            "skeleton_convention": self.skeleton_convention,
            "has_joint_rotations": has_rot,
            "raw_foot_sliding_cm_per_sec": round(self.raw_foot_slip_cm_s, 3),
            "clamped_foot_sliding_cm_per_sec": round(self.clamped_foot_slip_cm_s, 3),
            "max_foot_slip_cm_per_sec": round(self.max_foot_slip_cm_s, 3),
            "raw_sdf_penetration_mm": round(self.raw_sdf_penetration_mm, 2),
            "resolved_sdf_penetration_mm": round(self.resolved_sdf_penetration_mm, 2),
            "zero_slip_verified": self.clamped_foot_slip_cm_s < 0.3,
        }

    def to_npz(self, path: str | Any) -> Any:
        """Persist motion kinematics losslessly to a pickle-free ``.npz`` archive."""
        import json
        from pathlib import Path

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "frame_count": int(self.frame_count),
            "joint_names": list(self.joint_names),
            "parent_indices": [int(p) for p in self.parent_indices],
            "fps": float(self.fps),
            "skeleton_convention": str(self.skeleton_convention),
            "raw_foot_slip_cm_s": float(self.raw_foot_slip_cm_s),
            "clamped_foot_slip_cm_s": float(self.clamped_foot_slip_cm_s),
            "max_foot_slip_cm_s": float(self.max_foot_slip_cm_s),
            "raw_sdf_penetration_mm": float(self.raw_sdf_penetration_mm),
            "resolved_sdf_penetration_mm": float(self.resolved_sdf_penetration_mm),
        }
        if self.provenance is not None:
            meta["provenance"] = str(self.provenance)
        if self.license_id is not None:
            meta["license_id"] = str(self.license_id)
        payload: dict[str, np.ndarray] = {
            "meta_json": np.array(json.dumps(meta), dtype=np.str_),
            "joint_positions": np.asarray(self.joint_positions, dtype=np.float32),
            "foot_contacts": np.asarray(self.foot_contacts, dtype=np.float32),
        }
        if self.joint_rotations_xyzw is not None:
            payload["joint_rotations_xyzw"] = np.asarray(
                self.joint_rotations_xyzw, dtype=np.float32
            )
        if self.root_translations is not None:
            payload["root_translations"] = np.asarray(self.root_translations, dtype=np.float32)
        if self.rest_local_positions is not None:
            payload["rest_local_positions"] = np.asarray(
                self.rest_local_positions, dtype=np.float32
            )
        if self.smpl_betas is not None:
            payload["smpl_betas"] = np.asarray(self.smpl_betas, dtype=np.float32)
        cast(Any, np.savez_compressed)(str(out), **payload)
        return out

    @classmethod
    def from_npz(cls, path: str | Any) -> MocapKinematics:
        """Load :class:`MocapKinematics` from a pickle-free ``.npz`` archive."""
        import json
        from pathlib import Path

        p = Path(path)
        with np.load(str(p), allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item()))
            jp = np.asarray(data["joint_positions"], dtype=np.float32)
            fc = np.asarray(data["foot_contacts"], dtype=np.float32)
            rot = (
                np.asarray(data["joint_rotations_xyzw"], dtype=np.float32)
                if "joint_rotations_xyzw" in data
                else None
            )
            rt = (
                np.asarray(data["root_translations"], dtype=np.float32)
                if "root_translations" in data
                else None
            )
            rest = (
                np.asarray(data["rest_local_positions"], dtype=np.float32)
                if "rest_local_positions" in data
                else None
            )
            betas = (
                np.asarray(data["smpl_betas"], dtype=np.float32) if "smpl_betas" in data else None
            )
        return cls(
            frame_count=int(meta.get("frame_count", jp.shape[0] if jp.ndim == 3 else 0)),
            joint_names=[str(n) for n in meta.get("joint_names", [])],
            joint_positions=jp,
            foot_contacts=fc,
            raw_foot_slip_cm_s=float(meta.get("raw_foot_slip_cm_s", 0.0)),
            clamped_foot_slip_cm_s=float(meta.get("clamped_foot_slip_cm_s", 0.0)),
            max_foot_slip_cm_s=float(meta.get("max_foot_slip_cm_s", 0.0)),
            raw_sdf_penetration_mm=float(meta.get("raw_sdf_penetration_mm", 0.0)),
            resolved_sdf_penetration_mm=float(meta.get("resolved_sdf_penetration_mm", 0.0)),
            joint_rotations_xyzw=rot,
            root_translations=rt,
            parent_indices=[int(i) for i in meta.get("parent_indices", [])],
            rest_local_positions=rest,
            fps=float(meta.get("fps", 30.0)),
            skeleton_convention=str(meta.get("skeleton_convention", "unknown")),
            smpl_betas=betas,
            provenance=(str(meta["provenance"]) if meta.get("provenance") is not None else None),
            license_id=(str(meta["license_id"]) if meta.get("license_id") is not None else None),
        )

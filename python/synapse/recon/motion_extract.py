"""World-grounded video-to-3D human motion extraction & isolated GPU worker dispatch.

Bridges monocular video clips (including Google Flow / Veo / Wan generated videos)
to real upstream world-grounded 3D human motion capture backends via isolated
subprocess workers (``DERVGEN_RECON_WORKER_GVHMR``, ``DERVGEN_RECON_WORKER_PROMPTHMR``,
``DERVGEN_RECON_WORKER_WHAM``, ``DERVGEN_RECON_WORKER_SAM3D_BODY``) with fail-closed
guards (Exit 30 when unconfigured and ``allow_mock=False``).
"""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np

from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
)
from synapse.recon.flow_ingest import detect_shot_cuts
from synapse.recon.io import load_video_frames
from synapse.recon.types import CameraExtrinsics, CameraTrajectory, MocapKinematics

MotionBackendName = Literal["gvhmr", "prompthmr", "wham", "sam3d_body"]
CameraMode = Literal["auto", "static", "moving"]

# Standard 22-joint SMPL body kinematic tree (Y-up right-handed metres).
SMPL22_JOINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

SMPL22_PARENTS: tuple[int, ...] = (
    -1,  # 0 pelvis
    0,  # 1 left_hip
    0,  # 2 right_hip
    0,  # 3 spine1
    1,  # 4 left_knee
    2,  # 5 right_knee
    3,  # 6 spine2
    4,  # 7 left_ankle
    5,  # 8 right_ankle
    6,  # 9 spine3
    7,  # 10 left_foot
    8,  # 11 right_foot
    9,  # 12 neck
    9,  # 13 left_collar
    9,  # 14 right_collar
    12,  # 15 head
    13,  # 16 left_shoulder
    14,  # 17 right_shoulder
    16,  # 18 left_elbow
    17,  # 19 right_elbow
    18,  # 20 left_wrist
    19,  # 21 right_wrist
)

# Nominal T-pose local offsets (child - parent) in Y-up metres for neutral ~1.72m adult.
SMPL22_REST_LOCAL_POSITIONS_M: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.92, 0.0),  # 0 pelvis
    (0.09, -0.06, 0.0),  # 1 left_hip (+X is character left in Y-up +Z forward)
    (-0.09, -0.06, 0.0),  # 2 right_hip
    (0.0, 0.11, 0.0),  # 3 spine1
    (0.0, -0.41, 0.0),  # 4 left_knee
    (0.0, -0.41, 0.0),  # 5 right_knee
    (0.0, 0.13, 0.0),  # 6 spine2
    (0.0, -0.40, 0.0),  # 7 left_ankle
    (0.0, -0.40, 0.0),  # 8 right_ankle
    (0.0, 0.14, 0.0),  # 9 spine3
    (0.0, -0.05, 0.12),  # 10 left_foot
    (0.0, -0.05, 0.12),  # 11 right_foot
    (0.0, 0.16, 0.0),  # 12 neck
    (0.06, 0.09, 0.0),  # 13 left_collar
    (-0.06, 0.09, 0.0),  # 14 right_collar
    (0.0, 0.12, 0.0),  # 15 head
    (0.11, 0.0, 0.0),  # 16 left_shoulder
    (-0.11, 0.0, 0.0),  # 17 right_shoulder
    (0.26, 0.0, 0.0),  # 18 left_elbow
    (-0.26, 0.0, 0.0),  # 19 right_elbow
    (0.25, 0.0, 0.0),  # 20 left_wrist
    (-0.25, 0.0, 0.0),  # 21 right_wrist
)

MotionWorkerCallable = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class MotionWorkerSpec:
    """Declarative descriptor for an isolated video-to-3D motion capture worker."""

    backend: MotionBackendName
    env_var: str
    default_convention: str
    model_repo: str
    drive_rel_dir: str


MOTION_WORKER_SPECS: dict[MotionBackendName, MotionWorkerSpec] = {
    "gvhmr": MotionWorkerSpec(
        backend="gvhmr",
        env_var="DERVGEN_RECON_WORKER_GVHMR",
        default_convention="smpl22",
        model_repo="zju3dv/GVHMR",
        drive_rel_dir="models/actor_dynamics/gvhmr",
    ),
    "prompthmr": MotionWorkerSpec(
        backend="prompthmr",
        env_var="DERVGEN_RECON_WORKER_PROMPTHMR",
        default_convention="smpl22",
        model_repo="yufu-wang/PromptHMR",
        drive_rel_dir="models/actor_dynamics/prompthmr",
    ),
    "wham": MotionWorkerSpec(
        backend="wham",
        env_var="DERVGEN_RECON_WORKER_WHAM",
        default_convention="smpl22",
        model_repo="yohanshin/WHAM",
        drive_rel_dir="models/actor_dynamics/wham",
    ),
    "sam3d_body": MotionWorkerSpec(
        backend="sam3d_body",
        env_var="DERVGEN_RECON_WORKER_SAM3D_BODY",
        default_convention="mhr",
        model_repo="facebookresearch/sam-3d-body",
        drive_rel_dir="models/actor_dynamics/sam3d_body",
    ),
}


class MotionWorkerRegistry:
    """In-process registry for test hooks or embedded motion workers."""

    _runners: ClassVar[dict[str, MotionWorkerCallable]] = {}

    @classmethod
    def register(cls, backend: str, runner: MotionWorkerCallable) -> None:
        """Register an in-process motion extraction runner for *backend*."""
        cls._runners[backend.strip().lower()] = runner

    @classmethod
    def unregister(cls, backend: str) -> None:
        """Remove a previously registered runner for *backend*."""
        cls._runners.pop(backend.strip().lower(), None)

    @classmethod
    def get(cls, backend: str) -> MotionWorkerCallable | None:
        """Return registered runner for *backend*, or ``None``."""
        return cls._runners.get(backend.strip().lower())

    @classmethod
    def clear(cls) -> None:
        """Clear all registered runners (primarily for test isolation)."""
        cls._runners.clear()


@dataclass(frozen=True)
class MotionExtractionConfig:
    """High-quality configuration for world-grounded video motion extraction."""

    backend: MotionBackendName = "gvhmr"
    camera_mode: CameraMode = "auto"
    fps_override: float | None = None
    max_frames: int | None = None
    mask_foreground: bool = True
    use_human_fov: bool = True
    quality_preset: Literal["high", "balanced"] = "high"
    apply_zero_slip_ik: bool = True
    strict_slip_gate: bool = False
    max_foot_slide_cm: float = 0.5
    timeout_seconds: float = 900.0
    allow_mock: bool = False
    shot_cut_threshold: float = 0.28


@dataclass
class MotionExtractionResult:
    """Structured output of video-to-3D motion extraction."""

    kinematics: MocapKinematics
    camera_trajectory: CameraTrajectory
    backend: str
    camera_mode: str
    shot_cuts: list[int] = field(default_factory=list)
    is_synthetic: bool = False
    elapsed_seconds: float = 0.0
    motion_npz_path: Path | None = None
    camera_json_path: Path | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize JSON-safe summary envelope for CLI and experiment logs."""
        return {
            "backend": self.backend,
            "camera_mode": self.camera_mode,
            "is_synthetic": self.is_synthetic,
            "frame_count": self.kinematics.frame_count,
            "fps": float(self.kinematics.fps),
            "skeleton_convention": self.kinematics.skeleton_convention,
            "shot_cuts": list(self.shot_cuts),
            "elapsed_seconds": round(float(self.elapsed_seconds), 4),
            "motion_npz": str(self.motion_npz_path) if self.motion_npz_path else None,
            "camera_json": str(self.camera_json_path) if self.camera_json_path else None,
            "kinematics": self.kinematics.to_telemetry(),
            "camera_intrinsics": dict(self.camera_trajectory.intrinsics),
            "telemetry": dict(self.telemetry),
        }


def _quat_axis_angle_xyzw(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Build unit quaternion ``(x, y, z, w)`` from axis and angle."""
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    u = ax / n
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    c = math.cos(half)
    return np.array([u[0] * s, u[1] * s, u[2] * s, c], dtype=np.float32)


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for ``(x, y, z, w)`` quaternions."""
    x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2, w2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _quat_rotate_vec(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector *v* by unit quaternion ``(x, y, z, w)``."""
    qv = np.asarray(q_xyzw[:3], dtype=np.float64)
    qw = float(q_xyzw[3])
    vv = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(qv, vv)
    return vv + qw * t + np.cross(qv, t)


def forward_kinematics_positions(
    root_translations: np.ndarray,
    joint_rotations_xyzw: np.ndarray,
    parent_indices: list[int] | tuple[int, ...],
    rest_local_positions: np.ndarray,
) -> np.ndarray:
    """Compute world-space joint positions ``(T, J, 3)`` via forward kinematics."""
    rt = np.asarray(root_translations, dtype=np.float64)
    rots = np.asarray(joint_rotations_xyzw, dtype=np.float64)
    rest = np.asarray(rest_local_positions, dtype=np.float64)
    t_count, j_count, _ = rots.shape
    world_pos = np.zeros((t_count, j_count, 3), dtype=np.float64)
    world_rot = np.zeros((t_count, j_count, 4), dtype=np.float64)
    world_rot[..., 3] = 1.0

    for t in range(t_count):
        for j in range(j_count):
            p = int(parent_indices[j])
            q_loc = rots[t, j]
            q_norm = float(np.linalg.norm(q_loc))
            q_loc = (q_loc / q_norm) if q_norm > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0])
            if p < 0:
                world_pos[t, j] = rt[t]
                world_rot[t, j] = q_loc
            else:
                world_pos[t, j] = world_pos[t, p] + _quat_rotate_vec(world_rot[t, p], rest[j])
                world_rot[t, j] = _quat_mul_xyzw(world_rot[t, p], q_loc)
    return world_pos.astype(np.float32)


def _synthesize_oracle_motion(
    num_frames: int,
    fps: float,
    width: int,
    height: int,
) -> tuple[MocapKinematics, CameraTrajectory]:
    """Generate a physically consistent synthetic SMPL-22 walk sequence for CPU CI/tests ONLY."""
    t_count = max(2, int(num_frames))
    j_count = len(SMPL22_JOINT_NAMES)
    rest = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)
    rots = np.zeros((t_count, j_count, 4), dtype=np.float32)
    rots[..., 3] = 1.0
    root_t = np.zeros((t_count, 3), dtype=np.float32)
    contacts = np.zeros((t_count, 2), dtype=np.float32)

    times = np.arange(t_count, dtype=np.float64) / max(fps, 1.0)
    stride_freq_hz = 0.85
    walk_speed_mps = 1.10

    for i, sec in enumerate(times.tolist()):
        phase = 2.0 * math.pi * stride_freq_hz * sec
        root_t[i, 0] = 0.02 * math.sin(phase)
        root_t[i, 1] = 0.92 + 0.025 * abs(math.cos(phase))
        root_t[i, 2] = walk_speed_mps * sec

        # Pelvis subtle yaw & spine counter-rotation
        rots[i, 0] = _quat_axis_angle_xyzw((0.0, 1.0, 0.0), 0.06 * math.sin(phase))
        rots[i, 3] = _quat_axis_angle_xyzw((0.0, 1.0, 0.0), -0.05 * math.sin(phase))

        # Bilateral hip/knee flexion + opposite arm swing
        l_hip = 0.34 * math.sin(phase)
        r_hip = -0.34 * math.sin(phase)
        l_knee = max(0.0, 0.52 * math.cos(phase))
        r_knee = max(0.0, -0.52 * math.cos(phase))

        rots[i, 1] = _quat_axis_angle_xyzw((1.0, 0.0, 0.0), -l_hip)
        rots[i, 2] = _quat_axis_angle_xyzw((1.0, 0.0, 0.0), -r_hip)
        rots[i, 4] = _quat_axis_angle_xyzw((1.0, 0.0, 0.0), l_knee)
        rots[i, 5] = _quat_axis_angle_xyzw((1.0, 0.0, 0.0), r_knee)

        # Relaxed arms down from T-pose + natural opposite swing
        rots[i, 16] = _quat_mul_xyzw(
            _quat_axis_angle_xyzw((0.0, 0.0, 1.0), -1.25),
            _quat_axis_angle_xyzw((1.0, 0.0, 0.0), -0.25 * math.sin(phase)),
        ).astype(np.float32)
        rots[i, 17] = _quat_mul_xyzw(
            _quat_axis_angle_xyzw((0.0, 0.0, 1.0), 1.25),
            _quat_axis_angle_xyzw((1.0, 0.0, 0.0), 0.25 * math.sin(phase)),
        ).astype(np.float32)
        rots[i, 18] = _quat_axis_angle_xyzw((0.0, 1.0, 0.0), -0.25)
        rots[i, 19] = _quat_axis_angle_xyzw((0.0, 1.0, 0.0), 0.25)

        contacts[i, 0] = 1.0 if math.cos(phase) <= 0.0 else 0.0
        contacts[i, 1] = 1.0 if math.cos(phase) > 0.0 else 0.0

    world_pos = forward_kinematics_positions(root_t, rots, SMPL22_PARENTS, rest)
    # Ground-align minimum ankle height to y = 0.05m
    min_y = float(np.min(world_pos[:, [7, 8, 10, 11], 1]))
    y_shift = 0.05 - min_y
    root_t[:, 1] += y_shift
    world_pos[:, :, 1] += y_shift

    kin = MocapKinematics(
        frame_count=t_count,
        joint_names=list(SMPL22_JOINT_NAMES),
        joint_positions=world_pos,
        foot_contacts=contacts,
        joint_rotations_xyzw=rots,
        root_translations=root_t,
        parent_indices=list(SMPL22_PARENTS),
        rest_local_positions=rest,
        fps=float(fps),
        skeleton_convention="smpl22",
        smpl_betas=np.zeros((10,), dtype=np.float32),
    )

    focal = float(max(width, height)) * 1.15
    extrinsics: list[CameraExtrinsics] = []
    for i in range(t_count):
        # Static frontal-3/4 tripod camera looking at origin from z = +3.8m, y = 1.15m
        cam_pos = np.array([0.0, 1.15, 3.8], dtype=np.float32)
        rot_mat = np.eye(3, dtype=np.float32)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = rot_mat
        w2c[:3, 3] = -rot_mat @ cam_pos
        extrinsics.append(
            CameraExtrinsics(
                frame=i,
                transform=w2c,
                position=cam_pos,
                rotation_matrix=rot_mat,
                yaw_rad=0.0,
            )
        )
    cam_traj = CameraTrajectory(
        frame_count=t_count,
        intrinsics={
            "fx": focal,
            "fy": focal,
            "cx": float(width) * 0.5,
            "cy": float(height) * 0.5,
            "width": float(width),
            "height": float(height),
        },
        extrinsics=extrinsics,
        metric_scale=1.0,
        ground_plane_normal=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        ground_height_m=0.0,
        reprojection_error_px=0.0,
    )
    return kin, cam_traj


def _validate_extracted_kinematics(kin: MocapKinematics) -> None:
    """Fail-closed contract validation on extracted 3D motion tensors."""
    if kin.frame_count < 1:
        raise ContractValidationError(
            "Extracted motion has zero frames.",
            agent_fix_hint="Verify input video is non-empty and readable.",
        )
    jp = np.asarray(kin.joint_positions, dtype=np.float32)
    if jp.ndim != 3 or jp.shape[0] != kin.frame_count or jp.shape[2] != 3:
        raise ContractValidationError(
            f"Invalid joint_positions shape {jp.shape} for frame_count={kin.frame_count}.",
            agent_fix_hint="Worker must output world-space joint_positions with shape (T, J, 3).",
        )
    if not bool(np.all(np.isfinite(jp))):
        raise ContractValidationError(
            "Extracted joint_positions contain NaN or Inf values.",
            agent_fix_hint="Inspect GPU worker numerical precision (use float32/float16 safely).",
        )
    if kin.joint_rotations_xyzw is not None:
        rot = np.asarray(kin.joint_rotations_xyzw, dtype=np.float32)
        if rot.ndim != 3 or rot.shape[0] != kin.frame_count or rot.shape[2] != 4:
            raise ContractValidationError(
                f"Invalid joint_rotations_xyzw shape {rot.shape}.",
                agent_fix_hint="Worker must output unit quaternions (x, y, z, w) with shape (T, J, 4).",
            )
        if not bool(np.all(np.isfinite(rot))):
            raise ContractValidationError(
                "Extracted joint_rotations_xyzw contain NaN or Inf values.",
                agent_fix_hint="Normalize quaternion outputs and check for degenerate axis-angle inputs.",
            )
        norms = np.linalg.norm(rot, axis=-1)
        if bool(np.any(norms < 1e-4)):
            raise ContractValidationError(
                "Zero-norm quaternion detected in extracted joint_rotations_xyzw.",
                agent_fix_hint="Replace zero-norm quaternions with identity (0, 0, 0, 1).",
            )


def _camera_trajectory_from_dict(raw: dict[str, Any]) -> CameraTrajectory:
    """Deserialize a ``CameraTrajectory`` JSON payload emitted by a motion worker."""
    intr = {str(k): float(v) for k, v in (raw.get("intrinsics") or {}).items()}
    ext_list: list[CameraExtrinsics] = []
    for idx, item in enumerate(raw.get("extrinsics") or []):
        mat = np.asarray(item["transform"], dtype=np.float32).reshape(4, 4)
        rot = mat[:3, :3]
        pos = (
            np.asarray(item["cam_pos_m"], dtype=np.float32).reshape(3)
            if "cam_pos_m" in item
            else (-rot.T @ mat[:3, 3]).astype(np.float32)
        )
        ext_list.append(
            CameraExtrinsics(
                frame=int(item.get("frame", idx)),
                transform=mat,
                position=pos,
                rotation_matrix=rot,
                yaw_rad=float(item.get("yaw_rad", 0.0)),
            )
        )
    align = raw.get("metric_scale_alignment") or {}
    g_norm = np.asarray(
        align.get("ground_plane_normal", [0.0, 1.0, 0.0]), dtype=np.float32
    ).reshape(3)
    return CameraTrajectory(
        frame_count=int(raw.get("frame_count", len(ext_list))),
        intrinsics=intr,
        extrinsics=ext_list,
        metric_scale=float(align.get("metric_scale", 1.0)),
        ground_plane_normal=g_norm,
        ground_height_m=float(align.get("ground_height_m", 0.0)),
        reprojection_error_px=float(align.get("average_reprojection_error_px", 0.0)),
    )


def _invoke_subprocess_worker(
    worker_cmd: str,
    request_payload: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    """Execute an isolated motion capture subprocess worker via JSON file/stdin IPC."""
    argv = shlex.split(worker_cmd)
    if not argv:
        raise BackendUnavailableError(
            "Configured motion worker command is empty.",
            agent_fix_hint="Set DERVGEN_RECON_WORKER_GVHMR to a valid executable command.",
        )
    synapse_py_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    if synapse_py_root not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = (
            f"{synapse_py_root}{os.pathsep}{existing_pp}" if existing_pp else synapse_py_root
        )
    proc = subprocess.run(  # noqa: S603
        argv,
        input=json.dumps(request_payload),
        env=env,
        capture_output=True,
        text=True,
        timeout=max(10.0, float(timeout_seconds)),
        check=False,
    )
    if proc.returncode != 0:
        snippet = (proc.stderr or proc.stdout).strip()[-600:]
        raise BackendUnavailableError(
            f"Motion capture worker exited with code {proc.returncode}: {snippet}",
            agent_fix_hint=(
                "Check GPU VRAM, model checkpoints in Drive/CAS, and worker environment dependencies."
            ),
        )
    raw_out = proc.stdout.strip()
    if not raw_out:
        raise BackendUnavailableError(
            "Motion capture worker produced empty stdout.",
            agent_fix_hint="Worker must print a single JSON object containing output artifact paths.",
        )
    # Tolerate preceding log lines by parsing the final JSON line if needed
    try:
        parsed = json.loads(raw_out)
    except json.JSONDecodeError:
        last_line = raw_out.splitlines()[-1]
        try:
            parsed = json.loads(last_line)
        except json.JSONDecodeError as exc:
            raise BackendUnavailableError(
                f"Motion capture worker emitted invalid JSON: {exc}",
                agent_fix_hint="Ensure worker writes structured JSON summary to stdout.",
            ) from exc
    if not isinstance(parsed, dict):
        raise BackendUnavailableError(
            "Motion capture worker JSON output must be a JSON object.",
            agent_fix_hint="Return a JSON dict with 'motion_npz' and 'camera_json' keys.",
        )
    return parsed


def extract_video_motion(
    video_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    config: MotionExtractionConfig | None = None,
) -> MotionExtractionResult:
    """Extract world-grounded 3D human skeleton motion and camera trajectory from video.

    Dispatches in priority order:
    1. In-process registered runner in :class:`MotionWorkerRegistry`.
    2. Isolated subprocess worker configured via ``DERVGEN_RECON_WORKER_<BACKEND>``.
    3. Deterministic synthetic oracle ONLY when ``config.allow_mock=True`` (explicitly
       tagged ``is_synthetic=True``). Otherwise fails closed with ExitCode 30.
    """
    cfg = config or MotionExtractionConfig()
    vpath = Path(video_path)
    if not vpath.exists():
        raise AssetNotFoundError(
            f"Input video path not found: {vpath}",
            agent_fix_hint="Provide an existing .mp4/.mov/.npy video or image directory.",
        )

    t0 = time.monotonic()
    spec = MOTION_WORKER_SPECS[cfg.backend]

    # Decode metadata + shot-cut inspection cleanly
    frames, vmeta = load_video_frames(vpath, max_frames=cfg.max_frames)
    fps = (
        float(cfg.fps_override) if (cfg.fps_override and cfg.fps_override > 0) else float(vmeta.fps)
    )
    shot_cuts = detect_shot_cuts(frames, threshold=cfg.shot_cut_threshold)
    num_frames = int(frames.shape[0])
    height, width = int(frames.shape[1]), int(frames.shape[2])

    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="synapse_mocap_") as tmp_str:
        work_dir = out_dir if out_dir is not None else Path(tmp_str)
        target_npz = work_dir / "motion.npz"
        target_cam = work_dir / "camera_trajectory.json"

        req_payload: dict[str, Any] = {
            "backend": cfg.backend,
            "video_path": str(vpath.resolve()),
            "num_frames": num_frames,
            "width": width,
            "height": height,
            "fps": fps,
            "camera_mode": cfg.camera_mode,
            "mask_foreground": bool(cfg.mask_foreground),
            "use_human_fov": bool(cfg.use_human_fov),
            "quality_preset": cfg.quality_preset,
            "shot_cuts": shot_cuts,
            "output_motion_npz": str(target_npz.resolve()),
            "output_camera_json": str(target_cam.resolve()),
        }

        registered = MotionWorkerRegistry.get(cfg.backend)
        env_worker_cmd = os.environ.get(spec.env_var, "").strip()
        is_synthetic = False
        worker_telemetry: dict[str, Any] = {}

        if registered is not None:
            resp = registered(req_payload)
            kin, cam_traj, worker_telemetry = _hydrate_worker_response(
                resp, target_npz, target_cam, num_frames, width, height
            )
        elif env_worker_cmd:
            resp = _invoke_subprocess_worker(
                env_worker_cmd, req_payload, timeout_seconds=cfg.timeout_seconds
            )
            kin, cam_traj, worker_telemetry = _hydrate_worker_response(
                resp, target_npz, target_cam, num_frames, width, height
            )
        elif cfg.allow_mock:
            kin, cam_traj = _synthesize_oracle_motion(num_frames, fps, width, height)
            is_synthetic = True
            worker_telemetry = {"source": "synthetic_oracle_mock"}
        else:
            raise BackendUnavailableError(
                f"No real motion worker configured for backend '{cfg.backend}'. "
                f"Expected environment variable {spec.env_var} or MotionWorkerRegistry entry.",
                agent_fix_hint=(
                    f"Set {spec.env_var}='python scripts/workers/{cfg.backend}_worker.py' with "
                    f"checkpoints from gdrive:/dervgen/data/{spec.drive_rel_dir}, "
                    "or pass allow_mock=True for isolated CPU contract tests."
                ),
            )

        _validate_extracted_kinematics(kin)

        # Optional zero-slip foot contact IK post-processing using model's REAL contact probs
        ik_telemetry: dict[str, Any] = {}
        if cfg.apply_zero_slip_ik and kin.foot_contacts.shape[0] == kin.frame_count:
            from synapse.recon.kinematics import solve_zero_slip_ik

            name_to_idx = {n: i for i, n in enumerate(kin.joint_names)}
            j_idx_map = _infer_leg_joint_indices(name_to_idx)
            if j_idx_map is not None:
                skel_dict: dict[str, Any] = {
                    "joint_positions": np.asarray(kin.joint_positions, dtype=np.float64),
                    "joint_indices": j_idx_map,
                }
                solved = solve_zero_slip_ik(
                    skel_dict,
                    kin.foot_contacts,
                    fps=kin.fps,
                    strict_slip_gate=cfg.strict_slip_gate,
                    max_foot_slide_cm=cfg.max_foot_slide_cm,
                )
                solved_pos = np.asarray(solved["joint_positions"], dtype=np.float32)
                ik_telemetry = dict(solved.get("telemetry") or {})
                kin.joint_positions = solved_pos
                if kin.root_translations is not None and solved_pos.shape[1] > 0:
                    kin.root_translations = solved_pos[:, 0, :].copy()
                kin.raw_foot_slip_cm_s = float(ik_telemetry.get("raw_foot_sliding_cm_per_sec", 0.0))
                kin.clamped_foot_slip_cm_s = float(
                    ik_telemetry.get("clamped_foot_sliding_cm_per_sec", 0.0)
                )
                kin.max_foot_slip_cm_s = float(ik_telemetry.get("max_foot_slip_cm_per_sec", 0.0))

        saved_npz: Path | None = None
        saved_cam: Path | None = None
        if out_dir is not None:
            saved_npz = kin.to_npz(out_dir / "motion.npz")
            saved_cam = out_dir / "camera_trajectory.json"
            saved_cam.write_text(
                json.dumps(cam_traj.to_dict(), indent=2),
                encoding="utf-8",
            )

        elapsed = time.monotonic() - t0
        result = MotionExtractionResult(
            kinematics=kin,
            camera_trajectory=cam_traj,
            backend=cfg.backend,
            camera_mode=cfg.camera_mode,
            shot_cuts=shot_cuts,
            is_synthetic=is_synthetic,
            elapsed_seconds=elapsed,
            motion_npz_path=saved_npz,
            camera_json_path=saved_cam,
            telemetry={
                "video_width": width,
                "video_height": height,
                "video_codec": vmeta.codec,
                "worker": worker_telemetry,
                "zero_slip_ik": ik_telemetry,
            },
        )
        if out_dir is not None:
            (out_dir / "motion_extract_summary.json").write_text(
                json.dumps(result.to_summary_dict(), indent=2),
                encoding="utf-8",
            )
        return result


def _infer_leg_joint_indices(name_to_idx: dict[str, int]) -> dict[str, int] | None:
    """Resolve pelvis and bilateral leg joint indices across SMPL22 / Humanoid65 / Mixamo naming."""

    def _pick(*cands: str) -> int | None:
        for c in cands:
            if c in name_to_idx:
                return name_to_idx[c]
            low = c.lower()
            for k, v in name_to_idx.items():
                if k.lower().endswith(low):
                    return v
        return None

    pelvis = _pick("pelvis", "hips")
    l_hip = _pick("left_hip", "thigh_l", "leftupleg")
    l_knee = _pick("left_knee", "shin_l", "leftleg")
    l_foot = _pick("left_ankle", "ankle_l", "leftfoot", "left_foot")
    r_hip = _pick("right_hip", "thigh_r", "rightupleg")
    r_knee = _pick("right_knee", "shin_r", "rightleg")
    r_foot = _pick("right_ankle", "ankle_r", "rightfoot", "right_foot")
    if None in (pelvis, l_hip, l_knee, l_foot, r_hip, r_knee, r_foot):
        return None
    out: dict[str, int] = {
        "pelvis": int(pelvis),  # type: ignore[arg-type]
        "left_hip": int(l_hip),  # type: ignore[arg-type]
        "left_knee": int(l_knee),  # type: ignore[arg-type]
        "left_foot": int(l_foot),  # type: ignore[arg-type]
        "right_hip": int(r_hip),  # type: ignore[arg-type]
        "right_knee": int(r_knee),  # type: ignore[arg-type]
        "right_foot": int(r_foot),  # type: ignore[arg-type]
    }
    l_toe = _pick("left_foot", "toe_base_l", "lefttoebase")
    r_toe = _pick("right_foot", "toe_base_r", "righttoebase")
    if l_toe is not None and l_toe != out["left_foot"]:
        out["left_toe"] = int(l_toe)
    if r_toe is not None and r_toe != out["right_foot"]:
        out["right_toe"] = int(r_toe)
    return out


def _hydrate_worker_response(
    resp: dict[str, Any],
    default_npz: Path,
    default_cam: Path,
    num_frames: int,
    width: int,
    height: int,
) -> tuple[MocapKinematics, CameraTrajectory, dict[str, Any]]:
    """Hydrate ``MocapKinematics`` and ``CameraTrajectory`` from a worker JSON response."""
    if isinstance(resp.get("kinematics"), MocapKinematics):
        kin = resp["kinematics"]
    else:
        npz_path = Path(str(resp.get("motion_npz") or default_npz))
        if not npz_path.is_file():
            raise BackendUnavailableError(
                f"Motion worker did not produce motion.npz at {npz_path}.",
                agent_fix_hint="Ensure worker writes MocapKinematics.to_npz() to output_motion_npz.",
            )
        kin = MocapKinematics.from_npz(npz_path)

    if isinstance(resp.get("camera_trajectory"), CameraTrajectory):
        cam_traj = resp["camera_trajectory"]
    else:
        cam_path = Path(str(resp.get("camera_json") or default_cam))
        if cam_path.is_file():
            cam_traj = _camera_trajectory_from_dict(
                json.loads(cam_path.read_text(encoding="utf-8"))
            )
        else:
            focal = float(max(width, height)) * 1.15
            cam_traj = CameraTrajectory(
                frame_count=num_frames,
                intrinsics={
                    "fx": focal,
                    "fy": focal,
                    "cx": float(width) * 0.5,
                    "cy": float(height) * 0.5,
                    "width": float(width),
                    "height": float(height),
                },
            )
    telemetry = dict(resp.get("telemetry") or {})
    return kin, cam_traj, telemetry


__all__ = [
    "CameraMode",
    "MOTION_WORKER_SPECS",
    "MotionBackendName",
    "MotionExtractionConfig",
    "MotionExtractionResult",
    "MotionWorkerCallable",
    "MotionWorkerRegistry",
    "MotionWorkerSpec",
    "SMPL22_JOINT_NAMES",
    "SMPL22_PARENTS",
    "SMPL22_REST_LOCAL_POSITIONS_M",
    "extract_video_motion",
    "forward_kinematics_positions",
]

"""Unified adapters for open-source video-to-motion 3D ground-truth datasets.

Normalizes standard academic/open-source human motion benchmarks into canonical
Y-up right-handed metric SMPL-22 :class:`MocapKinematics` and optional
:class:`CameraTrajectory` objects so they plug directly into
:func:`synapse.metrics.motion_fidelity.evaluate_motion_fidelity` and
MotionBench-v1:

  - **EMDB** (``emdb``): Real outdoor/indoor moving-camera RGB video + IMU/SLAM
    world-grounded SMPL poses, root translations, camera extrinsics/intrinsics,
    and ``good_frames_mask``.
  - **AIST++** (``aistpp``): Multi-view dance RGB video + 60 fps SMPL poses,
    scaling-normalized root translations, and calibrated camera parameters.
  - **AMASS / BEDLAM** (``amass`` / ``bedlam``): Standard SMPL/SMPL-H/SMPL-X
    ``.npz`` archives (Z-up -> Y-up coordinate normalization for AMASS, optional
    camera matrices for BEDLAM).
  - **3DPW** (``3dpw``): In-the-wild multi-person videos with IMU-fitted SMPL
    poses, camera poses, and ``campose_valid`` masks.

License & compliance note:
  All external research datasets carry explicit :class:`OpenMotionDatasetInfo`
  license metadata (``commercial_allowed=False`` for non-commercial academic
  corpora) so offline evaluation assets are never accidentally bundled into
  commercial training artifacts.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.mocap.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    SMPL22_REST_LOCAL_POSITIONS_M,
    forward_kinematics_positions,
)
from synapse.mocap.types import CameraExtrinsics, CameraTrajectory, MocapKinematics

OpenMotionFormat = Literal["auto", "synapse_npz", "emdb", "aistpp", "amass", "bedlam", "3dpw"]
CameraConvention = Literal["opengl_y_up", "opencv_y_down"]


def _get_zup_to_yup_basis() -> np.ndarray:
    """Delegate Z-up -> Canonical Y-up basis to ``aether.coord`` via ``coord_bridge``."""
    from synapse.render_core.coord_bridge import get_blender_zup_to_canonical_basis

    return get_blender_zup_to_canonical_basis()


def _get_opencv_to_yup_basis() -> np.ndarray:
    """Delegate OpenCV -> Canonical Y-up basis to ``aether.coord`` via ``coord_bridge``."""
    from synapse.render_core.coord_bridge import get_opencv_to_canonical_basis

    return get_opencv_to_canonical_basis()


@dataclass(frozen=True)
class OpenMotionDatasetInfo:
    """Provenance and license compliance metadata for an open-source motion dataset."""

    format_name: str
    dataset_name: str
    license: str
    commercial_allowed: bool
    has_paired_real_video: bool
    has_world_translation_gt: bool
    default_camera_convention: CameraConvention


OPEN_MOTION_DATASET_CATALOG: dict[str, OpenMotionDatasetInfo] = {
    "emdb": OpenMotionDatasetInfo(
        format_name="emdb",
        dataset_name="EMDB (Electromagnetic Database of Global 3D Human Pose)",
        license="Non-Commercial Academic Research (ETH Zurich)",
        commercial_allowed=False,
        has_paired_real_video=True,
        has_world_translation_gt=True,
        default_camera_convention="opencv_y_down",
    ),
    "aistpp": OpenMotionDatasetInfo(
        format_name="aistpp",
        dataset_name="AIST++ Dance Motion Dataset",
        license="CC BY 4.0 / AIST Dance DB Terms (Research)",
        commercial_allowed=False,
        has_paired_real_video=True,
        has_world_translation_gt=True,
        default_camera_convention="opencv_y_down",
    ),
    "amass": OpenMotionDatasetInfo(
        format_name="amass",
        dataset_name="AMASS (Archive of Motion Capture as Surface Shapes)",
        license="Non-Commercial Academic Research (MPI-IS)",
        commercial_allowed=False,
        has_paired_real_video=False,
        has_world_translation_gt=True,
        default_camera_convention="opengl_y_up",
    ),
    "bedlam": OpenMotionDatasetInfo(
        format_name="bedlam",
        dataset_name="BEDLAM Synthetic Human Motion Benchmark",
        license="Non-Commercial Academic Research (MPI-IS)",
        commercial_allowed=False,
        has_paired_real_video=False,
        has_world_translation_gt=True,
        default_camera_convention="opencv_y_down",
    ),
    "3dpw": OpenMotionDatasetInfo(
        format_name="3dpw",
        dataset_name="3DPW (3D Poses in the Wild)",
        license="Non-Commercial Academic Research (MPI-IS / LUH)",
        commercial_allowed=False,
        has_paired_real_video=True,
        has_world_translation_gt=False,
        default_camera_convention="opencv_y_down",
    ),
}


@dataclass
class OpenMotionDatasetSample:
    """Canonicalized sample ready for MotionBench-v1 motion-matrix evaluation."""

    kinematics: MocapKinematics
    camera: CameraTrajectory | None = None
    camera_convention: CameraConvention = "opengl_y_up"
    valid_frame_mask: np.ndarray | None = None
    dataset_info: OpenMotionDatasetInfo | None = None
    source_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def axis_angle_to_rotmat(rotvec: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` Rodrigues axis-angle vectors to ``(..., 3, 3)`` SO(3) matrices."""
    rv = np.asarray(rotvec, dtype=np.float64)
    if rv.ndim < 1 or rv.shape[-1] != 3:
        raise ContractValidationError(
            f"Expected axis-angle array with last dimension 3, got shape {rv.shape}."
        )
    theta = np.linalg.norm(rv, axis=-1, keepdims=True)
    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)
    k = rv / safe_theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]

    zero = np.zeros_like(kx)
    k_mat = np.stack(
        [
            np.stack([zero, -kz, ky], axis=-1),
            np.stack([kz, zero, -kx], axis=-1),
            np.stack([-ky, kx, zero], axis=-1),
        ],
        axis=-2,
    )
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), k_mat.shape)
    sin_t = np.sin(theta)[..., None]
    one_minus_cos = (1.0 - np.cos(theta))[..., None]
    rot_exact = eye + sin_t * k_mat + one_minus_cos * (k_mat @ k_mat)

    # First-order Rodrigues fallback for tiny angles avoids 0/0 instability
    rx, ry, rz = rv[..., 0], rv[..., 1], rv[..., 2]
    rv_skew = np.stack(
        [
            np.stack([zero, -rz, ry], axis=-1),
            np.stack([rz, zero, -rx], axis=-1),
            np.stack([-ry, rx, zero], axis=-1),
        ],
        axis=-2,
    )
    rot_small = eye + rv_skew
    return np.where(small[..., None], rot_small, rot_exact)


def rotmat_to_quat_xyzw(matrices: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3, 3)`` SO(3) rotation matrices to ``(..., 4)`` unit xyzw quaternions."""
    arr = np.asarray(matrices, dtype=np.float64)
    lead = arr.shape[:-2]
    flat = arr.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4), dtype=np.float64)
    for i in range(flat.shape[0]):
        m = flat[i]
        tr = float(m[0, 0] + m[1, 1] + m[2, 2])
        if tr > 0.0:
            s = math.sqrt(max(tr + 1.0, 1e-15)) * 2.0
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
            s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-15)) * 2.0
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] >= m[2, 2]:
            s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-15)) * 2.0
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-15)) * 2.0
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float64)
        n = float(np.linalg.norm(q))
        out[i] = q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return out.reshape(*lead, 4)


def _enforce_hemisphere_continuity(quats_xyzw: np.ndarray) -> np.ndarray:
    """Flip antipodal signs along axis 0 so consecutive frames stay in the same hemisphere."""
    q = np.asarray(quats_xyzw, dtype=np.float64).copy()
    if q.ndim != 3 or q.shape[0] < 2:
        return q.astype(np.float32)
    for t in range(1, q.shape[0]):
        dots = np.sum(q[t] * q[t - 1], axis=-1)
        flip = dots < 0.0
        q[t, flip] *= -1.0
    return q.astype(np.float32)


def _estimate_foot_contacts(joints_3d: np.ndarray, fps: float) -> np.ndarray:
    """Estimate binary stance contacts ``(T, 2)`` from ankle speed & height near ground."""
    pts = np.asarray(joints_3d, dtype=np.float64)
    t_count = pts.shape[0]
    contacts = np.zeros((t_count, 2), dtype=np.float32)
    if t_count < 2 or pts.shape[1] < 9:
        return contacts
    dt = 1.0 / max(float(fps), 1.0)
    for foot_i, j_idx in enumerate((7, 8)):
        ankle = pts[:, j_idx, :]
        vel = np.zeros(t_count, dtype=np.float64)
        vel[1:] = np.linalg.norm(ankle[1:] - ankle[:-1], axis=-1) / dt
        vel[0] = vel[1]
        y_floor = float(np.percentile(ankle[:, 1], 10.0))
        contacts[:, foot_i] = ((vel < 0.18) & ((ankle[:, 1] - y_floor) < 0.08)).astype(np.float32)
    return contacts


def _build_smpl22_kinematics(
    poses_aa_22: np.ndarray,
    root_trans: np.ndarray,
    *,
    fps: float,
    world_rot_mat: np.ndarray | None = None,
    betas: np.ndarray | None = None,
    joint_positions_override: np.ndarray | None = None,
    max_frames: int | None = None,
    valid_mask: np.ndarray | None = None,
) -> tuple[MocapKinematics, np.ndarray | None]:
    """Convert SMPL-22 axis-angle ``(T, 22, 3)`` + root translation to canonical Y-up ``MocapKinematics``."""
    aa = np.asarray(poses_aa_22, dtype=np.float64)
    tr = np.asarray(root_trans, dtype=np.float64)
    if aa.ndim != 3 or aa.shape[1] < 22 or aa.shape[2] != 3:
        raise ContractValidationError(
            f"Expected SMPL axis-angle poses shape (T, >=22, 3), got {aa.shape}."
        )
    t_count = min(aa.shape[0], tr.shape[0])
    aa = aa[:t_count, :22, :]
    tr = tr[:t_count, :3]

    mask_out: np.ndarray | None = None
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool).ravel()[:t_count]
        if vm.shape[0] == t_count and np.any(vm):
            aa = aa[vm]
            tr = tr[vm]
            if joint_positions_override is not None:
                joint_positions_override = np.asarray(joint_positions_override, dtype=np.float64)[
                    :t_count
                ][vm]
            mask_out = vm
            t_count = int(aa.shape[0])

    if max_frames is not None and max_frames > 0 and t_count > max_frames:
        aa = aa[:max_frames]
        tr = tr[:max_frames]
        if joint_positions_override is not None:
            joint_positions_override = np.asarray(joint_positions_override, dtype=np.float64)[
                :max_frames
            ]
        t_count = max_frames

    local_mats = axis_angle_to_rotmat(aa)  # (T, 22, 3, 3)
    if world_rot_mat is not None:
        r_w = np.asarray(world_rot_mat, dtype=np.float64)
        local_mats[:, 0] = r_w[None, :, :] @ local_mats[:, 0]
        tr = tr @ r_w.T
        if joint_positions_override is not None:
            joint_positions_override = (
                np.asarray(joint_positions_override, dtype=np.float64) @ r_w.T
            )

    quats = _enforce_hemisphere_continuity(rotmat_to_quat_xyzw(local_mats))
    rest = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)

    if joint_positions_override is not None and joint_positions_override.shape[1] >= 22:
        positions = np.asarray(joint_positions_override[:, :22, :3], dtype=np.float32)
    else:
        positions = forward_kinematics_positions(
            tr.astype(np.float32),
            quats,
            SMPL22_PARENTS,
            rest,
        )

    contacts = _estimate_foot_contacts(positions, fps)
    betas_arr = np.asarray(betas, dtype=np.float32).ravel() if betas is not None else None
    kin = MocapKinematics(
        frame_count=int(positions.shape[0]),
        joint_names=list(SMPL22_JOINT_NAMES),
        joint_positions=positions,
        foot_contacts=contacts,
        joint_rotations_xyzw=quats,
        root_translations=tr.astype(np.float32),
        parent_indices=list(SMPL22_PARENTS),
        rest_local_positions=rest,
        fps=float(fps),
        skeleton_convention="smpl22",
        smpl_betas=betas_arr,
    )
    return kin, mask_out


def _build_camera_trajectory(
    extrinsics_w2c: np.ndarray | None,
    intrinsics_k: np.ndarray | None,
    *,
    frame_count: int,
    world_rot_mat: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    max_frames: int | None = None,
    convention: Any = None,
) -> CameraTrajectory | None:
    """Normalize ``(T, 4, 4)`` W2C extrinsics + ``(3, 3)`` K matrix into :class:`CameraTrajectory`."""
    if extrinsics_w2c is None and intrinsics_k is None:
        return None

    intr: dict[str, float] = {"fx": 1000.0, "fy": 1000.0, "cx": 960.0, "cy": 540.0}
    if intrinsics_k is not None:
        k = np.asarray(intrinsics_k, dtype=np.float64)
        if k.ndim == 3:
            k = k[0]
        if k.shape == (3, 3):
            intr = {
                "fx": float(k[0, 0]),
                "fy": float(k[1, 1]),
                "cx": float(k[0, 2]),
                "cy": float(k[1, 2]),
            }

    from synapse.render_core.coord_bridge import CoordConvention, normalize_coord_convention

    cam_conv = (
        normalize_coord_convention(convention) if convention is not None else CoordConvention.OPENCV
    )
    ext_list: list[CameraExtrinsics] = []
    if extrinsics_w2c is not None:
        mats = np.asarray(extrinsics_w2c, dtype=np.float64)
        if mats.ndim == 2 and mats.shape == (4, 4):
            mats = np.broadcast_to(mats[None, :, :], (frame_count, 4, 4)).copy()
        if valid_mask is not None and mats.shape[0] >= valid_mask.shape[0]:
            mats = mats[: valid_mask.shape[0]][valid_mask]
        if max_frames is not None and max_frames > 0 and mats.shape[0] > max_frames:
            mats = mats[:max_frames]

        # If world points were transformed by p_new = R_w @ p_old, then W2C updates as
        # [R_c2w_inv | t] -> R_new = R_old @ R_w.T so R_new @ p_new + t == R_old @ p_old + t.
        r_w_t = np.asarray(world_rot_mat, dtype=np.float64).T if world_rot_mat is not None else None
        for f_idx in range(mats.shape[0]):
            m = mats[f_idx].copy()
            if r_w_t is not None:
                m[:3, :3] = m[:3, :3] @ r_w_t
            r, t = m[:3, :3], m[:3, 3]
            ext_list.append(
                CameraExtrinsics(
                    frame=f_idx,
                    transform=m.astype(np.float32),
                    position=(-(r.T @ t)).astype(np.float32),
                    rotation_matrix=r.astype(np.float32),
                    yaw_rad=float(math.atan2(r[0, 2], r[2, 2])),
                    convention=cam_conv,
                )
            )

    return CameraTrajectory(
        frame_count=len(ext_list) if ext_list else frame_count,
        intrinsics=intr,
        extrinsics=ext_list,
        convention=cam_conv,
    )


def _load_mapping_file(path: Path, *, allow_pickle: bool = True) -> dict[str, Any]:
    """Load a ``.npz``, ``.json``, or trusted academic ``.pkl`` annotation mapping."""
    if not path.is_file():
        raise AssetNotFoundError(
            f"Open motion dataset file not found: {path}",
            agent_fix_hint="Check the dataset path or stage the benchmark annotation file locally.",
        )
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return {str(k): data[k] for k in data.files}
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ContractValidationError(f"Expected JSON object in '{path}'.")
        return raw
    if suffix in (".pkl", ".pickle"):
        if not allow_pickle:
            raise ContractValidationError(
                f"Pickle loading disabled for '{path}'. Convert to .npz or pass allow_pickle=True.",
                agent_fix_hint="Only enable allow_pickle=True for trusted official academic dataset archives.",
            )
        from synapse.mocap._safe_pickle import safe_restricted_pickle_load

        obj = safe_restricted_pickle_load(path)
        if not isinstance(obj, dict):
            raise ContractValidationError(f"Expected dict payload inside '{path}'.")
        return obj
    raise ContractValidationError(
        f"Unsupported open motion annotation file extension '{suffix}' for '{path}'."
    )


def _resample_indices(num_frames: int, src_fps: float, target_fps: float | None) -> np.ndarray:
    """Compute nearest-frame resampling indices when downsampling (e.g. 60fps -> 30fps)."""
    if (
        target_fps is None
        or target_fps <= 0.0
        or abs(src_fps - target_fps) < 0.25
        or num_frames < 2
    ):
        return np.arange(num_frames, dtype=np.int64)
    duration = (num_frames - 1) / max(src_fps, 1.0)
    out_n = max(2, round(duration * target_fps) + 1)
    idx = np.round(np.linspace(0.0, num_frames - 1, out_n)).astype(np.int64)
    return np.clip(idx, 0, num_frames - 1)


def load_emdb_sequence(
    path: str | Path,
    *,
    fps: float = 30.0,
    max_frames: int | None = None,
    use_good_frames_mask: bool = True,
    allow_pickle: bool = True,
) -> OpenMotionDatasetSample:
    """Load an EMDB sequence (``*_data.pkl`` or flattened ``.npz``) into canonical SMPL-22."""
    p = Path(path)
    raw = _load_mapping_file(p, allow_pickle=allow_pickle)

    smpl_raw = raw.get("smpl")
    smpl_block: dict[str, Any] = smpl_raw if isinstance(smpl_raw, dict) else raw
    poses_root = np.asarray(smpl_block["poses_root"], dtype=np.float64)
    poses_body = np.asarray(smpl_block["poses_body"], dtype=np.float64)
    trans = np.asarray(smpl_block["trans"], dtype=np.float64)
    betas = smpl_block.get("betas")
    t_count = min(poses_root.shape[0], poses_body.shape[0], trans.shape[0])

    # EMDB poses_root: (T, 3), poses_body: (T, 69) -> take first 21 body joints (63 dims)
    body_21 = poses_body[:t_count, :63].reshape(t_count, 21, 3)
    poses_22 = np.concatenate([poses_root[:t_count, None, :3], body_21], axis=1)

    good_mask = raw.get("good_frames_mask") if use_good_frames_mask else None
    seq_fps = float(raw.get("fps", fps))
    kin, applied_mask = _build_smpl22_kinematics(
        poses_22,
        trans[:t_count],
        fps=seq_fps,
        world_rot_mat=None,  # EMDB world space is already Y-up gravity-aligned
        betas=betas,
        max_frames=max_frames,
        valid_mask=good_mask,
    )

    cam_raw = raw.get("camera")
    cam_block: dict[str, Any] = cam_raw if isinstance(cam_raw, dict) else raw
    cam_ext = cam_block.get("extrinsics", raw.get("cam_extrinsics"))
    cam_int = cam_block.get("intrinsics", raw.get("cam_intrinsics"))
    camera = _build_camera_trajectory(
        cam_ext,
        cam_int,
        frame_count=kin.frame_count,
        world_rot_mat=None,
        valid_mask=applied_mask,
        max_frames=max_frames,
    )
    return OpenMotionDatasetSample(
        kinematics=kin,
        camera=camera,
        camera_convention="opencv_y_down",
        valid_frame_mask=applied_mask,
        dataset_info=OPEN_MOTION_DATASET_CATALOG["emdb"],
        source_path=p,
        metadata={
            "name": str(raw.get("name", p.stem)),
            "gender": str(raw.get("gender", "neutral")),
        },
    )


def load_aistpp_sequence(
    path: str | Path,
    *,
    camera_json_path: str | Path | None = None,
    camera_name: str = "c01",
    src_fps: float = 60.0,
    target_fps: float | None = 30.0,
    max_frames: int | None = None,
    allow_pickle: bool = True,
) -> OpenMotionDatasetSample:
    """Load an AIST++ dance sequence (``.pkl`` / ``.npz``) + optional camera calibration JSON."""
    p = Path(path)
    raw = _load_mapping_file(p, allow_pickle=allow_pickle)

    poses_flat = np.asarray(raw["smpl_poses"], dtype=np.float64)
    trans = np.asarray(raw["smpl_trans"], dtype=np.float64)
    scaling_val = float(np.asarray(raw.get("smpl_scaling", 1.0), dtype=np.float64).ravel()[0])
    # Official AIST++ stores smpl_trans in centimetre-like world units (~93..100 scale factor)
    if scaling_val > 10.0:
        trans = trans / scaling_val

    t_count = min(poses_flat.shape[0], trans.shape[0])
    idx = _resample_indices(t_count, src_fps, target_fps)
    out_fps = float(target_fps) if (target_fps is not None and target_fps > 0.0) else float(src_fps)
    poses_22 = poses_flat[idx, :66].reshape(-1, 22, 3)
    trans_rs = trans[idx, :3]

    kin, _ = _build_smpl22_kinematics(
        poses_22,
        trans_rs,
        fps=out_fps,
        world_rot_mat=None,
        max_frames=max_frames,
    )

    camera: CameraTrajectory | None = None
    if camera_json_path is not None:
        cp = Path(camera_json_path)
        if not cp.is_file():
            raise AssetNotFoundError(f"AIST++ camera calibration JSON not found: {cp}")
        cam_entries = json.loads(cp.read_text(encoding="utf-8"))
        chosen: dict[str, Any] | None = None
        if isinstance(cam_entries, list):
            for entry in cam_entries:
                if isinstance(entry, dict) and str(entry.get("name", "")) == camera_name:
                    chosen = entry
                    break
            if chosen is None and cam_entries and isinstance(cam_entries[0], dict):
                chosen = cam_entries[0]
        elif isinstance(cam_entries, dict):
            chosen = cam_entries

        if chosen is not None:
            r_vec = np.asarray(chosen.get("rotation", [0.0, 0.0, 0.0]), dtype=np.float64)
            t_vec = np.asarray(chosen.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
            if scaling_val > 10.0:
                t_vec = t_vec / scaling_val
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = axis_angle_to_rotmat(r_vec)
            w2c[:3, 3] = t_vec
            k_mat = np.asarray(
                chosen.get(
                    "matrix",
                    [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]],
                ),
                dtype=np.float64,
            )
            camera = _build_camera_trajectory(
                w2c,
                k_mat,
                frame_count=kin.frame_count,
                max_frames=max_frames,
            )

    return OpenMotionDatasetSample(
        kinematics=kin,
        camera=camera,
        camera_convention="opencv_y_down",
        dataset_info=OPEN_MOTION_DATASET_CATALOG["aistpp"],
        source_path=p,
        metadata={"camera_name": camera_name, "smpl_scaling": scaling_val},
    )


def load_amass_npz_sequence(
    path: str | Path,
    *,
    dataset_kind: Literal["amass", "bedlam"] = "amass",
    target_fps: float | None = 30.0,
    max_frames: int | None = None,
    convert_zup_to_yup: bool | None = None,
) -> OpenMotionDatasetSample:
    """Load an AMASS or BEDLAM ``.npz`` motion sequence into canonical Y-up metric SMPL-22."""
    p = Path(path)
    raw = _load_mapping_file(p, allow_pickle=False)

    poses_flat = np.asarray(raw["poses"], dtype=np.float64)
    trans = np.asarray(raw["trans"], dtype=np.float64)
    betas = raw.get("betas")
    fps_raw = raw.get("mocap_framerate", raw.get("mocap_frame_rate", raw.get("fps", 30.0)))
    src_fps = float(np.asarray(fps_raw, dtype=np.float64).ravel()[0])

    t_count = min(poses_flat.shape[0], trans.shape[0])
    idx = _resample_indices(t_count, src_fps, target_fps)
    out_fps = float(target_fps) if (target_fps is not None and target_fps > 0.0) else src_fps
    poses_22 = poses_flat[idx, :66].reshape(-1, 22, 3)
    trans_rs = trans[idx, :3]

    do_z2y = (dataset_kind == "amass") if convert_zup_to_yup is None else bool(convert_zup_to_yup)
    world_rot = _get_zup_to_yup_basis() if do_z2y else None

    kin, _ = _build_smpl22_kinematics(
        poses_22,
        trans_rs,
        fps=out_fps,
        world_rot_mat=world_rot,
        betas=betas,
        max_frames=max_frames,
    )
    cam_ext = raw.get("cam_ext", raw.get("camera_extrinsics"))
    cam_int = raw.get("cam_int", raw.get("camera_intrinsics"))
    if cam_ext is not None and np.asarray(cam_ext).ndim == 3:
        cam_ext = np.asarray(cam_ext)[idx]
    camera = _build_camera_trajectory(
        cam_ext,
        cam_int,
        frame_count=kin.frame_count,
        world_rot_mat=world_rot,
        max_frames=max_frames,
    )
    info = OPEN_MOTION_DATASET_CATALOG[dataset_kind]
    return OpenMotionDatasetSample(
        kinematics=kin,
        camera=camera,
        camera_convention=info.default_camera_convention,
        dataset_info=info,
        source_path=p,
        metadata={"src_fps": src_fps, "zup_converted": do_z2y},
    )


def load_3dpw_sequence(
    path: str | Path,
    *,
    person_index: int = 0,
    fps: float = 30.0,
    max_frames: int | None = None,
    convert_opencv_to_yup: bool = True,
    allow_pickle: bool = True,
) -> OpenMotionDatasetSample:
    """Load a 3DPW sequence (``sequenceFiles/*.pkl`` or ``.npz``) for *person_index*."""
    p = Path(path)
    raw = _load_mapping_file(p, allow_pickle=allow_pickle)

    poses_all = raw["poses"]
    trans_all = raw["trans"]
    betas_all = raw.get("betas")
    valid_all = raw.get("campose_valid")

    if isinstance(poses_all, (list, tuple)) or (
        isinstance(poses_all, np.ndarray) and poses_all.ndim == 3
    ):
        person_count = len(poses_all)
        if not (0 <= person_index < person_count):
            raise ContractValidationError(
                f"3DPW person_index={person_index} out of range [0, {person_count - 1}]."
            )
        poses_p = np.asarray(poses_all[person_index], dtype=np.float64)
        trans_p = np.asarray(trans_all[person_index], dtype=np.float64)
        betas_p = (
            np.asarray(betas_all[person_index], dtype=np.float64) if betas_all is not None else None
        )
        valid_p = np.asarray(valid_all[person_index], dtype=bool) if valid_all is not None else None
    else:
        person_count = 1
        poses_p = np.asarray(poses_all, dtype=np.float64)
        trans_p = np.asarray(trans_all, dtype=np.float64)
        betas_p = np.asarray(betas_all, dtype=np.float64) if betas_all is not None else None
        valid_p = np.asarray(valid_all, dtype=bool) if valid_all is not None else None

    t_count = min(poses_p.shape[0], trans_p.shape[0])
    poses_22 = poses_p[:t_count, :66].reshape(t_count, 22, 3)
    world_rot = _get_opencv_to_yup_basis() if convert_opencv_to_yup else None

    kin, applied_mask = _build_smpl22_kinematics(
        poses_22,
        trans_p[:t_count, :3],
        fps=float(raw.get("fps", fps)),
        world_rot_mat=world_rot,
        betas=betas_p,
        max_frames=max_frames,
        valid_mask=valid_p,
    )
    camera = _build_camera_trajectory(
        raw.get("cam_poses"),
        raw.get("cam_intrinsics"),
        frame_count=kin.frame_count,
        world_rot_mat=world_rot,
        valid_mask=applied_mask,
        max_frames=max_frames,
    )
    return OpenMotionDatasetSample(
        kinematics=kin,
        camera=camera,
        camera_convention="opencv_y_down",
        valid_frame_mask=applied_mask,
        dataset_info=OPEN_MOTION_DATASET_CATALOG["3dpw"],
        source_path=p,
        metadata={"person_index": person_index, "person_count": person_count},
    )


def detect_open_motion_format(path: str | Path, *, allow_pickle: bool = True) -> OpenMotionFormat:
    """Heuristically detect open-source motion GT file format from keys."""
    p = Path(path)
    raw = _load_mapping_file(p, allow_pickle=allow_pickle)
    keys = set(raw.keys())
    if "meta_json" in keys and "joint_positions" in keys:
        return "synapse_npz"
    if "smpl" in keys or ("poses_root" in keys and "poses_body" in keys):
        return "emdb"
    if "smpl_poses" in keys and "smpl_trans" in keys:
        return "aistpp"
    if "cam_poses" in keys and "poses" in keys:
        return "3dpw"
    if "poses" in keys and "trans" in keys:
        if "cam_ext" in keys or "camera_extrinsics" in keys:
            return "bedlam"
        return "amass"
    raise ContractValidationError(
        f"Unable to infer open motion dataset format for '{p}' (keys={sorted(keys)[:10]})."
    )


def load_open_motion_gt(
    path: str | Path,
    *,
    dataset_format: OpenMotionFormat = "auto",
    camera_json_path: str | Path | None = None,
    person_index: int = 0,
    target_fps: float | None = 30.0,
    max_frames: int | None = None,
    allow_pickle: bool = True,
) -> OpenMotionDatasetSample:
    """Load any supported open-source motion GT format into canonical SMPL-22 + CameraTrajectory."""
    p = Path(path)
    fmt: OpenMotionFormat = (
        detect_open_motion_format(p, allow_pickle=allow_pickle)
        if dataset_format == "auto"
        else dataset_format
    )
    if fmt == "synapse_npz":
        kin = MocapKinematics.from_npz(p)
        return OpenMotionDatasetSample(
            kinematics=kin,
            camera=None,
            camera_convention="opengl_y_up",
            source_path=p,
        )
    if fmt == "emdb":
        return load_emdb_sequence(p, max_frames=max_frames, allow_pickle=allow_pickle)
    if fmt == "aistpp":
        return load_aistpp_sequence(
            p,
            camera_json_path=camera_json_path,
            target_fps=target_fps,
            max_frames=max_frames,
            allow_pickle=allow_pickle,
        )
    if fmt == "amass":
        return load_amass_npz_sequence(
            p, dataset_kind="amass", target_fps=target_fps, max_frames=max_frames
        )
    if fmt == "bedlam":
        return load_amass_npz_sequence(
            p, dataset_kind="bedlam", target_fps=target_fps, max_frames=max_frames
        )
    if fmt == "3dpw":
        return load_3dpw_sequence(
            p, person_index=person_index, max_frames=max_frames, allow_pickle=allow_pickle
        )
    raise ContractValidationError(f"Unsupported dataset_format '{fmt}'.")


__all__ = [
    "OPEN_MOTION_DATASET_CATALOG",
    "CameraConvention",
    "OpenMotionDatasetInfo",
    "OpenMotionDatasetSample",
    "OpenMotionFormat",
    "axis_angle_to_rotmat",
    "detect_open_motion_format",
    "load_3dpw_sequence",
    "load_aistpp_sequence",
    "load_amass_npz_sequence",
    "load_emdb_sequence",
    "load_open_motion_gt",
    "rotmat_to_quat_xyzw",
]

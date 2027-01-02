"""Pure-NumPy 201-dim ``o6dp`` motion codec & zero-slip IK bridge (SYN-RFC-0075).

Implements exact byte-level mathematical interoperability with Tencent HY-Motion 1.0
(``o6dp`` 201-dim Right-Handed Y-Up ``+Z`` forward ``+X`` character-left, metres, 30 fps)
with ZERO ``torch``, ``scipy``, or ``fbxsdkpy`` core dependencies (``R-PY-01`` / ``NEG-HM03``):

- ``[0:3]``: global pelvis root translation ``transl`` (metres)
- ``[3:9]``: pelvis global orientation as row-major 6D rotation ``[R[0, :], R[1, :]]``
- ``[9:135]``: 21 body joint local 6D rotations aligned 1:1 with ``SMPL22_JOINT_NAMES[1:22]``
- ``[135:201]``: 22x3 pelvis-local auxiliary 3D joint positions (``Std[135:138] < 1e-3``)
- Explicit ``WXYZ <-> XYZW`` quaternion conversion, pure-NumPy Vandermonde Savitzky-Golay
  ``(window=11, poly=5)``, 4x4 Markley quaternion Gaussian smoothing (``sigma=1.0``),
  bone-length calibration, floor/ankle-clearance alignment, and
  :func:`~synapse.mocap.kinematics.apply_zero_slip_ik_with_rotations` zero-slip grounding.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.mocap.kinematics import apply_zero_slip_ik_with_rotations
from synapse.mocap.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    _infer_leg_joint_indices,
    forward_kinematics_positions,
)
from synapse.mocap.types import MocapKinematics

__all__ = [
    "HYMOTION_ANKLE_SOLE_CLEARANCE_M",
    "HYMOTION_DEFAULT_LICENSE_ID",
    "HYMOTION_FPS",
    "HYMOTION_MAX_FRAMES",
    "HYMOTION_MIN_FRAMES",
    "HYMOTION_SMPL22_REST_LOCAL_POSITIONS_M",
    "O6DP_DIM",
    "O6DP_STD_MASK_EPS",
    "HyMotionDecodeConfig",
    "HyMotionStats",
    "build_synthetic_o6dp_walk_fixture",
    "compute_hymotion_foot_contacts",
    "decode_o6dp_array",
    "decode_o6dp_to_kinematics",
    "denormalize_o6dp",
    "encode_kinematics_to_o6dp",
    "encode_o6dp_array",
    "enforce_quaternion_continuity",
    "gaussian_markley_quat_smooth",
    "load_hymotion_stats",
    "matrix_to_quat_xyzw",
    "matrix_to_rotation_6d_row_major",
    "normalize_o6dp",
    "quat_wxyz_to_xyzw",
    "quat_xyzw_to_matrix",
    "quat_xyzw_to_wxyz",
    "resolve_hymotion_stats_dir",
    "rotation_6d_to_matrix_row_major",
    "savgol_smooth_trajectory",
    "validate_o6dp_tensor",
]

O6DP_DIM: int = 201
O6DP_STD_MASK_EPS: float = 1e-3
HYMOTION_FPS: float = 30.0
HYMOTION_MIN_FRAMES: int = 20
HYMOTION_MAX_FRAMES: int = 360
HYMOTION_ANKLE_SOLE_CLEARANCE_M: float = 0.055
HYMOTION_DEFAULT_LICENSE_ID: str = "Tencent-HY-Motion-1.0-Community"

# Canonical SMPL-H / HY-Motion neutral 22-joint T-pose local bone offsets (child - parent, metres).
# Right-handed Y-up, +Z forward, +X character left (~1.73 m adult; pelvis-to-foot = 0.94 m).
HYMOTION_SMPL22_REST_LOCAL_POSITIONS_M: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.94, 0.0),  # 0 pelvis
    (0.088, -0.068, 0.0),  # 1 left_hip
    (-0.088, -0.068, 0.0),  # 2 right_hip
    (0.0, 0.112, 0.0),  # 3 spine1
    (0.0, -0.412, 0.0),  # 4 left_knee
    (0.0, -0.412, 0.0),  # 5 right_knee
    (0.0, 0.134, 0.0),  # 6 spine2
    (0.0, -0.405, 0.0),  # 7 left_ankle
    (0.0, -0.405, 0.0),  # 8 right_ankle
    (0.0, 0.142, 0.0),  # 9 spine3
    (0.0, -0.055, 0.125),  # 10 left_foot
    (0.0, -0.055, 0.125),  # 11 right_foot
    (0.0, 0.165, 0.0),  # 12 neck
    (0.062, 0.092, 0.0),  # 13 left_collar
    (-0.062, 0.092, 0.0),  # 14 right_collar
    (0.0, 0.122, 0.0),  # 15 head
    (0.114, 0.0, 0.0),  # 16 left_shoulder
    (-0.114, 0.0, 0.0),  # 17 right_shoulder
    (0.262, 0.0, 0.0),  # 18 left_elbow
    (-0.262, 0.0, 0.0),  # 19 right_elbow
    (0.252, 0.0, 0.0),  # 20 left_wrist
    (-0.252, 0.0, 0.0),  # 21 right_wrist
)


@dataclass(frozen=True)
class HyMotionStats:
    """Normalization statistics ``Mean.npy`` / ``Std.npy`` for 201-dim ``o6dp`` vectors."""

    mean: np.ndarray  # (201,) float64
    std: np.ndarray  # (201,) float64
    active_mask: np.ndarray  # (201,) bool where std >= O6DP_STD_MASK_EPS

    @classmethod
    def identity(cls) -> HyMotionStats:
        """Return identity (no-op) statistics for already-denormalized ``o6dp`` arrays."""
        mean = np.zeros((O6DP_DIM,), dtype=np.float64)
        std = np.ones((O6DP_DIM,), dtype=np.float64)
        std[135:138] = 0.0
        return cls(mean=mean, std=std, active_mask=(std >= O6DP_STD_MASK_EPS))


@dataclass(frozen=True)
class HyMotionDecodeConfig:
    """Configuration for decoding ``o6dp`` into grounded :class:`MocapKinematics`."""

    fps: float = HYMOTION_FPS
    is_normalized: bool = False
    apply_smoothing: bool = True
    savgol_window: int = 11
    savgol_polyorder: int = 5
    quat_smooth_sigma: float = 1.0
    calibrate_bone_lengths_from_aux: bool = True
    align_ground_min_y: bool = True
    ankle_sole_clearance_m: float = HYMOTION_ANKLE_SOLE_CLEARANCE_M
    apply_zero_slip_ik: bool = True
    ik_backend: Literal["auto", "native", "python"] = "python"
    strict_slip_gate: bool = False
    max_foot_slide_cm: float = 0.5
    provenance: str = "hy_motion_1_0_lite"
    license_id: str = HYMOTION_DEFAULT_LICENSE_ID


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_hymotion_stats_dir(explicit_dir: str | Path | None = None) -> Path:
    """Resolve HY-Motion ``stats/`` directory containing ``Mean.npy`` and ``Std.npy``.

    Priority: explicit argument -> ``SYNAPSE_HYMOTION_STATS_DIR`` ->
    ``$DERVGEN_CAS_DIR/hy_motion_1_0/stats`` (fallback ``~/.cache/dervgen/cas/...``).
    Raises :class:`AssetNotFoundError` (ExitCode 20) if directory or files are missing.
    """
    candidates: list[Path] = []
    if explicit_dir is not None and str(explicit_dir).strip():
        candidates.append(Path(explicit_dir))
    env_dir = os.environ.get("SYNAPSE_HYMOTION_STATS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    cas_root = os.environ.get("DERVGEN_CAS_DIR", "").strip()
    if cas_root:
        candidates.append(Path(cas_root) / "hy_motion_1_0" / "stats")
    candidates.append(Path.home() / ".cache" / "dervgen" / "cas" / "hy_motion_1_0" / "stats")

    for cand in candidates:
        if (cand / "Mean.npy").is_file() and (cand / "Std.npy").is_file():
            return cand

    raise AssetNotFoundError(
        "HY-Motion normalization stats (Mean.npy, Std.npy) not found in any search path.",
        agent_fix_hint=(
            "Run scripts/fetch_hymotion_assets.py or set SYNAPSE_HYMOTION_STATS_DIR to a "
            "directory containing Mean.npy and Std.npy."
        ),
        details={"searched": [str(c) for c in candidates]},
    )


def load_hymotion_stats(
    stats_dir: str | Path | None = None,
    *,
    expected_sha256: dict[str, str] | None = None,
) -> HyMotionStats:
    """Load ``Mean.npy`` and ``Std.npy`` strictly with ``allow_pickle=False`` (NEG-HM04)."""
    root = resolve_hymotion_stats_dir(stats_dir)
    mean_path = root / "Mean.npy"
    std_path = root / "Std.npy"

    sha_manifest: dict[str, str] = {}
    sha_file = root / "sha256.json"
    if sha_file.is_file():
        try:
            raw_sha = json.loads(sha_file.read_text(encoding="utf-8"))
            if isinstance(raw_sha, dict):
                sha_manifest = {str(k): str(v).lower() for k, v in raw_sha.items()}
        except Exception as exc:
            raise ContractValidationError(
                f"Malformed sha256.json in HY-Motion stats dir {root}: {exc}",
                agent_fix_hint="Regenerate stats/sha256.json with valid JSON.",
            ) from exc
    if expected_sha256 is not None:
        sha_manifest.update({str(k): str(v).lower() for k, v in expected_sha256.items()})

    for fname, fpath in (("Mean.npy", mean_path), ("Std.npy", std_path)):
        expected = sha_manifest.get(fname)
        if expected:
            actual = _compute_file_sha256(fpath).lower()
            if actual != expected:
                raise AssetNotFoundError(
                    f"SHA-256 mismatch for HY-Motion stats file {fpath}: "
                    f"expected {expected}, got {actual}.",
                    agent_fix_hint="Re-fetch verified HY-Motion stats files via CAS.",
                )

    try:
        mean = np.asarray(np.load(str(mean_path), allow_pickle=False), dtype=np.float64)
        std = np.asarray(np.load(str(std_path), allow_pickle=False), dtype=np.float64)
    except ValueError as exc:
        raise ContractValidationError(
            f"Refused pickled or unreadable HY-Motion stats array in {root}: {exc}",
            agent_fix_hint="Ensure Mean.npy and Std.npy are numeric pickle-free .npy arrays.",
        ) from exc

    if mean.shape != (O6DP_DIM,) or std.shape != (O6DP_DIM,):
        raise ContractValidationError(
            f"HY-Motion stats must have shape ({O6DP_DIM},), got Mean={mean.shape}, Std={std.shape}.",
            agent_fix_hint="Provide official 201-dim HY-Motion Mean.npy and Std.npy.",
        )
    if not (bool(np.all(np.isfinite(mean))) and bool(np.all(np.isfinite(std)))):
        raise ContractValidationError(
            "HY-Motion Mean.npy / Std.npy contains non-finite values.",
            agent_fix_hint="Replace corrupted HY-Motion stats files.",
        )
    if bool(np.any(std < 0.0)):
        raise ContractValidationError(
            "HY-Motion Std.npy contains negative entries.",
            agent_fix_hint="Ensure Std.npy holds non-negative standard deviations.",
        )

    return HyMotionStats(mean=mean, std=std, active_mask=(std >= O6DP_STD_MASK_EPS))


def validate_o6dp_tensor(
    o6dp: np.ndarray,
    *,
    enforce_frame_bounds: bool = True,
) -> np.ndarray:
    """Validate ``o6dp`` shape ``(T, 201)``, finiteness, and ``[20, 360]`` frame range (NEG-HM06)."""
    arr = np.asarray(o6dp, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != O6DP_DIM:
        raise ContractValidationError(
            f"Expected 2D o6dp array of shape (T, {O6DP_DIM}), got {arr.shape}.",
            agent_fix_hint=f"Reshape or pad input to (T, {O6DP_DIM}) float32/float64.",
        )
    t_count = int(arr.shape[0])
    if enforce_frame_bounds and (t_count < HYMOTION_MIN_FRAMES or t_count > HYMOTION_MAX_FRAMES):
        raise ContractValidationError(
            f"HY-Motion o6dp frame count {t_count} out of legal range "
            f"[{HYMOTION_MIN_FRAMES}, {HYMOTION_MAX_FRAMES}] (0.67s..12.0s @ 30fps; NEG-HM06).",
            agent_fix_hint=(
                f"Generate between {HYMOTION_MIN_FRAMES} and {HYMOTION_MAX_FRAMES} frames "
                "(duration_sec in [0.67, 12.0]); silent truncation is forbidden."
            ),
        )
    if t_count < 1:
        raise ContractValidationError(
            "o6dp tensor must contain at least 1 frame.",
            agent_fix_hint="Supply non-empty motion frames.",
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ContractValidationError(
            "o6dp tensor contains NaN or Inf values (NEG-HM06).",
            agent_fix_hint="Inspect upstream diffusion output for numerical divergence.",
        )
    return arr


def denormalize_o6dp(o6dp_norm: np.ndarray, stats: HyMotionStats) -> np.ndarray:
    """Denormalize ``o6dp`` safely masking near-zero ``Std < 1e-3`` dimensions."""
    arr = validate_o6dp_tensor(o6dp_norm, enforce_frame_bounds=False)
    safe_std = np.where(stats.active_mask, stats.std, 0.0)
    return np.asarray(arr * safe_std[None, :] + stats.mean[None, :], dtype=np.float64)


def normalize_o6dp(o6dp_raw: np.ndarray, stats: HyMotionStats) -> np.ndarray:
    """Normalize raw ``o6dp`` safely zeroing near-zero ``Std < 1e-3`` dimensions."""
    arr = validate_o6dp_tensor(o6dp_raw, enforce_frame_bounds=False)
    denom = np.where(stats.active_mask, stats.std, 1.0)
    out = (arr - stats.mean[None, :]) / denom[None, :]
    return np.asarray(np.where(stats.active_mask[None, :], out, 0.0), dtype=np.float64)


def matrix_to_rotation_6d_row_major(rot_mats: np.ndarray) -> np.ndarray:
    """Encode ``(..., 3, 3)`` rotation matrices to row-major 6D ``[R[0, :], R[1, :]]``."""
    r = np.asarray(rot_mats, dtype=np.float64)
    if r.ndim < 2 or r.shape[-2:] != (3, 3):
        raise ContractValidationError(f"Expected (..., 3, 3) rotation matrix, got {r.shape}.")
    return np.concatenate([r[..., 0, :], r[..., 1, :]], axis=-1)


def rotation_6d_to_matrix_row_major(rot6d: np.ndarray) -> np.ndarray:
    """Decode row-major 6D ``(..., 6)`` to right-handed ``SO(3)`` ``(..., 3, 3)`` (det=+1)."""
    d6 = np.asarray(rot6d, dtype=np.float64)
    if d6.ndim < 1 or d6.shape[-1] != 6:
        raise ContractValidationError(f"Expected (..., 6) 6D rotation tensor, got {d6.shape}.")

    orig_shape = d6.shape[:-1]
    flat = d6.reshape(-1, 6)
    a1 = flat[:, 0:3]
    a2 = flat[:, 3:6]

    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    deg1 = (n1[:, 0] < 1e-8) | (~np.isfinite(n1[:, 0]))
    b1 = np.where(
        deg1[:, None], np.array([[1.0, 0.0, 0.0]], dtype=np.float64), a1 / np.maximum(n1, 1e-8)
    )

    dot12 = np.sum(b1 * a2, axis=-1, keepdims=True)
    u2 = a2 - dot12 * b1
    n2 = np.linalg.norm(u2, axis=-1, keepdims=True)
    deg2 = (n2[:, 0] < 1e-8) | (~np.isfinite(n2[:, 0]))
    if bool(np.any(deg2)):
        # Construct deterministic orthogonal fallback vector perpendicular to b1
        alt = np.where(
            np.abs(b1[:, 0:1]) < 0.9,
            np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
            np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
        )
        u2_alt = alt - np.sum(b1 * alt, axis=-1, keepdims=True) * b1
        u2 = np.where(deg2[:, None], u2_alt, u2)
        n2 = np.linalg.norm(u2, axis=-1, keepdims=True)

    b2 = u2 / np.maximum(n2, 1e-12)
    b3 = np.cross(b1, b2)
    b3 = b3 / np.maximum(np.linalg.norm(b3, axis=-1, keepdims=True), 1e-12)
    mats = np.stack([b1, b2, b3], axis=-2)  # rows are [b1, b2, b3]
    return mats.reshape(*orig_shape, 3, 3)


def quat_wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert HY-Motion ``(w, x, y, z)`` quaternions to Synapse ``(x, y, z, w)``."""
    arr = np.asarray(q_wxyz, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 4:
        raise ContractValidationError(f"Expected (..., 4) WXYZ quaternion, got {arr.shape}.")
    return np.stack([arr[..., 1], arr[..., 2], arr[..., 3], arr[..., 0]], axis=-1)


def quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert Synapse ``(x, y, z, w)`` quaternions to HY-Motion ``(w, x, y, z)``."""
    arr = np.asarray(q_xyzw, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 4:
        raise ContractValidationError(f"Expected (..., 4) XYZW quaternion, got {arr.shape}.")
    return np.stack([arr[..., 3], arr[..., 0], arr[..., 1], arr[..., 2]], axis=-1)


def matrix_to_quat_xyzw(rot_mats: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3, 3)`` rotation matrices to unit ``(x, y, z, w)`` quaternions (Shepperd).

    Preserves the natural Shepperd hemisphere sign without per-frame ``w >= 0`` clamping
    (``PLAN-0425 A10`` / ``Rule 28``) so rotations crossing 180 deg do not suffer spurious
    antipodal sign flips. Multi-frame callers MUST pass the resulting trajectory through
    :func:`enforce_quaternion_continuity` (or ``aether.coord.unwrap_quaternion_sequence``)
    to ensure temporal hemisphere continuity (``dot(q[t], q[t - 1]) >= 0``).
    """
    r = np.asarray(rot_mats, dtype=np.float64)
    if r.ndim < 2 or r.shape[-2:] != (3, 3):
        raise ContractValidationError(f"Expected (..., 3, 3) rotation matrix, got {r.shape}.")
    orig_shape = r.shape[:-2]
    m = r.reshape(-1, 3, 3)
    n = m.shape[0]
    q = np.zeros((n, 4), dtype=np.float64)

    for i in range(n):
        mi = m[i]
        tr = float(mi[0, 0] + mi[1, 1] + mi[2, 2])
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            qw = 0.25 * s
            qx = (mi[2, 1] - mi[1, 2]) / s
            qy = (mi[0, 2] - mi[2, 0]) / s
            qz = (mi[1, 0] - mi[0, 1]) / s
        elif mi[0, 0] > mi[1, 1] and mi[0, 0] > mi[2, 2]:
            s = math.sqrt(max(1.0 + float(mi[0, 0] - mi[1, 1] - mi[2, 2]), 1e-12)) * 2.0
            qw = (mi[2, 1] - mi[1, 2]) / s
            qx = 0.25 * s
            qy = (mi[0, 1] + mi[1, 0]) / s
            qz = (mi[0, 2] + mi[2, 0]) / s
        elif mi[1, 1] > mi[2, 2]:
            s = math.sqrt(max(1.0 + float(mi[1, 1] - mi[0, 0] - mi[2, 2]), 1e-12)) * 2.0
            qw = (mi[0, 2] - mi[2, 0]) / s
            qx = (mi[0, 1] + mi[1, 0]) / s
            qy = 0.25 * s
            qz = (mi[1, 2] + mi[2, 1]) / s
        else:
            s = math.sqrt(max(1.0 + float(mi[2, 2] - mi[0, 0] - mi[1, 1]), 1e-12)) * 2.0
            qw = (mi[1, 0] - mi[0, 1]) / s
            qx = (mi[0, 2] + mi[2, 0]) / s
            qy = (mi[1, 2] + mi[2, 1]) / s
            qz = 0.25 * s
        qi = np.array([qx, qy, qz, qw], dtype=np.float64)
        qn = float(np.linalg.norm(qi))
        qi = qi / max(qn, 1e-12)
        q[i] = qi
    return q.reshape(*orig_shape, 4)


def quat_xyzw_to_matrix(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert unit ``(x, y, z, w)`` quaternions ``(..., 4)`` to ``(..., 3, 3)`` rotation matrices."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    if q.ndim < 1 or q.shape[-1] != 4:
        raise ContractValidationError(f"Expected (..., 4) XYZW quaternion, got {q.shape}.")
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    qn = np.where(norms > 1e-12, q / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    x, y, z, w = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def _resolve_aether_unwrap_fn() -> Any | None:
    """Return ``aether.coord.unwrap_quaternion_sequence`` when ``aether-py>=1.0.7`` is installed."""
    try:
        aether_coord = importlib.import_module("aether.coord")
    except ImportError:
        return None
    return getattr(aether_coord, "unwrap_quaternion_sequence", None)


def enforce_quaternion_continuity(quats_xyzw: np.ndarray) -> np.ndarray:
    """Enforce hemisphere continuity along axis 0 so ``dot(q[t], q[t - 1]) >= 0`` (``INV-12``).

    Supports both ``(T, 4)`` single-joint trajectories and ``(T, J, 4)`` multi-joint
    trajectories in ``xyzw`` layout. Delegates to ``aether.coord.unwrap_quaternion_sequence``
    (SSOT in ``aether-py>=1.0.7``) whenever ``aether.coord`` is installed, falling back to
    the identical pure-NumPy sign-unwrap loop only in pure-NumPy environments without
    compiled ``aether-py`` optional extras.
    """
    q = np.array(quats_xyzw, dtype=np.float64, copy=True)
    if q.ndim == 2:
        if q.shape[1] != 4:
            raise ContractValidationError(
                f"Expected (T, 4) or (T, J, 4) quaternions, got {q.shape}."
            )
        if q.shape[0] <= 1:
            return q
        unwrap_fn = _resolve_aether_unwrap_fn()
        if unwrap_fn is not None:
            seq = np.ascontiguousarray(q, dtype=np.float32)
            return np.asarray(unwrap_fn(seq), dtype=np.float64)
        for t in range(1, q.shape[0]):
            if float(np.dot(q[t], q[t - 1])) < 0.0:
                q[t] = -q[t]
        return q
    if q.ndim == 3:
        if q.shape[2] != 4:
            raise ContractValidationError(
                f"Expected (T, 4) or (T, J, 4) quaternions, got {q.shape}."
            )
        if q.shape[0] <= 1:
            return q
        unwrap_fn = _resolve_aether_unwrap_fn()
        if unwrap_fn is not None:
            out = np.empty_like(q)
            for j in range(q.shape[1]):
                seq = np.ascontiguousarray(q[:, j, :], dtype=np.float32)
                out[:, j, :] = np.asarray(unwrap_fn(seq), dtype=np.float64)
            return out
        for t in range(1, q.shape[0]):
            dots = np.sum(q[t] * q[t - 1], axis=-1)
            flip = dots < 0.0
            q[t, flip] = -q[t, flip]
        return q
    raise ContractValidationError(f"Expected (T, 4) or (T, J, 4) quaternions, got {q.shape}.")


def _savgol_center_weights(window: int, polyorder: int) -> np.ndarray:
    """Closed-form pure-NumPy Vandermonde Savitzky-Golay smoothing kernel (zero scipy)."""
    half = window // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    vander = np.vander(x, N=polyorder + 1, increasing=True)  # (W, P+1)
    # Row 0 of pinv(V) = (V^T V)^-1 V^T gives the 0th-derivative center evaluation weights.
    pinv = np.linalg.pinv(vander)
    return np.asarray(pinv[0], dtype=np.float64)


def savgol_smooth_trajectory(
    traj: np.ndarray,
    *,
    window: int = 11,
    polyorder: int = 5,
) -> np.ndarray:
    """Pure-NumPy Savitzky-Golay filter along axis 0 for ``(T, ...)`` trajectories."""
    arr = np.asarray(traj, dtype=np.float64)
    t_count = int(arr.shape[0])
    eff_win = int(window)
    if eff_win % 2 == 0:
        eff_win += 1
    if t_count < 3:
        return arr.copy()
    if eff_win > t_count:
        eff_win = t_count if t_count % 2 == 1 else max(3, t_count - 1)
    eff_poly = min(int(polyorder), eff_win - 1)
    if eff_win <= 1 or eff_poly >= eff_win:
        return arr.copy()

    weights = _savgol_center_weights(eff_win, eff_poly)
    half = eff_win // 2
    flat = arr.reshape(t_count, -1)
    padded = np.pad(flat, ((half, half), (0, 0)), mode="reflect")
    out = np.zeros_like(flat)
    for k in range(eff_win):
        out += weights[k] * padded[k : k + t_count]
    return out.reshape(arr.shape)


def gaussian_markley_quat_smooth(
    quats_xyzw: np.ndarray,
    *,
    sigma: float = 1.0,
    radius: int = 3,
) -> np.ndarray:
    """Pure-NumPy Markley 4x4 eigenvector Gaussian smoothing over ``(T, J, 4)`` quaternions."""
    q = enforce_quaternion_continuity(quats_xyzw)
    t_count, j_count, _ = q.shape
    if t_count < 3 or sigma <= 1e-6 or radius < 1:
        return q

    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / float(sigma)) ** 2)
    kernel /= float(np.sum(kernel))

    out = np.empty_like(q)
    for t in range(t_count):
        acc = np.zeros((j_count, 4, 4), dtype=np.float64)
        for idx_k, off in enumerate(range(-radius, radius + 1)):
            src_t = min(max(t + off, 0), t_count - 1)
            qt = q[src_t]  # (J, 4)
            acc += kernel[idx_k] * (qt[:, :, None] * qt[:, None, :])
        _, evecs = np.linalg.eigh(acc)  # ascending eigenvalues -> index 3 is largest
        best = evecs[:, :, 3]
        norms = np.linalg.norm(best, axis=-1, keepdims=True)
        best = best / np.maximum(norms, 1e-12)
        if t > 0:
            flip = np.sum(best * out[t - 1], axis=-1) < 0.0
            best[flip] = -best[flip]
        out[t] = best
    return out


def _calibrate_rest_offsets_from_aux(
    aux_local_pos: np.ndarray,
    base_rest: np.ndarray,
) -> np.ndarray:
    """Scale canonical SMPL22 bone offset magnitudes to median bone lengths in ``[135:201]``."""
    rest = np.array(base_rest, dtype=np.float64, copy=True)
    if aux_local_pos.ndim != 3 or aux_local_pos.shape[1:] != (22, 3):
        return rest
    for j in range(1, 22):
        p = int(SMPL22_PARENTS[j])
        if p < 0:
            continue
        diffs = aux_local_pos[:, j, :] - aux_local_pos[:, p, :]
        lens = np.linalg.norm(diffs, axis=-1)
        med_len = float(np.median(lens))
        base_len = float(np.linalg.norm(rest[j]))
        if med_len > 1e-3 and base_len > 1e-6:
            # Clamp scale ratio to plausible anatomical bounds [0.6, 1.5]
            ratio = min(max(med_len / base_len, 0.6), 1.5)
            rest[j] = rest[j] * ratio
    return rest


def compute_hymotion_foot_contacts(
    joint_positions: np.ndarray,
    fps: float = HYMOTION_FPS,
    *,
    ankle_sole_clearance_m: float = HYMOTION_ANKLE_SOLE_CLEARANCE_M,
    height_threshold_m: float = 0.045,
    speed_threshold_mps: float = 0.14,
) -> np.ndarray:
    """Derive bilateral ``(T, 2)`` stance contact mask from toe & ankle clearance + speed."""
    pos = np.asarray(joint_positions, dtype=np.float64)
    t_count = int(pos.shape[0])
    contacts = np.zeros((t_count, 2), dtype=np.float32)
    if t_count == 0 or pos.shape[1] < 12:
        return contacts

    dt = 1.0 / max(float(fps), 1.0)
    # SMPL22: left_ankle=7, right_ankle=8, left_foot=10, right_foot=11
    for side, (j_ank, j_foot) in enumerate(((7, 10), (8, 11))):
        ank = pos[:, j_ank, :]
        foot = pos[:, j_foot, :]
        sole_y = np.minimum(foot[:, 1], ank[:, 1] - float(ankle_sole_clearance_m))
        vel_xz = np.zeros((t_count,), dtype=np.float64)
        if t_count > 1:
            d_ank = np.linalg.norm(ank[1:, [0, 2]] - ank[:-1, [0, 2]], axis=-1) / dt
            d_foot = np.linalg.norm(foot[1:, [0, 2]] - foot[:-1, [0, 2]], axis=-1) / dt
            step_v = np.minimum(d_ank, d_foot)
            vel_xz[1:] = step_v
            vel_xz[0] = step_v[0]
        planted = (sole_y <= height_threshold_m) & (vel_xz <= speed_threshold_mps)
        # Morphological 1-frame gap fill to suppress single-frame contact flicker
        for t in range(1, t_count - 1):
            if not planted[t] and planted[t - 1] and planted[t + 1]:
                planted[t] = True
        contacts[:, side] = planted.astype(np.float32)
    return contacts


def decode_o6dp_array(
    o6dp: np.ndarray,
    *,
    stats: HyMotionStats | None = None,
    is_normalized: bool = False,
    enforce_frame_bounds: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode ``(T, 201)`` ``o6dp`` into ``(transl [T,3], quats_xyzw [T,22,4], aux_pos [T,22,3])``.

    Pure array primitive shared with future ``FlowHMR`` interoperability (``RV-416-16``).
    """
    arr = validate_o6dp_tensor(o6dp, enforce_frame_bounds=enforce_frame_bounds)
    if is_normalized:
        if stats is None:
            raise ContractValidationError(
                "is_normalized=True requires HyMotionStats (Mean.npy/Std.npy).",
                agent_fix_hint="Pass stats=load_hymotion_stats(...) or set is_normalized=False.",
            )
        arr = denormalize_o6dp(arr, stats)

    t_count = int(arr.shape[0])
    transl = arr[:, 0:3].copy()
    root_rot6d = arr[:, 3:9]
    body_rot6d = arr[:, 9:135].reshape(t_count, 21, 6)
    aux_local_pos = arr[:, 135:201].reshape(t_count, 22, 3)

    all_rot6d = np.concatenate([root_rot6d[:, None, :], body_rot6d], axis=1)  # (T, 22, 6)
    rot_mats = rotation_6d_to_matrix_row_major(all_rot6d)  # (T, 22, 3, 3)
    quats_xyzw = enforce_quaternion_continuity(matrix_to_quat_xyzw(rot_mats))
    return transl, quats_xyzw, aux_local_pos


def encode_o6dp_array(
    transl: np.ndarray,
    quats_xyzw: np.ndarray,
    aux_local_pos: np.ndarray,
    *,
    stats: HyMotionStats | None = None,
    normalize: bool = False,
    enforce_frame_bounds: bool = True,
) -> np.ndarray:
    """Encode ``(transl, quats_xyzw, aux_local_pos)`` into ``(T, 201)`` ``o6dp`` array."""
    tr = np.asarray(transl, dtype=np.float64)
    q = np.asarray(quats_xyzw, dtype=np.float64)
    aux = np.asarray(aux_local_pos, dtype=np.float64)
    t_count = int(tr.shape[0])
    if tr.shape != (t_count, 3):
        raise ContractValidationError(f"Expected transl shape (T, 3), got {tr.shape}.")
    if q.shape != (t_count, 22, 4):
        raise ContractValidationError(f"Expected quats_xyzw shape (T, 22, 4), got {q.shape}.")
    if aux.shape != (t_count, 22, 3):
        raise ContractValidationError(f"Expected aux_local_pos shape (T, 22, 3), got {aux.shape}.")

    rot_mats = quat_xyzw_to_matrix(q)  # (T, 22, 3, 3)
    rot6d = matrix_to_rotation_6d_row_major(rot_mats)  # (T, 22, 6)
    out = np.concatenate(
        [
            tr,
            rot6d[:, 0, :],
            rot6d[:, 1:, :].reshape(t_count, 126),
            aux.reshape(t_count, 66),
        ],
        axis=-1,
    )
    out = validate_o6dp_tensor(out, enforce_frame_bounds=enforce_frame_bounds)
    if normalize:
        if stats is None:
            raise ContractValidationError(
                "normalize=True requires HyMotionStats (Mean.npy/Std.npy).",
                agent_fix_hint="Pass stats=load_hymotion_stats(...) or set normalize=False.",
            )
        out = normalize_o6dp(out, stats)
    return out


def decode_o6dp_to_kinematics(
    o6dp: np.ndarray,
    *,
    config: HyMotionDecodeConfig | None = None,
    stats: HyMotionStats | None = None,
) -> MocapKinematics:
    """Decode 201-dim ``o6dp`` into grounded, bone-length-preserving :class:`MocapKinematics`."""
    cfg = config or HyMotionDecodeConfig()
    transl, quats_xyzw, aux_local_pos = decode_o6dp_array(
        o6dp,
        stats=stats,
        is_normalized=cfg.is_normalized,
        enforce_frame_bounds=True,
    )

    if cfg.apply_smoothing:
        transl = savgol_smooth_trajectory(
            transl,
            window=cfg.savgol_window,
            polyorder=cfg.savgol_polyorder,
        )
        quats_xyzw = gaussian_markley_quat_smooth(
            quats_xyzw,
            sigma=cfg.quat_smooth_sigma,
        )

    rest_local = np.asarray(HYMOTION_SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float64)
    if cfg.calibrate_bone_lengths_from_aux:
        rest_local = _calibrate_rest_offsets_from_aux(aux_local_pos, rest_local)

    world_pos = forward_kinematics_positions(
        transl.astype(np.float32),
        quats_xyzw.astype(np.float32),
        SMPL22_PARENTS,
        rest_local.astype(np.float32),
    ).astype(np.float64)

    if cfg.align_ground_min_y:
        # Align first-frame lowest foot sole to y = 0.0 m
        init_feet_y = np.concatenate(
            [
                world_pos[0:1, [10, 11], 1].reshape(-1),
                (world_pos[0:1, [7, 8], 1] - float(cfg.ankle_sole_clearance_m)).reshape(-1),
            ]
        )
        floor_offset_y = float(np.min(init_feet_y))
        transl[:, 1] -= floor_offset_y
        world_pos[:, :, 1] -= floor_offset_y

    contacts = compute_hymotion_foot_contacts(
        world_pos,
        fps=cfg.fps,
        ankle_sole_clearance_m=cfg.ankle_sole_clearance_m,
    )

    kin = MocapKinematics(
        frame_count=int(transl.shape[0]),
        joint_names=list(SMPL22_JOINT_NAMES),
        joint_positions=world_pos.astype(np.float32),
        foot_contacts=contacts.astype(np.float32),
        joint_rotations_xyzw=quats_xyzw.astype(np.float32),
        root_translations=transl.astype(np.float32),
        parent_indices=list(SMPL22_PARENTS),
        rest_local_positions=rest_local.astype(np.float32),
        fps=float(cfg.fps),
        skeleton_convention="smpl22",
        provenance=cfg.provenance,
        license_id=cfg.license_id,
    )

    if cfg.apply_zero_slip_ik:
        name_to_idx = {str(n): i for i, n in enumerate(kin.joint_names)}
        j_map = _infer_leg_joint_indices(name_to_idx)
        kin = apply_zero_slip_ik_with_rotations(
            kin,
            backend=cfg.ik_backend,
            strict_slip_gate=cfg.strict_slip_gate,
            max_foot_slide_cm=cfg.max_foot_slide_cm,
            joint_indices=j_map,
        )
    return kin


def encode_kinematics_to_o6dp(
    kinematics: MocapKinematics,
    *,
    stats: HyMotionStats | None = None,
    normalize: bool = False,
    enforce_frame_bounds: bool = True,
) -> np.ndarray:
    """Encode SMPL22 :class:`MocapKinematics` back into a ``(T, 201)`` ``o6dp`` array."""
    if kinematics.joint_rotations_xyzw is None or kinematics.root_translations is None:
        raise ContractValidationError(
            "encode_kinematics_to_o6dp requires joint_rotations_xyzw and root_translations.",
            agent_fix_hint="Populate SMPL22 joint_rotations_xyzw (T, 22, 4) and root_translations (T, 3).",
        )
    rots = np.asarray(kinematics.joint_rotations_xyzw, dtype=np.float64)
    transl = np.asarray(kinematics.root_translations, dtype=np.float64)
    pos = np.asarray(kinematics.joint_positions, dtype=np.float64)
    if rots.ndim != 3 or rots.shape[1:] != (22, 4):
        raise ContractValidationError(
            f"encode_kinematics_to_o6dp requires 22 SMPL joints, got {rots.shape}."
        )
    if pos.shape == (rots.shape[0], 22, 3):
        aux_local = pos - pos[:, 0:1, :]
    else:
        rest = (
            np.asarray(kinematics.rest_local_positions, dtype=np.float32)
            if kinematics.rest_local_positions is not None
            else np.asarray(HYMOTION_SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)
        )
        fk_pos = forward_kinematics_positions(
            transl.astype(np.float32),
            rots.astype(np.float32),
            SMPL22_PARENTS,
            rest,
        ).astype(np.float64)
        aux_local = fk_pos - fk_pos[:, 0:1, :]

    return encode_o6dp_array(
        transl,
        rots,
        aux_local,
        stats=stats,
        normalize=normalize,
        enforce_frame_bounds=enforce_frame_bounds,
    )


def build_synthetic_o6dp_walk_fixture(
    num_frames: int = 90,
    *,
    fps: float = HYMOTION_FPS,
    inject_foot_slip_cm: float = 0.0,
) -> np.ndarray:
    """Build a deterministic synthetic 201-dim ``o6dp`` walk fixture (unit tests / ``--allow-mock`` ONLY)."""
    t_count = int(num_frames)
    if t_count < HYMOTION_MIN_FRAMES or t_count > HYMOTION_MAX_FRAMES:
        raise ContractValidationError(
            f"Fixture num_frames {t_count} must be in [{HYMOTION_MIN_FRAMES}, {HYMOTION_MAX_FRAMES}]."
        )
    rest = np.asarray(HYMOTION_SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float64)
    quats = np.zeros((t_count, 22, 4), dtype=np.float64)
    quats[..., 3] = 1.0
    transl = np.zeros((t_count, 3), dtype=np.float64)

    def _axis_angle(axis: tuple[float, float, float], angle: float) -> np.ndarray:
        ax = np.asarray(axis, dtype=np.float64)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        h = 0.5 * float(angle)
        return np.array(
            [ax[0] * math.sin(h), ax[1] * math.sin(h), ax[2] * math.sin(h), math.cos(h)]
        )

    times = np.arange(t_count, dtype=np.float64) / max(float(fps), 1.0)
    freq = 0.8
    speed = 0.95
    slip_amp_m = float(inject_foot_slip_cm) * 0.01

    for i, sec in enumerate(times.tolist()):
        phase = 2.0 * math.pi * freq * sec
        transl[i, 0] = 0.015 * math.sin(phase) + slip_amp_m * math.sin(3.0 * phase)
        transl[i, 1] = 0.94 + 0.012 * abs(math.cos(phase))
        transl[i, 2] = speed * sec

        l_hip = 0.28 * math.sin(phase)
        r_hip = -0.28 * math.sin(phase)
        l_knee = max(0.0, 0.42 * math.cos(phase))
        r_knee = max(0.0, -0.42 * math.cos(phase))
        quats[i, 0] = _axis_angle((0.0, 1.0, 0.0), 0.05 * math.sin(phase))
        quats[i, 1] = _axis_angle((1.0, 0.0, 0.0), -l_hip)
        quats[i, 2] = _axis_angle((1.0, 0.0, 0.0), -r_hip)
        quats[i, 4] = _axis_angle((1.0, 0.0, 0.0), l_knee)
        quats[i, 5] = _axis_angle((1.0, 0.0, 0.0), r_knee)
        quats[i, 16] = _axis_angle((0.0, 0.0, 1.0), -1.2)
        quats[i, 17] = _axis_angle((0.0, 0.0, 1.0), 1.2)

    world_pos = forward_kinematics_positions(
        transl.astype(np.float32),
        quats.astype(np.float32),
        SMPL22_PARENTS,
        rest.astype(np.float32),
    ).astype(np.float64)
    aux_local = world_pos - world_pos[:, 0:1, :]
    return encode_o6dp_array(transl, quats, aux_local, enforce_frame_bounds=True)

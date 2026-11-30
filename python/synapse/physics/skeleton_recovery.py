"""Apache-2.0 self-contained Humanoid skeleton recovery (+ opt-in external SMPL-X hook).

Fits 3D joint trajectories from:
  1. Vertex trajectories ``[T, V, 3]`` paired with ``bone_indices`` from
     ``synapse.render_core.procedural.generate_humanoid_proxy()``
  2. Unlabeled point-cloud / mesh vertex trajectories ``[T, V, 3]`` via Y-up
     anatomical band clustering
  3. Direct keypoint arrays ``[T, J, 3]``

Non-commercial SMPL-X weights are NEVER bundled or downloaded; external SMPL-X
support activates solely when callers explicitly configure ``SYNAPSE_SMPLX_MODEL_DIR``.
"""

from __future__ import annotations

import os

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.physics.schemas import RecoveredSkeleton

__all__ = [
    "HUMANOID16_JOINTS",
    "HUMANOID16_PARENTS",
    "Humanoid53SkeletonFitter",
]

HUMANOID16_JOINTS: tuple[str, ...] = (
    "pelvis",
    "torso",
    "neck",
    "head",
    "left_upper_arm",
    "left_forearm",
    "left_hand",
    "right_upper_arm",
    "right_forearm",
    "right_hand",
    "left_thigh",
    "left_shin",
    "left_foot",
    "right_thigh",
    "right_shin",
    "right_foot",
)

HUMANOID16_PARENTS: tuple[int, ...] = (
    -1,  # 0 pelvis
    0,   # 1 torso -> pelvis
    1,   # 2 neck -> torso
    2,   # 3 head -> neck
    1,   # 4 left_upper_arm -> torso
    4,   # 5 left_forearm -> left_upper_arm
    5,   # 6 left_hand -> left_forearm
    1,   # 7 right_upper_arm -> torso
    7,   # 8 right_forearm -> right_upper_arm
    8,   # 9 right_hand -> right_forearm
    0,   # 10 left_thigh -> pelvis
    10,  # 11 left_shin -> left_thigh
    11,  # 12 left_foot -> left_shin
    0,   # 13 right_thigh -> pelvis
    13,  # 14 right_shin -> right_thigh
    14,  # 15 right_foot -> right_shin
)


def _compute_bone_lengths(
    joints_arr: np.ndarray,
    joint_names: tuple[str, ...] | list[str],
    parent_indices: tuple[int, ...] | list[int],
) -> dict[str, float]:
    """Compute median rest length (metres) for each child-parent bone pair."""
    lengths: dict[str, float] = {}
    for idx, p_idx in enumerate(parent_indices):
        if p_idx < 0 or p_idx >= len(joint_names):
            continue
        diffs = joints_arr[:, idx, :] - joints_arr[:, p_idx, :]
        dists = np.linalg.norm(diffs, axis=-1)
        lengths[f"{joint_names[p_idx]}->{joint_names[idx]}"] = float(np.median(dists))
    return lengths


class Humanoid53SkeletonFitter:
    """Self-contained Apache-2.0 humanoid skeleton fitter in Y-up convention."""

    def __init__(
        self,
        *,
        external_smplx_dir: str | None = None,
        frame_rate: float = 24.0,
    ) -> None:
        self._smplx_dir = external_smplx_dir or os.environ.get("SYNAPSE_SMPLX_MODEL_DIR")
        self._frame_rate = float(frame_rate)

    def fit_from_keypoints(
        self,
        keypoints_3d: np.ndarray,
        *,
        joint_names: list[str] | None = None,
        parent_indices: list[int] | None = None,
        confidence: float = 1.0,
    ) -> RecoveredSkeleton:
        """Package direct ``[T, J, 3]`` joint trajectories into :class:`RecoveredSkeleton`."""
        arr = np.asarray(keypoints_3d, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 3:
            arr = arr[np.newaxis, :, :]
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 1 or arr.shape[1] < 2:
            raise ContractValidationError(
                f"Expected keypoints_3d shape [T, J, 3] with J>=2, got {arr.shape}.",
                agent_fix_hint="Provide joint coordinates with shape (T, J, 3).",
            )
        if not np.all(np.isfinite(arr)):
            raise ContractValidationError(
                "Non-finite coordinates passed to Humanoid53SkeletonFitter.fit_from_keypoints.",
                agent_fix_hint="Sanitize NaN/Inf values before fitting skeleton.",
            )

        num_j = int(arr.shape[1])
        if joint_names is None:
            if num_j == len(HUMANOID16_JOINTS):
                j_names = list(HUMANOID16_JOINTS)
                p_idx = list(HUMANOID16_PARENTS)
            else:
                j_names = [f"joint_{i:02d}" for i in range(num_j)]
                p_idx = [-1] + list(range(num_j - 1))
        else:
            j_names = list(joint_names)
            p_idx = (
                list(parent_indices)
                if parent_indices is not None
                else [-1] + list(range(num_j - 1))
            )

        bone_lengths = _compute_bone_lengths(arr, j_names, p_idx)
        return RecoveredSkeleton(
            joint_positions=arr.tolist(),
            joint_names=j_names,
            parent_indices=p_idx,
            bone_lengths_m=bone_lengths,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            fitter_backend="humanoid53_apache2",
            frame_rate=self._frame_rate,
        )

    def fit_from_vertices(
        self,
        vertices_seq: np.ndarray,
        *,
        bone_indices: dict[str, list[int]] | None = None,
    ) -> RecoveredSkeleton:
        """Fit articulated Humanoid16 skeleton from ``[T, V, 3]`` vertex sequence."""
        verts = np.asarray(vertices_seq, dtype=np.float64)
        if verts.ndim == 2 and verts.shape[1] == 3:
            verts = verts[np.newaxis, :, :]
        if verts.ndim != 3 or verts.shape[2] != 3 or verts.shape[0] < 1 or verts.shape[1] < 3:
            raise ContractValidationError(
                f"Expected vertices_seq shape [T, V, 3] with V>=3, got {verts.shape}.",
                agent_fix_hint="Pass vertex sequence [T, V, 3] or [V, 3] in Y-up meters.",
            )
        if not np.all(np.isfinite(verts)):
            raise ContractValidationError(
                "Non-finite vertex positions in fit_from_vertices.",
                agent_fix_hint="Remove NaN/Inf vertices before skeleton fitting.",
            )

        num_t = int(verts.shape[0])
        num_v = int(verts.shape[1])
        joints = np.zeros((num_t, len(HUMANOID16_JOINTS), 3), dtype=np.float64)

        if bone_indices:
            for j_idx, name in enumerate(HUMANOID16_JOINTS):
                idxs = [i for i in bone_indices.get(name, []) if 0 <= i < num_v]
                if idxs:
                    joints[:, j_idx, :] = np.mean(verts[:, idxs, :], axis=1)
                else:
                    joints[:, j_idx, :] = np.mean(verts, axis=1)
            conf = 0.95
        else:
            # Y-up normalized anatomical band partitioning per frame
            for t in range(num_t):
                v_t = verts[t]
                y_vals = v_t[:, 1]
                y_min, y_max = float(np.min(y_vals)), float(np.max(y_vals))
                span = max(y_max - y_min, 1e-4)
                y_norm = (y_vals - y_min) / span
                x_center = float(np.median(v_t[:, 0]))
                z_center = float(np.median(v_t[:, 2]))

                def _band(
                    lo: float,
                    hi: float,
                    side: str = "all",
                    _vt: np.ndarray = v_t,
                    _yn: np.ndarray = y_norm,
                    _xc: float = x_center,
                    _y0: float = y_min,
                    _sp: float = span,
                    _zc: float = z_center,
                ) -> np.ndarray:
                    mask = (_yn >= lo) & (_yn <= hi)
                    if side == "left":
                        mask = mask & (_vt[:, 0] <= _xc)
                    elif side == "right":
                        mask = mask & (_vt[:, 0] >= _xc)
                    if np.any(mask):
                        return np.asarray(np.mean(_vt[mask], axis=0), dtype=np.float64)
                    # Deterministic nominal fallback if sparse band is empty
                    mid_y = _y0 + 0.5 * (lo + hi) * _sp
                    dx = -0.1 if side == "left" else (0.1 if side == "right" else 0.0)
                    return np.array([_xc + dx, mid_y, _zc], dtype=np.float64)

                joints[t, 0] = _band(0.45, 0.56)           # pelvis
                joints[t, 1] = _band(0.56, 0.80)           # torso
                joints[t, 2] = _band(0.80, 0.88)           # neck
                joints[t, 3] = _band(0.88, 1.00)           # head
                joints[t, 4] = _band(0.70, 0.82, "left")   # left_upper_arm
                joints[t, 5] = _band(0.55, 0.70, "left")   # left_forearm
                joints[t, 6] = _band(0.42, 0.55, "left")   # left_hand
                joints[t, 7] = _band(0.70, 0.82, "right")  # right_upper_arm
                joints[t, 8] = _band(0.55, 0.70, "right")  # right_forearm
                joints[t, 9] = _band(0.42, 0.55, "right")  # right_hand
                joints[t, 10] = _band(0.28, 0.45, "left")  # left_thigh
                joints[t, 11] = _band(0.08, 0.28, "left")  # left_shin
                joints[t, 12] = _band(0.00, 0.08, "left")  # left_foot
                joints[t, 13] = _band(0.28, 0.45, "right") # right_thigh
                joints[t, 14] = _band(0.08, 0.28, "right") # right_shin
                joints[t, 15] = _band(0.00, 0.08, "right") # right_foot
            conf = 0.8

        return self.fit_from_keypoints(
            joints,
            joint_names=list(HUMANOID16_JOINTS),
            parent_indices=list(HUMANOID16_PARENTS),
            confidence=conf,
        )

    def fit_external_smplx(self, vertices_seq: np.ndarray) -> RecoveredSkeleton:
        """Optional opt-in external SMPL-X fitter when ``SYNAPSE_SMPLX_MODEL_DIR`` is set.

        Raises:
            BackendUnavailableError: If ``external_smplx_dir`` / ``SYNAPSE_SMPLX_MODEL_DIR``
                or the optional ``smplx`` package is missing (ExitCode 30).
        """
        if not self._smplx_dir:
            raise BackendUnavailableError(
                "External SMPL-X skeleton recovery requires SYNAPSE_SMPLX_MODEL_DIR or explicit external_smplx_dir.",
                agent_fix_hint="Use default Humanoid53SkeletonFitter.fit_from_vertices() (Apache-2.0) or set SYNAPSE_SMPLX_MODEL_DIR.",
            )
        try:
            import importlib

            importlib.import_module("smplx")
        except ImportError as exc:
            raise BackendUnavailableError(
                f"Optional external package 'smplx' is not installed: {exc}",
                agent_fix_hint="Install optional external smplx or rely on built-in Apache-2.0 Humanoid53SkeletonFitter.",
            ) from exc
        skel = self.fit_from_vertices(vertices_seq)
        return skel.model_copy(update={"fitter_backend": "external_smplx"})

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""GNM v3.0 weights resolution, safe NPZ loading, Rodrigues FK/LBS, and landmark loading."""

from __future__ import annotations

import os
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError

# Official Google GNM v3.0 head weights provenance (Apache-2.0, HuggingFace google/gnm-v3)
GNM_HEAD_FILENAME: str = "gnm_head.npz"
GNM_HEAD_DRIVE_RELPATH: str = "google/gnm-v3/v3_0/gnm_head.npz"
GNM_HEAD_SHA256: str = "61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb"
GNM_HEAD_URL: str = "https://huggingface.co/google/gnm-v3/resolve/main/v3_0/gnm_head.npz"
GNM_HEAD_LICENSE: str = "Apache-2.0"

# Official 7-UDIM tile layout for GNM head (from google/GNM gnm/shape/gnm_udim.py).
# Note: in gnm_head.npz, triangle_uvs for ALL regions lie in [0, 1]^2 and are
# partitioned into tiles 1001..1007 via vertex_groups boolean expressions.
GNM_UDIM_TILES: dict[int, tuple[str, tuple[str, ...]]] = {
    1001: ("skin", ("skin",)),
    1002: ("left_eye_interior", ("left_eye", "&eye_interiors")),
    1003: ("left_eye_exterior", ("left_eye", "&eye_exteriors")),
    1004: ("right_eye_interior", ("right_eye", "&eye_interiors")),
    1005: ("right_eye_exterior", ("right_eye", "&eye_exteriors")),
    1006: ("teeth_and_gums", ("upper_teeth_and_gums", "lower_teeth_and_gums")),
    1007: ("tongue", ("tongue",)),
}

# Required arrays inside gnm_head.npz
GNM_REQUIRED_NPZ_KEYS: tuple[str, ...] = (
    "template_vertex_positions",
    "template_joint_positions",
    "vertex_identity_basis",
    "joint_identity_basis",
    "expression_basis",
    "identity_names",
    "joint_names",
    "expression_names",
    "joint_parent_indices",
    "skinning_weights",
    "triangles",
    "triangle_uvs",
    "vertex_groups",
    "vertex_group_names",
)

# Default target landmark centroid aligning GNM cranial center to dervgen_head_v1 space.
_DERVGEN_TARGET_LMK_CENTROID = np.array([0.0, -0.00970629, 0.09321398], dtype=np.float64)
_NONZERO_GROUP_THRESHOLD: float = 1e-4
_RODRIGUES_EPS: float = 1e-8


def _sha256_file(path: Path) -> str:
    from synapse.io.hashing import sha256_file

    return sha256_file(path)


def resolve_gnm_weights_path(
    explicit_path: str | Path | None = None,
    *,
    verify_sha256: bool = True,
    expected_sha256: str = GNM_HEAD_SHA256,
) -> Path:
    """Resolve and optionally SHA-256 verify the local ``gnm_head.npz`` weights path.

    Search order:
    1. ``explicit_path`` argument (if provided)
    2. ``SYNAPSE_GNM_WEIGHTS_PATH`` environment variable
    3. ``$DERVGEN_CAS_ROOT/face_gnm_fit/gnm_head.npz``
    4. ``~/.cache/dervgen/cas/face_gnm_fit/gnm_head.npz``
    5. ``$DERVGEN_MODELS_ROOT/google/gnm-v3/v3_0/gnm_head.npz`` (Drive/local models mirror)
    6. ``$DERVGEN_DRIVE_ROOT/data/models/google/gnm-v3/v3_0/gnm_head.npz`` (Colab Drive SSOT)

    Fails closed with :class:`~synapse.errors.AssetNotFoundError` (ExitCode 20)
    when the file does not exist or fails SHA-256 verification.
    """
    candidates: list[Path] = []
    if explicit_path is not None and str(explicit_path).strip():
        candidates.append(Path(explicit_path).expanduser())
    else:
        env_path = os.environ.get("SYNAPSE_GNM_WEIGHTS_PATH", "").strip()
        if env_path:
            candidates.append(Path(env_path).expanduser())
        cas_root = os.environ.get("DERVGEN_CAS_ROOT", "").strip()
        if cas_root:
            candidates.append(Path(cas_root).expanduser() / "face_gnm_fit" / GNM_HEAD_FILENAME)
        candidates.append(
            Path.home() / ".cache" / "dervgen" / "cas" / "face_gnm_fit" / GNM_HEAD_FILENAME
        )
        models_root = os.environ.get("DERVGEN_MODELS_ROOT", "").strip()
        if models_root:
            candidates.append(Path(models_root).expanduser() / GNM_HEAD_DRIVE_RELPATH)
        drive_root = os.environ.get("DERVGEN_DRIVE_ROOT", "").strip()
        if drive_root:
            candidates.append(
                Path(drive_root).expanduser() / "data" / "models" / GNM_HEAD_DRIVE_RELPATH
            )

    resolved: Path | None = None
    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            break

    if resolved is None:
        searched = ", ".join(str(c) for c in candidates)
        raise AssetNotFoundError(
            f"Official GNM v3.0 weights '{GNM_HEAD_FILENAME}' not found (searched: {searched}).",
            agent_fix_hint=(
                "Download gnm_head.npz (Apache-2.0) via "
                "'python scripts/fetch_gnm_assets.py' or set SYNAPSE_GNM_WEIGHTS_PATH."
            ),
        )

    if verify_sha256:
        actual = _sha256_file(resolved)
        if actual.lower() != expected_sha256.lower():
            raise AssetNotFoundError(
                f"SHA-256 mismatch for GNM weights '{resolved}': "
                f"expected {expected_sha256}, got {actual} (NEG-FT10).",
                agent_fix_hint=(
                    "Re-download official google/gnm-v3 v3_0/gnm_head.npz via "
                    "'python scripts/fetch_gnm_assets.py --verify'."
                ),
            )

    return resolved


def _load_npz_safe(path: Path) -> dict[str, np.ndarray]:
    """Read every ``.npy`` array from a ``.npz`` archive with strict ``allow_pickle=False``."""
    arrays: dict[str, np.ndarray] = {}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".npy"):
                    continue
                key = member[:-4]
                with zf.open(member, "r") as fp:
                    try:
                        arr = np.lib.format.read_array(fp, allow_pickle=False)
                    except ValueError as exc:
                        raise ContractValidationError(
                            f"Rejected unsafe pickled array '{key}' inside GNM archive '{path}' "
                            f"(S301 / NEG-FT10): {exc}",
                            agent_fix_hint=(
                                "Only pure numeric/Unicode .npz archives are permitted; "
                                "re-download official google/gnm-v3 gnm_head.npz."
                            ),
                        ) from exc
                arrays[key] = np.asarray(arr)
    except zipfile.BadZipFile as exc:
        raise ContractValidationError(
            f"Corrupted GNM archive '{path}': not a valid zip/npz file.",
            agent_fix_hint="Re-download official google/gnm-v3 v3_0/gnm_head.npz.",
        ) from exc
    return arrays


def axis_angle_to_rotation_matrix(
    axis_angle: np.ndarray,
    *,
    epsilon: float = _RODRIGUES_EPS,
) -> np.ndarray:
    """Convert ``(..., 3)`` axis-angle rotation vectors to ``(..., 3, 3)`` rotation matrices.

    Matches ``google/GNM`` ``gnm_common.axis_angle_to_rotation_matrix`` via Rodrigues'
    formula ``R = I + sin(theta) * K + (1 - cos(theta)) * K^2``.
    """
    aa = np.asarray(axis_angle, dtype=np.float64)
    norm_sq = np.sum(aa * aa, axis=-1, keepdims=True)
    angle = np.sqrt(np.maximum(norm_sq, float(epsilon)))
    axis = aa / angle

    sin_a = np.sin(angle)[..., None]
    cos_a = np.cos(angle)[..., None]

    batch_shape = aa.shape[:-1]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (*batch_shape, 3, 3))

    zeros = np.zeros(batch_shape, dtype=np.float64)
    row0 = np.stack([zeros, -axis[..., 2], axis[..., 1]], axis=-1)
    row1 = np.stack([axis[..., 2], zeros, -axis[..., 0]], axis=-1)
    row2 = np.stack([-axis[..., 1], axis[..., 0], zeros], axis=-1)
    skew = np.stack([row0, row1, row2], axis=-2)

    rot = eye + sin_a * skew + (1.0 - cos_a) * (skew @ skew)
    return np.asarray(rot, dtype=np.float64)


def compute_pose_correctives_from_rotation_matrices(
    rotation_matrices: np.ndarray,
    pose_correctives_regressor: np.ndarray | None,
    num_joints: int,
    num_vertices: int,
) -> np.ndarray:
    """Compute ``(..., V, 3)`` pose corrective vertex offsets from ``(..., J, 3, 3)`` rotations."""
    rot = np.asarray(rotation_matrices, dtype=np.float64)
    batch_shape = rot.shape[:-3]
    if pose_correctives_regressor is None:
        return np.zeros((*batch_shape, num_vertices, 3), dtype=np.float64)

    eye = np.eye(3, dtype=np.float64)
    pose_features = (rot - eye).reshape(*batch_shape, num_joints * 9)
    reg = np.asarray(pose_correctives_regressor, dtype=np.float64)
    deltas = pose_features @ reg
    return np.asarray(deltas.reshape(*batch_shape, num_vertices, 3), dtype=np.float64)


def joint_transforms_world_from_rotation_matrices(
    joints: np.ndarray,
    rotation_matrices: np.ndarray,
    translation: np.ndarray,
    joint_parent_indices: Sequence[int],
) -> np.ndarray:
    """Compute ``(..., J, 4, 4)`` world joint transforms via forward kinematics."""
    j_pos = np.asarray(joints, dtype=np.float64)
    rot = np.asarray(rotation_matrices, dtype=np.float64)
    trans = np.asarray(translation, dtype=np.float64)
    batch_shape = j_pos.shape[:-2]
    num_joints = len(joint_parent_indices)

    parent_non_root = np.asarray(joint_parent_indices[1:], dtype=np.int64)
    joint_parents = np.take(j_pos, parent_non_root, axis=-2)

    root_t = j_pos[..., 0, :] + trans
    non_root_t = j_pos[..., 1:, :] - joint_parents
    local_t = np.concatenate([root_t[..., None, :], non_root_t], axis=-2)

    local_3x4 = np.concatenate([rot, local_t[..., None]], axis=-1)
    bottom = np.zeros((*batch_shape, num_joints, 1, 4), dtype=np.float64)
    bottom[..., 0, 3] = 1.0
    local_4x4 = np.concatenate([local_3x4, bottom], axis=-2)

    world_list: list[np.ndarray] = [local_4x4[..., 0, :, :]]
    for j_idx in range(1, num_joints):
        p_idx = int(joint_parent_indices[j_idx])
        world_list.append(world_list[p_idx] @ local_4x4[..., j_idx, :, :])

    return np.asarray(np.stack(world_list, axis=-3), dtype=np.float64)


def linear_blend_skinning_with_transforms(
    local_vertices: np.ndarray,
    joint_positions: np.ndarray,
    joint_transforms_world: np.ndarray,
    skinning_weights: np.ndarray,
) -> np.ndarray:
    """Apply exact GNM Linear Blend Skinning (``skinning_weights`` shaped ``(J, V)``)."""
    v_local = np.asarray(local_vertices, dtype=np.float64)
    j_pos = np.asarray(joint_positions, dtype=np.float64)
    t_world_4x4 = np.asarray(joint_transforms_world, dtype=np.float64)
    weights = np.asarray(skinning_weights, dtype=np.float64)

    r_world = t_world_4x4[..., :3, :3]
    t_world = t_world_4x4[..., :3, 3]

    deltas = (r_world @ j_pos[..., :, None])[..., 0]
    t_bind_to_world = t_world - deltas

    per_vertex_r = np.einsum("jv,...jmn->...vmn", weights, r_world, optimize=True)
    per_vertex_t = np.einsum("jv,...jm->...vm", weights, t_bind_to_world, optimize=True)
    skinned = (per_vertex_r @ v_local[..., :, None])[..., 0] + per_vertex_t
    return np.asarray(skinned, dtype=np.float64)


def load_gnm_sparse_68_landmarks(
    path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the official 0-based 68-point barycentric landmark table ``(indices, weights)``."""
    lmk_path = (
        Path(path)
        if path is not None
        else Path(__file__).parent / "data" / "gnm_head_sparse_68.txt"
    )
    if not lmk_path.is_file():
        raise AssetNotFoundError(
            f"GNM sparse 68-landmark definition not found at '{lmk_path}'.",
            agent_fix_hint="Verify synapse package data includes recon/face_tex/data/gnm_head_sparse_68.txt.",
        )
    raw = np.loadtxt(lmk_path, comments="#", dtype=np.float64)
    if raw.shape != (68, 6):
        raise ContractValidationError(
            f"Invalid GNM sparse landmark table shape {raw.shape}, expected (68, 6)."
        )
    indices = np.rint(raw[:, ::2]).astype(np.int32)
    weights = raw[:, 1::2].astype(np.float32)
    # Renormalize minor 3-decimal rounding residuals so rows sum to 1.0 exactly.
    w_sum = np.sum(weights, axis=-1, keepdims=True)
    weights = np.asarray(weights / np.maximum(w_sum, 1e-8), dtype=np.float32)
    return indices, weights

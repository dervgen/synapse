# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure-NumPy Google GNM v3.0 parametric head runtime, UDIM seam splitting, and template adapter.

Zero-extra-dependency runtime (pure NumPy) implementing the exact forward kinematics,
linear blend skinning, pose correctives, 7-UDIM region extraction, and 68-point
barycentric landmark evaluation of ``google/gnm-v3`` (``v3_0/gnm_head.npz``, Apache-2.0).

Security & anti-silent-failure contracts (``SYN-RFC-0072`` / ``NEG-FT10``):
- Never uses ``allow_pickle=True`` (reads every ``.npy`` via ``zipfile`` +
  ``np.lib.format.read_array(..., allow_pickle=False)``).
- Enforces SHA-256 verification by default and fails closed with
  ``AssetNotFoundError (ExitCode 20)`` when weights are missing or corrupted.
"""

from __future__ import annotations

import functools
import os
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon.face_tex._template_types import (
    CanonicalHeadTemplate,
    compute_vertex_tangent_frame,
)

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


@dataclass(frozen=True)
class GnmUdimSubmesh:
    """Seam-split renderable triangle submesh extracted for a single GNM UDIM tile."""

    udim_tile: int
    name: str
    triangles: np.ndarray  # (T_sub, 3) int32 indexed into [0, V_sub)
    uvs: np.ndarray  # (V_sub, 2) float32 in [0, 1]^2
    render_to_gnm_vertex: np.ndarray  # (V_sub,) int32 -> original GNM vertex index in [0, V)
    orig_triangle_indices: np.ndarray  # (T_sub,) int32 -> original GNM triangle index in [0, T)

    @property
    def num_vertices(self) -> int:
        return int(self.render_to_gnm_vertex.shape[0])

    @property
    def num_triangles(self) -> int:
        return int(self.triangles.shape[0])


@dataclass
class GnmHeadModel:
    """Pure-NumPy Google GNM v3.0 parametric head model runtime."""

    version: str
    variant: str
    template_vertex_positions: np.ndarray  # (V, 3) float32
    template_joint_positions: np.ndarray  # (J, 3) float32
    vertex_identity_basis: np.ndarray  # (I, V, 3) float32
    joint_identity_basis: np.ndarray  # (I, J, 3) float32
    expression_basis: np.ndarray  # (E, V, 3) float32
    identity_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    expression_names: tuple[str, ...]
    joint_parent_indices: tuple[int, ...]
    skinning_weights: np.ndarray  # (J, V) float32
    triangles: np.ndarray  # (T, 3) int32
    triangle_uvs: np.ndarray  # (T, 3, 2) float32
    vertex_groups: np.ndarray  # (G, V) float32
    vertex_group_names: tuple[str, ...]
    pose_correctives_regressor: np.ndarray | None = None  # (9*J, 3*V) float32
    mirror_indices: np.ndarray | None = None  # (V,) int32
    mesh_component_names: tuple[str, ...] = ()
    source_path: str = ""
    source_sha256: str = ""
    _id_basis_flat: np.ndarray = field(init=False, repr=False)
    _expr_basis_flat: np.ndarray = field(init=False, repr=False)
    _joint_id_basis_flat: np.ndarray = field(init=False, repr=False)
    _vg_lookup: dict[str, int] = field(init=False, repr=False)
    _udim_cache: dict[int, GnmUdimSubmesh] = field(init=False, repr=False, default_factory=dict)
    _cranial_offset: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        v_cnt = self.num_vertices
        j_cnt = self.num_joints
        self._id_basis_flat = np.ascontiguousarray(
            self.vertex_identity_basis.reshape(self.identity_dim, v_cnt * 3), dtype=np.float32
        )
        self._expr_basis_flat = np.ascontiguousarray(
            self.expression_basis.reshape(self.expression_dim, v_cnt * 3), dtype=np.float32
        )
        self._joint_id_basis_flat = np.ascontiguousarray(
            self.joint_identity_basis.reshape(self.identity_dim, j_cnt * 3), dtype=np.float32
        )
        self._vg_lookup = {name: i for i, name in enumerate(self.vertex_group_names)}
        self._cranial_offset = self._compute_cranial_offset()

    def _compute_cranial_offset(self) -> np.ndarray:
        """Compute metric shift aligning GNM cranial center to ``dervgen_head_v1`` space."""
        if self.num_vertices == 17821:
            try:
                lmk_idx, lmk_w = load_gnm_sparse_68_landmarks()
                lmk_pts = np.einsum(
                    "lkd,lk->ld",
                    self.template_vertex_positions[lmk_idx].astype(np.float64),
                    lmk_w.astype(np.float64),
                )
                shift = np.mean(lmk_pts, axis=0) - _DERVGEN_TARGET_LMK_CENTROID
                shift[0] = 0.0  # Keep exact bilateral X=0 symmetry
                return np.asarray(shift, dtype=np.float32)
            except (AssetNotFoundError, ContractValidationError):
                pass
        # Fallback for synthetic/non-17821 fixtures: center on skin or template mean
        if "skin" in self._vg_lookup:
            m = self.vertex_group_mask("skin")
            if np.any(m):
                center = np.mean(self.template_vertex_positions[m], axis=0)
                return np.asarray([0.0, float(center[1]), 0.0], dtype=np.float32)
        center = np.mean(self.template_vertex_positions, axis=0)
        return np.asarray([0.0, float(center[1]), 0.0], dtype=np.float32)

    @property
    def num_vertices(self) -> int:
        return int(self.template_vertex_positions.shape[0])

    @property
    def num_joints(self) -> int:
        return int(self.template_joint_positions.shape[0])

    @property
    def identity_dim(self) -> int:
        return int(self.vertex_identity_basis.shape[0])

    @property
    def expression_dim(self) -> int:
        return int(self.expression_basis.shape[0])

    @property
    def cranial_offset(self) -> np.ndarray:
        return self._cranial_offset.copy()

    @classmethod
    def from_npz(
        cls,
        path: str | Path | None = None,
        *,
        verify_sha256: bool = True,
        expected_sha256: str = GNM_HEAD_SHA256,
    ) -> GnmHeadModel:
        """Load and validate a GNM head model from an official ``.npz`` file."""
        resolved = resolve_gnm_weights_path(
            path, verify_sha256=verify_sha256, expected_sha256=expected_sha256
        )
        sha256_hex = expected_sha256 if verify_sha256 else _sha256_file(resolved)
        raw = _load_npz_safe(resolved)

        missing = [k for k in GNM_REQUIRED_NPZ_KEYS if k not in raw]
        if missing:
            raise ContractValidationError(
                f"GNM archive '{resolved}' missing required key(s): {', '.join(missing)}."
            )

        def _as_str_tuple(arr: np.ndarray) -> tuple[str, ...]:
            return tuple(str(x) for x in arr.tolist())

        def _as_scalar_str(arr: np.ndarray | None, default: str) -> str:
            if arr is None:
                return default
            if arr.ndim == 0:
                return str(arr.item())
            return "".join(str(x) for x in arr.tolist())

        verts = np.asarray(raw["template_vertex_positions"], dtype=np.float32)
        joints = np.asarray(raw["template_joint_positions"], dtype=np.float32)
        v_id_basis = np.asarray(raw["vertex_identity_basis"], dtype=np.float32)
        j_id_basis = np.asarray(raw["joint_identity_basis"], dtype=np.float32)
        expr_basis = np.asarray(raw["expression_basis"], dtype=np.float32)
        skin_w = np.asarray(raw["skinning_weights"], dtype=np.float32)
        tris = np.asarray(raw["triangles"], dtype=np.int32)
        tri_uvs = np.asarray(raw["triangle_uvs"], dtype=np.float32)
        v_groups = np.asarray(raw["vertex_groups"], dtype=np.float32)

        v_cnt = verts.shape[0]
        j_cnt = joints.shape[0]
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ContractValidationError(f"Invalid template_vertex_positions shape: {verts.shape}")
        if skin_w.shape != (j_cnt, v_cnt):
            raise ContractValidationError(
                f"Expected skinning_weights shape {(j_cnt, v_cnt)}, got {skin_w.shape}"
            )
        if tris.ndim != 2 or tris.shape[1] != 3:
            raise ContractValidationError(f"Invalid triangles shape: {tris.shape}")
        if tri_uvs.shape != (tris.shape[0], 3, 2):
            raise ContractValidationError(
                f"Expected triangle_uvs shape {(tris.shape[0], 3, 2)}, got {tri_uvs.shape}"
            )

        pose_reg_raw = raw.get("pose_correctives_regressor")
        pose_reg = (
            np.asarray(pose_reg_raw, dtype=np.float32)
            if pose_reg_raw is not None and pose_reg_raw.size > 0
            else None
        )
        mirror_raw = raw.get("mirror_indices")
        mirror_idx = np.asarray(mirror_raw, dtype=np.int32) if mirror_raw is not None else None
        comp_raw = raw.get("mesh_component_names")
        comp_names = _as_str_tuple(comp_raw) if comp_raw is not None else ()

        return cls(
            version=_as_scalar_str(raw.get("version"), "3.0"),
            variant=_as_scalar_str(raw.get("variant"), "head"),
            template_vertex_positions=verts,
            template_joint_positions=joints,
            vertex_identity_basis=v_id_basis,
            joint_identity_basis=j_id_basis,
            expression_basis=expr_basis,
            identity_names=_as_str_tuple(raw["identity_names"]),
            joint_names=_as_str_tuple(raw["joint_names"]),
            expression_names=_as_str_tuple(raw["expression_names"]),
            joint_parent_indices=tuple(
                int(x) for x in np.asarray(raw["joint_parent_indices"]).tolist()
            ),
            skinning_weights=skin_w,
            triangles=tris,
            triangle_uvs=tri_uvs,
            vertex_groups=v_groups,
            vertex_group_names=_as_str_tuple(raw["vertex_group_names"]),
            pose_correctives_regressor=pose_reg,
            mirror_indices=mirror_idx,
            mesh_component_names=comp_names,
            source_path=str(resolved),
            source_sha256=sha256_hex,
        )

    def vertex_group(self, name: str) -> np.ndarray:
        """Return ``(V,)`` float32 weight array for a named GNM vertex group."""
        if name not in self._vg_lookup:
            raise KeyError(f"Vertex group '{name}' not found in GNM model.")
        return np.asarray(self.vertex_groups[self._vg_lookup[name]], dtype=np.float32)

    def vertex_group_mask(
        self,
        *names: str,
        threshold: float = _NONZERO_GROUP_THRESHOLD,
    ) -> np.ndarray:
        """Evaluate sequential boolean vertex-group expressions (``|``, ``&``, ``-``, ``~``)."""
        result = np.zeros(self.num_vertices, dtype=np.bool_)
        for raw_name in names:
            op = "|"
            inv = False
            name = raw_name
            if name and name[0] in "|&-":
                op, name = name[0], name[1:]
            if name and name[0] == "~":
                inv, name = True, name[1:]
            g_mask = self.vertex_group(name) > float(threshold)
            if inv:
                g_mask = ~g_mask
            if op == "|":
                result |= g_mask
            elif op == "&":
                result &= g_mask
            elif op == "-":
                result &= ~g_mask
        return result

    def vertex_positions_bind_pose(
        self,
        identity: np.ndarray | None = None,
        expression: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute bind-pose vertices ``(..., V, 3)`` using BLAS float32 GEMV/GEMM."""
        batch_shape: tuple[int, ...] = ()
        if identity is not None:
            id_arr = np.asarray(identity, dtype=np.float32)
            if id_arr.shape[-1] != self.identity_dim:
                raise ContractValidationError(
                    f"identity last dim {id_arr.shape[-1]} != {self.identity_dim}"
                )
            batch_shape = id_arr.shape[:-1]
        else:
            id_arr = None

        if expression is not None:
            exp_arr = np.asarray(expression, dtype=np.float32)
            if exp_arr.shape[-1] != self.expression_dim:
                raise ContractValidationError(
                    f"expression last dim {exp_arr.shape[-1]} != {self.expression_dim}"
                )
            if batch_shape and exp_arr.shape[:-1] != batch_shape:
                raise ContractValidationError(
                    f"Mismatched batch dims: identity={batch_shape}, expression={exp_arr.shape[:-1]}"
                )
            batch_shape = exp_arr.shape[:-1]
        else:
            exp_arr = None

        base = np.broadcast_to(
            self.template_vertex_positions, (*batch_shape, self.num_vertices, 3)
        ).astype(np.float32, copy=True)

        if id_arr is not None:
            id_deltas = (id_arr @ self._id_basis_flat).reshape(*batch_shape, self.num_vertices, 3)
            base = base + id_deltas
        if exp_arr is not None:
            exp_deltas = (exp_arr @ self._expr_basis_flat).reshape(
                *batch_shape, self.num_vertices, 3
            )
            base = base + exp_deltas
        return np.asarray(base, dtype=np.float32)

    def joint_positions_bind_pose(self, identity: np.ndarray | None = None) -> np.ndarray:
        """Compute bind-pose joint positions ``(..., J, 3)``."""
        if identity is None:
            return self.template_joint_positions.copy()
        id_arr = np.asarray(identity, dtype=np.float32)
        if id_arr.shape[-1] != self.identity_dim:
            raise ContractValidationError(
                f"identity last dim {id_arr.shape[-1]} != {self.identity_dim}"
            )
        batch_shape = id_arr.shape[:-1]
        deltas = (id_arr @ self._joint_id_basis_flat).reshape(*batch_shape, self.num_joints, 3)
        return np.asarray(self.template_joint_positions + deltas, dtype=np.float32)

    def forward(
        self,
        identity: np.ndarray | None = None,
        expression: np.ndarray | None = None,
        joint_rotations: np.ndarray | None = None,
        translation: np.ndarray | None = None,
        *,
        apply_cranial_offset: bool = False,
    ) -> np.ndarray:
        """Evaluate full GNM v3.0 mesh forward pass (matches gnm_numpy.GNM.__call__ <= 1e-6)."""
        batch_shapes: list[tuple[int, ...]] = []
        if identity is not None:
            id_arr = np.asarray(identity, dtype=np.float32)
            batch_shapes.append(id_arr.shape[:-1])
        else:
            id_arr = None
        if expression is not None:
            exp_arr = np.asarray(expression, dtype=np.float32)
            batch_shapes.append(exp_arr.shape[:-1])
        else:
            exp_arr = None
        if joint_rotations is not None:
            rot_arr = np.asarray(joint_rotations, dtype=np.float64)
            if rot_arr.ndim < 2 or rot_arr.shape[-2:] != (self.num_joints, 3):
                raise ContractValidationError(
                    f"Expected joint_rotations last dims {(self.num_joints, 3)}, got {rot_arr.shape}"
                )
            batch_shapes.append(rot_arr.shape[:-2])
        else:
            rot_arr = None
        if translation is not None:
            trans_arr = np.asarray(translation, dtype=np.float64)
            if trans_arr.ndim < 1 or trans_arr.shape[-1] != 3:
                raise ContractValidationError(
                    f"Expected translation last dim 3, got {trans_arr.shape}"
                )
            batch_shapes.append(trans_arr.shape[:-1])
        else:
            trans_arr = None

        batch_shape: tuple[int, ...] = batch_shapes[0] if batch_shapes else ()
        for bs in batch_shapes[1:]:
            if bs != batch_shape:
                raise ContractValidationError(f"Mismatched batch shapes: {batch_shapes}")

        bind_v = self.vertex_positions_bind_pose(identity=id_arr, expression=exp_arr).astype(
            np.float64
        )
        if batch_shape and bind_v.shape[:-2] != batch_shape:
            bind_v = np.broadcast_to(bind_v, (*batch_shape, self.num_vertices, 3)).copy()

        # Fast-path when both joint_rotations and translation are absent/zero
        has_rot = rot_arr is not None and bool(np.any(rot_arr != 0.0))
        has_trans = trans_arr is not None and bool(np.any(trans_arr != 0.0))
        if not has_rot and not has_trans:
            out_v = bind_v
        else:
            if rot_arr is None:
                rot_arr = np.zeros((*batch_shape, self.num_joints, 3), dtype=np.float64)
            if trans_arr is None:
                trans_arr = np.zeros((*batch_shape, 3), dtype=np.float64)

            bind_j = self.joint_positions_bind_pose(identity=id_arr).astype(np.float64)
            if batch_shape and bind_j.shape[:-2] != batch_shape:
                bind_j = np.broadcast_to(bind_j, (*batch_shape, self.num_joints, 3)).copy()

            rot_mats = axis_angle_to_rotation_matrix(rot_arr)
            if has_rot:
                correctives = compute_pose_correctives_from_rotation_matrices(
                    rot_mats,
                    self.pose_correctives_regressor,
                    self.num_joints,
                    self.num_vertices,
                )
                bind_v = bind_v + correctives

            j_transforms = joint_transforms_world_from_rotation_matrices(
                bind_j, rot_mats, trans_arr, self.joint_parent_indices
            )
            out_v = linear_blend_skinning_with_transforms(
                bind_v, bind_j, j_transforms, self.skinning_weights
            )

        if apply_cranial_offset:
            out_v = out_v - self._cranial_offset.astype(np.float64)
        return np.asarray(out_v, dtype=np.float32)

    forward_vertices = forward

    def extract_udim_submesh(
        self,
        udim_tile: int,
        *,
        uv_quant_decimals: int = 6,
    ) -> GnmUdimSubmesh:
        """Extract a seam-split renderable submesh for ``udim_tile`` (``1001..1007``)."""
        if udim_tile in self._udim_cache and uv_quant_decimals == 6:
            return self._udim_cache[udim_tile]
        if udim_tile not in GNM_UDIM_TILES:
            raise ContractValidationError(
                f"Unknown GNM UDIM tile {udim_tile}; expected one of {sorted(GNM_UDIM_TILES)}."
            )
        tile_name, group_expr = GNM_UDIM_TILES[udim_tile]
        v_mask = self.vertex_group_mask(*group_expr)
        tri_indices = np.flatnonzero(np.all(v_mask[self.triangles], axis=-1)).astype(np.int32)

        sub_tris_orig = self.triangles[tri_indices]  # (T_sub, 3)
        sub_uvs_orig = self.triangle_uvs[tri_indices]  # (T_sub, 3, 2)

        # Split UV seam vertices deterministically by unique (orig_v, round(u), round(v))
        scale = float(10**uv_quant_decimals)
        key_to_new: dict[tuple[int, int, int], int] = {}
        render_to_gnm: list[int] = []
        render_uvs: list[tuple[float, float]] = []
        new_tris = np.empty_like(sub_tris_orig, dtype=np.int32)

        for ti in range(sub_tris_orig.shape[0]):
            for corner in range(3):
                ov = int(sub_tris_orig[ti, corner])
                u_val = float(sub_uvs_orig[ti, corner, 0])
                v_val = float(sub_uvs_orig[ti, corner, 1])
                key = (ov, round(u_val * scale), round(v_val * scale))
                nv = key_to_new.get(key)
                if nv is None:
                    nv = len(render_to_gnm)
                    key_to_new[key] = nv
                    render_to_gnm.append(ov)
                    render_uvs.append((u_val, v_val))
                new_tris[ti, corner] = nv

        submesh = GnmUdimSubmesh(
            udim_tile=udim_tile,
            name=tile_name,
            triangles=new_tris,
            uvs=np.asarray(render_uvs, dtype=np.float32).reshape(-1, 2),
            render_to_gnm_vertex=np.asarray(render_to_gnm, dtype=np.int32),
            orig_triangle_indices=tri_indices,
        )
        if uv_quant_decimals == 6:
            self._udim_cache[udim_tile] = submesh
        return submesh

    def extract_all_udim_submeshes(self) -> dict[int, GnmUdimSubmesh]:
        """Extract all available UDIM submeshes (``1001..1007``)."""
        out: dict[int, GnmUdimSubmesh] = {}
        for tile_id, (_name, group_expr) in GNM_UDIM_TILES.items():
            # Verify every referenced group exists in this model (supports synthetic fixtures).
            required = [g.lstrip("|&-~") for g in group_expr]
            if all(r in self._vg_lookup for r in required):
                sub = self.extract_udim_submesh(tile_id)
                if sub.num_triangles > 0:
                    out[tile_id] = sub
        return out

    def build_skin_anatomical_region_masks(self, resolution: int) -> dict[str, np.ndarray]:
        """Rasterize GNM's 46 vertex groups onto the UDIM 1001 ``(R, R)`` UV grid.

        Aligns GNM's anatomical left (``+X``, ``U > 0.5``) / right (``-X``, ``U < 0.5``)
        labels to ``FACE_UV_REGIONS`` image-space convention (matching ``dervgen_head_v1``).
        """
        skin = self.extract_udim_submesh(1001)
        r_idx = skin.render_to_gnm_vertex

        def _group_or_zeros(*expr: str) -> np.ndarray:
            try:
                return self.vertex_group_mask(*expr).astype(np.float32)
            except KeyError:
                return np.zeros(self.num_vertices, dtype=np.float32)

        # Build 12 per-GNM-vertex region indicator weights (chirality-aligned with dervgen_head_v1).
        brows_v = _group_or_zeros("left_brow_region", "middle_brow_region", "right_brow_region")
        forehead_v = np.clip(_group_or_zeros("forehead_region") * (1.0 - brows_v), 0.0, 1.0)
        nose_v = _group_or_zeros("nose_region")
        # Image-left (U < 0.5, -X) is anatomical right; image-right (U > 0.5, +X) is anatomical left.
        img_left_cheek_v = _group_or_zeros(
            "right_cheek_region", "right_zygomatic_region", "right_infraorbital_region"
        )
        img_right_cheek_v = _group_or_zeros(
            "left_cheek_region", "left_zygomatic_region", "left_infraorbital_region"
        )
        eye_sockets_v = _group_or_zeros(
            "eye_sockets", "left_orbital_region", "right_orbital_region"
        )
        upper_lip_v = _group_or_zeros("upper_lip", "upper_lip_region")
        lower_lip_v = _group_or_zeros("lower_lip", "lower_lip_region")
        chin_jaw_v = _group_or_zeros("chin_region", "left_parotid_region", "right_parotid_region")
        img_left_ear_v = _group_or_zeros("ears", "&right")
        img_right_ear_v = _group_or_zeros("ears", "&left")
        core_union = np.clip(
            forehead_v
            + nose_v
            + img_left_cheek_v
            + img_right_cheek_v
            + eye_sockets_v
            + upper_lip_v
            + lower_lip_v
            + brows_v
            + chin_jaw_v
            + img_left_ear_v
            + img_right_ear_v,
            0.0,
            1.0,
        )
        neck_scalp_v = np.clip(1.0 - core_union, 0.0, 1.0)

        region_v_map: dict[str, np.ndarray] = {
            "forehead_tzone": forehead_v[r_idx],
            "nose_tzone": nose_v[r_idx],
            "left_cheek": img_left_cheek_v[r_idx],
            "right_cheek": img_right_cheek_v[r_idx],
            "eye_sockets": eye_sockets_v[r_idx],
            "upper_lip": upper_lip_v[r_idx],
            "lower_lip": lower_lip_v[r_idx],
            "eyebrows": brows_v[r_idx],
            "chin_jaw": chin_jaw_v[r_idx],
            "left_ear": img_left_ear_v[r_idx],
            "right_ear": img_right_ear_v[r_idx],
            "neck_scalp": neck_scalp_v[r_idx],
        }
        names = tuple(region_v_map.keys())
        v_attrs = np.stack([region_v_map[k] for k in names], axis=-1).astype(np.float64)  # (Vs, 12)

        out_grid = np.zeros((resolution, resolution, len(names)), dtype=np.float64)
        valid = np.zeros((resolution, resolution), dtype=np.bool_)

        f = skin.triangles.astype(np.int64)
        px_uv = skin.uvs.astype(np.float64) * float(resolution - 1)
        uv0, uv1, uv2 = px_uv[f[:, 0]], px_uv[f[:, 1]], px_uv[f[:, 2]]
        min_x = np.clip(
            np.floor(np.minimum(np.minimum(uv0[:, 0], uv1[:, 0]), uv2[:, 0])), 0, resolution - 1
        ).astype(np.int64)
        max_x = np.clip(
            np.ceil(np.maximum(np.maximum(uv0[:, 0], uv1[:, 0]), uv2[:, 0])), 0, resolution - 1
        ).astype(np.int64)
        min_y = np.clip(
            np.floor(np.minimum(np.minimum(uv0[:, 1], uv1[:, 1]), uv2[:, 1])), 0, resolution - 1
        ).astype(np.int64)
        max_y = np.clip(
            np.ceil(np.maximum(np.maximum(uv0[:, 1], uv1[:, 1]), uv2[:, 1])), 0, resolution - 1
        ).astype(np.int64)
        area = (uv1[:, 0] - uv0[:, 0]) * (uv2[:, 1] - uv0[:, 1]) - (uv1[:, 1] - uv0[:, 1]) * (
            uv2[:, 0] - uv0[:, 0]
        )

        for fi in np.flatnonzero(np.abs(area) > 1e-8):
            x0, x1 = int(min_x[fi]), int(max_x[fi])
            y0, y1 = int(min_y[fi]), int(max_y[fi])
            if x1 < x0 or y1 < y0:
                continue
            gx = np.arange(x0, x1 + 1, dtype=np.float64)
            gy = np.arange(y0, y1 + 1, dtype=np.float64)
            xx, yy = np.meshgrid(gx, gy)
            inv_a = 1.0 / area[fi]
            a0, b0 = uv0[fi, 0], uv0[fi, 1]
            a1, b1 = uv1[fi, 0], uv1[fi, 1]
            a2, b2 = uv2[fi, 0], uv2[fi, 1]
            w0 = ((a1 - xx) * (b2 - yy) - (b1 - yy) * (a2 - xx)) * inv_a
            w1 = ((a2 - xx) * (b0 - yy) - (b2 - yy) * (a0 - xx)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            iy, ix = np.nonzero(inside)
            ry, rx = y0 + iy, x0 + ix
            bw0, bw1, bw2 = w0[iy, ix][:, None], w1[iy, ix][:, None], w2[iy, ix][:, None]
            i0, i1, i2 = f[fi, 0], f[fi, 1], f[fi, 2]
            out_grid[ry, rx] = bw0 * v_attrs[i0] + bw1 * v_attrs[i1] + bw2 * v_attrs[i2]
            valid[ry, rx] = True

        # Uncovered gutter pixels default to neck_scalp=1 so face_core stays cleanly masked.
        out_grid[~valid, -1] = 1.0
        return {
            name: np.clip(out_grid[..., i], 0.0, 1.0).astype(np.float32)
            for i, name in enumerate(names)
        }

    def to_canonical_head_template(
        self,
        *,
        apply_cranial_offset: bool = True,
        landmarks_path: str | Path | None = None,
        max_id_modes: int | None = None,
        max_expr_modes: int | None = None,
    ) -> CanonicalHeadTemplate:
        """Convert the UDIM 1001 skin shell into a seam-split :class:`CanonicalHeadTemplate`."""
        skin = self.extract_udim_submesh(1001)
        r_idx = skin.render_to_gnm_vertex

        render_verts = self.template_vertex_positions[r_idx].astype(np.float32, copy=True)
        if apply_cranial_offset:
            render_verts = (render_verts - self._cranial_offset).astype(np.float32)
        render_faces = skin.triangles.copy()
        render_uvs = skin.uvs.copy()

        normals, tangents, bitangents = compute_vertex_tangent_frame(
            render_verts, render_faces, render_uvs
        )

        # Build orig_gnm_vertex -> first render_vertex lookup for mapping landmarks
        orig_to_render = np.full(self.num_vertices, -1, dtype=np.int32)
        for rv, ov in enumerate(r_idx.tolist()):
            if orig_to_render[ov] < 0:
                orig_to_render[ov] = rv

        bary_idx: np.ndarray | None = None
        bary_w: np.ndarray | None = None
        if landmarks_path is not None or self.num_vertices == 17821:
            raw_idx, raw_w = load_gnm_sparse_68_landmarks(landmarks_path)
            if int(np.max(raw_idx)) < self.num_vertices:
                mapped = orig_to_render[raw_idx]
                if np.all(mapped >= 0):
                    bary_idx = mapped.astype(np.int32)
                    bary_w = raw_w.astype(np.float32)
                    # Verify iBUG-68 chirality: viewer-left eye [36..41] has smaller X than [42..47]
                    lmk_3d = np.einsum(
                        "lkd,lk->ld",
                        render_verts[bary_idx].astype(np.float64),
                        bary_w.astype(np.float64),
                    )
                    if float(np.mean(lmk_3d[36:42, 0])) >= float(np.mean(lmk_3d[42:48, 0])):
                        raise ContractValidationError(
                            "GNM sparse 68 landmarks failed iBUG-68 chirality check "
                            "(expected mean X of landmarks 36..41 < landmarks 42..47)."
                        )
                    top_corner = np.argmax(bary_w, axis=-1)
                    lmk_indices = bary_idx[np.arange(68), top_corner].astype(np.int32)
                else:
                    lmk_indices = np.linspace(0, max(skin.num_vertices - 1, 0), 68, dtype=np.int32)
            else:
                lmk_indices = np.linspace(0, max(skin.num_vertices - 1, 0), 68, dtype=np.int32)
        else:
            lmk_indices = np.linspace(0, max(skin.num_vertices - 1, 0), 68, dtype=np.int32)

        n_id = (
            self.identity_dim if max_id_modes is None else min(int(max_id_modes), self.identity_dim)
        )
        n_exp = (
            self.expression_dim
            if max_expr_modes is None
            else min(int(max_expr_modes), self.expression_dim)
        )
        id_basis_render = np.ascontiguousarray(
            self.vertex_identity_basis[:n_id, r_idx, :], dtype=np.float32
        )
        expr_basis_render = np.ascontiguousarray(
            self.expression_basis[:n_exp, r_idx, :], dtype=np.float32
        )

        return CanonicalHeadTemplate(
            uv_space="gnm_v3",
            vertices=render_verts,
            faces=render_faces,
            uvs=render_uvs,
            normals=normals,
            tangents=tangents,
            bitangents=bitangents,
            landmark_indices=lmk_indices,
            id_basis=id_basis_render,
            expr_basis=expr_basis_render,
            expr_names=self.expression_names[:n_exp],
            landmark_bary_indices=bary_idx,
            landmark_bary_weights=bary_w,
            metadata={
                "gnm_version": self.version,
                "gnm_variant": self.variant,
                "source_sha256": self.source_sha256,
                "orig_vertices": float(self.num_vertices),
                "render_vertices": float(skin.num_vertices),
                "skin_triangles": float(skin.num_triangles),
                "cranial_offset_y": float(self._cranial_offset[1]) if apply_cranial_offset else 0.0,
                "cranial_offset_z": float(self._cranial_offset[2]) if apply_cranial_offset else 0.0,
            },
        )


@functools.lru_cache(maxsize=4)
def _load_gnm_head_model_cached(resolved_path: str, verify_sha256: bool) -> GnmHeadModel:
    return GnmHeadModel.from_npz(resolved_path, verify_sha256=verify_sha256)


def load_gnm_head_model(
    path: str | Path | None = None,
    *,
    verify_sha256: bool = True,
) -> GnmHeadModel:
    """Resolve, verify, and load a cached :class:`GnmHeadModel` instance."""
    resolved = resolve_gnm_weights_path(path, verify_sha256=verify_sha256)
    return _load_gnm_head_model_cached(str(resolved), verify_sha256)


def clear_gnm_model_cache() -> None:
    """Clear the in-process LRU cache of loaded GNM models (for test isolation)."""
    _load_gnm_head_model_cached.cache_clear()


__all__ = [
    "GNM_HEAD_FILENAME",
    "GNM_HEAD_LICENSE",
    "GNM_HEAD_SHA256",
    "GNM_HEAD_URL",
    "GNM_REQUIRED_NPZ_KEYS",
    "GNM_UDIM_TILES",
    "GnmHeadModel",
    "GnmUdimSubmesh",
    "axis_angle_to_rotation_matrix",
    "clear_gnm_model_cache",
    "compute_pose_correctives_from_rotation_matrices",
    "joint_transforms_world_from_rotation_matrices",
    "linear_blend_skinning_with_transforms",
    "load_gnm_head_model",
    "load_gnm_sparse_68_landmarks",
    "resolve_gnm_weights_path",
]

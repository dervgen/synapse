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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon.face_tex._gnm_kinematics import (
    _DERVGEN_TARGET_LMK_CENTROID,
    _NONZERO_GROUP_THRESHOLD,
    GNM_HEAD_FILENAME,
    GNM_HEAD_LICENSE,
    GNM_HEAD_SHA256,
    GNM_HEAD_URL,
    GNM_REQUIRED_NPZ_KEYS,
    GNM_UDIM_TILES,
    _load_npz_safe,
    _sha256_file,
    axis_angle_to_rotation_matrix,
    compute_pose_correctives_from_rotation_matrices,
    joint_transforms_world_from_rotation_matrices,
    linear_blend_skinning_with_transforms,
    load_gnm_sparse_68_landmarks,
    resolve_gnm_weights_path,
)
from synapse.recon.face_tex._gnm_kinematics import (
    GNM_HEAD_DRIVE_RELPATH as GNM_HEAD_DRIVE_RELPATH,
)
from synapse.recon.face_tex._template_types import (
    CanonicalHeadTemplate,
    compute_vertex_tangent_frame,
)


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

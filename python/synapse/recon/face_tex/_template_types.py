# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Leaf canonical head template & tangent-frame primitives (breaks ``face_tex.{gnm_model,topology}`` cycle)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from synapse.recon.face_tex.schemas import CanonicalUVSpace

NUM_LANDMARKS_68: int = 68

EXPRESSION_BASIS_NAMES: tuple[str, ...] = (
    "brow_raise",
    "brow_frown",
    "eye_squint",
    "nasolabial_smile",
    "jaw_open",
    "mouth_pucker",
    "cheek_puff",
    "nose_sneer",
)


@dataclass
class CanonicalHeadTemplate:
    """Procedural parametric canonical head template in right-handed Y-Up metric space."""

    uv_space: CanonicalUVSpace
    vertices: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    bitangents: np.ndarray
    landmark_indices: np.ndarray
    id_basis: np.ndarray
    expr_basis: np.ndarray
    expr_names: tuple[str, ...] = EXPRESSION_BASIS_NAMES
    landmark_bary_indices: np.ndarray | None = None
    landmark_bary_weights: np.ndarray | None = None
    metadata: dict[str, float | str] = field(default_factory=dict)

    def evaluate_landmarks(self, vertices: np.ndarray | None = None) -> np.ndarray:
        """Evaluate 68 3D landmark positions via barycentric weights or vertex indices."""
        verts = np.asarray(self.vertices if vertices is None else vertices, dtype=np.float64)
        if self.landmark_bary_indices is not None and self.landmark_bary_weights is not None:
            tri_verts = verts[self.landmark_bary_indices]
            weights = np.asarray(self.landmark_bary_weights, dtype=np.float64)
            return np.asarray(np.einsum("lkd,lk->ld", tri_verts, weights), dtype=np.float64)
        return np.asarray(verts[self.landmark_indices], dtype=np.float64)

    def evaluate_basis_at_landmarks(self, basis: np.ndarray) -> np.ndarray:
        """Evaluate a linear blendshape basis ``(K, V, 3)`` at the 68 landmarks -> ``(K, 68, 3)``."""
        basis_f64 = np.asarray(basis, dtype=np.float64)
        if self.landmark_bary_indices is not None and self.landmark_bary_weights is not None:
            tri_basis = basis_f64[:, self.landmark_bary_indices, :]
            weights = np.asarray(self.landmark_bary_weights, dtype=np.float64)
            return np.asarray(np.einsum("klmd,lm->kld", tri_basis, weights), dtype=np.float64)
        return np.asarray(basis_f64[:, self.landmark_indices, :], dtype=np.float64)

    def deform(
        self,
        id_coeffs: np.ndarray | None = None,
        expr_coeffs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute deformed 3D vertices ``V_0 + sum(beta_i * B_id) + sum(psi_j * B_exp)``."""
        verts = self.vertices.astype(np.float64, copy=True)
        if id_coeffs is not None and len(id_coeffs) > 0:
            k = min(len(id_coeffs), self.id_basis.shape[0])
            verts += np.tensordot(
                np.asarray(id_coeffs[:k], dtype=np.float64),
                self.id_basis[:k].astype(np.float64),
                axes=([0], [0]),
            )
        if expr_coeffs is not None and len(expr_coeffs) > 0:
            k = min(len(expr_coeffs), self.expr_basis.shape[0])
            verts += np.tensordot(
                np.asarray(expr_coeffs[:k], dtype=np.float64),
                self.expr_basis[:k].astype(np.float64),
                axes=([0], [0]),
            )
        return np.asarray(verts, dtype=np.float32)


@dataclass
class UVTransferLUT:
    """Precomputed sparse barycentric UV-to-UV lookup table with tangent-space rotation."""

    src_uv_space: str
    dst_uv_space: str
    resolution: int
    src_u: np.ndarray
    src_v: np.ndarray
    valid_mask: np.ndarray
    j00: np.ndarray
    j01: np.ndarray
    j10: np.ndarray
    j11: np.ndarray

    @property
    def tangent_rot_cos(self) -> np.ndarray:
        return self.j00

    @property
    def tangent_rot_sin(self) -> np.ndarray:
        return self.j10

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            src_uv_space=np.array(self.src_uv_space),
            dst_uv_space=np.array(self.dst_uv_space),
            resolution=np.array(self.resolution, dtype=np.int32),
            src_u=self.src_u.astype(np.float32),
            src_v=self.src_v.astype(np.float32),
            valid_mask=self.valid_mask.astype(np.bool_),
            j00=self.j00.astype(np.float32),
            j01=self.j01.astype(np.float32),
            j10=self.j10.astype(np.float32),
            j11=self.j11.astype(np.float32),
        )
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> UVTransferLUT:
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                src_uv_space=str(data["src_uv_space"].item()),
                dst_uv_space=str(data["dst_uv_space"].item()),
                resolution=int(data["resolution"].item()),
                src_u=np.asarray(data["src_u"], dtype=np.float32),
                src_v=np.asarray(data["src_v"], dtype=np.float32),
                valid_mask=np.asarray(data["valid_mask"], dtype=np.bool_),
                j00=np.asarray(data["j00"], dtype=np.float32),
                j01=np.asarray(data["j01"], dtype=np.float32),
                j10=np.asarray(data["j10"], dtype=np.float32),
                j11=np.asarray(data["j11"], dtype=np.float32),
            )


def compute_vertex_tangent_frame(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized per-vertex orthonormal ``(normals, tangents, bitangents)``."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uvs, dtype=np.float64)
    n_verts = v.shape[0]

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    uv0, uv1, uv2 = uv[f[:, 0]], uv[f[:, 1]], uv[f[:, 2]]

    e1 = v1 - v0
    e2 = v2 - v0
    du1 = uv1[:, 0] - uv0[:, 0]
    dv1 = uv1[:, 1] - uv0[:, 1]
    du2 = uv2[:, 0] - uv0[:, 0]
    dv2 = uv2[:, 1] - uv0[:, 1]

    face_n = np.cross(e1, e2)
    det = du1 * dv2 - du2 * dv1
    safe_det = np.where(np.abs(det) > 1e-12, det, 1.0)
    inv_det = np.where(np.abs(det) > 1e-12, 1.0 / safe_det, 0.0)

    face_t = (dv2[:, None] * e1 - dv1[:, None] * e2) * inv_det[:, None]
    face_b = (-du2[:, None] * e1 + du1[:, None] * e2) * inv_det[:, None]

    vn = np.zeros((n_verts, 3), dtype=np.float64)
    vt = np.zeros((n_verts, 3), dtype=np.float64)
    vb = np.zeros((n_verts, 3), dtype=np.float64)

    for corner in range(3):
        idx = f[:, corner]
        np.add.at(vn, idx, face_n)
        np.add.at(vt, idx, face_t)
        np.add.at(vb, idx, face_b)

    n_len = np.linalg.norm(vn, axis=-1, keepdims=True)
    vn = np.where(n_len > 1e-10, vn / np.maximum(n_len, 1e-10), np.array([0.0, 0.0, 1.0]))

    vt = vt - np.sum(vt * vn, axis=-1, keepdims=True) * vn
    t_len = np.linalg.norm(vt, axis=-1, keepdims=True)
    fallback_t = np.cross(
        np.where(
            np.abs(vn[:, 1:2]) < 0.9,
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
        ),
        vn,
    )
    fallback_t /= np.maximum(np.linalg.norm(fallback_t, axis=-1, keepdims=True), 1e-10)
    vt = np.where(t_len > 1e-10, vt / np.maximum(t_len, 1e-10), fallback_t)

    vb_ortho = np.cross(vn, vt)
    handedness = np.where(np.sum(vb_ortho * vb, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    vb = vb_ortho * handedness
    vb /= np.maximum(np.linalg.norm(vb, axis=-1, keepdims=True), 1e-10)

    return (
        np.asarray(vn, dtype=np.float32),
        np.asarray(vt, dtype=np.float32),
        np.asarray(vb, dtype=np.float32),
    )


def _project_points(
    pts_3d: np.ndarray,
    camera_k: np.ndarray,
    w2c: np.ndarray,
    *,
    convention: object = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(N, 3)`` world points into image pixels; return ``(xy (N,2), depth_z (N,))``."""
    w2c_arr = np.asarray(w2c, dtype=np.float64)
    y_sign = -1.0
    if convention is not None:
        from synapse.render_core.coord_bridge import (
            CoordConvention,
            convert_w2c_between_conventions,
        )

        w2c_arr = convert_w2c_between_conventions(w2c_arr, convention, CoordConvention.OPENCV)
        y_sign = 1.0
    r = w2c_arr[:3, :3]
    t = w2c_arr[:3, 3]
    pts_cam = pts_3d @ r.T + t[None, :]
    z = np.maximum(pts_cam[:, 2], 1e-4)
    u = camera_k[0, 0] * (pts_cam[:, 0] / z) + camera_k[0, 2]
    v = y_sign * camera_k[1, 1] * (pts_cam[:, 1] / z) + camera_k[1, 2]
    return np.stack([u, v], axis=-1), z


def _project_points_with_jacobian(
    pts_3d: np.ndarray,
    camera_k: np.ndarray,
    w2c: np.ndarray,
    *,
    convention: object = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ``(N, 3)`` world points and return exact ``(xy (N,2), z (N,), d(u,v)/dp_w (N,2,3))``."""
    w2c_arr = np.asarray(w2c, dtype=np.float64)
    y_sign = -1.0
    if convention is not None:
        from synapse.render_core.coord_bridge import (
            CoordConvention,
            convert_w2c_between_conventions,
        )

        w2c_arr = convert_w2c_between_conventions(w2c_arr, convention, CoordConvention.OPENCV)
        y_sign = 1.0
    r = np.asarray(w2c_arr[:3, :3], dtype=np.float64)
    t = np.asarray(w2c_arr[:3, 3], dtype=np.float64)
    pts = np.asarray(pts_3d, dtype=np.float64)
    pts_cam = pts @ r.T + t[None, :]
    z = np.maximum(pts_cam[:, 2], 1e-4)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    fx, fy = float(camera_k[0, 0]), float(camera_k[1, 1])

    u = fx * (pts_cam[:, 0] * inv_z) + float(camera_k[0, 2])
    v = y_sign * fy * (pts_cam[:, 1] * inv_z) + float(camera_k[1, 2])
    proj = np.stack([u, v], axis=-1)

    j_cam = np.zeros((pts.shape[0], 2, 3), dtype=np.float64)
    j_cam[:, 0, 0] = fx * inv_z
    j_cam[:, 0, 2] = -fx * pts_cam[:, 0] * inv_z2
    j_cam[:, 1, 1] = y_sign * fy * inv_z
    j_cam[:, 1, 2] = -y_sign * fy * pts_cam[:, 1] * inv_z2
    j_world = np.einsum("nid,dj->nij", j_cam, r)
    return proj, z, np.asarray(j_world, dtype=np.float64)


__all__ = [
    "EXPRESSION_BASIS_NAMES",
    "NUM_LANDMARKS_68",
    "CanonicalHeadTemplate",
    "UVTransferLUT",
    "_project_points",
    "_project_points_with_jacobian",
    "compute_vertex_tangent_frame",
]

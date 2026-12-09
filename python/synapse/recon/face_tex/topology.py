# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Canonical head templates, anatomical UV masks, and cross-topology UVTransferLUT (SYN-RFC-0072 §4).

Provides:
- Procedural commercial-safe canonical head templates (``dervgen_head_v1``,
  ``mpfb2_head``, ``metahuman_compat``) and research-compatible ``flame_2023`` UV
  parameterization with 68 facial landmarks, PCA identity basis, and ARKit-aligned
  expression basis.
- Vectorized MikkTSpace-compatible vertex tangent frame computation.
- Sparse barycentric ``UVTransferLUT`` with exact 2x2 tangent-space Jacobian
  rotation for lossless normal/micro-normal/wrinkle map cross-topology transfer
  (enforcing ``G-FT02`` and ``NEG-FT06``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
from synapse.recon.face_tex.schemas import CanonicalUVSpace

# Number of canonical facial landmarks (68-point iBUG / standard topology).
NUM_LANDMARKS_68: int = 68

# Expression basis channel order (aligned with ARKit52 primary wrinkle & jaw drivers).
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
    vertices: np.ndarray  # (V, 3) float32, head centered near origin, height ~0.24 m, facing +Z
    faces: np.ndarray  # (F, 3) int32
    uvs: np.ndarray  # (V, 2) float32 in [0, 1]
    normals: np.ndarray  # (V, 3) float32 unit normals
    tangents: np.ndarray  # (V, 3) float32 unit tangents (+U)
    bitangents: np.ndarray  # (V, 3) float32 unit bitangents (+V)
    landmark_indices: np.ndarray  # (68,) int32 vertex indices for 68 facial landmarks
    id_basis: np.ndarray  # (K_id, V, 3) float32 PCA identity blendshape offsets
    expr_basis: np.ndarray  # (K_exp, V, 3) float32 expression blendshape offsets
    expr_names: tuple[str, ...] = EXPRESSION_BASIS_NAMES
    landmark_bary_indices: np.ndarray | None = None  # (68, 3) int32 triangle vertex indices
    landmark_bary_weights: np.ndarray | None = None  # (68, 3) float32 barycentric weights
    metadata: dict[str, float | str] = field(default_factory=dict)

    def evaluate_landmarks(self, vertices: np.ndarray | None = None) -> np.ndarray:
        """Evaluate 68 3D landmark positions via barycentric weights or vertex indices.

        Returns a ``(68, 3)`` float64 array. When ``landmark_bary_indices`` and
        ``landmark_bary_weights`` are populated (e.g., ``gnm_v3``), computes
        exact sub-vertex barycentric interpolation; otherwise falls back to
        ``vertices[self.landmark_indices]``.
        """
        verts = np.asarray(self.vertices if vertices is None else vertices, dtype=np.float64)
        if self.landmark_bary_indices is not None and self.landmark_bary_weights is not None:
            tri_verts = verts[self.landmark_bary_indices]  # (68, 3, 3)
            weights = np.asarray(self.landmark_bary_weights, dtype=np.float64)  # (68, 3)
            return np.asarray(np.einsum("lkd,lk->ld", tri_verts, weights), dtype=np.float64)
        return np.asarray(verts[self.landmark_indices], dtype=np.float64)

    def evaluate_basis_at_landmarks(self, basis: np.ndarray) -> np.ndarray:
        """Evaluate a linear blendshape basis ``(K, V, 3)`` at the 68 landmarks -> ``(K, 68, 3)``."""
        basis_f64 = np.asarray(basis, dtype=np.float64)
        if self.landmark_bary_indices is not None and self.landmark_bary_weights is not None:
            tri_basis = basis_f64[:, self.landmark_bary_indices, :]  # (K, 68, 3, 3)
            weights = np.asarray(self.landmark_bary_weights, dtype=np.float64)  # (68, 3)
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
    """Precomputed sparse barycentric UV-to-UV lookup table with tangent-space rotation.

    For each destination texel ``(row, col)``, stores the corresponding source UV
    coordinates ``(src_u, src_v)`` and the orthonormal 2x2 tangent-frame Jacobian
    ``[[j00, j01], [j10, j11]]`` mapping source tangent ``(nx, ny)`` into
    destination tangent ``(nx', ny')``.
    """

    src_uv_space: str
    dst_uv_space: str
    resolution: int
    src_u: np.ndarray  # (R, R) float32 in [0, 1]
    src_v: np.ndarray  # (R, R) float32 in [0, 1]
    valid_mask: np.ndarray  # (R, R) bool
    j00: np.ndarray  # (R, R) float32 = T_src . T_dst
    j01: np.ndarray  # (R, R) float32 = B_src . T_dst
    j10: np.ndarray  # (R, R) float32 = T_src . B_dst
    j11: np.ndarray  # (R, R) float32 = B_src . B_dst

    @property
    def tangent_rot_cos(self) -> np.ndarray:
        """Cosine of local tangent rotation angle."""
        return self.j00

    @property
    def tangent_rot_sin(self) -> np.ndarray:
        """Sine of local tangent rotation angle."""
        return self.j10

    def save_npz(self, path: str | Path) -> Path:
        """Persist LUT to compressed ``.npz`` archive."""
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
        """Load LUT from ``.npz`` archive."""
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

    # Gram-Schmidt orthogonalize T against N; preserve B handedness.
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


def _apply_uv_space_transform(
    u_base: np.ndarray,
    v_base: np.ndarray,
    uv_space: CanonicalUVSpace,
    *,
    uv_rotation_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map base cylindrical-equirectangular head UV into the target canonical UV layout."""
    # Base (u_base, v_base) in [0, 1]^2 with front face centered at (0.5, 0.5).
    if uv_space == "dervgen_head_v1":
        # Non-linear warp allocating >=60% UV area to frontal facial core.
        du = u_base - 0.5
        u = 0.5 + 0.5 * np.sign(du) * np.power(np.abs(2.0 * du), 0.85)
        u = 0.03 + 0.94 * u
        v = 0.04 + 0.92 * v_base
    elif uv_space == "flame_2023":
        # FLAME-like slightly tighter lateral framing & vertical shift.
        u = 0.06 + 0.88 * u_base
        v = 0.08 + 0.84 * v_base
    elif uv_space == "mpfb2_head":
        # MPFB2 / MakeHuman head island framing.
        u = 0.05 + 0.90 * u_base
        v = 0.05 + 0.88 * v_base
    else:  # metahuman_compat
        # MetaHuman-compatible centered UDIM-1001 frontal emphasis.
        du = u_base - 0.5
        u = 0.5 + 0.46 * np.sign(du) * np.power(np.abs(2.0 * du), 0.80)
        v = 0.06 + 0.88 * v_base

    if abs(uv_rotation_deg) > 1e-6:
        rad = np.deg2rad(uv_rotation_deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        cu = u - 0.5
        cv = v - 0.5
        # Scale by 0.65 so rotated island remains strictly inside [0, 1]^2.
        u = 0.5 + 0.65 * (c * cu - s * cv)
        v = 0.5 + 0.65 * (s * cu + c * cv)

    return (
        np.clip(u, 0.005, 0.995).astype(np.float32),
        np.clip(v, 0.005, 0.995).astype(np.float32),
    )


def build_canonical_head_template(
    uv_space: CanonicalUVSpace = "dervgen_head_v1",
    *,
    lat_steps: int = 44,
    lon_steps: int = 60,
    uv_rotation_deg: float = 0.0,
    gnm_weights_path: str | Path | None = None,
) -> CanonicalHeadTemplate:
    """Build a deterministic, sculpted parametric 3D head mesh with canonical UV & bases.

    Geometry is centered near the origin in metric meters (height ~0.23 m, width
    ~0.155 m, depth ~0.19 m), right-handed Y-Up, face looking along ``+Z``.
    """
    if uv_space == "gnm_v3":
        from synapse.recon.face_tex.gnm_model import load_gnm_head_model

        gnm_model = load_gnm_head_model(gnm_weights_path, verify_sha256=True)
        return gnm_model.to_canonical_head_template(apply_cranial_offset=True)
    n_lat = max(16, int(lat_steps))
    n_lon = max(24, int(lon_steps))

    # Latitude theta from bottom of neck (-0.45*pi) to crown (+0.48*pi).
    theta = np.linspace(-0.44 * np.pi, 0.47 * np.pi, n_lat, dtype=np.float64)
    # Longitude phi from -pi (back-left seam) through 0 (front nose) to +pi (back-right seam).
    phi = np.linspace(-np.pi, np.pi, n_lon, dtype=np.float64)
    phi_grid, theta_grid = np.meshgrid(phi, theta)  # (n_lat, n_lon)

    # Base cranial ellipsoid (metric meters).
    rx = 0.078
    ry = 0.112
    rz = 0.094

    cos_t = np.cos(theta_grid)
    sin_t = np.sin(theta_grid)
    sin_p = np.sin(phi_grid)
    cos_p = np.cos(phi_grid)

    # Taper jaw & broaden cranium slightly.
    jaw_taper = np.where(sin_t < 0.0, 1.0 - 0.24 * np.clip(-sin_t, 0.0, 1.0) ** 1.4, 1.04)
    # Neck transition below chin.
    neck_blend = np.clip((-theta_grid - 0.28 * np.pi) / (0.16 * np.pi), 0.0, 1.0)
    x = rx * jaw_taper * cos_t * sin_p * (1.0 - 0.35 * neck_blend)
    y = ry * sin_t - 0.025 * neck_blend
    z = rz * jaw_taper * cos_t * cos_p * (1.0 - 0.30 * neck_blend)

    # Anatomical facial relief (front hemisphere cos_p > 0):
    def _gauss2d(p0: float, t0: float, sp: float, st: float) -> np.ndarray:
        dp = phi_grid - p0
        dt = theta_grid - t0
        return np.exp(-0.5 * ((dp / sp) ** 2 + (dt / st) ** 2))

    # Nose bridge + tip protrusion.
    nose = 0.022 * _gauss2d(0.0, -0.02, 0.14, 0.14) + 0.014 * _gauss2d(0.0, 0.12, 0.11, 0.14)
    # Brow ridge protrusion.
    brow = 0.008 * (_gauss2d(-0.32, 0.26, 0.18, 0.08) + _gauss2d(0.32, 0.26, 0.18, 0.08))
    # Eye socket recesses.
    sockets = -0.011 * (_gauss2d(-0.32, 0.14, 0.14, 0.08) + _gauss2d(0.32, 0.14, 0.14, 0.08))
    # Cheekbones.
    cheeks = 0.009 * (_gauss2d(-0.46, -0.04, 0.22, 0.14) + _gauss2d(0.46, -0.04, 0.22, 0.14))
    # Upper & lower lips.
    lips = 0.009 * _gauss2d(0.0, -0.22, 0.20, 0.045) + 0.008 * _gauss2d(0.0, -0.29, 0.18, 0.045)
    # Chin prominence.
    chin = 0.010 * _gauss2d(0.0, -0.44, 0.22, 0.10)
    # Left & right ears along +/-X.
    ears = 0.013 * (
        _gauss2d(-0.48 * np.pi, 0.04, 0.12, 0.16) + _gauss2d(0.48 * np.pi, 0.04, 0.12, 0.16)
    )

    radial_offset = nose + brow + sockets + cheeks + lips + chin
    z = z + radial_offset * np.clip(cos_p, 0.0, 1.0)
    x = x + ears * np.sign(sin_p)

    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)

    # Canonical UV coordinates.
    u_base = (phi_grid + np.pi) / (2.0 * np.pi)
    v_base = (theta_grid - theta[0]) / max(theta[-1] - theta[0], 1e-8)
    u_mapped, v_mapped = _apply_uv_space_transform(
        u_base, v_base, uv_space, uv_rotation_deg=uv_rotation_deg
    )
    uvs = np.stack([u_mapped, v_mapped], axis=-1).reshape(-1, 2).astype(np.float32)

    # Vectorized triangulation of the (n_lat, n_lon) regular grid (CCW outward normals).
    rows = np.arange(n_lat - 1, dtype=np.int32)
    cols = np.arange(n_lon - 1, dtype=np.int32)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    i00 = (rr * n_lon + cc).ravel()
    i01 = (rr * n_lon + (cc + 1)).ravel()
    i10 = ((rr + 1) * n_lon + cc).ravel()
    i11 = ((rr + 1) * n_lon + (cc + 1)).ravel()
    tri_a = np.stack([i00, i01, i11], axis=-1)
    tri_b = np.stack([i00, i11, i10], axis=-1)
    faces = np.concatenate([tri_a, tri_b], axis=0).astype(np.int32)

    normals, tangents, bitangents = compute_vertex_tangent_frame(vertices, faces, uvs)

    # 68 canonical facial landmark vertex indices sampled on anatomical (phi, theta) anchors.
    lmk_phi_theta = _canonical_68_landmark_angles()
    phi_flat = phi_grid.ravel()
    theta_flat = theta_grid.ravel()
    d2 = (phi_flat[None, :] - lmk_phi_theta[:, 0:1]) ** 2 + (
        theta_flat[None, :] - lmk_phi_theta[:, 1:2]
    ) ** 2
    landmark_indices = np.argmin(d2, axis=1).astype(np.int32)

    # 8-mode PCA identity shape basis (width, height, nose length, jaw width, brow, cheek, lip, depth).
    id_basis = _build_identity_basis(phi_grid, theta_grid, vertices.shape[0])
    # 8-mode ARKit-aligned expression basis.
    expr_basis = _build_expression_basis(phi_grid, theta_grid, vertices.shape[0])

    return CanonicalHeadTemplate(
        uv_space=uv_space,
        vertices=vertices,
        faces=faces,
        uvs=uvs,
        normals=normals,
        tangents=tangents,
        bitangents=bitangents,
        landmark_indices=landmark_indices,
        id_basis=id_basis,
        expr_basis=expr_basis,
        metadata={
            "lat_steps": float(n_lat),
            "lon_steps": float(n_lon),
            "uv_rotation_deg": float(uv_rotation_deg),
        },
    )


def _canonical_68_landmark_angles() -> np.ndarray:
    """Return 68 standard (phi, theta) anatomical landmark coordinates (in radians)."""
    pts: list[tuple[float, float]] = []
    # 0..16: Jawline (left ear -> chin -> right ear)
    for k in range(17):
        t = (k - 8) / 8.0  # -1..+1
        pts.append((t * 0.95, -0.45 + 0.40 * (t * t)))
    # 17..21: Left eyebrow
    for k in range(5):
        t = k / 4.0
        pts.append((-0.55 + 0.35 * t, 0.26 + 0.04 * np.sin(np.pi * t)))
    # 22..26: Right eyebrow
    for k in range(5):
        t = k / 4.0
        pts.append((0.20 + 0.35 * t, 0.26 + 0.04 * np.sin(np.pi * t)))
    # 27..30: Nose bridge
    for k in range(4):
        pts.append((0.0, 0.19 - 0.075 * k))
    # 31..35: Nose base
    for k in range(5):
        pts.append((-0.14 + 0.07 * k, -0.07 - 0.015 * (1.0 - abs(k - 2) / 2.0)))
    # 36..41: Left eye contour
    for a in np.linspace(np.pi, -np.pi, 6, endpoint=False):
        pts.append((-0.33 + 0.11 * float(np.cos(a)), 0.14 + 0.045 * float(np.sin(a))))
    # 42..47: Right eye contour
    for a in np.linspace(np.pi, -np.pi, 6, endpoint=False):
        pts.append((0.33 + 0.11 * float(np.cos(a)), 0.14 + 0.045 * float(np.sin(a))))
    # 48..59: Outer lip contour
    for a in np.linspace(np.pi, -np.pi, 12, endpoint=False):
        pts.append((0.22 * float(np.cos(a)), -0.255 + 0.065 * float(np.sin(a))))
    # 60..67: Inner lip contour
    for a in np.linspace(np.pi, -np.pi, 8, endpoint=False):
        pts.append((0.15 * float(np.cos(a)), -0.255 + 0.032 * float(np.sin(a))))
    return np.asarray(pts, dtype=np.float64)


def _build_identity_basis(
    phi_grid: np.ndarray,
    theta_grid: np.ndarray,
    n_verts: int,
) -> np.ndarray:
    """Build 8 smooth orthogonalized metric PCA identity shape modes."""
    cos_p = np.clip(np.cos(phi_grid), 0.0, 1.0).ravel()
    sin_p = np.sin(phi_grid).ravel()
    sin_t = np.sin(theta_grid).ravel()
    phi_f = phi_grid.ravel()
    theta_f = theta_grid.ravel()

    basis = np.zeros((8, n_verts, 3), dtype=np.float32)
    # 0: Head width
    basis[0, :, 0] = 0.012 * sin_p
    # 1: Head height
    basis[1, :, 1] = 0.015 * sin_t
    # 2: Facial depth
    basis[2, :, 2] = 0.012 * cos_p
    # 3: Nose protrusion
    nose_w = np.exp(-0.5 * ((phi_f / 0.16) ** 2 + ((theta_f + 0.02) / 0.16) ** 2))
    basis[3, :, 2] = 0.010 * nose_w
    # 4: Jaw width
    jaw_w = np.clip(-sin_t, 0.0, 1.0)
    basis[4, :, 0] = 0.011 * jaw_w * sin_p
    # 5: Cheekbone prominence
    cheek_w = np.exp(-0.5 * (((np.abs(phi_f) - 0.45) / 0.22) ** 2 + ((theta_f + 0.03) / 0.15) ** 2))
    basis[5, :, 2] = 0.008 * cheek_w
    basis[5, :, 0] = 0.005 * cheek_w * np.sign(phi_f)
    # 6: Brow prominence
    brow_w = np.exp(-0.5 * (((np.abs(phi_f) - 0.32) / 0.24) ** 2 + ((theta_f - 0.26) / 0.10) ** 2))
    basis[6, :, 2] = 0.007 * brow_w
    # 7: Chin length
    chin_w = np.exp(-0.5 * ((phi_f / 0.25) ** 2 + ((theta_f + 0.44) / 0.12) ** 2))
    basis[7, :, 1] = -0.009 * chin_w
    basis[7, :, 2] = 0.006 * chin_w
    return basis


def _build_expression_basis(
    phi_grid: np.ndarray,
    theta_grid: np.ndarray,
    n_verts: int,
) -> np.ndarray:
    """Build 8 ARKit-aligned facial expression deformation modes."""
    phi_f = phi_grid.ravel()
    theta_f = theta_grid.ravel()
    basis = np.zeros((len(EXPRESSION_BASIS_NAMES), n_verts, 3), dtype=np.float32)

    # 0: brow_raise
    w_brow = np.exp(-0.5 * (((np.abs(phi_f) - 0.28) / 0.24) ** 2 + ((theta_f - 0.27) / 0.10) ** 2))
    basis[0, :, 1] = 0.008 * w_brow
    # 1: brow_frown
    w_glab = np.exp(-0.5 * ((phi_f / 0.22) ** 2 + ((theta_f - 0.24) / 0.09) ** 2))
    basis[1, :, 0] = -0.005 * w_glab * np.sign(phi_f)
    basis[1, :, 1] = -0.005 * w_glab
    # 2: eye_squint
    w_squint = np.exp(
        -0.5 * (((np.abs(phi_f) - 0.44) / 0.16) ** 2 + ((theta_f - 0.11) / 0.09) ** 2)
    )
    basis[2, :, 1] = 0.005 * w_squint
    basis[2, :, 2] = 0.003 * w_squint
    # 3: nasolabial_smile
    w_mouth_corner = np.exp(
        -0.5 * (((np.abs(phi_f) - 0.24) / 0.15) ** 2 + ((theta_f + 0.24) / 0.10) ** 2)
    )
    basis[3, :, 0] = 0.007 * w_mouth_corner * np.sign(phi_f)
    basis[3, :, 1] = 0.007 * w_mouth_corner
    # 4: jaw_open
    w_jaw = np.exp(-0.5 * ((phi_f / 0.35) ** 2 + ((theta_f + 0.36) / 0.16) ** 2))
    basis[4, :, 1] = -0.015 * w_jaw
    basis[4, :, 2] = -0.004 * w_jaw
    # 5: mouth_pucker
    w_lips = np.exp(-0.5 * ((phi_f / 0.20) ** 2 + ((theta_f + 0.25) / 0.08) ** 2))
    basis[5, :, 0] = -0.006 * w_lips * np.sign(phi_f)
    basis[5, :, 2] = 0.008 * w_lips
    # 6: cheek_puff
    w_cheek = np.exp(-0.5 * (((np.abs(phi_f) - 0.42) / 0.18) ** 2 + ((theta_f + 0.12) / 0.14) ** 2))
    basis[6, :, 0] = 0.009 * w_cheek * np.sign(phi_f)
    basis[6, :, 2] = 0.007 * w_cheek
    # 7: nose_sneer
    w_sneer = np.exp(-0.5 * (((np.abs(phi_f) - 0.12) / 0.12) ** 2 + ((theta_f + 0.05) / 0.10) ** 2))
    basis[7, :, 1] = 0.006 * w_sneer
    return basis


def build_anatomical_region_masks(
    uv_space: CanonicalUVSpace,
    resolution: int,
) -> dict[str, np.ndarray]:
    """Generate 12 anatomical soft/binary UV region masks for a canonical UV layout."""
    # Evaluate region ellipses in base (u_base, v_base) and warp via target UV layout.
    ys = np.linspace(0.0, 1.0, resolution, dtype=np.float64)
    xs = np.linspace(0.0, 1.0, resolution, dtype=np.float64)
    uu, vv = np.meshgrid(xs, ys)

    # Approximate inverse of _apply_uv_space_transform to map target UV back to normalized face coords.
    if uv_space == "flame_2023":
        ub = np.clip((uu - 0.06) / 0.88, 0.0, 1.0)
        vb = np.clip((vv - 0.08) / 0.84, 0.0, 1.0)
    elif uv_space == "mpfb2_head":
        ub = np.clip((uu - 0.05) / 0.90, 0.0, 1.0)
        vb = np.clip((vv - 0.05) / 0.88, 0.0, 1.0)
    elif uv_space == "metahuman_compat":
        du = np.clip((uu - 0.5) / 0.46, -1.0, 1.0)
        ub = 0.5 + 0.5 * np.sign(du) * np.power(np.abs(du), 1.0 / 0.80)
        vb = np.clip((vv - 0.06) / 0.88, 0.0, 1.0)
    elif uv_space == "gnm_v3":
        # Offline approximate GNM v3.0 UDIM-1001 skin-shell UV normalization;
        # exact vertex-group rasterization is used when gnm_head.npz is loaded.
        ub = np.clip((uu - 0.04) / 0.92, 0.0, 1.0)
        vb = np.clip((vv - 0.05) / 0.90, 0.0, 1.0)
    else:  # dervgen_head_v1
        u0 = np.clip((uu - 0.03) / 0.94, 0.0, 1.0)
        du = (u0 - 0.5) * 2.0
        ub = 0.5 + 0.5 * np.sign(du) * np.power(np.abs(du), 1.0 / 0.85)
        vb = np.clip((vv - 0.04) / 0.92, 0.0, 1.0)

    def _ell(u0: float, v0: float, su: float, sv: float) -> np.ndarray:
        r2 = ((ub - u0) / su) ** 2 + ((vb - v0) / sv) ** 2
        return np.clip(np.exp(-0.5 * r2), 0.0, 1.0).astype(np.float32)

    brows = np.maximum(_ell(0.41, 0.655, 0.062, 0.020), _ell(0.59, 0.655, 0.062, 0.020))
    masks: dict[str, np.ndarray] = {
        "forehead_tzone": (_ell(0.50, 0.745, 0.12, 0.075) * (1.0 - brows)).astype(np.float32),
        "nose_tzone": _ell(0.50, 0.50, 0.048, 0.095),
        "left_cheek": _ell(0.35, 0.45, 0.068, 0.090),
        "right_cheek": _ell(0.65, 0.45, 0.068, 0.090),
        "eye_sockets": np.maximum(_ell(0.41, 0.59, 0.055, 0.042), _ell(0.59, 0.59, 0.055, 0.042)),
        "upper_lip": _ell(0.50, 0.355, 0.062, 0.020),
        "lower_lip": _ell(0.50, 0.315, 0.058, 0.022),
        "eyebrows": brows,
        "chin_jaw": _ell(0.50, 0.22, 0.11, 0.065),
        "left_ear": _ell(0.24, 0.52, 0.055, 0.095),
        "right_ear": _ell(0.76, 0.52, 0.055, 0.095),
        "neck_scalp": np.clip(
            np.where((vb < 0.16) | (vb > 0.85) | (ub < 0.16) | (ub > 0.84), 1.0, 0.0), 0.0, 1.0
        ).astype(np.float32),
    }
    return masks


def build_anatomical_pbr_priors(
    uv_space: CanonicalUVSpace,
    resolution: int,
) -> dict[str, np.ndarray]:
    """Build anatomical skin PBR prior maps (roughness, specular, thickness, fuzz, face_core)."""
    masks = build_anatomical_region_masks(uv_space, resolution)
    tzone = np.clip(masks["forehead_tzone"] + masks["nose_tzone"], 0.0, 1.0)
    lips = np.clip(masks["upper_lip"] + masks["lower_lip"], 0.0, 1.0)
    cheeks = np.clip(masks["left_cheek"] + masks["right_cheek"] + masks["chin_jaw"], 0.0, 1.0)
    ears = np.clip(masks["left_ear"] + masks["right_ear"], 0.0, 1.0)
    brows = masks["eyebrows"]
    eyes = masks["eye_sockets"]

    # Skin roughness: oilier T-zone & lips (~0.32), cheeks (~0.47), brows/scalp rougher (~0.74).
    roughness = (
        0.48 - 0.15 * tzone - 0.16 * lips + 0.26 * brows + 0.18 * masks["neck_scalp"]
    ).astype(np.float32)
    roughness = np.clip(roughness, 0.24, 0.86)

    # Specular F0 modulation: higher on T-zone sebum & lips, lower on eyebrows.
    specular = (0.44 + 0.18 * tzone + 0.16 * lips - 0.14 * brows).astype(np.float32)
    specular = np.clip(specular, 0.28, 0.72)

    # Optical SSS thickness: thin translucent ears, nose wings, eyelids, lips -> high transmission value.
    thickness = 0.28 + 0.55 * ears + 0.38 * masks["nose_tzone"] + 0.35 * eyes + 0.30 * lips
    thickness = np.clip(thickness, 0.15, 0.95).astype(np.float32)

    # Vellus hair (peach fuzz): cheeks, jaw, forehead edges; strictly 0 on eyes and lips.
    fuzz = np.clip(0.55 * cheeks + 0.22 * masks["forehead_tzone"] - 0.8 * eyes - 0.9 * lips, 0, 1)
    fuzz = np.where((lips > 0.35) | (eyes > 0.40), 0.0, fuzz).astype(np.float32)

    face_core = np.clip(1.0 - masks["neck_scalp"], 0.0, 1.0).astype(np.float32)

    return {
        "roughness": roughness,
        "specular": specular,
        "thickness": thickness,
        "fuzz": fuzz,
        "face_core": face_core,
        "tzone": tzone.astype(np.float32),
    }


def _rasterize_uv_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    tangents: np.ndarray,
    bitangents: np.ndarray,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize mesh surface position, tangent, and bitangent into a ``(R, R)`` UV grid."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uvs, dtype=np.float64)
    t_arr = np.asarray(tangents, dtype=np.float64)
    b_arr = np.asarray(bitangents, dtype=np.float64)

    pos_map = np.zeros((resolution, resolution, 3), dtype=np.float64)
    tan_map = np.zeros((resolution, resolution, 3), dtype=np.float64)
    bit_map = np.zeros((resolution, resolution, 3), dtype=np.float64)
    valid = np.zeros((resolution, resolution), dtype=np.bool_)

    px_uv = uv * float(resolution - 1)
    uv0 = px_uv[f[:, 0]]
    uv1 = px_uv[f[:, 1]]
    uv2 = px_uv[f[:, 2]]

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
    non_deg = np.flatnonzero(np.abs(area) > 1e-8)

    for fi in non_deg:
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
        ry = y0 + iy
        rx = x0 + ix
        bw0 = w0[iy, ix][:, None]
        bw1 = w1[iy, ix][:, None]
        bw2 = w2[iy, ix][:, None]

        i0, i1, i2 = f[fi, 0], f[fi, 1], f[fi, 2]
        pos_map[ry, rx] = bw0 * v[i0] + bw1 * v[i1] + bw2 * v[i2]
        tan_map[ry, rx] = bw0 * t_arr[i0] + bw1 * t_arr[i1] + bw2 * t_arr[i2]
        bit_map[ry, rx] = bw0 * b_arr[i0] + bw1 * b_arr[i1] + bw2 * b_arr[i2]
        valid[ry, rx] = True

    tan_map /= np.maximum(np.linalg.norm(tan_map, axis=-1, keepdims=True), 1e-8)
    bit_map /= np.maximum(np.linalg.norm(bit_map, axis=-1, keepdims=True), 1e-8)
    return pos_map, tan_map, bit_map, valid


def _closest_point_on_triangles_barycentric(
    points: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized closest-point projection of ``N`` points onto ``N`` paired triangles.

    Returns ``(w0, w1, w2, dist_sq)`` with clamped valid barycentric weights.
    """
    e0 = v1 - v0
    e1 = v2 - v0
    diff = points - v0

    d00 = np.sum(e0 * e0, axis=-1)
    d01 = np.sum(e0 * e1, axis=-1)
    d11 = np.sum(e1 * e1, axis=-1)
    d20 = np.sum(diff * e0, axis=-1)
    d21 = np.sum(diff * e1, axis=-1)

    denom = np.maximum(d00 * d11 - d01 * d01, 1e-12)
    b1 = (d11 * d20 - d01 * d21) / denom
    b2 = (d00 * d21 - d01 * d20) / denom
    b0 = 1.0 - b1 - b2

    # Clamp barycentrics to the simplex (fast exact-enough projection for dense head meshes).
    b0 = np.clip(b0, 0.0, 1.0)
    b1 = np.clip(b1, 0.0, 1.0)
    b2 = np.clip(b2, 0.0, 1.0)
    bsum = np.maximum(b0 + b1 + b2, 1e-12)
    b0 /= bsum
    b1 /= bsum
    b2 /= bsum

    closest = b0[:, None] * v0 + b1[:, None] * v1 + b2[:, None] * v2
    dist_sq = np.sum((points - closest) ** 2, axis=-1)
    return b0, b1, b2, dist_sq


def build_uv_transfer_lut(
    src_template: CanonicalHeadTemplate,
    dst_template: CanonicalHeadTemplate,
    *,
    resolution: int = 256,
) -> UVTransferLUT:
    """Build a sparse barycentric UVTransferLUT mapping ``src_template`` onto ``dst_template``.

    Uses ``@aether//geo`` ``bvh_closest_points`` when available, falling back to
    vectorized triangle-centroid KD-Tree + barycentric projection. Computes the
    exact 2x2 orthonormal tangent-frame Jacobian so tangent-space normal maps
    rotate accurately across arbitrarily oriented UV layouts (``G-FT02``, ``NEG-FT06``).
    """
    pos_dst, tan_dst, bit_dst, valid = _rasterize_uv_surface(
        dst_template.vertices,
        dst_template.faces,
        dst_template.uvs,
        dst_template.tangents,
        dst_template.bitangents,
        resolution,
    )

    src_u = np.zeros((resolution, resolution), dtype=np.float32)
    src_v = np.zeros((resolution, resolution), dtype=np.float32)
    j00 = np.ones((resolution, resolution), dtype=np.float32)
    j01 = np.zeros((resolution, resolution), dtype=np.float32)
    j10 = np.zeros((resolution, resolution), dtype=np.float32)
    j11 = np.ones((resolution, resolution), dtype=np.float32)

    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return UVTransferLUT(
            src_uv_space=src_template.uv_space,
            dst_uv_space=dst_template.uv_space,
            resolution=resolution,
            src_u=src_u,
            src_v=src_v,
            valid_mask=valid,
            j00=j00,
            j01=j01,
            j10=j10,
            j11=j11,
        )

    q_pts = pos_dst.reshape(-1, 3)[valid_idx]
    q_tan = tan_dst.reshape(-1, 3)[valid_idx]
    q_bit = bit_dst.reshape(-1, 3)[valid_idx]

    src_verts = src_template.vertices.astype(np.float64)
    src_faces = src_template.faces.astype(np.int64)
    src_uvs = src_template.uvs.astype(np.float64)
    src_tan = src_template.tangents.astype(np.float64)
    src_bit = src_template.bitangents.astype(np.float64)

    # Find top-K candidate source triangles per query point via @aether//geo BVH
    # (when native extension is present) or scipy cKDTree / NumPy centroid fallback.
    centroids = (
        src_verts[src_faces[:, 0]] + src_verts[src_faces[:, 1]] + src_verts[src_faces[:, 2]]
    ) / 3.0

    k_cand = min(12, centroids.shape[0])
    cand_faces: np.ndarray | None = None
    geo = get_aether_geo()
    if geo is not None and hasattr(geo, "bvh_closest_points"):
        try:
            bvh_idx_raw, _ = geo.bvh_closest_points(
                np.ascontiguousarray(src_verts, dtype=np.float32),
                np.ascontiguousarray(q_pts, dtype=np.float32),
            )
            nearest_v = np.asarray(bvh_idx_raw, dtype=np.int64).ravel()
            if nearest_v.shape[0] == q_pts.shape[0]:
                # Map each source vertex to its incident triangles (up to k_cand per vertex).
                n_sv = src_verts.shape[0]
                v_faces: list[list[int]] = [[] for _ in range(n_sv)]
                for fi_i in range(src_faces.shape[0]):
                    v_faces[int(src_faces[fi_i, 0])].append(fi_i)
                    v_faces[int(src_faces[fi_i, 1])].append(fi_i)
                    v_faces[int(src_faces[fi_i, 2])].append(fi_i)
                v_face_table = np.zeros((n_sv, k_cand), dtype=np.int64)
                for vi, flist in enumerate(v_faces):
                    if flist:
                        take = flist[:k_cand]
                        v_face_table[vi, : len(take)] = take
                        if len(take) < k_cand:
                            v_face_table[vi, len(take) :] = take[0]
                cand_faces = v_face_table[np.clip(nearest_v, 0, n_sv - 1)]
        except Exception:
            cand_faces = None

    if cand_faces is None:
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(centroids)
            _, cand_faces = tree.query(q_pts, k=k_cand)
            if cand_faces.ndim == 1:
                cand_faces = cand_faces[:, None]
        except ImportError:
            # Pure-NumPy chunked nearest-centroid fallback.
            n_q = q_pts.shape[0]
            cand_faces = np.empty((n_q, k_cand), dtype=np.int64)
            chunk = 1024
            for start in range(0, n_q, chunk):
                end = min(start + chunk, n_q)
                diff = q_pts[start:end, None, :] - centroids[None, :, :]
                d2 = np.sum(diff * diff, axis=-1)
                part = np.argpartition(d2, kth=k_cand - 1, axis=1)[:, :k_cand]
                cand_faces[start:end] = part

    # Evaluate exact barycentric projection across all K candidates and keep closest.
    best_dist = np.full(q_pts.shape[0], np.inf, dtype=np.float64)
    best_fi = np.zeros(q_pts.shape[0], dtype=np.int64)
    best_w0 = np.zeros(q_pts.shape[0], dtype=np.float64)
    best_w1 = np.zeros(q_pts.shape[0], dtype=np.float64)
    best_w2 = np.zeros(q_pts.shape[0], dtype=np.float64)

    for ki in range(k_cand):
        fi = cand_faces[:, ki]
        w0, w1, w2, d2 = _closest_point_on_triangles_barycentric(
            q_pts,
            src_verts[src_faces[fi, 0]],
            src_verts[src_faces[fi, 1]],
            src_verts[src_faces[fi, 2]],
        )
        better = d2 < best_dist
        best_dist = np.where(better, d2, best_dist)
        best_fi = np.where(better, fi, best_fi)
        best_w0 = np.where(better, w0, best_w0)
        best_w1 = np.where(better, w1, best_w1)
        best_w2 = np.where(better, w2, best_w2)

    i0 = src_faces[best_fi, 0]
    i1 = src_faces[best_fi, 1]
    i2 = src_faces[best_fi, 2]
    bw0, bw1, bw2 = best_w0[:, None], best_w1[:, None], best_w2[:, None]

    interp_uv = bw0 * src_uvs[i0] + bw1 * src_uvs[i1] + bw2 * src_uvs[i2]
    interp_t = bw0 * src_tan[i0] + bw1 * src_tan[i1] + bw2 * src_tan[i2]
    interp_b = bw0 * src_bit[i0] + bw1 * src_bit[i1] + bw2 * src_bit[i2]
    interp_t /= np.maximum(np.linalg.norm(interp_t, axis=-1, keepdims=True), 1e-8)
    interp_b /= np.maximum(np.linalg.norm(interp_b, axis=-1, keepdims=True), 1e-8)

    # Tangent-space 2x2 projection matrix from source (T_s, B_s) to destination (T_d, B_d).
    m00 = np.sum(interp_t * q_tan, axis=-1)
    m01 = np.sum(interp_b * q_tan, axis=-1)
    m10 = np.sum(interp_t * q_bit, axis=-1)
    m11 = np.sum(interp_b * q_bit, axis=-1)

    # Orthonormalize columns via polar decomposition (exact for both rotations and reflections).
    col0_n = np.maximum(np.hypot(m00, m10), 1e-8)
    c00 = m00 / col0_n
    c10 = m10 / col0_n
    det_sign = np.where((m00 * m11 - m01 * m10) < 0.0, -1.0, 1.0)
    c01 = -c10 * det_sign
    c11 = c00 * det_sign

    src_u.ravel()[valid_idx] = np.clip(interp_uv[:, 0], 0.0, 1.0).astype(np.float32)
    src_v.ravel()[valid_idx] = np.clip(interp_uv[:, 1], 0.0, 1.0).astype(np.float32)
    j00.ravel()[valid_idx] = c00.astype(np.float32)
    j01.ravel()[valid_idx] = c01.astype(np.float32)
    j10.ravel()[valid_idx] = c10.astype(np.float32)
    j11.ravel()[valid_idx] = c11.astype(np.float32)

    return UVTransferLUT(
        src_uv_space=src_template.uv_space,
        dst_uv_space=dst_template.uv_space,
        resolution=resolution,
        src_u=src_u,
        src_v=src_v,
        valid_mask=valid,
        j00=j00,
        j01=j01,
        j10=j10,
        j11=j11,
    )


def _bilinear_sample_2d(
    src_map: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Vectorized bilinear sampling of a ``(H, W)`` or ``(H, W, C)`` map at ``(u, v)``."""
    arr = np.asarray(src_map, dtype=np.float64)
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[..., None]
    sh, sw, c = arr.shape

    fx = np.clip(u, 0.0, 1.0) * float(sw - 1)
    fy = np.clip(v, 0.0, 1.0) * float(sh - 1)

    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    x1 = np.minimum(x0 + 1, sw - 1)
    y1 = np.minimum(y0 + 1, sh - 1)

    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]

    c00 = arr[y0, x0]
    c10 = arr[y0, x1]
    c01 = arr[y1, x0]
    c11 = arr[y1, x1]

    sampled = (
        c00 * (1.0 - wx) * (1.0 - wy)
        + c10 * wx * (1.0 - wy)
        + c01 * (1.0 - wx) * wy
        + c11 * wx * wy
    )
    if is_2d:
        return np.asarray(sampled[..., 0], dtype=np.float32)
    return np.asarray(sampled.reshape(u.shape[0], u.shape[1], c), dtype=np.float32)


def transfer_scalar_or_color_map(
    src_map: np.ndarray,
    lut: UVTransferLUT,
    *,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Transfer a scalar ``(H, W)`` or color ``(H, W, C)`` UV texture via ``lut``."""
    sampled = _bilinear_sample_2d(src_map, lut.src_u, lut.src_v)
    if sampled.ndim == 2:
        out = np.where(lut.valid_mask, sampled, np.float32(fill_value))
    else:
        out = np.where(lut.valid_mask[..., None], sampled, np.float32(fill_value))
    return np.asarray(out, dtype=np.float32)


def transfer_tangent_normal_map(
    src_normal: np.ndarray,
    lut: UVTransferLUT,
    *,
    apply_tangent_rotation: bool = True,
) -> np.ndarray:
    """Transfer a tangent-space normal map ``(H, W, 3)`` in ``[-1, 1]`` with tangent rotation.

    Applies the exact per-texel 2x2 tangent-frame Jacobian from ``lut`` and
    renormalizes to unit length, preserving 3D surface normal orientation across
    rotated or mirrored UV layouts (``G-FT02``, ``NEG-FT06``).
    """
    sampled = _bilinear_sample_2d(src_normal, lut.src_u, lut.src_v).astype(np.float64)
    nx = sampled[..., 0]
    ny = sampled[..., 1]
    nz = sampled[..., 2]

    if apply_tangent_rotation:
        rx = lut.j00.astype(np.float64) * nx + lut.j01.astype(np.float64) * ny
        ry = lut.j10.astype(np.float64) * nx + lut.j11.astype(np.float64) * ny
    else:
        rx, ry = nx, ny

    rot = np.stack([rx, ry, nz], axis=-1)
    norms = np.linalg.norm(rot, axis=-1, keepdims=True)
    flat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    unit = np.where(norms > 1e-6, rot / np.maximum(norms, 1e-6), flat)
    out = np.where(lut.valid_mask[..., None], unit, flat)
    return np.asarray(out, dtype=np.float32)

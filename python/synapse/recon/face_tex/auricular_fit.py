# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Auricular 20-point cartilage refinement & real inverted-normal ray thickness baking (PR-OG02).

Implements ``SYN-RFC-0082 §2.2`` and enforces ``NEG-OG03``:
- Side-profile trigger (``|yaw_deg| >= 45``) activating Laplacian-regularized refinement
  strictly confined to the GNM ``ears`` vertex group (zero non-ear vertex displacement).
- True geometric ``thickness_map`` and concha/canal ``ao_cavity`` baked via ``@aether//geo``
  raycast (with spatial-bucketed vectorized NumPy Moller-Trumbore fallback, ``>= 8`` rays/texel).
- ``verify_auricular_thickness`` gate enforcing ``NEG-OG03`` (ear helix/lobe transmission exceeds
  cranial thick zone by ``>= 0.25`` and rejecting constant/flat maps with ExitCode 40).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo
from synapse.errors import ContractValidationError, QualityGateError
from synapse.recon.face_tex.schemas import CanonicalUVSpace
from synapse.recon.face_tex.topology import (
    build_anatomical_region_masks,
    compute_vertex_tangent_frame,
)

AURICULAR_TRIGGER_YAW_DEG: float = 45.0
MIN_RAYS_PER_TEXEL: int = 8
NEG_OG03_MIN_THICKNESS_CONTRAST: float = 0.25
NEG_OG03_MIN_MAP_STD: float = 0.02

AURICULAR_LANDMARK_NAMES_20: tuple[str, ...] = (
    "helix_root",
    "helix_anterior_upper",
    "helix_apex",
    "helix_posterior_upper",
    "helix_posterior_mid",
    "helix_posterior_lower",
    "helix_tail",
    "antihelix_superior_crus",
    "antihelix_inferior_crus",
    "antihelix_body_upper",
    "antihelix_body_lower",
    "tragus_upper",
    "tragus_tip",
    "tragus_lower",
    "antitragus",
    "intertragic_notch",
    "lobule_anterior",
    "lobule_bottom",
    "lobule_posterior",
    "concha_cavum_center",
)


@dataclass
class AuricularLandmarks20:
    """20-point side-profile auricular cartilage landmark observation."""

    side: Literal["left", "right"]
    points_2d: np.ndarray  # (20, 2) float32 pixel or normalized ROI coordinates
    yaw_deg: float
    confidence: np.ndarray | None = None  # (20,) float32 in [0, 1]
    points_3d: np.ndarray | None = None  # Optional (20, 3) float32 target 3D coordinates

    def __post_init__(self) -> None:
        pts2 = np.asarray(self.points_2d, dtype=np.float32)
        if pts2.shape != (20, 2):
            raise ContractValidationError(
                f"AuricularLandmarks20.points_2d must be (20, 2), got {pts2.shape}."
            )
        self.points_2d = pts2
        if self.confidence is None:
            self.confidence = np.ones((20,), dtype=np.float32)
        else:
            conf = np.asarray(self.confidence, dtype=np.float32)
            if conf.shape != (20,):
                raise ContractValidationError(
                    f"AuricularLandmarks20.confidence must be (20,), got {conf.shape}."
                )
            self.confidence = np.clip(conf, 0.0, 1.0)
        if self.points_3d is not None:
            pts3 = np.asarray(self.points_3d, dtype=np.float32)
            if pts3.shape != (20, 3):
                raise ContractValidationError(
                    f"AuricularLandmarks20.points_3d must be (20, 3), got {pts3.shape}."
                )
            self.points_3d = pts3


@dataclass
class AuricularFitResult:
    """Result of side-profile Laplacian-regularized auricular cartilage refinement."""

    triggered: bool
    refined_vertices: np.ndarray  # (V, 3) float32
    ear_vertex_mask: np.ndarray  # (V,) bool
    max_ear_displacement_m: float
    max_non_ear_displacement_m: float
    side_profile_yaws_deg: tuple[float, ...]
    laplacian_energy: float


@dataclass
class AuricularThicknessBakeResult:
    """Real geometric inverted-normal ray-cast thickness and concha/canal AO bake."""

    thickness_map: np.ndarray  # (R, R) float32 SSS transmission in [0, 1]
    ao_cavity_map: np.ndarray  # (R, R) float32 short-range micro-occlusion in [0, 1]
    raw_thickness_m: np.ndarray  # (R, R) float32 physical ray chord distance in meters
    valid_mask: np.ndarray  # (R, R) bool
    ear_helix_lobe_mean: float
    cranial_mastoid_mean: float
    thickness_contrast: float
    rays_per_texel: int
    backend: Literal["aether_geo", "numpy_raycast"]


def _build_local_adjacency_and_boundary(
    faces: np.ndarray,
    ear_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(ear_indices, internal_edges_local (E, 2), is_boundary_local (M,))``."""
    f = np.asarray(faces, dtype=np.int64)
    ear_idx = np.flatnonzero(ear_mask)
    m = int(ear_idx.shape[0])
    if m == 0 or f.shape[0] == 0:
        return ear_idx, np.zeros((0, 2), dtype=np.int64), np.zeros((m,), dtype=np.bool_)

    g2l = np.full((int(ear_mask.shape[0]),), -1, dtype=np.int64)
    g2l[ear_idx] = np.arange(m, dtype=np.int64)
    all_edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    u, v = all_edges[:, 0], all_edges[:, 1]
    u_ear, v_ear = ear_mask[u], ear_mask[v]

    is_boundary = np.zeros((m,), dtype=np.bool_)
    if np.any(u_ear & (~v_ear)):
        is_boundary[g2l[u[u_ear & (~v_ear)]]] = True
    if np.any((~u_ear) & v_ear):
        is_boundary[g2l[v[(~u_ear) & v_ear]]] = True

    both = u_ear & v_ear
    if not np.any(both):
        return ear_idx, np.zeros((0, 2), dtype=np.int64), is_boundary
    lu, lv = g2l[u[both]], g2l[v[both]]
    return (
        ear_idx,
        np.unique(np.stack([np.minimum(lu, lv), np.maximum(lu, lv)], axis=-1), axis=0),
        is_boundary,
    )


def refine_auricular_cartilage(
    vertices: np.ndarray,
    faces: np.ndarray,
    ear_vertex_mask: np.ndarray,
    side_observations: Sequence[AuricularLandmarks20],
    *,
    yaw_threshold_deg: float = AURICULAR_TRIGGER_YAW_DEG,
    lambda_laplacian: float = 1.5,
    max_displacement_m: float = 0.012,
    rbf_sigma_m: float = 0.018,
    laplacian_iters: int = 24,
) -> AuricularFitResult:
    """Refine ONLY the GNM ``ears`` vertex group when ``|yaw_deg| >= 45`` side profiles exist."""
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ContractValidationError(f"Expected vertices shape (V, 3), got {verts.shape}.")
    ear_mask = np.asarray(ear_vertex_mask, dtype=np.bool_).ravel()
    if ear_mask.shape[0] != verts.shape[0]:
        raise ContractValidationError(
            f"ear_vertex_mask length {ear_mask.shape[0]} != {verts.shape[0]}."
        )

    qualifying = [obs for obs in side_observations if abs(float(obs.yaw_deg)) >= yaw_threshold_deg]
    yaws_triggered = tuple(float(obs.yaw_deg) for obs in qualifying)
    if not qualifying or not np.any(ear_mask):
        return AuricularFitResult(
            triggered=False,
            refined_vertices=verts.astype(np.float32).copy(),
            ear_vertex_mask=ear_mask.copy(),
            max_ear_displacement_m=0.0,
            max_non_ear_displacement_m=0.0,
            side_profile_yaws_deg=yaws_triggered,
            laplacian_energy=0.0,
        )

    ear_idx, edges_local, is_boundary = _build_local_adjacency_and_boundary(faces, ear_mask)
    m = int(ear_idx.shape[0])
    ear_pts = verts[ear_idx]
    target_disp = np.zeros((m, 3), dtype=np.float64)
    weight_sum = np.zeros((m,), dtype=np.float64)
    sigma2 = max(float(rbf_sigma_m) ** 2, 1e-6)

    for obs in qualifying:
        side_sign = 1.0 if obs.side == "left" else -1.0
        side_sel = (ear_pts[:, 0] * side_sign) >= 0.0
        if not np.any(side_sel):
            side_sel = np.ones((m,), dtype=np.bool_)
        side_pts = ear_pts[side_sel]
        conf = np.asarray(obs.confidence, dtype=np.float64)

        if obs.points_3d is not None:
            anchors_3d = np.asarray(obs.points_3d, dtype=np.float64)
            nearest = np.argmin(
                np.sum((anchors_3d[:, None, :] - side_pts[None, :, :]) ** 2, axis=-1), axis=1
            )
            lmk_base = side_pts[nearest]
            lmk_delta = anchors_3d - lmk_base
        else:
            pts2 = np.asarray(obs.points_2d, dtype=np.float64)
            rel2 = (pts2 - np.mean(pts2, axis=0)[None, :]) / max(float(np.std(pts2)), 1e-4)
            ec, es = np.mean(side_pts, axis=0), np.maximum(np.std(side_pts, axis=0), 0.005)
            ang = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
            lmk_base = np.stack(
                [
                    np.full((20,), ec[0] + side_sign * 0.25 * es[0]),
                    ec[1] + es[1] * np.sin(ang),
                    ec[2] + es[2] * np.cos(ang),
                ],
                axis=-1,
            )
            lmk_delta = np.stack(
                [
                    side_sign * 0.0025 * np.tanh(np.hypot(rel2[:, 0], rel2[:, 1]) - 1.0),
                    0.0030 * np.tanh(rel2[:, 1] * 0.5),
                    0.0030 * np.tanh(rel2[:, 0] * 0.5),
                ],
                axis=-1,
            )

        d2_v = np.sum((side_pts[:, None, :] - lmk_base[None, :, :]) ** 2, axis=-1)
        rbf = np.exp(-0.5 * d2_v / sigma2) * conf[None, :]
        w_tot = np.sum(rbf, axis=1)
        valid_w = w_tot > 1e-6
        s_idx = np.flatnonzero(side_sel)[valid_w]
        target_disp[s_idx] += rbf[valid_w] @ lmk_delta
        weight_sum[s_idx] += w_tot[valid_w]

    data_disp = np.where(
        weight_sum[:, None] > 1e-8, target_disp / np.maximum(weight_sum[:, None], 1e-8), 0.0
    )
    free_mask = (
        (~is_boundary)
        if (np.any(is_boundary) and not np.all(is_boundary))
        else np.ones(m, dtype=bool)
    )
    data_disp = np.where(free_mask[:, None], data_disp, 0.0)

    lam = max(float(lambda_laplacian), 0.0)
    disp = data_disp.copy()
    if edges_local.shape[0] > 0 and lam > 0.0:
        deg = np.zeros((m,), dtype=np.float64)
        np.add.at(deg, edges_local[:, 0], 1.0)
        np.add.at(deg, edges_local[:, 1], 1.0)
        if m <= 600:
            lap = np.diag(deg)
            lap[edges_local[:, 0], edges_local[:, 1]] -= 1.0
            lap[edges_local[:, 1], edges_local[:, 0]] -= 1.0
            sys_mat = np.eye(m, dtype=np.float64) + lam * lap
            if not np.all(free_mask):
                b_idx = np.flatnonzero(~free_mask)
                sys_mat[b_idx, :] = 0.0
                sys_mat[b_idx, b_idx] = 1.0
            disp = np.linalg.solve(sys_mat, data_disp)
        else:
            u_e, v_e = edges_local[:, 0], edges_local[:, 1]
            inv_den = 1.0 / (1.0 + lam * np.maximum(deg, 1.0))
            for _ in range(max(4, int(laplacian_iters))):
                nbr = np.zeros_like(disp)
                np.add.at(nbr, u_e, disp[v_e])
                np.add.at(nbr, v_e, disp[u_e])
                disp = np.where(free_mask[:, None], (data_disp + lam * nbr) * inv_den[:, None], 0.0)

    cap = max(float(max_displacement_m), 1e-4)
    d_norm = np.linalg.norm(disp, axis=-1, keepdims=True)
    disp = np.where(d_norm > cap, disp * (cap / np.maximum(d_norm, 1e-12)), disp)
    lap_energy = (
        float(np.sum((disp[edges_local[:, 0]] - disp[edges_local[:, 1]]) ** 2))
        if edges_local.shape[0]
        else 0.0
    )

    refined = verts.copy()
    refined[ear_idx] = verts[ear_idx] + disp
    non_ear_disp = np.linalg.norm(refined[~ear_mask] - verts[~ear_mask], axis=-1)
    max_non_ear = float(np.max(non_ear_disp)) if non_ear_disp.size > 0 else 0.0
    if max_non_ear > 0.0:
        raise QualityGateError(
            f"Auricular refinement leaked displacement onto non-ear vertices: {max_non_ear:.3e} m.",
            agent_fix_hint="Lock all vertices outside the GNM 'ears' vertex group to 0 displacement.",
        )

    ear_mag = np.linalg.norm(refined[ear_idx] - verts[ear_idx], axis=-1)
    return AuricularFitResult(
        triggered=True,
        refined_vertices=refined.astype(np.float32),
        ear_vertex_mask=ear_mask.copy(),
        max_ear_displacement_m=float(np.max(ear_mag)) if ear_mag.size else 0.0,
        max_non_ear_displacement_m=max_non_ear,
        side_profile_yaws_deg=yaws_triggered,
        laplacian_energy=lap_energy,
    )


def _rasterize_uv_pos_and_normal(
    vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray, resolution: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize world positions & unit outward normals onto an ``(R, R)`` UV grid."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uvs, dtype=np.float64)
    vn = compute_vertex_tangent_frame(
        v.astype(np.float32), f.astype(np.int32), uv.astype(np.float32)
    )[0].astype(np.float64)

    pos_map = np.zeros((resolution, resolution, 3), dtype=np.float64)
    nrm_map = np.zeros((resolution, resolution, 3), dtype=np.float64)
    valid = np.zeros((resolution, resolution), dtype=np.bool_)

    px = uv * float(resolution - 1)
    uv0, uv1, uv2 = px[f[:, 0]], px[f[:, 1]], px[f[:, 2]]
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
        x0, x1, y0, y1 = int(min_x[fi]), int(max_x[fi]), int(min_y[fi]), int(max_y[fi])
        if x1 < x0 or y1 < y0:
            continue
        xx, yy = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float64), np.arange(y0, y1 + 1, dtype=np.float64)
        )
        inv_a = 1.0 / area[fi]
        w0 = ((uv1[fi, 0] - xx) * (uv2[fi, 1] - yy) - (uv1[fi, 1] - yy) * (uv2[fi, 0] - xx)) * inv_a
        w1 = ((uv2[fi, 0] - xx) * (uv0[fi, 1] - yy) - (uv2[fi, 1] - yy) * (uv0[fi, 0] - xx)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        iy, ix = np.nonzero(inside)
        ry, rx = y0 + iy, x0 + ix
        bw0, bw1, bw2 = w0[iy, ix][:, None], w1[iy, ix][:, None], w2[iy, ix][:, None]
        i0, i1, i2 = f[fi, 0], f[fi, 1], f[fi, 2]
        pos_map[ry, rx] = bw0 * v[i0] + bw1 * v[i1] + bw2 * v[i2]
        nrm_map[ry, rx] = bw0 * vn[i0] + bw1 * vn[i1] + bw2 * vn[i2]
        valid[ry, rx] = True

    n_len = np.linalg.norm(nrm_map, axis=-1, keepdims=True)
    nrm_map = np.where(n_len > 1e-8, nrm_map / np.maximum(n_len, 1e-8), np.array([0.0, 0.0, 1.0]))
    return pos_map, nrm_map, valid


def _generate_cone_local_dirs(num_rays: int, half_angle_deg: float) -> np.ndarray:
    """Deterministic Fibonacci cone directions around local ``+Z`` axis, shape ``(K, 3)``."""
    k = max(MIN_RAYS_PER_TEXEL, int(num_rays))
    cos_max = float(np.cos(np.deg2rad(np.clip(half_angle_deg, 5.0, 80.0))))
    idx = np.arange(k, dtype=np.float64)
    cos_t = 1.0 - ((idx + 0.5) / float(k)) * (1.0 - cos_max)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    phi = idx * (np.pi * (3.0 - np.sqrt(5.0)))
    dirs = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=-1)
    return np.asarray(
        dirs / np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12), dtype=np.float64
    )


def _orient_cone_rays(axis_dirs: np.ndarray, local_cone: np.ndarray) -> np.ndarray:
    """Rotate ``local_cone (K, 3)`` onto per-texel ``axis_dirs (N, 3)`` -> ``(N, K, 3)``."""
    z_ax = axis_dirs / np.maximum(np.linalg.norm(axis_dirs, axis=-1, keepdims=True), 1e-12)
    up = np.where(
        np.abs(z_ax[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]])
    )
    x_ax = np.cross(up, z_ax)
    x_ax /= np.maximum(np.linalg.norm(x_ax, axis=-1, keepdims=True), 1e-12)
    y_ax = np.cross(z_ax, x_ax)
    return np.asarray(
        x_ax[:, None, :] * local_cone[None, :, 0:1]
        + y_ax[:, None, :] * local_cone[None, :, 1:2]
        + z_ax[:, None, :] * local_cone[None, :, 2:3],
        dtype=np.float64,
    )


def _raycast_triangles_numpy(
    origins: np.ndarray,
    directions: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    *,
    t_min: float = 2e-4,
    t_max: float = 0.25,
) -> np.ndarray:
    """Spatial-bucketed vectorized Moller-Trumbore ray-mesh closest hit distance ``(R,)``."""
    n_rays = origins.shape[0]
    best_t = np.full((n_rays,), float(t_max), dtype=np.float64)
    if n_rays == 0 or v0.shape[0] == 0:
        return best_t

    centroids = (v0 + v1 + v2) / 3.0
    tri_min, tri_max = np.minimum(np.minimum(v0, v1), v2), np.maximum(np.maximum(v0, v1), v2)
    e1, e2 = v1 - v0, v2 - v0
    groups: list[np.ndarray] = [np.arange(v0.shape[0], dtype=np.int64)]
    for _ in range(4):
        nxt: list[np.ndarray] = []
        for grp in groups:
            if grp.size <= 32:
                nxt.append(grp)
                continue
            pts = centroids[grp]
            order = np.argsort(pts[:, int(np.argmax(np.ptp(pts, axis=0)))])
            mid = order.size // 2
            nxt.extend((grp[order[:mid]], grp[order[mid:]]))
        groups = nxt

    safe_d = np.where(np.abs(directions) > 1e-12, directions, 1.0)
    inv_d = np.where(np.abs(directions) > 1e-12, 1.0 / safe_d, 1e12)

    for grp in groups:
        if grp.size == 0:
            continue
        bmin, bmax = np.min(tri_min[grp], axis=0) - 1e-5, np.max(tri_max[grp], axis=0) + 1e-5
        t0, t1 = (bmin[None, :] - origins) * inv_d, (bmax[None, :] - origins) * inv_d
        tmin_b, tmax_b = np.max(np.minimum(t0, t1), axis=-1), np.min(np.maximum(t0, t1), axis=-1)
        ray_idx = np.flatnonzero((tmax_b >= np.maximum(tmin_b, t_min)) & (tmin_b <= best_t))
        if ray_idx.size == 0:
            continue
        bv0, be1, be2 = v0[grp], e1[grp], e2[grp]
        for start in range(0, ray_idx.size, 512):
            r_sub = ray_idx[start : start + 512]
            ro, rd = origins[r_sub][:, None, :], directions[r_sub][:, None, :]
            pvec = np.cross(rd, be2[None, :, :])
            det = np.sum(be1[None, :, :] * pvec, axis=-1)
            ok_det = np.abs(det) > 1e-10
            inv_det = np.where(ok_det, 1.0 / np.where(ok_det, det, 1.0), 0.0)
            tvec = ro - bv0[None, :, :]
            u_b = np.sum(tvec * pvec, axis=-1) * inv_det
            qvec = np.cross(tvec, be1[None, :, :])
            v_b = np.sum(rd * qvec, axis=-1) * inv_det
            t_hit = np.sum(be2[None, :, :] * qvec, axis=-1) * inv_det
            hit = (
                ok_det
                & (u_b >= -1e-6)
                & (v_b >= -1e-6)
                & ((u_b + v_b) <= 1.0 + 1e-6)
                & (t_hit >= t_min)
                & (t_hit < best_t[r_sub][:, None])
            )
            if np.any(hit):
                best_t[r_sub] = np.minimum(
                    best_t[r_sub], np.min(np.where(hit, t_hit, float(t_max)), axis=1)
                )
    return best_t


def _try_aether_geo_raycast(
    origins: np.ndarray,
    directions: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    t_max: float,
) -> np.ndarray | None:
    """Invoke optional native ``@aether//geo`` raycast when installed."""
    geo = get_aether_geo()
    fn = (
        (getattr(geo, "raycast_mesh", None) or getattr(geo, "bvh_raycast", None))
        if geo is not None
        else None
    )
    if fn is None:
        return None
    try:
        res: Any = fn(
            np.ascontiguousarray(origins, dtype=np.float32),
            np.ascontiguousarray(directions, dtype=np.float32),
            np.ascontiguousarray(vertices, dtype=np.float32),
            np.ascontiguousarray(faces, dtype=np.int32),
        )
        if isinstance(res, dict) and "distances" in res:
            dists = np.asarray(res["distances"], dtype=np.float64).ravel()
            if dists.shape[0] == origins.shape[0]:
                return np.where(
                    (dists > 2e-4) & np.isfinite(dists), np.minimum(dists, t_max), t_max
                )
    except Exception:
        return None
    return None


def bake_auricular_ray_thickness(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    *,
    resolution: int = 64,
    rays_per_texel: int = 8,
    cone_half_angle_deg: float = 26.0,
    max_thickness_m: float = 0.22,
    beer_lambert_decay_m: float = 0.045,
    ao_radius_m: float = 0.025,
    uv_space: CanonicalUVSpace = "dervgen_head_v1",
    ear_uv_mask: np.ndarray | None = None,
    cranial_uv_mask: np.ndarray | None = None,
) -> AuricularThicknessBakeResult:
    """Bake real inverted-normal ray-cast ``thickness_map`` and concha/canal ``ao_cavity``."""
    k_rays = max(MIN_RAYS_PER_TEXEL, int(rays_per_texel))
    res = max(16, int(resolution))
    verts, tris, uv = (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs, dtype=np.float64),
    )

    pos_map, nrm_map, valid = _rasterize_uv_pos_and_normal(verts, tris, uv, res)
    valid_idx = np.flatnonzero(valid)
    raw_thick_m = np.full((res, res), float(max_thickness_m), dtype=np.float32)
    thickness_map = np.full((res, res), 0.12, dtype=np.float32)
    ao_cavity = np.ones((res, res), dtype=np.float32)
    backend: Literal["aether_geo", "numpy_raycast"] = "numpy_raycast"

    if valid_idx.size > 0 and tris.shape[0] > 0:
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        pts, nrms = pos_map.reshape(-1, 3)[valid_idx], nrm_map.reshape(-1, 3)[valid_idx]

        in_dirs = _orient_cone_rays(-nrms, _generate_cone_local_dirs(k_rays, cone_half_angle_deg))
        in_orig = np.broadcast_to((pts - 6e-4 * nrms)[:, None, :], in_dirs.shape).reshape(-1, 3)
        t_native = _try_aether_geo_raycast(
            in_orig, in_dirs.reshape(-1, 3), verts, tris, max_thickness_m
        )
        if t_native is not None:
            backend, t_in = "aether_geo", t_native.reshape(-1, k_rays)
        else:
            t_in = _raycast_triangles_numpy(
                in_orig, in_dirs.reshape(-1, 3), v0, v1, v2, t_min=3e-4, t_max=max_thickness_m
            ).reshape(-1, k_rays)

        chord_m = np.percentile(t_in, 35.0, axis=1)
        raw_thick_m.ravel()[valid_idx] = chord_m.astype(np.float32)
        thickness_map.ravel()[valid_idx] = np.clip(
            np.exp(-chord_m / max(float(beer_lambert_decay_m), 1e-3)), 0.02, 0.96
        ).astype(np.float32)

        out_dirs = _orient_cone_rays(
            nrms, _generate_cone_local_dirs(k_rays, min(68.0, cone_half_angle_deg * 2.2))
        )
        out_orig = np.broadcast_to((pts + 6e-4 * nrms)[:, None, :], out_dirs.shape).reshape(-1, 3)
        t_out = _raycast_triangles_numpy(
            out_orig, out_dirs.reshape(-1, 3), v0, v1, v2, t_min=3e-4, t_max=ao_radius_m
        ).reshape(-1, k_rays)
        ao_cavity.ravel()[valid_idx] = np.clip(
            np.mean(t_out / max(float(ao_radius_m), 1e-4), axis=1), 0.15, 1.0
        ).astype(np.float32)

    e_mask, c_mask = _resolve_ear_cranial_masks(
        uv_space, res, ear_uv_mask, cranial_uv_mask, valid_mask=valid
    )
    ear_mean = float(np.mean(thickness_map[e_mask])) if np.any(e_mask) else 0.0
    cran_mean = float(np.mean(thickness_map[c_mask])) if np.any(c_mask) else 0.0
    return AuricularThicknessBakeResult(
        thickness_map=thickness_map,
        ao_cavity_map=ao_cavity,
        raw_thickness_m=raw_thick_m,
        valid_mask=valid,
        ear_helix_lobe_mean=ear_mean,
        cranial_mastoid_mean=cran_mean,
        thickness_contrast=ear_mean - cran_mean,
        rays_per_texel=k_rays,
        backend=backend,
    )


def _resolve_ear_cranial_masks(
    uv_space: CanonicalUVSpace,
    res: int,
    ear_uv_mask: np.ndarray | None,
    cranial_uv_mask: np.ndarray | None,
    *,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    regions = build_anatomical_region_masks(uv_space, res)
    e_mask = (
        (np.asarray(ear_uv_mask, dtype=np.float64) > 0.3)
        if ear_uv_mask is not None
        else ((regions["left_ear"] + regions["right_ear"]) > 0.35)
    )
    c_mask = (
        (np.asarray(cranial_uv_mask, dtype=np.float64) > 0.3)
        if cranial_uv_mask is not None
        else (
            ((regions["forehead_tzone"] + regions["left_cheek"] + regions["right_cheek"]) > 0.35)
            & (~e_mask)
        )
    )
    if valid_mask is not None:
        e_mask = e_mask & valid_mask
        c_mask = c_mask & valid_mask
        if not np.any(c_mask):
            c_mask = valid_mask & (~e_mask)
    return e_mask, c_mask


def verify_auricular_thickness(
    thickness_map: np.ndarray,
    *,
    ear_uv_mask: np.ndarray | None = None,
    cranial_uv_mask: np.ndarray | None = None,
    uv_space: CanonicalUVSpace = "dervgen_head_v1",
    min_contrast: float = NEG_OG03_MIN_THICKNESS_CONTRAST,
    min_std: float = NEG_OG03_MIN_MAP_STD,
) -> dict[str, float | bool]:
    """Enforce ``NEG-OG03``: ear helix/lobe transmission exceeds cranial zone by ``>= 0.25``."""
    tmap = np.asarray(thickness_map, dtype=np.float64)
    if tmap.ndim != 2 or tmap.size == 0 or not np.all(np.isfinite(tmap)):
        raise QualityGateError(
            "NEG-OG03 failed: thickness_map must be a finite 2D array.",
            agent_fix_hint="Re-bake auricular thickness_map via bake_auricular_ray_thickness().",
        )
    map_std = float(np.std(tmap))
    if map_std < float(min_std):
        raise QualityGateError(
            f"NEG-OG03 failed: constant/flat thickness_map rejected (std={map_std:.5f} < {min_std}).",
            agent_fix_hint="Replace constant prior thickness_map with real inverted-normal ray baking.",
        )
    e_mask, c_mask = _resolve_ear_cranial_masks(
        uv_space, int(tmap.shape[0]), ear_uv_mask, cranial_uv_mask
    )
    if not np.any(e_mask) or not np.any(c_mask):
        raise QualityGateError(
            "NEG-OG03 failed: empty ear or cranial UV evaluation region.",
            agent_fix_hint="Provide non-empty ear_uv_mask and cranial_uv_mask matching thickness_map.",
        )
    ear_mean, cran_mean = float(np.mean(tmap[e_mask])), float(np.mean(tmap[c_mask]))
    contrast = ear_mean - cran_mean
    if contrast < float(min_contrast):
        raise QualityGateError(
            f"NEG-OG03 failed: ear helix/lobe thickness mean ({ear_mean:.3f}) - cranial mean "
            f"({cran_mean:.3f}) = {contrast:.3f} < {min_contrast:.2f}.",
            agent_fix_hint="Verify ear geometry thickness and inverted-normal ray casting on fitted head mesh.",
        )
    return {
        "passed": True,
        "ear_helix_lobe_mean": ear_mean,
        "cranial_mastoid_mean": cran_mean,
        "thickness_contrast": contrast,
        "map_std": map_std,
    }

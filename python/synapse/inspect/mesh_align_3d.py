"""Canonical 3D mesh registration (Coarse Octahedral + Multi-Start SE(3)/Sim(3) ICP).

Implements ``SYN-RFC-0071 §7.1`` Step 0 alignment so reconstructed 3D meshes with
arbitrary translation, orientation, and scale can be evaluated fairly against
Ground-Truth meshes under **both** metric rigid ``SE(3)`` and scale-invariant
``Sim(3)`` alignment.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from synapse.errors import ContractValidationError
from synapse.metrics.roundtrip import _nearest_neighbor_distances, sample_mesh_surface


def _generate_octahedral_rotations() -> tuple[np.ndarray, ...]:
    """Return all 24 proper 3x3 rotation matrices of the chiral octahedral group."""
    rots: list[np.ndarray] = []
    eye = np.eye(3, dtype=np.float64)
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            mat = np.zeros((3, 3), dtype=np.float64)
            for col, (row, sgn) in enumerate(zip(perm, signs, strict=True)):
                mat[:, col] = sgn * eye[:, row]
            if float(np.linalg.det(mat)) > 0.5:
                rots.append(mat)
    return tuple(rots)


_OCTAHEDRAL_ROTATIONS: tuple[np.ndarray, ...] = _generate_octahedral_rotations()


def _umeyama_transform(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    with_scale: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama alignment solving ``dst ≈ s * (src @ R.T) + t``."""
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    x = src - mu_s
    y = dst - mu_d
    n = max(len(src), 1)
    cov = (y.T @ x) / float(n)
    u, singular_vals, vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if float(np.linalg.det(u) * np.linalg.det(vt)) < 0.0:
        d[2] = -1.0
    rot = u @ np.diag(d) @ vt

    if with_scale:
        var_x = float(np.sum(x * x) / float(n))
        scale = float(np.sum(singular_vals * d) / max(var_x, 1e-12))
        scale = float(np.clip(scale, 0.05, 20.0))
    else:
        scale = 1.0

    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def _nearest_indices_fast(src: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find nearest-neighbor indices and distances from *src* to *tgt*."""
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(tgt)
        dists, idx = tree.query(src, k=1)
        return np.asarray(idx, dtype=np.int64), np.asarray(dists, dtype=np.float64)
    except ImportError:
        pass

    chunk = 1024
    out_idx = np.empty(len(src), dtype=np.int64)
    out_dist = np.empty(len(src), dtype=np.float64)
    for i in range(0, len(src), chunk):
        end = min(i + chunk, len(src))
        diff = src[i:end, np.newaxis, :] - tgt[np.newaxis, :, :]
        sq = np.sum(diff * diff, axis=-1)
        j = np.argmin(sq, axis=1)
        out_idx[i:end] = j
        out_dist[i:end] = np.sqrt(sq[np.arange(end - i), j])
    return out_idx, out_dist


def _run_trimmed_icp(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    init_scale: float,
    init_rot: np.ndarray,
    init_trans: np.ndarray,
    with_scale: bool,
    max_iters: int = 35,
    trim_ratio: float = 0.90,
    tol: float = 1e-5,
) -> tuple[float, np.ndarray, np.ndarray, float, bool]:
    """Run trimmed Umeyama ICP from an initial pose estimate."""
    scale = float(init_scale)
    rot = init_rot.astype(np.float64).copy()
    trans = init_trans.astype(np.float64).copy()
    prev_err = float("inf")
    converged = False

    n_keep_a = max(math.floor(len(src_pts) * trim_ratio), min(len(src_pts), 16))
    n_keep_b = max(math.floor(len(dst_pts) * trim_ratio), min(len(dst_pts), 16))
    min_scale = max(float(init_scale) * 0.65, 1e-6)
    max_scale = float(init_scale) * 1.55

    for _ in range(max_iters):
        cur = scale * (src_pts @ rot.T) + trans
        idx_a, dists_a = _nearest_indices_fast(cur, dst_pts)
        idx_b, dists_b = _nearest_indices_fast(dst_pts, cur)
        order_a = np.argsort(dists_a)[:n_keep_a]
        order_b = np.argsort(dists_b)[:n_keep_b]
        err = 0.5 * (float(np.mean(dists_a[order_a])) + float(np.mean(dists_b[order_b])))

        pair_src = np.vstack([cur[order_a], cur[idx_b[order_b]]])
        pair_dst = np.vstack([dst_pts[idx_a[order_a]], dst_pts[order_b]])
        s_step, r_step, t_step = _umeyama_transform(
            pair_src,
            pair_dst,
            with_scale=with_scale,
        )
        if with_scale:
            s_step = float(np.clip(s_step, 0.75, 1.35))
            new_scale = float(np.clip(scale * s_step, min_scale, max_scale))
            eff_step = new_scale / max(scale, 1e-12)
            # Re-center translation after scale clamping so centroids stay locked
            c_src = np.mean(pair_src, axis=0)
            c_dst = np.mean(pair_dst, axis=0)
            t_step = c_dst - eff_step * (r_step @ c_src)
            scale = new_scale
            s_step = eff_step
        else:
            scale = scale * s_step
        rot = r_step @ rot
        trans = s_step * (r_step @ trans) + t_step

        if abs(prev_err - err) < tol:
            converged = True
            prev_err = err
            break
        prev_err = err

    cur_final = scale * (src_pts @ rot.T) + trans
    d_ab = float(np.mean(_nearest_neighbor_distances(cur_final, dst_pts)))
    d_ba = float(np.mean(_nearest_neighbor_distances(dst_pts, cur_final)))
    bi_err = 0.5 * (d_ab + d_ba)
    return scale, rot, trans, bi_err, converged


def _closest_points_on_triangles(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(closest_pts, dists)`` from ``pts (..., 3)`` to triangles ``(a, b, c)``."""
    ab = b - a
    ac = c - a
    ap = pts - a
    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = pts - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = pts - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom = np.where(np.abs(va + vb + vc) > 1e-15, va + vb + vc, 1.0)
    v_bary = vb / denom
    w_bary = vc / denom
    closest = a + ab * v_bary[..., np.newaxis] + ac * w_bary[..., np.newaxis]

    edge_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    t_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-15, (d4 - d3) + (d5 - d6), 1.0)
    closest = np.where(edge_bc[..., np.newaxis], b + (c - b) * t_bc[..., np.newaxis], closest)

    edge_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = d2 / np.where(np.abs(d2 - d6) > 1e-15, d2 - d6, 1.0)
    closest = np.where(edge_ac[..., np.newaxis], a + ac * t_ac[..., np.newaxis], closest)

    edge_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = d1 / np.where(np.abs(d1 - d3) > 1e-15, d1 - d3, 1.0)
    closest = np.where(edge_ab[..., np.newaxis], a + ab * t_ab[..., np.newaxis], closest)

    vert_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(vert_c[..., np.newaxis], c, closest)
    vert_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(vert_b[..., np.newaxis], b, closest)
    vert_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(vert_a[..., np.newaxis], a, closest)

    dists: np.ndarray = np.linalg.norm(pts - closest, axis=-1)
    return closest, dists


def _refine_icp_point_to_surface(
    src_pts: np.ndarray,
    gt_verts: np.ndarray,
    gt_faces: np.ndarray,
    *,
    init_scale: float,
    init_rot: np.ndarray,
    init_trans: np.ndarray,
    with_scale: bool,
    max_iters: int = 20,
    trim_ratio: float = 0.92,
    tol: float = 1e-6,
) -> tuple[float, np.ndarray, np.ndarray, float, bool]:
    """Exact point-to-triangle ICP polishing to remove point-cloud sampling jitter."""
    scale = float(init_scale)
    rot = init_rot.astype(np.float64).copy()
    trans = init_trans.astype(np.float64).copy()
    v0 = gt_verts[gt_faces[:, 0]]
    v1 = gt_verts[gt_faces[:, 1]]
    v2 = gt_verts[gt_faces[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    k = min(16, len(gt_faces))

    tree = None
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(centroids)
    except ImportError:
        tree = None

    prev_err = float("inf")
    converged = False
    n_keep = max(math.floor(len(src_pts) * trim_ratio), min(len(src_pts), 16))
    ar = np.arange(len(src_pts))

    for _ in range(max_iters):
        cur = scale * (src_pts @ rot.T) + trans
        if tree is not None:
            _, cand_idx = tree.query(cur, k=k)
            if k == 1:
                cand_idx = cand_idx[:, np.newaxis]
        else:
            cand_idx = np.empty((len(cur), k), dtype=np.int64)
            for i in range(0, len(cur), 512):
                end = min(i + 512, len(cur))
                sq = np.sum((cur[i:end, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=-1)
                cand_idx[i:end] = np.argpartition(sq, kth=k - 1, axis=1)[:, :k]

        a_c, b_c, c_c = v0[cand_idx], v1[cand_idx], v2[cand_idx]
        cur_exp = np.broadcast_to(cur[:, np.newaxis, :], a_c.shape)
        closest_all, dists_all = _closest_points_on_triangles(cur_exp, a_c, b_c, c_c)
        best_j = np.argmin(dists_all, axis=1)
        target_pts = closest_all[ar, best_j]
        dists = dists_all[ar, best_j]

        order = np.argsort(dists)[:n_keep]
        err = float(np.mean(dists[order]))
        s_step, r_step, t_step = _umeyama_transform(
            cur[order], target_pts[order], with_scale=with_scale
        )
        scale = scale * s_step
        rot = r_step @ rot
        trans = s_step * (r_step @ trans) + t_step
        if abs(prev_err - err) < tol:
            converged = True
            prev_err = err
            break
        prev_err = err

    return scale, rot, trans, prev_err, converged


def _compose_mat4(scale: float, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = float(scale) * rot
    mat[:3, 3] = trans
    return mat


def _rotation_angle_deg(rot: np.ndarray) -> float:
    tr = float(np.trace(rot))
    cos_theta = float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_theta)))


@dataclass(frozen=True)
class MeshAlignmentResult:
    """Result of dual-track ``SE(3)`` rigid and ``Sim(3)`` similarity registration."""

    se3_matrix: np.ndarray
    sim3_matrix: np.ndarray
    estimated_scale: float
    metric_scale_abs_err: float
    rotation_angle_deg: float
    aligned_verts_se3: np.ndarray
    aligned_verts_sim3: np.ndarray
    se3_chamfer_m: float
    sim3_chamfer_m: float
    converged: bool
    alignment_warning: str | None = None


def align_mesh_to_gt(
    pred_verts: np.ndarray,
    pred_faces: np.ndarray,
    gt_verts: np.ndarray,
    gt_faces: np.ndarray,
    *,
    n_samples: int = 2048,
    coarse_samples: int = 512,
    top_k_starts: int = 8,
    max_icp_iters: int = 35,
    trim_ratio: float = 0.90,
    seed: int = 42,
) -> MeshAlignmentResult:
    """Align *pred* mesh onto *gt* mesh via coarse 24-axis octahedral + multi-start ICP.

    Returns both ``SE(3)`` (metric rigid) and ``Sim(3)`` (scale-invariant) transforms
    so downstream evaluation reports true metric scale drift alongside pure shape fidelity.
    """
    pv = np.asarray(pred_verts, dtype=np.float64)
    pf = np.asarray(pred_faces, dtype=np.int64)
    gv = np.asarray(gt_verts, dtype=np.float64)
    gf = np.asarray(gt_faces, dtype=np.int64)
    if len(pv) == 0 or len(pf) == 0 or len(gv) == 0 or len(gf) == 0:
        raise ContractValidationError(
            "Cannot align empty predicted or ground-truth mesh.",
            agent_fix_hint="Verify both meshes have non-empty vertex and face arrays.",
        )
    if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(gv))):
        raise ContractValidationError(
            "Mesh contains NaN or Inf coordinates during 3D registration.",
            agent_fix_hint="Sanitize non-finite mesh vertices before alignment.",
        )

    p_pts = sample_mesh_surface(pv, pf, num_samples=n_samples, seed=seed)
    g_pts = sample_mesh_surface(gv, gf, num_samples=n_samples, seed=seed + 1)

    p_mu = np.mean(p_pts, axis=0)
    g_mu = np.mean(g_pts, axis=0)
    p_c = p_pts - p_mu
    g_c = g_pts - g_mu

    p_rms = max(float(np.sqrt(np.mean(np.sum(p_c * p_c, axis=1)))), 1e-8)
    g_rms = max(float(np.sqrt(np.mean(np.sum(g_c * g_c, axis=1)))), 1e-8)
    init_scale = g_rms / p_rms

    # Build candidate initial rotations: 24 octahedral + 8 intermediate Y-yaw (45-deg steps)
    # + PCA principal-axis alignments (4 proper sign flips)
    cand_rots: list[np.ndarray] = list(_OCTAHEDRAL_ROTATIONS)
    for deg in (45.0, 135.0, 225.0, 315.0):
        rad = math.radians(deg)
        c_a, s_a = math.cos(rad), math.sin(rad)
        cand_rots.append(
            np.array([[c_a, 0.0, s_a], [0.0, 1.0, 0.0], [-s_a, 0.0, c_a]], dtype=np.float64)
        )
    _, _, vt_p = np.linalg.svd(p_c, full_matrices=False)
    _, _, vt_g = np.linalg.svd(g_c, full_matrices=False)
    u_p = vt_p.T
    u_g = vt_g.T
    if float(np.linalg.det(u_p)) < 0.0:
        u_p[:, 2] *= -1.0
    if float(np.linalg.det(u_g)) < 0.0:
        u_g[:, 2] *= -1.0
    for sx, sy in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
        sz = sx * sy
        cand_rots.append(u_g @ np.diag([sx, sy, sz]) @ u_p.T)

    # Coarse ranking on subsampled normalized clouds
    sub_n = min(coarse_samples, len(p_c), len(g_c))
    p_sub = (p_c[:sub_n]) * init_scale
    g_sub = g_c[:sub_n]

    scored: list[tuple[float, np.ndarray]] = []
    for rot in cand_rots:
        rot_p = p_sub @ rot.T
        d_ab = float(np.mean(_nearest_neighbor_distances(rot_p, g_sub)))
        d_ba = float(np.mean(_nearest_neighbor_distances(g_sub, rot_p)))
        scored.append((0.5 * (d_ab + d_ba), rot))
    scored.sort(key=lambda item: item[0])

    # Multi-start Sim(3) ICP from top-K candidates, ranked by FULL bidirectional Chamfer
    # (prevents one-sided pred->gt trimming from rewarding upside-down or scale-collapsed fits
    # on vertically asymmetric assets such as pedestals/helmets).
    best_sim3: tuple[float, np.ndarray, np.ndarray, float, bool] | None = None
    best_bidir_err = float("inf")
    for _, r0 in scored[: max(top_k_starts, 1)]:
        t0 = g_mu - init_scale * (r0 @ p_mu)
        cand = _run_trimmed_icp(
            p_pts,
            g_pts,
            init_scale=init_scale,
            init_rot=r0,
            init_trans=t0,
            with_scale=True,
            max_iters=max_icp_iters,
            trim_ratio=trim_ratio,
        )
        c_s, c_r, c_t, _, _ = cand
        cand_pts = c_s * (p_pts @ c_r.T) + c_t
        bidir_err = 0.5 * (
            float(np.mean(_nearest_neighbor_distances(cand_pts, g_pts)))
            + float(np.mean(_nearest_neighbor_distances(g_pts, cand_pts)))
        )
        if best_sim3 is None or bidir_err < best_bidir_err:
            best_sim3 = cand
            best_bidir_err = bidir_err

    assert best_sim3 is not None
    sim_s, sim_r, sim_t, sim_err, sim_conv = best_sim3
    # Polish with exact point-to-surface ICP so identical transformed meshes converge < 0.5 mm
    p_s, p_r, p_t, p_err, p_conv = _refine_icp_point_to_surface(
        p_pts,
        gv,
        gf,
        init_scale=sim_s,
        init_rot=sim_r,
        init_trans=sim_t,
        with_scale=True,
        max_iters=25,
        trim_ratio=trim_ratio,
    )
    if p_err <= sim_err + 1e-6:
        p_cand_pts = p_s * (p_pts @ p_r.T) + p_t
        p_bidir_err = 0.5 * (
            float(np.mean(_nearest_neighbor_distances(p_cand_pts, g_pts)))
            + float(np.mean(_nearest_neighbor_distances(g_pts, p_cand_pts)))
        )
        scale_ratio = p_s / max(sim_s, 1e-8)
        if p_bidir_err <= best_bidir_err + 1e-4 and 0.85 <= scale_ratio <= 1.15:
            sim_s, sim_r, sim_t, sim_err, sim_conv = (
                p_s,
                p_r,
                p_t,
                p_err,
                (sim_conv or p_conv),
            )

    # Rigid SE(3) refinement starting from the winning orientation (scale locked to 1.0)
    t_rigid0 = g_mu - (sim_r @ p_mu)
    _, se3_r, se3_t, se3_err, _ = _run_trimmed_icp(
        p_pts,
        g_pts,
        init_scale=1.0,
        init_rot=sim_r,
        init_trans=t_rigid0,
        with_scale=False,
        max_iters=max_icp_iters,
        trim_ratio=trim_ratio,
    )

    aligned_sim3 = (sim_s * (pv @ sim_r.T) + sim_t).astype(np.float32)
    aligned_se3 = ((pv @ se3_r.T) + se3_t).astype(np.float32)

    rot_deg = round(_rotation_angle_deg(sim_r), 3)
    scale_rel_drift = abs(float(sim_s) - init_scale) / max(init_scale, 1e-8)
    aln_warn: str | None = None
    if sim_err > 0.015 and (scale_rel_drift > 0.25 or rot_deg > 135.0):
        aln_warn = (
            f"suspected_pose_or_scale_flip (chamfer={sim_err * 1000.0:.1f}mm, "
            f"rot={rot_deg:.1f}deg, scale_drift={scale_rel_drift:.2f})"
        )

    return MeshAlignmentResult(
        se3_matrix=_compose_mat4(1.0, se3_r, se3_t),
        sim3_matrix=_compose_mat4(sim_s, sim_r, sim_t),
        estimated_scale=round(float(sim_s), 5),
        metric_scale_abs_err=round(abs(float(sim_s) - 1.0), 5),
        rotation_angle_deg=rot_deg,
        aligned_verts_se3=aligned_se3,
        aligned_verts_sim3=aligned_sim3,
        se3_chamfer_m=round(float(se3_err), 6),
        sim3_chamfer_m=round(float(sim_err), 6),
        converged=sim_conv,
        alignment_warning=aln_warn,
    )


__all__ = [
    "MeshAlignmentResult",
    "align_mesh_to_gt",
]

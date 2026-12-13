# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Fixed-point inverse corotational FEM solver for gravity-free rest pose (SYN-RFC-0083 §2.2)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from synapse.errors import ContractValidationError, PhysicsSolverError, QualityGateError
from synapse.recon.gravity_dermal.contracts import (
    GRAVITY_LATERAL_MPS2,
    GRAVITY_SUPINE_MPS2,
    GravityFreeRestPosePack,
    GravityInversionConfig,
    PostureForwardCheck,
)
from synapse.recon.muscle_detail.contracts import TissueZoneId, default_tissue_zone_spec


def _zone_lame_params(
    zone_ids: NDArray[np.int32],
    young_scale: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Derive per-tetrahedron Lamé (mu, lam) in Pa from 11-zone TissueZoneSpec."""
    n_tets = int(zone_ids.shape[0])
    mu = np.zeros(n_tets, dtype=np.float64)
    lam = np.zeros(n_tets, dtype=np.float64)
    cache: dict[int, tuple[float, float]] = {}
    for e in range(n_tets):
        zid = int(zone_ids[e])
        if zid not in cache:
            clamped = max(0, min(int(TissueZoneId.kCreatureSoftMass), zid))
            spec = default_tissue_zone_spec(TissueZoneId(clamped))
            # Soft-tissue effective Young's modulus (12..45 kPa) inversely linked to deviatoric compliance
            young_pa = (95.0 / max(float(spec.deviatoric_compliance), 1e-4)) * young_scale
            nu = min(0.44, max(0.30, float(spec.poisson_ratio) - 0.04))
            mu_v = young_pa / (2.0 * (1.0 + nu))
            lam_v = (young_pa * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
            cache[zid] = (mu_v, lam_v)
        mu[e], lam[e] = cache[zid]
    return mu, lam


def compute_tet_edge_matrices(
    positions: NDArray[np.float64],
    tets: NDArray[np.int32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute edge matrices ``D (T, 3, 3)`` and signed volumes ``V (T,)``."""
    p0 = positions[tets[:, 0]]
    p1 = positions[tets[:, 1]]
    p2 = positions[tets[:, 2]]
    p3 = positions[tets[:, 3]]
    dm = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=2)  # (T, 3, 3)
    det = np.linalg.det(dm)
    volumes = det / 6.0
    return dm, volumes


def _polar_rotation_batch(F: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute proper rotation R (det=+1) from batched 3x3 deformation gradients F."""
    U, _, Vt = np.linalg.svd(F)
    R = U @ Vt
    det_r = np.linalg.det(R)
    neg = det_r < 0.0
    if np.any(neg):
        U_fix = U.copy()
        U_fix[neg, :, 2] *= -1.0
        R = U_fix @ Vt
    return R


def _prepare_corotational_sparse_operator(
    rest_dm_inv: NDArray[np.float64],
    rest_volumes: NDArray[np.float64],
    mu: NDArray[np.float64],
    lam: NDArray[np.float64],
    positions: NDArray[np.float64],
    tets: NDArray[np.int32],
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float
]:
    """Compute nodal forces ``(N, 3)``, tet shape gradients ``(T, 4, 3)``, polar ``R (T, 3, 3)``, and Jacobi diagonal ``(N, 3)``.

    Eliminates the dense ``(3N, 3N)`` float64 matrix allocation (22.9 GB on GNM-v3) in favor of an
    exact ``O(V + T)`` matrix-free corotational operator solved via Preconditioned Conjugate Gradient
    (PLAN-0239 PR-239-10 / G239-10).
    """
    n_verts = int(positions.shape[0])
    n_tets = int(tets.shape[0])

    ds, curr_vols = compute_tet_edge_matrices(positions, tets)
    min_det = float(np.min(curr_vols * 6.0)) if n_tets > 0 else 0.0
    if not np.all(np.isfinite(ds)) or min_det <= 1e-14:
        raise PhysicsSolverError(
            f"NEG-AV83-03 violation: inverted or degenerate tetrahedron detected (min_det={min_det:.3e}).",
            agent_fix_hint="Reduce gravity load, increase stiffness, or fix inverted tet winding.",
            details={"rule_id": "NEG-AV83-03", "min_jacobian_det": min_det},
        )

    F = ds @ rest_dm_inv  # (T, 3, 3)
    R = _polar_rotation_batch(F)
    RtF = np.swapaxes(R, 1, 2) @ F
    tr_strain = np.trace(RtF, axis1=1, axis2=2) - 3.0

    # First Piola-Kirchhoff stress P = 2*mu*(F - R) + lam*tr(R^T F - I)*R
    P = 2.0 * mu[:, None, None] * (F - R) + (lam * tr_strain)[:, None, None] * R
    dm_inv_t = np.swapaxes(rest_dm_inv, 1, 2)
    H = -rest_volumes[:, None, None] * (P @ dm_inv_t)  # (T, 3, 3)

    f_int = np.zeros((n_verts, 3), dtype=np.float64)
    f1 = H[:, :, 0]
    f2 = H[:, :, 1]
    f3 = H[:, :, 2]
    f0 = -(f1 + f2 + f3)
    np.add.at(f_int, tets[:, 0], f0)
    np.add.at(f_int, tets[:, 1], f1)
    np.add.at(f_int, tets[:, 2], f2)
    np.add.at(f_int, tets[:, 3], f3)

    g1 = rest_dm_inv[:, 0, :]
    g2 = rest_dm_inv[:, 1, :]
    g3 = rest_dm_inv[:, 2, :]
    g0 = -(g1 + g2 + g3)
    grads = np.stack([g0, g1, g2, g3], axis=1)  # (T, 4, 3)

    g_norm2 = np.sum(grads * grads, axis=2, keepdims=True)  # (T, 4, 1)
    rg = np.einsum("tij,taj->tai", R, grads)  # (T, 4, 3)
    tet_diag = rest_volumes[:, None, None] * (
        2.0 * mu[:, None, None] * g_norm2 + lam[:, None, None] * (rg * rg)
    )
    diag_k = np.zeros((n_verts, 3), dtype=np.float64)
    for a in range(4):
        np.add.at(diag_k, tets[:, a], tet_diag[:, a, :])

    return f_int, grads, R, diag_k, min_det


def _apply_corotational_stiffness_matvec(
    rest_volumes: NDArray[np.float64],
    mu: NDArray[np.float64],
    lam: NDArray[np.float64],
    grads: NDArray[np.float64],
    rot_r: NDArray[np.float64],
    tets: NDArray[np.int32],
    u_full: NDArray[np.float64],
    diag_reg: float,
) -> NDArray[np.float64]:
    """Evaluate exact ``(K + diag_reg * I) u`` in ``O(V + T)`` memory without materializing ``K``."""
    u_tet = u_full[tets]  # (T, 4, 3)
    df = np.einsum("tai,taj->tij", u_tet, grads)  # (T, 3, 3)
    tr_rt_df = np.einsum("tij,tij->t", rot_r, df)  # (T,)
    dp = 2.0 * mu[:, None, None] * df + (lam * tr_rt_df)[:, None, None] * rot_r  # (T, 3, 3)
    ku_tet = rest_volumes[:, None, None] * np.einsum("tij,taj->tai", dp, grads)  # (T, 4, 3)

    out = diag_reg * u_full
    for a in range(4):
        np.add.at(out, tets[:, a], ku_tet[:, a, :])
    return out


def _solve_free_displacements_pcg(
    rest_volumes: NDArray[np.float64],
    mu: NDArray[np.float64],
    lam: NDArray[np.float64],
    grads: NDArray[np.float64],
    rot_r: NDArray[np.float64],
    diag_k: NDArray[np.float64],
    tets: NDArray[np.int32],
    free_mask: NDArray[np.bool_],
    rhs_full: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Solve ``(K_ff + diag_reg * I) du_free = rhs_free`` via Jacobi-preconditioned CG."""
    n_verts = int(rhs_full.shape[0])
    du_full = np.zeros((n_verts, 3), dtype=np.float64)
    n_free = int(np.count_nonzero(free_mask))
    if n_free == 0:
        return du_full

    diag_free = diag_k[free_mask]
    diag_scale = max(float(np.mean(diag_free)) * 1e-9, 1e-12)
    denom = diag_free + diag_scale
    if np.any(denom <= 0.0) or not np.all(np.isfinite(denom)):
        raise PhysicsSolverError(
            "NEG-AV83-03 violation: non-positive stiffness diagonal during matrix-free PCG solve.",
            agent_fix_hint="Verify boundary anchors and positive-volume tetrahedra.",
        )
    inv_m = 1.0 / denom

    r = rhs_full[free_mask].copy()
    r0_norm = float(np.linalg.norm(r))
    if r0_norm <= 1e-15:
        return du_full

    z = inv_m * r
    p = z.copy()
    rz = float(np.sum(r * z))
    max_cg_iters = min(max(3 * n_free + 16, 64), 1024)
    p_full = np.zeros((n_verts, 3), dtype=np.float64)

    for _ in range(max_cg_iters):
        p_norm2 = float(np.sum(p * p))
        if p_norm2 <= 1e-30 or rz <= 1e-30:
            break
        p_full.fill(0.0)
        p_full[free_mask] = p
        ap = _apply_corotational_stiffness_matvec(
            rest_volumes, mu, lam, grads, rot_r, tets, p_full, diag_scale
        )[free_mask]
        pap = float(np.sum(p * ap))
        if not math.isfinite(pap) or pap <= 0.0:
            raise PhysicsSolverError(
                "NEG-AV83-03 violation: non-SPD stiffness operator encountered in matrix-free PCG.",
                agent_fix_hint="Verify boundary anchors and positive-volume tetrahedra.",
            )
        alpha = rz / pap
        du_full[free_mask] += alpha * p
        r = r - alpha * ap
        if float(np.linalg.norm(r)) <= 1e-11 * r0_norm:
            break
        z = inv_m * r
        rz_new = float(np.sum(r * z))
        if rz_new <= 1e-30:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new

    if not np.all(np.isfinite(du_full)):
        raise PhysicsSolverError(
            "NEG-AV83-03 violation: non-finite displacement encountered in FEM solve.",
            agent_fix_hint="Check stiffness/density conditioning and retry.",
        )
    return du_full


def solve_forward_static_equilibrium(
    rest_positions: NDArray[np.float64],
    tets: NDArray[np.int32],
    fixed_mask: NDArray[np.bool_],
    zone_ids: NDArray[np.int32],
    gravity_vec_mps2: tuple[float, float, float],
    config: GravityInversionConfig | None = None,
) -> tuple[NDArray[np.float64], float, float]:
    """Solve 3D corotational tetrahedral static equilibrium ``F(X_0, g)``.

    Returns ``(deformed_positions, volume_drift_pct, min_jacobian_det)``.
    Raises ``PhysicsSolverError (Exit 62)`` on non-positive Jacobian or divergence.
    """
    cfg = config or GravityInversionConfig()
    X0 = np.asarray(rest_positions, dtype=np.float64)
    tet_arr = np.asarray(tets, dtype=np.int32)
    fixed = np.asarray(fixed_mask, dtype=np.bool_).reshape(-1)
    zones = np.asarray(zone_ids, dtype=np.int32).reshape(-1)

    if X0.ndim != 2 or X0.shape[1] != 3 or not np.all(np.isfinite(X0)):
        raise ContractValidationError(
            "rest_positions must be finite (N, 3).",
            agent_fix_hint="Supply finite 3D vertex coordinates in meters.",
        )
    if tet_arr.ndim != 2 or tet_arr.shape[1] != 4 or tet_arr.shape[0] == 0:
        raise ContractValidationError(
            "tets must be non-empty (T, 4) int32 indices.",
            agent_fix_hint="Supply valid 4-node tetrahedral connectivity.",
        )
    n_verts = int(X0.shape[0])
    if fixed.shape[0] != n_verts or zones.shape[0] != tet_arr.shape[0]:
        raise ContractValidationError(
            "fixed_mask or zone_ids length mismatch with mesh dimensions.",
            agent_fix_hint="Match fixed_mask to N vertices and zone_ids to T tetrahedra.",
        )
    if not np.any(fixed):
        raise ContractValidationError(
            "At least one anchor vertex must be fixed to prevent rigid-body drift.",
            agent_fix_hint="Mark skeletal/bone attachment nodes as True in fixed_mask.",
        )

    dm0, vol0 = compute_tet_edge_matrices(X0, tet_arr)
    min_det0 = float(np.min(vol0 * 6.0))
    if not np.all(np.isfinite(dm0)) or min_det0 <= 1e-14:
        raise PhysicsSolverError(
            f"NEG-AV83-03 violation: rest mesh has non-positive Jacobian det ({min_det0:.3e}).",
            agent_fix_hint="Ensure all tetrahedra have positive orientation det(D_m) > 0.",
            details={"rule_id": "NEG-AV83-03", "min_jacobian_det": min_det0},
        )
    dm0_inv = np.linalg.inv(dm0)
    mu, lam = _zone_lame_params(zones, cfg.young_modulus_scale)

    # Lumped vertex masses from tetrahedral density
    masses = np.zeros(n_verts, dtype=np.float64)
    tet_mass_quarter = 0.25 * cfg.density_kg_m3 * vol0
    for k in range(4):
        np.add.at(masses, tet_arr[:, k], tet_mass_quarter)

    g_vec = np.asarray(gravity_vec_mps2, dtype=np.float64).reshape(1, 3)
    f_ext = masses[:, None] * g_vec  # (N, 3)

    free_mask = ~fixed

    X = X0.copy()
    min_det = min_det0
    for _step in range(cfg.newton_max_steps):
        f_int, grads, rot_r, diag_k, min_det = _prepare_corotational_sparse_operator(
            dm0_inv, vol0, mu, lam, X, tet_arr
        )
        # Residual r = f_ext + f_int (at equilibrium f_int + f_ext = 0)
        res_mat = f_ext + f_int
        r_free = res_mat[free_mask].reshape(-1)
        if float(np.linalg.norm(r_free, ord=np.inf)) < 1e-7:
            break

        du_mat = _solve_free_displacements_pcg(
            vol0, mu, lam, grads, rot_r, diag_k, tet_arr, free_mask, res_mat
        )

        # Backtracking line search to guarantee det(D_s) > 0 at every step
        alpha = 1.0
        accepted = False
        while alpha >= 1.0 / 32.0:
            X_try = X + alpha * du_mat
            _, v_try = compute_tet_edge_matrices(X_try, tet_arr)
            if float(np.min(v_try * 6.0)) > 1e-14:
                X = X_try
                min_det = float(np.min(v_try * 6.0))
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            raise PhysicsSolverError(
                "NEG-AV83-03 violation: line search failed to maintain positive tet Jacobians.",
                agent_fix_hint="Increase tissue stiffness or check for excessive gravity load.",
                details={"rule_id": "NEG-AV83-03"},
            )

        if float(np.max(np.linalg.norm(alpha * du_mat, axis=1))) < cfg.newton_tol_m:
            break

    _, vol_final = compute_tet_edge_matrices(X, tet_arr)
    min_det = float(np.min(vol_final * 6.0))
    total_v0 = float(np.sum(vol0))
    total_vf = float(np.sum(vol_final))
    vol_drift_pct = abs(total_vf - total_v0) / max(total_v0, 1e-12) * 100.0
    return X, vol_drift_pct, min_det


def invert_gravity_rest_pose(
    scan_positions: NDArray[np.float64],
    tets: NDArray[np.int32],
    fixed_mask: NDArray[np.bool_],
    zone_ids: NDArray[np.int32],
    config: GravityInversionConfig | None = None,
    *,
    raise_on_quality_fail: bool = False,
) -> GravityFreeRestPosePack:
    """Invert 1g standing scan into gravity-free rest configuration ``X_0`` (SYN-RFC-0083 §2.2).

    Implements fixed-point inverse equilibrium:
    ``X_0^(k+1) = X_0^(k) + omega * (X_scan - F(X_0^(k), g_stand))``
    with strict positive-Jacobian projection and ``Exit 62`` divergence circuit breaker.
    """
    cfg = config or GravityInversionConfig()
    X_scan = np.asarray(scan_positions, dtype=np.float64)
    tet_arr = np.asarray(tets, dtype=np.int32)
    fixed = np.asarray(fixed_mask, dtype=np.bool_).reshape(-1)
    zones = np.asarray(zone_ids, dtype=np.int32).reshape(-1)

    _, vol_scan = compute_tet_edge_matrices(X_scan, tet_arr)
    if float(np.min(vol_scan * 6.0)) <= 1e-14:
        raise PhysicsSolverError(
            "NEG-AV83-03 violation: input scan mesh has inverted or zero-volume tetrahedra.",
            agent_fix_hint="Fix tet vertex ordering so all det(D_m) > 0 before gravity inversion.",
            details={"rule_id": "NEG-AV83-03", "min_jacobian_det": float(np.min(vol_scan * 6.0))},
        )

    X0 = X_scan.copy()
    free_mask = ~fixed
    converged = False
    iters_run = 0
    prev_rmse_mm: float | None = None
    initial_rmse_mm: float | None = None
    last_rmse_mm = float("inf")

    for k in range(1, cfg.max_iterations + 1):
        iters_run = k
        X_pred, _, _ = solve_forward_static_equilibrium(
            X0, tet_arr, fixed, zones, cfg.standing_gravity_mps2, cfg
        )
        err = X_scan - X_pred
        rmse_mm = float(math.sqrt(float(np.mean(np.sum(err * err, axis=1))))) * 1000.0
        last_rmse_mm = rmse_mm
        if initial_rmse_mm is None:
            initial_rmse_mm = max(rmse_mm, 1e-6)

        if not math.isfinite(rmse_mm) or rmse_mm > 5.0 * initial_rmse_mm + 10.0:
            raise PhysicsSolverError(
                f"NEG-AV83-03 violation: inverse gravity solver diverged at iter {k} "
                f"(rmse={rmse_mm:.3f} mm).",
                agent_fix_hint="Reduce relaxation omega (e.g. 0.4..0.6) or verify mesh stiffness.",
                details={"rule_id": "NEG-AV83-03", "iteration": k, "rmse_mm": rmse_mm},
            )
        if rmse_mm <= cfg.tol_mm:
            converged = True
            break

        # Adaptive damping if residual increased slightly
        step_omega = (
            cfg.omega if (prev_rmse_mm is None or rmse_mm <= prev_rmse_mm) else cfg.omega * 0.5
        )
        prev_rmse_mm = rmse_mm

        # Apply update with Jacobian positivity guard
        updated = False
        scale = step_omega
        while scale >= 0.05:
            X0_try = X0.copy()
            X0_try[free_mask] += scale * err[free_mask]
            _, v_try = compute_tet_edge_matrices(X0_try, tet_arr)
            if float(np.min(v_try * 6.0)) > 1e-14:
                X0 = X0_try
                updated = True
                break
            scale *= 0.5
        if not updated:
            raise PhysicsSolverError(
                f"NEG-AV83-03 violation: rest pose update inverted tetrahedra at iter {k}.",
                agent_fix_hint="Reduce omega or refine tet mesh around high-strain regions.",
                details={"rule_id": "NEG-AV83-03", "iteration": k},
            )

    # Final multi-posture physical consistency verification (standing, supine, lateral)
    _, vol0_final = compute_tet_edge_matrices(X0, tet_arr)
    min_det_rest = float(np.min(vol0_final * 6.0))
    free_rest_centroid = (
        np.mean(X0[free_mask], axis=0) if np.any(free_mask) else np.mean(X0, axis=0)
    )

    posture_specs: list[tuple[str, tuple[float, float, float]]] = [
        ("standing", cfg.standing_gravity_mps2),
        ("supine", GRAVITY_SUPINE_MPS2),
        ("lateral", GRAVITY_LATERAL_MPS2),
    ]
    checks: list[PostureForwardCheck] = []
    violations: list[str] = []
    standing_rmse_mm = last_rmse_mm

    for name, g_vec in posture_specs:
        X_def, vol_drift_pct, det_def = solve_forward_static_equilibrium(
            X0, tet_arr, fixed, zones, g_vec, cfg
        )
        shift_m = (
            np.mean(X_def[free_mask], axis=0) - free_rest_centroid
            if np.any(free_mask)
            else np.zeros(3, dtype=np.float64)
        )
        shift_mm = tuple(float(v * 1000.0) for v in shift_m.tolist())
        g_arr = np.asarray(g_vec, dtype=np.float64)
        g_norm = float(np.linalg.norm(g_arr))
        s_norm = float(np.linalg.norm(shift_m))
        align_dot = float(np.dot(shift_m, g_arr) / max(s_norm * g_norm, 1e-12))

        replay_rmse: float | None = None
        posture_ok = True
        if name == "standing":
            diff = X_def - X_scan
            replay_rmse = float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1))))) * 1000.0
            standing_rmse_mm = replay_rmse
            if replay_rmse > cfg.max_replay_rmse_mm:
                posture_ok = False
                violations.append(
                    f"NEG-AV83-03: standing 1g replay RMSE {replay_rmse:.3f} mm > "
                    f"{cfg.max_replay_rmse_mm:.2f} mm."
                )
        else:
            if align_dot <= 0.5 or s_norm <= 1e-6:
                posture_ok = False
                violations.append(
                    f"NEG-AV83-04: {name} gravity centroid shift misaligned (dot={align_dot:.3f})."
                )
        if vol_drift_pct >= cfg.max_volume_drift_pct:
            posture_ok = False
            violations.append(
                f"NEG-AV83-04: {name} volume drift {vol_drift_pct:.3f}% >= "
                f"{cfg.max_volume_drift_pct:.1f}%."
            )
        if det_def <= 0.0:
            posture_ok = False
            violations.append(f"NEG-AV83-03: {name} inverted tetrahedron det={det_def:.3e}.")

        checks.append(
            PostureForwardCheck(
                posture="standing"
                if name == "standing"
                else ("supine" if name == "supine" else "lateral"),
                gravity_vec_mps2=g_vec,
                centroid_shift_mm=(shift_mm[0], shift_mm[1], shift_mm[2]),
                gravity_alignment_dot=align_dot,
                volume_drift_pct=vol_drift_pct,
                min_jacobian_det=det_def,
                replay_rmse_mm=replay_rmse,
                passed=posture_ok,
            )
        )

    pack = GravityFreeRestPosePack(
        character_id=cfg.character_id,
        rest_positions=X0,
        scan_positions=X_scan,
        tets=tet_arr,
        fixed_mask=fixed,
        zone_ids=zones,
        iterations=iters_run,
        converged=converged or standing_rmse_mm <= cfg.max_replay_rmse_mm,
        standing_replay_rmse_mm=standing_rmse_mm,
        min_jacobian_det=min_det_rest,
        posture_checks=checks,
        violations=violations,
        passed=len(violations) == 0,
    )
    if raise_on_quality_fail and not pack.passed:
        raise QualityGateError(
            "; ".join(violations),
            agent_fix_hint="Inspect stiffness parameters, anchor boundary conditions, or increase max_iterations.",
            details=pack.to_summary_dict(),
        )
    return pack


def build_soft_tissue_phantom_tet_mesh(
    zone_id: TissueZoneId = TissueZoneId.kBreastMammary,
    *,
    nx: int = 2,
    ny: int = 3,
    nz: int = 2,
    size_m: tuple[float, float, float] = (0.09, 0.11, 0.08),
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.bool_], NDArray[np.int32]]:
    """Build a conforming 5-tet-per-hex phantom anchored on the back wall (z = 0)."""
    xs = np.linspace(-0.5 * size_m[0], 0.5 * size_m[0], nx + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * size_m[1], 0.5 * size_m[1], ny + 1, dtype=np.float64)
    zs = np.linspace(0.0, size_m[2], nz + 1, dtype=np.float64)

    verts: list[tuple[float, float, float]] = []
    fixed_list: list[bool] = []
    idx_map: dict[tuple[int, int, int], int] = {}
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            for iz, z in enumerate(zs):
                idx_map[(ix, iy, iz)] = len(verts)
                verts.append((float(x), float(y), float(z)))
                fixed_list.append(iz == 0)

    tets: list[tuple[int, int, int, int]] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                c000 = idx_map[(ix, iy, iz)]
                c100 = idx_map[(ix + 1, iy, iz)]
                c010 = idx_map[(ix, iy + 1, iz)]
                c110 = idx_map[(ix + 1, iy + 1, iz)]
                c001 = idx_map[(ix, iy, iz + 1)]
                c101 = idx_map[(ix + 1, iy, iz + 1)]
                c011 = idx_map[(ix, iy + 1, iz + 1)]
                c111 = idx_map[(ix + 1, iy + 1, iz + 1)]
                # Parity-alternating 5-tet decomposition ensures conforming face diagonals
                if (ix + iy + iz) % 2 == 0:
                    cell = [
                        (c000, c100, c110, c101),
                        (c000, c110, c010, c011),
                        (c000, c001, c101, c011),
                        (c111, c101, c011, c110),
                        (c000, c110, c101, c011),
                    ]
                else:
                    cell = [
                        (c100, c110, c010, c111),
                        (c000, c100, c010, c001),
                        (c100, c101, c111, c001),
                        (c010, c011, c111, c001),
                        (c100, c010, c111, c001),
                    ]
                tets.extend(cell)

    pos = np.asarray(verts, dtype=np.float64)
    tet_arr = np.asarray(tets, dtype=np.int32)
    # Guarantee positive signed volume on every tet
    _, vols = compute_tet_edge_matrices(pos, tet_arr)
    flip = vols < 0.0
    if np.any(flip):
        tet_arr[flip, 2], tet_arr[flip, 3] = tet_arr[flip, 3].copy(), tet_arr[flip, 2].copy()

    fixed_mask = np.asarray(fixed_list, dtype=np.bool_)
    zone_ids = np.full(tet_arr.shape[0], int(zone_id), dtype=np.int32)
    return pos, tet_arr, fixed_mask, zone_ids


__all__ = [
    "build_soft_tissue_phantom_tet_mesh",
    "compute_tet_edge_matrices",
    "invert_gravity_rest_pose",
    "solve_forward_static_equilibrium",
]

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Inverse multi-fiber LM solver, quaternion RBF PSD extractor, soft-tissue ID & stability check."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError, PhysicsSolverError
from synapse.recon.muscle_detail.contracts import (
    MAX_VOLUME_DRIFT_PCT,
    MuscleFiberSpec,
    PoseSpaceRbfTargetSpec,
    SecondarySpringBoneSpec,
    TissueZoneId,
    TissueZoneSpec,
    anatomical_bulge_ceiling_mm,
)
from synapse.recon.muscle_detail.forward_kernel import (
    compute_fiber_activation,
    compute_volume_drift_pct,
    deform_vertices_multi_fiber,
)
from synapse.recon.muscle_detail.muscle_ingest import IngestedMuscleDataset
from synapse.recon.muscle_detail.templates import (
    BodyProfile,
    build_canonical_muscle_fibers,
    build_canonical_spring_bones,
    build_canonical_tissue_zones,
)

SOFT_TISSUE_DYNAMIC_ZONES: tuple[TissueZoneId, ...] = (
    TissueZoneId.kBreastMammary,
    TissueZoneId.kGluteal,
    TissueZoneId.kThigh,
    TissueZoneId.kTorsoAbdomen,
)


@dataclass(frozen=True)
class FiberFitConfig:
    """Hyperparameters for damped Gauss-Newton / LM inverse muscle-fiber fitting."""

    max_iterations: int = 25
    damping_lambda: float = 1e-2
    volume_penalty_weight: float = 4.0
    fit_endpoint_offsets: bool = True
    max_endpoint_shift_m: float = 0.015
    isovolumetric_compensation: bool = True
    rbf_min_residual_mm: float = 0.25
    rbf_gaussian_radius_rad: float = 0.75
    use_torch_refine: bool = False
    body_profile: BodyProfile = "average"
    bmi: float | None = None
    stability_steps: int = 60
    stability_hz: float = 120.0


@dataclass(frozen=True)
class FiberFitResult:
    """Output of personalized muscle-fiber, RBF PSD, and soft-tissue compliance inversion."""

    fitted_fibers: tuple[MuscleFiberSpec, ...]
    rbf_targets: tuple[PoseSpaceRbfTargetSpec, ...]
    tissue_zones: tuple[TissueZoneSpec, ...]
    spring_bones: tuple[SecondarySpringBoneSpec, ...]
    predicted_vertices: np.ndarray
    max_tension: np.ndarray
    mean_radial_error_mm: float
    volume_drift_pct: float
    contour_iou_gain: float
    iterations: int
    physics_stable: bool


def _rasterize_silhouette_2d(
    pts_2d: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    grid_size: int = 96,
) -> np.ndarray:
    """Vectorized 2D orthographic silhouette occupancy with scanline interior fill."""
    span = np.maximum(bounds_max - bounds_min, 1e-6)
    norm = np.clip((pts_2d - bounds_min[None, :]) / span[None, :], 0.0, 1.0)
    ix = np.clip(np.round(norm[:, 0] * (grid_size - 1)).astype(np.int64), 0, grid_size - 1)
    iy = np.clip(np.round(norm[:, 1] * (grid_size - 1)).astype(np.int64), 0, grid_size - 1)
    occ = np.zeros((grid_size, grid_size), dtype=bool)
    occ[iy, ix] = True
    row_has = np.any(occ, axis=1)
    if not bool(np.any(row_has)):
        return occ
    x_min = np.argmax(occ, axis=1)
    x_max = (grid_size - 1) - np.argmax(occ[:, ::-1], axis=1)
    cols = np.arange(grid_size, dtype=np.int64)[None, :]
    return np.asarray(
        row_has[:, None] & (cols >= x_min[:, None]) & (cols <= x_max[:, None]), dtype=bool
    )


def compute_contour_iou_gain(
    baseline_vertices: np.ndarray,
    observed_vertices: np.ndarray,
    fitted_vertices: np.ndarray,
    *,
    grid_size: int = 96,
) -> float:
    """Compute orthographic silhouette IoU gain ``IoU(fitted, obs) - IoU(baseline, obs)``."""
    v_base = np.asarray(baseline_vertices, dtype=np.float64)
    v_obs = np.asarray(observed_vertices, dtype=np.float64)
    v_fit = np.asarray(fitted_vertices, dtype=np.float64)
    if v_base.shape != v_obs.shape or v_fit.shape != v_obs.shape or v_obs.shape[0] == 0:
        return 0.0

    stacked = np.concatenate([v_base, v_obs, v_fit], axis=0)
    gains: list[float] = []
    for axes in ((0, 2), (1, 2), (0, 1)):
        p_all = stacked[:, axes]
        lo = np.min(p_all, axis=0) - 0.01
        hi = np.max(p_all, axis=0) + 0.01
        m_base = _rasterize_silhouette_2d(v_base[:, axes], lo, hi, grid_size=grid_size)
        m_obs = _rasterize_silhouette_2d(v_obs[:, axes], lo, hi, grid_size=grid_size)
        m_fit = _rasterize_silhouette_2d(v_fit[:, axes], lo, hi, grid_size=grid_size)
        iou_base = float(np.sum(m_base & m_obs)) / max(float(np.sum(m_base | m_obs)), 1.0)
        iou_fit = float(np.sum(m_fit & m_obs)) / max(float(np.sum(m_fit | m_obs)), 1.0)
        gains.append(iou_fit - iou_base)
    return float(max(gains))


def _apply_params_to_fibers(
    template_fibers: Sequence[MuscleFiberSpec],
    active_indices: Sequence[int],
    params: np.ndarray,
    *,
    fit_endpoint_offsets: bool,
    max_endpoint_shift_m: float,
) -> list[MuscleFiberSpec]:
    """Decode flat LM parameter vector back into anatomically clamped ``MuscleFiberSpec`` list."""
    updated = list(template_fibers)
    stride = 4 if fit_endpoint_offsets else 2
    for k, f_idx in enumerate(active_indices):
        base = template_fibers[f_idx]
        off = k * stride
        ceiling = anatomical_bulge_ceiling_mm(base.name, base.muscle_group)
        upd: dict[str, object] = {
            "max_radial_bulge_mm": float(np.clip(params[off], 0.0, ceiling)),
            "influence_radius_mm": float(np.clip(params[off + 1], 15.0, 250.0)),
        }
        if fit_endpoint_offsets:
            d_orig = float(np.clip(params[off + 2], -max_endpoint_shift_m, max_endpoint_shift_m))
            d_ins = float(np.clip(params[off + 3], -max_endpoint_shift_m, max_endpoint_shift_m))
            orig = np.asarray(base.origin_local, dtype=np.float64)
            ins = np.asarray(base.insertion_local, dtype=np.float64)
            seg = ins - orig
            seg_len = float(np.linalg.norm(seg))
            seg_u = seg / seg_len if seg_len > 1e-6 else np.array([1.0, 0.0, 0.0])
            new_orig, new_ins = orig + d_orig * seg_u, ins + d_ins * seg_u
            if float(np.linalg.norm(new_ins - new_orig)) < 0.02:
                new_orig, new_ins = orig, ins
            upd["origin_local"] = (float(new_orig[0]), float(new_orig[1]), float(new_orig[2]))
            upd["insertion_local"] = (float(new_ins[0]), float(new_ins[1]), float(new_ins[2]))
        updated[f_idx] = base.model_copy(update=upd)
    return updated


def fit_muscle_fibers_lm(
    base_vertices: np.ndarray,
    target_delta_v: np.ndarray,
    initial_fibers: Sequence[MuscleFiberSpec],
    activations: Sequence[float] | np.ndarray,
    *,
    faces: np.ndarray | None = None,
    config: FiberFitConfig | None = None,
) -> tuple[list[MuscleFiberSpec], np.ndarray, np.ndarray, float, float, int]:
    """Damped Gauss-Newton / Levenberg-Marquardt inverse solver for active ``MuscleFiberSpec``s."""
    cfg = config or FiberFitConfig()
    if cfg.use_torch_refine and importlib.util.find_spec("torch") is None:
        raise BackendUnavailableError(
            "PyTorch backend requested (use_torch_refine=True) but torch is not installed.",
            agent_fix_hint="Install synapse[gpu] or run with use_torch_refine=False (pure NumPy LM).",
        )

    v_base = np.asarray(base_vertices, dtype=np.float64)
    delta_target = np.asarray(target_delta_v, dtype=np.float64)
    if v_base.shape != delta_target.shape or v_base.ndim != 2 or v_base.shape[1] != 3:
        raise ContractValidationError(
            f"base_vertices {v_base.shape} and target_delta_v {delta_target.shape} must both be (N, 3).",
            agent_fix_hint="Supply matching (N, 3) vertex and residual arrays.",
        )

    acts = np.asarray(activations, dtype=np.float64).reshape(-1)
    active_indices = [i for i, a in enumerate(acts) if float(a) > 1e-4]
    if not active_indices:
        pred_v, tension = deform_vertices_multi_fiber(
            v_base,
            initial_fibers,
            acts,
            isovolumetric_compensation=cfg.isovolumetric_compensation,
            faces=faces,
            dtype=np.float64,
        )
        err_mm = float(np.mean(np.linalg.norm((pred_v - v_base) - delta_target, axis=-1)) * 1000.0)
        drift = compute_volume_drift_pct(v_base, pred_v, faces) if faces is not None else 0.0
        return list(initial_fibers), pred_v, tension, err_mm, drift, 0

    stride = 4 if cfg.fit_endpoint_offsets else 2
    n_params = len(active_indices) * stride
    params = np.zeros(n_params, dtype=np.float64)
    lower = np.zeros(n_params, dtype=np.float64)
    upper = np.zeros(n_params, dtype=np.float64)
    fd_step = np.zeros(n_params, dtype=np.float64)

    for k, f_idx in enumerate(active_indices):
        fib = initial_fibers[f_idx]
        off = k * stride
        ceil = anatomical_bulge_ceiling_mm(fib.name, fib.muscle_group)
        params[off] = float(np.clip(fib.max_radial_bulge_mm, 0.0, ceil))
        params[off + 1] = float(np.clip(fib.influence_radius_mm, 15.0, 250.0))
        lower[off], upper[off], fd_step[off] = 0.0, ceil, 0.05
        lower[off + 1], upper[off + 1], fd_step[off + 1] = 15.0, 250.0, 0.5
        if cfg.fit_endpoint_offsets:
            lim = cfg.max_endpoint_shift_m
            lower[off + 2 : off + 4], upper[off + 2 : off + 4], fd_step[off + 2 : off + 4] = (
                -lim,
                lim,
                1e-3,
            )

    def _eval_residual(p_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        cand = _apply_params_to_fibers(
            initial_fibers,
            active_indices,
            p_vec,
            fit_endpoint_offsets=cfg.fit_endpoint_offsets,
            max_endpoint_shift_m=cfg.max_endpoint_shift_m,
        )
        pv, tens = deform_vertices_multi_fiber(
            v_base,
            cand,
            acts,
            isovolumetric_compensation=cfg.isovolumetric_compensation,
            faces=faces,
            dtype=np.float64,
        )
        rv = ((pv - v_base) - delta_target).reshape(-1)
        dr = compute_volume_drift_pct(v_base, pv, faces) if faces is not None else 0.0
        vpen = max(0.0, dr - (MAX_VOLUME_DRIFT_PCT * 0.85)) * cfg.volume_penalty_weight * 1e-3
        return np.concatenate([rv, np.array([vpen], dtype=np.float64)]), pv, tens, dr

    lam = max(float(cfg.damping_lambda), 1e-6)
    res, pred_v, tension, drift = _eval_residual(params)
    cost = float(0.5 * np.dot(res, res))
    iters_done = 0

    for it in range(1, max(1, cfg.max_iterations) + 1):
        iters_done = it
        jac = np.zeros((res.shape[0], n_params), dtype=np.float64)
        for j in range(n_params):
            h = fd_step[j]
            p_plus = params.copy()
            step_used = h if p_plus[j] + h <= upper[j] else -h
            p_plus[j] += step_used
            r_plus, _, _, _ = _eval_residual(p_plus)
            jac[:, j] = (r_plus - res) / step_used

        jtj = jac.T @ jac
        jtr = jac.T @ res
        lhs = jtj + lam * np.diag(np.maximum(np.diag(jtj), 1e-6))
        try:
            dp = -np.linalg.solve(lhs, jtr)
        except np.linalg.LinAlgError:
            dp = -np.linalg.lstsq(lhs, jtr, rcond=None)[0]

        p_trial = np.clip(params + dp, lower, upper)
        r_trial, pred_trial, tens_trial, drift_trial = _eval_residual(p_trial)
        cost_trial = float(0.5 * np.dot(r_trial, r_trial))
        if cost_trial < cost:
            step_norm = float(np.linalg.norm(p_trial - params))
            params = p_trial
            res, pred_v, tension, drift = r_trial, pred_trial, tens_trial, drift_trial
            cost = cost_trial
            lam = max(lam * 0.4, 1e-7)
            if step_norm < 1e-5:
                break
        else:
            lam = min(lam * 3.5, 1e6)

    fitted = _apply_params_to_fibers(
        initial_fibers,
        active_indices,
        params,
        fit_endpoint_offsets=cfg.fit_endpoint_offsets,
        max_endpoint_shift_m=cfg.max_endpoint_shift_m,
    )
    active_mask = np.linalg.norm(delta_target, axis=-1) > 1e-5
    diff_mm = np.linalg.norm((pred_v - v_base) - delta_target, axis=-1) * 1000.0
    mean_err_mm = (
        float(np.mean(diff_mm[active_mask]))
        if bool(np.any(active_mask))
        else float(np.mean(diff_mm))
    )
    return fitted, pred_v, tension, mean_err_mm, drift, iters_done


def quaternion_geodesic_distance_rad(
    q1_wxyz: Sequence[float] | np.ndarray,
    q2_wxyz: Sequence[float] | np.ndarray,
) -> float:
    """Compute geodesic angular distance (rad) between two ``(w, x, y, z)`` quaternions."""
    a = np.asarray(q1_wxyz, dtype=np.float64).reshape(4)
    b = np.asarray(q2_wxyz, dtype=np.float64).reshape(4)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(2.0 * math.acos(min(1.0, max(0.0, abs(float(np.dot(a / na, b / nb)))))))


def extract_pose_space_rbf_targets(
    post_fiber_residual_m: np.ndarray,
    joint_rotations_xyzw: np.ndarray,
    active_fibers: Sequence[MuscleFiberSpec],
    *,
    min_residual_mm: float = 0.25,
    gaussian_radius_rad: float = 0.75,
    max_sparse_vertices: int = 128,
) -> list[PoseSpaceRbfTargetSpec]:
    """Compress non-linear post-fiber residual into geodesic Gaussian ``PoseSpaceRbfTargetSpec``s."""
    res_mm = np.asarray(post_fiber_residual_m, dtype=np.float64) * 1000.0
    if res_mm.ndim != 2 or res_mm.shape[1] != 3 or res_mm.shape[0] == 0:
        return []
    mags = np.linalg.norm(res_mm, axis=-1)
    sig_idx = np.flatnonzero(mags >= min_residual_mm)
    if sig_idx.size == 0:
        return []
    if sig_idx.size > max_sparse_vertices:
        sig_idx = np.sort(sig_idx[np.argsort(mags[sig_idx])[::-1][:max_sparse_vertices]])

    sparse = [
        (
            int(i),
            round(float(res_mm[i, 0]), 4),
            round(float(res_mm[i, 1]), 4),
            round(float(res_mm[i, 2]), 4),
        )
        for i in sig_idx
    ]
    rots = np.asarray(joint_rotations_xyzw, dtype=np.float64)
    targets: list[PoseSpaceRbfTargetSpec] = []
    seen_bones: list[tuple[int, tuple[float, float, float, float]]] = []

    for t_idx, fib in enumerate(active_fibers):
        b_idx = int(fib.driver_joint_index)
        if b_idx >= rots.shape[0]:
            continue
        q_xyzw = rots[b_idx]
        q_norm = float(np.linalg.norm(q_xyzw))
        qn = (q_xyzw / q_norm) if q_norm > 1e-8 else np.array([0.0, 0.0, 0.0, 1.0])
        q_wxyz = (float(qn[3]), float(qn[0]), float(qn[1]), float(qn[2]))
        if any(
            sb == b_idx
            and quaternion_geodesic_distance_rad(sq, q_wxyz) < 0.25 * gaussian_radius_rad
            for sb, sq in seen_bones
        ):
            continue
        seen_bones.append((b_idx, q_wxyz))
        targets.append(
            PoseSpaceRbfTargetSpec(
                name=f"{fib.name}_psd_rbf",
                driver_bone_index=b_idx,
                target_index=t_idx,
                reference_quat_wxyz=q_wxyz,
                gaussian_radius_rad=gaussian_radius_rad,
                sparse_vertex_deltas_mm=sparse,
            )
        )
    return targets


def _estimate_underdamped_second_order(
    trajectory: np.ndarray,
    fps: float,
) -> tuple[float, float, float] | None:
    """Identify ``(omega_n, zeta, tau_ms)`` from a decaying 1D/3D soft-tissue oscillation track."""
    arr = np.asarray(trajectory, dtype=np.float64)
    if arr.ndim == 2:
        centered = arr - np.mean(arr[-max(3, arr.shape[0] // 5) :], axis=0, keepdims=True)
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        sig = centered @ vt[0]
    elif arr.ndim == 1:
        sig = arr - float(np.mean(arr[-max(3, arr.shape[0] // 5) :]))
    else:
        return None
    if sig.shape[0] < 10 or fps <= 0.0:
        return None
    dt = 1.0 / float(fps)
    abs_sig = np.abs(sig)
    max_amp = float(np.max(abs_sig))
    if max_amp < 1e-6:
        return None

    peak_idx = np.flatnonzero((abs_sig[1:-1] > abs_sig[:-2]) & (abs_sig[1:-1] >= abs_sig[2:])) + 1
    peak_idx = peak_idx[abs_sig[peak_idx] >= 0.06 * max_amp]
    if peak_idx.size < 2:
        return None
    peak_times = peak_idx.astype(np.float64) * dt
    valid_hp = np.diff(peak_times)
    valid_hp = valid_hp[valid_hp > 1.5 * dt]
    if valid_hp.size == 0:
        return None

    omega_d = (2.0 * math.pi) / max(2.0 * float(np.median(valid_hp)), 1e-3)
    t_rel = peak_times - peak_times[0]
    log_a = np.log(np.maximum(abs_sig[peak_idx], 1e-9))
    denom = float(np.sum((t_rel - np.mean(t_rel)) ** 2))
    sigma = (
        max(0.2, -float(np.sum((t_rel - np.mean(t_rel)) * (log_a - np.mean(log_a))) / denom))
        if denom > 1e-9
        else 0.35 * omega_d
    )
    omega_n = math.sqrt(omega_d * omega_d + sigma * sigma)
    zeta = float(np.clip(sigma / max(omega_n, 1e-6), 0.08, 1.5))
    tau_ms = float(np.clip(1000.0 / max(sigma, 1.0), 40.0, 600.0))
    return omega_n, zeta, tau_ms


def identify_soft_tissue_compliance_from_video(
    soft_tissue_trajectories: dict[TissueZoneId, np.ndarray],
    *,
    fps: float = 30.0,
    body_profile: BodyProfile = "average",
    bmi: float | None = None,
    base_zones: Sequence[TissueZoneSpec] | None = None,
    base_springs: Sequence[SecondarySpringBoneSpec] | None = None,
) -> tuple[list[TissueZoneSpec], list[SecondarySpringBoneSpec]]:
    """Identify soft-tissue compliance & spring damping from action video, falling back to priors."""
    zones = (
        list(base_zones)
        if base_zones is not None
        else build_canonical_tissue_zones(body_profile=body_profile, bmi=bmi)
    )
    springs = (
        list(base_springs)
        if base_springs is not None
        else build_canonical_spring_bones(body_profile=body_profile)
    )
    if not soft_tissue_trajectories:
        return zones, springs

    zone_idx_map = {z.zone_id: i for i, z in enumerate(zones)}
    for z_id in SOFT_TISSUE_DYNAMIC_ZONES:
        traj = soft_tissue_trajectories.get(z_id)
        if traj is None:
            continue
        est = _estimate_underdamped_second_order(traj, fps=fps)
        if est is None:
            continue
        omega_n, zeta, tau_ms = est
        stiffness_est = float(np.clip(omega_n * omega_n, 20.0, 900.0))
        if z_id in zone_idx_map:
            zi = zone_idx_map[z_id]
            z_cur = zones[zi]
            new_comp = float(
                np.clip(z_cur.deviatoric_compliance * (12.0 / max(omega_n, 2.0)) ** 2, 5e-4, 0.04)
            )
            zones[zi] = z_cur.model_copy(
                update={
                    "deviatoric_compliance": round(new_comp, 6),
                    "viscoelastic_tau_ms": round(tau_ms, 3),
                }
            )
        for s_idx, sp in enumerate(springs):
            if sp.zone_id == z_id:
                springs[s_idx] = sp.model_copy(
                    update={"stiffness": round(stiffness_est, 3), "damping_ratio": round(zeta, 4)}
                )
    return zones, springs


def verify_spring_physics_stability(
    spring_bones: Sequence[SecondarySpringBoneSpec],
    *,
    num_steps: int = 60,
    hz: float = 120.0,
    initial_velocity_mps: tuple[float, float, float] = (0.8, -1.2, 0.5),
) -> bool:
    """60-step 120 Hz semi-implicit spring stability check (``NEG-MR06`` -> exit 62 on failure)."""
    if not math.isfinite(hz) or hz <= 0.0 or num_steps <= 0:
        raise PhysicsSolverError(
            f"NEG-MR06 invalid stability integrator parameters: hz={hz!r}, num_steps={num_steps!r}.",
            agent_fix_hint="Use positive finite hz (default 120.0) and num_steps >= 1.",
        )
    dt = 1.0 / float(hz)
    gravity = np.array([0.0, -9.81, 0.0], dtype=np.float64)
    v_init = np.asarray(initial_velocity_mps, dtype=np.float64).reshape(3)

    for sp in spring_bones:
        k, zeta = float(sp.stiffness), float(sp.damping_ratio)
        if not (math.isfinite(k) and math.isfinite(zeta)) or k <= 0.0 or zeta < 0.0:
            raise PhysicsSolverError(
                f"NEG-MR06 invalid spring parameters on '{sp.name}': k={k}, zeta={zeta}.",
                agent_fix_hint="Ensure positive finite stiffness and non-negative damping_ratio.",
            )
        c_damp = 2.0 * zeta * math.sqrt(k)
        x, v = np.zeros(3, dtype=np.float64), v_init.copy()
        max_disp = max(10.0 * float(sp.rest_length_m), 1.0)
        e0 = 0.5 * float(np.dot(v, v)) + 1.0
        for step in range(num_steps):
            v = v + dt * (-k * x - c_damp * v + float(sp.gravity_scale) * gravity)
            x = x + dt * v
            if not (bool(np.all(np.isfinite(x))) and bool(np.all(np.isfinite(v)))):
                raise PhysicsSolverError(
                    f"NEG-MR06 physics NaN/Inf divergence in '{sp.name}' at step {step}.",
                    agent_fix_hint="Reduce spring stiffness, increase damping_ratio, or sub-step.",
                    details={"spring": sp.name, "step": step, "stiffness": k, "dt": dt},
                )
            disp = float(np.linalg.norm(x))
            energy = 0.5 * float(np.dot(v, v)) + 0.5 * k * disp * disp
            if disp > max_disp or energy > 50.0 * e0 + 25.0:
                raise PhysicsSolverError(
                    f"NEG-MR06 physics divergence in '{sp.name}' at step {step} "
                    f"(disp={disp:.3f} m, energy={energy:.2f}).",
                    agent_fix_hint="Clamp stiffness to stable Courant limit k * dt^2 < 2.0.",
                    details={"spring": sp.name, "step": step, "disp_m": disp, "energy": energy},
                )
    return True


def fit_dataset_muscle_and_tissue(
    dataset: IngestedMuscleDataset,
    *,
    initial_fibers: Sequence[MuscleFiberSpec] | None = None,
    config: FiberFitConfig | None = None,
) -> FiberFitResult:
    """High-level Stage-2 solver: fit fibers, extract RBF PSD, identify soft tissue, check stability."""
    cfg = config or FiberFitConfig()
    fibers = (
        list(initial_fibers)
        if initial_fibers is not None
        else build_canonical_muscle_fibers(body_profile=cfg.body_profile)
    )
    activations = np.array(
        [
            compute_fiber_activation(
                dataset.joint_flexion_angles_rad.get(f.driver_joint_index, 0.0),
                f.activation_start_rad,
                f.activation_full_rad,
            )
            for f in fibers
        ],
        dtype=np.float64,
    )
    fitted_fibers, pred_v, tension, err_mm, drift_pct, iters = fit_muscle_fibers_lm(
        dataset.lbs_flexed_vertices,
        dataset.lbs_residuals_flexed,
        fibers,
        activations,
        faces=dataset.faces,
        config=cfg,
    )
    active_fitted = [f for f, a in zip(fitted_fibers, activations, strict=True) if a > 1e-4]
    rbf_targets = extract_pose_space_rbf_targets(
        dataset.flexed_obs.vertices - pred_v,
        dataset.flexed_obs.joint_rotations_xyzw,
        active_fitted,
        min_residual_mm=cfg.rbf_min_residual_mm,
        gaussian_radius_rad=cfg.rbf_gaussian_radius_rad,
    )
    zones, springs = identify_soft_tissue_compliance_from_video(
        dataset.soft_tissue_trajectories,
        fps=dataset.fps,
        body_profile=cfg.body_profile,
        bmi=cfg.bmi,
    )
    stable = verify_spring_physics_stability(
        springs, num_steps=cfg.stability_steps, hz=cfg.stability_hz
    )
    iou_gain = compute_contour_iou_gain(
        dataset.lbs_flexed_vertices, dataset.flexed_obs.vertices, pred_v
    )
    return FiberFitResult(
        fitted_fibers=tuple(fitted_fibers),
        rbf_targets=tuple(rbf_targets),
        tissue_zones=tuple(zones),
        spring_bones=tuple(springs),
        predicted_vertices=pred_v,
        max_tension=tension,
        mean_radial_error_mm=err_mm,
        volume_drift_pct=drift_pct,
        contour_iou_gain=iou_gain,
        iterations=iters,
        physics_stable=stable,
    )


__all__ = [
    "SOFT_TISSUE_DYNAMIC_ZONES",
    "FiberFitConfig",
    "FiberFitResult",
    "compute_contour_iou_gain",
    "extract_pose_space_rbf_targets",
    "fit_dataset_muscle_and_tissue",
    "fit_muscle_fibers_lm",
    "identify_soft_tissue_compliance_from_video",
    "quaternion_geodesic_distance_rad",
    "verify_spring_physics_stability",
]

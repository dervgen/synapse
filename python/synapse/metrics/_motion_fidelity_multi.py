"""Video-to-3D human motion fidelity & dual-renderer parity evaluation metrics.

Supports both ground-truth 3D evaluation (W-MPJPE, pelvis-rigid MPJPE, PA-MPJPE,
per-region PA-MPJPE, SO(3) joint rotation geodesic error, scale accuracy, gait
phase correlation, swing-lift preservation) and unannotated/real/generative video
closed-loop metrics (2D keypoint reprojection PCK@0.05, silhouette IoU,
acceleration/jerk jitter, retargeting orientation sanity, and real-time Fulgur
vs offline Caelum cross-renderer parity).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations

import numpy as np

from synapse.metrics._motion_fidelity_core import (
    _kabsch_rotation,
    compute_mpjpe_and_pa_mpjpe,
    compute_mpjpe_pelvis_rigid,
)
from synapse.metrics._motion_fidelity_eval import (
    MultiPersonFidelityReport,
    MultiPersonTrackMetrics,
    _hungarian_min_assignment,
    compute_acceleration_jitter,
)


def match_multi_person_tracks(
    pred_positions: Sequence[np.ndarray],
    gt_positions: Sequence[np.ndarray],
    *,
    root_index: int = 0,
    switch_margin_m: float = 0.08,
) -> tuple[list[tuple[int, int]], int]:
    """Optimally match predicted 3D person tracks to GT tracks and count frame-level ID switches.

    Finds the best global rigid alignment ``(R_scene, t_scene)`` + track matching between
    ``pred_positions`` (list of ``(T, J, 3)``) and ``gt_positions`` (list of ``(T, J, 3)``),
    then checks per-frame nearest GT assignment to detect mid-clip identity swaps (IDSW).
    """
    kp = len(pred_positions)
    kg = len(gt_positions)
    if kp == 0 or kg == 0:
        return [], 0

    t_count = min(
        min(int(np.asarray(p).shape[0]) for p in pred_positions),
        min(int(np.asarray(g).shape[0]) for g in gt_positions),
    )
    if t_count < 1:
        return [], 0

    p_roots = np.stack(
        [np.asarray(p, dtype=np.float64)[:t_count, root_index, :] for p in pred_positions],
        axis=0,
    )  # (Kp, T, 3)
    g_roots = np.stack(
        [np.asarray(g, dtype=np.float64)[:t_count, root_index, :] for g in gt_positions],
        axis=0,
    )  # (Kg, T, 3)

    m = min(kp, kg)
    best_pairs: list[tuple[int, int]] = []
    best_rot = np.eye(3, dtype=np.float64)
    best_cp = np.zeros(3, dtype=np.float64)
    best_cg = np.zeros(3, dtype=np.float64)

    if kp <= 4 and kg <= 4:
        # Exact global search over all K! matchings with shared rigid scene alignment
        best_cost = float("inf")
        if kp <= kg:
            for perm in permutations(range(kg), kp):
                pairs = [(pi, gi) for pi, gi in enumerate(perm)]
                xp = np.concatenate([p_roots[pi] for pi, _ in pairs], axis=0)
                yg = np.concatenate([g_roots[gi] for _, gi in pairs], axis=0)
                cp = np.mean(xp, axis=0)
                cg = np.mean(yg, axis=0)
                rot = _kabsch_rotation(xp - cp, yg - cg)
                err = float(np.mean(np.linalg.norm((xp - cp) @ rot.T - (yg - cg), axis=-1)))
                if err < best_cost:
                    best_cost = err
                    best_pairs = pairs
                    best_rot = rot
                    best_cp = cp
                    best_cg = cg
        else:
            for perm in permutations(range(kp), kg):
                pairs = [(pi, gi) for gi, pi in enumerate(perm)]
                xp = np.concatenate([p_roots[pi] for pi, _ in pairs], axis=0)
                yg = np.concatenate([g_roots[gi] for _, gi in pairs], axis=0)
                cp = np.mean(xp, axis=0)
                cg = np.mean(yg, axis=0)
                rot = _kabsch_rotation(xp - cp, yg - cg)
                err = float(np.mean(np.linalg.norm((xp - cp) @ rot.T - (yg - cg), axis=-1)))
                if err < best_cost:
                    best_cost = err
                    best_pairs = pairs
                    best_rot = rot
                    best_cp = cp
                    best_cg = cg
    else:
        # Hungarian on scene-centered mean root positions
        cp = np.mean(p_roots, axis=(0, 1))
        cg = np.mean(g_roots, axis=(0, 1))
        cost_mat = np.zeros((kp, kg), dtype=np.float64)
        for pi in range(kp):
            for gi in range(kg):
                cost_mat[pi, gi] = float(
                    np.mean(np.linalg.norm((p_roots[pi] - cp) - (g_roots[gi] - cg), axis=-1))
                )
        rows, cols = _hungarian_min_assignment(cost_mat)
        best_pairs = [(int(r), int(c)) for r, c in zip(rows.tolist(), cols.tolist(), strict=True)]
        xp = np.concatenate([p_roots[pi] for pi, _ in best_pairs], axis=0)
        yg = np.concatenate([g_roots[gi] for _, gi in best_pairs], axis=0)
        best_cp = np.mean(xp, axis=0)
        best_cg = np.mean(yg, axis=0)
        best_rot = _kabsch_rotation(xp - best_cp, yg - best_cg)

    best_pairs.sort(key=lambda item: item[0])

    # Align all predicted root trajectories into GT scene frame using the shared rigid transform
    p_aligned = (p_roots - best_cp[None, None, :]) @ best_rot.T + best_cg[None, None, :]

    # Count frame-level ID switches via per-frame Hungarian assignment with hysteresis margin
    id_switches = 0
    if m >= 2 and t_count >= 2:
        prev_assign: dict[int, int] = {}
        for t in range(t_count):
            dmat = np.linalg.norm(
                p_aligned[:, t, :][:, None, :] - g_roots[:, t, :][None, :, :],
                axis=-1,
            )  # (Kp, Kg)
            rows, cols = _hungarian_min_assignment(dmat)
            curr_assign = {
                int(r): int(c) for r, c in zip(rows.tolist(), cols.tolist(), strict=True)
            }
            if t > 0:
                for pi, new_gi in curr_assign.items():
                    old_gi = prev_assign.get(pi)
                    if old_gi is not None and new_gi != old_gi:
                        # Only count switch if new GT is strictly closer by margin
                        if float(dmat[pi, new_gi]) + switch_margin_m < float(dmat[pi, old_gi]):
                            id_switches += 1
                            prev_assign[pi] = new_gi
                    elif old_gi is None:
                        prev_assign[pi] = new_gi
            else:
                prev_assign = dict(curr_assign)

    return best_pairs, id_switches


def evaluate_multi_person_fidelity(
    pred_positions: Sequence[np.ndarray],
    gt_positions: Sequence[np.ndarray],
    *,
    fps: float = 30.0,
    pred_foot_sliding_cm: Sequence[float] | None = None,
    min_torso_separation_m: float = 0.35,
    min_track_completeness: float = 0.90,
    max_id_switches: int = 0,
    max_penetration_rate: float = 0.05,
    max_pa_mpjpe_mm: float | None = None,
    max_rel_pair_dist_err_mm: float | None = None,
) -> MultiPersonFidelityReport:
    """Evaluate multi-person (2P / 3P+) 3D motion fidelity, spatial layout, and identity stability."""
    kp = len(pred_positions)
    kg = len(gt_positions)
    t_count = 0
    if kp > 0 and kg > 0:
        t_count = min(
            min(int(np.asarray(p).shape[0]) for p in pred_positions),
            min(int(np.asarray(g).shape[0]) for g in gt_positions),
        )
    elif kp > 0:
        t_count = min(int(np.asarray(p).shape[0]) for p in pred_positions)
    elif kg > 0:
        t_count = min(int(np.asarray(g).shape[0]) for g in gt_positions)

    pairs, idsw = match_multi_person_tracks(pred_positions, gt_positions)
    matched = len(pairs)
    completeness = float(matched / kg) if kg > 0 else (1.0 if kp == 0 else 0.0)

    per_person: list[MultiPersonTrackMetrics] = []
    for pi, gi in pairs:
        p = np.asarray(pred_positions[pi], dtype=np.float64)[:t_count]
        g = np.asarray(gt_positions[gi], dtype=np.float64)[:t_count]
        j_min = min(p.shape[1], g.shape[1])
        p_j = p[:, :j_min, :]
        g_j = g[:, :j_min, :]
        _, mpjpe_mm, pa_mm = compute_mpjpe_and_pa_mpjpe(p_j, g_j)
        rigid_mm, _, _ = compute_mpjpe_pelvis_rigid(p_j, g_j)
        mean_acc, _ = compute_acceleration_jitter(p_j, fps=fps)
        f_slide = (
            float(pred_foot_sliding_cm[pi])
            if pred_foot_sliding_cm is not None and pi < len(pred_foot_sliding_cm)
            else 0.0
        )
        per_person.append(
            MultiPersonTrackMetrics(
                pred_index=pi,
                gt_index=gi,
                pa_mpjpe_mm=pa_mm,
                mpjpe_pelvis_rigid_mm=rigid_mm,
                mpjpe_mm=mpjpe_mm,
                mean_accel_mps2=mean_acc,
                foot_sliding_cm=f_slide,
            )
        )

    mean_pa = float(np.mean([m.pa_mpjpe_mm for m in per_person])) if per_person else None
    mean_rigid = (
        float(np.mean([m.mpjpe_pelvis_rigid_mm for m in per_person])) if per_person else None
    )
    mean_acc_all = float(np.mean([m.mean_accel_mps2 for m in per_person])) if per_person else 0.0
    mean_slide_all = float(np.mean([m.foot_sliding_cm for m in per_person])) if per_person else 0.0

    # Relative pairwise 3D pelvis distance error across all matched person pairs
    rel_pair_err_mm: float | None = None
    if matched >= 2 and t_count >= 1:
        pair_errs: list[float] = []
        for idx_a in range(matched):
            pi_a, gi_a = pairs[idx_a]
            pa = np.asarray(pred_positions[pi_a], dtype=np.float64)[:t_count, 0, :]
            ga = np.asarray(gt_positions[gi_a], dtype=np.float64)[:t_count, 0, :]
            for idx_b in range(idx_a + 1, matched):
                pi_b, gi_b = pairs[idx_b]
                pb = np.asarray(pred_positions[pi_b], dtype=np.float64)[:t_count, 0, :]
                gb = np.asarray(gt_positions[gi_b], dtype=np.float64)[:t_count, 0, :]
                d_pred = np.linalg.norm(pa - pb, axis=-1)
                d_gt = np.linalg.norm(ga - gb, axis=-1)
                pair_errs.append(float(np.mean(np.abs(d_pred - d_gt)) * 1000.0))
        rel_pair_err_mm = float(np.mean(pair_errs)) if pair_errs else None

    # Inter-person XZ torso penetration rate across all predicted person pairs
    pen_rate = 0.0
    if kp >= 2 and t_count >= 1:
        total_checks = 0
        pen_hits = 0
        for i in range(kp):
            pi_arr = np.asarray(pred_positions[i], dtype=np.float64)[:t_count]
            sp_i = min(6, pi_arr.shape[1] - 1)
            ci = 0.5 * (pi_arr[:, 0, [0, 2]] + pi_arr[:, sp_i, [0, 2]])
            for j in range(i + 1, kp):
                pj_arr = np.asarray(pred_positions[j], dtype=np.float64)[:t_count]
                sp_j = min(6, pj_arr.shape[1] - 1)
                cj = 0.5 * (pj_arr[:, 0, [0, 2]] + pj_arr[:, sp_j, [0, 2]])
                dists = np.linalg.norm(ci - cj, axis=-1)
                pen_hits += int(np.sum(dists < min_torso_separation_m))
                total_checks += t_count
        pen_rate = float(pen_hits / total_checks) if total_checks > 0 else 0.0

    violations: list[str] = []
    if idsw > max_id_switches:
        violations.append(f"id_switch_count={idsw} > {max_id_switches}")
    if completeness < min_track_completeness:
        violations.append(f"track_completeness={completeness:.3f} < {min_track_completeness:.3f}")
    if pen_rate > max_penetration_rate:
        violations.append(
            f"inter_person_penetration_rate={pen_rate:.4f} > {max_penetration_rate:.4f}"
        )
    if max_pa_mpjpe_mm is not None and mean_pa is not None and mean_pa > max_pa_mpjpe_mm:
        violations.append(f"mean_pa_mpjpe_mm={mean_pa:.2f} > {max_pa_mpjpe_mm:.2f}")
    if (
        max_rel_pair_dist_err_mm is not None
        and rel_pair_err_mm is not None
        and rel_pair_err_mm > max_rel_pair_dist_err_mm
    ):
        violations.append(
            f"rel_pair_dist_err_mm={rel_pair_err_mm:.2f} > {max_rel_pair_dist_err_mm:.2f}"
        )

    return MultiPersonFidelityReport(
        frame_count=t_count,
        gt_count=kg,
        detected_count=kp,
        matched_count=matched,
        track_completeness=completeness,
        id_switch_count=idsw,
        mean_pa_mpjpe_mm=mean_pa,
        mean_mpjpe_pelvis_rigid_mm=mean_rigid,
        mean_accel_mps2=mean_acc_all,
        mean_foot_sliding_cm=mean_slide_all,
        rel_pair_dist_err_mm=rel_pair_err_mm,
        inter_person_penetration_rate=pen_rate,
        per_person=per_person,
        gates_passed=len(violations) == 0,
        gate_violations=violations,
    )


# Thin re-exports of Tier-1 4D dynamic coupling metrics (SYN-RFC-0076 / PR-EV02)

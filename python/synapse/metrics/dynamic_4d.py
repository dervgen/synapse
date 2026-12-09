"""Tier-1 4D dynamic coupling & multi-subject clearance metrics (SYN-RFC-0076 / PR-EV02).

Pure NumPy implementation (zero torch / scipy / cv2 dependencies) covering:
- ``compute_dynamic_cloth_penetration_mm``: P95 cloth-into-body penetration depth (mm)
- ``compute_hair_temporal_flicker_score``: normalized 2nd-order temporal strand flicker
- ``compute_multi_subject_clearance_err_mm``: multi-subject minimum clearance error (mm)
- ``compute_viseme_jaw_consistency``: 15-Viseme open-mouth vs jaw-angle correlation
"""

from __future__ import annotations

import numpy as np

from synapse.errors import ContractValidationError

MIN_MASK_PIXELS = 16

# 15-Viseme openness weights (Oculus/ARKit-15 ordering: 0=sil .. 10=aa, 11=E, 12=ih, 13=oh, 14=ou)
_VISEME_15_OPEN_WEIGHTS = np.array(
    [0.0, 0.05, 0.05, 0.15, 0.15, 0.20, 0.15, 0.15, 0.25, 0.25, 1.0, 0.70, 0.55, 0.85, 0.65],
    dtype=np.float64,
)


def compute_dynamic_cloth_penetration_stats(
    cloth_verts_seq: np.ndarray,
    body_sdf_seq_or_centers_radii: np.ndarray | tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    """Compute P95, max penetration depth (mm), and penetrating vertex ratio across T frames.

    ``body_sdf_seq_or_centers_radii`` may be either:
    - A ``[T, V]`` signed-distance array in metres (negative = inside body surface), or
    - A tuple ``(centers, radii)`` of analytic sphere body proxies with ``centers`` of
      shape ``[T, K, 3]`` (or ``[K, 3]``) and ``radii`` of shape ``[K]`` (or ``[T, K]``).
    """
    verts = np.asarray(cloth_verts_seq, dtype=np.float64)
    if verts.ndim != 3 or verts.shape[-1] != 3 or verts.shape[0] == 0 or verts.shape[1] == 0:
        raise ContractValidationError(
            f"cloth_verts_seq must have shape [T, V, 3] with T>0, V>0, got {verts.shape}.",
            agent_fix_hint="Pass cloth vertex sequence [T, V, 3] in metres.",
        )

    t_count, v_count, _ = verts.shape
    if isinstance(body_sdf_seq_or_centers_radii, tuple):
        if len(body_sdf_seq_or_centers_radii) != 2:
            raise ContractValidationError(
                "Proxy collider tuple must be (centers, radii).",
                agent_fix_hint="Pass (centers [T,K,3]|[K,3], radii [K]|[T,K]).",
            )
        centers_raw, radii_raw = body_sdf_seq_or_centers_radii
        centers = np.asarray(centers_raw, dtype=np.float64)
        radii = np.asarray(radii_raw, dtype=np.float64)
        if centers.ndim == 2 and centers.shape[-1] == 3:
            centers = np.broadcast_to(centers[np.newaxis, :, :], (t_count, centers.shape[0], 3))
        if centers.ndim != 3 or centers.shape[0] != t_count or centers.shape[-1] != 3:
            raise ContractValidationError(
                f"Body proxy centers must have shape [T, K, 3] or [K, 3], got {centers.shape}.",
                agent_fix_hint="Align proxy sphere centers to cloth sequence frame count T.",
            )
        k_count = centers.shape[1]
        if radii.ndim == 1 and radii.shape[0] == k_count:
            radii = np.broadcast_to(radii[np.newaxis, :], (t_count, k_count))
        if radii.ndim != 2 or radii.shape != (t_count, k_count):
            raise ContractValidationError(
                f"Body proxy radii must have shape [K] or [T, K], got {radii.shape}.",
                agent_fix_hint="Pass one positive radius per body proxy sphere.",
            )
        # Signed distance to union of spheres: min_k (||v - c_k|| - r_k)
        diff = verts[:, :, np.newaxis, :] - centers[:, np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=-1) - radii[:, np.newaxis, :]
        sdf_m = np.min(dists, axis=-1)
    else:
        sdf_m = np.asarray(body_sdf_seq_or_centers_radii, dtype=np.float64)
        if sdf_m.shape != (t_count, v_count):
            raise ContractValidationError(
                f"body_sdf_seq shape {sdf_m.shape} must match [T, V] = {(t_count, v_count)}.",
                agent_fix_hint="Provide per-frame signed distance in metres for each cloth vertex.",
            )

    pen_mm = np.maximum(0.0, -sdf_m) * 1000.0
    return {
        "p95_mm": round(float(np.percentile(pen_mm, 95)), 6),
        "max_mm": round(float(np.max(pen_mm)), 6),
        "penetrating_ratio": round(float(np.mean(pen_mm > 1e-6)), 6),
    }


def compute_dynamic_cloth_penetration_mm(
    cloth_verts_seq: np.ndarray,
    body_sdf_seq_or_centers_radii: np.ndarray | tuple[np.ndarray, np.ndarray],
) -> float:
    """Return P95 dynamic cloth-into-body penetration depth in mm (lower is better; <= 2.0 mm)."""
    return compute_dynamic_cloth_penetration_stats(
        cloth_verts_seq,
        body_sdf_seq_or_centers_radii,
    )["p95_mm"]


def compute_hair_temporal_flicker_score(
    hair_frames_float: np.ndarray,
    hair_mask_seq: np.ndarray,
) -> float:
    """Compute normalized 2nd-order temporal flicker energy inside moving hair masks.

    Evaluates ``mean(||I[t+1] - 2*I[t] + I[t-1]||_1 / (mean_motion_l1 + 0.05))``
    over valid hair mask triplet intersections (lower is better; <= 0.06).
    """
    frames = np.asarray(hair_frames_float, dtype=np.float64)
    if frames.ndim != 4 or frames.shape[-1] < 3:
        raise ContractValidationError(
            f"hair_frames_float must have shape [T, H, W, 3], got {frames.shape}.",
            agent_fix_hint="Pass float RGB hair sequence [T, H, W, 3] with T >= 3.",
        )
    if frames.shape[0] < 3:
        raise ContractValidationError(
            f"hair_frames_float requires T >= 3 frames, got {frames.shape[0]}.",
            agent_fix_hint="Pass at least 3 sequential frames for 2nd-order flicker analysis.",
        )
    if frames.size > 0 and float(np.max(frames)) > 1.5:
        frames = frames / 255.0

    masks = np.asarray(hair_mask_seq)
    if masks.ndim == 2 and masks.shape == (frames.shape[1], frames.shape[2]):
        masks = np.broadcast_to(masks[np.newaxis, :, :], frames.shape[:3])
    if masks.ndim != 3 or masks.shape != frames.shape[:3]:
        raise ContractValidationError(
            f"hair_mask_seq must have shape [T, H, W] or [H, W], got {masks.shape}.",
            agent_fix_hint="Align hair_mask_seq to frames [T, H, W].",
        )
    bool_masks = masks.astype(np.float64) > 0.5

    scores: list[float] = []
    total_valid = 0
    for t in range(1, frames.shape[0] - 1):
        inter = bool_masks[t - 1] & bool_masks[t] & bool_masks[t + 1]
        count = int(np.sum(inter))
        if count < MIN_MASK_PIXELS:
            continue
        total_valid += count
        d2 = np.abs(frames[t + 1, inter] - 2.0 * frames[t, inter] + frames[t - 1, inter])
        d1_fwd = np.abs(frames[t + 1, inter] - frames[t, inter])
        d1_bwd = np.abs(frames[t, inter] - frames[t - 1, inter])
        e_d2 = float(np.mean(d2))
        e_d1 = 0.5 * (float(np.mean(d1_fwd)) + float(np.mean(d1_bwd)))
        scores.append(e_d2 / (e_d1 + 0.05))

    if not scores or total_valid < MIN_MASK_PIXELS:
        raise ContractValidationError(
            f"Insufficient overlapping hair mask pixels (< {MIN_MASK_PIXELS}) across frame triplets.",
            agent_fix_hint="Ensure hair_mask_seq has >= 16 overlapping pixels across consecutive frames.",
        )
    return round(float(np.mean(scores)), 6)


def compute_multi_subject_clearance_err_mm(
    pts_a_seq: np.ndarray,
    pts_b_seq: np.ndarray,
    target_clearance_mm: float = 0.0,
) -> float:
    """Compute mean absolute error between pairwise minimum inter-subject clearance and target (mm).

    Evaluates ``mean_t |min_{i,j} ||a[t,i] - b[t,j]|| * 1000 - target_clearance_mm|``
    (lower is better; <= 5.0 mm).
    """
    a = np.asarray(pts_a_seq, dtype=np.float64)
    b = np.asarray(pts_b_seq, dtype=np.float64)
    if a.ndim != 3 or b.ndim != 3 or a.shape[-1] != 3 or b.shape[-1] != 3:
        raise ContractValidationError(
            f"pts_a_seq {a.shape} and pts_b_seq {b.shape} must both have shape [T, N, 3].",
            agent_fix_hint="Pass [T, N, 3] point sequences in metres for both subjects.",
        )
    if a.shape[0] == 0 or a.shape[0] != b.shape[0] or a.shape[1] == 0 or b.shape[1] == 0:
        raise ContractValidationError(
            f"Mismatched or empty subject point sequences: {a.shape} vs {b.shape}.",
            agent_fix_hint="Ensure equal non-zero T and non-empty point counts for both subjects.",
        )

    errs: list[float] = []
    for t in range(a.shape[0]):
        diff = a[t, :, np.newaxis, :] - b[t, np.newaxis, :, :]
        dist_mm = np.linalg.norm(diff, axis=-1) * 1000.0
        d_min_mm = float(np.min(dist_mm))
        errs.append(abs(d_min_mm - float(target_clearance_mm)))
    return round(float(np.mean(errs)), 6)


def compute_viseme_jaw_consistency(
    viseme_weights_seq: np.ndarray,
    jaw_open_deg_seq: np.ndarray,
    lip_aperture_mm_seq: np.ndarray | None = None,
) -> float:
    """Compute Pearson correlation between 15-Viseme open-mouth energy and jaw/lip kinematics.

    Returns ``r in [-1.0, 1.0]`` (higher is better; >= 0.75). If both trajectories
    are constant silence (variance < 1e-8), returns ``1.0``; if only one side is
    constant while the other moves, returns ``0.0``.
    """
    vis = np.asarray(viseme_weights_seq, dtype=np.float64)
    jaw = np.asarray(jaw_open_deg_seq, dtype=np.float64).ravel()
    if vis.ndim != 2 or vis.shape[1] != 15 or vis.shape[0] < 2:
        raise ContractValidationError(
            f"viseme_weights_seq must have shape [T, 15] with T >= 2, got {vis.shape}.",
            agent_fix_hint="Pass 15-Viseme weight trajectory of shape [T, 15].",
        )
    if jaw.shape[0] != vis.shape[0]:
        raise ContractValidationError(
            f"jaw_open_deg_seq length {jaw.shape[0]} != viseme frames {vis.shape[0]}.",
            agent_fix_hint="Align jaw_open_deg_seq frame count to viseme_weights_seq.",
        )

    open_energy = vis @ _VISEME_15_OPEN_WEIGHTS
    kinematic = jaw.copy()
    if lip_aperture_mm_seq is not None:
        lip = np.asarray(lip_aperture_mm_seq, dtype=np.float64).ravel()
        if lip.shape[0] != vis.shape[0]:
            raise ContractValidationError(
                f"lip_aperture_mm_seq length {lip.shape[0]} != viseme frames {vis.shape[0]}.",
                agent_fix_hint="Align lip_aperture_mm_seq length to viseme frames.",
            )
        jaw_span = max(float(np.ptp(jaw)), 1e-8)
        lip_span = max(float(np.ptp(lip)), 1e-8)
        kinematic = 0.65 * ((jaw - float(np.min(jaw))) / jaw_span) + 0.35 * (
            (lip - float(np.min(lip))) / lip_span
        )

    v_var = float(np.var(open_energy))
    k_var = float(np.var(kinematic))
    if v_var < 1e-8 and k_var < 1e-8:
        return 1.0
    if v_var < 1e-8 or k_var < 1e-8:
        return 0.0

    vc = open_energy - float(np.mean(open_energy))
    kc = kinematic - float(np.mean(kinematic))
    denom = float(np.sqrt(np.dot(vc, vc) * np.dot(kc, kc)))
    if denom < 1e-12:
        return 0.0
    corr = float(np.clip(np.dot(vc, kc) / denom, -1.0, 1.0))
    return round(corr, 6)


__all__ = [
    "compute_dynamic_cloth_penetration_mm",
    "compute_dynamic_cloth_penetration_stats",
    "compute_hair_temporal_flicker_score",
    "compute_multi_subject_clearance_err_mm",
    "compute_viseme_jaw_consistency",
]

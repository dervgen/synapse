"""Minimum-jerk, stance hysteresis, two-bone IK, and aquatic buoyancy helpers."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np


def _quintic_minimum_jerk(tau: float) -> float:
    t = max(0.0, min(1.0, float(tau)))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _suppress_short_runs(mask: np.ndarray, target_val: bool, min_frames: int) -> None:
    if min_frames <= 1 or mask.size == 0:
        return
    n = int(mask.size)
    i = 0
    while i < n:
        if bool(mask[i]) != target_val:
            i += 1
            continue
        start = i
        while i < n and bool(mask[i]) == target_val:
            i += 1
        if (i - start) < min_frames:
            mask[start:i] = not target_val


def _extract_hysteresis_stance(
    ankle_positions: np.ndarray,
    explicit_contacts: np.ndarray,
    fps: float,
    *,
    planted_height_m: float = 0.05,
    hysteresis_m: float = 0.025,
    max_speed_mps: float = 0.5,
    speed_hysteresis_mps: float = 0.15,
    min_planted_sec: float = 0.05,
    min_swing_sec: float = 0.04,
) -> np.ndarray:
    """Dual-threshold Schmitt-trigger + morphological stance detector merged with explicit mask."""
    num_frames = int(ankle_positions.shape[0])
    dt = 1.0 / max(fps, 1.0)
    h_low = max(0.0, planted_height_m)
    h_high = h_low + max(0.0, hysteresis_m)
    v_low = max(0.0, max_speed_mps)
    v_high = v_low + max(0.0, speed_hysteresis_mps)

    inferred = np.zeros(num_frames, dtype=bool)
    planted = False
    for f in range(num_frames):
        ay = float(ankle_positions[f, 1])
        vel = (
            float(np.linalg.norm(ankle_positions[f] - ankle_positions[f - 1]) / dt)
            if f > 0
            else 0.0
        )
        if not planted:
            if ay <= h_low and vel <= v_low:
                planted = True
        else:
            if ay > h_high or vel > v_high:
                planted = False
        inferred[f] = planted

    _suppress_short_runs(inferred, False, math.ceil(min_swing_sec * fps))
    _suppress_short_runs(inferred, True, math.ceil(min_planted_sec * fps))
    return np.logical_or(explicit_contacts >= 0.5, inferred)


def validate_foot_slide_gate(
    foot_slide_cm: float,
    *,
    max_foot_slide_cm: float = 0.5,
    context: str = "kinematic_distill",
) -> None:
    """Enforce RFC 0060 / G100-11 / G165-03 foot-sliding ceiling (exit 40 on failure).

    Args:
        foot_slide_cm: Peak measured stance foot slide displacement in cm.
        max_foot_slide_cm: Maximum permitted foot slide in cm (default 0.5).
        context: Diagnostic caller label.

    Raises:
        QualityGateError: If ``foot_slide_cm`` is non-finite or exceeds
            ``max_foot_slide_cm`` (exit code 40).
    """
    from synapse.errors import QualityGateError

    val = float(foot_slide_cm)
    if not math.isfinite(val) or val > max_foot_slide_cm:
        raise QualityGateError(
            f"Foot-sliding quality gate failed ({context}): {val:.4f} cm > {max_foot_slide_cm:.4f} cm",
            agent_fix_hint=(
                "Re-run stance-phase solve_zero_slip_ik with enable_pelvis_compensation=True "
                "or verify skeleton leg lengths match ankle targets."
            ),
        )


def solve_two_bone_ik(
    hip: np.ndarray,
    knee: np.ndarray,
    ankle: np.ndarray,
    target_ankle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical two-bone inverse kinematics for a leg chain.

    Adjusts the knee position so that the ankle reaches target_ankle while
    strictly preserving thigh (hip->knee) and shin (knee->ankle) bone lengths.
    Maintains the original knee bending plane.
    """
    l1 = float(np.linalg.norm(knee - hip))
    l2 = float(np.linalg.norm(ankle - knee))

    if l1 < 1e-6 or l2 < 1e-6:
        return knee, target_ankle

    d_vec = target_ankle - hip
    d = float(np.linalg.norm(d_vec))

    # Clamp target distance within reachable range
    max_d = 0.9999 * (l1 + l2)
    min_d = 1.0001 * abs(l1 - l2)
    if d > max_d:
        d_vec = d_vec * (max_d / max(d, 1e-6))
        d = max_d
        target_ankle = hip + d_vec
    elif d < min_d:
        d_vec = d_vec * (min_d / max(d, 1e-6))
        d = min_d
        target_ankle = hip + d_vec

    d_unit = d_vec / max(d, 1e-12)

    # Law of cosines for angle at hip
    cos_alpha = (d * d + l1 * l1 - l2 * l2) / (2.0 * d * l1)
    cos_alpha = float(np.clip(cos_alpha, -1.0, 1.0))
    sin_alpha = float(np.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha)))

    # Knee bending plane: perpendicular to d_vec in the triangle (hip, knee, ankle)
    v_knee = knee - hip
    proj = float(np.dot(v_knee, d_unit))
    perp = v_knee - proj * d_unit
    perp_norm = float(np.linalg.norm(perp))

    if perp_norm < 1e-6:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(np.dot(ref, d_unit)) > 0.9:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        perp = ref - float(np.dot(ref, d_unit)) * d_unit
        perp_norm = float(np.linalg.norm(perp))

    bend_unit = perp / max(perp_norm, 1e-12)
    new_knee = hip + (l1 * cos_alpha) * d_unit + (l1 * sin_alpha) * bend_unit
    return new_knee.astype(hip.dtype), target_ankle.astype(hip.dtype)


def filter_aquatic_buoyancy_trajectory(
    joint_positions: np.ndarray,
    fps: float,
    buoyancy_frame_ranges: list[tuple[int, int]],
    *,
    cutoff_hz: float = 3.5,
    transition_blend_frames: int = 6,
    max_step_speed_mps: float = 6.0,
    backend: Literal["auto", "native", "python"] = "auto",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Filter underwater/swimming trajectory segments via @aether//animation AquaticBuoyancyFilter.

    Suppresses high-frequency underwater refraction/occlusion jitter while preserving periodic
    swimming stroke phase (zero-phase forward-backward exponential smoothing) and smoothly
    blends across dry-land emergence boundaries using a quintic minimum-jerk envelope
    (PLAN-0170 PR-170-13).
    """
    from synapse.bridge.aether_bridge import get_aether_animation
    from synapse.errors import BackendUnavailableError

    pts = np.array(joint_positions, dtype=np.float64, copy=True)
    if pts.ndim != 3 or pts.shape[0] == 0:
        return pts, {
            "aquatic_backend": "noop",
            "aquatic_frames_filtered": 0,
            "aquatic_jitter_reduction_pct": 0.0,
        }

    num_frames, _num_joints, _ = pts.shape
    dt = 1.0 / max(float(fps), 1.0)

    # Normalize & clamp ranges
    valid_ranges: list[tuple[int, int]] = []
    aquatic_mask = np.zeros(num_frames, dtype=bool)
    for start_f, end_f in buoyancy_frame_ranges:
        lo = max(0, min(int(start_f), num_frames - 1))
        hi = max(0, min(int(end_f), num_frames - 1))
        if hi >= lo:
            valid_ranges.append((lo, hi))
            aquatic_mask[lo : hi + 1] = True

    if not valid_ranges:
        return pts, {
            "aquatic_backend": "noop",
            "aquatic_frames_filtered": 0,
            "aquatic_jitter_reduction_pct": 0.0,
        }

    native_mod: Any = None
    if backend in ("auto", "native"):
        native_mod = get_aether_animation()
        if native_mod is not None and not hasattr(native_mod, "filter_aquatic_buoyancy_trajectory"):
            native_mod = None
    if backend == "native" and native_mod is None:
        raise BackendUnavailableError(
            "Native @aether//animation AquaticBuoyancyFilter unavailable; silent fallback forbidden.",
            agent_fix_hint=(
                "Build @aether//animation pybind11 bindings or pass backend='python' for Oracle tests."
            ),
        )

    def _rms_second_diff(arr: np.ndarray, mask: np.ndarray) -> float:
        idx = np.nonzero(mask)[0]
        if idx.size < 3:
            return 0.0
        lo_i = int(idx[0])
        hi_i = int(idx[-1])
        if hi_i - lo_i < 2:
            return 0.0
        seg = arr[lo_i : hi_i + 1]
        d2 = seg[2:] - 2.0 * seg[1:-1] + seg[:-2]
        return float(np.sqrt(np.mean(np.sum(d2 * d2, axis=-1))))

    raw_jitter = _rms_second_diff(pts, aquatic_mask)

    if backend != "python" and native_mod is not None:
        filtered = np.asarray(
            native_mod.filter_aquatic_buoyancy_trajectory(
                pts.tolist(),
                fps=float(fps),
                buoyancy_frame_ranges=valid_ranges,
                cutoff_hz=float(cutoff_hz),
                transition_blend_frames=int(transition_blend_frames),
            ),
            dtype=np.float64,
        )
        aquatic_backend = "aether_animation"
    else:
        # Exact zero-phase forward-backward exponential low-pass mirroring
        # aether::animation::filter_aquatic_buoyancy_trajectory (PR-170-04).
        alpha = 1.0 - math.exp(-2.0 * math.pi * max(float(cutoff_hz), 0.1) * dt)
        alpha = max(0.02, min(1.0, alpha))
        max_step = max(float(max_step_speed_mps), 0.1) * dt
        filtered = np.copy(pts)
        # Apply 2 zero-phase passes inside each underwater range for >= 70% high-freq jitter rejection.
        for lo, hi in valid_ranges:
            seg = np.copy(pts[lo : hi + 1])
            seg_len = seg.shape[0]
            if seg_len >= 3:
                for _ in range(2):
                    # Forward pass
                    fwd = np.copy(seg)
                    for t in range(1, seg_len):
                        fwd[t] = (1.0 - alpha) * fwd[t - 1] + alpha * seg[t]
                    # Backward pass (zero phase lag)
                    bwd = np.copy(fwd)
                    for t in range(seg_len - 2, -1, -1):
                        bwd[t] = (1.0 - alpha) * bwd[t + 1] + alpha * fwd[t]
                    seg = bwd
                # Enforce per-step anatomical displacement bound
                for t in range(1, seg_len):
                    delta = seg[t] - seg[t - 1]
                    norms = np.linalg.norm(delta, axis=-1, keepdims=True)
                    scale = np.where(norms > max_step, max_step / np.maximum(norms, 1e-8), 1.0)
                    seg[t] = seg[t - 1] + delta * scale

            # Smooth quintic boundary transition into surrounding dry-land frames
            blend_n = max(1, int(transition_blend_frames))
            for t in range(seg_len):
                f_idx = lo + t
                w = 1.0
                if lo > 0 and t < blend_n:
                    w = min(w, _quintic_minimum_jerk((t + 1) / float(blend_n + 1)))
                if hi < num_frames - 1 and (seg_len - 1 - t) < blend_n:
                    w = min(
                        w,
                        _quintic_minimum_jerk((seg_len - t) / float(blend_n + 1)),
                    )
                filtered[f_idx] = (1.0 - w) * pts[f_idx] + w * seg[t]
        aquatic_backend = "python_oracle"

    post_jitter = _rms_second_diff(filtered, aquatic_mask)
    jitter_reduction_pct = (
        max(0.0, (1.0 - post_jitter / raw_jitter) * 100.0) if raw_jitter > 1e-9 else 0.0
    )
    return filtered, {
        "aquatic_backend": aquatic_backend,
        "aquatic_frames_filtered": int(np.sum(aquatic_mask)),
        "aquatic_jitter_reduction_pct": round(jitter_reduction_pct, 2),
        "buoyancy_frame_ranges": [[int(a), int(b)] for a, b in valid_ranges],
    }

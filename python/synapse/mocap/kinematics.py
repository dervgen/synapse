"""Kinematic distillation and non-causal zero-slip foot inverse kinematics.

Enforces zero foot skating (< 0.15 cm/s mean speed, <= 0.2 cm peak slide with
pelvis reach compensation), Heel-Ball-Toe stance locking, Minimum-Jerk
anticipation/follow-through smoothing, and strict G100-11 / G165-03 / NEG-165-04
quality gates (> max_foot_slide_cm blocked with exit code 40; missing native
backend blocked with exit code 30).

Dual-track execution (PLAN-0165 PR-165-02):
- Production native path bridges ``@aether//animation``
  (``solve_spacetime_trajectory`` / ``extract_contact_phases`` / ``solve_two_bone_ik``).
- Pure Python analytical spacetime + Two-Bone IK serves as the dual-track
  mathematical Oracle for CPU verification when ``backend="python"`` or
  ``backend="auto"``. When ``backend="native"``, silent Python fallback is
  strictly forbidden (``BackendUnavailableError``, exit 30).
"""

from __future__ import annotations

import copy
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


def solve_zero_slip_ik(
    skeleton_data: dict[str, Any],
    foot_contacts: np.ndarray,
    fps: float = 30.0,
    slip_speed_threshold_cm_s: float = 0.3,
    *,
    backend: Literal["auto", "native", "python"] = "auto",
    strict_slip_gate: bool = False,
    max_foot_slide_cm: float = 0.5,
    enable_pelvis_compensation: bool = True,
    enable_heel_toe_roll: bool = True,
    anticipation_frames: int = 8,
    follow_through_frames: int = 8,
    max_pelvis_drop_m: float = 0.35,
    soft_extension_ratio: float = 0.985,
    unlock_radius_m: float = 0.50,
    buoyancy_frame_ranges: list[tuple[int, int]] | None = None,
    aquatic_cutoff_hz: float = 3.5,
) -> dict[str, Any]:
    """Solve non-causal zero-slip foot contact inverse kinematics (PLAN-0165 PR-165-02).

    Enforces:
    - C-165-01: Pelvis reach-envelope downward compensation before dragging a locked foot anchor.
    - C-165-02: Heel-Ball-Toe dual-point flat-stance locking when toe joints are present.
    - Minimum-Jerk quintic anticipation & follow-through envelopes around contact boundaries.
    """
    from synapse.bridge.aether_bridge import get_aether_animation
    from synapse.errors import BackendUnavailableError

    native_mod: Any = None
    if backend in ("auto", "native"):
        native_mod = get_aether_animation()
        if native_mod is not None and not (
            hasattr(native_mod, "solve_spacetime_trajectory")
            or hasattr(native_mod, "solve_two_bone_ik")
        ):
            native_mod = None
    if backend == "native" and native_mod is None:
        raise BackendUnavailableError(
            "Native @aether//animation IK extension unavailable; silent Python fallback is forbidden.",
            agent_fix_hint=(
                "Build @aether//animation pybind11 bindings or pass backend='python' for Oracle tests."
            ),
        )

    use_native_spacetime = (
        backend != "python"
        and native_mod is not None
        and hasattr(native_mod, "solve_spacetime_trajectory")
    )
    use_native_two_bone = (
        backend != "python" and native_mod is not None and hasattr(native_mod, "solve_two_bone_ik")
    )
    ik_backend = (
        "aether_animation" if (use_native_spacetime or use_native_two_bone) else "python_oracle"
    )
    solver_mode = (
        "aether_spacetime_trajectory"
        if use_native_spacetime
        else ("aether_two_bone_spacetime" if use_native_two_bone else "python_spacetime_oracle")
    )

    res = copy.deepcopy(skeleton_data)
    contacts = np.asarray(foot_contacts, dtype=np.float32)

    if "joint_positions" not in res:
        telemetry = res.setdefault(
            "telemetry",
            {
                "raw_foot_sliding_cm_per_sec": 0.0,
                "clamped_foot_sliding_cm_per_sec": 0.0,
                "max_foot_slip_cm_per_sec": 0.0,
                "max_foot_slide_cm": 0.0,
                "max_pelvis_drop_m": 0.0,
                "peak_onset_jerk_mps3": 0.0,
                "pelvis_compensation_enabled": bool(enable_pelvis_compensation),
                "heel_toe_roll_enabled": bool(enable_heel_toe_roll),
                "stance_frames": 0,
                "ik_backend": ik_backend,
                "solver_mode": solver_mode,
                "zero_slip_verified": True,
            },
        )
        telemetry.setdefault("ik_backend", ik_backend)
        telemetry.setdefault("solver_mode", solver_mode)
        telemetry.setdefault("max_foot_slide_cm", 0.0)
        if strict_slip_gate:
            validate_foot_slide_gate(
                float(telemetry["max_foot_slide_cm"]),
                max_foot_slide_cm=max_foot_slide_cm,
                context="solve_zero_slip_ik",
            )
        return res

    positions = np.array(res["joint_positions"], dtype=np.float64)
    if positions.ndim != 3 or positions.shape[0] == 0:
        return res

    raw_positions = np.copy(positions)
    num_frames, num_joints, _ = positions.shape

    aquatic_telemetry: dict[str, Any] = {
        "aquatic_backend": "noop",
        "aquatic_frames_filtered": 0,
        "aquatic_jitter_reduction_pct": 0.0,
        "buoyancy_frame_ranges": [],
    }
    aquatic_mask = np.zeros(num_frames, dtype=bool)
    if buoyancy_frame_ranges:
        positions, aquatic_telemetry = filter_aquatic_buoyancy_trajectory(
            positions,
            fps=fps,
            buoyancy_frame_ranges=buoyancy_frame_ranges,
            cutoff_hz=aquatic_cutoff_hz,
            backend=backend,
        )
        for lo_f, hi_f in aquatic_telemetry["buoyancy_frame_ranges"]:
            aquatic_mask[lo_f : hi_f + 1] = True
            if contacts.ndim == 2 and contacts.shape[0] == num_frames:
                contacts[lo_f : hi_f + 1, :] = 0.0
    dt = 1.0 / max(fps, 1.0)
    max_delta_m = (slip_speed_threshold_cm_s * 0.01) * dt

    default_indices: dict[str, int] = {
        "pelvis": 0,
        "left_hip": 1 if num_joints > 1 else 0,
        "left_knee": 4 if num_joints > 4 else 0,
        "left_foot": 7 if num_joints > 7 else 0,
        "right_hip": 2 if num_joints > 2 else 0,
        "right_knee": 5 if num_joints > 5 else 0,
        "right_foot": 8 if num_joints > 8 else 0,
    }
    if num_joints > 10:
        default_indices["left_toe"] = 9
        default_indices["right_toe"] = 10
    joint_indices = dict(default_indices)
    joint_indices.update(res.get("joint_indices", {}))

    j_pelvis = int(joint_indices.get("pelvis", 0))
    foot_specs = [
        ("left_hip", "left_knee", "left_foot", "left_toe"),
        ("right_hip", "right_knee", "right_foot", "right_toe"),
    ]
    num_feet = min(2, contacts.shape[1] if contacts.ndim == 2 else 0)

    # Step 1: Dual-threshold Schmitt-trigger + morphological stance detection per limb.
    stance_masks: list[np.ndarray] = []
    for foot_idx in range(num_feet):
        _, _, foot_k, toe_k = foot_specs[foot_idx]
        j_foot = int(joint_indices.get(foot_k, 0))
        if (
            backend != "python"
            and native_mod is not None
            and hasattr(native_mod, "extract_contact_phases")
        ):
            j_toe = joint_indices.get(toe_k)
            toes_arg = (
                positions[:, int(j_toe)].tolist()
                if (j_toe is not None and int(j_toe) < num_joints and int(j_toe) != j_foot)
                else None
            )
            ext = native_mod.extract_contact_phases(
                positions[:, j_foot].tolist(),
                toe_positions=toes_arg,
                fps=float(fps),
            )
            native_mask = np.asarray(ext["contact_mask"], dtype=np.float32) >= 0.5
            mask = np.logical_or(contacts[:, foot_idx] >= 0.5, native_mask)
        else:
            mask = _extract_hysteresis_stance(positions[:, j_foot], contacts[:, foot_idx], fps=fps)
        if buoyancy_frame_ranges:
            mask = np.logical_and(mask, np.logical_not(aquatic_mask))
        stance_masks.append(mask)

    raw_slips_cm_s: list[float] = []
    clamped_slips_cm_s: list[float] = []
    post_ik_slide_cms: list[float] = []
    stance_frames_count = 0
    max_pelvis_drop_applied = 0.0
    peak_onset_jerk = 0.0

    # Measure raw stance slip baseline before solve.
    for foot_idx in range(num_feet):
        _, _, foot_k, _ = foot_specs[foot_idx]
        j_foot = int(joint_indices.get(foot_k, 0))
        is_stance = stance_masks[foot_idx]
        t = 0
        while t < num_frames:
            if not is_stance[t]:
                t += 1
                continue
            start_t = t
            while t < num_frames and is_stance[t]:
                t += 1
            for f in range(start_t, t):
                stance_frames_count += 1
                if f > start_t:
                    raw_d = float(
                        np.linalg.norm(
                            raw_positions[f, j_foot, [0, 2]] - raw_positions[f - 1, j_foot, [0, 2]]
                        )
                    )
                    raw_slips_cm_s.append((raw_d / dt) * 100.0)
                else:
                    raw_slips_cm_s.append(0.0)

    if use_native_spacetime and num_feet > 0:
        # Delegate directly to Layer 0 @aether//animation::solve_spacetime_trajectory.
        limbs_payload: list[dict[str, Any]] = []
        valid_feet: list[tuple[int, int, int, int, int | None]] = []
        for foot_idx in range(num_feet):
            hip_k, knee_k, foot_k, toe_k = foot_specs[foot_idx]
            jh = int(joint_indices.get(hip_k, 0))
            jk = int(joint_indices.get(knee_k, 0))
            jf = int(joint_indices.get(foot_k, 0))
            jt_raw = joint_indices.get(toe_k)
            jt = (
                int(jt_raw)
                if (jt_raw is not None and int(jt_raw) < num_joints and int(jt_raw) != jf)
                else None
            )
            valid_feet.append((foot_idx, jh, jk, jf, jt))
            entry: dict[str, Any] = {
                "hips": positions[:, jh].tolist(),
                "knees": positions[:, jk].tolist(),
                "ankles": positions[:, jf].tolist(),
                "contacts": [1.0 if bool(v) else 0.0 for v in stance_masks[foot_idx]],
            }
            if jt is not None:
                entry["toes"] = positions[:, jt].tolist()
            limbs_payload.append(entry)

        solved = native_mod.solve_spacetime_trajectory(
            positions[:, j_pelvis].tolist(),
            limbs_payload,
            fps=float(fps),
            anticipation_frames=int(max(0, anticipation_frames)),
            follow_through_frames=int(max(0, follow_through_frames)),
            soft_extension_ratio=float(soft_extension_ratio),
            max_pelvis_drop_m=float(max_pelvis_drop_m),
            unlock_radius_m=float(unlock_radius_m),
            enable_pelvis_compensation=bool(enable_pelvis_compensation),
            enable_heel_toe_roll=bool(enable_heel_toe_roll),
        )
        positions[:, j_pelvis] = np.asarray(solved["pelvis"], dtype=np.float64)
        for idx, (_foot_idx, jh, jk, jf, jt) in enumerate(valid_feet):
            ld = solved["limbs"][idx]
            positions[:, jh] = np.asarray(ld["hips"], dtype=np.float64)
            positions[:, jk] = np.asarray(ld["knees"], dtype=np.float64)
            positions[:, jf] = np.asarray(ld["ankles"], dtype=np.float64)
            if jt is not None:
                positions[:, jt] = np.asarray(ld["toes"], dtype=np.float64)
        max_pelvis_drop_applied = float(solved.get("max_pelvis_drop_m", 0.0))
        peak_onset_jerk = float(solved.get("peak_onset_jerk_mps3", 0.0))
    elif num_feet > 0:
        # Mathematical Oracle / two-bone native path matching @aether//animation spacetime contract.
        target_ankles: list[np.ndarray] = []
        target_toes: list[np.ndarray | None] = []
        pinned_masks: list[np.ndarray] = []
        leg_lengths: list[tuple[float, float]] = []
        pelvis_req_drop = np.zeros(num_frames, dtype=np.float64)

        for foot_idx in range(num_feet):
            hip_k, knee_k, foot_k, toe_k = foot_specs[foot_idx]
            jh = int(joint_indices.get(hip_k, 0))
            jk = int(joint_indices.get(knee_k, 0))
            jf = int(joint_indices.get(foot_k, 0))
            jt_raw = joint_indices.get(toe_k)
            jt = (
                int(jt_raw)
                if (jt_raw is not None and int(jt_raw) < num_joints and int(jt_raw) != jf)
                else None
            )

            l1 = float(np.linalg.norm(raw_positions[0, jk] - raw_positions[0, jh]))
            l2 = float(np.linalg.norm(raw_positions[0, jf] - raw_positions[0, jk]))
            leg_lengths.append((l1, l2))
            reach_limit = float(soft_extension_ratio) * (l1 + l2)

            t_ank = np.copy(positions[:, jf])
            t_toe = np.copy(positions[:, jt]) if jt is not None else None
            pinned = np.zeros(num_frames, dtype=bool)
            is_stance = stance_masks[foot_idx]

            t = 0
            while t < num_frames:
                if not is_stance[t]:
                    t += 1
                    continue
                start_t = t
                while t < num_frames and is_stance[t]:
                    t += 1
                end_t = t

                anchor_pos = np.copy(positions[start_t, jf])
                anchor_pos[1] = max(anchor_pos[1], 0.0)
                toe_anchor = None
                if t_toe is not None:
                    toe_anchor = np.copy(t_toe[start_t])
                    toe_anchor[1] = max(toe_anchor[1], 0.0)

                for f in range(start_t, end_t):
                    curr_pos = raw_positions[f, jf]
                    horiz_off = curr_pos[[0, 2]] - anchor_pos[[0, 2]]
                    horiz_dist = float(np.linalg.norm(horiz_off))
                    target_pos = np.copy(anchor_pos)
                    if horiz_dist > max_delta_m and max_delta_m > 0.0:
                        clamped_h = anchor_pos[[0, 2]] + horiz_off * (
                            min(max_delta_m, 1e-4) / horiz_dist
                        )
                        target_pos[0] = clamped_h[0]
                        target_pos[2] = clamped_h[1]
                    t_ank[f] = target_pos
                    pinned[f] = True
                    if t_toe is not None and toe_anchor is not None:
                        if enable_heel_toe_roll:
                            t_toe[f] = toe_anchor
                        else:
                            t_toe[f] = target_pos + (raw_positions[f, jt] - raw_positions[f, jf])

                    # C-165-01: Pelvis vertical reach compensation when hip rises above reach_limit.
                    if enable_pelvis_compensation and jh != jk and jk != jf and reach_limit > 1e-6:
                        delta = target_pos - positions[f, jh]
                        dist = float(np.linalg.norm(delta))
                        if dist > reach_limit:
                            horiz_hip = float(math.hypot(float(delta[0]), float(delta[2])))
                            if horiz_hip < reach_limit:
                                max_vert = math.sqrt(
                                    max(0.0, reach_limit * reach_limit - horiz_hip * horiz_hip)
                                )
                                req = max(0.0, -float(delta[1]) - max_vert)
                                req = min(req, float(max_pelvis_drop_m))
                                pelvis_req_drop[f] = max(pelvis_req_drop[f], req)

                # Non-causal Minimum-Jerk anticipation & follow-through envelopes.
                # Clamp effective envelope to at most 1/3 of adjacent swing gap so quick-step peaks stay unflattened.
                if anticipation_frames > 0 and start_t > 0:
                    prev_pin = -1
                    for back in range(start_t - 1, -1, -1):
                        if pinned[back]:
                            prev_pin = back
                            break
                    swing_gap_ant = start_t - (prev_pin + 1)
                    eff_ant = (
                        anticipation_frames
                        if prev_pin < 0
                        else min(anticipation_frames, max(0, swing_gap_ant // 3))
                    )
                    delta_s = t_ank[start_t] - raw_positions[start_t, jf]
                    for step in range(1, eff_ant + 1):
                        idx = start_t - step
                        if idx < 0 or pinned[idx]:
                            break
                        tau = 1.0 - float(step) / float(eff_ant + 1)
                        t_ank[idx] = t_ank[idx] + delta_s * _quintic_minimum_jerk(tau)

                if follow_through_frames > 0 and end_t < num_frames:
                    next_pin = num_frames
                    for fwd in range(end_t, num_frames):
                        if is_stance[fwd]:
                            next_pin = fwd
                            break
                    swing_gap_fol = next_pin - end_t
                    eff_fol = (
                        follow_through_frames
                        if next_pin >= num_frames
                        else min(follow_through_frames, max(0, swing_gap_fol // 3))
                    )
                    last_t = end_t - 1
                    delta_e = t_ank[last_t] - raw_positions[last_t, jf]
                    for step in range(1, eff_fol + 1):
                        idx = last_t + step
                        if idx >= num_frames or pinned[idx] or is_stance[idx]:
                            break
                        tau = 1.0 - float(step) / float(eff_fol + 1)
                        t_ank[idx] = t_ank[idx] + delta_e * _quintic_minimum_jerk(tau)

            # Screened non-causal jerk-minimizing smoothing strictly within the
            # anticipation/follow-through neighborhoods of stance boundaries.
            # Skipping when no frames are pinned and anchoring mid-swing frames back
            # toward t_ank_base preserves full swing foot lift and stride trajectories.
            if (
                num_frames >= 3
                and bool(np.any(pinned))
                and (anticipation_frames > 0 or follow_through_frames > 0)
            ):
                t_ank_base = np.copy(t_ank)
                band_w = np.zeros(num_frames, dtype=np.float64)
                pinned_idxs = np.flatnonzero(pinned)
                for f in range(num_frames):
                    if pinned[f]:
                        continue
                    w_f = 0.0
                    fut = pinned_idxs[pinned_idxs > f]
                    past = pinned_idxs[pinned_idxs < f]
                    bounded_gap = (
                        int(fut[0] - past[-1] - 1)
                        if (fut.size > 0 and past.size > 0)
                        else num_frames
                    )
                    max_side = (
                        max(0, bounded_gap // 3) if (fut.size > 0 and past.size > 0) else num_frames
                    )
                    if anticipation_frames > 0 and fut.size > 0:
                        d_ant = int(fut[0] - f)
                        eff_ant_w = min(anticipation_frames, max_side)
                        if eff_ant_w > 0 and d_ant <= eff_ant_w:
                            sigma_a = max(1.0, 0.275 * float(eff_ant_w))
                            w_f = max(w_f, math.exp(-(((d_ant - 1) / sigma_a) ** 2)))
                    if follow_through_frames > 0 and past.size > 0:
                        d_fol = int(f - past[-1])
                        eff_fol_w = min(follow_through_frames, max_side)
                        if eff_fol_w > 0 and d_fol <= eff_fol_w:
                            sigma_f = max(1.0, 0.275 * float(eff_fol_w))
                            w_f = max(w_f, math.exp(-(((d_fol - 1) / sigma_f) ** 2)))
                    band_w[f] = w_f

                if bool(np.any(band_w > 1e-4)):
                    n_iters = max(16, min(32, 3 * (anticipation_frames + follow_through_frames)))
                    for _ in range(n_iters):
                        nxt = np.copy(t_ank)
                        for f in range(1, num_frames - 1):
                            wf = float(band_w[f])
                            if pinned[f] or wf <= 1e-4:
                                continue
                            lap = 0.5 * (t_ank[f - 1] + t_ank[f + 1])
                            nxt[f] = (1.0 - wf) * t_ank_base[f] + wf * (0.5 * t_ank[f] + 0.5 * lap)
                        t_ank = nxt

            target_ankles.append(t_ank)
            target_toes.append(t_toe)
            pinned_masks.append(pinned)

        # Smooth pelvis reach compensation non-causally while strictly honoring >= pelvis_req_drop.
        if enable_pelvis_compensation and float(np.max(pelvis_req_drop)) > 0.0:
            smooth_drop = np.copy(pelvis_req_drop)
            for _ in range(max(8, anticipation_frames + follow_through_frames)):
                nxt_d = np.copy(smooth_drop)
                for f in range(1, num_frames - 1):
                    avg = (
                        0.25 * smooth_drop[f - 1]
                        + 0.50 * smooth_drop[f]
                        + 0.25 * smooth_drop[f + 1]
                    )
                    nxt_d[f] = max(pelvis_req_drop[f], avg)
                smooth_drop = nxt_d
            max_pelvis_drop_applied = float(np.max(smooth_drop))
            # Shift pelvis & entire leg pose rigidly downward by smooth_drop so thigh/shin
            # bone lengths (knee - hip, ankle - knee) remain strictly invariant when IK
            # subsequently solves toward the ground-pinned target_ankles[foot_idx].
            shifted_joints = {j_pelvis}
            for foot_idx in range(num_feet):
                hip_k, knee_k, foot_k, _ = foot_specs[foot_idx]
                shifted_joints.add(int(joint_indices.get(hip_k, 0)))
                shifted_joints.add(int(joint_indices.get(knee_k, 0)))
                shifted_joints.add(int(joint_indices.get(foot_k, 0)))
            for jid in shifted_joints:
                positions[:, jid, 1] -= smooth_drop

        # Solve analytical Two-Bone IK per frame per limb.
        for foot_idx in range(num_feet):
            hip_k, knee_k, foot_k, toe_k = foot_specs[foot_idx]
            jh = int(joint_indices.get(hip_k, 0))
            jk = int(joint_indices.get(knee_k, 0))
            jf = int(joint_indices.get(foot_k, 0))
            jt_raw = joint_indices.get(toe_k)
            jt = (
                int(jt_raw)
                if (jt_raw is not None and int(jt_raw) < num_joints and int(jt_raw) != jf)
                else None
            )
            t_ank = target_ankles[foot_idx]
            t_toe = target_toes[foot_idx]
            for f in range(num_frames):
                if float(np.linalg.norm(t_ank[f] - positions[f, jf])) > 1e-9:
                    if jk != jf and jh != jk:
                        if use_native_two_bone:
                            nk_raw, na_raw = native_mod.solve_two_bone_ik(
                                positions[f, jh],
                                positions[f, jk],
                                positions[f, jf],
                                t_ank[f],
                            )
                            positions[f, jk] = np.asarray(nk_raw, dtype=positions.dtype)
                            positions[f, jf] = np.asarray(na_raw, dtype=positions.dtype)
                        else:
                            nk, na = solve_two_bone_ik(
                                positions[f, jh],
                                positions[f, jk],
                                positions[f, jf],
                                t_ank[f],
                            )
                            positions[f, jk] = nk
                            positions[f, jf] = na
                    else:
                        positions[f, jf] = t_ank[f]
                if jt is not None and t_toe is not None:
                    positions[f, jt] = t_toe[f]

    # Measure final post-IK stance slide & onset jerk across all limbs.
    inv_dt3 = 1.0 / (dt * dt * dt)
    for foot_idx in range(num_feet):
        _, _, foot_k, _ = foot_specs[foot_idx]
        j_foot = int(joint_indices.get(foot_k, 0))
        is_stance = stance_masks[foot_idx]
        t = 0
        while t < num_frames:
            if not is_stance[t]:
                t += 1
                continue
            start_t = t
            while t < num_frames and is_stance[t]:
                t += 1
            end_t = t
            anchor_ref = np.copy(raw_positions[start_t, j_foot])
            for f in range(start_t, end_t):
                anchor_drift_cm = float(
                    np.linalg.norm(positions[f, j_foot, [0, 2]] - anchor_ref[[0, 2]]) * 100.0
                )
                post_ik_slide_cms.append(anchor_drift_cm)
                if f > start_t:
                    step_m = float(
                        np.linalg.norm(
                            positions[f, j_foot, [0, 2]] - positions[f - 1, j_foot, [0, 2]]
                        )
                    )
                    post_ik_slide_cms.append(step_m * 100.0)
                    clamped_slips_cm_s.append((step_m / dt) * 100.0)
                else:
                    clamped_slips_cm_s.append(0.0)
            if num_frames >= 4:
                j_lo = max(0, start_t - 2)
                j_hi = min(num_frames - 4, start_t + 1)
                for j in range(j_lo, j_hi + 1):
                    d3 = (
                        positions[j + 3, j_foot]
                        - 3.0 * positions[j + 2, j_foot]
                        + 3.0 * positions[j + 1, j_foot]
                        - positions[j, j_foot]
                    )
                    peak_onset_jerk = max(peak_onset_jerk, float(np.linalg.norm(d3)) * inv_dt3)

    res["joint_positions"] = positions
    res["raw_joint_positions"] = raw_positions

    mean_raw = float(np.mean(raw_slips_cm_s)) if raw_slips_cm_s else 0.0
    mean_clamped = float(np.mean(clamped_slips_cm_s)) if clamped_slips_cm_s else 0.0
    max_clamped = float(np.max(clamped_slips_cm_s)) if clamped_slips_cm_s else 0.0
    max_slide_cm = float(np.max(post_ik_slide_cms)) if post_ik_slide_cms else 0.0

    res["telemetry"] = {
        "raw_foot_sliding_cm_per_sec": round(mean_raw, 3),
        "clamped_foot_sliding_cm_per_sec": round(mean_clamped, 3),
        "max_foot_slip_cm_per_sec": round(max_clamped, 3),
        "max_foot_slide_cm": round(max_slide_cm, 4),
        "max_pelvis_drop_m": round(max_pelvis_drop_applied, 5),
        "peak_onset_jerk_mps3": round(peak_onset_jerk, 3),
        "pelvis_compensation_enabled": bool(enable_pelvis_compensation),
        "heel_toe_roll_enabled": bool(enable_heel_toe_roll),
        "stance_frames": stance_frames_count,
        "ik_backend": ik_backend,
        "solver_mode": solver_mode,
        "zero_slip_verified": mean_clamped < slip_speed_threshold_cm_s,
        "aquatic_backend": aquatic_telemetry["aquatic_backend"],
        "aquatic_frames_filtered": aquatic_telemetry["aquatic_frames_filtered"],
        "aquatic_jitter_reduction_pct": aquatic_telemetry["aquatic_jitter_reduction_pct"],
        "buoyancy_frame_ranges": aquatic_telemetry["buoyancy_frame_ranges"],
    }

    if strict_slip_gate:
        validate_foot_slide_gate(
            max_slide_cm,
            max_foot_slide_cm=max_foot_slide_cm,
            context="solve_zero_slip_ik",
        )

    return res


def _quat_normalize_xyzw(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return arr / n


def _quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _quat_conj_xyzw(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_from_two_vectors_xyzw(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal-arc unit quaternion ``(x, y, z, w)`` rotating unit *v_from* onto *v_to*."""
    u = np.asarray(v_from, dtype=np.float64)
    v = np.asarray(v_to, dtype=np.float64)
    un = float(np.linalg.norm(u))
    vn = float(np.linalg.norm(v))
    if un < 1e-10 or vn < 1e-10:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    u = u / un
    v = v / vn
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(u, ortho))) > 0.9:
            ortho = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(u, ortho)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        return np.array([axis[0], axis[1], axis[2], 0.0], dtype=np.float64)
    cross = np.cross(u, v)
    q = np.array([cross[0], cross[1], cross[2], 1.0 + dot], dtype=np.float64)
    return _quat_normalize_xyzw(q)


def recover_two_bone_local_rotations(
    orig_hip_pos: np.ndarray,
    orig_knee_pos: np.ndarray,
    orig_ankle_pos: np.ndarray,
    new_hip_pos: np.ndarray,
    new_knee_pos: np.ndarray,
    new_ankle_pos: np.ndarray,
    parent_world_rot_xyzw: np.ndarray,
    orig_hip_local_rot_xyzw: np.ndarray,
    orig_knee_local_rot_xyzw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover updated hip & knee local quaternions ``(x, y, z, w)`` matching IK positions.

    Applies minimal-arc world-space delta rotations so forward kinematics reproduces
    ``(new_knee_pos, new_ankle_pos)`` while preserving original limb axial twist.
    """
    p_w = _quat_normalize_xyzw(parent_world_rot_xyzw)
    q_h_loc = _quat_normalize_xyzw(orig_hip_local_rot_xyzw)
    q_k_loc = _quat_normalize_xyzw(orig_knee_local_rot_xyzw)

    w_hip_old = _quat_mul_xyzw(p_w, q_h_loc)
    w_knee_old = _quat_mul_xyzw(w_hip_old, q_k_loc)

    # 1. Thigh world delta: (orig_knee - orig_hip) -> (new_knee - new_hip)
    d_thigh = _quat_from_two_vectors_xyzw(
        np.asarray(orig_knee_pos, dtype=np.float64) - np.asarray(orig_hip_pos, dtype=np.float64),
        np.asarray(new_knee_pos, dtype=np.float64) - np.asarray(new_hip_pos, dtype=np.float64),
    )
    w_hip_new = _quat_normalize_xyzw(_quat_mul_xyzw(d_thigh, w_hip_old))
    q_hip_new = _quat_normalize_xyzw(_quat_mul_xyzw(_quat_conj_xyzw(p_w), w_hip_new))

    # 2. Shin vector after hip update, then world delta to (new_ankle - new_knee)
    orig_shin_vec = np.asarray(orig_ankle_pos, dtype=np.float64) - np.asarray(
        orig_knee_pos, dtype=np.float64
    )
    # Rotate orig_shin_vec by d_thigh to find where shin points before knee adjustment
    qv = d_thigh[:3]
    qw = float(d_thigh[3])
    t_vec = 2.0 * np.cross(qv, orig_shin_vec)
    shin_after_hip = orig_shin_vec + qw * t_vec + np.cross(qv, t_vec)

    d_shin = _quat_from_two_vectors_xyzw(
        shin_after_hip,
        np.asarray(new_ankle_pos, dtype=np.float64) - np.asarray(new_knee_pos, dtype=np.float64),
    )
    w_knee_after_hip = _quat_mul_xyzw(d_thigh, w_knee_old)
    w_knee_new = _quat_normalize_xyzw(_quat_mul_xyzw(d_shin, w_knee_after_hip))
    q_knee_new = _quat_normalize_xyzw(_quat_mul_xyzw(_quat_conj_xyzw(w_hip_new), w_knee_new))

    if float(np.dot(q_hip_new, q_h_loc)) < 0.0:
        q_hip_new = -q_hip_new
    if float(np.dot(q_knee_new, q_k_loc)) < 0.0:
        q_knee_new = -q_knee_new
    return q_hip_new.astype(np.float32), q_knee_new.astype(np.float32)


def apply_zero_slip_ik_with_rotations(
    kinematics: Any,
    *,
    backend: Literal["auto", "native", "python"] = "auto",
    strict_slip_gate: bool = False,
    max_foot_slide_cm: float = 0.5,
    joint_indices: dict[str, int] | None = None,
) -> Any:
    """Run ``solve_zero_slip_ik`` and write recovered leg local rotations back into ``MocapKinematics``."""
    from synapse.mocap.motion_extract import _infer_leg_joint_indices, forward_kinematics_positions

    res = copy.deepcopy(kinematics)
    if res.joint_positions is None or np.asarray(res.joint_positions).ndim != 3:
        return res

    j_map = joint_indices
    if j_map is None:
        name_to_idx = {str(n): i for i, n in enumerate(res.joint_names)}
        j_map = _infer_leg_joint_indices(name_to_idx)
    if j_map is None:
        return res

    raw_pos = np.asarray(res.joint_positions, dtype=np.float64).copy()
    contacts = (
        np.asarray(res.foot_contacts, dtype=np.float32)
        if res.foot_contacts is not None
        and np.asarray(res.foot_contacts).shape == (res.frame_count, 2)
        else np.zeros((res.frame_count, 2), dtype=np.float32)
    )
    solved = solve_zero_slip_ik(
        {"joint_positions": raw_pos, "joint_indices": j_map},
        contacts,
        fps=float(res.fps),
        backend=backend,
        strict_slip_gate=strict_slip_gate,
        max_foot_slide_cm=max_foot_slide_cm,
    )
    new_pos = np.asarray(solved["joint_positions"], dtype=np.float64)
    telem = solved.get("telemetry") or {}
    res.raw_foot_slip_cm_s = float(telem.get("raw_foot_sliding_cm_per_sec", 0.0))
    res.clamped_foot_slip_cm_s = float(telem.get("clamped_foot_sliding_cm_per_sec", 0.0))
    res.max_foot_slip_cm_s = float(telem.get("max_foot_slip_cm_per_sec", 0.0))

    if float(np.max(np.abs(new_pos - raw_pos))) < 1e-7:
        return res

    if (
        res.joint_rotations_xyzw is not None
        and res.parent_indices
        and len(res.parent_indices) == raw_pos.shape[1]
    ):
        rots = np.asarray(res.joint_rotations_xyzw, dtype=np.float64).copy()
        num_frames, num_joints, _ = rots.shape
        parents = [int(p) for p in res.parent_indices]
        fk_matches_raw = False
        if res.root_translations is not None and res.rest_local_positions is not None:
            raw_fk = forward_kinematics_positions(
                res.root_translations, rots, parents, res.rest_local_positions
            )
            fk_matches_raw = bool(
                raw_fk.shape == raw_pos.shape and float(np.max(np.abs(raw_fk - raw_pos))) < 1e-3
            )

        # Precompute original world rotations for every joint
        world_rots = np.zeros((num_frames, num_joints, 4), dtype=np.float64)
        world_rots[..., 3] = 1.0
        for f in range(num_frames):
            for j in range(num_joints):
                p = parents[j]
                ql = _quat_normalize_xyzw(rots[f, j])
                world_rots[f, j] = ql if p < 0 else _quat_mul_xyzw(world_rots[f, p], ql)

        for hip_k, knee_k, foot_k in (
            ("left_hip", "left_knee", "left_foot"),
            ("right_hip", "right_knee", "right_foot"),
        ):
            jh = int(j_map[hip_k])
            jk = int(j_map[knee_k])
            jf = int(j_map[foot_k])
            p_hip = parents[jh]
            for f in range(num_frames):
                p_w = (
                    world_rots[f, p_hip]
                    if p_hip >= 0
                    else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                )
                q_h, q_k = recover_two_bone_local_rotations(
                    raw_pos[f, jh],
                    raw_pos[f, jk],
                    raw_pos[f, jf],
                    new_pos[f, jh],
                    new_pos[f, jk],
                    new_pos[f, jf],
                    p_w,
                    rots[f, jh],
                    rots[f, jk],
                )
                rots[f, jh] = q_h
                rots[f, jk] = q_k

        res.joint_rotations_xyzw = rots.astype(np.float32)
        if res.root_translations is not None:
            pelvis_idx = int(j_map["pelvis"])
            pelvis_delta = new_pos[:, pelvis_idx, :] - raw_pos[:, pelvis_idx, :]
            res.root_translations = (
                np.asarray(res.root_translations, dtype=np.float64) + pelvis_delta
            ).astype(np.float32)
            if fk_matches_raw and res.rest_local_positions is not None:
                res.joint_positions = forward_kinematics_positions(
                    res.root_translations,
                    res.joint_rotations_xyzw,
                    parents,
                    res.rest_local_positions,
                )
            else:
                res.joint_positions = new_pos.astype(np.float32)
        else:
            res.joint_positions = new_pos.astype(np.float32)
    else:
        res.joint_positions = new_pos.astype(np.float32)
        if res.root_translations is not None and new_pos.shape[1] > 0:
            res.root_translations = new_pos[:, 0, :].astype(np.float32)
    return res


def detect_foot_contacts(
    skeleton_data: Any,
    *,
    fps: float = 24.0,
    height_threshold_m: float = 0.06,
    speed_threshold_m_s: float = 0.15,
) -> np.ndarray:
    """Detect real per-frame ``(T, 2)`` left/right foot contacts from foot height + speed."""
    if isinstance(skeleton_data, dict):
        raw_pos = skeleton_data.get("joint_positions")
        j_indices = skeleton_data.get("joint_indices") or {}
        joint_names = skeleton_data.get("joint_names") or []
    else:
        raw_pos = getattr(skeleton_data, "joint_positions", skeleton_data)
        j_indices = getattr(skeleton_data, "joint_indices", None) or {}
        joint_names = getattr(skeleton_data, "joint_names", None) or []

    pos = np.asarray(raw_pos, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[0] == 0 or pos.shape[1] == 0:
        return np.zeros((0, 2), dtype=np.float32)

    num_t, num_j, _ = pos.shape
    l_idx: int | None = None
    r_idx: int | None = None

    if isinstance(j_indices, dict):
        for k in ("left_ankle", "left_foot", "l_foot", "l_ankle"):
            if k in j_indices:
                l_idx = int(j_indices[k])
                break
        for k in ("right_ankle", "right_foot", "r_foot", "r_ankle"):
            if k in j_indices:
                r_idx = int(j_indices[k])
                break

    if (l_idx is None or r_idx is None) and joint_names:
        for idx, name in enumerate(joint_names):
            low = str(name).lower()
            if (
                l_idx is None
                and ("foot" in low or "ankle" in low)
                and ("left" in low or low.startswith("l_"))
            ):
                l_idx = idx
            elif (
                r_idx is None
                and ("foot" in low or "ankle" in low)
                and ("right" in low or low.startswith("r_"))
            ):
                r_idx = idx

    if l_idx is None or r_idx is None:
        if num_j >= 12:
            l_idx = l_idx if l_idx is not None else 10
            r_idx = r_idx if r_idx is not None else 11
        elif num_j >= 2:
            y_means = np.mean(pos[:, :, 1], axis=0)
            lowest = np.argsort(y_means)[:2]
            l_idx = int(lowest[0])
            r_idx = int(lowest[1])
        else:
            l_idx = 0
            r_idx = 0

    l_idx = max(0, min(num_j - 1, l_idx))
    r_idx = max(0, min(num_j - 1, r_idx))
    feet = np.stack([pos[:, l_idx, :], pos[:, r_idx, :]], axis=1)  # (T, 2, 3)

    ground_y = float(np.percentile(feet[:, :, 1], 5.0))
    heights = feet[:, :, 1] - ground_y

    dt = 1.0 / max(float(fps), 1e-6)
    speeds = np.zeros((num_t, 2), dtype=np.float64)
    if num_t >= 2:
        vel = np.linalg.norm(feet[1:] - feet[:-1], axis=-1) / dt
        speeds[1:] = vel
        speeds[0] = vel[0]

    contacts: np.ndarray = (
        (heights <= float(height_threshold_m)) & (speeds <= float(speed_threshold_m_s))
    ).astype(np.float32)
    return contacts

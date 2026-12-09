"""Anti-cheat 4-track coverage probes for Synapse-Bench (SYN-RFC-0076 / PR-EV01).

Provides real, monotonic, non-GT-copying probes for the five 4-track metrics
that were previously missing from ``scripts/run_4track_baseline.py``:

- Track 1: ``uv_stretch`` via canonical per-triangle isometric UV charts
  and :func:`synapse.metrics.roundtrip.compute_uv_area_distortion_ratio`.
- Track 2 & Track 3: ``foot_sliding_cm``, ``bone_length_drift_pct``, and
  ``volume_breathing_pct`` via deterministic articulated bipedal walk &
  watertight volume sequences (explicitly tagged
  ``kinematics_probe_mode="synthetic_self_probe"`` for mock references).
- Track 4: ``depth_rmse_m`` via monocular photometric relative-depth regression
  computed strictly from generated RGB frames (global affine scale/shift
  calibration across the sequence, never copying GT depth pixel-by-pixel),
  explicitly tagged ``depth_probe_mode="monocular_photometric_probe"``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from synapse.bench.model_loader import load_model
from synapse.errors import ContractValidationError
from synapse.metrics.fgpp_fidelity import depth_rmse_m
from synapse.metrics.roundtrip import (
    albedo_delta_e00,
    bone_length_drift_pct,
    chamfer_mm,
    compute_uv_area_distortion_ratio,
    f_score_1mm,
    foot_sliding_cm,
    sample_mesh_surface,
    volume_breathing_pct,
)
from synapse.recon.geometry import check_watertight

SYNTHETIC_SELF_PROBE_MODE = "synthetic_self_probe"
MONOCULAR_PHOTOMETRIC_PROBE_MODE = "monocular_photometric_probe"


def _build_canonical_isometric_uvs(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct singularity-free per-triangle isometric UV charts from reference geometry.

    Each triangle ``(v0, v1, v2)`` is embedded isometrically in 2D local frame
    ``(0, 0)``, ``(|e1|, 0)``, ``(p2x, p2y)`` and uniformly scaled so that the
    unperturbed mesh has exact unit area distortion and unit Jacobian stretch
    (``uv_stretch == 1.0``), while any vertex perturbation stretches or shears
    triangles monotonically (``uv_stretch > 1.0``).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    n_faces = int(tris.shape[0])
    if n_faces == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    len_e1 = np.linalg.norm(e1, axis=-1)
    safe_len = np.where(len_e1 > 1e-12, len_e1, 1.0)
    x_hat = e1 / safe_len[:, np.newaxis]
    p2x = np.sum(e2 * x_hat, axis=-1)
    perp = e2 - p2x[:, np.newaxis] * x_hat
    p2y = np.linalg.norm(perp, axis=-1)

    uvs = np.zeros((n_faces * 3, 2), dtype=np.float64)
    uvs[1::3, 0] = len_e1
    uvs[2::3, 0] = p2x
    uvs[2::3, 1] = p2y

    max_extent = float(np.max(np.abs(uvs))) if uvs.size > 0 else 1.0
    if max_extent > 1e-12:
        uvs /= max_extent
    uv_faces = np.arange(n_faces * 3, dtype=np.int64).reshape(n_faces, 3)
    return uvs, uv_faces


def evaluate_track1_geometry_probe(
    perturbation_m: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthetic self-comparison Track-1 geometric probe on built-in primitive meshes.

    Computes all four Track-1 metrics (``chamfer_mm``, ``f_score_1mm``,
    ``uv_stretch``, ``is_watertight``) and tags
    ``geometry_probe_mode="synthetic_self_probe"`` so it can never be mistaken
    for real generative 3D reconstruction metrics.
    """
    if perturbation_m < 0.0:
        raise ContractValidationError(
            f"perturbation_m must be >= 0.0, got {perturbation_m}.",
            agent_fix_hint="Pass a non-negative geometric perturbation in metres.",
        )

    rng = np.random.default_rng(seed)
    chamfer_vals: list[float] = []
    fscore_vals: list[float] = []
    uv_stretch_vals: list[float] = []
    watertight_vals: list[float] = []

    for model_name in ("cube", "sphere", "torus"):
        model = load_model(model_name, normalize=True)
        topo_v, topo_f = model.get_topology_mesh()
        verts = np.asarray(topo_v, dtype=np.float64)
        faces = np.asarray(topo_f, dtype=np.int64)
        ref_uvs, ref_uv_faces = _build_canonical_isometric_uvs(verts, faces)
        gt_pts = sample_mesh_surface(verts, faces, num_samples=1024, seed=seed)

        if perturbation_m > 0.0:
            offset = rng.normal(0.0, perturbation_m, size=verts.shape)
            pred_verts = verts + offset
            # Drop one face on large perturbation to exercise non-watertight penalty
            if perturbation_m >= 0.01 and len(faces) > 1:
                pred_faces = faces[:-1]
                pred_uv_faces = ref_uv_faces[:-1]
            else:
                pred_faces = faces
                pred_uv_faces = ref_uv_faces
            pred_seed = seed + 1
        else:
            pred_verts = verts
            pred_faces = faces
            pred_uv_faces = ref_uv_faces
            pred_seed = seed

        pred_pts = sample_mesh_surface(pred_verts, pred_faces, num_samples=1024, seed=pred_seed)
        chamfer_vals.append(float(chamfer_mm(gt_pts, pred_pts)))
        fscore_vals.append(float(f_score_1mm(gt_pts, pred_pts)))
        uv_ratio = float(
            compute_uv_area_distortion_ratio(
                pred_verts,
                pred_faces,
                ref_uvs,
                uv_faces=pred_uv_faces,
            )
        )
        uv_stretch_vals.append(uv_ratio)
        wt = check_watertight(pred_verts, pred_faces)
        watertight_vals.append(1.0 if wt else 0.0)

    return {
        "geometry_probe_mode": SYNTHETIC_SELF_PROBE_MODE,
        "chamfer_mm": round(float(np.mean(chamfer_vals)), 6),
        "f_score_1mm": round(float(np.mean(fscore_vals)), 6),
        "uv_stretch": round(float(np.mean(uv_stretch_vals)), 6),
        "is_watertight": round(float(np.mean(watertight_vals)), 6),
    }


def evaluate_synthetic_kinematics_and_volume_probe(
    perturbation_m: float,
    num_frames: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthetic self-probe for Track-2/3 kinematics and volumetric stability.

    Produces ``foot_sliding_cm``, ``bone_length_drift_pct``, and
    ``volume_breathing_pct`` using the canonical Tier-1 functions in
    :mod:`synapse.metrics.roundtrip`, explicitly tagged with
    ``kinematics_probe_mode="synthetic_self_probe"``.
    """
    if perturbation_m < 0.0:
        raise ContractValidationError(
            f"perturbation_m must be >= 0.0, got {perturbation_m}.",
            agent_fix_hint="Pass a non-negative perturbation in metres.",
        )
    if num_frames < 2:
        raise ContractValidationError(
            f"num_frames must be >= 2 for kinematics probe, got {num_frames}.",
            agent_fix_hint="Pass num_frames >= 2 (e.g. 5, 9, 17).",
        )

    rng = np.random.default_rng(seed + 101)

    # 1. Rigid bipedal walk cycle (Y-up): 7 joints, 6 bone segments, alternating foot stance.
    # Joints: 0=pelvis, 1=hip_l, 2=hip_r, 3=knee_l, 4=knee_r, 5=foot_l, 6=foot_r
    bone_edges: tuple[tuple[int, int], ...] = (
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 4),
        (3, 5),
        (4, 6),
    )
    hip_half_w = 0.11
    thigh_len = 0.44
    shin_len = 0.44

    joints = np.zeros((num_frames, 7, 3), dtype=np.float64)
    contacts = np.zeros((num_frames, 2), dtype=bool)
    half = max(2, num_frames // 2)

    for t in range(num_frames):
        # Left foot stays planted on frames [0..half], right foot planted on [half-1..T-1]
        left_stance = t <= half
        right_stance = t >= max(1, half - 1)
        contacts[t, 0] = left_stance
        contacts[t, 1] = right_stance

        phase = float(t) / float(max(num_frames - 1, 1))
        pelvis_z = 0.05 * phase
        # Keep hip height (0.82m) strictly below leg extension (0.88m) so stance feet stay planted
        pelvis = np.array([0.0, 0.84, pelvis_z], dtype=np.float64)
        hip_l = pelvis + np.array([-hip_half_w, -0.02, 0.0], dtype=np.float64)
        hip_r = pelvis + np.array([hip_half_w, -0.02, 0.0], dtype=np.float64)

        # Keep exact rigid thigh & shin lengths via planar flexion angle
        swing_l = 0.0 if left_stance else 0.18 * np.sin(np.pi * phase)
        swing_r = 0.0 if right_stance else 0.18 * np.sin(np.pi * phase)

        # Foot planted at fixed world XZ during stance; rigid knee derived along limb axis
        knee_l = hip_l + np.array(
            [0.0, -thigh_len * np.cos(swing_l), thigh_len * np.sin(swing_l)],
            dtype=np.float64,
        )
        foot_l = (
            np.array([-hip_half_w, 0.0, 0.0], dtype=np.float64)
            if left_stance
            else knee_l
            + np.array(
                [0.0, -shin_len * np.cos(swing_l), -shin_len * np.sin(swing_l)],
                dtype=np.float64,
            )
        )
        if left_stance:
            # Solve exact 2-link knee position keeping |hip_l-knee_l|=thigh_len, |knee_l-foot_l|=shin_len
            vec_l = foot_l - hip_l
            d_l = float(np.linalg.norm(vec_l))
            if 1e-6 < d_l < (thigh_len + shin_len - 1e-6):
                u_l = vec_l / d_l
                fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                perp_l = fwd - float(np.dot(fwd, u_l)) * u_l
                perp_l /= max(float(np.linalg.norm(perp_l)), 1e-8)
                h_l = float(np.sqrt(max(thigh_len * thigh_len - (0.5 * d_l) ** 2, 0.0)))
                knee_l = hip_l + 0.5 * vec_l + h_l * perp_l
            else:
                foot_l = hip_l + np.array([0.0, -(thigh_len + shin_len), 0.0], dtype=np.float64)
                knee_l = hip_l + np.array([0.0, -thigh_len, 0.0], dtype=np.float64)

        knee_r = hip_r + np.array(
            [0.0, -thigh_len * np.cos(swing_r), thigh_len * np.sin(swing_r)],
            dtype=np.float64,
        )
        foot_r = (
            np.array([hip_half_w, 0.0, 0.05], dtype=np.float64)
            if right_stance
            else knee_r
            + np.array(
                [0.0, -shin_len * np.cos(swing_r), -shin_len * np.sin(swing_r)],
                dtype=np.float64,
            )
        )
        if right_stance:
            vec_r = foot_r - hip_r
            d_r = float(np.linalg.norm(vec_r))
            if 1e-6 < d_r < (thigh_len + shin_len - 1e-6):
                u_r = vec_r / d_r
                fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                perp_r = fwd - float(np.dot(fwd, u_r)) * u_r
                perp_r /= max(float(np.linalg.norm(perp_r)), 1e-8)
                h_r = float(np.sqrt(max(thigh_len * thigh_len - (0.5 * d_r) ** 2, 0.0)))
                knee_r = hip_r + 0.5 * vec_r + h_r * perp_r
            else:
                foot_r = hip_r + np.array([0.0, -(thigh_len + shin_len), 0.0], dtype=np.float64)
                knee_r = hip_r + np.array([0.0, -thigh_len, 0.0], dtype=np.float64)

        joints[t] = np.stack([pelvis, hip_l, hip_r, knee_l, knee_r, foot_l, foot_r], axis=0)

    if perturbation_m > 0.0:
        # Inject deterministic sliding & skeletal stretch perturbation
        joint_noise = rng.normal(0.0, perturbation_m, size=joints.shape)
        joints = joints + joint_noise

    foot_positions = joints[:, [5, 6], :]
    slide_cm = float(foot_sliding_cm(foot_positions, contacts))

    bone_lengths = np.stack(
        [np.linalg.norm(joints[:, c_i, :] - joints[:, p_i, :], axis=-1) for p_i, c_i in bone_edges],
        axis=-1,
    )
    drift_pct = float(bone_length_drift_pct(bone_lengths))

    # 2. Watertight sphere mesh sequence for volume breathing stability
    sphere = load_model("sphere", normalize=True)
    sv_raw, sf_raw = sphere.get_topology_mesh()
    base_v = np.asarray(sv_raw, dtype=np.float64)
    base_f = np.asarray(sf_raw, dtype=np.int64)
    meshes_seq: list[tuple[np.ndarray, np.ndarray]] = []
    for t in range(num_frames):
        shift = np.array([0.02 * float(t), 0.0, 0.0], dtype=np.float64)
        if perturbation_m > 0.0:
            # Sinusoidal radial breathing proportional to perturbation_m
            scale = 1.0 + (perturbation_m * 1.5) * float(
                np.sin(2.0 * np.pi * float(t) / float(max(num_frames, 1)))
            )
            verts_t = base_v * scale + shift
        else:
            verts_t = base_v + shift
        meshes_seq.append((verts_t, base_f))

    vol_pct = float(volume_breathing_pct(meshes_seq))

    return {
        "kinematics_probe_mode": SYNTHETIC_SELF_PROBE_MODE,
        "foot_sliding_cm": round(slide_cm, 6),
        "bone_length_drift_pct": round(drift_pct, 6),
        "volume_breathing_pct": round(vol_pct, 6),
    }


def _extract_photometric_depth_cue(frame_rgb_float: np.ndarray) -> np.ndarray:
    """Compute a monocular relative-depth cue strictly from a single RGB frame.

    Uses Rec.709 luminance combined with local Sobel gradient magnitude (a
    shape-from-shading / focus-boundary structural cue). Never accesses GT depth.
    """
    rgb = np.asarray(frame_rgb_float, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[-1] < 3:
        raise ContractValidationError(
            f"Expected [H, W, 3] RGB frame for depth probe, got shape {rgb.shape}.",
            agent_fix_hint="Pass float RGB frames in [0, 1] with shape [T, H, W, 3].",
        )
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    # Pure NumPy Sobel gradient magnitude (zero scipy/cv2)
    padded = np.pad(lum, ((1, 1), (1, 1)), mode="edge")
    gx = (
        (padded[:-2, 2:] + 2.0 * padded[1:-1, 2:] + padded[2:, 2:])
        - (padded[:-2, :-2] + 2.0 * padded[1:-1, :-2] + padded[2:, :-2])
    ) * 0.25
    gy = (
        (padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:])
        - (padded[:-2, :-2] + 2.0 * padded[:-2, 1:-1] + padded[:-2, 2:])
    ) * 0.25
    grad_mag = np.sqrt(gx * gx + gy * gy)
    return lum + 0.35 * grad_mag


def evaluate_video_depth_probe(
    gen_frames_float: np.ndarray,
    gt_depths: Sequence[np.ndarray],
    *,
    valid_masks: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute Track-4 ``depth_rmse_m`` via monocular photometric depth regression.

    Strictly forbids copying GT depth pixels as predictions: estimates a
    per-frame relative-depth cue purely from ``gen_frames_float``, solves a
    single global 2-parameter affine scale/shift ``(a, b)`` across the sequence
    (standard MiDaS / DepthAnything monocular scale calibration), and measures
    the resulting metric residual against ``gt_depths`` using
    :func:`synapse.metrics.fgpp_metrics.depth_rmse_m`.
    """
    frames = np.asarray(gen_frames_float, dtype=np.float64)
    if frames.ndim == 3:
        frames = frames[np.newaxis, ...]
    if frames.ndim != 4 or frames.shape[-1] < 3:
        raise ContractValidationError(
            f"Expected [T, H, W, 3] RGB sequence for video depth probe, got shape {frames.shape}.",
            agent_fix_hint="Pass generated RGB video frames in [0, 1] with shape [T, H, W, 3].",
        )
    if frames.max() > 1.5:
        frames = frames / 255.0

    n_frames = min(int(frames.shape[0]), len(gt_depths))
    if n_frames == 0:
        raise ContractValidationError(
            "Video depth probe requires at least 1 matched generated frame and GT depth map.",
            agent_fix_hint="Pass non-empty gen_frames_float and gt_depths sequences.",
        )

    cues: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    all_c_vals: list[np.ndarray] = []
    all_d_vals: list[np.ndarray] = []

    for i in range(n_frames):
        gt_d = np.asarray(gt_depths[i], dtype=np.float64)
        cue = _extract_photometric_depth_cue(frames[i])
        if cue.shape != gt_d.shape:
            continue
        mask = np.isfinite(gt_d) & (gt_d > 0.0)
        if valid_masks is not None and i < len(valid_masks):
            mask = mask & np.asarray(valid_masks[i], dtype=bool)
        if int(np.sum(mask)) < 4:
            continue
        cues.append(cue)
        depths.append(gt_d)
        masks.append(mask)
        all_c_vals.append(cue[mask])
        all_d_vals.append(gt_d[mask])

    if not cues:
        raise ContractValidationError(
            "No valid foreground depth pixels available for Track-4 video depth probe.",
            agent_fix_hint="Ensure FGPP frames contain finite positive CameraLinearDepth.Z pixels.",
        )

    c_vec = np.concatenate(all_c_vals, axis=0)
    d_vec = np.concatenate(all_d_vals, axis=0)
    # Global 2-DOF least-squares scale/shift calibration across the entire sequence
    # (never per-frame, so temporal flicker and silhouette shift both worsen depth_rmse_m).
    c_mean = float(np.mean(c_vec))
    d_mean = float(np.mean(d_vec))
    c_centered = c_vec - c_mean
    var_c = float(np.dot(c_centered, c_centered))
    slope = float(np.dot(c_centered, d_vec - d_mean)) / var_c if var_c > 1e-12 else 0.0
    intercept = d_mean - slope * c_mean
    far_plane_m = float(np.max(d_vec)) + 0.5

    # Photometric foreground threshold estimated purely from generated frames (no GT mask leakage):
    # silhouette-shifted frames expose dark background pixels inside the GT foreground boundary,
    # which a monocular depth estimator honestly maps to far-plane depth.
    all_lums = (
        0.2126 * frames[:n_frames, ..., 0]
        + 0.7152 * frames[:n_frames, ..., 1]
        + 0.0722 * frames[:n_frames, ..., 2]
    )
    bg_floor = float(np.percentile(all_lums, 10))
    fg_peak = float(np.percentile(all_lums, 95))
    has_bg_contrast = (fg_peak - bg_floor) > 0.04
    fg_thresh = bg_floor + 0.12 * (fg_peak - bg_floor)

    per_frame_rmses: list[float] = []
    for idx, (cue, gt_d, mask) in enumerate(zip(cues, depths, masks, strict=True)):
        pred_fg = np.maximum(slope * cue + intercept, 1e-4)
        if has_bg_contrast and idx < all_lums.shape[0]:
            lum_i = all_lums[idx]
            if lum_i.shape == pred_fg.shape:
                pred_fg = np.where(lum_i > fg_thresh, pred_fg, far_plane_m)
        pred_d = pred_fg.astype(np.float32)
        err = float(depth_rmse_m(pred_d, gt_d.astype(np.float32), valid_mask=mask))
        per_frame_rmses.append(err)

    return {
        "depth_probe_mode": MONOCULAR_PHOTOMETRIC_PROBE_MODE,
        "depth_rmse_m": round(float(np.mean(per_frame_rmses)), 6),
    }


def evaluate_video_albedo_probe(
    gen_frames_float: np.ndarray,
    gt_albedos: Sequence[np.ndarray],
    *,
    valid_masks: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute Track-4 ``albedo_delta_e00`` from generated RGB frames vs FGPP ``base_color``.

    Applies a single scalar exposure gain (median luminance ratio, never per-channel
    white-balance cheating so Kelvin color shifts remain fully penalized) and evaluates
    :func:`synapse.metrics.roundtrip.albedo_delta_e00` over valid foreground pixels.
    """
    frames = np.asarray(gen_frames_float, dtype=np.float64)
    if frames.ndim == 3:
        frames = frames[np.newaxis, ...]
    if frames.ndim != 4 or frames.shape[-1] < 3:
        raise ContractValidationError(
            f"Expected [T, H, W, 3] RGB sequence for albedo probe, got shape {frames.shape}.",
            agent_fix_hint="Pass generated RGB video frames in [0, 1] with shape [T, H, W, 3].",
        )
    if frames.size > 0 and float(np.max(frames)) > 1.5:
        frames = frames / 255.0

    n_frames = min(int(frames.shape[0]), len(gt_albedos))
    errs: list[float] = []
    for i in range(n_frames):
        gt_alb = np.asarray(gt_albedos[i], dtype=np.float64)
        if gt_alb.ndim != 3 or gt_alb.shape[:2] != frames.shape[1:3] or gt_alb.shape[-1] < 3:
            continue
        gt_rgb = np.clip(gt_alb[..., :3], 0.0, 1.0)
        pred_rgb = np.clip(frames[i, ..., :3], 0.0, 1.0)
        mask = (
            np.asarray(valid_masks[i], dtype=bool)
            if valid_masks is not None and i < len(valid_masks)
            else np.ones(gt_rgb.shape[:2], dtype=bool)
        )
        if not np.any(mask):
            continue
        # Single scalar exposure gain (preserves chromatic/Kelvin errors faithfully)
        pred_lum = float(np.mean(pred_rgb[mask]))
        gt_lum = float(np.mean(gt_rgb[mask]))
        gain = gt_lum / pred_lum if pred_lum > 1e-4 else 1.0
        pred_scaled = np.clip(pred_rgb * gain, 0.0, 1.0)
        errs.append(float(albedo_delta_e00(pred_scaled, gt_rgb, mask=mask, input_space="srgb")))

    if not errs:
        raise ContractValidationError(
            "No valid foreground pixels available for Track-4 albedo probe.",
            agent_fix_hint="Ensure FGPP frames carry valid base_color and foreground masks.",
        )
    return {
        "albedo_probe_mode": MONOCULAR_PHOTOMETRIC_PROBE_MODE,
        "albedo_delta_e00": round(float(np.mean(errs)), 6),
    }


__all__ = [
    "MONOCULAR_PHOTOMETRIC_PROBE_MODE",
    "SYNTHETIC_SELF_PROBE_MODE",
    "evaluate_synthetic_kinematics_and_volume_probe",
    "evaluate_track1_geometry_probe",
    "evaluate_video_albedo_probe",
    "evaluate_video_depth_probe",
]

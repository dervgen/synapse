# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Helper formatters for MotionExtractAdapter, FaceLandmarkBaAdapter, and research workers."""

from __future__ import annotations

from typing import Any

import numpy as np

from dervgen_serving._face_morph_helpers import (
    find_face_landmarker_task,
    run_mediapipe_face_landmarker,
)


def _compute_linear_velocities(arr: np.ndarray, fps: float) -> np.ndarray:
    """Compute finite-difference linear velocities (m/s) along axis 0 for ``(T, ...)`` arrays."""
    a = np.asarray(arr, dtype=np.float32)
    t_count = int(a.shape[0]) if a.ndim >= 1 else 0
    if t_count == 0:
        return np.zeros_like(a, dtype=np.float32)
    if t_count == 1:
        return np.zeros_like(a, dtype=np.float32)
    dt = 1.0 / max(float(fps), 1e-6)
    vel = np.empty_like(a, dtype=np.float32)
    if t_count == 2:
        diff = (a[1] - a[0]) / dt
        vel[0] = diff
        vel[1] = diff
    else:
        vel[0] = (a[1] - a[0]) / dt
        vel[1:-1] = (a[2:] - a[:-2]) / (2.0 * dt)
        vel[-1] = (a[-1] - a[-2]) / dt
    return vel


def _compute_quaternion_angular_velocities(rots_xyzw: np.ndarray, fps: float) -> np.ndarray:
    """Compute per-joint angular velocities (rad/s) from unit quaternions ``(T, J, 4)`` (x,y,z,w)."""
    q = np.asarray(rots_xyzw, dtype=np.float64)
    if q.ndim != 3 or q.shape[2] != 4:
        return np.zeros((0, 0, 3), dtype=np.float32)
    t_count, j_count, _ = q.shape
    if t_count <= 1 or j_count == 0:
        return np.zeros((t_count, j_count, 3), dtype=np.float32)

    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    qn = np.where(norms > 1e-8, q / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
    q0 = qn[:-1]
    q1 = qn[1:]
    # Enforce shortest-arc quaternion double-cover sign consistency
    dots = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1_aligned = np.where(dots < 0.0, -q1, q1)

    # Relative rotation dq = q1 * conj(q0) in (x, y, z, w) convention
    x0, y0, z0, w0 = -q0[..., 0], -q0[..., 1], -q0[..., 2], q0[..., 3]
    x1, y1, z1, w1 = (
        q1_aligned[..., 0],
        q1_aligned[..., 1],
        q1_aligned[..., 2],
        q1_aligned[..., 3],
    )
    rx = w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0
    ry = w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0
    rz = w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0
    rw = np.clip(w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0, -1.0, 1.0)

    v = np.stack([rx, ry, rz], axis=-1)
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    angles = 2.0 * np.arctan2(v_norm, np.maximum(rw[..., None], 1e-12))
    axis = np.where(v_norm > 1e-8, v / np.maximum(v_norm, 1e-8), 0.0)
    dt = 1.0 / max(float(fps), 1e-6)
    omega_step = (axis * angles) / dt

    omega = np.zeros((t_count, j_count, 3), dtype=np.float32)
    omega[:-1] = omega_step.astype(np.float32)
    omega[-1] = omega_step[-1].astype(np.float32)
    return omega


def format_motion_extract_output(
    kin: Any,
    *,
    inference_backend: str = "isolated_worker_gvhmr",
    license_id: str = "NonCommercial-Research",
) -> dict[str, Any]:
    """Serialize full MocapKinematics: root translation, rotations, velocities, contacts, timestamps."""
    from dervgen_serving.schemas import encode_ndarray

    fps = float(kin.fps) if float(kin.fps) > 0 else 30.0
    pos = np.asarray(kin.joint_positions, dtype=np.float32)
    n_f = int(kin.frame_count)
    n_j = max(len(kin.joint_names), int(pos.shape[1]) if pos.ndim == 3 else 1)
    rots = (
        np.asarray(kin.joint_rotations_xyzw, dtype=np.float32)
        if kin.joint_rotations_xyzw is not None
        else np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_f, n_j, 4)).copy()
    )
    rt = (
        np.asarray(kin.root_translations, dtype=np.float32)
        if kin.root_translations is not None
        else (
            pos[:, 0, :]
            if pos.ndim == 3 and pos.shape[1] >= 1
            else np.zeros((n_f, 3), dtype=np.float32)
        )
    )
    contacts = (
        np.asarray(kin.foot_contacts, dtype=np.float32)
        if kin.foot_contacts is not None and np.asarray(kin.foot_contacts).size > 0
        else np.zeros((n_f, 2), dtype=np.float32)
    )
    timestamps = (np.arange(n_f, dtype=np.float32) / max(fps, 1e-6)).astype(np.float32)
    root_vel = _compute_linear_velocities(rt, fps)
    joint_vel = _compute_linear_velocities(pos, fps)
    ang_vel = _compute_quaternion_angular_velocities(rots, fps)

    return {
        "fps": fps,
        "frame_count": n_f,
        "timestamps": encode_ndarray(timestamps),
        "joint_names": list(kin.joint_names),
        "parent_indices": list(kin.parent_indices),
        "skeleton_convention": kin.skeleton_convention,
        "joint_rotations": encode_ndarray(rots),
        "joint_positions": encode_ndarray(pos),
        "root_translation": encode_ndarray(rt),
        "root_linear_velocity": encode_ndarray(root_vel),
        "joint_velocities": encode_ndarray(joint_vel),
        "joint_angular_velocities": encode_ndarray(ang_vel),
        "foot_contacts": encode_ndarray(contacts),
        "commercial_allowed": False,
        "license_id": license_id,
        "compliance_tier": "research_only",
        "research_only": True,
        "inference_backend": inference_backend,
        "weights_loaded": True,
        "is_mock": False,
    }


def format_motion_extract_synthetic(params: dict[str, Any]) -> dict[str, Any]:
    """Return schema-complete synthetic motion_extract payload for mock unit tests."""
    from dervgen_serving.schemas import encode_ndarray

    fps = float(params.get("fps", 60.0))
    frames = int(params.get("frame_count", 60))
    rots = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (frames, 3, 4)).copy()
    timestamps = (np.arange(frames, dtype=np.float32) / max(fps, 1e-6)).astype(np.float32)
    return {
        "fps": fps,
        "frame_count": frames,
        "timestamps": encode_ndarray(timestamps),
        "joint_names": ["pelvis", "l_foot", "r_foot"],
        "skeleton_convention": "smplx_65",
        "joint_rotations": encode_ndarray(rots),
        "joint_positions": encode_ndarray(np.zeros((frames, 3, 3), dtype=np.float32)),
        "root_translation": encode_ndarray(np.zeros((frames, 3), dtype=np.float32)),
        "root_linear_velocity": encode_ndarray(np.zeros((frames, 3), dtype=np.float32)),
        "joint_velocities": encode_ndarray(np.zeros((frames, 3, 3), dtype=np.float32)),
        "joint_angular_velocities": encode_ndarray(np.zeros((frames, 3, 3), dtype=np.float32)),
        "foot_contacts": encode_ndarray(np.zeros((frames, 2), dtype=np.float32)),
        "commercial_allowed": False,
        "license_id": "NonCommercial-Research",
        "compliance_tier": "research_only",
        "research_only": True,
        "weights_loaded": False,
        "is_mock": True,
    }


def decorate_research_worker_output(
    out: dict[str, Any],
    *,
    service_name: str,
    license_id: str,
    extra_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate non-mock worker output and enforce research_only SPDX compliance metadata."""
    from dervgen_serving._adapters.base import ServiceWeightsUnavailableError

    if bool(out.get("is_mock", False)):
        err = ServiceWeightsUnavailableError(
            f"ERR_WORKER_UNAVAILABLE: upstream worker for {service_name} returned "
            "is_mock=True (NEG-207-08).",
            agent_fix_hint=(
                f"Provide real weight-backed worker output for {service_name}; "
                "is_mock=True is rejected fail-closed."
            ),
        )
        err.error_code = "ERR_WORKER_UNAVAILABLE"
        raise err

    decorated = dict(out)
    if extra_defaults:
        for k, v in extra_defaults.items():
            decorated.setdefault(k, v)
    decorated["is_mock"] = False
    decorated["weights_loaded"] = True
    decorated["commercial_allowed"] = False
    decorated["license_id"] = license_id
    decorated["compliance_tier"] = "research_only"
    decorated["research_only"] = True
    decorated.setdefault("inference_backend", f"isolated_worker_{service_name}")
    return decorated


def run_face_landmark_ba_live(adapter: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    """Run MediaPipe Tasks FaceLandmarker for FaceLandmarkBaAdapter (478->68 + ARKit52)."""
    from PIL import Image

    from dervgen_serving.adapters import ServiceWeightsUnavailableError

    image_uri = str(inputs.get("image_uri") or inputs.get("image_path") or "").strip()
    if not image_uri:
        raise ValueError("ERR_UNSAFE_IMAGE_PATH: face_landmark_ba requires image_uri/image_path.")
    safe_path = adapter._resolve_safe_image(image_uri)
    task_path = find_face_landmarker_task(adapter.cas_dir)
    if task_path is None:
        raise ServiceWeightsUnavailableError(
            "ERR_MODEL_WEIGHTS_MISSING: face_landmarker.task missing for face_landmark_ba.",
            agent_fix_hint="Stage face_landmarker.task under $DERVGEN_CAS_ROOT/face_landmark_ba/.",
        )
    img = np.asarray(Image.open(safe_path).convert("RGB"))
    try:
        out = run_mediapipe_face_landmarker(img, task_path)
    except Exception as exc:
        raise ServiceWeightsUnavailableError(f"MediaPipe FaceLandmarker failed: {exc}") from exc
    return {
        "landmarks_478": out["landmarks_478"],
        "landmarks_68": out["landmarks_68"],
        "arkit52_blendshapes": out["arkit52_blendshapes"],
        "license_id": "Apache-2.0",
        "commercial_allowed": True,
        "weights_loaded": True,
        "is_mock": False,
        "inference_backend": "mediapipe_face_landmarker",
    }

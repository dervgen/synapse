# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Helper formatters for MotionExtractAdapter and FaceLandmarkBaAdapter."""

from __future__ import annotations

from typing import Any

import numpy as np

from dervgen_serving._face_morph_helpers import (
    find_face_landmarker_task,
    run_mediapipe_face_landmarker,
)


def format_motion_extract_output(kin: Any) -> dict[str, Any]:
    """Serialize MocapKinematics including rotations, positions, and root translation."""
    from dervgen_serving.schemas import encode_ndarray

    pos = np.asarray(kin.joint_positions, dtype=np.float32)
    n_f = int(kin.frame_count)
    n_j = max(len(kin.joint_names), int(pos.shape[1]) if pos.ndim == 3 else 1)
    rots = (
        np.asarray(kin.joint_rotations_xyzw, dtype=np.float32)
        if kin.joint_rotations_xyzw is not None
        else np.zeros((n_f, n_j, 4), dtype=np.float32)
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
    return {
        "fps": float(kin.fps),
        "frame_count": n_f,
        "joint_names": list(kin.joint_names),
        "parent_indices": list(kin.parent_indices),
        "skeleton_convention": kin.skeleton_convention,
        "joint_rotations": encode_ndarray(rots),
        "joint_positions": encode_ndarray(pos),
        "root_translation": encode_ndarray(rt),
        "foot_contacts": encode_ndarray(np.asarray(kin.foot_contacts, dtype=np.float32)),
        "weights_loaded": True,
        "is_mock": False,
    }


def format_motion_extract_synthetic(params: dict[str, Any]) -> dict[str, Any]:
    """Return schema-complete synthetic motion_extract payload for mock unit tests."""
    from dervgen_serving.schemas import encode_ndarray

    fps = float(params.get("fps", 60.0))
    frames = int(params.get("frame_count", 60))
    rots = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (frames, 3, 4)).copy()
    return {
        "fps": fps,
        "frame_count": frames,
        "joint_names": ["pelvis", "l_foot", "r_foot"],
        "skeleton_convention": "smplx_65",
        "joint_rotations": encode_ndarray(rots),
        "joint_positions": encode_ndarray(np.zeros((frames, 3, 3), dtype=np.float32)),
        "root_translation": encode_ndarray(np.zeros((frames, 3), dtype=np.float32)),
        "weights_loaded": False,
        "is_mock": True,
    }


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

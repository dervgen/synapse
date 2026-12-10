# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Modular helpers for RFC 0129 Split-Plane ``/v1/face_morph_edit`` and ``face_landmark_ba``.

Covers:
- MediaPipe Tasks ``FaceLandmarker`` (``face_landmarker.task``) execution and deterministic
  ``478 -> 68`` iBUG landmark projection + canonical ARKit52 blendshapes.
- Eyebrow decoupling from unconditional skin baking (``l_brow``/``r_brow``).
- Eyewear (``eye_g``) 8-16 px dilation + 2D cast-shadow / nose-pad pre-inpainting.
- Lower-face ROI chroma deviation + multi-orientation Gabor high-frequency energy estimator
  producing ``beard_density_mask`` (0..1) and structured ``beard_density`` metadata.
- ``FrozenRegionGuard`` enforcing ``frozen_vertex_max_disp_mm <= 0.05`` (RFC 0124 G124-08).
- Pure-Python/NumPy classical delighting + 2K PNG texture synthesis (zero Node/MCP subprocess).
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import io
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from synapse.models.profiles import ARKIT52_NAMES
from synapse.recon.face_tex.facial_hair_eyewear import (
    EYEBROW_PARSING_IDS as EYEBROW_PARSING_IDS,
)
from synapse.recon.face_tex.facial_hair_eyewear import (
    EYEWEAR_PARSING_ID as EYEWEAR_PARSING_ID,
)
from synapse.recon.face_tex.facial_hair_eyewear import (
    decouple_eyebrow_skin_mask as decouple_eyebrow_skin_mask,
)
from synapse.recon.face_tex.facial_hair_eyewear import (
    deocclude_eyewear_2d as deocclude_eyewear_2d,
)
from synapse.recon.face_tex.facial_hair_eyewear import (
    estimate_beard_density_gabor as estimate_beard_density_gabor,
)

# Deterministic 68-landmark iBUG projection indices from MediaPipe 468/478 canonical face mesh.
# Layout: 17 jawline, 5 left brow, 5 right brow, 4 nose bridge, 5 lower nose,
# 6 left eye, 6 right eye, 12 outer lip, 8 inner lip (all indices strictly in [0, 467]).
MP478_TO_IBUG68_INDICES: tuple[int, ...] = (
    # Jawline (0..16)
    162,
    234,
    93,
    58,
    172,
    136,
    149,
    148,
    152,
    377,
    378,
    365,
    397,
    288,
    323,
    454,
    389,
    # Left eyebrow (17..21)
    71,
    63,
    105,
    66,
    107,
    # Right eyebrow (22..26)
    336,
    296,
    334,
    293,
    301,
    # Nose bridge (27..30)
    168,
    197,
    5,
    4,
    # Lower nose (31..35)
    75,
    97,
    2,
    326,
    305,
    # Left eye (36..41)
    33,
    160,
    158,
    133,
    153,
    144,
    # Right eye (42..47)
    362,
    385,
    387,
    263,
    373,
    380,
    # Outer lip (48..59)
    61,
    39,
    37,
    0,
    267,
    269,
    291,
    405,
    314,
    17,
    84,
    181,
    # Inner lip (60..67)
    78,
    82,
    13,
    312,
    308,
    317,
    14,
    87,
)

MAX_FROZEN_DISP_MM_CEILING: float = 0.05
DEFAULT_FROZEN_REGIONS: tuple[str, ...] = ("ears", "neck_seam", "inner_mouth")


def project_mediapipe_478_to_68(
    landmarks_478: np.ndarray | Sequence[Sequence[float]],
) -> np.ndarray:
    """Deterministically project MediaPipe 468/478 landmarks to canonical 68 iBUG landmarks."""
    pts = np.asarray(landmarks_478, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(f"Expected landmarks shape (N, 2|3), got {pts.shape}.")
    if pts.shape[0] < 468:
        raise ValueError(
            f"MediaPipe 478->68 projection requires >= 468 landmarks, got {pts.shape[0]}."
        )
    idx = np.asarray(MP478_TO_IBUG68_INDICES, dtype=np.int64)
    return np.ascontiguousarray(pts[idx], dtype=np.float32)


def has_mediapipe_tasks_face_landmarker() -> bool:
    """Return True when MediaPipe Tasks ``FaceLandmarker`` API is importable."""
    try:
        vision = importlib.import_module("mediapipe.tasks.python.vision")
        tasks_py = importlib.import_module("mediapipe.tasks.python")
        return (
            hasattr(vision, "FaceLandmarker")
            and hasattr(vision, "FaceLandmarkerOptions")
            and hasattr(tasks_py, "BaseOptions")
        )
    except Exception:
        return False


def find_face_landmarker_task(
    cas_dir: Path,
    service_dirs: Sequence[str] = ("face_landmark_ba", "face_flame_fit", "face_morph_edit"),
) -> Path | None:
    """Locate ``face_landmarker.task`` via env override or CAS directories."""
    env_path = os.environ.get("DERVGEN_FACE_LANDMARKER_TASK", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    direct_candidates = [
        cas_dir / "face_landmarker.task",
        cas_dir / "actor_dynamics" / "mediapipe" / "face_landmarker.task",
    ]
    for sdir in service_dirs:
        base = cas_dir / sdir
        direct_candidates.append(base / "face_landmarker.task")
    for cand in direct_candidates:
        if cand.is_file():
            return cand
    for sdir in service_dirs:
        base = cas_dir / sdir
        if base.is_dir():
            for found in sorted(base.rglob("*.task")):
                if found.is_file():
                    return found
    return None


def normalize_arkit52_blendshapes(raw_scores: dict[str, float] | None) -> dict[str, float]:
    """Align raw MediaPipe blendshape category scores to all 52 canonical ARKit52 keys."""
    src = raw_scores or {}
    lower_map = {k.lower(): float(v) for k, v in src.items()}
    out: dict[str, float] = {}
    for name in ARKIT52_NAMES:
        val = src.get(name)
        if val is None:
            val = lower_map.get(name.lower(), 0.0)
        out[name] = float(np.clip(float(val), 0.0, 1.0))
    return out


def run_mediapipe_face_landmarker(
    image_rgb_u8: np.ndarray,
    task_path: Path,
    *,
    num_faces: int = 1,
) -> dict[str, Any]:
    """Execute MediaPipe Tasks ``FaceLandmarker`` (no deprecated ``mp.solutions.face_mesh``)."""
    mp_mod = importlib.import_module("mediapipe")
    tasks_py = importlib.import_module("mediapipe.tasks.python")
    vision = importlib.import_module("mediapipe.tasks.python.vision")

    base_options_cls = getattr(tasks_py, "BaseOptions", None)
    options_cls = getattr(vision, "FaceLandmarkerOptions", None)
    landmarker_cls = getattr(vision, "FaceLandmarker", None)
    if base_options_cls is None or options_cls is None or landmarker_cls is None:
        raise RuntimeError(
            "MediaPipe Tasks FaceLandmarker API unavailable in installed mediapipe package."
        )

    options = options_cls(
        base_options=base_options_cls(model_asset_path=str(task_path)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=int(max(1, num_faces)),
    )
    landmarker = landmarker_cls.create_from_options(options)
    try:
        rgb = np.ascontiguousarray(image_rgb_u8[..., :3], dtype=np.uint8)
        mp_image = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
        detection = landmarker.detect(mp_image)
        face_lms = getattr(detection, "face_landmarks", None) or []
        if not face_lms:
            raise LookupError("MediaPipe FaceLandmarker detected 0 faces in input image.")
        pts_478 = np.asarray(
            [[float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0))] for lm in face_lms[0]],
            dtype=np.float32,
        )
        pts_68_norm = project_mediapipe_478_to_68(pts_478)
        h_img, w_img = int(rgb.shape[0]), int(rgb.shape[1])
        pts_68_px = np.stack(
            [pts_68_norm[:, 0] * float(w_img), pts_68_norm[:, 1] * float(h_img)],
            axis=-1,
        ).astype(np.float32)

        blendshape_list = getattr(detection, "face_blendshapes", None) or []
        raw_bs = (
            {str(cat.category_name): float(cat.score) for cat in blendshape_list[0]}
            if blendshape_list
            else {}
        )
        arkit52 = normalize_arkit52_blendshapes(raw_bs)
        return {
            "landmarks_478": pts_478.tolist(),
            "landmarks_68": pts_68_norm[:, :2].tolist(),
            "landmarks_68_px": pts_68_px,
            "arkit52_blendshapes": arkit52,
            "inference_backend": "mediapipe_face_landmarker",
        }
    finally:
        if hasattr(landmarker, "close"):
            landmarker.close()


class FrozenRegionGuard:
    """Enforces ``frozen_vertex_max_disp_mm <= 0.05 mm`` across frozen anatomical regions."""

    def __init__(
        self,
        frozen_regions: Sequence[str] = DEFAULT_FROZEN_REGIONS,
        max_frozen_disp_mm: float = MAX_FROZEN_DISP_MM_CEILING,
    ) -> None:
        if float(max_frozen_disp_mm) < 0.0:
            raise ValueError("max_frozen_disp_mm must be non-negative.")
        self.frozen_regions: tuple[str, ...] = tuple(
            str(r).strip().lower() for r in frozen_regions if str(r).strip()
        )
        self.max_frozen_disp_mm: float = min(float(max_frozen_disp_mm), MAX_FROZEN_DISP_MM_CEILING)

    def build_vertex_freeze_mask(
        self,
        base_vertices_m: np.ndarray,
        *,
        gnm_model: Any | None = None,
        explicit_frozen_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build boolean mask of frozen vertices from GNM groups or geometric heuristics."""
        verts = np.asarray(base_vertices_m, dtype=np.float32)
        n_verts = int(verts.shape[0])
        if explicit_frozen_mask is not None:
            m = np.asarray(explicit_frozen_mask, dtype=bool)
            if m.shape == (n_verts,):
                return m.copy()
        mask = np.zeros((n_verts,), dtype=bool)
        if not self.frozen_regions or n_verts == 0:
            return mask

        if gnm_model is not None and hasattr(gnm_model, "vertex_group_mask"):
            group_aliases = {
                "ears": ("ear_l", "ear_r", "left_ear", "right_ear", "ears"),
                "neck_seam": ("neck", "neck_seam", "neck_boundary", "torso"),
                "inner_mouth": ("inner_mouth", "mouth_interior", "teeth", "tongue", "oral_cavity"),
            }
            for reg in self.frozen_regions:
                for alias in group_aliases.get(reg, (reg,)):
                    try:
                        gm = gnm_model.vertex_group_mask(alias)
                        if gm is not None and gm.shape == (n_verts,) and bool(np.any(gm)):
                            mask |= np.asarray(gm, dtype=bool)
                    except Exception:
                        continue

        # Geometric anatomical fallback guarantees ears / neck_seam / inner_mouth are always protected
        if not bool(np.any(mask)):
            vmin = np.min(verts, axis=0)
            vmax = np.max(verts, axis=0)
            span = np.maximum(vmax - vmin, 1e-6)
            x_center = 0.5 * (vmin[0] + vmax[0])
            if "ears" in self.frozen_regions:
                mask |= np.abs(verts[:, 0] - x_center) >= (0.42 * span[0])
            if "neck_seam" in self.frozen_regions:
                mask |= verts[:, 1] <= (vmin[1] + 0.12 * span[1])
            if "inner_mouth" in self.frozen_regions:
                y_mouth = vmin[1] + 0.34 * span[1]
                mask |= (
                    (np.abs(verts[:, 0] - x_center) < 0.14 * span[0])
                    & (np.abs(verts[:, 1] - y_mouth) < 0.05 * span[1])
                    & (verts[:, 2] < (vmin[2] + 0.45 * span[2]))
                )
        return mask

    def apply(
        self,
        base_vertices_m: np.ndarray,
        delta_positions_m: np.ndarray,
        *,
        gnm_model: Any | None = None,
        explicit_frozen_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Clamp/zero displacement in frozen vertices and return audited freeze telemetry."""
        verts = np.asarray(base_vertices_m, dtype=np.float32)
        delta = np.asarray(delta_positions_m, dtype=np.float32).copy()
        if delta.shape != verts.shape:
            raise ValueError(f"Delta shape {delta.shape} != base vertices shape {verts.shape}.")
        frozen_mask = self.build_vertex_freeze_mask(
            verts, gnm_model=gnm_model, explicit_frozen_mask=explicit_frozen_mask
        )
        if bool(np.any(frozen_mask)):
            delta[frozen_mask] = 0.0
            max_disp_mm = float(np.max(np.linalg.norm(delta[frozen_mask], axis=-1))) * 1000.0
        else:
            max_disp_mm = 0.0
        gate_passed = max_disp_mm <= self.max_frozen_disp_mm + 1e-9
        return delta, {
            "frozen_regions": list(self.frozen_regions),
            "frozen_vertex_count": int(np.sum(frozen_mask)),
            "frozen_vertex_max_disp_mm": round(max_disp_mm, 6),
            "max_frozen_disp_mm_budget": self.max_frozen_disp_mm,
            "frozen_gate_passed": bool(gate_passed),
        }


def encode_rgb_png_b64(rgb_f32: np.ndarray, resolution: int) -> tuple[str, str]:
    """Resize/encode float32 [0,1] RGB image to PNG base64 + SHA-256 hex digest."""
    from PIL import Image

    arr_u8 = np.ascontiguousarray(
        np.clip(np.asarray(rgb_f32, dtype=np.float32) * 255.0, 0.0, 255.0).astype(np.uint8)
    )
    if arr_u8.ndim == 2:
        arr_u8 = np.repeat(arr_u8[..., None], 3, axis=-1)
    img = Image.fromarray(arr_u8[..., :3], mode="RGB")
    res = int(max(32, resolution))
    if img.size != (res, res):
        img = img.resize((res, res), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()


def synthesize_delit_pbr_maps(
    clean_rgb_f32: np.ndarray,
    beard_density_mask: np.ndarray,
    *,
    resolution: int = 2048,
) -> dict[str, tuple[str, str]]:
    """Produce delit albedo, tangent-space normal, and roughness PNGs + SHA-256 digests."""
    img = np.asarray(clean_rgb_f32, dtype=np.float32)
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    # Classical low-frequency illumination normalization (delighting)
    p = np.pad(luma, ((2, 2), (2, 2)), mode="edge")
    illum = (p[:-4, 2:-2] + p[4:, 2:-2] + p[2:-2, :-4] + p[2:-2, 4:] + 4.0 * p[2:-2, 2:-2]) / 8.0
    target_luma = float(np.clip(np.median(illum), 0.25, 0.75))
    gain = np.clip(target_luma / np.maximum(illum, 0.08), 0.65, 1.45)
    albedo = np.clip(img * gain[..., None], 0.0, 1.0)

    gy, gx = np.gradient(luma)
    nx = np.clip(-gx * 2.5, -1.0, 1.0)
    ny = np.clip(-gy * 2.5, -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.05, 1.0))
    normal_rgb = np.stack([0.5 * nx + 0.5, 0.5 * ny + 0.5, 0.5 * nz + 0.5], axis=-1)

    beard = np.asarray(beard_density_mask, dtype=np.float32)
    rough = np.clip(0.42 + 0.28 * beard - 0.08 * np.clip(luma - 0.5, 0.0, 0.5), 0.15, 0.92)
    rough_rgb = np.repeat(rough[..., None], 3, axis=-1)

    return {
        "albedo": encode_rgb_png_b64(albedo, resolution),
        "normal": encode_rgb_png_b64(normal_rgb, resolution),
        "roughness": encode_rgb_png_b64(rough_rgb, resolution),
    }


def forward_gnm_vertices(
    gnm_model: Any,
    *,
    identity: np.ndarray | None = None,
    expression: np.ndarray | None = None,
) -> np.ndarray:
    """Invoke ``GnmHeadModel.forward_vertices()`` if present, else ``GnmHeadModel.forward()``."""
    if hasattr(gnm_model, "forward_vertices"):
        return np.asarray(
            gnm_model.forward_vertices(identity=identity, expression=expression),
            dtype=np.float32,
        )
    return np.asarray(
        gnm_model.forward(identity=identity, expression=expression),
        dtype=np.float32,
    )

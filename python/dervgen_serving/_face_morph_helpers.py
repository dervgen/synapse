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
from synapse.recon.face_tex.schemas import OCCLUDER_PARSING_IDS, SKIN_PARSING_IDS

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
EYEBROW_PARSING_IDS: frozenset[int] = frozenset({2, 3})
EYEWEAR_PARSING_ID: int = 6

_VALID_EYEBROW_MODES: frozenset[str] = frozenset(
    {"preserve_target", "extract_style_from_photo", "shave"}
)
_VALID_BEARD_MODES: frozenset[str] = frozenset(
    {"preserve_target", "match_stubble_density", "clean_shave"}
)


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


def _dilate_binary_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Pure-NumPy vectorized separable morphological dilation (exact L-inf / disk approx)."""
    m = np.asarray(mask, dtype=bool)
    r = int(max(0, radius_px))
    if r == 0 or not bool(np.any(m)):
        return m.copy()
    h, w = m.shape
    padded_h = np.pad(m, ((r, r), (0, 0)), mode="constant", constant_values=False)
    horiz = np.zeros_like(m, dtype=bool)
    for dy in range(-r, r + 1):
        horiz |= padded_h[r + dy : r + dy + h, :]
    padded_w = np.pad(horiz, ((0, 0), (r, r)), mode="constant", constant_values=False)
    out = np.zeros_like(m, dtype=bool)
    for dx in range(-r, r + 1):
        out |= padded_w[:, r + dx : r + dx + w]
    return out


def _harmonic_inpaint_2d(
    image_rgb: np.ndarray,
    inpaint_mask: np.ndarray,
    *,
    iterations: int = 24,
    source_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic skin-guided harmonic diffusion inpainting over ``inpaint_mask``."""
    img = np.asarray(image_rgb, dtype=np.float32).copy()
    mask = np.asarray(inpaint_mask, dtype=bool)
    if not bool(np.any(mask)):
        return img
    ring = _dilate_binary_mask(mask, max(2, min(6, min(img.shape[:2]) // 8))) & (~mask)
    if source_mask is not None:
        src = np.asarray(source_mask, dtype=bool) & (~mask)
        ring_src = ring & src
        ref_region = ring_src if bool(np.any(ring_src)) else src
    else:
        ref_region = ring
    if bool(np.any(ref_region)):
        fill_rgb = np.median(img[ref_region], axis=0).astype(np.float32)
    else:
        valid = ~mask
        fill_rgb = (
            np.median(img[valid], axis=0).astype(np.float32)
            if bool(np.any(valid))
            else np.array([0.55, 0.44, 0.38], dtype=np.float32)
        )
    work = img.copy()
    if source_mask is not None:
        non_src = (~np.asarray(source_mask, dtype=bool)) & (~mask)
        work[non_src] = fill_rgb
    work[mask] = fill_rgb
    for _ in range(int(max(4, iterations))):
        p = np.pad(work, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        work[mask] = avg[mask]
    img[mask] = work[mask]
    return np.clip(img, 0.0, 1.0)


def decouple_eyebrow_skin_mask(
    image_rgb_f32: np.ndarray,
    parsing_mask: np.ndarray,
    *,
    preserve_eyebrows_mode: str = "preserve_target",
) -> dict[str, Any]:
    """Decouple ``l_brow``/``r_brow`` from unconditional skin baking per RFC 0129."""
    mode = str(preserve_eyebrows_mode).strip().lower()
    if mode not in _VALID_EYEBROW_MODES:
        raise ValueError(
            f"Unsupported preserve_eyebrows_mode={preserve_eyebrows_mode!r}; "
            f"expected one of {sorted(_VALID_EYEBROW_MODES)}."
        )
    pm = np.asarray(parsing_mask, dtype=np.uint8)
    brow_mask = np.isin(pm, list(EYEBROW_PARSING_IDS))
    skin_ids_no_brow = SKIN_PARSING_IDS - EYEBROW_PARSING_IDS
    skin_no_brow = np.isin(pm, list(skin_ids_no_brow))
    occl = np.isin(pm, list(OCCLUDER_PARSING_IDS))

    if mode in ("preserve_target", "extract_style_from_photo"):
        bake_skin_mask = (skin_no_brow & (~occl)).astype(np.float32)
        inpaint_brow_mask = np.zeros_like(brow_mask, dtype=bool)
    else:  # shave
        bake_skin_mask = ((skin_no_brow | brow_mask) & (~occl)).astype(np.float32)
        inpaint_brow_mask = brow_mask.copy()

    img = np.asarray(image_rgb_f32, dtype=np.float32)
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    face_px = max(int(np.sum(pm > 0)), 1)
    brow_px = int(np.sum(brow_mask))
    if brow_px > 0:
        ys, xs = np.nonzero(brow_mask)
        col_heights = np.bincount(xs)
        active_cols = col_heights[col_heights > 0]
        mean_thick = float(np.mean(active_cols)) if active_cols.size else 0.0
        h_norm = float(np.max(ys) - np.min(ys)) / float(max(pm.shape[0], 1))
        darkness = float(1.0 - np.mean(luma[brow_mask]))
    else:
        mean_thick = 0.0
        h_norm = 0.0
        darkness = 0.0

    image_out = (
        _harmonic_inpaint_2d(img, inpaint_brow_mask, iterations=16) if mode == "shave" else img
    )
    return {
        "image_rgb": image_out,
        "bake_skin_mask": bake_skin_mask,
        "brow_mask": brow_mask,
        "eyebrow_style": {
            "mode": mode,
            "brows_excluded_from_skin_bake": mode != "shave",
            "coverage_ratio": round(float(brow_px) / float(face_px), 5),
            "mean_thickness_px": round(mean_thick, 3),
            "arch_height_norm": round(h_norm, 4),
            "darkness_luma": round(float(np.clip(darkness, 0.0, 1.0)), 4),
        },
    }


def deocclude_eyewear_2d(
    image_rgb_f32: np.ndarray,
    parsing_mask: np.ndarray,
    *,
    dilate_px: int = 12,
    remove_eyewear_occlusion: bool = True,
) -> dict[str, Any]:
    """Dilate ``eye_g`` mask (8-16 px) and pre-inpaint eyewear frame, cast shadow & nose-pad marks."""
    img = np.asarray(image_rgb_f32, dtype=np.float32)
    pm = np.asarray(parsing_mask, dtype=np.uint8)
    clamped_dilate = int(np.clip(int(dilate_px), 8, 16))
    eyewear_mask = pm == EYEWEAR_PARSING_ID
    if not remove_eyewear_occlusion or not bool(np.any(eyewear_mask)):
        return {
            "image_rgb_clean": img.copy(),
            "eyewear_mask": eyewear_mask,
            "dilated_mask": np.zeros_like(eyewear_mask, dtype=bool),
            "dilate_px": clamped_dilate,
            "inpainted_pixel_count": 0,
            "shadow_residual_before": 0.0,
            "shadow_residual_after": 0.0,
        }

    dilated = _dilate_binary_mask(eyewear_mask, clamped_dilate)
    halo = _dilate_binary_mask(dilated, 4) & (~dilated) & (pm > 0)
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    skin_ref = np.isin(pm, [1, 10]) & (~dilated)
    ref_luma = (
        float(np.median(luma[skin_ref])) if bool(np.any(skin_ref)) else float(np.median(luma))
    )
    # Detect darker cast-shadow / nose-pad indentations immediately adjacent to dilated rim
    shadow_band = halo & (luma < ref_luma * 0.82)
    full_inpaint_mask = dilated | shadow_band
    # Protect pure eyeball interior (4, 5) outside actual frame pixels unless occluded by eye_g
    eye_interior = np.isin(pm, [4, 5]) & (~eyewear_mask)
    full_inpaint_mask = full_inpaint_mask & (~eye_interior)

    before_res = (
        float(np.mean(np.abs(ref_luma - luma[full_inpaint_mask])))
        if bool(np.any(full_inpaint_mask))
        else 0.0
    )
    clean = _harmonic_inpaint_2d(img, full_inpaint_mask, iterations=28, source_mask=skin_ref)
    clean_luma = 0.2126 * clean[..., 0] + 0.7152 * clean[..., 1] + 0.0722 * clean[..., 2]
    after_res = (
        float(np.mean(np.abs(ref_luma - clean_luma[full_inpaint_mask])))
        if bool(np.any(full_inpaint_mask))
        else 0.0
    )

    return {
        "image_rgb_clean": clean,
        "eyewear_mask": eyewear_mask,
        "dilated_mask": full_inpaint_mask,
        "dilate_px": clamped_dilate,
        "inpainted_pixel_count": int(np.sum(full_inpaint_mask)),
        "shadow_residual_before": round(before_res, 5),
        "shadow_residual_after": round(after_res, 5),
    }


def _gabor_energy_map(gray: np.ndarray, roi_mask: np.ndarray | None = None) -> np.ndarray:
    """Compute multi-scale, multi-orientation (0/45/90/135 deg) Gabor HF energy via 2D FFT."""
    h, w = gray.shape
    work = np.asarray(gray, dtype=np.float32).copy()
    if roi_mask is not None and bool(np.any(roi_mask)):
        fill_val = float(np.median(work[roi_mask]))
        work[~roi_mask] = fill_val
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    spec = np.fft.fft2(work - float(np.mean(work)))
    energy = np.zeros((h, w), dtype=np.float32)
    scales = ((0.22, 0.09, 0.09), (0.38, 0.12, 0.12))
    for freq0, sigma_u, sigma_v in scales:
        for theta in (0.0, np.pi * 0.25, np.pi * 0.5, np.pi * 0.75):
            ct, st = float(np.cos(theta)), float(np.sin(theta))
            u = fx * ct + fy * st
            v = -fx * st + fy * ct
            g = np.exp(-0.5 * (((u - freq0) / sigma_u) ** 2 + (v / sigma_v) ** 2))
            resp = np.fft.ifft2(spec * g)
            energy += np.abs(resp).astype(np.float32)
    return energy / float(len(scales) * 4)


def estimate_beard_density_gabor(
    image_rgb_f32: np.ndarray,
    parsing_mask: np.ndarray,
    landmarks_68_px: np.ndarray | None = None,
    *,
    preserve_beard_mode: str = "preserve_target",
) -> dict[str, Any]:
    """Estimate lower-face ``beard_density_mask`` (0..1) via chroma deviation + Gabor HF energy."""
    mode = str(preserve_beard_mode).strip().lower()
    if mode not in _VALID_BEARD_MODES:
        raise ValueError(
            f"Unsupported preserve_beard_mode={preserve_beard_mode!r}; "
            f"expected one of {sorted(_VALID_BEARD_MODES)}."
        )
    img = np.asarray(image_rgb_f32, dtype=np.float32)
    pm = np.asarray(parsing_mask, dtype=np.uint8)
    h, w = pm.shape
    skin_base = np.isin(pm, [1, 10])
    face_ys, face_xs = np.nonzero(pm > 0)
    if face_ys.size == 0:
        y0, y1, x0, x1 = int(h * 0.15), int(h * 0.90), int(w * 0.20), int(w * 0.80)
    else:
        y0, y1 = int(np.min(face_ys)), int(np.max(face_ys))
        x0, x1 = int(np.min(face_xs)), int(np.max(face_xs))

    if landmarks_68_px is not None and landmarks_68_px.shape == (68, 2):
        nose_base_y = int(np.clip(float(landmarks_68_px[33, 1]), 0, h - 1))
        chin_y = int(np.clip(float(landmarks_68_px[8, 1]), nose_base_y + 1, h))
        jaw_x0 = int(np.clip(float(np.min(landmarks_68_px[2:15, 0])), 0, w - 1))
        jaw_x1 = int(np.clip(float(np.max(landmarks_68_px[2:15, 0])), jaw_x0 + 1, w))
    else:
        nose_base_y = y0 + int(0.54 * max(y1 - y0, 1))
        chin_y = y1
        jaw_x0, jaw_x1 = x0, x1

    yy, xx = np.mgrid[0:h, 0:w]
    lower_roi = (
        (yy >= nose_base_y)
        & (yy <= chin_y)
        & (xx >= jaw_x0)
        & (xx <= jaw_x1)
        & (~np.isin(pm, [4, 5, 6, 11, 12, 13, 16, 17, 18]))
    )
    upper_roi = (yy >= y0) & (yy < nose_base_y) & skin_base

    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    # Red-to-blue warmth drop + darkening captures stubble / beard pigment
    warmth = img[..., 0] - img[..., 2]
    ref_luma = (
        float(np.median(luma[upper_roi])) if bool(np.any(upper_roi)) else float(np.median(luma))
    )
    ref_warmth = (
        float(np.median(warmth[upper_roi])) if bool(np.any(upper_roi)) else float(np.median(warmth))
    )

    luma_drop = np.clip((ref_luma - luma) / max(ref_luma, 0.15), 0.0, 1.0)
    chroma_shift = np.clip((ref_warmth - warmth) / 0.25, 0.0, 1.0)
    chroma_dev = 0.65 * luma_drop + 0.35 * chroma_shift

    gabor = _gabor_energy_map(luma, roi_mask=lower_roi)
    gabor_norm = np.clip(gabor / 0.14, 0.0, 1.0)

    raw_density = np.clip(0.55 * chroma_dev + 0.45 * gabor_norm, 0.0, 1.0)
    beard_mask = np.where(lower_roi, raw_density, 0.0).astype(np.float32)

    roi_count = max(int(np.sum(lower_roi)), 1)
    active = beard_mask[lower_roi] if bool(np.any(lower_roi)) else np.zeros((1,), dtype=np.float32)
    density_score = float(np.clip(np.mean(active), 0.0, 1.0))
    coverage = float(np.sum(beard_mask > 0.35)) / float(roi_count)
    gabor_mean = float(np.mean(gabor_norm[lower_roi])) if bool(np.any(lower_roi)) else 0.0
    chroma_mean = float(np.mean(chroma_dev[lower_roi])) if bool(np.any(lower_roi)) else 0.0

    if density_score < 0.15:
        category = "clean_shaven"
    elif density_score < 0.38:
        category = "light_stubble"
    elif density_score < 0.65:
        category = "medium_beard"
    else:
        category = "full_beard"

    clean_img = img
    if mode == "clean_shave" and bool(np.any(beard_mask > 0.35)):
        clean_img = _harmonic_inpaint_2d(img, beard_mask > 0.35, iterations=18)

    return {
        "image_rgb": clean_img,
        "beard_density_mask": beard_mask,
        "lower_face_roi": lower_roi,
        "beard_density": {
            "mode": mode,
            "density_score": round(density_score, 4),
            "coverage_ratio": round(coverage, 4),
            "gabor_hf_energy": round(gabor_mean, 4),
            "chroma_deviation": round(chroma_mean, 4),
            "category": category,
        },
    }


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

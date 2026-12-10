# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Real synthetic stubble, eyebrow & eyewear occlusion benchmark for FaceTexBench (PLAN-0207 PR-207-19).

Replaces RNG-seed-only ``"modifier": "stubble"`` with deterministic, physically structured
synthetic facial benchmark cases and ground-truth masks covering:
  1. Stubble / Full Beard (``stubble_short``, ``beard_full``) + ``clean_shaven_control``:
     directional lower-face Gabor/high-frequency bristle synthesis on jawline/chin/upper-lip
     with binary ground-truth ``beard_mask`` for quantitative beard-density recall, precision,
     F1, and IoU evaluation.
  2. Eyewear Occlusion (``eyewear_frames``, ``eyewear_cast_shadow``):
     dark frame (``eye_g=6``) + cast-shadow penumbra & nose-pad compression shadows over
     periocular/nose-bridge ROI with clean ground-truth skin albedo for quantitative
     glasses-shadow residual (CIEDE2000 ``DeltaE00`` & CIELAB ``L*`` residual) evaluation.
  3. Eyebrow Preservation (``eyebrow_preserve``, ``eyebrow_extract``):
     distinct arched/bold multi-stroke eyebrow textures with ``l_brow``/``r_brow`` ground-truth
     masks verifying eyebrow decoupling and skin ``DeltaE00`` fidelity without brow smudging.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from synapse.recon.face_tex.facial_hair_eyewear import (
    EYEBROW_PARSING_IDS,
    EYEWEAR_PARSING_ID,
    decouple_eyebrow_skin_mask,
    deocclude_eyewear_2d,
    dilate_binary_mask,
    estimate_beard_density_gabor,
)
from synapse.style.aces_color import ciede2000_delta_e, rgb_to_cielab

FacialHairEyewearCaseKind = Literal[
    "stubble_short",
    "beard_full",
    "eyewear_frames",
    "eyewear_cast_shadow",
    "eyebrow_preserve",
    "eyebrow_extract",
    "clean_shaven_control",
]

CANONICAL_HAIR_EYEWEAR_CASES: tuple[FacialHairEyewearCaseKind, ...] = (
    "stubble_short",
    "beard_full",
    "eyewear_frames",
    "eyewear_cast_shadow",
    "eyebrow_preserve",
    "eyebrow_extract",
    "clean_shaven_control",
)

# Fitzpatrick I..VI display-referred sRGB-like linear skin tone bases for 2D face portraits
_FITZPATRICK_PORTRAIT_BASES: dict[str, tuple[float, float, float]] = {
    "fitz_i": (0.84, 0.71, 0.62),
    "fitz_ii": (0.78, 0.63, 0.53),
    "fitz_iii": (0.72, 0.56, 0.45),
    "fitz_iv": (0.60, 0.44, 0.33),
    "fitz_v": (0.45, 0.31, 0.22),
    "fitz_vi": (0.31, 0.21, 0.15),
}


@dataclass(frozen=True)
class FacialHairEyewearSample:
    """Deterministic synthetic facial portrait with exact clean GT skin & anatomical masks."""

    case_id: FacialHairEyewearCaseKind
    skin_profile: str
    resolution: int
    seed: int
    image_rgb: np.ndarray  # (H, W, 3) float32 in [0, 1] observed portrait (with hair/eyewear)
    clean_albedo_rgb: np.ndarray  # (H, W, 3) float32 in [0, 1] unoccluded clean skin GT
    parsing_mask: np.ndarray  # (H, W) uint8 CelebAMask-HQ 19-class parsing map
    landmarks_68_px: np.ndarray  # (68, 2) float32 pixel landmarks
    beard_mask: np.ndarray  # (H, W) bool exact GT lower-face facial hair mask
    eyewear_mask: np.ndarray  # (H, W) bool exact GT eyewear frame mask (eye_g == 6)
    cast_shadow_mask: np.ndarray  # (H, W) bool exact GT eyewear cast shadow + nose-pad mask
    brow_mask: np.ndarray  # (H, W) bool exact GT eyebrow mask (l_brow | r_brow)
    skin_no_brow_mask: np.ndarray  # (H, W) bool exact GT clean skin mask excluding brows/occluders


@dataclass
class FacialHairEyewearCaseMetrics:
    """Quantitative evaluation metrics for one stubble / eyewear / eyebrow benchmark case."""

    case_id: FacialHairEyewearCaseKind
    skin_profile: str
    skin_delta_e00: float = 0.0
    eyebrow_delta_e00: float = 0.0
    eyebrow_shave_delta_e00: float = 0.0
    brows_excluded_from_skin_bake: bool = True
    shadow_residual_delta_e00_before: float = 0.0
    shadow_residual_delta_e00_after: float = 0.0
    shadow_residual_lstar_before: float = 0.0
    shadow_residual_lstar_after: float = 0.0
    shadow_residual_reduction_ratio: float = 0.0
    beard_recall: float = 0.0
    beard_precision: float = 0.0
    beard_f1: float = 0.0
    beard_iou: float = 0.0
    beard_false_positive_rate: float = 0.0
    beard_density_score: float = 0.0
    beard_category: str = "clean_shaven"
    passed: bool = True
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "skin_profile": self.skin_profile,
            "skin_delta_e00": round(self.skin_delta_e00, 4),
            "eyebrow_delta_e00": round(self.eyebrow_delta_e00, 4),
            "eyebrow_shave_delta_e00": round(self.eyebrow_shave_delta_e00, 4),
            "brows_excluded_from_skin_bake": self.brows_excluded_from_skin_bake,
            "shadow_residual_delta_e00_before": round(self.shadow_residual_delta_e00_before, 4),
            "shadow_residual_delta_e00_after": round(self.shadow_residual_delta_e00_after, 4),
            "shadow_residual_lstar_before": round(self.shadow_residual_lstar_before, 4),
            "shadow_residual_lstar_after": round(self.shadow_residual_lstar_after, 4),
            "shadow_residual_reduction_ratio": round(self.shadow_residual_reduction_ratio, 4),
            "beard_recall": round(self.beard_recall, 4),
            "beard_precision": round(self.beard_precision, 4),
            "beard_f1": round(self.beard_f1, 4),
            "beard_iou": round(self.beard_iou, 4),
            "beard_false_positive_rate": round(self.beard_false_positive_rate, 4),
            "beard_density_score": round(self.beard_density_score, 4),
            "beard_category": self.beard_category,
            "passed": self.passed,
            "violations": list(self.violations),
        }


@dataclass
class FaceHairEyewearBenchReport:
    """Aggregated benchmark scorecard across stubble, eyewear, and eyebrow preservation cases."""

    resolution: int
    skin_profile: str
    cases: list[FacialHairEyewearCaseMetrics]
    summary: dict[str, float]
    passed: bool
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "face_tex_hair_eyewear_bench.v1",
            "resolution": self.resolution,
            "skin_profile": self.skin_profile,
            "passed": self.passed,
            "summary": dict(self.summary),
            "violations": list(self.violations),
            "cases": [c.to_dict() for c in self.cases],
        }


def _case_seed(case_id: str, skin_profile: str) -> int:
    digest = hashlib.sha256(f"face_hair_eyewear_v1:{case_id}:{skin_profile}".encode()).digest()
    return 1000 + int.from_bytes(digest[:4], "big") % 100_000


def compute_ciede2000_map(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    """Compute per-pixel CIEDE2000 (``DeltaE00``) color difference on [0, 1] RGB arrays."""
    a = np.clip(np.asarray(img_a, dtype=np.float64), 0.0, 1.0)
    b = np.clip(np.asarray(img_b, dtype=np.float64), 0.0, 1.0)
    lab_a = rgb_to_cielab(a)
    lab_b = rgb_to_cielab(b)
    return np.asarray(ciede2000_delta_e(lab_a, lab_b), dtype=np.float64)


def compute_mean_ciede2000(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Compute mean CIEDE2000 (``DeltaE00``) optionally restricted to boolean *mask*."""
    de = compute_ciede2000_map(img_a, img_b)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if bool(np.any(m)):
            return float(np.mean(de[m]))
        return 0.0
    return float(np.mean(de))


def compute_eyewear_shadow_residual(
    occluded_rgb: np.ndarray,
    deoccluded_rgb: np.ndarray,
    gt_clean_rgb: np.ndarray,
    roi_mask: np.ndarray,
) -> dict[str, float]:
    """Quantify eyewear frame & cast-shadow residual (DeltaE00 and CIELAB L*) before vs after."""
    m = np.asarray(roi_mask, dtype=bool)
    if not bool(np.any(m)):
        return {
            "shadow_residual_delta_e00_before": 0.0,
            "shadow_residual_delta_e00_after": 0.0,
            "shadow_residual_lstar_before": 0.0,
            "shadow_residual_lstar_after": 0.0,
            "shadow_residual_reduction_ratio": 0.0,
        }
    occ = np.clip(np.asarray(occluded_rgb, dtype=np.float64), 0.0, 1.0)
    dec = np.clip(np.asarray(deoccluded_rgb, dtype=np.float64), 0.0, 1.0)
    gt = np.clip(np.asarray(gt_clean_rgb, dtype=np.float64), 0.0, 1.0)

    lab_occ = rgb_to_cielab(occ)
    lab_dec = rgb_to_cielab(dec)
    lab_gt = rgb_to_cielab(gt)

    de_before = float(np.mean(ciede2000_delta_e(lab_occ, lab_gt)[m]))
    de_after = float(np.mean(ciede2000_delta_e(lab_dec, lab_gt)[m]))
    lstar_before = float(np.mean(np.abs(lab_occ[..., 0] - lab_gt[..., 0])[m]))
    lstar_after = float(np.mean(np.abs(lab_dec[..., 0] - lab_gt[..., 0])[m]))
    reduction = (de_before - de_after) / max(de_before, 1e-6)
    return {
        "shadow_residual_delta_e00_before": de_before,
        "shadow_residual_delta_e00_after": de_after,
        "shadow_residual_lstar_before": lstar_before,
        "shadow_residual_lstar_after": lstar_after,
        "shadow_residual_reduction_ratio": float(reduction),
    }


def compute_beard_segmentation_metrics(
    pred_density_mask: np.ndarray,
    gt_beard_mask: np.ndarray,
    lower_face_roi: np.ndarray,
    *,
    threshold: float = 0.30,
) -> dict[str, float]:
    """Compute beard-density recall, precision, F1, IoU, and false-positive rate against GT."""
    roi = np.asarray(lower_face_roi, dtype=bool)
    pred = (np.asarray(pred_density_mask, dtype=np.float32) >= float(threshold)) & roi
    gt = np.asarray(gt_beard_mask, dtype=bool) & roi

    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & (~gt)))
    fn = int(np.sum((~pred) & gt))
    tn = int(np.sum((~pred) & (~gt) & roi))

    recall = float(tp) / float(max(tp + fn, 1)) if (tp + fn) > 0 else 1.0
    precision = float(tp) / float(max(tp + fp, 1)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-9 else 0.0
    union = tp + fp + fn
    iou = float(tp) / float(union) if union > 0 else 1.0
    fpr = float(fp) / float(max(fp + tn, 1)) if (fp + tn) > 0 else 0.0
    return {
        "beard_recall": recall,
        "beard_precision": precision,
        "beard_f1": f1,
        "beard_iou": iou,
        "beard_false_positive_rate": fpr,
    }


def _build_canonical_landmarks_68(size: int) -> np.ndarray:
    """Build deterministic 68-point iBUG facial landmarks matching the synthetic face oval."""
    s = float(size)
    pts = np.zeros((68, 2), dtype=np.float32)
    # Jawline 0..16: smooth U-contour along lower/side face oval
    angles = np.linspace(np.pi * 0.92, np.pi * 0.08, 17)
    pts[0:17, 0] = s * (0.50 + 0.30 * np.cos(angles))
    pts[0:17, 1] = s * (0.50 + 0.37 * np.sin(angles))
    # Left brow 17..21, Right brow 22..26
    pts[17:22, 0] = np.linspace(s * 0.28, s * 0.44, 5)
    pts[17:22, 1] = s * np.array([0.33, 0.31, 0.305, 0.31, 0.325])
    pts[22:27, 0] = np.linspace(s * 0.56, s * 0.72, 5)
    pts[22:27, 1] = s * np.array([0.325, 0.31, 0.305, 0.31, 0.33])
    # Nose bridge 27..30, lower nose 31..35 (index 33 = nose base)
    pts[27:31, 0] = s * 0.50
    pts[27:31, 1] = np.linspace(s * 0.37, s * 0.54, 4)
    pts[31:36, 0] = np.linspace(s * 0.44, s * 0.56, 5)
    pts[31:36, 1] = s * np.array([0.555, 0.565, 0.57, 0.565, 0.555])
    # Left eye 36..41, Right eye 42..47
    for start, cx in ((36, 0.37), (42, 0.63)):
        theta = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        pts[start : start + 6, 0] = s * (cx + 0.055 * np.cos(theta))
        pts[start : start + 6, 1] = s * (0.41 + 0.025 * np.sin(theta))
    # Outer lips 48..59, Inner lips 60..67
    theta_o = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    pts[48:60, 0] = s * (0.50 + 0.095 * np.cos(theta_o))
    pts[48:60, 1] = s * (0.67 + 0.032 * np.sin(theta_o))
    theta_i = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    pts[60:68, 0] = s * (0.50 + 0.065 * np.cos(theta_i))
    pts[60:68, 1] = s * (0.67 + 0.015 * np.sin(theta_i))
    return pts


def synthesize_facial_hair_eyewear_case(
    case_id: FacialHairEyewearCaseKind,
    *,
    skin_profile: str = "fitz_iii",
    resolution: int = 128,
    seed: int | None = None,
) -> FacialHairEyewearSample:
    """Synthesize a deterministic, physically structured synthetic facial benchmark case."""
    res = int(max(96, resolution))
    eff_seed = _case_seed(case_id, skin_profile) if seed is None else int(seed)
    rng = np.random.default_rng(eff_seed)
    base_rgb = np.array(
        _FITZPATRICK_PORTRAIT_BASES.get(skin_profile, _FITZPATRICK_PORTRAIT_BASES["fitz_iii"]),
        dtype=np.float32,
    )

    yy, xx = np.mgrid[0:res, 0:res]
    yn = yy.astype(np.float32) / float(res)
    xn = xx.astype(np.float32) / float(res)
    landmarks_68 = _build_canonical_landmarks_68(res)

    bg_rgb = np.array([0.14, 0.15, 0.17], dtype=np.float32)
    clean = np.broadcast_to(bg_rgb, (res, res, 3)).copy()
    pm = np.zeros((res, res), dtype=np.uint8)

    # Canonical face oval + gentle natural melanin/blush micro-variation (smooth skin)
    face_oval = ((yn - 0.50) / 0.39) ** 2 + ((xn - 0.50) / 0.31) ** 2 <= 1.0
    pm[face_oval] = 1
    cheek_blush = np.exp(-(((xn - 0.34) / 0.10) ** 2 + ((yn - 0.53) / 0.09) ** 2)) + np.exp(
        -(((xn - 0.66) / 0.10) ** 2 + ((yn - 0.53) / 0.09) ** 2)
    )
    subtle_melanin = 0.014 * np.sin(2.0 * np.pi * xn * 3.0) * np.cos(2.0 * np.pi * yn * 2.5)
    skin_field = np.broadcast_to(base_rgb, (res, res, 3)).copy()
    skin_field += subtle_melanin[..., None].astype(np.float32)
    skin_field[..., 0] = np.clip(skin_field[..., 0] + 0.025 * cheek_blush, 0.06, 0.94)
    skin_field[..., 1] = np.clip(skin_field[..., 1] - 0.008 * cheek_blush, 0.05, 0.92)
    clean[face_oval] = skin_field[face_oval]

    # Nose (10), Eyes (4, 5), Upper/Lower Lips (12, 13)
    nose = ((yn - 0.49) / 0.09) ** 2 + ((xn - 0.50) / 0.048) ** 2 <= 1.0
    pm[nose] = 10
    l_eye = ((yn - 0.41) / 0.024) ** 2 + ((xn - 0.37) / 0.052) ** 2 <= 1.0
    r_eye = ((yn - 0.41) / 0.024) ** 2 + ((xn - 0.63) / 0.052) ** 2 <= 1.0
    pm[l_eye] = 4
    pm[r_eye] = 5
    clean[l_eye | r_eye] = np.array([0.20, 0.18, 0.17], dtype=np.float32)

    u_lip = ((yn - 0.655) / 0.018) ** 2 + ((xn - 0.50) / 0.088) ** 2 <= 1.0
    l_lip = ((yn - 0.682) / 0.020) ** 2 + ((xn - 0.50) / 0.082) ** 2 <= 1.0
    pm[u_lip] = 12
    pm[l_lip] = 13
    lip_col = np.clip(base_rgb * np.array([0.96, 0.66, 0.64], dtype=np.float32), 0.08, 0.85)
    clean[u_lip | l_lip] = lip_col

    # Eyebrows (2=l_brow, 3=r_brow): arched vs bold straight multi-stroke hair textures
    bold_brows = case_id == "eyebrow_extract"
    brow_half_h = 0.024 if bold_brows else 0.016
    arch_amp = 0.006 if bold_brows else 0.018
    l_brow_center = 0.320 - arch_amp * np.exp(-(((xn - 0.365) / 0.055) ** 2))
    r_brow_center = 0.320 - arch_amp * np.exp(-(((xn - 0.635) / 0.055) ** 2))
    l_brow = (np.abs(yn - l_brow_center) <= brow_half_h) & (xn >= 0.275) & (xn <= 0.445)
    r_brow = (np.abs(yn - r_brow_center) <= brow_half_h) & (xn >= 0.555) & (xn <= 0.725)
    pm[l_brow] = 2
    pm[r_brow] = 3
    brow_mask = l_brow | r_brow

    # Directional angled eyebrow strokes (outward + upward micro-strands)
    brow_stroke = 0.55 + 0.45 * np.sin(2.0 * np.pi * ((xn * 34.0) + np.sign(xn - 0.5) * yn * 22.0))
    brow_hair_col = (
        np.array([0.11, 0.085, 0.075], dtype=np.float32)
        if bold_brows
        else np.array([0.16, 0.125, 0.105], dtype=np.float32)
    )
    brow_alpha = np.clip((0.78 if bold_brows else 0.68) * (0.65 + 0.35 * brow_stroke), 0.35, 0.95)
    clean_with_brows = clean.copy()
    clean_with_brows[brow_mask] = (
        clean[brow_mask] * (1.0 - brow_alpha[brow_mask, None])
        + brow_hair_col * brow_alpha[brow_mask, None]
    ).astype(np.float32)

    obs = clean_with_brows.copy()
    beard_mask = np.zeros((res, res), dtype=bool)
    eyewear_mask = np.zeros((res, res), dtype=bool)
    cast_shadow_mask = np.zeros((res, res), dtype=bool)

    # 1. Stubble / Full Beard directional Gabor/bristle hair synthesis
    if case_id in ("stubble_short", "beard_full"):
        is_full = case_id == "beard_full"
        # Anatomically structured jawline + chin + mustache/upper-lip envelope
        lip_guard = dilate_binary_mask(u_lip | l_lip, max(1, res // 64))
        jaw_y_top = 0.575 if is_full else 0.600
        jaw_chin = face_oval & (yn >= jaw_y_top) & (yn <= 0.885) & (~lip_guard)
        mustache = (
            face_oval & (yn >= 0.585) & (yn <= 0.640) & (np.abs(xn - 0.50) <= 0.115) & (~lip_guard)
        )
        beard_mask = (jaw_chin | mustache) & np.isin(pm, [1, 10])

        # Directional bristle strokes oriented along jawline/chin growth vectors
        angle = np.arctan2(yn - 0.55, xn - 0.50)
        u_rot = xn * np.cos(0.5 * angle) + yn * np.sin(0.5 * angle)
        v_rot = -xn * np.sin(0.5 * angle) + yn * np.cos(0.5 * angle)
        freq = 36.0 if is_full else 28.0
        gabor_strokes = 0.5 + 0.5 * np.sin(
            2.0 * np.pi * (u_rot * freq + 0.35 * np.sin(2.0 * np.pi * v_rot * 10.0))
        )
        cross_strokes = 0.5 + 0.5 * np.cos(2.0 * np.pi * (v_rot * (freq * 0.72)))
        follicle = rng.uniform(0.0, 1.0, size=(res, res)).astype(np.float32)

        # Modulate high-frequency hair contrast + realistic cooler stubble/beard melanin tint
        hair_pattern = np.clip(
            0.48 * gabor_strokes + 0.28 * cross_strokes + 0.24 * follicle, 0.0, 1.0
        )
        hair_rgb = (
            np.array([0.035, 0.03, 0.035], dtype=np.float32)
            if is_full
            else np.array([0.055, 0.05, 0.055], dtype=np.float32)
        )
        base_blend = 0.58 if is_full else 0.34
        hf_amp = 0.36 if is_full else 0.34
        alpha = np.clip(base_blend + hf_amp * hair_pattern, 0.0, 0.94).astype(np.float32)
        obs[beard_mask] = (
            obs[beard_mask] * (1.0 - alpha[beard_mask, None]) + hair_rgb * alpha[beard_mask, None]
        ).astype(np.float32)

    # 2. Eyewear Occlusion (dark frames + nose-bridge + temples + directional cast shadow)
    if case_id in ("eyewear_frames", "eyewear_cast_shadow"):
        rim_thick = max(2, res // 38)
        # Left & right spectacle rims (annular rounded frames)
        l_outer = ((yn - 0.415) / 0.068) ** 2 + ((xn - 0.365) / 0.095) ** 2 <= 1.0
        l_inner = ((yn - 0.415) / 0.048) ** 2 + ((xn - 0.365) / 0.074) ** 2 <= 1.0
        r_outer = ((yn - 0.415) / 0.068) ** 2 + ((xn - 0.635) / 0.095) ** 2 <= 1.0
        r_inner = ((yn - 0.415) / 0.048) ** 2 + ((xn - 0.635) / 0.074) ** 2 <= 1.0
        bridge = (np.abs(yn - 0.405) <= 0.012) & (xn >= 0.455) & (xn <= 0.545)
        temples = (
            (np.abs(yn - 0.405) <= 0.011)
            & (((xn >= 0.19) & (xn <= 0.275)) | ((xn >= 0.725) & (xn <= 0.81)))
            & face_oval
        )
        eyewear_mask = (l_outer & (~l_inner)) | (r_outer & (~r_inner)) | bridge | temples
        pm[eyewear_mask] = EYEWEAR_PARSING_ID
        frame_rgb = np.array([0.04, 0.04, 0.05], dtype=np.float32)
        obs[eyewear_mask] = frame_rgb

        if case_id == "eyewear_cast_shadow":
            # Cast shadow shifted downward/rightward beneath rims + nose-pad indentation shadows
            shift_y = max(3, round(res * 0.032))
            shift_x = max(1, round(res * 0.010))
            shifted = np.zeros_like(eyewear_mask, dtype=bool)
            shifted[shift_y:, shift_x:] = eyewear_mask[:-shift_y, :-shift_x]
            penumbra = dilate_binary_mask(shifted, max(2, rim_thick)) & (~eyewear_mask)
            nose_pads = (((yn - 0.445) / 0.022) ** 2 + ((xn - 0.462) / 0.018) ** 2 <= 1.0) | (
                ((yn - 0.445) / 0.022) ** 2 + ((xn - 0.538) / 0.018) ** 2 <= 1.0
            )
            cast_shadow_mask = (
                (penumbra | nose_pads) & face_oval & (~eyewear_mask) & (~(l_eye | r_eye))
            )
            # Physically attenuate skin luminance (~45% shadow darkening) + cool shadow tint
            shadow_atten = np.array([0.46, 0.47, 0.52], dtype=np.float32)
            obs[cast_shadow_mask] = np.clip(obs[cast_shadow_mask] * shadow_atten, 0.03, 1.0)

    skin_no_brow_mask = np.isin(pm, [1, 10]) & (~eyewear_mask) & (~brow_mask)

    return FacialHairEyewearSample(
        case_id=case_id,
        skin_profile=skin_profile,
        resolution=res,
        seed=eff_seed,
        image_rgb=np.clip(obs, 0.0, 1.0).astype(np.float32),
        clean_albedo_rgb=np.clip(clean_with_brows, 0.0, 1.0).astype(np.float32),
        parsing_mask=pm,
        landmarks_68_px=landmarks_68,
        beard_mask=beard_mask,
        eyewear_mask=eyewear_mask,
        cast_shadow_mask=cast_shadow_mask,
        brow_mask=brow_mask,
        skin_no_brow_mask=skin_no_brow_mask,
    )


def evaluate_hair_eyewear_case(
    sample: FacialHairEyewearSample,
    *,
    beard_estimator: Callable[..., dict[str, Any]] = estimate_beard_density_gabor,
    eyewear_deoccluder: Callable[..., dict[str, Any]] = deocclude_eyewear_2d,
    eyebrow_decoupler: Callable[..., dict[str, Any]] = decouple_eyebrow_skin_mask,
    beard_threshold: float = 0.22,
) -> FacialHairEyewearCaseMetrics:
    """Run quantitative evaluation on one stubble / eyewear / eyebrow benchmark case."""
    metrics = FacialHairEyewearCaseMetrics(
        case_id=sample.case_id,
        skin_profile=sample.skin_profile,
    )
    violations: list[str] = []

    # 1. Eyebrow decoupling + CIEDE2000 skin & brow preservation check
    brow_mode = (
        "extract_style_from_photo" if sample.case_id == "eyebrow_extract" else "preserve_target"
    )
    brow_res = eyebrow_decoupler(
        sample.image_rgb,
        sample.parsing_mask,
        preserve_eyebrows_mode=brow_mode,
    )
    shave_res = eyebrow_decoupler(
        sample.image_rgb,
        sample.parsing_mask,
        preserve_eyebrows_mode="shave",
    )
    metrics.brows_excluded_from_skin_bake = bool(
        brow_res["eyebrow_style"]["brows_excluded_from_skin_bake"]
    )
    metrics.eyebrow_delta_e00 = compute_mean_ciede2000(
        brow_res["image_rgb"], sample.clean_albedo_rgb, mask=sample.brow_mask
    )
    metrics.eyebrow_shave_delta_e00 = compute_mean_ciede2000(
        shave_res["image_rgb"], sample.clean_albedo_rgb, mask=sample.brow_mask
    )

    # 2. Eyewear 2D de-occlusion + glasses-shadow residual (DeltaE00 & L*)
    if sample.case_id in ("eyewear_frames", "eyewear_cast_shadow"):
        eyewear_res = eyewear_deoccluder(
            sample.image_rgb,
            sample.parsing_mask,
            dilate_px=10,
            remove_eyewear_occlusion=True,
        )
        eval_roi = (sample.eyewear_mask | sample.cast_shadow_mask | eyewear_res["dilated_mask"]) & (
            ~np.isin(sample.parsing_mask, [4, 5])
        )
        res_stats = compute_eyewear_shadow_residual(
            sample.image_rgb,
            eyewear_res["image_rgb_clean"],
            sample.clean_albedo_rgb,
            eval_roi,
        )
        metrics.shadow_residual_delta_e00_before = res_stats["shadow_residual_delta_e00_before"]
        metrics.shadow_residual_delta_e00_after = res_stats["shadow_residual_delta_e00_after"]
        metrics.shadow_residual_lstar_before = res_stats["shadow_residual_lstar_before"]
        metrics.shadow_residual_lstar_after = res_stats["shadow_residual_lstar_after"]
        metrics.shadow_residual_reduction_ratio = res_stats["shadow_residual_reduction_ratio"]
        metrics.skin_delta_e00 = compute_mean_ciede2000(
            eyewear_res["image_rgb_clean"],
            sample.clean_albedo_rgb,
            mask=sample.skin_no_brow_mask | sample.eyewear_mask | sample.cast_shadow_mask,
        )
        if not (
            metrics.shadow_residual_delta_e00_after < metrics.shadow_residual_delta_e00_before
            and metrics.shadow_residual_reduction_ratio >= 0.50
        ):
            violations.append(
                f"eyewear shadow residual reduction insufficient: "
                f"before={metrics.shadow_residual_delta_e00_before:.2f}, "
                f"after={metrics.shadow_residual_delta_e00_after:.2f}"
            )
    else:
        metrics.skin_delta_e00 = compute_mean_ciede2000(
            brow_res["image_rgb"],
            sample.clean_albedo_rgb,
            mask=sample.skin_no_brow_mask & (~sample.beard_mask),
        )

    # 3. Beard-density estimator recall / precision / F1 / IoU
    if sample.case_id in ("stubble_short", "beard_full", "clean_shaven_control"):
        beard_res = beard_estimator(
            sample.image_rgb,
            sample.parsing_mask,
            sample.landmarks_68_px,
            preserve_beard_mode="match_stubble_density",
        )
        seg = compute_beard_segmentation_metrics(
            beard_res["beard_density_mask"],
            sample.beard_mask,
            beard_res["lower_face_roi"],
            threshold=beard_threshold,
        )
        metrics.beard_recall = seg["beard_recall"]
        metrics.beard_precision = seg["beard_precision"]
        metrics.beard_f1 = seg["beard_f1"]
        metrics.beard_iou = seg["beard_iou"]
        metrics.beard_false_positive_rate = seg["beard_false_positive_rate"]
        metrics.beard_density_score = float(beard_res["beard_density"]["density_score"])
        metrics.beard_category = str(beard_res["beard_density"]["category"])

        if sample.case_id in ("stubble_short", "beard_full"):
            if metrics.beard_recall < 0.75:
                violations.append(f"beard_recall={metrics.beard_recall:.3f} < 0.75")
            if metrics.beard_f1 < 0.70:
                violations.append(f"beard_f1={metrics.beard_f1:.3f} < 0.70")
        elif sample.case_id == "clean_shaven_control" and metrics.beard_false_positive_rate > 0.10:
            violations.append(
                f"clean_shaven false_positive_rate={metrics.beard_false_positive_rate:.3f} > 0.10"
            )

    if sample.case_id in ("eyebrow_preserve", "eyebrow_extract"):
        if not metrics.brows_excluded_from_skin_bake:
            violations.append("brows_excluded_from_skin_bake is False")
        if metrics.eyebrow_delta_e00 > 0.5:
            violations.append(f"eyebrow_delta_e00={metrics.eyebrow_delta_e00:.3f} > 0.5")
        if metrics.eyebrow_shave_delta_e00 <= 5.0:
            violations.append(
                f"shave mode did not alter brows significantly: {metrics.eyebrow_shave_delta_e00:.2f}"
            )

    metrics.violations = violations
    metrics.passed = len(violations) == 0
    return metrics


def run_face_hair_eyewear_benchmark(
    *,
    resolution: int = 128,
    skin_profile: str = "fitz_iii",
    cases: tuple[FacialHairEyewearCaseKind, ...] = CANONICAL_HAIR_EYEWEAR_CASES,
    beard_estimator: Callable[..., dict[str, Any]] = estimate_beard_density_gabor,
    eyewear_deoccluder: Callable[..., dict[str, Any]] = deocclude_eyewear_2d,
    eyebrow_decoupler: Callable[..., dict[str, Any]] = decouple_eyebrow_skin_mask,
) -> FaceHairEyewearBenchReport:
    """Execute full deterministic stubble / eyewear / eyebrow benchmark suite and aggregate metrics."""
    outcomes: list[FacialHairEyewearCaseMetrics] = []
    for cid in cases:
        sample = synthesize_facial_hair_eyewear_case(
            cid, skin_profile=skin_profile, resolution=resolution
        )
        outcomes.append(
            evaluate_hair_eyewear_case(
                sample,
                beard_estimator=beard_estimator,
                eyewear_deoccluder=eyewear_deoccluder,
                eyebrow_decoupler=eyebrow_decoupler,
            )
        )

    beard_cases = [c for c in outcomes if c.case_id in ("stubble_short", "beard_full")]
    eyewear_cases = [c for c in outcomes if c.case_id in ("eyewear_frames", "eyewear_cast_shadow")]
    brow_cases = [c for c in outcomes if c.case_id in ("eyebrow_preserve", "eyebrow_extract")]

    summary: dict[str, float] = {
        "mean_skin_delta_e00": round(float(np.mean([c.skin_delta_e00 for c in outcomes])), 4),
        "mean_beard_recall": round(
            float(np.mean([c.beard_recall for c in beard_cases])) if beard_cases else 0.0, 4
        ),
        "mean_beard_precision": round(
            float(np.mean([c.beard_precision for c in beard_cases])) if beard_cases else 0.0, 4
        ),
        "mean_beard_f1": round(
            float(np.mean([c.beard_f1 for c in beard_cases])) if beard_cases else 0.0, 4
        ),
        "mean_beard_iou": round(
            float(np.mean([c.beard_iou for c in beard_cases])) if beard_cases else 0.0, 4
        ),
        "mean_eyewear_shadow_de00_before": round(
            float(np.mean([c.shadow_residual_delta_e00_before for c in eyewear_cases]))
            if eyewear_cases
            else 0.0,
            4,
        ),
        "mean_eyewear_shadow_de00_after": round(
            float(np.mean([c.shadow_residual_delta_e00_after for c in eyewear_cases]))
            if eyewear_cases
            else 0.0,
            4,
        ),
        "mean_eyewear_shadow_reduction_ratio": round(
            float(np.mean([c.shadow_residual_reduction_ratio for c in eyewear_cases]))
            if eyewear_cases
            else 0.0,
            4,
        ),
        "mean_eyebrow_preserve_delta_e00": round(
            float(np.mean([c.eyebrow_delta_e00 for c in brow_cases])) if brow_cases else 0.0, 4
        ),
    }
    all_violations = [f"{c.case_id}: {v}" for c in outcomes for v in c.violations]
    return FaceHairEyewearBenchReport(
        resolution=resolution,
        skin_profile=skin_profile,
        cases=outcomes,
        summary=summary,
        passed=len(all_violations) == 0,
        violations=all_violations,
    )


__all__ = [
    "CANONICAL_HAIR_EYEWEAR_CASES",
    "EYEBROW_PARSING_IDS",
    "EYEWEAR_PARSING_ID",
    "FaceHairEyewearBenchReport",
    "FacialHairEyewearCaseKind",
    "FacialHairEyewearCaseMetrics",
    "FacialHairEyewearSample",
    "compute_beard_segmentation_metrics",
    "compute_ciede2000_map",
    "compute_eyewear_shadow_residual",
    "compute_mean_ciede2000",
    "evaluate_hair_eyewear_case",
    "run_face_hair_eyewear_benchmark",
    "synthesize_facial_hair_eyewear_case",
]

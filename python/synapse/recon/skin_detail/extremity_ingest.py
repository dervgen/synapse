# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Anatomical landmark ingestion & vectorized UV region/prior masks (SYN-RFC-0080 PR-EX02).

Provides:
- ``Hand21Landmarks`` (21 anatomical UV points: wrist + 5 digits × 4) and
  ``Foot24Landmarks`` (24 anatomical UV points: malleoli/achilles/heel + 5 toes × 4).
- Deterministic canonical UV template generators and strict JSON loader.
- Pure vectorized NumPy soft-edge non-overlapping multi-atlas RGBA mask generator
  (``build_extremity_region_mask_atlases``) plus anatomical prior masks
  (``glabrous_mask``, ``nail_plate_mask``, ``callus_mask``, ``dorsum_mask``, ``tendon_mask``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon.skin_detail.extremity_contracts import (
    ExtremityDomain,
    ExtremityWrinkleBindingSpec,
    default_foot_ankle_wrinkle_bindings,
    default_full_hand_wrinkle_bindings,
)

HAND_21_LANDMARK_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)

FOOT_24_LANDMARK_NAMES: tuple[str, ...] = (
    "ankle_medial",
    "ankle_lateral",
    "achilles_tendon",
    "heel_plantar",
    "toe_hallux_mtp",
    "toe_index_mtp",
    "toe_middle_mtp",
    "toe_ring_mtp",
    "toe_pinky_mtp",
    "toe_hallux_ip",
    "toe_index_ip",
    "toe_middle_ip",
    "toe_ring_ip",
    "toe_pinky_ip",
    "toe_hallux_tip",
    "toe_index_tip",
    "toe_middle_tip",
    "toe_ring_tip",
    "toe_pinky_tip",
    "toe_hallux_nail_bed",
    "toe_index_nail_bed",
    "toe_middle_nail_bed",
    "toe_ring_nail_bed",
    "toe_pinky_nail_bed",
)


def _validate_uv_points(points: list[tuple[float, float]], expected_len: int, label: str) -> None:
    if len(points) != expected_len:
        raise ValueError(
            f"{label} requires exactly {expected_len} UV landmarks, got {len(points)}."
        )
    for idx, (u, v) in enumerate(points):
        if not (math.isfinite(u) and math.isfinite(v)):
            raise ValueError(f"{label} landmark[{idx}] is non-finite: ({u}, {v}).")
        if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
            raise ValueError(f"{label} landmark[{idx}] out of [0, 1]^2 UV range: ({u}, {v}).")


class Hand21Landmarks(BaseModel):
    """Canonical 21-point hand UV landmarks in normalized ``[0, 1]^2`` coordinates."""

    side: Literal["l", "r"] = "l"
    points_uv: list[tuple[float, float]] = Field(..., min_length=21, max_length=21)

    @model_validator(mode="after")
    def _check_points(self) -> Hand21Landmarks:
        _validate_uv_points(self.points_uv, 21, "Hand21Landmarks")
        return self

    def as_array(self) -> np.ndarray:
        return np.asarray(self.points_uv, dtype=np.float64)

    def to_named_dict(self) -> dict[str, tuple[float, float]]:
        return dict(zip(HAND_21_LANDMARK_NAMES, self.points_uv, strict=True))


class Foot24Landmarks(BaseModel):
    """Canonical 24-point foot & ankle UV landmarks in normalized ``[0, 1]^2`` coordinates."""

    side: Literal["l", "r"] = "l"
    points_uv: list[tuple[float, float]] = Field(..., min_length=24, max_length=24)

    @model_validator(mode="after")
    def _check_points(self) -> Foot24Landmarks:
        _validate_uv_points(self.points_uv, 24, "Foot24Landmarks")
        return self

    def as_array(self) -> np.ndarray:
        return np.asarray(self.points_uv, dtype=np.float64)

    def to_named_dict(self) -> dict[str, tuple[float, float]]:
        return dict(zip(FOOT_24_LANDMARK_NAMES, self.points_uv, strict=True))


@dataclass(frozen=True)
class ExtremityAnatomicalMasks:
    """Multi-atlas soft-edge region masks and anatomical PBR prior masks."""

    region_mask_atlases: list[np.ndarray]
    glabrous_mask: np.ndarray
    nail_plate_mask: np.ndarray
    callus_mask: np.ndarray
    dorsum_mask: np.ndarray
    tendon_mask: np.ndarray
    nail_growth_axis_uv: tuple[float, float]


def _mirror_uv_if_right(
    pts: list[tuple[float, float]], side: Literal["l", "r"]
) -> list[tuple[float, float]]:
    if side == "l":
        return pts
    return [(round(1.0 - u, 5), v) for u, v in pts]


def canonical_hand_21_landmarks(
    side: Literal["l", "r"] = "l",
    pose: Literal["neutral", "flexed"] = "neutral",
) -> Hand21Landmarks:
    """Generate deterministic canonical 21-point hand UV landmarks."""
    neutral_l: list[tuple[float, float]] = [
        (0.50, 0.90),  # 0 wrist
        (0.28, 0.76),  # 1 thumb_cmc
        (0.20, 0.62),  # 2 thumb_mcp
        (0.16, 0.48),  # 3 thumb_ip
        (0.14, 0.36),  # 4 thumb_tip
        (0.36, 0.58),  # 5 index_mcp
        (0.35, 0.42),  # 6 index_pip
        (0.35, 0.28),  # 7 index_dip
        (0.35, 0.16),  # 8 index_tip
        (0.50, 0.56),  # 9 middle_mcp
        (0.50, 0.38),  # 10 middle_pip
        (0.50, 0.24),  # 11 middle_dip
        (0.50, 0.12),  # 12 middle_tip
        (0.64, 0.58),  # 13 ring_mcp
        (0.64, 0.41),  # 14 ring_pip
        (0.64, 0.27),  # 15 ring_dip
        (0.64, 0.15),  # 16 ring_tip
        (0.77, 0.62),  # 17 pinky_mcp
        (0.78, 0.48),  # 18 pinky_pip
        (0.78, 0.36),  # 19 pinky_dip
        (0.78, 0.25),  # 20 pinky_tip
    ]
    if pose == "flexed":
        # Fist / cupped flexion shortens projected phalanx lengths toward the palm.
        pts = []
        for idx, (u, v) in enumerate(neutral_l):
            if idx == 0:
                pts.append((u, v))
            elif idx in (1, 2, 3, 4):
                step = idx
                pts.append((round(u + 0.015 * step, 5), round(v + 0.022 * step, 5)))
            else:
                local = (idx - 5) % 4
                pts.append((u, round(v + 0.032 * local, 5)))
    else:
        pts = neutral_l
    return Hand21Landmarks(side=side, points_uv=_mirror_uv_if_right(pts, side))


def canonical_foot_24_landmarks(
    side: Literal["l", "r"] = "l",
    pose: Literal["neutral", "flexed"] = "neutral",
) -> Foot24Landmarks:
    """Generate deterministic canonical 24-point foot & ankle UV landmarks."""
    neutral_l: list[tuple[float, float]] = [
        (0.30, 0.68),  # 0 ankle_medial
        (0.70, 0.68),  # 1 ankle_lateral
        (0.50, 0.74),  # 2 achilles_tendon
        (0.50, 0.88),  # 3 heel_plantar
        # 4..8: 5 toe MTP
        (0.26, 0.38),
        (0.40, 0.36),
        (0.52, 0.38),
        (0.64, 0.41),
        (0.75, 0.45),
        # 9..13: 5 toe IP
        (0.26, 0.26),
        (0.40, 0.24),
        (0.52, 0.26),
        (0.64, 0.29),
        (0.75, 0.34),
        # 14..18: 5 toe tip
        (0.26, 0.14),
        (0.40, 0.12),
        (0.52, 0.15),
        (0.64, 0.19),
        (0.75, 0.24),
        # 19..23: 5 toe nail bed
        (0.26, 0.17),
        (0.40, 0.15),
        (0.52, 0.18),
        (0.64, 0.22),
        (0.75, 0.27),
    ]
    if pose == "flexed":
        # Plantarflexion / tiptoe curls toes downward and compresses ankle/achilles.
        pts = []
        for idx, (u, v) in enumerate(neutral_l):
            if idx in (0, 1):
                pts.append((u, round(v - 0.015, 5)))
            elif idx in (2, 3):
                pts.append((u, round(v - 0.025, 5)))
            elif 4 <= idx <= 8:
                pts.append((u, round(v + 0.012, 5)))
            elif 9 <= idx <= 13:
                pts.append((u, round(v + 0.032, 5)))
            else:
                pts.append((u, round(v + 0.048, 5)))
    else:
        pts = neutral_l
    return Foot24Landmarks(side=side, points_uv=_mirror_uv_if_right(pts, side))


def _parse_points_list(raw: Any) -> list[tuple[float, float]]:
    if not isinstance(raw, list):
        raise ContractValidationError(
            "Landmark JSON array must be a list of [u, v] pairs.",
            agent_fix_hint="Provide [[u0, v0], ...] normalized UV coordinates.",
        )
    out: list[tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ContractValidationError(
                f"Invalid landmark coordinate entry: {item!r}.",
                agent_fix_hint="Each landmark must be a 2-element [u, v] list.",
            )
        out.append((float(item[0]), float(item[1])))
    return out


def load_extremity_landmarks_json(
    path: str | Path,
    domain: ExtremityDomain,
    *,
    side: Literal["l", "r"] = "l",
) -> tuple[Hand21Landmarks | Foot24Landmarks, Hand21Landmarks | Foot24Landmarks | None]:
    """Load neutral (and optional flexed) extremity UV landmarks from JSON."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"Extremity landmarks JSON not found: {p}",
            agent_fix_hint="Provide a valid path to a hand 21-pt or foot 24-pt landmarks JSON file.",
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ContractValidationError(
            f"Landmarks JSON root must be an object, got {type(raw).__name__}.",
            agent_fix_hint="Use {'neutral': [[u, v], ...], 'flexed': [[u, v], ...]}.",
        )
    resolved_side: Literal["l", "r"] = raw.get("side", side)
    neu_raw = raw.get("neutral", raw.get("points_uv"))
    flx_raw = raw.get("flexed")

    if domain == "foot_ankle":
        neu_obj: Hand21Landmarks | Foot24Landmarks = Foot24Landmarks(
            side=resolved_side, points_uv=_parse_points_list(neu_raw)
        )
        flx_obj: Hand21Landmarks | Foot24Landmarks | None = (
            Foot24Landmarks(side=resolved_side, points_uv=_parse_points_list(flx_raw))
            if flx_raw is not None
            else None
        )
        return neu_obj, flx_obj

    neu_obj = Hand21Landmarks(side=resolved_side, points_uv=_parse_points_list(neu_raw))
    flx_obj = (
        Hand21Landmarks(side=resolved_side, points_uv=_parse_points_list(flx_raw))
        if flx_raw is not None
        else None
    )
    return neu_obj, flx_obj


def _gaussian_blob(
    uu: np.ndarray,
    vv: np.ndarray,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
) -> np.ndarray:
    dx = (uu - float(cx)) / max(float(sx), 1e-4)
    dy = (vv - float(cy)) / max(float(sy), 1e-4)
    return np.asarray(np.exp(-0.5 * (dx * dx + dy * dy)), dtype=np.float32)


def _segment_capsule(
    uu: np.ndarray,
    vv: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    radius: float,
) -> np.ndarray:
    """Vectorized soft Gaussian capsule around UV line segment ``p0 -> p1``."""
    ax, ay = float(p0[0]), float(p0[1])
    bx, by = float(p1[0]), float(p1[1])
    abx = bx - ax
    aby = by - ay
    ab2 = max(abx * abx + aby * aby, 1e-10)
    t = np.clip(((uu - ax) * abx + (vv - ay) * aby) / ab2, 0.0, 1.0)
    px = ax + t * abx
    py = ay + t * aby
    d2 = (uu - px) ** 2 + (vv - py) ** 2
    return np.asarray(np.exp(-0.5 * d2 / max(float(radius) ** 2, 1e-8)), dtype=np.float32)


def _hand_region_center_and_sigma(
    region: str, pts: np.ndarray
) -> tuple[float, float, float, float]:
    """Map hand region identifier to ``(cx, cy, sx, sy)`` anchored on 21 landmarks."""
    region_idx: dict[str, tuple[int, float, float]] = {
        "hand_thumb_cmc": (1, 0.055, 0.055),
        "hand_thumb_mcp": (2, 0.048, 0.048),
        "hand_thumb_ip": (3, 0.045, 0.045),
        "hand_index_mcp": (5, 0.048, 0.048),
        "hand_index_pip": (6, 0.044, 0.044),
        "hand_index_dip": (7, 0.042, 0.042),
        "hand_middle_mcp": (9, 0.048, 0.048),
        "hand_middle_pip": (10, 0.044, 0.044),
        "hand_middle_dip": (11, 0.042, 0.042),
        "hand_ring_mcp": (13, 0.048, 0.048),
        "hand_ring_pip": (14, 0.044, 0.044),
        "hand_ring_dip": (15, 0.042, 0.042),
        "hand_pinky_mcp": (17, 0.046, 0.046),
        "hand_pinky_pip": (18, 0.042, 0.042),
        "hand_pinky_dip": (19, 0.040, 0.040),
        "hand_dorsal_mcp": (9, 0.14, 0.06),
        "hand_dorsal_pip": (10, 0.14, 0.06),
        "hand_dorsal_dip": (11, 0.14, 0.05),
    }
    if region in region_idx:
        i, sx, sy = region_idx[region]
        return float(pts[i, 0]), float(pts[i, 1]), sx, sy
    if region == "hand_palmar_flexion":
        cx = float(0.5 * (pts[0, 0] + pts[9, 0]))
        cy = float(0.55 * pts[0, 1] + 0.45 * pts[9, 1])
        return cx, cy, 0.12, 0.065
    if region == "hand_thenar":
        cx = float(0.65 * pts[1, 0] + 0.35 * pts[0, 0])
        cy = float(0.55 * pts[1, 1] + 0.45 * pts[0, 1])
        return cx, cy, 0.08, 0.07
    if region == "hand_hypothenar":
        cx = float(0.65 * pts[17, 0] + 0.35 * pts[0, 0])
        cy = float(0.45 * pts[17, 1] + 0.55 * pts[0, 1])
        return cx, cy, 0.08, 0.075
    if region == "hand_nail_cuticle":
        return float(pts[12, 0]), float(pts[12, 1]), 0.20, 0.045
    return float(pts[0, 0]), float(pts[0, 1]), 0.10, 0.08


def _foot_region_center_and_sigma(
    region: str, bone_name: str, pts: np.ndarray
) -> tuple[float, float, float, float]:
    """Map foot/ankle region & 103-bone name to ``(cx, cy, sx, sy)`` on 24 landmarks."""
    toe_offsets = {"hallux": 0, "index": 1, "middle": 2, "ring": 3, "pinky": 4}
    for toe, off in toe_offsets.items():
        if f"toe_{toe}_" in bone_name:
            idx = (4 + off) if region == "foot_toe_mtp" else (9 + off)
            return float(pts[idx, 0]), float(pts[idx, 1]), 0.048, 0.042
    if region == "ankle_anterior_crease":
        cx = float(0.5 * (pts[0, 0] + pts[1, 0]))
        cy = float(0.5 * (pts[0, 1] + pts[1, 1]) - 0.04)
        return cx, cy, 0.14, 0.055
    if region == "ankle_achilles_fold":
        return float(pts[2, 0]), float(pts[2, 1]), 0.11, 0.055
    if region == "ankle_malleolus_stretch":
        return float(pts[0, 0]), float(pts[0, 1]), 0.09, 0.06
    if region == "foot_dorsum_tendon":
        cx = float(0.5 * (pts[0, 0] + pts[1, 0]))
        cy = float(0.5 * (pts[0, 1] + pts[6, 1]))
        return cx, cy, 0.16, 0.08
    if region == "foot_plantar_arch":
        cx = float(0.5 * (pts[3, 0] + pts[4, 0]))
        cy = float(0.75 * pts[3, 1] + 0.25 * pts[4, 1])
        return cx, cy, 0.13, 0.06
    if region == "foot_heel_callus":
        return float(pts[3, 0]), float(pts[3, 1]), 0.15, 0.065
    return float(pts[6, 0]), float(pts[6, 1]), 0.12, 0.08


def build_extremity_region_mask_atlases(
    *,
    height: int,
    width: int,
    domain: ExtremityDomain,
    side: Literal["l", "r"] = "l",
    landmarks: Hand21Landmarks | Foot24Landmarks | np.ndarray | None = None,
    bindings: Sequence[ExtremityWrinkleBindingSpec] | None = None,
) -> ExtremityAnatomicalMasks:
    """Build non-overlapping soft-edge RGBA mask atlases and anatomical prior masks.

    Pure vectorized NumPy: at every UV texel the sum across all region mask channels
    is guaranteed ``<= 1.0`` (soft partition of unity) with zero per-pixel Python loops.
    """
    h = int(height)
    w = int(width)
    uu, vv = np.meshgrid(
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        np.linspace(0.0, 1.0, h, dtype=np.float32),
    )

    if domain == "foot_ankle":
        resolved_bindings = (
            list(bindings) if bindings is not None else default_foot_ankle_wrinkle_bindings(side)
        )
        pts = (
            landmarks.as_array()
            if isinstance(landmarks, (Hand21Landmarks, Foot24Landmarks))
            else (
                np.asarray(landmarks, dtype=np.float64)
                if landmarks is not None
                else canonical_foot_24_landmarks(side, "neutral").as_array()
            )
        )
    else:
        resolved_bindings = (
            list(bindings) if bindings is not None else default_full_hand_wrinkle_bindings(side)
        )
        pts = (
            landmarks.as_array()
            if isinstance(landmarks, (Hand21Landmarks, Foot24Landmarks))
            else (
                np.asarray(landmarks, dtype=np.float64)
                if landmarks is not None
                else canonical_hand_21_landmarks(side, "neutral").as_array()
            )
        )

    raw_fields: list[np.ndarray] = []
    for b in resolved_bindings:
        if domain == "foot_ankle":
            cx, cy, sx, sy = _foot_region_center_and_sigma(b.region, b.bone_name, pts)
        else:
            cx, cy, sx, sy = _hand_region_center_and_sigma(b.region, pts)
        raw_fields.append(_gaussian_blob(uu, vv, cx, cy, sx, sy))

    if raw_fields:
        stack = np.stack(raw_fields, axis=0)  # (K, H, W)
        envelope = np.clip(np.max(stack, axis=0), 0.0, 1.0)
        sq = stack * stack
        denom = np.maximum(np.sum(sq, axis=0, keepdims=True), 1e-8)
        partitioned = np.clip((sq / denom) * envelope[None, :, :], 0.0, 1.0).astype(np.float32)
    else:
        partitioned = np.zeros((0, h, w), dtype=np.float32)

    atlas_count = max(
        1,
        max((b.mask_atlas_index for b in resolved_bindings), default=0) + 1,
    )
    atlases = [np.zeros((h, w, 4), dtype=np.float32) for _ in range(atlas_count)]
    for idx, b in enumerate(resolved_bindings):
        atlases[b.mask_atlas_index][..., b.mask_channel] = partitioned[idx]

    # Anatomical prior masks (strictly separated to support NEG-EX02, NEG-EX04, NEG-EX05).
    if domain == "foot_ankle":
        nail_mask = np.zeros((h, w), dtype=np.float32)
        for i in range(19, min(24, pts.shape[0])):
            r_u = 0.040 if i == 19 else 0.028
            r_v = 0.032 if i == 19 else 0.024
            nail_mask = np.maximum(
                nail_mask, _gaussian_blob(uu, vv, float(pts[i, 0]), float(pts[i, 1]), r_u, r_v)
            )
        callus_mask = _gaussian_blob(uu, vv, float(pts[3, 0]), float(pts[3, 1]), 0.19, 0.075)
        arch_cx = float(0.5 * (pts[3, 0] + pts[0, 0]))
        arch_cy = float(0.5 * (pts[3, 1] + pts[2, 1]))
        glabrous_mask = np.clip(
            np.maximum(callus_mask, _gaussian_blob(uu, vv, arch_cx, arch_cy, 0.18, 0.065)),
            0.0,
            1.0,
        )
        ankle_mid = (float(0.5 * (pts[0, 0] + pts[1, 0])), float(0.5 * (pts[0, 1] + pts[1, 1])))
        tendon_mask = np.zeros((h, w), dtype=np.float32)
        for mtp_i in range(4, min(9, pts.shape[0])):
            tendon_mask = np.maximum(
                tendon_mask,
                _segment_capsule(
                    uu, vv, ankle_mid, (float(pts[mtp_i, 0]), float(pts[mtp_i, 1])), 0.018
                ),
            )
        raw_dorsum = _gaussian_blob(
            uu, vv, ankle_mid[0], float(0.5 * (ankle_mid[1] + pts[6, 1])), 0.24, 0.13
        )
        dorsum_mask = np.clip(
            raw_dorsum * (1.0 - glabrous_mask) * (1.0 - nail_mask), 0.0, 1.0
        ).astype(np.float32)
    elif domain == "hand_full":
        nail_mask = np.zeros((h, w), dtype=np.float32)
        for tip_i in (4, 8, 12, 16, 20):
            if tip_i < pts.shape[0]:
                nail_mask = np.maximum(
                    nail_mask,
                    _gaussian_blob(
                        uu, vv, float(pts[tip_i, 0]), float(pts[tip_i, 1]), 0.032, 0.030
                    ),
                )
        palm_cx = float(0.5 * (pts[0, 0] + pts[9, 0]))
        palm_cy = float(0.68 * pts[0, 1] + 0.32 * pts[9, 1])
        glabrous_mask = np.clip(
            np.maximum(
                _gaussian_blob(uu, vv, palm_cx, palm_cy, 0.22, 0.11),
                _gaussian_blob(uu, vv, float(pts[1, 0]), float(pts[1, 1]), 0.09, 0.08),
            ),
            0.0,
            1.0,
        ).astype(np.float32)
        callus_mask = np.zeros((h, w), dtype=np.float32)
        tendon_mask = np.zeros((h, w), dtype=np.float32)
        wrist_pt = (float(pts[0, 0]), float(pts[0, 1]))
        for mcp_i in (5, 9, 13, 17):
            if mcp_i < pts.shape[0]:
                tendon_mask = np.maximum(
                    tendon_mask,
                    _segment_capsule(
                        uu, vv, wrist_pt, (float(pts[mcp_i, 0]), float(pts[mcp_i, 1])), 0.015
                    ),
                )
        dorsal_cx = float(pts[9, 0])
        dorsal_cy = float(0.5 * (pts[9, 1] + pts[10, 1]))
        raw_dorsum = _gaussian_blob(uu, vv, dorsal_cx, dorsal_cy, 0.30, 0.16)
        dorsum_mask = np.clip(
            raw_dorsum * (1.0 - glabrous_mask) * (1.0 - nail_mask), 0.0, 1.0
        ).astype(np.float32)
    else:
        nail_mask = np.zeros((h, w), dtype=np.float32)
        glabrous_mask = np.zeros((h, w), dtype=np.float32)
        callus_mask = np.zeros((h, w), dtype=np.float32)
        tendon_mask = np.zeros((h, w), dtype=np.float32)
        dorsum_mask = np.ones((h, w), dtype=np.float32)

    return ExtremityAnatomicalMasks(
        region_mask_atlases=atlases,
        glabrous_mask=glabrous_mask.astype(np.float32),
        nail_plate_mask=nail_mask.astype(np.float32),
        callus_mask=callus_mask.astype(np.float32),
        dorsum_mask=dorsum_mask.astype(np.float32),
        tendon_mask=tendon_mask.astype(np.float32),
        nail_growth_axis_uv=(0.0, -1.0),
    )

"""Tactile surface-sliding, indentation, and anatomical zone estimator (RFC 0094 PR-131-04)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_bridge import get_aether_asset_ir
from synapse.errors import ContractValidationError

TactilePhase = Literal[
    "HoverApproach",
    "LightStroke",
    "SustainedPress",
    "KneadCycle",
    "ViscoelasticRelease",
]

_TISSUE_ZONE_MAP: dict[str, tuple[int, float]] = {
    "cheek": (0, 6.0),
    "lip": (1, 4.5),
    "neck": (2, 7.0),
    "shoulder": (3, 9.5),
    "forearm": (4, 8.0),
    "thigh": (5, 14.0),
    "palm": (6, 5.0),
}


@dataclass(frozen=True)
class TactileSequenceResult:
    """Estimated continuous tactile sliding curve and anatomical tissue zone events."""

    fps: float
    tissue_zone: str
    tissue_zone_id: int
    indentation_mm: np.ndarray
    slide_speed_mps: np.ndarray
    phases: list[TactilePhase]
    surface_anchors: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Serialize tactile event track to JSON-friendly dictionary."""
        return {
            "fps": float(self.fps),
            "frame_count": int(self.indentation_mm.shape[0]),
            "tissue_zone": self.tissue_zone,
            "tissue_zone_id": int(self.tissue_zone_id),
            "peak_indentation_mm": float(np.max(self.indentation_mm))
            if self.indentation_mm.size
            else 0.0,
            "mean_slide_speed_mps": float(np.mean(self.slide_speed_mps))
            if self.slide_speed_mps.size
            else 0.0,
            "phases": list(self.phases),
            "surface_anchors": self.surface_anchors.tolist(),
        }


def _resolve_tissue_zone(zone_hint: str) -> tuple[str, int, float]:
    key = zone_hint.strip().lower()
    if key not in _TISSUE_ZONE_MAP:
        key = "cheek"
    fallback_id, max_depth_mm = _TISSUE_ZONE_MAP[key]
    aether_ir = get_aether_asset_ir()
    if aether_ir is not None and hasattr(aether_ir, "TissueZoneId"):
        enum_cls = aether_ir.TissueZoneId
        for attr_name in dir(enum_cls):
            if key in attr_name.lower():
                try:
                    return key, int(getattr(enum_cls, attr_name)), max_depth_mm
                except Exception:
                    break
    return key, fallback_id, max_depth_mm


def solve_tactile_contact_sequence(
    hand_positions: np.ndarray,
    surface_points: np.ndarray,
    surface_normals: np.ndarray,
    *,
    fps: float = 30.0,
    zone_hint: str = "cheek",
) -> TactileSequenceResult:
    """Project hand trajectories onto target anatomy surface and classify tactile phases."""
    hands = np.asarray(hand_positions, dtype=np.float32)
    pts = np.asarray(surface_points, dtype=np.float32)
    norms = np.asarray(surface_normals, dtype=np.float32)
    if hands.ndim != 2 or hands.shape[1] != 3 or hands.shape[0] == 0:
        raise ContractValidationError(
            f"Expected hand_positions shape (T>0, 3), got {hands.shape}.",
            agent_fix_hint="Supply hand_positions with shape (T, 3).",
        )
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0 or norms.shape != pts.shape:
        raise ContractValidationError(
            f"Expected matching non-empty surface_points/surface_normals (M, 3), got {pts.shape} vs {norms.shape}.",
            agent_fix_hint="Supply surface_points and surface_normals with identical (M, 3) shapes.",
        )

    zone_name, zone_id, max_depth_mm = _resolve_tissue_zone(zone_hint)
    safe_fps = float(fps) if fps > 0.0 else 30.0
    t = int(hands.shape[0])

    # Vectorized nearest surface point + signed normal depth per frame
    diff = hands[:, None, :] - pts[None, :, :]  # (T, M, 3)
    dists = np.linalg.norm(diff, axis=-1)
    nearest_idx = np.argmin(dists, axis=1)
    anchors = pts[nearest_idx]
    anchor_normals = norms[nearest_idx]
    norm_len = np.maximum(np.linalg.norm(anchor_normals, axis=1, keepdims=True), 1e-6)
    unit_n = anchor_normals / norm_len
    signed_m = np.sum((hands - anchors) * unit_n, axis=1)
    indentation_mm = np.clip(-signed_m * 1000.0, 0.0, max_depth_mm).astype(np.float32)

    slide_speed = np.zeros(t, dtype=np.float32)
    if t > 1:
        vel = np.diff(anchors, axis=0) * safe_fps
        v_norm = vel - np.sum(vel * unit_n[1:], axis=1, keepdims=True) * unit_n[1:]
        slide_speed[1:] = np.linalg.norm(v_norm, axis=1).astype(np.float32)

    phases: list[TactilePhase] = []
    for i in range(t):
        depth = float(indentation_mm[i])
        spd = float(slide_speed[i])
        prev_depth = float(indentation_mm[i - 1]) if i > 0 else 0.0
        if depth <= 0.15:
            phases.append("ViscoelasticRelease" if prev_depth > 0.5 else "HoverApproach")
        elif spd > 0.04 and depth < 3.0:
            phases.append("LightStroke")
        elif depth >= 2.0 and spd > 0.015:
            phases.append("KneadCycle")
        else:
            phases.append("SustainedPress")

    return TactileSequenceResult(
        fps=safe_fps,
        tissue_zone=zone_name,
        tissue_zone_id=zone_id,
        indentation_mm=indentation_mm,
        slide_speed_mps=slide_speed,
        phases=phases,
        surface_anchors=anchors,
    )

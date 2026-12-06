"""Tactile surface-sliding, indentation, and anatomical zone estimator (RFC 0094 PR-131-04)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_bridge import get_aether_animation, get_aether_asset_ir
from synapse.errors import BackendUnavailableError, ContractValidationError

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


@dataclass(frozen=True)
class SeatContactResult:
    """Result of beach-chair / static-furniture pelvis contact projection (PLAN-0170 PR-170-14)."""

    corrected_pelvis: np.ndarray
    surface_anchors: np.ndarray
    signed_distance_mm: np.ndarray
    max_contact_error_mm: float
    max_penetration_mm: float
    backend_used: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize seat contact telemetry to JSON-compatible dict."""
        return {
            "frame_count": int(self.corrected_pelvis.shape[0]),
            "max_contact_error_mm": round(float(self.max_contact_error_mm), 4),
            "max_penetration_mm": round(float(self.max_penetration_mm), 4),
            "backend_used": self.backend_used,
        }


@dataclass(frozen=True)
class TowelWipeOffsetResult:
    """Result of towel-wiping hand palm normal-offset trajectory solver (PLAN-0170 PR-170-14)."""

    corrected_hands: np.ndarray
    surface_anchors: np.ndarray
    surface_normals: np.ndarray
    clearance_mm: np.ndarray
    min_clearance_mm: float
    max_clearance_mm: float
    penetration_frames: int
    backend_used: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize towel wipe clearance telemetry to JSON-compatible dict."""
        return {
            "frame_count": int(self.corrected_hands.shape[0]),
            "min_clearance_mm": round(float(self.min_clearance_mm), 4),
            "max_clearance_mm": round(float(self.max_clearance_mm), 4),
            "penetration_frames": int(self.penetration_frames),
            "backend_used": self.backend_used,
        }


def validate_surface_penetration_gate(
    positions: np.ndarray,
    surface_points: np.ndarray,
    surface_normals: np.ndarray,
    *,
    max_penetration_mm: float = 1.0,
    context: str = "prop_surface_contact",
) -> float:
    """Hard penetration gate (`NEG-170-03`): blocks any trajectory penetrating deeper than threshold.

    Returns the peak penetration depth in millimeters when within tolerance, or raises
    ``ContractValidationError`` when violated.
    """
    pts_in = np.asarray(positions, dtype=np.float64)
    surf_p = np.asarray(surface_points, dtype=np.float64)
    surf_n = np.asarray(surface_normals, dtype=np.float64)
    if pts_in.ndim != 2 or pts_in.shape[1] != 3 or pts_in.shape[0] == 0:
        raise ContractValidationError(
            f"[{context}] Expected positions shape (T>0, 3), got {pts_in.shape}.",
            agent_fix_hint="Provide a non-empty (T, 3) position array.",
        )
    diff = pts_in[:, None, :] - surf_p[None, :, :]
    nearest = np.argmin(np.linalg.norm(diff, axis=-1), axis=1)
    anchors = surf_p[nearest]
    norms = surf_n[nearest]
    unit_n = norms / np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-8)
    signed_mm = np.sum((pts_in - anchors) * unit_n, axis=1) * 1000.0
    peak_pen_mm = float(np.max(np.maximum(0.0, -signed_mm)))
    if peak_pen_mm > float(max_penetration_mm):
        raise ContractValidationError(
            f"[{context}] Surface penetration gate failed (NEG-170-03): "
            f"peak penetration {peak_pen_mm:.2f} mm > {max_penetration_mm:.2f} mm.",
            agent_fix_hint=(
                "Run solve_seat_surface_contact_ik or solve_towel_wipe_surface_offset_ik "
                "to eliminate surface penetration before exporting AnimationIR."
            ),
        )
    return peak_pen_mm


def solve_seat_surface_contact_ik(
    pelvis_positions: np.ndarray,
    seat_points: np.ndarray,
    seat_normals: np.ndarray,
    *,
    target_offset_m: float = 0.0,
    max_error_mm: float = 3.0,
    backend: Literal["auto", "native", "python"] = "auto",
) -> SeatContactResult:
    """Project seated pelvis/thigh positions onto static furniture surface (< 3 mm error).

    Bridges ``@aether//animation:solve_seat_surface_contact_ik`` (PLAN-0170 PR-170-04/14).
    """
    pelvis = np.asarray(pelvis_positions, dtype=np.float64)
    pts = np.asarray(seat_points, dtype=np.float64)
    norms = np.asarray(seat_normals, dtype=np.float64)
    if pelvis.ndim != 2 or pelvis.shape[1] != 3 or pelvis.shape[0] == 0:
        raise ContractValidationError(
            f"Expected pelvis_positions shape (T>0, 3), got {pelvis.shape}.",
            agent_fix_hint="Supply pelvis_positions with shape (T, 3).",
        )
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0 or norms.shape != pts.shape:
        raise ContractValidationError(
            f"Expected matching seat_points/seat_normals (M>0, 3), got {pts.shape} vs {norms.shape}.",
            agent_fix_hint="Supply non-empty matching seat_points and seat_normals.",
        )

    native_mod: Any = None
    if backend in ("auto", "native"):
        native_mod = get_aether_animation()
        if native_mod is not None and not hasattr(native_mod, "solve_seat_surface_contact_ik"):
            native_mod = None
    if backend == "native" and native_mod is None:
        raise BackendUnavailableError(
            "Native @aether//animation PropSurfaceContactIK unavailable; silent fallback forbidden.",
            agent_fix_hint="Build @aether//animation bindings or pass backend='python'.",
        )

    diff = pelvis[:, None, :] - pts[None, :, :]
    nearest = np.argmin(np.linalg.norm(diff, axis=-1), axis=1)
    anchors = pts[nearest]
    raw_n = norms[nearest]
    unit_n = raw_n / np.maximum(np.linalg.norm(raw_n, axis=1, keepdims=True), 1e-8)

    if backend != "python" and native_mod is not None:
        corrected = np.asarray(
            native_mod.solve_seat_surface_contact_ik(
                pelvis.tolist(),
                anchors.tolist(),
                unit_n.tolist(),
                target_offset_m=float(target_offset_m),
            ),
            dtype=np.float64,
        )
        backend_used = "aether_animation"
    else:
        signed_m = np.sum((pelvis - anchors) * unit_n, axis=1, keepdims=True)
        delta_m = float(target_offset_m) - signed_m
        corrected = pelvis + delta_m * unit_n
        backend_used = "python_oracle"

    post_signed_mm = np.sum((corrected - anchors) * unit_n, axis=1) * 1000.0
    target_mm = float(target_offset_m) * 1000.0
    max_err_mm = float(np.max(np.abs(post_signed_mm - target_mm)))
    max_pen_mm = float(np.max(np.maximum(0.0, target_mm - post_signed_mm)))
    if max_err_mm > float(max_error_mm):
        raise ContractValidationError(
            f"Seat contact error {max_err_mm:.3f} mm exceeded {max_error_mm:.3f} mm limit.",
            agent_fix_hint="Verify seat_normals are outward unit vectors and mesh covers pelvis projection.",
        )

    return SeatContactResult(
        corrected_pelvis=corrected.astype(np.float32),
        surface_anchors=anchors.astype(np.float32),
        signed_distance_mm=post_signed_mm.astype(np.float32),
        max_contact_error_mm=max_err_mm,
        max_penetration_mm=max_pen_mm,
        backend_used=backend_used,
    )


def solve_towel_wipe_surface_offset_ik(
    hand_positions: np.ndarray,
    surface_points: np.ndarray,
    surface_normals: np.ndarray,
    *,
    target_offset_mm: float = 5.0,
    min_offset_mm: float = 3.5,
    max_offset_mm: float = 6.5,
    backend: Literal["auto", "native", "python"] = "auto",
) -> TowelWipeOffsetResult:
    """Enforce constant [3.5, 6.5] mm palm-to-skin normal clearance during towel wiping.

    Bridges ``@aether//animation:solve_towel_wipe_surface_offset_ik`` (PLAN-0170 PR-170-04/14).
    """
    hands = np.asarray(hand_positions, dtype=np.float64)
    pts = np.asarray(surface_points, dtype=np.float64)
    norms = np.asarray(surface_normals, dtype=np.float64)
    if hands.ndim != 2 or hands.shape[1] != 3 or hands.shape[0] == 0:
        raise ContractValidationError(
            f"Expected hand_positions shape (T>0, 3), got {hands.shape}.",
            agent_fix_hint="Supply hand_positions with shape (T, 3).",
        )
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0 or norms.shape != pts.shape:
        raise ContractValidationError(
            f"Expected matching surface_points/surface_normals (M>0, 3), got {pts.shape} vs {norms.shape}.",
            agent_fix_hint="Supply non-empty matching surface_points and surface_normals.",
        )

    native_mod: Any = None
    if backend in ("auto", "native"):
        native_mod = get_aether_animation()
        if native_mod is not None and not hasattr(native_mod, "solve_towel_wipe_surface_offset_ik"):
            native_mod = None
    if backend == "native" and native_mod is None:
        raise BackendUnavailableError(
            "Native @aether//animation PropSurfaceContactIK unavailable; silent fallback forbidden.",
            agent_fix_hint="Build @aether//animation bindings or pass backend='python'.",
        )

    diff = hands[:, None, :] - pts[None, :, :]
    nearest = np.argmin(np.linalg.norm(diff, axis=-1), axis=1)
    anchors = pts[nearest]
    raw_n = norms[nearest]
    unit_n = raw_n / np.maximum(np.linalg.norm(raw_n, axis=1, keepdims=True), 1e-8)

    target_m = float(np.clip(target_offset_mm, min_offset_mm, max_offset_mm)) * 1e-3
    min_m = float(min_offset_mm) * 1e-3
    max_m = float(max_offset_mm) * 1e-3

    if backend != "python" and native_mod is not None:
        corrected = np.asarray(
            native_mod.solve_towel_wipe_surface_offset_ik(
                hands.tolist(),
                anchors.tolist(),
                unit_n.tolist(),
                target_offset_m=target_m,
                min_offset_m=min_m,
                max_offset_m=max_m,
            ),
            dtype=np.float64,
        )
        backend_used = "aether_animation"
    else:
        signed_m = np.sum((hands - anchors) * unit_n, axis=1, keepdims=True)
        # Clamp clearance inside [min_m, max_m] and softly pull toward target_m (5 mm towel loft)
        clamped_m = np.clip(signed_m, min_m, max_m)
        desired_m = 0.5 * clamped_m + 0.5 * target_m
        desired_m = np.clip(desired_m, min_m, max_m)
        corrected = hands + (desired_m - signed_m) * unit_n
        backend_used = "python_oracle"

    clearance_mm = np.sum((corrected - anchors) * unit_n, axis=1) * 1000.0
    pen_frames = int(np.sum(clearance_mm < 0.0))
    return TowelWipeOffsetResult(
        corrected_hands=corrected.astype(np.float32),
        surface_anchors=anchors.astype(np.float32),
        surface_normals=unit_n.astype(np.float32),
        clearance_mm=clearance_mm.astype(np.float32),
        min_clearance_mm=float(np.min(clearance_mm)),
        max_clearance_mm=float(np.max(clearance_mm)),
        penetration_frames=pen_frames,
        backend_used=backend_used,
    )

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0145 quadruped & avian 3D video motion tracking with zero-slip foot contact lock.

Enforces:
  - ``G240-07``: quadruped/avian skeleton retargeting (36..48 quadruped bones, 32 avian bones),
    foot-contact slip < 2.5 cm/s, silhouette IoU >= 0.85, ear/tail/muzzle expressive curves.
  - ``NEG-240-05``: Fail-Closed Exit 30 when ``fauna_pose_recon`` weights unavailable in strict_real.
  - ``NEG-240-07``: Fail-Closed Exit 40 when foot sliding exceeds 2.5 cm/s or frames are static
    (``inter_frame_diff < 0.001``).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.errors import BackendUnavailableError, CircuitBreakerError

FaunaSkeletonArchetype = Literal[
    "quadruped_canine",
    "quadruped_feline",
    "quadruped_equine",
    "quadruped_bovine",
    "quadruped_ursine",
    "avian_raptor",
]

FAUNA_BONE_COUNTS: dict[FaunaSkeletonArchetype, int] = {
    "quadruped_canine": 42,
    "quadruped_feline": 44,
    "quadruped_equine": 40,
    "quadruped_bovine": 38,
    "quadruped_ursine": 46,
    "avian_raptor": 32,
}

MAX_FAUNA_FOOT_SLIP_CM_PER_S: float = 2.5
MIN_FAUNA_SILHOUETTE_IOU: float = 0.85
MIN_DYNAMIC_INTER_FRAME_DIFF: float = 0.015
STATIC_FREEZE_THRESHOLD: float = 0.001


class FaunaFacialChannelCurve(BaseModel):
    """Per-frame expressive ear/muzzle/tail curve aligned with ``aether::asset_ir::FaunaFacialChannel``."""

    model_config = ConfigDict(extra="forbid")

    channel_kind: str = Field(..., min_length=1)
    bone_name: str = Field(..., min_length=1)
    values: list[float] = Field(default_factory=list)


class FaunaTrackFrame(BaseModel):
    """Single 3D fauna pose frame with paw/claw ground-contact flags."""

    model_config = ConfigDict(extra="forbid")

    frame_index: int = Field(..., ge=0)
    root_position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    foot_positions_m: list[tuple[float, float, float]] = Field(default_factory=list)
    foot_contacts: list[bool] = Field(default_factory=list)
    silhouette_iou: float = Field(default=0.90, ge=0.0, le=1.0)


class FaunaTrackConfig(BaseModel):
    """Configuration for quadruped/avian 3D motion extraction and zero-slip contact locking."""

    model_config = ConfigDict(extra="forbid")

    archetype: FaunaSkeletonArchetype = "quadruped_canine"
    fps: float = Field(default=24.0, gt=0.0, le=120.0)
    enable_foot_contact_lock: bool = True
    strict_real: bool = True


class FaunaMotionTrack(BaseModel):
    """Tracked 3D fauna animation track ready for GLB injection and @aether//animation IK."""

    model_config = ConfigDict(extra="forbid")

    archetype: FaunaSkeletonArchetype
    bone_count: int = Field(..., ge=32, le=48)
    fps: float = Field(default=24.0, gt=0.0)
    frames: list[FaunaTrackFrame] = Field(default_factory=list)
    facial_channels: list[FaunaFacialChannelCurve] = Field(default_factory=list)
    mean_foot_slip_cm_per_s: float = Field(default=0.0, ge=0.0)
    mean_silhouette_iou: float = Field(default=0.0, ge=0.0, le=1.0)
    inter_frame_diff: float = Field(default=0.0, ge=0.0)
    mock_fallbacks_used: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class FaunaMotionMetrics:
    """Quantitative foot-slip, silhouette IoU, and anti-static motion metrics."""

    passed: bool
    mean_foot_slip_cm_per_s: float
    mean_silhouette_iou: float
    inter_frame_diff: float


def apply_quadruped_foot_contact_lock(
    frames: list[FaunaTrackFrame],
) -> list[FaunaTrackFrame]:
    """Pin grounded paws/claws across consecutive contact frames to suppress sliding (< 2.5 cm/s)."""
    if len(frames) < 2:
        return list(frames)
    locked: list[FaunaTrackFrame] = [frames[0]]
    anchor_pos: dict[int, tuple[float, float, float]] = {}
    for fi, c in enumerate(frames[0].foot_contacts):
        if c and fi < len(frames[0].foot_positions_m):
            anchor_pos[fi] = frames[0].foot_positions_m[fi]

    for frame in frames[1:]:
        new_feet = list(frame.foot_positions_m)
        for fi, c in enumerate(frame.foot_contacts):
            if fi >= len(new_feet):
                continue
            if c:
                if fi in anchor_pos:
                    ax, ay, az = anchor_pos[fi]
                    new_feet[fi] = (ax, min(ay, new_feet[fi][1]), az)
                else:
                    anchor_pos[fi] = new_feet[fi]
            else:
                anchor_pos.pop(fi, None)
        locked.append(frame.model_copy(update={"foot_positions_m": new_feet}))
    return locked


def compute_fauna_motion_metrics(
    frames: list[FaunaTrackFrame],
    fps: float,
) -> FaunaMotionMetrics:
    """Compute contact foot-slip (cm/s), mean silhouette IoU, and mean root/foot motion diff."""
    if not frames:
        return FaunaMotionMetrics(
            passed=False,
            mean_foot_slip_cm_per_s=0.0,
            mean_silhouette_iou=0.0,
            inter_frame_diff=0.0,
        )
    dt = 1.0 / max(fps, 1e-6)
    slips: list[float] = []
    diffs: list[float] = []
    for prev, curr in itertools.pairwise(frames):
        r_dx = curr.root_position_m[0] - prev.root_position_m[0]
        r_dy = curr.root_position_m[1] - prev.root_position_m[1]
        r_dz = curr.root_position_m[2] - prev.root_position_m[2]
        frame_disp = math.sqrt(r_dx * r_dx + r_dy * r_dy + r_dz * r_dz)
        for fi in range(min(len(prev.foot_positions_m), len(curr.foot_positions_m))):
            p0 = prev.foot_positions_m[fi]
            p1 = curr.foot_positions_m[fi]
            d = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
            frame_disp += 0.25 * d
            c0 = prev.foot_contacts[fi] if fi < len(prev.foot_contacts) else False
            c1 = curr.foot_contacts[fi] if fi < len(curr.foot_contacts) else False
            if c0 and c1:
                slips.append((d / dt) * 100.0)
        diffs.append(frame_disp)

    mean_slip = sum(slips) / float(len(slips)) if slips else 0.0
    mean_iou = sum(f.silhouette_iou for f in frames) / float(len(frames))
    mean_diff = sum(diffs) / float(len(diffs)) if diffs else 0.0
    passed = (
        mean_slip < MAX_FAUNA_FOOT_SLIP_CM_PER_S
        and mean_iou >= MIN_FAUNA_SILHOUETTE_IOU
        and mean_diff >= MIN_DYNAMIC_INTER_FRAME_DIFF
    )
    return FaunaMotionMetrics(
        passed=passed,
        mean_foot_slip_cm_per_s=mean_slip,
        mean_silhouette_iou=mean_iou,
        inter_frame_diff=mean_diff,
    )


def validate_fauna_track_motion(
    track: FaunaMotionTrack,
    *,
    raise_on_failure: bool = True,
) -> FaunaMotionMetrics:
    """Enforce ``G240-07`` and ``NEG-240-07`` (foot-slip < 2.5 cm/s & anti-static motion check)."""
    metrics = compute_fauna_motion_metrics(track.frames, track.fps)
    violations: list[str] = []
    if metrics.mean_foot_slip_cm_per_s >= MAX_FAUNA_FOOT_SLIP_CM_PER_S:
        violations.append(
            f"foot slip {metrics.mean_foot_slip_cm_per_s:.2f} cm/s >= {MAX_FAUNA_FOOT_SLIP_CM_PER_S} cm/s"
        )
    if metrics.inter_frame_diff < STATIC_FREEZE_THRESHOLD:
        violations.append(
            f"static/frozen frames detected (inter_frame_diff={metrics.inter_frame_diff:.6f} < {STATIC_FREEZE_THRESHOLD})"
        )
    elif metrics.inter_frame_diff < MIN_DYNAMIC_INTER_FRAME_DIFF:
        violations.append(
            f"insufficient motion amplitude (inter_frame_diff={metrics.inter_frame_diff:.4f} < {MIN_DYNAMIC_INTER_FRAME_DIFF})"
        )
    if metrics.mean_silhouette_iou < MIN_FAUNA_SILHOUETTE_IOU:
        violations.append(
            f"silhouette IoU {metrics.mean_silhouette_iou:.3f} < {MIN_FAUNA_SILHOUETTE_IOU}"
        )

    if violations and raise_on_failure:
        raise CircuitBreakerError(
            "NEG-240-07: Fauna motion quality gate failed: " + "; ".join(violations),
            agent_fix_hint=(
                "Enable QuadrupedGaitMatcher foot-contact locking and ensure dynamic non-static input clips."
            ),
            details={
                "rule_id": "NEG-240-07",
                "mean_foot_slip_cm_per_s": metrics.mean_foot_slip_cm_per_s,
                "inter_frame_diff": metrics.inter_frame_diff,
                "mean_silhouette_iou": metrics.mean_silhouette_iou,
            },
        )
    return metrics


FaunaPoseRunner = Callable[[dict[str, Any]], dict[str, Any]]


def track_fauna_video(
    *,
    video_uri: str,
    config: FaunaTrackConfig | None = None,
    runner: FaunaPoseRunner | None = None,
) -> FaunaMotionTrack:
    """Extract 3D quadruped/avian motion from video via ``fauna_pose_recon`` (Exit 30 fail-closed)."""
    cfg = config or FaunaTrackConfig()
    if runner is None:
        raise BackendUnavailableError(
            "NEG-240-05: fauna_pose_recon real neural weights/backend unavailable; "
            "procedural ellipsoid or synthetic motion fallback is prohibited (Exit 30).",
            agent_fix_hint=(
                "Stage commercial-safe fauna_pose_recon weights and supply a live runner."
            ),
            details={
                "rule_id": "NEG-240-05",
                "service": "fauna_pose_recon",
                "video_uri": video_uri,
            },
        )
    raw = runner(
        {
            "video_uri": video_uri,
            "archetype": cfg.archetype,
            "fps": cfg.fps,
            "strict_real": cfg.strict_real,
        }
    )
    if cfg.strict_real and bool(raw.get("is_mock", False)):
        raise BackendUnavailableError(
            "NEG-240-05: fauna_pose_recon returned mock output under strict_real=True.",
            agent_fix_hint="Provide real commercial-safe fauna_pose_recon weights.",
            details={"rule_id": "NEG-240-05", "service": "fauna_pose_recon"},
        )
    frames = [FaunaTrackFrame.model_validate(f) for f in raw.get("frames", [])]
    if cfg.enable_foot_contact_lock:
        frames = apply_quadruped_foot_contact_lock(frames)
    facial = [FaunaFacialChannelCurve.model_validate(c) for c in raw.get("facial_channels", [])]
    metrics = compute_fauna_motion_metrics(frames, cfg.fps)
    track = FaunaMotionTrack(
        archetype=cfg.archetype,
        bone_count=FAUNA_BONE_COUNTS[cfg.archetype],
        fps=cfg.fps,
        frames=frames,
        facial_channels=facial,
        mean_foot_slip_cm_per_s=metrics.mean_foot_slip_cm_per_s,
        mean_silhouette_iou=metrics.mean_silhouette_iou,
        inter_frame_diff=metrics.inter_frame_diff,
        mock_fallbacks_used=list(raw.get("mock_fallbacks_used", [])),
    )
    validate_fauna_track_motion(track, raise_on_failure=True)
    return track


__all__ = [
    "FAUNA_BONE_COUNTS",
    "MAX_FAUNA_FOOT_SLIP_CM_PER_S",
    "MIN_DYNAMIC_INTER_FRAME_DIFF",
    "MIN_FAUNA_SILHOUETTE_IOU",
    "FaunaFacialChannelCurve",
    "FaunaMotionMetrics",
    "FaunaMotionTrack",
    "FaunaSkeletonArchetype",
    "FaunaTrackConfig",
    "FaunaTrackFrame",
    "apply_quadruped_foot_contact_lock",
    "compute_fauna_motion_metrics",
    "track_fauna_video",
    "validate_fauna_track_motion",
]

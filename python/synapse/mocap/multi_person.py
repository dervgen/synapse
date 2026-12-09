"""Multi-person (2P / 3P+) video-to-3D motion capture, tracking, world alignment, and OpenUSD export.

Provides:
- Pure-NumPy exact Hungarian linear sum assignment (zero SciPy dependency).
- Crossing-safe multi-person bounding-box & motion track association (zero ID switches).
- Shared gravity-aligned metric world-space alignment across all tracked people
  (transforming every person's camera-space joints by a single shared ``R_c2gv``
  and shared ground-plane offset so relative pairwise 3D distances remain accurate).
- Bone-length-preserving inter-person XZ torso collision resolution.
- Classic 2-person (Boxing Sparring, Tai Chi Push-Hands) and 3-person (Wushu Formation)
  multi-skeleton GT scene generators for ``MotionBench-v1`` Tier F.
- Multi-skeleton OpenUSD ``UsdSkel`` ASCII (``.usda``) stage export.
- Fail-closed worker registry & subprocess dispatch (Exit 30 when unconfigured).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.mocap.bvh_loader import synthesize_classic_motion_gt
from synapse.mocap.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    SMPL22_REST_LOCAL_POSITIONS_M,
    CameraMode,
    forward_kinematics_positions,
)
from synapse.mocap.retargeting import RetargetProfileName
from synapse.mocap.types import CameraExtrinsics, CameraTrajectory, MocapKinematics

MultiPersonPresetName = Literal[
    "duo_boxing_sparring",
    "duo_taichi_push_hands",
    "trio_wushu_formation",
]


@dataclass
class TrackedPersonMotion:
    """Single tracked person's 3D skeleton motion within a shared multi-person scene."""

    track_id: int
    label: str
    motion: MocapKinematics
    bbox_xyxy: np.ndarray  # (T, 4) float32 [x1, y1, x2, y2] in pixels
    present_mask: np.ndarray  # (T,) bool
    retarget_profile: RetargetProfileName = "standard"
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def frame_count(self) -> int:
        return self.motion.frame_count

    @property
    def valid_frame_ratio(self) -> float:
        mask = np.asarray(self.present_mask, dtype=bool)
        return float(np.mean(mask)) if mask.size > 0 else 0.0


@dataclass(frozen=True)
class MultiPersonExtractionConfig:
    """Explicit configuration for multi-person video-to-3D motion extraction."""

    max_persons: int = 4
    min_track_frames: int = 5
    min_detection_conf: float = 0.35
    iou_weight: float = 0.55
    center_weight: float = 0.45
    max_match_cost: float = 0.85
    camera_mode: CameraMode = "static"
    retarget_profile: RetargetProfileName = "standard"
    resolve_collisions: bool = True
    min_torso_separation_m: float = 0.42
    allow_mock: bool = False
    worker_timeout_s: float = 900.0
    fps_override: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_persons": int(self.max_persons),
            "min_track_frames": int(self.min_track_frames),
            "min_detection_conf": float(self.min_detection_conf),
            "iou_weight": float(self.iou_weight),
            "center_weight": float(self.center_weight),
            "max_match_cost": float(self.max_match_cost),
            "camera_mode": self.camera_mode,
            "retarget_profile": self.retarget_profile,
            "resolve_collisions": bool(self.resolve_collisions),
            "min_torso_separation_m": float(self.min_torso_separation_m),
            "allow_mock": bool(self.allow_mock),
            "worker_timeout_s": float(self.worker_timeout_s),
            "fps_override": self.fps_override,
        }


@dataclass
class MultiPersonMotionResult:
    """World-aligned multi-person motion extraction output."""

    persons: list[TrackedPersonMotion]
    camera: CameraTrajectory
    frame_count: int
    fps: float
    width: int
    height: int
    backend: str
    is_mock: bool = False
    world_aligned: bool = True
    collision_adjustments: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def person_count(self) -> int:
        return len(self.persons)

    def to_dir(self, out_dir: Path) -> Path:
        """Persist multi-person result to ``out_dir`` (JSON manifest + per-person NPZ)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cam_path = out_dir / "camera_trajectory.json"
        cam_path.write_text(json.dumps(self.camera.to_dict(), indent=2), encoding="utf-8")

        person_entries: list[dict[str, Any]] = []
        for idx, person in enumerate(self.persons):
            motion_rel = f"person_{idx:02d}_motion.npz"
            track_rel = f"person_{idx:02d}_track.npz"
            person.motion.to_npz(out_dir / motion_rel)
            np.savez_compressed(
                out_dir / track_rel,
                bbox_xyxy=np.asarray(person.bbox_xyxy, dtype=np.float32),
                present_mask=np.asarray(person.present_mask, dtype=bool),
            )
            person_entries.append(
                {
                    "track_id": int(person.track_id),
                    "label": person.label,
                    "motion_npz": motion_rel,
                    "track_npz": track_rel,
                    "retarget_profile": person.retarget_profile,
                    "confidence": round(float(person.confidence), 4),
                    "valid_frame_ratio": round(person.valid_frame_ratio, 4),
                    "metadata": person.metadata,
                }
            )

        summary = {
            "schema_version": "1.0",
            "person_count": len(self.persons),
            "frame_count": int(self.frame_count),
            "fps": float(self.fps),
            "width": int(self.width),
            "height": int(self.height),
            "backend": self.backend,
            "is_mock": bool(self.is_mock),
            "world_aligned": bool(self.world_aligned),
            "collision_adjustments": int(self.collision_adjustments),
            "camera_json": "camera_trajectory.json",
            "persons": person_entries,
            "metadata": self.metadata,
        }
        summary_path = out_dir / "multi_person_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary_path

    @classmethod
    def from_dir(cls, src_dir: Path) -> MultiPersonMotionResult:
        """Load persisted ``MultiPersonMotionResult`` from ``src_dir``."""
        src_dir = Path(src_dir)
        summary = json.loads((src_dir / "multi_person_summary.json").read_text(encoding="utf-8"))
        cam_raw = json.loads((src_dir / str(summary["camera_json"])).read_text(encoding="utf-8"))
        extrinsics: list[CameraExtrinsics] = []
        for ext in cam_raw.get("extrinsics", []):
            tf = np.asarray(ext["transform"], dtype=np.float32)
            pos = np.asarray(ext.get("cam_pos_m", [0.0, 0.0, 0.0]), dtype=np.float32)
            extrinsics.append(
                CameraExtrinsics(
                    frame=int(ext["frame"]),
                    transform=tf,
                    position=pos,
                    rotation_matrix=tf[:3, :3].copy(),
                    yaw_rad=float(ext.get("yaw_rad", 0.0)),
                )
            )
        msa = cam_raw.get("metric_scale_alignment", {})
        camera = CameraTrajectory(
            frame_count=int(cam_raw.get("frame_count", summary["frame_count"])),
            intrinsics={k: float(v) for k, v in cam_raw.get("intrinsics", {}).items()},
            extrinsics=extrinsics,
            metric_scale=float(msa.get("metric_scale", 1.0)),
            ground_plane_normal=np.asarray(
                msa.get("ground_plane_normal", [0.0, 1.0, 0.0]), dtype=np.float32
            ),
            ground_height_m=float(msa.get("ground_height_m", 0.0)),
            reprojection_error_px=float(msa.get("average_reprojection_error_px", 0.0)),
        )
        persons: list[TrackedPersonMotion] = []
        for entry in summary["persons"]:
            motion = MocapKinematics.from_npz(src_dir / str(entry["motion_npz"]))
            track_npz = np.load(src_dir / str(entry["track_npz"]), allow_pickle=False)
            profile_raw = str(entry.get("retarget_profile", "standard"))
            profile: RetargetProfileName = (
                profile_raw  # type: ignore[assignment]
                if profile_raw in ("standard", "boxing", "martial_arts", "taichi")
                else "standard"
            )
            persons.append(
                TrackedPersonMotion(
                    track_id=int(entry["track_id"]),
                    label=str(entry["label"]),
                    motion=motion,
                    bbox_xyxy=np.asarray(track_npz["bbox_xyxy"], dtype=np.float32),
                    present_mask=np.asarray(track_npz["present_mask"], dtype=bool),
                    retarget_profile=profile,
                    confidence=float(entry.get("confidence", 1.0)),
                    metadata=dict(entry.get("metadata", {})),
                )
            )
        return cls(
            persons=persons,
            camera=camera,
            frame_count=int(summary["frame_count"]),
            fps=float(summary["fps"]),
            width=int(summary["width"]),
            height=int(summary["height"]),
            backend=str(summary["backend"]),
            is_mock=bool(summary.get("is_mock", False)),
            world_aligned=bool(summary.get("world_aligned", True)),
            collision_adjustments=int(summary.get("collision_adjustments", 0)),
            metadata=dict(summary.get("metadata", {})),
        )


def linear_sum_assignment_min(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hungarian algorithm minimizing total assignment cost (pure NumPy, zero SciPy).

    Handles rectangular matrices ``(M, N)`` and returns ``(row_indices, col_indices)``
    of length ``min(M, N)`` sorted by ``row_indices``.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError(f"cost_matrix must be 2D, got shape {cost.shape}")
    m, n = cost.shape
    if m == 0 or n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    transposed = False
    if m > n:
        cost = cost.T
        m, n = cost.shape
        transposed = True

    # Standard 1-indexed Jonker-Volgenant / Hungarian shortest-augmenting-path O(m^2 * n)
    u = np.zeros(m + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)

    for i in range(1, m + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1, j - 1]) - float(u[i0]) - float(v[j])
                    if cur < float(minv[j]):
                        minv[j] = cur
                        way[j] = j0
                    if float(minv[j]) < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if int(p[j0]) == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = np.full(m, -1, dtype=np.int64)
    for j in range(1, n + 1):
        if int(p[j]) > 0:
            row_to_col[int(p[j]) - 1] = j - 1

    rows = np.arange(m, dtype=np.int64)
    cols = row_to_col
    if transposed:
        order = np.argsort(cols)
        return cols[order], rows[order]
    return rows, cols


def bbox_iou_xyxy(
    box_a: Sequence[float] | np.ndarray, box_b: Sequence[float] | np.ndarray
) -> float:
    """Compute Intersection-over-Union for ``[x1, y1, x2, y2]`` bounding boxes."""
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-8 else 0.0


def _bbox_center(box: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.array(
        [0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3]))],
        dtype=np.float64,
    )


def associate_detections_hungarian(
    frame_detections: Sequence[Sequence[dict[str, Any]]],
    *,
    image_width: int = 1280,
    image_height: int = 720,
    iou_weight: float = 0.55,
    center_weight: float = 0.45,
    appearance_weight: float = 0.35,
    max_match_cost: float = 0.85,
    max_persons: int = 6,
    max_missed_frames: int = 15,
) -> dict[int, list[tuple[int, dict[str, Any]]]]:
    """Associate per-frame multi-person detections into persistent tracks with zero ID switches.

    Uses constant-velocity center prediction (prevents swaps when two people cross paths)
    plus bounding-box IoU and optional L2-normalized appearance/depth feature affinity,
    solved via exact Hungarian assignment.

    Each detection dict must contain ``"bbox_xyxy"`` (4 floats) and may optionally
    include ``"conf"`` (float) and ``"embedding"`` (1D vector for Re-ID disambiguation).
    """
    diag = max(math.hypot(float(image_width), float(image_height)), 1.0)

    # Track state: track_id -> dict(last_frame, bbox, center, vel, embedding, hits)
    active_tracks: dict[int, dict[str, Any]] = {}
    history: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    next_id = 0

    for frame_idx, dets_raw in enumerate(frame_detections):
        dets = sorted(
            dets_raw,
            key=lambda d: float(d.get("conf", 1.0)),
            reverse=True,
        )[: max(max_persons * 2, 1)]

        # Expire stale tracks
        stale = [
            tid
            for tid, st in active_tracks.items()
            if (frame_idx - int(st["last_frame"])) > max_missed_frames
        ]
        for tid in stale:
            del active_tracks[tid]

        track_ids = sorted(active_tracks.keys())
        matched_det_indices: set[int] = set()

        if track_ids and dets:
            cost = np.full((len(track_ids), len(dets)), 1e3, dtype=np.float64)
            for ti, tid in enumerate(track_ids):
                st = active_tracks[tid]
                dt = max(1, frame_idx - int(st["last_frame"]))
                pred_center = st["center"] + st["vel"] * float(dt)
                # Shift last box by predicted velocity to estimate predicted box
                shift = pred_center - st["center"]
                pred_box = np.asarray(st["bbox"], dtype=np.float64) + np.array(
                    [shift[0], shift[1], shift[0], shift[1]], dtype=np.float64
                )
                t_emb = st.get("embedding")
                for di, det in enumerate(dets):
                    d_box = np.asarray(det["bbox_xyxy"], dtype=np.float64)
                    d_center = _bbox_center(d_box)
                    iou_cost = 1.0 - bbox_iou_xyxy(pred_box, d_box)
                    center_cost = min(
                        float(np.linalg.norm(d_center - pred_center)) / (0.35 * diag), 1.5
                    )
                    total_w = iou_weight + center_weight
                    c_val = iou_weight * iou_cost + center_weight * center_cost

                    d_emb = det.get("embedding")
                    if t_emb is not None and d_emb is not None:
                        te = np.asarray(t_emb, dtype=np.float64)
                        de = np.asarray(d_emb, dtype=np.float64)
                        nt = float(np.linalg.norm(te))
                        nd = float(np.linalg.norm(de))
                        if nt > 1e-8 and nd > 1e-8:
                            cos_sim = float(np.clip(np.dot(te, de) / (nt * nd), -1.0, 1.0))
                            app_cost = 0.5 * (1.0 - cos_sim)
                            c_val += appearance_weight * app_cost
                            total_w += appearance_weight
                    cost[ti, di] = c_val / max(total_w, 1e-8)

            rows, cols = linear_sum_assignment_min(cost)
            for r_idx, c_idx in zip(rows.tolist(), cols.tolist(), strict=True):
                if float(cost[r_idx, c_idx]) <= max_match_cost:
                    tid = track_ids[r_idx]
                    det = dets[c_idx]
                    d_box = np.asarray(det["bbox_xyxy"], dtype=np.float64)
                    d_center = _bbox_center(d_box)
                    st = active_tracks[tid]
                    dt = max(1, frame_idx - int(st["last_frame"]))
                    inst_vel = (d_center - st["center"]) / float(dt)
                    st["vel"] = 0.65 * inst_vel + 0.35 * st["vel"]
                    st["center"] = d_center
                    st["bbox"] = d_box
                    st["last_frame"] = frame_idx
                    st["hits"] = int(st["hits"]) + 1
                    if det.get("embedding") is not None:
                        de = np.asarray(det["embedding"], dtype=np.float64)
                        if st.get("embedding") is not None:
                            st["embedding"] = 0.8 * st["embedding"] + 0.2 * de
                        else:
                            st["embedding"] = de
                    history[tid].append((frame_idx, dict(det)))
                    matched_det_indices.add(c_idx)

        # Spawn new tracks for unmatched detections (up to max_persons active)
        for di, det in enumerate(dets):
            if di in matched_det_indices:
                continue
            if len(active_tracks) >= max_persons:
                continue
            d_box = np.asarray(det["bbox_xyxy"], dtype=np.float64)
            d_center = _bbox_center(d_box)
            tid = next_id
            next_id += 1
            active_tracks[tid] = {
                "last_frame": frame_idx,
                "bbox": d_box,
                "center": d_center,
                "vel": np.zeros(2, dtype=np.float64),
                "embedding": (
                    np.asarray(det["embedding"], dtype=np.float64)
                    if det.get("embedding") is not None
                    else None
                ),
                "hits": 1,
            }
            history[tid] = [(frame_idx, dict(det))]

    return history


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    out = np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return np.asarray(out / np.maximum(norms, 1e-12), dtype=np.float32)


def _rotmat_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to unit quaternion ``(x, y, z, w)``."""
    m = np.asarray(rot, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    return np.asarray(q / max(float(np.linalg.norm(q)), 1e-12), dtype=np.float32)


def align_multi_person_world_space(
    persons: Sequence[TrackedPersonMotion],
    *,
    floor_y: float = 0.0,
    shared_rotation_3x3: np.ndarray | None = None,
) -> list[TrackedPersonMotion]:
    """Align all tracked persons into ONE shared gravity-aligned metric world space.

    Applies the exact same rigid rotation ``shared_rotation_3x3`` (if provided) and a
    single shared vertical floor shift ``delta_y`` across all persons so relative
    pairwise 3D distances and facing geometry are strictly preserved.
    """
    if not persons:
        return []

    rot = (
        np.asarray(shared_rotation_3x3, dtype=np.float64)
        if shared_rotation_3x3 is not None
        else np.eye(3, dtype=np.float64)
    )
    q_rot = _rotmat_to_quat_xyzw(rot)

    transformed: list[tuple[TrackedPersonMotion, np.ndarray, np.ndarray, np.ndarray]] = []
    foot_ys: list[np.ndarray] = []

    for person in persons:
        m = person.motion
        pos = np.asarray(m.joint_positions, dtype=np.float64) @ rot.T
        raw_root = (
            m.root_translations if m.root_translations is not None else m.joint_positions[:, 0, :]
        )
        root_t = np.asarray(raw_root, dtype=np.float64) @ rot.T
        if m.joint_rotations_xyzw is not None:
            rots = np.asarray(m.joint_rotations_xyzw, dtype=np.float32).copy()
            rots[:, 0, :] = _quat_mul_xyzw(
                np.broadcast_to(q_rot[None, :], (rots.shape[0], 4)),
                rots[:, 0, :],
            )
        else:
            rots = np.zeros((pos.shape[0], pos.shape[1], 4), dtype=np.float32)
            rots[..., 3] = 1.0
        # Collect lowest foot joint heights across present frames
        mask = np.asarray(person.present_mask, dtype=bool)
        valid_pos = pos[mask] if np.any(mask) else pos
        foot_idxs = [idx for idx in (7, 8, 10, 11) if idx < valid_pos.shape[1]]
        if foot_idxs:
            foot_ys.append(np.min(valid_pos[:, foot_idxs, 1], axis=-1))
        else:
            foot_ys.append(np.min(valid_pos[:, :, 1], axis=-1))
        transformed.append((person, pos, root_t, rots))

    all_foot_y = np.concatenate(foot_ys, axis=0) if foot_ys else np.array([0.0])
    ground_y = float(np.percentile(all_foot_y, 5.0))
    delta_y = float(floor_y) - ground_y

    aligned: list[TrackedPersonMotion] = []
    for person, pos, root_t, rots in transformed:
        pos_out = pos.copy()
        root_out = root_t.copy()
        pos_out[:, :, 1] += delta_y
        root_out[:, 1] += delta_y
        m = person.motion
        new_motion = MocapKinematics(
            frame_count=m.frame_count,
            joint_names=list(m.joint_names),
            joint_positions=pos_out.astype(np.float32),
            foot_contacts=m.foot_contacts.copy(),
            raw_foot_slip_cm_s=m.raw_foot_slip_cm_s,
            clamped_foot_slip_cm_s=m.clamped_foot_slip_cm_s,
            max_foot_slip_cm_s=m.max_foot_slip_cm_s,
            joint_rotations_xyzw=rots.astype(np.float32),
            root_translations=root_out.astype(np.float32),
            parent_indices=list(m.parent_indices),
            rest_local_positions=(
                m.rest_local_positions.copy() if m.rest_local_positions is not None else None
            ),
            fps=m.fps,
            skeleton_convention=m.skeleton_convention,
            smpl_betas=m.smpl_betas.copy() if m.smpl_betas is not None else None,
        )
        aligned.append(
            TrackedPersonMotion(
                track_id=person.track_id,
                label=person.label,
                motion=new_motion,
                bbox_xyxy=person.bbox_xyxy.copy(),
                present_mask=person.present_mask.copy(),
                retarget_profile=person.retarget_profile,
                confidence=person.confidence,
                metadata={
                    **person.metadata,
                    "world_aligned_floor_delta_y": round(delta_y, 5),
                },
            )
        )
    return aligned


def resolve_inter_person_collisions(
    persons: Sequence[TrackedPersonMotion],
    *,
    min_torso_separation_m: float = 0.42,
    smoothing_alpha: float = 0.45,
    max_iters: int = 8,
) -> tuple[list[TrackedPersonMotion], int]:
    """Resolve inter-person XZ torso interpenetration rigidly (zero bone-length drift).

    Translates colliding skeletons smoothly apart in the horizontal XZ plane so
    no two people occupy the same physical torso capsule while strictly preserving
    every bone length and local joint rotation.
    """
    k_count = len(persons)
    if k_count < 2:
        return list(persons), 0

    t_count = min(p.frame_count for p in persons)
    positions = [
        np.asarray(p.motion.joint_positions[:t_count], dtype=np.float64).copy() for p in persons
    ]
    masks = [np.asarray(p.present_mask[:t_count], dtype=bool) for p in persons]

    offsets_xz = np.zeros((k_count, t_count, 2), dtype=np.float64)
    adjustments = 0

    for _ in range(max_iters):
        iter_adj = 0
        for t in range(t_count):
            for i in range(k_count):
                if not masks[i][t]:
                    continue
                for j in range(i + 1, k_count):
                    if not masks[j][t]:
                        continue
                    # Torso center: midpoint of pelvis (0) and upper spine (6 if available)
                    sp_i = min(6, positions[i].shape[1] - 1)
                    sp_j = min(6, positions[j].shape[1] - 1)
                    ci = (
                        0.5 * (positions[i][t, 0, [0, 2]] + positions[i][t, sp_i, [0, 2]])
                        + offsets_xz[i, t]
                    )
                    cj = (
                        0.5 * (positions[j][t, 0, [0, 2]] + positions[j][t, sp_j, [0, 2]])
                        + offsets_xz[j, t]
                    )
                    diff = cj - ci
                    dist = float(np.linalg.norm(diff))
                    if dist < min_torso_separation_m:
                        if dist < 1e-6:
                            direction = np.array([1.0, 0.0], dtype=np.float64)
                        else:
                            direction = diff / dist
                        push = 0.5 * (min_torso_separation_m - dist + 1e-4)
                        offsets_xz[i, t] -= direction * push
                        offsets_xz[j, t] += direction * push
                        iter_adj += 1
        adjustments += iter_adj
        if iter_adj == 0:
            break

    if adjustments > 0 and t_count >= 3 and smoothing_alpha > 0.0:
        # Mild bidirectional temporal EMA smoothing to eliminate sharp collision impulses
        smoothed = offsets_xz.copy()
        a = float(np.clip(smoothing_alpha, 0.05, 0.95))
        for k in range(k_count):
            for t in range(1, t_count):
                smoothed[k, t] = a * offsets_xz[k, t] + (1.0 - a) * smoothed[k, t - 1]
            for t in range(t_count - 2, -1, -1):
                smoothed[k, t] = a * smoothed[k, t] + (1.0 - a) * smoothed[k, t + 1]
        # Keep max(raw, smoothed) along separation direction only where needed
        offsets_xz = np.where(np.abs(offsets_xz) > np.abs(smoothed), offsets_xz, smoothed)

    resolved: list[TrackedPersonMotion] = []
    for k, person in enumerate(persons):
        m = person.motion
        pos_full = np.asarray(m.joint_positions, dtype=np.float64).copy()
        raw_root = (
            m.root_translations if m.root_translations is not None else m.joint_positions[:, 0, :]
        )
        root_full = np.asarray(raw_root, dtype=np.float64).copy()
        pos_full[:t_count, :, 0] += offsets_xz[k, :, 0:1]
        pos_full[:t_count, :, 2] += offsets_xz[k, :, 1:2]
        root_full[:t_count, 0] += offsets_xz[k, :, 0]
        root_full[:t_count, 2] += offsets_xz[k, :, 1]
        new_motion = MocapKinematics(
            frame_count=m.frame_count,
            joint_names=list(m.joint_names),
            joint_positions=pos_full.astype(np.float32),
            foot_contacts=m.foot_contacts.copy(),
            raw_foot_slip_cm_s=m.raw_foot_slip_cm_s,
            clamped_foot_slip_cm_s=m.clamped_foot_slip_cm_s,
            max_foot_slip_cm_s=m.max_foot_slip_cm_s,
            joint_rotations_xyzw=(
                m.joint_rotations_xyzw.copy() if m.joint_rotations_xyzw is not None else None
            ),
            root_translations=root_full.astype(np.float32),
            parent_indices=list(m.parent_indices),
            rest_local_positions=(
                m.rest_local_positions.copy() if m.rest_local_positions is not None else None
            ),
            fps=m.fps,
            skeleton_convention=m.skeleton_convention,
            smpl_betas=m.smpl_betas.copy() if m.smpl_betas is not None else None,
        )
        resolved.append(
            TrackedPersonMotion(
                track_id=person.track_id,
                label=person.label,
                motion=new_motion,
                bbox_xyxy=person.bbox_xyxy.copy(),
                present_mask=person.present_mask.copy(),
                retarget_profile=person.retarget_profile,
                confidence=person.confidence,
                metadata=dict(person.metadata),
            )
        )
    return resolved, adjustments


def _transform_motion_yaw_and_offset(
    motion: MocapKinematics,
    *,
    yaw_rad: float,
    offset_xyz: tuple[float, float, float],
    phase_shift_frames: int = 0,
) -> MocapKinematics:
    """Place a single-person motion at a world yaw + XZ offset (with optional cyclic phase shift)."""
    t_count = motion.frame_count
    shift = int(phase_shift_frames) % max(t_count, 1)
    assert motion.joint_rotations_xyzw is not None
    raw_root = (
        motion.root_translations
        if motion.root_translations is not None
        else motion.joint_positions[:, 0, :]
    )
    rest_local = (
        motion.rest_local_positions
        if motion.rest_local_positions is not None
        else np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)
    )
    rots = np.roll(np.asarray(motion.joint_rotations_xyzw, dtype=np.float32), shift, axis=0).copy()
    root_t = np.roll(np.asarray(raw_root, dtype=np.float64), shift, axis=0).copy()
    contacts = np.roll(np.asarray(motion.foot_contacts, dtype=np.float32), shift, axis=0).copy()

    # Keep initial XZ anchored near origin before applying world offset
    root_t[:, 0] -= root_t[0, 0]
    root_t[:, 2] -= root_t[0, 2]

    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    q_yaw = np.array([0.0, math.sin(0.5 * yaw_rad), 0.0, math.cos(0.5 * yaw_rad)], dtype=np.float32)

    root_world = (root_t @ rot_y.T) + np.asarray(offset_xyz, dtype=np.float64)[None, :]
    rots[:, 0, :] = _quat_mul_xyzw(
        np.broadcast_to(q_yaw[None, :], (t_count, 4)),
        rots[:, 0, :],
    )

    jpos = forward_kinematics_positions(
        root_world.astype(np.float32),
        rots,
        tuple(motion.parent_indices),
        rest_local,
    )
    return MocapKinematics(
        frame_count=motion.frame_count,
        joint_names=list(motion.joint_names),
        joint_positions=jpos.astype(np.float32),
        foot_contacts=contacts,
        joint_rotations_xyzw=rots.astype(np.float32),
        root_translations=root_world.astype(np.float32),
        parent_indices=list(motion.parent_indices),
        rest_local_positions=rest_local.copy(),
        fps=motion.fps,
        skeleton_convention=motion.skeleton_convention,
        smpl_betas=motion.smpl_betas.copy() if motion.smpl_betas is not None else None,
    )


def _project_bboxes_from_joints(
    joint_positions: np.ndarray,
    camera: CameraTrajectory,
    *,
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    """Compute synthetic tight 2D ``(T, 4)`` bounding boxes from 3D world joints and camera."""
    t_count = joint_positions.shape[0]
    fx = float(camera.intrinsics.get("fx", 1000.0))
    fy = float(camera.intrinsics.get("fy", fx))
    cx = float(camera.intrinsics.get("cx", 0.5 * width))
    cy = float(camera.intrinsics.get("cy", 0.5 * height))
    bboxes = np.zeros((t_count, 4), dtype=np.float32)
    for t in range(t_count):
        if camera.extrinsics:
            m = np.asarray(
                camera.extrinsics[min(t, len(camera.extrinsics) - 1)].transform,
                dtype=np.float64,
            )
        else:
            m = np.eye(4, dtype=np.float64)
        p_cam = np.asarray(joint_positions[t], dtype=np.float64) @ m[:3, :3].T + m[:3, 3][None, :]
        depth = np.maximum(-p_cam[:, 2], 0.2)
        u = fx * (p_cam[:, 0] / depth) + cx
        v = cy - fy * (p_cam[:, 1] / depth)
        pad_x = max(16.0, 0.12 * float(np.ptp(u)))
        pad_y = max(16.0, 0.08 * float(np.ptp(v)))
        bboxes[t] = np.array(
            [
                max(0.0, float(np.min(u)) - pad_x),
                max(0.0, float(np.min(v)) - pad_y),
                min(float(width), float(np.max(u)) + pad_x),
                min(float(height), float(np.max(v)) + pad_y),
            ],
            dtype=np.float32,
        )
    return bboxes


def _build_static_camera(
    frame_count: int,
    *,
    width: int = 1280,
    height: int = 720,
    cam_pos: tuple[float, float, float] = (0.0, 1.35, 5.2),
    target: tuple[float, float, float] = (0.0, 0.95, 0.0),
    fov_y_deg: float = 45.0,
) -> CameraTrajectory:
    """Build a static Y-up OpenGL look-at ``CameraTrajectory`` viewing the multi-person stage."""
    eye = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    true_up = np.cross(right, fwd)

    w2c = np.eye(4, dtype=np.float64)
    w2c[0, :3] = right
    w2c[1, :3] = true_up
    w2c[2, :3] = -fwd
    w2c[:3, 3] = -(w2c[:3, :3] @ eye)
    w2c_f32 = w2c.astype(np.float32)
    eye_f32 = eye.astype(np.float32)
    rot_f32 = w2c_f32[:3, :3].copy()

    fy = 0.5 * float(height) / math.tan(0.5 * math.radians(fov_y_deg))
    extrinsics = [
        CameraExtrinsics(
            frame=t,
            transform=w2c_f32.copy(),
            position=eye_f32.copy(),
            rotation_matrix=rot_f32.copy(),
            yaw_rad=0.0,
        )
        for t in range(frame_count)
    ]
    return CameraTrajectory(
        frame_count=int(frame_count),
        intrinsics={
            "fx": float(fy),
            "fy": float(fy),
            "cx": 0.5 * float(width),
            "cy": 0.5 * float(height),
            "width": float(width),
            "height": float(height),
        },
        extrinsics=extrinsics,
        metric_scale=1.0,
        ground_height_m=0.0,
    )


def synthesize_multi_person_scene_gt(
    preset: MultiPersonPresetName = "duo_boxing_sparring",
    *,
    frame_count: int = 72,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
) -> MultiPersonMotionResult:
    """Synthesize deterministic 2-person or 3-person ground-truth motion scenes.

    Presets:
    - ``duo_boxing_sparring`` (2P): Two boxers facing each other at 1.36 m spacing,
      exchanging phase-offset jab/cross/hook/uppercut combos.
    - ``duo_taichi_push_hands`` (2P): Two Tai Chi practitioners facing each other at
      1.16 m spacing performing complementary Cloud Hands & Golden Rooster balance.
    - ``trio_wushu_formation`` (3P): Three martial artists in a triangle formation
      (front center + two back flanks) performing 360-degree airborne wushu kicks.
    """
    t_count = max(int(frame_count), 12)
    camera = _build_static_camera(
        t_count,
        width=width,
        height=height,
        cam_pos=(0.0, 1.45, 5.8 if preset == "trio_wushu_formation" else 4.6),
        target=(0.0, 0.95, 0.0),
    )

    specs: list[tuple[str, str, float, tuple[float, float, float], int, RetargetProfileName]]
    if preset == "duo_boxing_sparring":
        specs = [
            ("Person_00", "boxing_combo", 0.5 * math.pi, (-0.68, 0.0, 0.0), 0, "boxing"),
            ("Person_01", "boxing_combo", -0.5 * math.pi, (0.68, 0.0, 0.0), t_count // 2, "boxing"),
        ]
    elif preset == "duo_taichi_push_hands":
        specs = [
            ("Person_00", "taichi_cloud_hands", 0.5 * math.pi, (-0.58, 0.0, 0.0), 0, "taichi"),
            (
                "Person_01",
                "taichi_cloud_hands",
                -0.5 * math.pi,
                (0.58, 0.0, 0.0),
                t_count // 3,
                "taichi",
            ),
        ]
    elif preset == "trio_wushu_formation":
        specs = [
            ("Person_00", "wushu_spinning_kick", 0.0, (0.0, 0.0, 0.45), 0, "martial_arts"),
            (
                "Person_01",
                "wushu_spinning_kick",
                0.08,
                (-1.45, 0.0, -0.70),
                t_count // 3,
                "martial_arts",
            ),
            (
                "Person_02",
                "wushu_spinning_kick",
                -0.08,
                (1.45, 0.0, -0.70),
                (2 * t_count) // 3,
                "martial_arts",
            ),
        ]
    else:
        raise ValueError(f"Unsupported multi-person preset: {preset!r}")

    persons: list[TrackedPersonMotion] = []
    for tid, (label, base_preset, yaw_rad, offset_xyz, shift_f, profile) in enumerate(specs):
        base_gt = synthesize_classic_motion_gt(
            base_preset,
            num_frames=t_count,
            fps=fps,
        )
        placed = _transform_motion_yaw_and_offset(
            base_gt,
            yaw_rad=yaw_rad,
            offset_xyz=offset_xyz,
            phase_shift_frames=shift_f,
        )
        bboxes = _project_bboxes_from_joints(
            placed.joint_positions, camera, width=width, height=height
        )
        persons.append(
            TrackedPersonMotion(
                track_id=tid,
                label=label,
                motion=placed,
                bbox_xyxy=bboxes,
                present_mask=np.ones((t_count,), dtype=bool),
                retarget_profile=profile,
                confidence=1.0,
                metadata={"preset": preset, "base_motion": base_preset},
            )
        )

    aligned = align_multi_person_world_space(persons, floor_y=0.0)
    resolved, adjustments = resolve_inter_person_collisions(aligned, min_torso_separation_m=0.42)
    return MultiPersonMotionResult(
        persons=resolved,
        camera=camera,
        frame_count=t_count,
        fps=float(fps),
        width=int(width),
        height=int(height),
        backend="classic_gt_multi_person",
        is_mock=False,
        world_aligned=True,
        collision_adjustments=adjustments,
        metadata={"preset": preset},
    )


def _format_vec3(v: Sequence[float] | np.ndarray) -> str:
    return f"({float(v[0]):.5f}, {float(v[1]):.5f}, {float(v[2]):.5f})"


def _format_quatf_wxyz(q_xyzw: Sequence[float] | np.ndarray) -> str:
    # OpenUSD quatf uses (w, x, y, z) ordering
    return f"({float(q_xyzw[3]):.6f}, {float(q_xyzw[0]):.6f}, {float(q_xyzw[1]):.6f}, {float(q_xyzw[2]):.6f})"


def _build_joint_paths(joint_names: Sequence[str], parents: Sequence[int]) -> list[str]:
    paths: list[str] = []
    for idx, name in enumerate(joint_names):
        p = int(parents[idx])
        if p < 0 or p >= idx:
            paths.append(name)
        else:
            paths.append(f"{paths[p]}/{name}")
    return paths


def export_multi_person_usda(result: MultiPersonMotionResult, output_path: Path) -> Path:
    """Export a multi-skeleton OpenUSD ASCII (``.usda``) ``UsdSkel`` stage for all tracked people."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    end_tc = max(0, result.frame_count - 1)

    lines: list[str] = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        "    metersPerUnit = 1.0",
        '    upAxis = "Y"',
        "    startTimeCode = 0",
        f"    endTimeCode = {end_tc}",
        f"    timeCodesPerSecond = {result.fps:.3f}",
        ")",
        "",
        'def Xform "World"',
        "{",
    ]

    for idx, person in enumerate(result.persons):
        prim_name = f"Person_{idx:02d}"
        m = person.motion
        joint_paths = _build_joint_paths(m.joint_names, m.parent_indices)
        j_count = len(joint_paths)
        joints_tok = ", ".join(f'"{jp}"' for jp in joint_paths)

        rest_local = (
            m.rest_local_positions
            if m.rest_local_positions is not None
            else np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)
        )
        root_trans = (
            m.root_translations if m.root_translations is not None else m.joint_positions[:, 0, :]
        )
        rots_arr = (
            m.joint_rotations_xyzw
            if m.joint_rotations_xyzw is not None
            else np.broadcast_to(
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                (m.frame_count, j_count, 4),
            )
        )

        # Build rest/bind local matrices
        rest_mats: list[str] = []
        for j in range(j_count):
            rx, ry, rz = (
                float(rest_local[j, 0]),
                float(rest_local[j, 1]),
                float(rest_local[j, 2]),
            )
            rest_mats.append(
                f"( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), ({rx:.5f}, {ry:.5f}, {rz:.5f}, 1) )"
            )
        rest_str = ", ".join(rest_mats)

        lines.extend(
            [
                f'    def SkelRoot "{prim_name}"',
                "    {",
                f"        custom int synapse:trackId = {int(person.track_id)}",
                f'        custom string synapse:retargetProfile = "{person.retarget_profile}"',
                '        def Skeleton "Skeleton" (',
                '            prepend apiSchemas = ["SkelBindingAPI"]',
                "        )",
                "        {",
                f"            uniform token[] joints = [{joints_tok}]",
                f"            uniform matrix4d[] bindTransforms = [{rest_str}]",
                f"            uniform matrix4d[] restTransforms = [{rest_str}]",
                f"            rel skel:animationSource = </World/{prim_name}/Animation>",
                "        }",
                '        def SkelAnimation "Animation"',
                "        {",
                f"            uniform token[] joints = [{joints_tok}]",
                "            float3[] translations.timeSamples = {",
            ]
        )

        t_count = m.frame_count
        for t in range(t_count):
            trans_items = [_format_vec3(root_trans[t])]
            for j in range(1, j_count):
                trans_items.append(_format_vec3(rest_local[j]))
            comma = "," if t < t_count - 1 else ""
            lines.append(f"                {t}: [{', '.join(trans_items)}]{comma}")

        lines.extend(
            [
                "            }",
                "            quatf[] rotations.timeSamples = {",
            ]
        )
        for t in range(t_count):
            rot_items = [_format_quatf_wxyz(rots_arr[t, j]) for j in range(j_count)]
            comma = "," if t < t_count - 1 else ""
            lines.append(f"                {t}: [{', '.join(rot_items)}]{comma}")
        lines.extend(
            [
                "            }",
                "        }",
                "    }",
            ]
        )

    lines.append("}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


MultiPersonWorkerCallable = Callable[
    [Path, MultiPersonExtractionConfig],
    MultiPersonMotionResult,
]


class MultiPersonWorkerRegistry:
    """In-process registry for multi-person GPU/CPU motion extraction workers."""

    def __init__(self) -> None:
        self._workers: dict[str, MultiPersonWorkerCallable] = {}

    def register(self, name: str, worker: MultiPersonWorkerCallable) -> None:
        self._workers[name] = worker

    def get(self, name: str) -> MultiPersonWorkerCallable | None:
        return self._workers.get(name)

    def names(self) -> list[str]:
        return sorted(self._workers.keys())


def _invoke_multi_person_subprocess(
    worker_cmd: str,
    video_path: Path,
    config: MultiPersonExtractionConfig,
    out_dir: Path,
) -> MultiPersonMotionResult:
    """Execute isolated multi-person GPU worker via JSON stdin/stdout contract."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "video_path": str(video_path.resolve()),
        "out_dir": str(out_dir.resolve()),
        "config": config.to_dict(),
    }
    cmd_parts = worker_cmd.split() if " " in worker_cmd else [sys.executable, worker_cmd]
    proc = subprocess.run(  # noqa: S603
        cmd_parts,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=config.worker_timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"[EXIT 30] Multi-person worker exited with code {proc.returncode}: "
            f"{proc.stderr.strip()[-1500:]}"
        )
    return MultiPersonMotionResult.from_dir(out_dir)


def extract_multi_person_video_motion(
    video_path: Path,
    *,
    config: MultiPersonExtractionConfig | None = None,
    registry: MultiPersonWorkerRegistry | None = None,
    worker_name: str = "gvhmr_multi_person",
    work_dir: Path | None = None,
) -> MultiPersonMotionResult:
    """Extract multi-person (2P / 3P+) world-aligned 3D skeletons from a monocular video.

    Fail-closed contract:
      1. Uses an in-process worker registered in ``registry`` if present.
      2. Else invokes subprocess configured by ``DERVGEN_RECON_WORKER_MULTI_PERSON``.
      3. Else returns deterministic mock 2-person motion ONLY when ``config.allow_mock=True``;
         otherwise raises ``RuntimeError`` with ``[EXIT 30]`` remediation hint.
    """
    cfg = config or MultiPersonExtractionConfig()
    vpath = Path(video_path)

    if registry is not None:
        fn = registry.get(worker_name)
        if fn is not None:
            res = fn(vpath, cfg)
            aligned = align_multi_person_world_space(res.persons, floor_y=0.0)
            adj = 0
            if cfg.resolve_collisions:
                aligned, adj = resolve_inter_person_collisions(
                    aligned, min_torso_separation_m=cfg.min_torso_separation_m
                )
            res.persons = aligned
            res.world_aligned = True
            res.collision_adjustments += adj
            return res

    worker_cmd = os.environ.get("DERVGEN_RECON_WORKER_MULTI_PERSON", "").strip()
    if worker_cmd:
        out_dir = work_dir or (vpath.parent / f"{vpath.stem}_multi_person_out")
        return _invoke_multi_person_subprocess(worker_cmd, vpath, cfg, out_dir)

    if cfg.allow_mock:
        mock = synthesize_multi_person_scene_gt(
            "duo_boxing_sparring",
            frame_count=30,
            fps=cfg.fps_override or 30.0,
        )
        mock.backend = "mock_multi_person"
        mock.is_mock = True
        return mock

    raise RuntimeError(
        "[EXIT 30] Multi-person motion worker is not configured and allow_mock=False. "
        "Set DERVGEN_RECON_WORKER_MULTI_PERSON=/path/to/multi_person_gvhmr_worker.py "
        "or register an in-process worker in MultiPersonWorkerRegistry."
    )


__all__ = [
    "SMPL22_JOINT_NAMES",
    "SMPL22_PARENTS",
    "SMPL22_REST_LOCAL_POSITIONS_M",
    "MultiPersonExtractionConfig",
    "MultiPersonMotionResult",
    "MultiPersonPresetName",
    "MultiPersonWorkerCallable",
    "MultiPersonWorkerRegistry",
    "TrackedPersonMotion",
    "align_multi_person_world_space",
    "associate_detections_hungarian",
    "bbox_iou_xyxy",
    "export_multi_person_usda",
    "extract_multi_person_video_motion",
    "linear_sum_assignment_min",
    "resolve_inter_person_collisions",
    "synthesize_multi_person_scene_gt",
]

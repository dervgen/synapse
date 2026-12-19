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
from pathlib import Path

import numpy as np

from synapse.mocap._multi_person_core import (
    MultiPersonExtractionConfig as MultiPersonExtractionConfig,
)
from synapse.mocap._multi_person_core import (
    MultiPersonMotionResult as MultiPersonMotionResult,
)
from synapse.mocap._multi_person_core import (
    MultiPersonPresetName as MultiPersonPresetName,
)
from synapse.mocap._multi_person_core import (
    TrackedPersonMotion as TrackedPersonMotion,
)
from synapse.mocap._multi_person_core import (
    _bbox_center as _bbox_center,
)
from synapse.mocap._multi_person_core import (
    _quat_mul_xyzw as _quat_mul_xyzw,
)
from synapse.mocap._multi_person_core import (
    _rotmat_to_quat_xyzw as _rotmat_to_quat_xyzw,
)
from synapse.mocap._multi_person_core import (
    align_multi_person_world_space as align_multi_person_world_space,
)
from synapse.mocap._multi_person_core import (
    associate_detections_hungarian as associate_detections_hungarian,
)
from synapse.mocap._multi_person_core import (
    bbox_iou_xyxy as bbox_iou_xyxy,
)
from synapse.mocap._multi_person_core import (
    linear_sum_assignment_min as linear_sum_assignment_min,
)
from synapse.mocap._multi_person_core import (
    resolve_inter_person_collisions as resolve_inter_person_collisions,
)
from synapse.mocap.bvh_loader import synthesize_classic_motion_gt
from synapse.mocap.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    SMPL22_REST_LOCAL_POSITIONS_M,
    forward_kinematics_positions,
)
from synapse.mocap.retargeting import RetargetProfileName
from synapse.mocap.types import CameraExtrinsics, CameraTrajectory, MocapKinematics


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

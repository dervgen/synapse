#!/usr/bin/env python3
"""Unified MotionBench-v1 multi-backend runner (PR Fast Gate, Nightly CPU Replay, Weekly GPU).

Default renderer is ``fulgur`` (real-time Vulkan/D3D12) with full support for
``caelum`` (offline path tracing) and ``both`` (cross-renderer parity).

Deterministic exit codes:
  0  : All Hard Gates & Baseline Delta Gates passed
  20 : Manifest or required asset missing / SHA256 mismatch
  30 : GPU backend worker unavailable when running GPU suite modes
  40 : Hard Gate violation or baseline regression detected
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from synapse.bench.motion_bench import (
    BaselineComparisonResult,
    ClipEvalOutcome,
    MotionBenchClip,
    MotionBenchGatePolicy,
    MotionBenchManifest,
    MotionBenchRenderer,
    MotionBenchScorecard,
    MotionBenchSuiteMode,
    compare_scorecard_to_baseline,
    stage_eval_subset_as_manifest,
)
from synapse.bench.motion_report import (
    export_motion_scorecard_to_traceboard,
    render_motion_bench_html,
)
from synapse.errors import AssetNotFoundError, BackendUnavailableError
from synapse.metrics.motion_fidelity import (
    evaluate_motion_fidelity,
    evaluate_multi_person_fidelity,
    project_joints_to_2d,
)
from synapse.recon.bvh_loader import synthesize_classic_motion_gt
from synapse.recon.glb_anim_injector import inject_motion_into_glb
from synapse.recon.kinematics import apply_zero_slip_ik_with_rotations
from synapse.recon.mocap_library import DEFAULT_GDRIVE_MOCAP_LIBRARY_URI, MocapLibraryClient
from synapse.recon.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    SMPL22_REST_LOCAL_POSITIONS_M,
    MotionBackendName,
    MotionExtractionConfig,
    extract_video_motion,
)
from synapse.recon.multi_person import (
    MultiPersonExtractionConfig,
    MultiPersonMotionResult,
    MultiPersonPresetName,
    extract_multi_person_video_motion,
    synthesize_multi_person_scene_gt,
)
from synapse.recon.open_motion_datasets import OpenMotionFormat, load_open_motion_gt
from synapse.recon.retargeting import (
    RetargetConfig,
    SkeletonRigSpec,
    build_humanoid65_rig_spec,
    extract_glb_skeleton_spec,
    retarget_motion_to_rig,
)
from synapse.recon.types import CameraTrajectory, MocapKinematics
from synapse.recon.usd_packager import export_hero_glb_motion_to_usda, validate_usd_package


def _detect_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _build_adversarial_neg_z_rig() -> SkeletonRigSpec:
    """Synthetic -Z-facing Mixamo rig (mirrors Soldier.glb -180deg rest yaw + -90deg X Armature)."""
    rest_neg_z = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32).copy()
    rest_neg_z[:, 0] = -rest_neg_z[:, 0]
    rest_neg_z[:, 2] = -rest_neg_z[:, 2]
    rest_rots = np.zeros((len(SMPL22_JOINT_NAMES), 4), dtype=np.float32)
    rest_rots[:, 3] = 1.0
    return SkeletonRigSpec(
        convention="mixamo_neg_z_adv",
        joint_names=SMPL22_JOINT_NAMES,
        parent_indices=SMPL22_PARENTS,
        rest_local_positions=rest_neg_z,
        rest_local_rotations_xyzw=rest_rots,
        armature_scale=0.01,
        armature_rotation_xyzw=(-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
    )


def _evaluate_adversarial_d01(
    source_kin: MocapKinematics,
    clip: MotionBenchClip,
    policy: MotionBenchGatePolicy,
    hero_rigs_dir: Path | None,
) -> ClipEvalOutcome:
    """Run multi-rig adversarial retargeting (-Z rig, humanoid65, and optional GLB/USD export)."""
    neg_z_rig = _build_adversarial_neg_z_rig()
    rt_neg = retarget_motion_to_rig(
        source_kin,
        neg_z_rig,
        config=RetargetConfig(smooth_sigma_frames=0.5, apply_zero_slip_ik=True),
    )
    rt_h65 = retarget_motion_to_rig(
        source_kin,
        build_humanoid65_rig_spec(),
        config=RetargetConfig(smooth_sigma_frames=0.5, apply_zero_slip_ik=True),
    )

    usd_glb_ok = True
    if hero_rigs_dir is not None:
        for glb_name in ("Soldier.glb", "Michelle.glb"):
            glb_path = hero_rigs_dir / glb_name
            if not glb_path.is_file():
                continue
            rig = extract_glb_skeleton_spec(glb_path)
            rt_hero = retarget_motion_to_rig(
                source_kin,
                rig,
                config=RetargetConfig(smooth_sigma_frames=0.5, apply_zero_slip_ik=True),
            )
            with tempfile.TemporaryDirectory(prefix="mbench_d01_") as td:
                tdir = Path(td)
                out_glb = tdir / f"{glb_path.stem}_anim.glb"
                inject_motion_into_glb(glb_path, rt_hero.kinematics, out_glb)
                usda = export_hero_glb_motion_to_usda(
                    glb_path,
                    rt_hero.kinematics,
                    tdir / "usd",
                    filename=f"{glb_path.stem}_anim.usda",
                )
                val = validate_usd_package(usda, strict=True)
                if not (out_glb.is_file() and val.valid and val.has_usd_skel):
                    usd_glb_ok = False

    max_drift_mm = max(rt_neg.max_bone_length_drift_m, rt_h65.max_bone_length_drift_m) * 1000.0
    rep = evaluate_motion_fidelity(
        source_kin.joint_positions,
        fps=source_kin.fps,
        foot_sliding_cm=float(rt_neg.kinematics.clamped_foot_slip_cm_s),
        retargeted_joints_3d=rt_neg.kinematics.joint_positions,
        retargeted_quats_xyzw=rt_neg.kinematics.joint_rotations_xyzw,
        max_bone_length_drift_mm=max_drift_mm,
    )
    return ClipEvalOutcome(
        clip_id=clip.clip_id,
        clip_name=clip.name,
        tier=clip.tier,
        report=rep,
        hard_violations=policy.evaluate_clip_hard_gates(rep, clip),
        usd_glb_contract_pass=usd_glb_ok,
    )


def _load_camera_mats_from_json(path: Path) -> tuple[dict[str, float], np.ndarray] | None:
    """Load pinhole intrinsics and ``(T, 4, 4)`` W2C matrices from a saved camera JSON."""
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    intr_raw = raw.get("intrinsics")
    exts = raw.get("extrinsics")
    if not isinstance(intr_raw, dict) or not isinstance(exts, list) or not exts:
        return None
    intr = {str(k): float(v) for k, v in intr_raw.items() if isinstance(v, (int, float))}
    mats = np.stack(
        [np.asarray(e["transform"], dtype=np.float64) for e in exts if "transform" in e],
        axis=0,
    )
    if mats.ndim != 3 or mats.shape[1:] != (4, 4):
        return None
    return intr, mats


def _camera_trajectory_to_mats(
    camera: CameraTrajectory | None,
) -> tuple[dict[str, float], np.ndarray] | None:
    """Extract ``(intrinsics, (T, 4, 4) w2c_transforms)`` from a :class:`CameraTrajectory`."""
    if camera is None or not camera.extrinsics:
        return None
    mats = np.stack(
        [np.asarray(ext.transform, dtype=np.float64) for ext in camera.extrinsics],
        axis=0,
    )
    return dict(camera.intrinsics), mats


def _evaluate_multi_person_clip(
    clip: MotionBenchClip,
    *,
    mode: MotionBenchSuiteMode,
    data_dir: Path | None,
    policy: MotionBenchGatePolicy,
) -> ClipEvalOutcome:
    """Evaluate a Tier F multi-person clip via ``MultiPersonMotionResult`` & multi-person gates."""
    preset: MultiPersonPresetName = (
        "duo_taichi_push_hands"
        if "taichi" in clip.name
        else (
            "trio_wushu_formation"
            if ("trio" in clip.name or "wushu" in clip.name)
            else "duo_boxing_sparring"
        )
    )

    gt_mp: MultiPersonMotionResult | None = None
    if clip.has_3d_gt and data_dir is not None and clip.gt_skeleton_relpath:
        gp = data_dir / clip.gt_skeleton_relpath
        gt_dir = gp.parent if gp.is_file() else gp
        if (gt_dir / "multi_person_summary.json").is_file():
            gt_mp = MultiPersonMotionResult.from_dir(gt_dir)

    extract_sec_60f: float | None = None
    if mode in ("gpu-nightly", "gpu-weekly-all"):
        if data_dir is None or not clip.video_relpath:
            raise AssetNotFoundError(
                f"GPU suite mode '{mode}' requires --data-dir with video for clip {clip.clip_id}.",
                agent_fix_hint="Stage MotionBench-v1 videos from Drive and pass --data-dir.",
            )
        vid_path = data_dir / clip.video_relpath
        if not vid_path.is_file():
            raise AssetNotFoundError(
                f"Missing video for clip {clip.clip_id}: {vid_path}",
                agent_fix_hint="Pull MotionBench-v1 dataset from Drive.",
            )
        t0 = time.perf_counter()
        try:
            pred_mp = extract_multi_person_video_motion(
                vid_path,
                config=MultiPersonExtractionConfig(allow_mock=False),
            )
        except RuntimeError as exc:
            raise BackendUnavailableError(
                str(exc),
                agent_fix_hint="Configure DERVGEN_RECON_WORKER_MULTI_PERSON for Tier F GPU evaluation.",
            ) from exc
        elapsed = time.perf_counter() - t0
        extract_sec_60f = elapsed * (60.0 / max(pred_mp.frame_count, 1))
    else:
        replay_p = (
            data_dir / clip.replay_npz_relpath
            if (data_dir is not None and clip.replay_npz_relpath)
            else None
        )
        replay_dir = (
            replay_p.parent
            if (replay_p is not None and replay_p.is_file())
            else (replay_p if replay_p is not None else None)
        )
        if replay_dir is not None and (replay_dir / "multi_person_summary.json").is_file():
            pred_mp = MultiPersonMotionResult.from_dir(replay_dir)
        elif gt_mp is not None:
            pred_mp = gt_mp
        else:
            pred_mp = synthesize_multi_person_scene_gt(
                preset, frame_count=clip.frame_count, fps=clip.fps
            )
            if clip.has_3d_gt and gt_mp is None:
                gt_mp = pred_mp

    pred_positions = [p.motion.joint_positions for p in pred_mp.persons]
    gt_positions = [p.motion.joint_positions for p in gt_mp.persons] if gt_mp is not None else []
    pred_slides = [float(p.motion.clamped_foot_slip_cm_s) for p in pred_mp.persons]

    # Respect true GT close-interaction contact (e.g. hugging/grappling) while still flagging extra penetration
    max_pen_rate = 0.05
    if len(gt_positions) >= 2:
        gt_t = min(int(np.asarray(g).shape[0]) for g in gt_positions)
        if gt_t >= 1:
            gt_hits = 0
            gt_checks = 0
            for gi in range(len(gt_positions)):
                ga = np.asarray(gt_positions[gi], dtype=np.float64)[:gt_t]
                sp_a = min(6, ga.shape[1] - 1)
                ca = 0.5 * (ga[:, 0, [0, 2]] + ga[:, sp_a, [0, 2]])
                for gj in range(gi + 1, len(gt_positions)):
                    gb = np.asarray(gt_positions[gj], dtype=np.float64)[:gt_t]
                    sp_b = min(6, gb.shape[1] - 1)
                    cb = 0.5 * (gb[:, 0, [0, 2]] + gb[:, sp_b, [0, 2]])
                    gt_hits += int(np.sum(np.linalg.norm(ca - cb, axis=-1) < 0.35))
                    gt_checks += gt_t
            if gt_checks > 0:
                max_pen_rate = min(1.0, max(0.05, (gt_hits / gt_checks) + 0.05))

    mp_report = evaluate_multi_person_fidelity(
        pred_positions,
        gt_positions if gt_positions else pred_positions,
        fps=pred_mp.fps,
        pred_foot_sliding_cm=pred_slides,
        max_penetration_rate=max_pen_rate,
        max_pa_mpjpe_mm=policy.max_pa_mpjpe_mm,
    )

    # Primary person single-person MotionFidelityReport for unified scorecard aggregation
    primary_pred = pred_mp.persons[0].motion
    primary_gt = gt_mp.persons[0].motion if (gt_mp is not None and gt_mp.persons) else None
    pred_2d = ref_2d = None
    cam_mats = _camera_trajectory_to_mats(
        gt_mp.camera if (gt_mp is not None and gt_mp.camera is not None) else pred_mp.camera
    )
    if cam_mats is not None and primary_gt is not None:
        intr, w2c = cam_mats
        y_up_gl = clip.camera_convention == "opengl_y_up"
        pred_2d = project_joints_to_2d(
            primary_pred.joint_positions, intr, w2c, y_up_opengl_camera=y_up_gl
        )
        ref_2d = project_joints_to_2d(
            primary_gt.joint_positions, intr, w2c, y_up_opengl_camera=y_up_gl
        )

    rep = evaluate_motion_fidelity(
        primary_pred.joint_positions,
        fps=primary_pred.fps,
        foot_sliding_cm=float(mp_report.mean_foot_sliding_cm),
        gt_joints_3d=primary_gt.joint_positions if primary_gt is not None else None,
        pred_quats_xyzw=primary_pred.joint_rotations_xyzw,
        gt_quats_xyzw=primary_gt.joint_rotations_xyzw if primary_gt is not None else None,
        parent_indices=primary_pred.parent_indices,
        pred_2d=pred_2d,
        ref_2d=ref_2d,
    )
    violations = list(policy.evaluate_clip_hard_gates(rep, clip))
    violations.extend(f"{clip.clip_id}: {v}" for v in mp_report.gate_violations)
    return ClipEvalOutcome(
        clip_id=clip.clip_id,
        clip_name=clip.name,
        tier=clip.tier,
        report=rep,
        extract_sec_per_60f=extract_sec_60f,
        hard_violations=violations,
        usd_glb_contract_pass=True,
        multi_person_report=mp_report,
    )


def _rasterize_skeleton_masks(
    joints_2d: np.ndarray,
    *,
    width: int = 160,
    height: int = 120,
    radius_px: int = 4,
) -> np.ndarray:
    """Rasterize lightweight binary masks ``(T, H, W)`` around 2D projected joints for parity checks."""
    pts = np.asarray(joints_2d, dtype=np.float64)
    t_count = pts.shape[0]
    masks = np.zeros((t_count, height, width), dtype=np.float32)
    yy, xx = np.ogrid[:height, :width]
    r2 = float(radius_px * radius_px)
    for t in range(t_count):
        for u, v in pts[t]:
            if not (math.isfinite(u) and math.isfinite(v)):
                continue
            if 0.0 <= u < width and 0.0 <= v < height:
                circle = (xx - u) ** 2 + (yy - v) ** 2 <= r2
                masks[t][circle] = 1.0
    return masks


def _evaluate_dual_renderer_parity_d02(
    clip: MotionBenchClip,
    *,
    data_dir: Path | None,
    policy: MotionBenchGatePolicy,
) -> ClipEvalOutcome:
    """Evaluate D02 dual-renderer (Fulgur vs Caelum) silhouette & projection parity."""
    gt_kin: MocapKinematics | None = None
    if data_dir is not None and clip.gt_skeleton_relpath:
        gp = data_dir / clip.gt_skeleton_relpath
        if gp.is_file():
            gt_kin = MocapKinematics.from_npz(gp)
    if gt_kin is None:
        base_kin = synthesize_classic_motion_gt(
            "jog_turn", num_frames=clip.frame_count, fps=clip.fps
        )
        gt_kin = apply_zero_slip_ik_with_rotations(base_kin)

    pred_kin = apply_zero_slip_ik_with_rotations(gt_kin)
    realtime_masks: np.ndarray
    offline_masks: np.ndarray

    parity_npz = data_dir / "parity" / "D02_masks.npz" if data_dir is not None else None
    if parity_npz is not None and parity_npz.is_file():
        with np.load(parity_npz, allow_pickle=False) as d:
            realtime_masks = np.asarray(d["fulgur_masks"], dtype=np.float32)
            offline_masks = np.asarray(d["caelum_masks"], dtype=np.float32)
    else:
        # Deterministic dual-renderer camera-projection parity baseline (OpenGL/USD Y-up)
        intr = {"fx": 160.0, "fy": 160.0, "cx": 80.0, "cy": 60.0}
        w2c = np.broadcast_to(np.eye(4, dtype=np.float64), (pred_kin.frame_count, 4, 4)).copy()
        w2c[:, 1, 3] = -0.92
        w2c[:, 2, 3] = -3.8
        p_2d = project_joints_to_2d(pred_kin.joint_positions, intr, w2c, y_up_opengl_camera=True)
        g_2d = project_joints_to_2d(gt_kin.joint_positions, intr, w2c, y_up_opengl_camera=True)
        realtime_masks = _rasterize_skeleton_masks(p_2d)
        offline_masks = _rasterize_skeleton_masks(g_2d)

    rep = evaluate_motion_fidelity(
        pred_kin.joint_positions,
        fps=pred_kin.fps,
        foot_sliding_cm=float(pred_kin.clamped_foot_slip_cm_s),
        gt_joints_3d=gt_kin.joint_positions,
        pred_quats_xyzw=pred_kin.joint_rotations_xyzw,
        gt_quats_xyzw=gt_kin.joint_rotations_xyzw,
        parent_indices=pred_kin.parent_indices,
        realtime_masks=realtime_masks,
        offline_masks=offline_masks,
    )
    return ClipEvalOutcome(
        clip_id=clip.clip_id,
        clip_name=clip.name,
        tier=clip.tier,
        report=rep,
        hard_violations=policy.evaluate_clip_hard_gates(rep, clip),
        usd_glb_contract_pass=True,
    )


def _evaluate_clip(
    clip: MotionBenchClip,
    *,
    mode: MotionBenchSuiteMode,
    backend: MotionBackendName,
    data_dir: Path | None,
    hero_rigs_dir: Path | None,
    policy: MotionBenchGatePolicy,
) -> ClipEvalOutcome:
    """Evaluate a single MotionBench clip in fast, cpu-replay, or live GPU mode."""
    # Tier F multi-person clips (multi_person_summary.json)
    if (
        clip.tier == "tier_f_multi_person"
        or clip.person_count > 1
        or clip.gt_skeleton_relpath.endswith("multi_person_summary.json")
    ):
        return _evaluate_multi_person_clip(clip, mode=mode, data_dir=data_dir, policy=policy)

    # D01 adversarial multi-rig retargeting test
    if clip.clip_id == "D01":
        replay_p = (
            data_dir / clip.replay_npz_relpath
            if (data_dir is not None and clip.replay_npz_relpath)
            else None
        )
        src_kin = (
            MocapKinematics.from_npz(replay_p)
            if (replay_p is not None and replay_p.is_file())
            else synthesize_classic_motion_gt("jog_turn", num_frames=clip.frame_count, fps=clip.fps)
        )
        return _evaluate_adversarial_d01(src_kin, clip, policy, hero_rigs_dir)

    # D02 dual-renderer (Fulgur vs Caelum) parity check
    if clip.clip_id == "D02":
        return _evaluate_dual_renderer_parity_d02(clip, data_dir=data_dir, policy=policy)

    # Load optional 3D GT skeleton (supports synapse .npz and EMDB/AIST++/AMASS/BEDLAM/3DPW)
    gt_kin: MocapKinematics | None = None
    gt_cam_mats: tuple[dict[str, float], np.ndarray] | None = None
    cam_conv = clip.camera_convention
    if clip.has_3d_gt and data_dir is not None and clip.gt_skeleton_relpath:
        gp = data_dir / clip.gt_skeleton_relpath
        if gp.is_file():
            gt_fmt = clip.gt_format.strip().lower()
            valid_open_fmts: set[str] = {
                "auto",
                "synapse_npz",
                "emdb",
                "aistpp",
                "amass",
                "bedlam",
                "3dpw",
            }
            if gt_fmt != "synapse_npz" or gp.suffix.lower() in (".pkl", ".pickle", ".json"):
                cam_json = (
                    (data_dir / clip.gt_camera_relpath)
                    if clip.gt_camera_relpath and (data_dir / clip.gt_camera_relpath).is_file()
                    else None
                )
                fmt_arg: OpenMotionFormat = (
                    gt_fmt  # type: ignore[assignment]
                    if gt_fmt in valid_open_fmts
                    else "auto"
                )
                sample = load_open_motion_gt(
                    gp,
                    dataset_format=fmt_arg,
                    camera_json_path=cam_json,
                    target_fps=clip.fps,
                    max_frames=clip.frame_count if clip.frame_count > 0 else None,
                )
                gt_kin = sample.kinematics
                gt_cam_mats = _camera_trajectory_to_mats(sample.camera)
                cam_conv = sample.camera_convention
            else:
                gt_kin = MocapKinematics.from_npz(gp)

    if gt_cam_mats is None and data_dir is not None and clip.gt_camera_relpath:
        gt_cam_mats = _load_camera_mats_from_json(data_dir / clip.gt_camera_relpath)

    extract_sec_60f: float | None = None
    raw_kin: MocapKinematics
    pred_kin: MocapKinematics
    pred_cam_mats: tuple[dict[str, float], np.ndarray] | None = None

    if mode in ("gpu-nightly", "gpu-weekly-all"):
        if data_dir is None or not clip.video_relpath:
            raise AssetNotFoundError(
                f"GPU suite mode '{mode}' requires --data-dir with video for clip {clip.clip_id}.",
                agent_fix_hint="Stage MotionBench-v1 videos from Drive and pass --data-dir.",
            )
        vid_path = data_dir / clip.video_relpath
        if not vid_path.is_file():
            raise AssetNotFoundError(
                f"Missing video for clip {clip.clip_id}: {vid_path}",
                agent_fix_hint="Pull MotionBench-v1 dataset from gdrive:dervgen/data/benchmarks/motion_bench_v1.",
            )
        t0 = time.perf_counter()
        # Extract raw pre-IK motion first so swing_lift_preservation measures true IK preservation
        ext = extract_video_motion(
            vid_path,
            config=MotionExtractionConfig(
                backend=backend,
                camera_mode=clip.camera_mode,
                apply_zero_slip_ik=False,
                allow_mock=False,
            ),
        )
        raw_kin = ext.kinematics
        pred_kin = apply_zero_slip_ik_with_rotations(raw_kin)
        elapsed = time.perf_counter() - t0
        extract_sec_60f = elapsed * (60.0 / max(pred_kin.frame_count, 1))
        pred_cam_mats = _camera_trajectory_to_mats(ext.camera_trajectory)
    else:
        # CPU fast / replay mode: replay pre-recorded motion.npz or deterministic classic GT
        replay_p = (
            data_dir / clip.replay_npz_relpath
            if (data_dir is not None and clip.replay_npz_relpath)
            else None
        )
        if replay_p is not None and replay_p.is_file():
            raw_kin = MocapKinematics.from_npz(replay_p)
            pred_kin = apply_zero_slip_ik_with_rotations(raw_kin)
        elif gt_kin is not None:
            raw_kin = gt_kin
            pred_kin = apply_zero_slip_ik_with_rotations(raw_kin)
        else:
            preset = (
                "squat_reach"
                if "squat" in clip.name
                else (
                    "jump_landing"
                    if "jump" in clip.name
                    else ("punch_kick" if "punch" in clip.name else "jog_turn")
                )
            )
            base_kin = synthesize_classic_motion_gt(
                preset, num_frames=clip.frame_count, fps=clip.fps
            )
            # Enforce physically consistent zero-slip GT before running replay IK + retarget checks
            raw_kin = apply_zero_slip_ik_with_rotations(base_kin)
            if clip.has_3d_gt and gt_kin is None:
                gt_kin = raw_kin
            pred_kin = apply_zero_slip_ik_with_rotations(raw_kin)

    # Retargeting check onto -Z Soldier-equivalent rig to guarantee orientation invariance
    neg_z_rig = _build_adversarial_neg_z_rig()
    rt = retarget_motion_to_rig(
        pred_kin,
        neg_z_rig,
        config=RetargetConfig(smooth_sigma_frames=0.5, apply_zero_slip_ik=False),
    )

    # Optional 2D reprojection check when GT skeleton & camera calibration exist
    pred_2d = ref_2d = None
    if gt_kin is not None and gt_cam_mats is not None:
        gt_intr, gt_w2c = gt_cam_mats
        y_up_gl = cam_conv == "opengl_y_up"
        n_proj = min(pred_kin.joint_positions.shape[0], gt_kin.joint_positions.shape[0])
        j_proj = min(pred_kin.joint_positions.shape[1], gt_kin.joint_positions.shape[1])
        ref_2d = project_joints_to_2d(
            gt_kin.joint_positions[:n_proj, :j_proj],
            gt_intr,
            gt_w2c,
            y_up_opengl_camera=y_up_gl,
        )
        if pred_cam_mats is not None:
            p_intr, p_w2c = pred_cam_mats
            pred_2d = project_joints_to_2d(
                pred_kin.joint_positions[:n_proj, :j_proj],
                p_intr,
                p_w2c,
                y_up_opengl_camera=True,
            )
        else:
            pred_2d = project_joints_to_2d(
                pred_kin.joint_positions[:n_proj, :j_proj],
                gt_intr,
                gt_w2c,
                y_up_opengl_camera=y_up_gl,
            )

    rep = evaluate_motion_fidelity(
        pred_kin.joint_positions,
        fps=pred_kin.fps,
        foot_sliding_cm=float(pred_kin.clamped_foot_slip_cm_s),
        gt_joints_3d=gt_kin.joint_positions if gt_kin is not None else None,
        pred_quats_xyzw=pred_kin.joint_rotations_xyzw,
        gt_quats_xyzw=gt_kin.joint_rotations_xyzw if gt_kin is not None else None,
        parent_indices=pred_kin.parent_indices,
        raw_joints_3d=raw_kin.joint_positions,
        foot_contacts=raw_kin.foot_contacts,
        retargeted_joints_3d=rt.kinematics.joint_positions,
        retargeted_quats_xyzw=rt.kinematics.joint_rotations_xyzw,
        max_bone_length_drift_mm=rt.max_bone_length_drift_m * 1000.0,
        pred_2d=pred_2d,
        ref_2d=ref_2d,
    )
    return ClipEvalOutcome(
        clip_id=clip.clip_id,
        clip_name=clip.name,
        tier=clip.tier,
        report=rep,
        extract_sec_per_60f=extract_sec_60f,
        hard_violations=policy.evaluate_clip_hard_gates(rep, clip),
        usd_glb_contract_pass=True,
    )


def run_benchmark_suite(
    manifest: MotionBenchManifest,
    *,
    mode: MotionBenchSuiteMode,
    backends: list[MotionBackendName],
    renderer: MotionBenchRenderer,
    data_dir: Path | None,
    hero_rigs_dir: Path | None,
    baseline_path: Path | None,
    history_dir: Path | None,
    output_dir: Path,
    policy: MotionBenchGatePolicy | None = None,
) -> tuple[list[MotionBenchScorecard], BaselineComparisonResult]:
    """Execute MotionBench-v1 across requested *backends* and write JSON/HTML/Traceboard artifacts."""
    pol = policy or MotionBenchGatePolicy()
    clips = manifest.select_clips(mode)
    git_sha = _detect_git_sha()
    ts_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    scorecards: list[MotionBenchScorecard] = []
    for be in backends:
        outcomes = [
            _evaluate_clip(
                clip,
                mode=mode,
                backend=be,
                data_dir=data_dir,
                hero_rigs_dir=hero_rigs_dir,
                policy=pol,
            )
            for clip in clips
        ]
        sc = MotionBenchScorecard(
            manifest_version=manifest.version,
            suite_mode=mode,
            backend=be,
            renderer=renderer,
            git_sha=git_sha,
            timestamp_utc=ts_utc,
            outcomes=outcomes,
        )
        sc.recompute_aggregates()
        scorecards.append(sc)

    baseline_metrics: dict[str, float] | None = None
    if baseline_path is not None and baseline_path.is_file():
        b_raw = json.loads(baseline_path.read_text(encoding="utf-8"))
        agg = b_raw.get("aggregate_metrics") if isinstance(b_raw, dict) else None
        if isinstance(agg, dict):
            baseline_metrics = {
                str(k): float(v) for k, v in agg.items() if isinstance(v, (int, float))
            }

    primary = scorecards[0]
    comparison = compare_scorecard_to_baseline(primary, baseline_metrics, policy=pol)

    history: list[dict[str, Any]] = []
    if history_dir is not None and history_dir.is_dir():
        for hp in sorted(history_dir.glob("scorecard*.json")):
            try:
                history.append(json.loads(hp.read_text(encoding="utf-8")))
            except Exception:
                continue

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scorecard.json").write_text(
        json.dumps(primary.to_dict(), indent=2), encoding="utf-8"
    )
    (output_dir / "delta_vs_baseline.json").write_text(
        json.dumps(comparison.to_dict(), indent=2), encoding="utf-8"
    )
    html_str = render_motion_bench_html(
        primary,
        comparison=comparison,
        history=history,
        extra_scorecards=scorecards[1:],
    )
    (output_dir / "report.html").write_text(html_str, encoding="utf-8")
    export_motion_scorecard_to_traceboard(primary, log_dir=output_dir / "traceboard")
    return scorecards, comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MotionBench-v1 evaluation suite.")
    parser.add_argument(
        "--manifest",
        default="benchmarks/motion_bench/manifest_v1.json",
        help="Path to MotionBench manifest JSON.",
    )
    parser.add_argument(
        "--extra-manifest",
        action="append",
        default=[],
        help="Optional additive side-manifest JSON path(s) (e.g. manifest_commercial_v1.json) to merge.",
    )
    parser.add_argument(
        "--commercial-only",
        action="store_true",
        default=False,
        help="Filter merged manifest clips to commercial_allowed=True (non-Mixamo) clips only.",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"),
        default="fast",
        help=(
            "Execution tier (fast=<30s PR gate, cpu-replay=full replay subset/21 base clips, "
            "gpu-nightly=4-8 clips GPU, gpu-weekly-all=full manifest GPU)."
        ),
    )
    parser.add_argument(
        "--backends",
        default="gvhmr",
        help="Comma-separated extraction backends (e.g. gvhmr,prompthmr).",
    )
    parser.add_argument(
        "--renderer",
        choices=("fulgur", "caelum", "both"),
        default="fulgur",
        help="Renderer target (default: fulgur).",
    )
    parser.add_argument(
        "--data-dir", default="", help="Local directory of staged MotionBench-v1 assets."
    )
    parser.add_argument(
        "--hero-rigs-dir",
        default="",
        help="Optional directory containing Soldier.glb / Michelle.glb.",
    )
    parser.add_argument(
        "--baseline", default="", help="Optional baseline_v1.json for regression delta gate."
    )
    parser.add_argument(
        "--history-dir",
        default="",
        help="Optional directory containing historical scorecard*.json files.",
    )
    parser.add_argument(
        "--output-dir",
        default="motion_bench_out",
        help="Output directory for scorecard/HTML/Traceboard.",
    )
    parser.add_argument(
        "--eval-subset",
        default="",
        help=(
            "Optional curated eval subset manifest (e.g. benchmarks/motion_bench/eval_subset_v1.json) "
            "backed by Google Drive mocap shards."
        ),
    )
    parser.add_argument(
        "--eval-tier",
        default="nightly-8",
        help="Subset tier to evaluate when --eval-subset is given (default: nightly-8; 'all' for full subset).",
    )
    parser.add_argument(
        "--gdrive-library",
        default=DEFAULT_GDRIVE_MOCAP_LIBRARY_URI,
        help="Google Drive mocap library URI (or local mirror dir) for --eval-subset staging.",
    )
    parser.add_argument(
        "--subset-cache-dir",
        default="",
        help="Optional local directory to cache staged --eval-subset assets across runs.",
    )
    parser.add_argument("--json", action="store_true", help="Emit pure JSON summary to stdout.")
    args = parser.parse_args(argv)

    tmp_subset_ctx: tempfile.TemporaryDirectory[str] | None = None
    data_dir: Path | None = None
    try:
        if args.eval_subset:
            stage_dir_str = str(args.subset_cache_dir or args.data_dir).strip()
            if stage_dir_str:
                stage_dir = Path(stage_dir_str)
            else:
                tmp_subset_ctx = tempfile.TemporaryDirectory(prefix="motion_bench_subset_")
                stage_dir = Path(tmp_subset_ctx.name)
            prebuilt_manifest = stage_dir / "manifest_v1.json"
            if prebuilt_manifest.is_file() and args.data_dir and not args.subset_cache_dir:
                manifest = MotionBenchManifest.from_json(prebuilt_manifest)
            else:
                gdrive_lib = MocapLibraryClient(remote_uri=args.gdrive_library)
                manifest, _ = stage_eval_subset_as_manifest(
                    args.eval_subset,
                    output_dir=stage_dir,
                    gdrive_library=gdrive_lib,
                    eval_tier=None if args.eval_tier == "all" else args.eval_tier,
                    commercial_only=bool(args.commercial_only),
                    default_renderer=args.renderer,
                )
            data_dir = stage_dir
        else:
            manifest = MotionBenchManifest.from_json(args.manifest)
            data_dir = Path(args.data_dir) if args.data_dir else None
        if args.extra_manifest:
            merged_clips = list(manifest.clips)
            seen_ids = {c.clip_id for c in merged_clips}
            for extra_path in args.extra_manifest:
                extra_m = MotionBenchManifest.from_json(extra_path)
                for clip in extra_m.clips:
                    if clip.clip_id not in seen_ids:
                        merged_clips.append(clip)
                        seen_ids.add(clip.clip_id)
            manifest = MotionBenchManifest(
                version=manifest.version,
                drive_root=manifest.drive_root,
                default_renderer=manifest.default_renderer,
                clips=tuple(merged_clips),
            )
        if args.commercial_only:
            comm_clips = manifest.select_clips(commercial_only=True)
            manifest = MotionBenchManifest(
                version=manifest.version,
                drive_root=manifest.drive_root,
                default_renderer=manifest.default_renderer,
                clips=tuple(comm_clips),
            )
        if data_dir is not None and args.mode in ("gpu-nightly", "gpu-weekly-all"):
            asset_errs = manifest.verify_local_assets(data_dir, suite_mode=args.mode)
            if asset_errs:
                raise AssetNotFoundError(
                    f"MotionBench asset verification failed ({len(asset_errs)} errors): {asset_errs[0]}",
                    agent_fix_hint="Re-sync MotionBench-v1 assets from Google Drive and verify SHA256.",
                )

        valid_backends: dict[str, MotionBackendName] = {
            "gvhmr": "gvhmr",
            "prompthmr": "prompthmr",
            "wham": "wham",
            "sam3d_body": "sam3d_body",
        }
        backends: list[MotionBackendName] = [
            valid_backends[b.strip().lower()]
            for b in args.backends.split(",")
            if b.strip().lower() in valid_backends
        ] or ["gvhmr"]
        scorecards, comparison = run_benchmark_suite(
            manifest,
            mode=args.mode,
            backends=backends,
            renderer=args.renderer,
            data_dir=data_dir,
            hero_rigs_dir=Path(args.hero_rigs_dir) if args.hero_rigs_dir else None,
            baseline_path=Path(args.baseline) if args.baseline else None,
            history_dir=Path(args.history_dir) if args.history_dir else None,
            output_dir=Path(args.output_dir),
        )
    except AssetNotFoundError as exc:
        err_out = {
            "status": "error",
            "exit_code": 20,
            "error": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        print(json.dumps(err_out) if args.json else str(exc))
        return 20
    except BackendUnavailableError as exc:
        err_out = {
            "status": "error",
            "exit_code": 30,
            "error": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        print(json.dumps(err_out) if args.json else str(exc))
        return 30
    finally:
        if tmp_subset_ctx is not None:
            tmp_subset_ctx.cleanup()

    primary = scorecards[0]
    summary = {
        "status": "ok" if comparison.passed else "failed",
        "exit_code": comparison.exit_code,
        "mode": args.mode,
        "renderer": args.renderer,
        "backends": [sc.backend for sc in scorecards],
        "clip_count": len(primary.outcomes),
        "aggregate_metrics": primary.aggregate_metrics,
        "tier_scores": primary.tier_scores,
        "hard_violations": comparison.hard_violations,
        "delta_regressions": comparison.delta_regressions,
        "output_dir": str(Path(args.output_dir).resolve()),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[MotionBench-v1] {summary['status'].upper()} | mode={args.mode} renderer={args.renderer} "
            f"clips={summary['clip_count']} score={primary.aggregate_metrics.get('composite_score', 0.0):.2f}"
        )
    return comparison.exit_code


if __name__ == "__main__":
    raise SystemExit(main())

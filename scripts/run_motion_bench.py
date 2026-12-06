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
)
from synapse.bench.motion_report import (
    export_motion_scorecard_to_traceboard,
    render_motion_bench_html,
)
from synapse.errors import AssetNotFoundError, BackendUnavailableError
from synapse.metrics.motion_fidelity import evaluate_motion_fidelity
from synapse.recon.bvh_loader import synthesize_classic_motion_gt
from synapse.recon.glb_anim_injector import inject_motion_into_glb
from synapse.recon.kinematics import apply_zero_slip_ik_with_rotations
from synapse.recon.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    SMPL22_REST_LOCAL_POSITIONS_M,
    MotionBackendName,
    MotionExtractionConfig,
    extract_video_motion,
)
from synapse.recon.retargeting import (
    RetargetConfig,
    SkeletonRigSpec,
    build_humanoid65_rig_spec,
    extract_glb_skeleton_spec,
    retarget_motion_to_rig,
)
from synapse.recon.types import MocapKinematics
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

    # Load optional 3D GT skeleton
    gt_kin: MocapKinematics | None = None
    if clip.has_3d_gt and data_dir is not None and clip.gt_skeleton_relpath:
        gp = data_dir / clip.gt_skeleton_relpath
        if gp.is_file():
            gt_kin = MocapKinematics.from_npz(gp)

    extract_sec_60f: float | None = None
    raw_kin: MocapKinematics
    pred_kin: MocapKinematics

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
        ext = extract_video_motion(
            vid_path,
            config=MotionExtractionConfig(
                backend=backend,
                camera_mode=clip.camera_mode,
                apply_zero_slip_ik=True,
                allow_mock=False,
            ),
        )
        elapsed = time.perf_counter() - t0
        extract_sec_60f = elapsed * (60.0 / max(ext.kinematics.frame_count, 1))
        pred_kin = ext.kinematics
        raw_kin = ext.kinematics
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

    rep = evaluate_motion_fidelity(
        pred_kin.joint_positions,
        fps=pred_kin.fps,
        foot_sliding_cm=float(pred_kin.clamped_foot_slip_cm_s),
        gt_joints_3d=gt_kin.joint_positions if gt_kin is not None else None,
        pred_quats_xyzw=pred_kin.joint_rotations_xyzw,
        gt_quats_xyzw=gt_kin.joint_rotations_xyzw if gt_kin is not None else None,
        raw_joints_3d=raw_kin.joint_positions,
        foot_contacts=raw_kin.foot_contacts,
        retargeted_joints_3d=rt.kinematics.joint_positions,
        retargeted_quats_xyzw=rt.kinematics.joint_rotations_xyzw,
        max_bone_length_drift_mm=rt.max_bone_length_drift_m * 1000.0,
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
        "--mode",
        choices=("fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"),
        default="fast",
        help="Execution tier (fast=<30s PR gate, cpu-replay=16 clips CPU, gpu-nightly=4 clips GPU, gpu-weekly-all=all 16 clips GPU).",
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
    parser.add_argument("--json", action="store_true", help="Emit pure JSON summary to stdout.")
    args = parser.parse_args(argv)

    try:
        manifest = MotionBenchManifest.from_json(args.manifest)
        data_dir = Path(args.data_dir) if args.data_dir else None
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

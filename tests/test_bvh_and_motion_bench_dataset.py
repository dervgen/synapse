"""Unit tests for classic BVH/GLB GT loaders and MotionBench-v1 dataset builder (PR 2)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from synapse.bench.motion_bench import MotionBenchManifest
from synapse.recon.bvh_loader import (
    extract_glb_animation_gt,
    load_bvh_as_kinematics,
    parse_bvh_file,
    synthesize_classic_motion_gt,
)

_SAMPLE_CMU_BVH = """HIERARCHY
ROOT Hips
{
    OFFSET 0.00 95.00 0.00
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    JOINT LeftUpLeg
    {
        OFFSET 9.00 -6.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftLeg
        {
            OFFSET 0.00 -42.00 0.00
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT LeftFoot
            {
                OFFSET 0.00 -41.00 0.00
                CHANNELS 3 Zrotation Xrotation Yrotation
                End Site
                {
                    OFFSET 0.00 -6.00 12.00
                }
            }
        }
    }
    JOINT RightUpLeg
    {
        OFFSET -9.00 -6.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightLeg
        {
            OFFSET 0.00 -42.00 0.00
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT RightFoot
            {
                OFFSET 0.00 -41.00 0.00
                CHANNELS 3 Zrotation Xrotation Yrotation
                End Site
                {
                    OFFSET 0.00 -6.00 12.00
                }
            }
        }
    }
    JOINT Spine
    {
        OFFSET 0.00 12.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT Neck
        {
            OFFSET 0.00 38.00 0.00
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT Head
            {
                OFFSET 0.00 14.00 0.00
                CHANNELS 3 Zrotation Xrotation Yrotation
                End Site
                {
                    OFFSET 0.00 12.00 0.00
                }
            }
        }
    }
}
MOTION
Frames: 4
Frame Time: 0.0333333
0.0 95.0 0.0 0 0 0 0 15 0 0 -25 0 0 0 0 0 -15 0 0 -5 0 0 0 0 0 0 0 0 0 0 0 0 0
0.0 96.0 5.0 0 0 0 0 5 0 0 -15 0 0 0 0 0 -5 0 0 -15 0 0 0 0 0 0 0 0 0 0 0 0 0
0.0 95.0 10.0 0 0 0 0 -15 0 0 -5 0 0 0 0 0 15 0 0 -25 0 0 0 0 0 0 0 0 0 0 0 0 0
0.0 94.0 15.0 0 0 0 0 -5 0 0 -15 0 0 0 0 0 5 0 0 -15 0 0 0 0 0 0 0 0 0 0 0 0 0
"""


def test_parse_and_load_cmu_style_bvh_to_smpl22(tmp_path: Path) -> None:
    bvh_path = tmp_path / "cmu_walk.bvh"
    bvh_path.write_text(_SAMPLE_CMU_BVH, encoding="utf-8")

    joints, raw_frames, fps = parse_bvh_file(bvh_path)
    assert len(joints) == 10
    assert raw_frames.shape == (4, 33)
    assert fps == pytest.approx(30.0, rel=1e-2)

    kin = load_bvh_as_kinematics(bvh_path, target_fps=30.0, map_to_smpl22=True)
    assert kin.frame_count == 4
    assert kin.skeleton_convention == "smpl22"
    assert kin.joint_positions.shape == (4, 22, 3)
    assert kin.joint_rotations_xyzw is not None
    assert kin.joint_rotations_xyzw.shape == (4, 22, 4)
    # cm -> m auto-scaling keeps adult pelvis height realistic (~0.8m - 1.1m)
    assert 0.70 <= float(kin.joint_positions[0, 0, 1]) <= 1.15
    # Rigid bone lengths invariant across all frames (thigh = 0.42m)
    l_thigh = np.linalg.norm(kin.joint_positions[:, 4] - kin.joint_positions[:, 1], axis=-1)
    assert float(np.max(l_thigh) - np.min(l_thigh)) < 1e-4
    assert float(np.mean(l_thigh)) == pytest.approx(0.42, abs=1e-3)


def test_classic_motion_presets_are_finite_and_distinct() -> None:
    for preset in ("jog_turn", "squat_reach", "punch_kick", "jump_landing"):
        kin = synthesize_classic_motion_gt(preset, num_frames=36, fps=30.0)
        assert kin.joint_positions.shape == (36, 22, 3)
        assert bool(np.all(np.isfinite(kin.joint_positions)))
        assert kin.joint_rotations_xyzw is not None
        norms = np.linalg.norm(kin.joint_rotations_xyzw, axis=-1)
        assert float(np.min(norms)) > 0.999
        if preset == "jump_landing":
            # Mid-jump airborne frames must have zero foot contacts
            assert float(np.min(kin.foot_contacts.sum(axis=-1))) == 0.0


def test_manifest_v1_schema_and_suite_coverage() -> None:
    manifest_path = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "motion_bench" / "manifest_v1.json"
    )
    manifest = MotionBenchManifest.from_json(manifest_path)
    assert manifest.default_renderer == "fulgur"
    assert len(manifest.clips) >= 22
    assert len(manifest.select_clips("fast")) >= 3
    assert len(manifest.select_clips("gpu-nightly")) == 4
    assert len(manifest.select_clips("gpu-weekly-all")) == len(manifest.clips)
    # Tier A (6) + Tier C (4) + D02 all provide 3D GT skeletons
    gt_clips = [c for c in manifest.clips if c.has_3d_gt]
    assert len(gt_clips) >= 10


def test_build_motion_bench_dataset_cli_cpu_preview(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "build_motion_bench_dataset.py"
    manifest = repo_root / "benchmarks" / "motion_bench" / "manifest_v1.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(manifest),
            "--output-dir",
            str(tmp_path / "ds"),
            "--hero-rigs-dir",
            str(tmp_path / "no_rigs"),
            "--clips",
            "A01,A06,C01,C02",
            "--allow-cpu-preview",
            "--json",
        ],
        env={**os.environ, "PYTHONPATH": str(repo_root / "python")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "ok"
    assert payload["renderer"] == "fulgur"
    assert payload["built_count"] == 4
    built_manifest = MotionBenchManifest.from_json(tmp_path / "ds" / "manifest_v1.json")
    assert (tmp_path / "ds" / "gt" / "C01_gt_skeleton_22.npz").is_file()
    assert (tmp_path / "ds" / "gt" / "C01_gt_camera.json").is_file()
    assert (tmp_path / "ds" / "replay" / "C01_replay_motion.npz").is_file()
    assert (
        built_manifest.verify_local_assets(tmp_path / "ds", suite_mode="fast", require_video=False)
        == []
    )


def test_extract_glb_animation_gt_on_real_soldier_if_present() -> None:
    soldier = Path(r"h:\dervgen\fulgur\samples\assets\models\Soldier.glb")
    if not soldier.is_file():
        pytest.skip("Soldier.glb not present locally")
    kin = extract_glb_animation_gt(soldier, clip_name="Walk", num_frames=20, fps=30.0)
    assert kin.joint_positions.shape == (20, 22, 3)
    assert bool(np.all(np.isfinite(kin.joint_positions)))
    # Soldier walking height (head - min ankle) should be realistic (~1.3m - 1.6m)
    span_y = float(
        kin.joint_positions[0, 15, 1]
        - min(kin.joint_positions[0, 7, 1], kin.joint_positions[0, 8, 1])
    )
    assert 1.2 <= span_y <= 1.65

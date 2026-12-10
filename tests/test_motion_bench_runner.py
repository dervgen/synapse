"""End-to-end tests for MotionBench-v1 runner, HTML radar/trend dashboard, and Exit 40 gate (PR 3)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from synapse.bench.motion_bench import MotionBenchManifest
from synapse.bench.motion_report import render_motion_bench_html


def test_motion_bench_fast_mode_cli_passes_and_emits_html_svg(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "run_motion_bench.py"
    manifest = repo_root / "benchmarks" / "motion_bench" / "manifest_v1.json"
    out_dir = tmp_path / "fast_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(manifest),
            "--mode",
            "fast",
            "--renderer",
            "fulgur",
            "--output-dir",
            str(out_dir),
            "--json",
        ],
        env={**os.environ, "PYTHONPATH": str(repo_root / "python")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout)
    assert payload["status"] == "ok"
    assert payload["exit_code"] == 0
    assert payload["renderer"] == "fulgur"
    assert payload["clip_count"] >= 3
    assert payload["hard_violations"] == []

    assert (out_dir / "scorecard.json").is_file()
    assert (out_dir / "delta_vs_baseline.json").is_file()
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "5-Pillar Radar" in html_text
    assert "Composite Score Trend" in html_text


def test_motion_bench_baseline_regression_exits_40(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "run_motion_bench.py"
    manifest = repo_root / "benchmarks" / "motion_bench" / "manifest_v1.json"

    # Inject an impossibly strict baseline so composite_score regresses by >2 pts -> Exit 40
    strict_base = tmp_path / "strict_baseline.json"
    strict_base.write_text(
        json.dumps({"aggregate_metrics": {"pa_mpjpe_mm": -10.0, "composite_score": 110.0}}),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(manifest),
            "--mode",
            "fast",
            "--baseline",
            str(strict_base),
            "--output-dir",
            str(tmp_path / "reg_out"),
            "--json",
        ],
        env={**os.environ, "PYTHONPATH": str(repo_root / "python")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 40
    payload = json.loads(proc.stdout)
    assert payload["status"] == "failed"
    assert payload["exit_code"] == 40
    assert len(payload["delta_regressions"]) >= 1


def test_motion_bench_multi_backend_leaderboard_and_trend_html(tmp_path: Path) -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "run_motion_bench_mod", repo_root / "scripts" / "run_motion_bench.py"
    )
    assert spec is not None and spec.loader is not None
    run_motion_bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_motion_bench)

    manifest = MotionBenchManifest.from_json(
        repo_root / "benchmarks" / "motion_bench" / "manifest_v1.json"
    )
    hist_dir = tmp_path / "history"
    hist_dir.mkdir()
    (hist_dir / "scorecard_prev.json").write_text(
        json.dumps({"git_sha": "abc1234", "aggregate_metrics": {"composite_score": 88.5}}),
        encoding="utf-8",
    )

    scorecards, comp = run_motion_bench.run_benchmark_suite(
        manifest,
        mode="fast",
        backends=["gvhmr", "prompthmr"],
        renderer="caelum",
        data_dir=None,
        hero_rigs_dir=None,
        baseline_path=None,
        history_dir=hist_dir,
        output_dir=tmp_path / "multi_out",
    )
    assert len(scorecards) == 2
    assert comp.passed is True
    html_out = render_motion_bench_html(
        scorecards[0],
        comparison=comp,
        history=[{"git_sha": "abc1234", "aggregate_metrics": {"composite_score": 88.5}}],
        extra_scorecards=scorecards[1:],
    )
    assert "Multi-Backend Algorithm Leaderboard" in html_out
    assert "prompthmr" in html_out
    assert "caelum" in html_out


def test_motion_bench_runner_tier_f_multi_person_and_open_emdb_gt(tmp_path: Path) -> None:
    import importlib.util

    import numpy as np
    from synapse.bench.motion_bench import MotionBenchClip
    from synapse.mocap.multi_person import synthesize_multi_person_scene_gt

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "run_motion_bench_mod2", repo_root / "scripts" / "run_motion_bench.py"
    )
    assert spec is not None and spec.loader is not None
    run_motion_bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_motion_bench)

    data_dir = tmp_path / "staged_data"
    # Stage Tier F multi-person summary JSON (previously crashed MocapKinematics.from_npz!)
    mp_scene = synthesize_multi_person_scene_gt("duo_boxing_sparring", frame_count=24, fps=30.0)
    mp_gt_dir = data_dir / "gt" / "F01_gt_multi_person"
    mp_scene.to_dir(mp_gt_dir)
    mp_replay_dir = data_dir / "replay" / "F01_replay_multi_person"
    mp_scene.to_dir(mp_replay_dir)

    # Stage an open-source EMDB-formatted .npz GT clip with moving OpenCV camera
    emdb_gt = data_dir / "gt" / "G01_emdb_walk.npz"
    emdb_gt.parent.mkdir(parents=True, exist_ok=True)
    t = 24
    cam_ext = np.broadcast_to(np.eye(4, dtype=np.float32), (t, 4, 4)).copy()
    cam_ext[:, 2, 3] = 4.0
    cam_int = np.array(
        [[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    trans = np.zeros((t, 3), dtype=np.float32)
    trans[:, 1] = 0.92
    trans[:, 2] = np.linspace(0.0, 1.2, t, dtype=np.float32)
    np.savez(
        emdb_gt,
        poses_root=np.zeros((t, 3), dtype=np.float32),
        poses_body=np.zeros((t, 69), dtype=np.float32),
        trans=trans,
        cam_extrinsics=cam_ext,
        cam_intrinsics=cam_int,
        good_frames_mask=np.ones(t, dtype=bool),
        fps=np.array(30.0, dtype=np.float32),
    )

    manifest = MotionBenchManifest(
        version="1.1.0",
        drive_root="gdrive:dervgen/data/benchmarks/motion_bench_v1",
        default_renderer="fulgur",
        clips=(
            MotionBenchClip(
                clip_id="F01",
                name="duo_boxing_sparring",
                tier="tier_f_multi_person",
                source_type="classic_mocap_gt",
                character_rig="Soldier.glb+Michelle.glb",
                camera_mode="static",
                frame_count=24,
                fps=30.0,
                gt_skeleton_relpath="gt/F01_gt_multi_person/multi_person_summary.json",
                replay_npz_relpath="replay/F01_replay_multi_person/multi_person_summary.json",
                person_count=2,
                has_3d_gt=True,
                suites=("cpu-replay", "gpu-weekly-all"),
            ),
            MotionBenchClip(
                clip_id="G01",
                name="emdb_outdoor_walk",
                tier="tier_g_open_real_gt",
                source_type="open_benchmark_gt",
                character_rig="smpl22",
                camera_mode="moving",
                frame_count=24,
                fps=30.0,
                gt_skeleton_relpath="gt/G01_emdb_walk.npz",
                gt_format="emdb",
                camera_convention="opencv_y_down",
                has_3d_gt=True,
                has_world_translation=True,
                suites=("cpu-replay", "gpu-weekly-all"),
                license="Non-Commercial Academic Research (ETH Zurich)",
            ),
        ),
    )

    scorecards, comp = run_motion_bench.run_benchmark_suite(
        manifest,
        mode="cpu-replay",
        backends=["gvhmr"],
        renderer="fulgur",
        data_dir=data_dir,
        hero_rigs_dir=None,
        baseline_path=None,
        history_dir=None,
        output_dir=tmp_path / "f_and_g_out",
    )
    assert len(scorecards) == 1
    sc = scorecards[0]
    assert len(sc.outcomes) == 2

    f01_out = sc.outcomes[0]
    assert f01_out.clip_id == "F01"
    assert f01_out.multi_person_report is not None
    assert f01_out.multi_person_report.matched_count == 2
    assert f01_out.multi_person_report.id_switch_count == 0
    assert (
        f01_out.report.reprojection_pck_05 is not None and f01_out.report.reprojection_pck_05 > 0.99
    )

    g01_out = sc.outcomes[1]
    assert g01_out.clip_id == "G01"
    assert g01_out.report.wa_mpjpe_mm is not None and g01_out.report.wa_mpjpe_mm < 5.0
    assert g01_out.report.local_joint_geodesic_err_deg is not None
    assert g01_out.report.root_rot_err_deg is not None
    assert (
        g01_out.report.reprojection_pck_05 is not None and g01_out.report.reprojection_pck_05 > 0.95
    )
    assert comp.passed is True


def test_motion_bench_runner_d02_dual_renderer_parity(tmp_path: Path) -> None:
    import importlib.util

    from synapse.bench.motion_bench import MotionBenchClip

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "run_motion_bench_mod3", repo_root / "scripts" / "run_motion_bench.py"
    )
    assert spec is not None and spec.loader is not None
    run_motion_bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_motion_bench)

    manifest = MotionBenchManifest(
        version="1.1.0",
        drive_root="gdrive:dervgen/data/benchmarks/motion_bench_v1",
        default_renderer="fulgur",
        clips=(
            MotionBenchClip(
                clip_id="D02",
                name="adv_dual_renderer_parity",
                tier="tier_d_adversarial",
                source_type="adversarial",
                character_rig="Soldier.glb",
                camera_mode="static",
                frame_count=20,
                fps=30.0,
                has_3d_gt=True,
                suites=("cpu-replay", "gpu-weekly-all"),
            ),
        ),
    )
    scorecards, comp = run_motion_bench.run_benchmark_suite(
        manifest,
        mode="cpu-replay",
        backends=["gvhmr"],
        renderer="both",
        data_dir=None,
        hero_rigs_dir=None,
        baseline_path=None,
        history_dir=None,
        output_dir=tmp_path / "d02_out",
    )
    assert comp.passed is True
    d02_out = scorecards[0].outcomes[0]
    assert d02_out.clip_id == "D02"
    assert d02_out.report.cross_renderer_iou is not None
    assert d02_out.report.cross_renderer_iou >= 0.95

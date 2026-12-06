"""Unit tests for scheduler-ready MotionBench-v1 Nightly GPU wrapper & baseline_v1 (PR 4)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from synapse.bench.motion_bench import TRACKED_MOTION_METRICS


def test_nightly_gpu_wrapper_dry_run_nightly_and_weekly_all() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "run_motion_bench_nightly_gpu.py"

    for suite, expected_mode, renderer in (
        ("nightly-4", "gpu-nightly", "fulgur"),
        ("weekly-all", "gpu-weekly-all", "caelum"),
        ("weekly-all", "gpu-weekly-all", "both"),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--suite",
                suite,
                "--renderer",
                renderer,
                "--backends",
                "gvhmr,prompthmr",
                "--dry-run",
                "--json",
            ],
            env={**os.environ, "PYTHONPATH": str(repo_root / "python")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["status"] == "dry_run_ok"
        assert payload["plan"]["suite"] == suite
        assert payload["plan"]["bench_mode"] == expected_mode
        assert payload["plan"]["renderer"] == renderer
        assert payload["plan"]["backends"] == ["gvhmr", "prompthmr"]
        assert "rm:/content/.rclone_drive.conf" in payload["guaranteed_cleanup"]
        assert any(s.startswith("stop:") for s in payload["guaranteed_cleanup"])


def test_nightly_gpu_wrapper_always_cleans_up_on_exec_failure(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "nightly_gpu_mod", repo_root / "scripts" / "run_motion_bench_nightly_gpu.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["nightly_gpu_mod"] = mod
    spec.loader.exec_module(mod)

    plan = mod.NightlyGpuPlan(
        session_name="mbench-test-stop",
        suite="weekly-all",
        bench_mode="gpu-weekly-all",
        gpu="T4",
        renderer="fulgur",
        backends=("gvhmr",),
        git_sha="f02cfbd",
        drive_dataset_root="gdrive:dervgen/data/benchmarks/motion_bench_v1",
        drive_archive_dir="gdrive:dervgen/work/nightly/motion_bench/test",
        max_wall_minutes=30,
        adc_credentials_path=str(tmp_path / "adc.json"),
        rclone_conf_path=str(tmp_path / "rclone.conf"),
    )
    calls: list[list[str]] = []

    def _fake_runner(cmd: list[str], _env: dict[str, str], _timeout: int) -> int:
        calls.append(cmd)
        if "exec" in cmd:
            return 40  # Simulate Nightly regression gate failure
        return 0

    res = mod.execute_colab_nightly(plan, repo_root, runner=_fake_runner)
    assert res["exit_code"] == 40
    assert res["status"] == "failed"
    assert res["cleanup_steps"] == [
        "rm:/content/.rclone_drive.conf",
        "stop:mbench-test-stop",
        "usage:verified",
    ]
    assert any("stop" in c and "mbench-test-stop" in c for c in calls)


def test_baseline_v1_json_matches_tracked_motion_metrics() -> None:
    baseline_path = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "motion_bench" / "baseline_v1.json"
    )
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert raw["default_renderer"] == "fulgur"
    assert raw["anchored_commit"] == "f02cfbd"
    agg = raw["aggregate_metrics"]
    assert agg["pa_mpjpe_mm"] <= 60.0
    assert agg["mpjpe_pelvis_rigid_mm"] <= 75.0
    assert agg["gait_ankle_z_corr"] >= 0.92
    assert agg["foot_sliding_cm"] <= 0.30
    assert all(k in TRACKED_MOTION_METRICS for k in agg)

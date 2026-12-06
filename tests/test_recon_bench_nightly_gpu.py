"""Unit tests for Colab GPU Nightly/Weekly wrapper & NEG-RB07 forced cleanup (PR-RB13)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from scripts.run_recon_bench_nightly_gpu import (
    build_recon_gpu_plan,
    build_remote_driver_script,
    execute_recon_gpu_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_build_recon_gpu_plan_nightly_and_weekly() -> None:
    p_night = build_recon_gpu_plan(REPO_ROOT, suite="nightly-6", renderer="fulgur")
    assert p_night.bench_mode == "gpu-nightly"
    assert p_night.models == ("triposg", "trellis2")
    assert p_night.recipes == ("raw_baseline", "post_meshopt_game")

    p_week = build_recon_gpu_plan(
        REPO_ROOT, suite="weekly-all", renderer="both", commercial_only=True
    )
    assert p_week.bench_mode == "gpu-weekly-all"
    assert len(p_week.recipes) == 6
    driver = build_remote_driver_script(p_week)
    assert "--commercial-only" in driver
    assert "os.remove(RCLONE_CONF)" in driver


def test_skip_if_unchanged_short_circuits_without_starting_colab() -> None:
    plan = build_recon_gpu_plan(REPO_ROOT, suite="nightly-6")
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{plan.git_sha}\n", stderr="")

    res = execute_recon_gpu_plan(plan, REPO_ROOT, skip_if_unchanged=True, runner=_fake_run)
    assert res["status"] == "skipped_unchanged"
    assert res["exit_code"] == 0
    assert len(calls) == 1 and calls[0][0] == "rclone"


def test_neg_rb07_finally_always_wipes_rclone_key_stops_colab_and_logs_usage() -> None:
    plan = build_recon_gpu_plan(REPO_ROOT, suite="nightly-6")
    calls: list[list[str]] = []

    def _fake_run_fail(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        # Simulate remote driver crash (exit 40)
        if "run_driver.py" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 40, stdout="", stderr="Gate failed")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    res = execute_recon_gpu_plan(plan, REPO_ROOT, runner=_fake_run_fail)
    assert res["exit_code"] == 40
    joined = [" ".join(c) for c in calls]
    assert any("rm -f /content/.rclone_drive.conf" in s for s in joined)
    assert any("colab --auth=adc stop -s " in s for s in joined)
    assert any("colab --auth=adc usage" in s for s in joined)

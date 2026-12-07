#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Stateless Colab GPU Nightly/Weekly wrapper for FaceTexBench-v1 (PR-FT14, NEG-FT07).

Guarantees:
- ``--skip-if-unchanged`` prevents idle GPU waste when git SHA matches Drive archive.
- Strict ``try ... finally`` cleanup removes temporary ``/content/.rclone_drive.conf``
  and calls ``colab --auth=adc stop`` + ``usage`` even on failure or timeout (NEG-FT07).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

SuiteChoice = Literal["nightly-4", "weekly-all"]
RunnerFn = Callable[[list[str]], subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class ColabFaceTexRunPlan:
    suite: SuiteChoice
    mode: str
    recipes: str
    max_wall_minutes: int
    session_name: str
    drive_archive_dir: str
    git_sha: str
    version: Literal["v1", "v2"] = "v1"
    render_videos: bool = False


def build_remote_driver_script(plan: ColabFaceTexRunPlan) -> str:
    """Construct the self-contained remote bash command with mandatory credential cleanup."""
    v2_flags = (
        f"--version {plan.version} "
        + (
            "--render-videos --enable-face-jev "
            if plan.version == "v2" and plan.render_videos
            else ""
        )
        if plan.version == "v2"
        else ""
    )
    return (
        "set -euo pipefail; "
        "trap 'rm -f /content/.rclone_drive.conf' EXIT; "
        "cd /content/synapse; "
        f"/content/venv312/bin/python scripts/run_face_tex_bench.py "
        f"{v2_flags}"
        f"--mode {plan.mode} --recipes {plan.recipes} "
        f"--output-dir /content/out_face_tex_{plan.suite} --export-traceboard --json"
    )


def execute_colab_face_tex_bench(
    plan: ColabFaceTexRunPlan,
    *,
    dry_run: bool = False,
    skip_if_unchanged: bool = False,
    last_archived_sha: str = "",
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Execute FaceTexBench-v1 on Colab GPU with strict NEG-FT07 finally stop & cleanup."""
    if skip_if_unchanged and last_archived_sha and last_archived_sha == plan.git_sha:
        return {
            "status": "skipped_unchanged",
            "exit_code": 0,
            "suite": plan.suite,
            "git_sha": plan.git_sha,
            "stopped_session": False,
        }

    remote_cmd = build_remote_driver_script(plan)
    if dry_run:
        return {
            "status": "dry_run",
            "exit_code": 0,
            "suite": plan.suite,
            "mode": plan.mode,
            "recipes": plan.recipes,
            "remote_cmd": remote_cmd,
            "stopped_session": False,
        }

    exec_fn: RunnerFn = runner or (
        lambda cmd: subprocess.run(cmd, check=False, capture_output=True, text=True)
    )
    run_rc = 0
    error_msg = ""
    cleaned_rclone = False
    stopped_session = False

    try:
        start_res = exec_fn(["colab", "--auth=adc", "start", "-s", plan.session_name])
        if start_res.returncode != 0:
            run_rc = 30
            error_msg = f"colab start failed: {start_res.stderr.strip()}"
        else:
            run_res = exec_fn(["colab", "--auth=adc", "exec", "-s", plan.session_name, remote_cmd])
            run_rc = int(run_res.returncode)
            if run_rc != 0:
                error_msg = run_res.stderr.strip() or f"remote bench exited with {run_rc}"
    finally:
        # NEG-FT07: ALWAYS wipe temporary rclone credentials & stop Colab runtime!
        exec_fn(
            [
                "colab",
                "--auth=adc",
                "exec",
                "-s",
                plan.session_name,
                "rm -f /content/.rclone_drive.conf",
            ]
        )
        cleaned_rclone = True
        exec_fn(["colab", "--auth=adc", "stop", "-s", plan.session_name])
        stopped_session = True
        exec_fn(["colab", "--auth=adc", "usage"])

    return {
        "status": "ok" if run_rc == 0 else "error",
        "exit_code": run_rc,
        "suite": plan.suite,
        "session_name": plan.session_name,
        "cleaned_rclone": cleaned_rclone,
        "stopped_session": stopped_session,
        "error": error_msg,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stateless Colab GPU wrapper for FaceTexBench-v1.")
    p.add_argument("--suite", choices=["nightly-4", "weekly-all"], default="nightly-4")
    p.add_argument("--session", default="synapse-face-tex-bench")
    p.add_argument("--max-wall-minutes", type=int, default=20)
    p.add_argument(
        "--drive-archive-dir", default="gdrive:dervgen/data/benchmarks/face_tex_bench_v1"
    )
    p.add_argument("--git-sha", default="HEAD")
    p.add_argument("--last-archived-sha", default="")
    p.add_argument("--version", choices=["v1", "v2"], default="v1")
    p.add_argument("--render-videos", action="store_true")
    p.add_argument("--skip-if-unchanged", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    suite: SuiteChoice = "nightly-4" if args.suite == "nightly-4" else "weekly-all"
    mode = "gpu-nightly" if suite == "nightly-4" else "gpu-weekly-all"
    recipes = (
        "cpu_classical,gpu_commercial"
        if suite == "nightly-4"
        else "cpu_classical,gpu_commercial,gpu_sota_research"
    )
    plan = ColabFaceTexRunPlan(
        suite=suite,
        mode=mode,
        recipes=recipes,
        max_wall_minutes=int(args.max_wall_minutes),
        session_name=str(args.session),
        drive_archive_dir=str(args.drive_archive_dir),
        git_sha=str(args.git_sha),
        version="v2" if args.version == "v2" else "v1",
        render_videos=bool(args.render_videos),
    )
    result = execute_colab_face_tex_bench(
        plan,
        dry_run=bool(args.dry_run),
        skip_if_unchanged=bool(args.skip_if_unchanged),
        last_archived_sha=str(args.last_archived_sha),
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"FaceTexBench Colab [{suite}]: status={result['status']} exit_code={result['exit_code']}"
        )
    return int(result["exit_code"])


if __name__ == "__main__":
    sys.exit(main())

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unified Colab GPU Nightly/Weekly benchmark driver (PR-M95-05 / GAP-EVAL-07 / NEG-FT07).

Consolidates the ReconBench, MotionBench, and FaceTexBench Colab GPU nightly workflows:
- Prebuilt payload upload + ``/content/venv312`` verification (ubuntu24 prebuilt SOP).
- Optional ``--skip-if-unchanged`` SHA deduplication.
- Automated Drive result archival via ``rclone copy`` to ``MyDrive/dervgen/``.
- Strict ``try ... finally`` cleanup wiping ``/content/.rclone_drive.conf``,
  running ``colab --auth=adc stop -s <session>`` and ``colab --auth=adc usage``.
"""

from __future__ import annotations

import subprocess
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from synapse.bench._colab_motion import (
    NightlyGpuPlan as MotionNightlyGpuPlan,
)
from synapse.bench._colab_motion import (
    execute_colab_nightly as execute_motion_colab_nightly,
)
from synapse.bench._colab_recon import (
    ReconGpuRunPlan as ReconNightlyGpuPlan,
)
from synapse.bench._colab_recon import (
    build_recon_gpu_plan as build_recon_nightly_plan,
)
from synapse.bench._colab_recon import (
    execute_recon_gpu_plan as execute_recon_nightly_plan,
)

SuiteChoice = Literal["nightly-4", "weekly-all"]
RunnerFn = Callable[[list[str]], subprocess.CompletedProcess[str]]

_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ColabFaceTexRunPlan:
    """Execution plan for FaceTexBench-v1/v2 on Colab GPU with upload, venv312, and archive."""

    suite: SuiteChoice
    mode: str
    recipes: str
    max_wall_minutes: int
    session_name: str
    drive_archive_dir: str
    git_sha: str
    version: Literal["v1", "v2"] = "v1"
    render_videos: bool = False
    bundle_tar_path: str = ""
    venv_python: str = "/content/venv312/bin/python"


def pack_colab_code_bundle(repo_root: Path, out_tar: Path) -> Path:
    """Pack ``python/``, ``scripts/``, and ``benchmarks/`` into a lightweight Colab upload tar."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in ("python", "scripts", "benchmarks"):
            target = repo_root / rel
            if target.exists():
                tf.add(target, arcname=rel)
    return out_tar


def build_face_tex_remote_driver_script(plan: ColabFaceTexRunPlan) -> str:
    """Build self-contained remote FaceTexBench driver with venv312 check, Drive archive, and trap cleanup."""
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
    out_dir = f"/content/out_face_tex_{plan.suite}"
    unpack_cmd = (
        "mkdir -p /content/synapse && "
        "if [ -f /content/synapse_payload.tar.gz ]; then tar -xzf /content/synapse_payload.tar.gz -C /content/synapse; fi; "
    )
    venv_check = (
        f"test -x {plan.venv_python} || "
        "(echo 'ERR_VENV312_MISSING: stage ubuntu24 prebuilt /content/venv312 first' >&2 && exit 30); "
    )
    archive_cmd = (
        f"if [ -f /content/.rclone_drive.conf ] && command -v rclone >/dev/null 2>&1; then "
        f"rclone --config /content/.rclone_drive.conf copy {out_dir} {plan.drive_archive_dir}/{plan.git_sha} || true; "
        "fi"
    )
    return (
        "set -euo pipefail; "
        "trap 'rm -f /content/.rclone_drive.conf' EXIT; "
        f"{unpack_cmd}"
        f"{venv_check}"
        "cd /content/synapse; "
        f"PYTHONPATH=python {plan.venv_python} scripts/run_face_tex_bench.py "
        f"{v2_flags}"
        f"--mode {plan.mode} --recipes {plan.recipes} "
        f"--output-dir {out_dir} --export-traceboard --json; "
        f"{archive_cmd}"
    )


def execute_colab_face_tex_bench(
    plan: ColabFaceTexRunPlan,
    *,
    dry_run: bool = False,
    skip_if_unchanged: bool = False,
    last_archived_sha: str = "",
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Execute FaceTexBench on Colab GPU with bundle upload, Drive archive, and strict NEG-FT07 finally stop."""
    if skip_if_unchanged and last_archived_sha and last_archived_sha == plan.git_sha:
        return {
            "status": "skipped_unchanged",
            "exit_code": 0,
            "suite": plan.suite,
            "git_sha": plan.git_sha,
            "stopped_session": False,
        }

    remote_cmd = build_face_tex_remote_driver_script(plan)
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
        lambda cmd: subprocess.run(cmd, check=False, capture_output=True, text=True)  # noqa: S603
    )
    run_rc = 0
    error_msg = ""
    uploaded_bundle = False
    cleaned_rclone = False
    stopped_session = False

    try:
        start_res = exec_fn(["colab", "--auth=adc", "start", "-s", plan.session_name])
        if start_res.returncode != 0:
            run_rc = 30
            error_msg = f"colab start failed: {start_res.stderr.strip()}"
        else:
            if plan.bundle_tar_path:
                up_res = exec_fn(
                    [
                        "colab",
                        "--auth=adc",
                        "upload",
                        "-s",
                        plan.session_name,
                        plan.bundle_tar_path,
                        "/content/synapse_payload.tar.gz",
                    ]
                )
                uploaded_bundle = up_res.returncode == 0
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
        stop_res = exec_fn(["colab", "--auth=adc", "stop", "-s", plan.session_name])
        stopped_session = stop_res.returncode == 0
        exec_fn(["colab", "--auth=adc", "usage"])

    return {
        "status": "ok" if run_rc == 0 else "failed",
        "exit_code": run_rc,
        "suite": plan.suite,
        "mode": plan.mode,
        "recipes": plan.recipes,
        "git_sha": plan.git_sha,
        "drive_archive_dir": plan.drive_archive_dir,
        "uploaded_bundle": uploaded_bundle,
        "cleaned_rclone": cleaned_rclone,
        "stopped_session": stopped_session,
        "error": error_msg,
    }


__all__ = [
    "ColabFaceTexRunPlan",
    "MotionNightlyGpuPlan",
    "ReconNightlyGpuPlan",
    "RunnerFn",
    "SuiteChoice",
    "build_face_tex_remote_driver_script",
    "build_recon_nightly_plan",
    "execute_colab_face_tex_bench",
    "execute_motion_colab_nightly",
    "execute_recon_nightly_plan",
    "pack_colab_code_bundle",
]

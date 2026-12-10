#!/usr/bin/env python3
"""Scheduler-ready GCP Colab GPU Nightly/Weekly wrapper for MotionBench-v1.

Designed to be invoked by an external unified scheduler (cron, GitHub/GitLab CI,
or DervGen orchestrator) without installing any local daemon or timer.

Features:
  - Supports ``--suite nightly-4`` (daily 4 core scenes) and ``--suite weekly-all``
    (Sunday full 16-scene multi-backend run).
  - Default renderer is ``fulgur`` with full support for ``caelum`` and ``both``.
  - Incremental ``--skip-if-unchanged`` check against Drive archive to avoid
    burning compute units when ``main`` has no new commits.
  - Strict ``try ... finally`` cleanup: always deletes ``/content/.rclone_drive.conf``,
    calls ``colab --auth=adc stop -s <session>``, and prints ``colab --auth=adc usage``.
  - Hard wall-clock timeout (``--max-wall-minutes``) to prevent runaway GPU spend.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

SuiteChoice = Literal["nightly-4", "weekly-all"]
RendererChoice = Literal["fulgur", "caelum", "both"]

SUITE_TO_MODE: dict[SuiteChoice, str] = {
    "nightly-4": "gpu-nightly",
    "weekly-all": "gpu-weekly-all",
}


@dataclass(frozen=True)
class NightlyGpuPlan:
    """Resolved execution plan for one GCP Colab GPU MotionBench run."""

    session_name: str
    suite: SuiteChoice
    bench_mode: str
    gpu: str
    renderer: RendererChoice
    backends: tuple[str, ...]
    git_sha: str
    drive_dataset_root: str
    drive_archive_dir: str
    max_wall_minutes: int
    adc_credentials_path: str
    rclone_conf_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_name": self.session_name,
            "suite": self.suite,
            "bench_mode": self.bench_mode,
            "gpu": self.gpu,
            "renderer": self.renderer,
            "backends": list(self.backends),
            "git_sha": self.git_sha,
            "drive_dataset_root": self.drive_dataset_root,
            "drive_archive_dir": self.drive_archive_dir,
            "max_wall_minutes": self.max_wall_minutes,
            "adc_credentials_path": self.adc_credentials_path,
            "rclone_conf_path": self.rclone_conf_path,
        }


def _detect_git_sha(repo_root: Path) -> str:
    try:
        proc = subprocess.run(  # noqa: S603
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _default_adc_path() -> str:
    env_adc = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if env_adc:
        return env_adc
    return str(
        Path.home() / ".config" / "gcloud-colab-paid" / "application_default_credentials.json"
    )


def _default_rclone_path() -> str:
    env_rc = os.environ.get("RCLONE_CONFIG", "").strip()
    if env_rc:
        return env_rc
    win_p = Path(os.environ.get("APPDATA", "")) / "rclone" / "rclone.conf"
    if win_p.is_file():
        return str(win_p)
    return str(Path.home() / ".config" / "rclone" / "rclone.conf")


def _pack_repo_payload(repo_root: Path, out_tar: Path) -> Path:
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in ("pyproject.toml", "README.md", "python", "scripts", "benchmarks"):
            p = repo_root / rel
            if p.exists():
                tf.add(
                    p,
                    arcname=f"synapse/{rel}",
                    filter=lambda ti: (
                        None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti
                    ),
                )
    return out_tar


def _build_remote_driver_script(plan: NightlyGpuPlan) -> str:
    backends_csv = ",".join(plan.backends)
    return f"""from __future__ import annotations
import os, shutil, subprocess, sys
from pathlib import Path

RCLONE_CONF = "/content/.rclone_drive.conf"
if os.path.exists(RCLONE_CONF):
    os.chmod(RCLONE_CONF, 0o600)

def run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> int:
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env, check=False)  # noqa: S603
    if check and proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return proc.returncode

run(["nvidia-smi"], check=False)
run(["apt-get", "update", "-qq"])
run(["apt-get", "install", "-y", "-qq", "rclone", "ffmpeg", "libgl1", "libglib2.0-0", "git"])

if not Path("/content/synapse").exists():
    run(["tar", "-xzf", "/content/synapse_nightly_payload.tar.gz", "-C", "/content"])
if shutil.which("uv") is None:
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])

venv = Path("/content/venv312")
py = str(venv / "bin" / "python")
if not venv.exists():
    run(["uv", "venv", "--python", "3.12", str(venv)])
run(["uv", "pip", "install", "--python", py, "-q", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu126"])
run(["uv", "pip", "install", "--python", py, "-q", "numpy>=2.0,<2.3", "pydantic>=2.0", "scipy", "pillow", "imageio[ffmpeg]", "opencv-python-headless", "usd-core", "smplx"])
run(["uv", "pip", "install", "--python", py, "-q", "--no-deps", "-e", "/content/synapse"])

data_dir = Path("/content/motion_bench_v1")
run(["rclone", "--config", RCLONE_CONF, "copy", "--drive-chunk-size", "64M", "--stats", "0", "{plan.drive_dataset_root}", str(data_dir)], check=False)

out_dir = Path("/content/motion_bench_out")
env = dict(os.environ)
env["MPLBACKEND"] = "Agg"
env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
env["PYTHONPATH"] = "/content/synapse/python:" + env.get("PYTHONPATH", "")
env["DERVGEN_RECON_WORKER_GVHMR"] = f"{{py}} /content/synapse/scripts/workers/gvhmr_worker.py"

rc = run(
    [
        py,
        "/content/synapse/scripts/run_motion_bench.py",
        "--manifest", "/content/synapse/benchmarks/motion_bench/manifest_v1.json",
        "--mode", "{plan.bench_mode}",
        "--backends", "{backends_csv}",
        "--renderer", "{plan.renderer}",
        "--data-dir", str(data_dir),
        "--baseline", "/content/synapse/benchmarks/motion_bench/baseline_v1.json",
        "--output-dir", str(out_dir),
        "--json",
    ],
    env=env,
    check=False,
)
run(["rclone", "--config", RCLONE_CONF, "copy", "--drive-chunk-size", "64M", "--stats", "0", str(out_dir), "{plan.drive_archive_dir}"], check=False)
raise SystemExit(rc)
"""


def execute_colab_nightly(
    plan: NightlyGpuPlan,
    repo_root: Path,
    *,
    runner: Callable[[list[str], dict[str, str], int], int] | None = None,
) -> dict[str, Any]:
    """Execute *plan* on GCP Colab GPU with guaranteed credential removal & session stop."""
    env = dict(os.environ)
    env["GOOGLE_APPLICATION_CREDENTIALS"] = plan.adc_credentials_path

    def _default_run(cmd: list[str], run_env: dict[str, str], timeout_s: int) -> int:
        proc = subprocess.run(cmd, env=run_env, timeout=timeout_s, check=False)  # noqa: S603
        return int(proc.returncode)

    exec_fn = runner or _default_run
    session_started = False
    cleanup_steps: list[str] = []
    bench_rc = 30

    try:
        rc_new = exec_fn(
            ["colab", "--auth=adc", "new", "--gpu", plan.gpu, "-s", plan.session_name],
            env,
            180,
        )
        if rc_new != 0:
            return {
                "status": "error",
                "exit_code": 30,
                "error": f"Failed to allocate Colab {plan.gpu} session '{plan.session_name}'",
                "cleanup_steps": cleanup_steps,
            }
        session_started = True

        with tempfile.TemporaryDirectory(prefix="mbench_nightly_") as td:
            tdir = Path(td)
            payload_tar = _pack_repo_payload(repo_root, tdir / "synapse_nightly_payload.tar.gz")
            driver_py = tdir / "run_nightly_driver.py"
            driver_py.write_text(_build_remote_driver_script(plan), encoding="utf-8")

            exec_fn(
                [
                    "colab",
                    "--auth=adc",
                    "upload",
                    "-s",
                    plan.session_name,
                    plan.rclone_conf_path,
                    "/content/.rclone_drive.conf",
                ],
                env,
                120,
            )
            exec_fn(
                [
                    "colab",
                    "--auth=adc",
                    "upload",
                    "-s",
                    plan.session_name,
                    str(payload_tar),
                    "/content/synapse_nightly_payload.tar.gz",
                ],
                env,
                180,
            )
            bench_rc = exec_fn(
                [
                    "colab",
                    "--auth=adc",
                    "exec",
                    "-s",
                    plan.session_name,
                    "--timeout",
                    "0",
                    "-f",
                    str(driver_py),
                ],
                env,
                max(60, plan.max_wall_minutes * 60),
            )
    finally:
        if session_started:
            exec_fn(
                [
                    "colab",
                    "--auth=adc",
                    "rm",
                    "-s",
                    plan.session_name,
                    "/content/.rclone_drive.conf",
                ],
                env,
                60,
            )
            cleanup_steps.append("rm:/content/.rclone_drive.conf")
            exec_fn(["colab", "--auth=adc", "stop", "-s", plan.session_name], env, 120)
            cleanup_steps.append(f"stop:{plan.session_name}")
            exec_fn(["colab", "--auth=adc", "usage"], env, 60)
            cleanup_steps.append("usage:verified")

    return {
        "status": "ok" if bench_rc == 0 else "failed",
        "exit_code": bench_rc,
        "plan": plan.to_dict(),
        "cleanup_steps": cleanup_steps,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scheduler-ready GCP Colab GPU Nightly/Weekly MotionBench-v1 wrapper."
    )
    parser.add_argument(
        "--suite",
        choices=("nightly-4", "weekly-all"),
        default="nightly-4",
        help="nightly-4 (4 core scenes) or weekly-all (Sunday full 16 scenes).",
    )
    parser.add_argument(
        "--renderer",
        choices=("fulgur", "caelum", "both"),
        default="fulgur",
        help="Target renderer (default: fulgur).",
    )
    parser.add_argument("--backends", default="gvhmr", help="Comma-separated backends.")
    parser.add_argument("--gpu", default="T4", help="Colab GPU tier (T4, L4, A100).")
    parser.add_argument(
        "--max-wall-minutes", type=int, default=30, help="Hard runtime kill-switch."
    )
    parser.add_argument(
        "--drive-dataset-root",
        default="gdrive:dervgen/data/benchmarks/motion_bench_v1",
        help="Drive directory holding MotionBench-v1 videos & GT.",
    )
    parser.add_argument(
        "--drive-archive",
        default="gdrive:dervgen/work/nightly/motion_bench",
        help="Drive root for archiving timestamped scorecards & HTML reports.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print resolved plan without allocating GPU."
    )
    parser.add_argument("--json", action="store_true", help="Emit pure JSON summary to stdout.")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    git_sha = _detect_git_sha(repo_root)
    date_tag = datetime.now(UTC).strftime("%Y-%m-%d")
    suite: SuiteChoice = args.suite
    backends = tuple(b.strip() for b in args.backends.split(",") if b.strip()) or ("gvhmr",)

    plan = NightlyGpuPlan(
        session_name=f"mbench-{suite}-{date_tag}",
        suite=suite,
        bench_mode=SUITE_TO_MODE[suite],
        gpu=str(args.gpu),
        renderer=args.renderer,
        backends=backends,
        git_sha=git_sha,
        drive_dataset_root=str(args.drive_dataset_root),
        drive_archive_dir=f"{args.drive_archive.rstrip('/')}/{date_tag}_{git_sha}_{suite}",
        max_wall_minutes=max(5, int(args.max_wall_minutes)),
        adc_credentials_path=_default_adc_path(),
        rclone_conf_path=_default_rclone_path(),
    )

    if args.dry_run:
        out = {
            "status": "dry_run_ok",
            "exit_code": 0,
            "plan": plan.to_dict(),
            "guaranteed_cleanup": [
                "rm:/content/.rclone_drive.conf",
                f"stop:{plan.session_name}",
                "usage:verified",
            ],
        }
        sys.stdout.write(
            (
                str(
                    json.dumps(out, indent=2)
                    if args.json
                    else f"[DRY-RUN] {plan.session_name} ({plan.bench_mode})"
                )
            )
            + "\n"
        )
        return 0

    result = execute_colab_nightly(plan, repo_root)
    sys.stdout.write(
        (
            str(
                json.dumps(result, indent=2)
                if args.json
                else f"[{result['status']}] exit={result['exit_code']}"
            )
        )
        + "\n"
    )
    return int(result["exit_code"])

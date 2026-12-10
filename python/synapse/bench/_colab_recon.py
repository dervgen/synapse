#!/usr/bin/env python3
"""Scheduler-ready GCP Colab GPU Nightly/Weekly wrapper for ReconBench-v1 (PR-RB13).

Mirrors ``scripts/run_motion_bench_nightly_gpu.py`` for 3D model reconstruction &
pre/post-processing ablation benchmarks (``SYN-RFC-0071``):

- Supports ``--suite nightly-6`` (daily 6 cross-tier assets × ``triposg,trellis2`` ×
  ``raw_baseline,post_meshopt_game``) and ``--suite weekly-all`` (Sunday full 24-asset
  multi-model × multi-recipe ablation matrix).
- Default renderer is ``fulgur`` with support for ``caelum`` and ``both``; default
  shading is neutral ``clay_matte`` whitebox.
- Incremental ``--skip-if-unchanged`` check against Drive archive to avoid burning GPU units.
- Strict ``try ... finally`` cleanup (``NEG-RB07``): always removes
  ``/content/.rclone_drive.conf``, calls ``colab --auth=adc stop -s <session>``,
  and logs ``colab --auth=adc usage``.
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

SuiteChoice = Literal["nightly-6", "weekly-all"]
RendererChoice = Literal["fulgur", "caelum", "both"]
ShadingChoice = Literal["clay_matte", "clay_normal", "textured_pbr"]

SUITE_TO_MODE: dict[SuiteChoice, str] = {
    "nightly-6": "gpu-nightly",
    "weekly-all": "gpu-weekly-all",
}

DEFAULT_MODELS_BY_SUITE: dict[SuiteChoice, tuple[str, ...]] = {
    "nightly-6": ("triposg", "trellis2"),
    "weekly-all": ("instantmesh", "triposg", "trellis", "trellis2", "hunyuan3d", "dust3r_sam2"),
}

DEFAULT_RECIPES_BY_SUITE: dict[SuiteChoice, tuple[str, ...]] = {
    "nightly-6": ("raw_baseline", "post_meshopt_game"),
    "weekly-all": (
        "raw_baseline",
        "pre_classical",
        "post_meshopt_game",
        "post_meshopt_quad",
        "full_classical",
        "full_hybrid_jev",
    ),
}


@dataclass(frozen=True)
class ReconGpuRunPlan:
    """Resolved stateless execution plan for one GCP Colab GPU ReconBench-v1 run."""

    session_name: str
    suite: SuiteChoice
    bench_mode: str
    gpu: str
    renderer: RendererChoice
    shading_mode: ShadingChoice
    models: tuple[str, ...]
    recipes: tuple[str, ...]
    commercial_only: bool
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
            "shading_mode": self.shading_mode,
            "models": list(self.models),
            "recipes": list(self.recipes),
            "commercial_only": self.commercial_only,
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


def build_recon_gpu_plan(
    repo_root: Path,
    *,
    suite: SuiteChoice = "nightly-6",
    gpu: str = "L4",
    renderer: RendererChoice = "fulgur",
    shading_mode: ShadingChoice = "clay_matte",
    models: tuple[str, ...] | None = None,
    recipes: tuple[str, ...] | None = None,
    commercial_only: bool = False,
    drive_dataset_root: str = "gdrive:dervgen/data/benchmarks/recon_bench_v1",
    drive_archive_dir: str = "gdrive:dervgen/work/recon_bench_runs",
    max_wall_minutes: int | None = None,
    adc_path: str | None = None,
    rclone_path: str | None = None,
) -> ReconGpuRunPlan:
    """Resolve a deterministic :class:`ReconGpuRunPlan`."""
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    git_sha = _detect_git_sha(repo_root)
    resolved_models = models or DEFAULT_MODELS_BY_SUITE[suite]
    resolved_recipes = recipes or DEFAULT_RECIPES_BY_SUITE[suite]
    wall = (
        max_wall_minutes if max_wall_minutes is not None else (25 if suite == "nightly-6" else 110)
    )
    return ReconGpuRunPlan(
        session_name=f"reconbench-{suite}-{ts}",
        suite=suite,
        bench_mode=SUITE_TO_MODE[suite],
        gpu=gpu,
        renderer=renderer,
        shading_mode=shading_mode,
        models=resolved_models,
        recipes=resolved_recipes,
        commercial_only=commercial_only,
        git_sha=git_sha,
        drive_dataset_root=drive_dataset_root,
        drive_archive_dir=drive_archive_dir,
        max_wall_minutes=wall,
        adc_credentials_path=adc_path or _default_adc_path(),
        rclone_conf_path=rclone_path or _default_rclone_path(),
    )


def pack_repo_payload(repo_root: Path, out_tar: Path) -> Path:
    """Pack lightweight synapse source + benchmarks manifests for Colab upload."""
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


def build_remote_driver_script(plan: ReconGpuRunPlan) -> str:
    """Generate remote Colab driver executing model-batched ReconBench-v1 with rclone cleanup."""
    models_csv = ",".join(plan.models)
    recipes_csv = ",".join(plan.recipes)
    comm_flag = "'--commercial-only', " if plan.commercial_only else ""
    return f"""from __future__ import annotations
import os, shutil, subprocess, sys
from pathlib import Path

RCLONE_CONF = "/content/.rclone_drive.conf"
if os.path.exists(RCLONE_CONF):
    os.chmod(RCLONE_CONF, 0o600)

def run(cmd: list[str], *, check: bool = True) -> int:
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)  # noqa: S603
    if check and proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return proc.returncode

try:
    run(["nvidia-smi"], check=False)
    if not Path("/content/synapse").exists():
        run(["tar", "-xzf", "/content/synapse_recon_payload.tar.gz", "-C", "/content"])
    venv = Path("/content/venv312")
    py = str(venv / "bin" / "python")
    if not venv.exists():
        run(["uv", "venv", "--python", "3.12", str(venv)])
    run(["uv", "pip", "install", "--python", py, "-q", "--no-deps", "-e", "/content/synapse"])

    data_dir = Path("/content/recon_bench_v1")
    run(["rclone", "--config", RCLONE_CONF, "copy", "--drive-chunk-size", "64M", "--stats", "0",
         "{plan.drive_dataset_root}", str(data_dir)], check=False)

    out_dir = Path("/content/recon_bench_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Model-batched execution to maximize VRAMBudgetManager warm-slot hit rate
    env = dict(os.environ, PYTHONPATH="/content/synapse/python")
    cmd = [
        py, "/content/synapse/scripts/run_recon_bench.py",
        "--mode", "{plan.bench_mode}",
        "--renderer", "{plan.renderer}",
        "--shading-mode", "{plan.shading_mode}",
        "--models", "{models_csv}",
        "--recipes", "{recipes_csv}",
        {comm_flag}"--data-dir", str(data_dir),
        "--serving-url", "http://127.0.0.1:8080",
        "--output-dir", str(out_dir),
        "--export-traceboard",
        "--json",
    ]
    rc = subprocess.run(cmd, env=env, check=False).returncode  # noqa: S603
    run(["rclone", "--config", RCLONE_CONF, "copy", "--stats", "0",
         str(out_dir), "{plan.drive_archive_dir}/{plan.session_name}_{plan.git_sha}"], check=False)
    if rc != 0:
        raise SystemExit(rc)
finally:
    if os.path.exists(RCLONE_CONF):
        os.remove(RCLONE_CONF)
"""


def check_remote_sha_unchanged(
    plan: ReconGpuRunPlan,
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> bool:
    """Check if ``latest_git_sha.txt`` on Drive already matches ``plan.git_sha``."""
    proc = runner(
        [
            "rclone",
            "--config",
            plan.rclone_conf_path,
            "cat",
            f"{plan.drive_archive_dir.rstrip('/')}/latest_{plan.suite}_sha.txt",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    return proc.stdout.strip() == plan.git_sha


def execute_recon_gpu_plan(
    plan: ReconGpuRunPlan,
    repo_root: Path,
    *,
    skip_if_unchanged: bool = False,
    dry_run: bool = False,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Execute *plan* on Colab GPU with strict ``try ... finally`` cleanup (``NEG-RB07``)."""
    if skip_if_unchanged and check_remote_sha_unchanged(plan, runner):
        return {
            "status": "skipped_unchanged",
            "exit_code": 0,
            "git_sha": plan.git_sha,
            "plan": plan.to_dict(),
        }

    if dry_run:
        return {
            "status": "dry_run",
            "exit_code": 0,
            "plan": plan.to_dict(),
            "remote_driver_preview_lines": len(build_remote_driver_script(plan).splitlines()),
        }

    env = dict(os.environ, GOOGLE_APPLICATION_CREDENTIALS=plan.adc_credentials_path)
    started = False
    remote_rc = 0
    error_msg = ""

    try:
        start_proc = runner(
            ["colab", "--auth=adc", "start", "-s", plan.session_name, "--gpu", plan.gpu],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if start_proc.returncode != 0:
            return {
                "status": "error",
                "exit_code": 30,
                "error": f"Failed to allocate Colab GPU ({plan.gpu}): {start_proc.stderr.strip()}",
                "plan": plan.to_dict(),
            }
        started = True

        with tempfile.TemporaryDirectory(prefix="recon_gpu_") as td:
            tdir = Path(td)
            payload_tar = pack_repo_payload(repo_root, tdir / "synapse_recon_payload.tar.gz")
            driver_py = tdir / "run_driver.py"
            driver_py.write_text(build_remote_driver_script(plan), encoding="utf-8")

            for local_p, remote_p in (
                (payload_tar, "/content/synapse_recon_payload.tar.gz"),
                (driver_py, "/content/run_driver.py"),
                (Path(plan.rclone_conf_path), "/content/.rclone_drive.conf"),
            ):
                if local_p.is_file():
                    runner(
                        [
                            "colab",
                            "--auth=adc",
                            "upload",
                            "-s",
                            plan.session_name,
                            str(local_p),
                            remote_p,
                        ],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )

        exec_proc = runner(
            [
                "colab",
                "--auth=adc",
                "run",
                "-s",
                plan.session_name,
                "python3 /content/run_driver.py",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=plan.max_wall_minutes * 60,
            check=False,
        )
        remote_rc = int(exec_proc.returncode)
        if remote_rc != 0:
            error_msg = exec_proc.stderr.strip() or f"Remote driver exited with code {remote_rc}"
    except Exception as exc:
        remote_rc = 30
        error_msg = str(exc)
    finally:
        # NEG-RB07: ALWAYS wipe ephemeral rclone key, stop Colab session, and log usage
        if started:
            runner(
                [
                    "colab",
                    "--auth=adc",
                    "run",
                    "-s",
                    plan.session_name,
                    "rm -f /content/.rclone_drive.conf",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            runner(
                ["colab", "--auth=adc", "stop", "-s", plan.session_name],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            runner(
                ["colab", "--auth=adc", "usage"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

    return {
        "status": "ok" if remote_rc == 0 else "error",
        "exit_code": remote_rc,
        "error": error_msg,
        "plan": plan.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stateless GCP Colab GPU Nightly/Weekly scheduler wrapper for ReconBench-v1."
    )
    parser.add_argument("--suite", choices=("nightly-6", "weekly-all"), default="nightly-6")
    parser.add_argument("--gpu", type=str, default="L4")
    parser.add_argument("--renderer", choices=("fulgur", "caelum", "both"), default="fulgur")
    parser.add_argument(
        "--shading-mode",
        choices=("clay_matte", "clay_normal", "textured_pbr"),
        default="clay_matte",
    )
    parser.add_argument("--models", type=str, default="")
    parser.add_argument("--recipes", type=str, default="")
    parser.add_argument("--commercial-only", action="store_true")
    parser.add_argument("--max-wall-minutes", type=int, default=None)
    parser.add_argument("--skip-if-unchanged", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    models = tuple(x.strip() for x in args.models.split(",") if x.strip()) or None
    recipes = tuple(x.strip() for x in args.recipes.split(",") if x.strip()) or None
    plan = build_recon_gpu_plan(
        repo_root,
        suite=args.suite,
        gpu=args.gpu,
        renderer=args.renderer,
        shading_mode=args.shading_mode,
        models=models,
        recipes=recipes,
        commercial_only=args.commercial_only,
        max_wall_minutes=args.max_wall_minutes,
    )
    result = execute_recon_gpu_plan(
        plan,
        repo_root,
        skip_if_unchanged=args.skip_if_unchanged,
        dry_run=args.dry_run,
    )
    if args.json:
        sys.stdout.write((str(json.dumps(result, indent=2))) + "\n")
    else:
        sys.stdout.write(
            (f"ReconBench GPU [{plan.suite}] status={result['status']} exit={result['exit_code']}")
            + "\n"
        )
    return int(result["exit_code"])

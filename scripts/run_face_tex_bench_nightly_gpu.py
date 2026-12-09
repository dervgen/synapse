#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Thin Colab GPU Nightly/Weekly wrapper for FaceTexBench delegating to ``synapse.bench.colab_nightly`` (PR-M95-05)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from synapse.bench.colab_nightly import (
    ColabFaceTexRunPlan,
    RunnerFn,
    SuiteChoice,
    execute_colab_face_tex_bench,
)
from synapse.bench.colab_nightly import (
    build_face_tex_remote_driver_script as build_remote_driver_script,
)

__all__ = [
    "ColabFaceTexRunPlan",
    "RunnerFn",
    "SuiteChoice",
    "build_remote_driver_script",
    "execute_colab_face_tex_bench",
    "main",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run FaceTexBench-v1/v2 on Google Colab GPU with NEG-FT07 finally stop & cleanup.",
    )
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--suite", choices=["nightly-4", "weekly-all"], default="nightly-4")
    parser.add_argument("--mode", default="gpu-nightly")
    parser.add_argument("--recipes", default="cpu_classical,gpu_commercial")
    parser.add_argument("--render-videos", action="store_true")
    parser.add_argument("--max-wall-minutes", type=int, default=20)
    parser.add_argument("--session-name", default="synapse-face-tex-bench")
    parser.add_argument(
        "--drive-archive-dir",
        default="gdrive:dervgen/data/benchmarks/face_tex_bench_v1",
    )
    parser.add_argument("--bundle-tar", default="")
    parser.add_argument("--git-sha", default="unknown")
    parser.add_argument("--last-archived-sha", default="")
    parser.add_argument("--skip-if-unchanged", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    plan = ColabFaceTexRunPlan(
        suite=args.suite,
        mode=args.mode,
        recipes=args.recipes,
        max_wall_minutes=args.max_wall_minutes,
        session_name=args.session_name,
        drive_archive_dir=args.drive_archive_dir,
        git_sha=args.git_sha,
        version=args.version,
        render_videos=bool(args.render_videos),
        bundle_tar_path=str(args.bundle_tar),
    )
    res = execute_colab_face_tex_bench(
        plan,
        dry_run=args.dry_run,
        skip_if_unchanged=args.skip_if_unchanged,
        last_archived_sha=args.last_archived_sha,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"[FaceTexBench Colab] status={res['status']} exit_code={res['exit_code']} "
            f"stopped={res.get('stopped_session', False)}"
        )
    return int(res["exit_code"])


if __name__ == "__main__":
    sys.exit(main())

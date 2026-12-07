# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Phase E4 end-to-end CLI tests for FaceTexBench-v2 runner & Colab GPU wrapper."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_run_face_tex_bench_v2_cli_fast_ablation_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify FaceTexBench-v2 CLI executes 3D roundtrip R0 vs R5, FaceJevCritic, NEG-FT09 & HTML v2."""
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    runner: Any = importlib.import_module("run_face_tex_bench")

    out_dir = tmp_path / "ftb_v2_fast"
    rc = runner.main(
        [
            "--version",
            "v2",
            "--mode",
            "fast",
            "--tiers",
            "tier_f1_procedural_gt",
            "--resolution",
            "64",
            "--render-size",
            "96",
            "--stage-recipes",
            "R0_raw_uv_bake,R5_cross_topo_glb",
            "--baseline",
            str(_REPO_ROOT / "benchmarks" / "face_tex_bench" / "baseline_v2.json"),
            "--render-videos",
            "--output-dir",
            str(out_dir),
            "--json",
        ]
    )
    out_txt = capsys.readouterr().out
    payload = json.loads(out_txt)
    assert rc == 0, f"FaceTexBench-v2 fast gate failed: {payload}"
    assert payload["version"] == "v2"
    assert payload["asset_count"] == 4
    assert payload["fairness_neg_ft09"]["fairness_passed"] is True
    assert payload["face_jev_count"] == 4
    assert (out_dir / "report.html").is_file()
    assert (out_dir / "ablation_deltas.json").is_file()
    assert (out_dir / "face_jev_audit.json").is_file()
    assert (out_dir / "fairness_neg_ft09.json").is_file()

    # Verify real R5 vs R0 causal improvement in ablation_deltas.json
    deltas = payload["ablation_matrix"]["lanes"]["cpu_classical"]["R5_cross_topo_glb"][
        "delta_vs_anchor"
    ]
    assert deltas["light_flip_albedo_delta_e00"] < -5.0
    assert deltas["sss_rim_backlight_ssim"] > 0.15


def test_colab_wrapper_v2_dry_run_flags(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify Colab GPU wrapper constructs v2 command with --render-videos and NEG-FT07 trap."""
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    colab_mod: Any = importlib.import_module("run_face_tex_bench_nightly_gpu")

    rc = colab_mod.main(
        ["--version", "v2", "--suite", "weekly-all", "--render-videos", "--dry-run", "--json"]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert "--version v2" in data["remote_cmd"]
    assert "--render-videos" in data["remote_cmd"]
    assert "rm -f /content/.rclone_drive.conf" in data["remote_cmd"]

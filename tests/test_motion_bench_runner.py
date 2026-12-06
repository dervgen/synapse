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

# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Benchmark gate tests for MuscleReconBench-v1 (SYN-RFC-0081 PR-MR05)."""

from __future__ import annotations

from pathlib import Path

from synapse.bench.muscle_recon_bench import run_muscle_recon_bench


def test_muscle_recon_bench_8_scenarios_fast_gate_and_zero_cdn_html(tmp_path: Path) -> None:
    manifest = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "muscle_recon_bench"
        / "manifest.json"
    )
    report = run_muscle_recon_bench(
        manifest_path=manifest, output_dir=tmp_path / "mr_bench", mode="fast"
    )

    assert report.scenario_count == 8
    assert report.passed_count == 8
    assert report.passed is True
    assert report.fitzpatrick_f1_spread <= 0.08
    assert report.elapsed_seconds < 25.0

    html_path = Path(report.html_report_path)
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert Path(report.summary_json_path).is_file()

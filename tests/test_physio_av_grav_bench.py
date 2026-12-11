# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Benchmark gate tests for PhysioAV-GravBench-v1 (SYN-RFC-0083)."""

from __future__ import annotations

from pathlib import Path

from synapse.bench.physio_av_grav_bench import run_physio_av_grav_bench

_MANIFEST = (
    Path(__file__).resolve().parent.parent / "benchmarks" / "physio_av_grav_bench" / "manifest.json"
)


def test_physio_av_grav_bench_v1_fast_all_12_cases_pass(tmp_path: Path) -> None:
    """PhysioAV-GravBench-v1 fast suite passes all 12 cases and writes zero-CDN HTML report."""
    report = run_physio_av_grav_bench(
        manifest_path=_MANIFEST,
        output_dir=tmp_path / "physio_av_bench",
        mode="fast",
    )
    assert report.passed is True
    assert report.case_count == 12
    assert report.passed_count == 12
    assert report.commercial_firewall_verified is True
    assert Path(report.summary_json_path).is_file()
    html_p = Path(report.html_report_path)
    assert html_p.is_file()
    html = html_p.read_text(encoding="utf-8")
    assert "PhysioAV-GravBench-v1" in html
    assert "https://cdn." not in html

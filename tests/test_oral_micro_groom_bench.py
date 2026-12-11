# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Benchmark gate tests for OralMicroGroomBench-v1 (SYN-RFC-0082 PR-OG06)."""

from __future__ import annotations

from pathlib import Path

from synapse.bench.oral_micro_groom_bench import run_oral_micro_groom_bench


def test_oral_micro_groom_bench_12_cases_fast_gate_and_zero_cdn_html(tmp_path: Path) -> None:
    manifest = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "oral_micro_groom_bench"
        / "manifest.json"
    )
    report = run_oral_micro_groom_bench(
        manifest_path=manifest, output_dir=tmp_path / "og_bench", mode="fast"
    )

    assert report.case_count == 12
    assert report.passed_count == 12
    assert report.passed is True
    assert report.modesty_guard_blocked_probe is True
    assert report.fitzpatrick_spread <= 0.08
    assert report.elapsed_seconds < 30.0

    html_path = Path(report.html_report_path)
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert Path(report.summary_json_path).is_file()

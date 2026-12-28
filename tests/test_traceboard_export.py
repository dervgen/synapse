"""Tests for synapse.bench.traceboard_export — dual-track Traceboard export."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# Lightweight stand-in for ScenarioRunReport (avoid heavy imports)
# ---------------------------------------------------------------------------
@dataclass
class _FakeGateVerdict:
    passed: bool = True
    profile: str = "default"
    violations: list[Any] = field(default_factory=list)


@dataclass
class _FakeReport:
    scenario_name: str
    adapter_id: str
    metrics: dict[str, float] = field(default_factory=dict)
    gate_verdict: Any | None = None
    timings: dict[str, float] = field(default_factory=dict)
    num_frames: int = 17
    resolution: tuple[int, int] = (256, 256)
    seed: int = 42
    error: str | None = None


def _make_reports() -> list[_FakeReport]:
    """Create sample reports for testing."""
    return [
        _FakeReport(
            scenario_name="turntable_hero",
            adapter_id="mock",
            metrics={
                "psnr_db": 32.5,
                "ssim": 0.92,
                "flicker_score": 0.05,
                "silhouette_iou": 0.88,
                "depth_rmse_m": 0.12,
                "style_color_de": 3.2,
            },
            timings={"total_ms": 150.0, "inference_ms": 120.0},
            num_frames=17,
            gate_verdict=_FakeGateVerdict(passed=True),
        ),
        _FakeReport(
            scenario_name="dolly_zoom",
            adapter_id="mock",
            metrics={
                "psnr_db": 28.0,
                "ssim": 0.85,
                "temporal_warp_error": 0.08,
                "chamfer_mm": 5.5,
            },
            timings={"total_ms": 200.0},
            num_frames=33,
            error="GPU OOM at frame 30",
            gate_verdict=_FakeGateVerdict(passed=False),
        ),
        _FakeReport(
            scenario_name="static_closeup",
            adapter_id="wan21",
            metrics={"psnr_db": 35.0, "ssim": 0.95},
            timings={"total_ms": 80.0},
            num_frames=17,
        ),
    ]


# ---------------------------------------------------------------------------
# Test: export with real aether-traceboard (if installed)
# ---------------------------------------------------------------------------
@pytest.mark.external_data
class TestExportWithRealTraceboard:
    """Test export_reports_to_traceboard with real aether-traceboard SDK."""

    def test_export_creates_tbevt_files(self) -> None:
        """Export should create .tbevt files with per-scenario stages and unified tags."""
        try:
            import aether.traceboard  # noqa: F401
        except ImportError:
            pytest.skip("aether-traceboard not installed")

        from synapse.bench.traceboard_export import export_reports_to_traceboard

        reports = _make_reports()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = export_reports_to_traceboard(
                reports,
                log_dir=tmpdir,
                run_name="test-export",
            )
            assert result is True
            tbevt_files = list(Path(tmpdir).glob("*.tbevt"))
            assert len(tbevt_files) >= 1

            from aether.traceboard import EventType
            from aether.traceboard.reader import read_events

            records = read_events(tbevt_files[0])
            assert records[0].event_type == EventType.RUN_START
            assert records[-1].event_type == EventType.RUN_END
            stage_begins = [r for r in records if r.event_type == EventType.STAGE_BEGIN]
            assert len(stage_begins) == len(reports)
            scalar_tags = {r.tag for r in records if r.event_type == EventType.SCALAR}
            assert "bench/scenario/turntable_hero/metrics/psnr_db" in scalar_tags
            assert "bench/summary/pass_rate" in scalar_tags
            assert "bench/pillar/temporal" in scalar_tags

    def test_injected_probe_reused_without_closing(self, tmp_path: Path) -> None:
        """Caller-owned probe should receive export events without being closed."""
        try:
            import aether.traceboard  # noqa: F401
        except ImportError:
            pytest.skip("aether-traceboard not installed")

        from aether.traceboard import FileCollector, Probe
        from synapse.bench.traceboard_export import export_reports_to_traceboard

        probe = Probe()
        probe.add_collector(FileCollector(tmp_path))
        probe.begin_run("shared_export_run")
        ok = export_reports_to_traceboard(
            _make_reports(),
            log_dir=tmp_path,
            probe=probe,
        )
        assert ok is True
        assert probe.active is True  # Not closed by export_reports_to_traceboard
        probe.end_run("finished")

    def test_real_probe_report_and_compare_end_to_end(self, tmp_path: Path) -> None:
        """HTML report artifact and 4-track compare table work with real Probe."""
        try:
            import aether.traceboard  # noqa: F401
        except ImportError:
            pytest.skip("aether-traceboard not installed")

        import synapse.observability as obs
        from aether.traceboard import EventType
        from aether.traceboard.reader import read_events
        from synapse.bench.compare import compare_runs
        from synapse.bench.report import generate_html_report

        obs._probe = None
        obs._initialized = False
        tb_dir = tmp_path / "tblog"
        run_a = tmp_path / "run_a.json"
        run_b = tmp_path / "run_b.json"
        run_a.write_text('{"adapter_id": "a", "metrics": {"chamfer_mm": 4.0, "psnr_db": 32.0}}')
        run_b.write_text('{"adapter_id": "b", "metrics": {"chamfer_mm": 6.0, "psnr_db": 29.0}}')

        probe = obs.init_traceboard(tb_dir, "bench_artifact_table_e2e")
        assert probe is not None
        try:
            generate_html_report(_make_reports(), tmp_path / "report.html")
            compare_runs([run_a, run_b])
        finally:
            obs.shutdown_traceboard()

        records = read_events(next(tb_dir.glob("*.tbevt")))
        event_types = {r.event_type for r in records}
        assert EventType.RUN_START in event_types
        assert EventType.ARTIFACT in event_types
        assert EventType.TABLE in event_types
        assert EventType.RUN_END in event_types

    def test_export_contains_scenario_events(self) -> None:
        """Exported .tbevt should contain scenario metric events."""
        try:
            import aether.traceboard  # noqa: F401
        except ImportError:
            pytest.skip("aether-traceboard not installed")

        from synapse.bench.traceboard_export import export_reports_to_traceboard

        reports = _make_reports()
        with tempfile.TemporaryDirectory() as tmpdir:
            export_reports_to_traceboard(
                reports,
                log_dir=tmpdir,
                run_name="test-events",
            )
            # Read back the .tbevt file and check for expected tags
            tbevt_files = list(Path(tmpdir).glob("*.tbevt"))
            assert tbevt_files
            content = tbevt_files[0].read_bytes()
            # .tbevt is binary — check that scenario names appear as tags
            assert b"turntable_hero" in content
            assert b"dolly_zoom" in content
            assert b"static_closeup" in content

    def test_export_records_pillar_scores(self) -> None:
        """Export should include 4-pillar aggregate scores."""
        try:
            import aether.traceboard  # noqa: F401
        except ImportError:
            pytest.skip("aether-traceboard not installed")

        from synapse.bench.traceboard_export import export_reports_to_traceboard

        reports = _make_reports()
        with tempfile.TemporaryDirectory() as tmpdir:
            export_reports_to_traceboard(
                reports,
                log_dir=tmpdir,
                run_name="test-pillars",
            )
            tbevt_files = list(Path(tmpdir).glob("*.tbevt"))
            assert tbevt_files
            content = tbevt_files[0].read_bytes()
            assert b"bench/pillar/temporal" in content
            assert b"bench/pillar/roundtrip" in content


# ---------------------------------------------------------------------------
# Test: export gracefully degrades without aether-traceboard
# ---------------------------------------------------------------------------
class TestExportWithoutTraceboard:
    """Test graceful degradation when aether-traceboard is not available."""

    def test_returns_false_when_not_installed(self) -> None:
        """Should return False and not raise when aether-traceboard is missing."""
        import synapse.bench.traceboard_export as mod

        with patch.dict("sys.modules", {"aether.traceboard": None}):
            # Blocking aether.traceboard must cleanly degrade and return False
            result = mod.export_reports_to_traceboard(
                _make_reports(),
                log_dir="/tmp/nonexistent",
                run_name="test-noop",
            )
            assert result is False


# ---------------------------------------------------------------------------
# Test: pillar score computation
# ---------------------------------------------------------------------------
class TestPillarScores:
    """Test compute_pillar_scores (SSOT in synapse.bench.report)."""

    def test_pillar_temporal(self) -> None:
        """Temporal pillar should derive from flicker_score."""
        from synapse.bench.report import compute_pillar_scores

        reports = [
            _FakeReport(
                scenario_name="t1",
                adapter_id="mock",
                metrics={"flicker_score": 0.1},
            ),
        ]
        scores = compute_pillar_scores(reports)
        assert "temporal" in scores
        assert abs(scores["temporal"] - 0.9) < 1e-6

    def test_pillar_fgpp_fidelity(self) -> None:
        """FGPP fidelity should derive from silhouette_iou and depth_rmse_m."""
        from synapse.bench.report import compute_pillar_scores

        reports = [
            _FakeReport(
                scenario_name="f1",
                adapter_id="mock",
                metrics={"silhouette_iou": 0.9, "depth_rmse_m": 0.2},
            ),
        ]
        scores = compute_pillar_scores(reports)
        expected = (0.9 + 0.8) / 2.0  # iou=0.9, depth=1-0.2=0.8
        assert abs(scores["fgpp_fidelity"] - expected) < 1e-6

    def test_pillar_roundtrip(self) -> None:
        """Roundtrip pillar should derive from psnr_db and ssim."""
        from synapse.bench.report import compute_pillar_scores

        reports = [
            _FakeReport(
                scenario_name="r1",
                adapter_id="mock",
                metrics={"psnr_db": 20.0, "ssim": 0.8},
            ),
        ]
        scores = compute_pillar_scores(reports)
        expected = (20.0 / 40.0 + 0.8) / 2.0  # psnr=0.5, ssim=0.8
        assert abs(scores["roundtrip"] - expected) < 1e-6

    def test_pillar_style(self) -> None:
        """Style pillar should derive from style_color_de."""
        from synapse.bench.report import compute_pillar_scores

        reports = [
            _FakeReport(
                scenario_name="s1",
                adapter_id="mock",
                metrics={"style_color_de": 10.0},
            ),
        ]
        scores = compute_pillar_scores(reports)
        expected = 1.0 - 10.0 / 20.0  # = 0.5
        assert abs(scores["style"] - expected) < 1e-6

    def test_empty_reports_all_zero(self) -> None:
        """Empty reports should produce all-zero pillar scores."""
        from synapse.bench.report import compute_pillar_scores

        scores = compute_pillar_scores([])
        assert all(v == 0.0 for v in scores.values())
        assert len(scores) == 4

    def test_nan_metrics_excluded(self) -> None:
        """NaN metrics should be excluded from pillar computation."""
        from synapse.bench.report import compute_pillar_scores

        reports = [
            _FakeReport(
                scenario_name="nan",
                adapter_id="mock",
                metrics={
                    "normal_angular_error_deg": float("nan"),
                    "chamfer_mm": float("nan"),
                    "psnr_db": 30.0,
                },
            ),
        ]
        scores = compute_pillar_scores(reports)
        assert scores["fgpp_fidelity"] == 0.0  # nan excluded → no data
        assert scores["roundtrip"] > 0.0  # psnr_db is valid


# ---------------------------------------------------------------------------
# Test: RFC 0170 zero-dependency OTLP JSONL exporter
# ---------------------------------------------------------------------------
class TestOtlpJsonlExport:
    """Test export_reports_to_otlp_jsonl (RFC 0170 standard OTLP/JSONL)."""

    def test_exports_metrics_spans_and_logs(self, tmp_path: Path) -> None:
        """Should emit valid OTLP JSONL envelopes with zero external deps."""
        import json

        from synapse.bench.traceboard_export import export_reports_to_otlp_jsonl

        reports = _make_reports()
        out_path = export_reports_to_otlp_jsonl(
            reports,
            output_path=tmp_path,
            run_name="synapse-bench-rfc0170",
            run_id="run-0170-test",
            step=7,
            artifact_uris={"bench/artifact/frame0": "cas://sha256/deadbeef/frame0.exr"},
        )
        assert out_path == tmp_path / "synapse-bench-rfc0170.otlp.jsonl"
        assert out_path.is_file()

        lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 3

        metrics_env, spans_env, logs_env = lines
        res_attrs = {
            kv["key"]: kv["value"].get("stringValue")
            for kv in metrics_env["resourceMetrics"][0]["resource"]["attributes"]
        }
        assert res_attrs["run_id"] == "run-0170-test"
        assert res_attrs["dervgen.run_id"] == "run-0170-test"

        metrics = metrics_env["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
        metric_map = {m["name"]: m["gauge"]["dataPoints"][0]["asDouble"] for m in metrics}
        assert metric_map["bench/scenario/turntable_hero/passed"] == 1.0
        assert metric_map["bench/scenario/dolly_zoom/passed"] == 0.0
        assert metric_map["bench/scenario/turntable_hero/metrics/psnr_db"] == 32.5
        assert metric_map["bench/scenario/turntable_hero/timing/total_ms"] == 150.0
        assert metric_map["bench/summary/total_scenarios"] == 3.0
        assert metric_map["bench/summary/passed"] == 2.0
        assert metric_map["bench/summary/failed"] == 1.0
        assert abs(metric_map["bench/summary/pass_rate"] - (2.0 / 3.0)) < 1e-6
        assert "bench/pillar/temporal" in metric_map
        assert "bench/pillar/roundtrip" in metric_map

        spans = spans_env["resourceSpans"][0]["scopeSpans"][0]["spans"]
        assert len(spans) == 3
        assert len(spans[0]["traceId"]) == 32
        assert len(spans[0]["spanId"]) == 16
        assert spans[0]["status"]["code"] == 1
        assert spans[1]["status"]["code"] == 2
        assert "GPU OOM" in spans[1]["status"]["message"]

        logs = logs_env["resourceLogs"][0]["scopeLogs"][0]["logRecords"]
        assert len(logs) == 2
        assert any(
            r["severityText"] == "ERROR" and "GPU OOM" in r["body"]["stringValue"] for r in logs
        )
        art_logs = [
            r for r in logs if r["body"]["stringValue"] == "cas://sha256/deadbeef/frame0.exr"
        ]
        assert len(art_logs) == 1
        art_attrs = {
            kv["key"]: kv["value"].get("stringValue") or kv["value"].get("intValue")
            for kv in art_logs[0]["attributes"]
        }
        assert art_attrs["tag"] == "bench/artifact/frame0"
        assert art_attrs["artifact.tag"] == "bench/artifact/frame0"
        assert art_attrs["artifact.uri"] == "cas://sha256/deadbeef/frame0.exr"
        assert art_attrs["resource_uri"] == "cas://sha256/deadbeef/frame0.exr"
        assert art_attrs["dervgen.resource_uri"] == "cas://sha256/deadbeef/frame0.exr"
        assert art_attrs["step"] == "7"

    def test_filters_non_finite_metrics_and_accepts_explicit_file(self, tmp_path: Path) -> None:
        """NaN/Inf/bool values must be excluded and explicit .jsonl paths honored."""
        import json

        from synapse.bench.traceboard_export import export_reports_to_otlp_jsonl

        reports = [
            _FakeReport(
                scenario_name="edge_case",
                adapter_id="mock",
                metrics={
                    "valid_psnr": 31.0,
                    "bad_nan": float("nan"),
                    "bad_inf": float("inf"),
                },
                timings={"total_ms": 42.5, "bad_inf": float("-inf")},
            )
        ]
        target = tmp_path / "custom" / "telemetry.otlp.jsonl"
        out_path = export_reports_to_otlp_jsonl(reports, output_path=target)
        assert out_path == target

        lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        # No errors and no artifact URIs -> only resourceMetrics + resourceSpans
        assert len(lines) == 2
        metrics = lines[0]["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
        names = {m["name"] for m in metrics}
        assert "bench/scenario/edge_case/metrics/valid_psnr" in names
        assert "bench/scenario/edge_case/metrics/bad_nan" not in names
        assert "bench/scenario/edge_case/metrics/bad_inf" not in names
        assert "bench/scenario/edge_case/timing/total_ms" in names
        assert "bench/scenario/edge_case/timing/bad_inf" not in names

    def test_exports_stage_dict_for_colab_and_cpu_verify(self, tmp_path: Path) -> None:
        """Stage dicts from colab_runner / run_cpu_verification should export valid OTLP JSONL."""
        import json

        from synapse.bench.traceboard_export import export_stage_dict_to_otlp_jsonl

        stages = {
            "e1": {
                "status": "PASS",
                "elapsed_sec": 1.25,
                "psnr_db": 33.4,
                "mode": "cpu-verify",
            },
            "e2": {
                "status": "FAIL",
                "elapsed_sec": 0.5,
                "error": "threshold violation",
            },
        }
        out_path = export_stage_dict_to_otlp_jsonl(
            stages,
            output_path=tmp_path,
            run_name="cpu-verification",
            engine="synapse-cpu-verify",
            run_id="verify-42",
            artifact_uris={"verify/report/json": "file:///tmp/report.json"},
        )
        assert out_path == tmp_path / "cpu-verification.otlp.jsonl"
        lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 3
        metrics = lines[0]["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
        metric_map = {m["name"]: m["gauge"]["dataPoints"][0]["asDouble"] for m in metrics}
        assert metric_map["bench/scenario/e1/passed"] == 1.0
        assert metric_map["bench/scenario/e2/passed"] == 0.0
        assert metric_map["bench/scenario/e1/metrics/psnr_db"] == 33.4
        assert metric_map["bench/scenario/e1/timing/total_ms"] == 1250.0

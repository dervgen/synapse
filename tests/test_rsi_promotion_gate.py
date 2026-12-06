"""Tests for PR-25: Monotonic promotion gate + quarantine + CLI.

Validates:
- All 4 conjunctive conditions checked correctly
- 29/30 scenarios improve +5%, 1 regresses -> exit code 40
- Quarantine manifest precisely identifies regressed scenario
- All scenarios improve -> promotion passes
- CLI synapse rsi sub-commands work with --json
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.errors import ContractValidationError, QualityGateError
from synapse.rsi.promotion_gate import (
    BenchReport,
    BenchScenarioScore,
    PromotionResult,
    QuarantineEntry,
    evaluate_monotonic_promotion,
    write_quarantine_manifest,
)

# -------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------


def _make_scenario_scores(
    n: int = 30,
    base_score: float = 0.7,
) -> list[BenchScenarioScore]:
    """Generate n scenario scores."""
    return [
        BenchScenarioScore(
            scenario_id=f"t{i + 1:02d}_scenario_{i}",
            overall=base_score,
            geom=base_score,
            temporal=base_score,
        )
        for i in range(n)
    ]


def _make_baseline(n: int = 30) -> BenchReport:
    """Create a baseline report with 30 scenarios."""
    scores = _make_scenario_scores(n, 0.7)
    return BenchReport(
        overall_score=0.7,
        geom_score=0.7,
        temporal_score=0.7,
        scenarios=scores,
        lora_sha256="a" * 64,
    )


def _make_improved_candidate(
    n: int = 30,
    improvement: float = 0.05,
) -> BenchReport:
    """Create a candidate that improves all scenarios."""
    base = 0.7 + improvement
    scores = _make_scenario_scores(n, base)
    return BenchReport(
        overall_score=base,
        geom_score=base,
        temporal_score=base,
        scenarios=scores,
        lora_sha256="b" * 64,
    )


# -------------------------------------------------------------------
# Condition 1: Overall improvement
# -------------------------------------------------------------------


class TestOverallImprovement:
    """Tests for Condition 1: OverallScore improvement."""

    def test_improved_passes(self) -> None:
        """Candidate with higher overall passes."""
        baseline = _make_baseline()
        candidate = _make_improved_candidate()
        result = evaluate_monotonic_promotion(
            baseline=baseline,
            candidate=candidate,
        )
        assert result.promoted is True

    def test_same_overall_fails(self) -> None:
        """Same overall score fails (need strict improvement)."""
        baseline = _make_baseline()
        candidate = _make_improved_candidate(improvement=0.0)
        with pytest.raises(QualityGateError) as exc:
            evaluate_monotonic_promotion(
                baseline=baseline,
                candidate=candidate,
            )
        assert exc.value.exit_code == 40
        assert "Condition 1" in str(exc.value)

    def test_epsilon_min_enforced(self) -> None:
        """Tiny improvement below epsilon_min fails."""
        baseline = _make_baseline()
        candidate = _make_improved_candidate(
            improvement=0.001,
        )
        with pytest.raises(QualityGateError):
            evaluate_monotonic_promotion(
                baseline=baseline,
                candidate=candidate,
                epsilon_min=0.01,
            )


# -------------------------------------------------------------------
# Condition 2 & 3: Geom and Temporal non-regression
# -------------------------------------------------------------------


class TestGeomTemporalNonRegression:
    """Tests for Conditions 2 and 3."""

    def test_geom_regression_fails(self) -> None:
        """Geom score regression fails Condition 2."""
        baseline = _make_baseline()
        candidate = _make_improved_candidate()
        candidate.geom_score = 0.6  # below baseline 0.7
        with pytest.raises(QualityGateError) as exc:
            evaluate_monotonic_promotion(
                baseline=baseline,
                candidate=candidate,
            )
        assert "Condition 2" in str(exc.value)

    def test_temporal_regression_fails(self) -> None:
        """Temporal score regression fails Condition 3."""
        baseline = _make_baseline()
        candidate = _make_improved_candidate()
        candidate.temporal_score = 0.65
        with pytest.raises(QualityGateError) as exc:
            evaluate_monotonic_promotion(
                baseline=baseline,
                candidate=candidate,
            )
        assert "Condition 3" in str(exc.value)

    def test_equal_geom_passes(self) -> None:
        """Equal geom score passes (non-strict)."""
        baseline = _make_baseline()
        candidate = _make_improved_candidate()
        candidate.geom_score = 0.7  # equal to baseline
        result = evaluate_monotonic_promotion(
            baseline=baseline,
            candidate=candidate,
        )
        assert result.conditions["geom_non_regression"] is True


# -------------------------------------------------------------------
# Condition 4: Zero per-scenario regression
# -------------------------------------------------------------------


class TestPerScenarioRegression:
    """Tests for Condition 4: per-scenario zero regression."""

    def test_one_regressed_scenario_triggers_gate(
        self,
    ) -> None:
        """29/30 improve, 1 regresses -> gate failure."""
        baseline = _make_baseline(30)
        candidate = _make_improved_candidate(30)

        # Make scenario t01 regress
        candidate.scenarios[0] = BenchScenarioScore(
            scenario_id="t01_scenario_0",
            overall=0.695,  # baseline is 0.7 -> regression
            geom=0.695,
            temporal=0.695,
        )

        with pytest.raises(QualityGateError) as exc:
            evaluate_monotonic_promotion(
                baseline=baseline,
                candidate=candidate,
            )
        assert exc.value.exit_code == 40
        assert "Condition 4" in str(exc.value)
        assert "t01_scenario_0" in str(exc.value)

    def test_quarantine_identifies_regressed_scenario(
        self,
    ) -> None:
        """Quarantine manifest pinpoints exact scenario."""
        baseline = _make_baseline(30)
        candidate = _make_improved_candidate(30)

        # Regress t01
        candidate.scenarios[0] = BenchScenarioScore(
            scenario_id="t01_scenario_0",
            overall=0.695,
            geom=0.695,
            temporal=0.695,
        )

        with pytest.raises(QualityGateError) as exc:
            evaluate_monotonic_promotion(
                baseline=baseline,
                candidate=candidate,
            )

        details = exc.value.details
        quarantine = details.get("quarantine", [])
        assert len(quarantine) == 1
        assert quarantine[0]["scenario_id"] == "t01_scenario_0"
        assert quarantine[0]["regression"] > 0

    def test_all_improve_passes(self) -> None:
        """All 30 scenarios improving passes gate."""
        baseline = _make_baseline(30)
        candidate = _make_improved_candidate(30)
        result = evaluate_monotonic_promotion(
            baseline=baseline,
            candidate=candidate,
        )
        assert result.promoted is True
        assert result.quarantine == []
        assert result.conditions["zero_per_scenario_regression"] is True

    def test_noise_tolerance_allows_minor_regression(
        self,
    ) -> None:
        """Regression within noise tolerance passes."""
        baseline = _make_baseline(30)
        candidate = _make_improved_candidate(30)

        # Minor regression of 0.001
        candidate.scenarios[0] = BenchScenarioScore(
            scenario_id="t01_scenario_0",
            overall=0.699,  # 0.001 regression from 0.7
            geom=0.699,
            temporal=0.699,
        )

        result = evaluate_monotonic_promotion(
            baseline=baseline,
            candidate=candidate,
            noise_tolerance=0.005,
        )
        assert result.promoted is True

    def test_depth_regression_scenario(self) -> None:
        """Spec test: t1_rigid_sphere_orbit depth regression.

        Per spec: candidate improves 29 scenarios by +5%,
        t1_rigid_sphere_orbit worsens depth by 0.005m.
        Gate must trigger exit code 40 and quarantine that
        exact scenario.
        """
        baseline = _make_baseline(30)
        # Override first scenario ID to match spec
        baseline.scenarios[0].scenario_id = "t1_rigid_sphere_orbit"

        candidate = _make_improved_candidate(30)
        candidate.scenarios[0] = BenchScenarioScore(
            scenario_id="t1_rigid_sphere_orbit",
            overall=0.695,  # regressed
            geom=0.695,
            temporal=0.75,
        )

        with pytest.raises(QualityGateError) as exc:
            evaluate_monotonic_promotion(
                baseline=baseline,
                candidate=candidate,
            )
        assert exc.value.exit_code == 40

        details = exc.value.details
        quarantine = details["quarantine"]
        scenario_ids = [q["scenario_id"] for q in quarantine]
        assert "t1_rigid_sphere_orbit" in scenario_ids

    def test_candidate_dropping_scenario_raises_contract_error(
        self,
    ) -> None:
        """Dropping a scenario from candidate raises ContractValidationError(10)."""
        baseline = _make_baseline(30)
        candidate = _make_improved_candidate(29)
        with pytest.raises(ContractValidationError) as exc_info:
            evaluate_monotonic_promotion(
                baseline=baseline,
                candidate=candidate,
            )
        assert int(exc_info.value.exit_code) == 10
        assert "missing_in_candidate" in str(exc_info.value)

    def test_nan_score_raises_contract_error(self) -> None:
        """NaN score in candidate report raises ContractValidationError(10)."""
        baseline = _make_baseline(5)
        candidate = _make_improved_candidate(5)
        candidate.scenarios[0].overall = float("nan")
        with pytest.raises(ContractValidationError) as exc_info:
            evaluate_monotonic_promotion(
                baseline=baseline,
                candidate=candidate,
            )
        assert int(exc_info.value.exit_code) == 10


# -------------------------------------------------------------------
# Quarantine manifest
# -------------------------------------------------------------------


class TestQuarantineManifest:
    """Tests for quarantine manifest writing."""

    def test_write_manifest(self, tmp_path: Path) -> None:
        """Quarantine manifest is written correctly."""
        result = PromotionResult(
            promoted=False,
            failures=["Condition 4 failed"],
            quarantine=[
                QuarantineEntry(
                    scenario_id="t01_test",
                    metric="overall",
                    baseline_value=0.7,
                    candidate_value=0.695,
                    regression=0.005,
                    diagnosis="Fix depth regression",
                ),
            ],
            lora_sha256="c" * 64,
        )

        out = tmp_path / "quarantine_manifest.json"
        written = write_quarantine_manifest(result, out)
        assert written.exists()

        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["promoted"] is False
        assert len(data["quarantine"]) == 1
        assert data["quarantine"][0]["scenario_id"] == "t01_test"
        assert data["lora_sha256"] == "c" * 64


# -------------------------------------------------------------------
# CLI tests
# -------------------------------------------------------------------


class TestRSICLI:
    """Tests for synapse rsi CLI sub-commands."""

    def test_rsi_help(self) -> None:
        """synapse rsi --help does not crash."""
        from synapse.cli import main_synapse

        with pytest.raises(SystemExit) as exc:
            main_synapse(["rsi", "--help"])
        assert exc.value.code == 0

    def test_rsi_sample_curriculum_json(self) -> None:
        """synapse rsi sample-curriculum --json works."""
        import io
        import sys

        from synapse.cli import main_synapse

        old = sys.stdout
        sys.stdout = buf = io.StringIO()
        try:
            code = main_synapse(
                [
                    "--json",
                    "rsi",
                    "sample-curriculum",
                ]
            )
        finally:
            sys.stdout = old

        assert code == 0
        output = buf.getvalue()
        parsed = json.loads(output)
        assert parsed["status"] == "ok"
        assert "scenarios" in parsed

    def test_rsi_verify_json(self) -> None:
        """synapse rsi verify --json works with explicit physics metrics."""
        import io
        import sys

        from synapse.cli import main_synapse

        old = sys.stdout
        sys.stdout = buf = io.StringIO()
        try:
            code = main_synapse(
                [
                    "--json",
                    "rsi",
                    "verify",
                    "--sample-id",
                    "test_001",
                    "--physics-metrics",
                    json.dumps(
                        {
                            "chamfer_mm": 1.5,
                            "normal_angular_error_deg": 4.0,
                            "silhouette_iou": 0.96,
                            "depth_rmse_m": 0.01,
                            "foot_slide_velocity_ms": 0.005,
                            "volume_breathing_pct": 1.0,
                            "border_ring_ciede2000": 1.2,
                        }
                    ),
                ]
            )
        finally:
            sys.stdout = old

        assert code == 0
        output = buf.getvalue()
        parsed = json.loads(output)
        assert parsed["status"] == "ok"
        assert parsed["verdict"]["physics_passed"] is True
        assert parsed["verdict"]["verdict"] in ("ACCEPT", "HARD_NEGATIVE")

    def test_rsi_verify_missing_metrics_exits_10(self) -> None:
        """synapse rsi verify without --physics-metrics exits with code 10."""
        import io
        import sys

        from synapse.cli import main_synapse

        old = sys.stdout
        sys.stdout = buf = io.StringIO()
        try:
            code = main_synapse(
                [
                    "--json",
                    "rsi",
                    "verify",
                    "--sample-id",
                    "test_001",
                ]
            )
        finally:
            sys.stdout = old

        assert code == 10
        parsed = json.loads(buf.getvalue())
        assert parsed["exit_code"] == 10

    def test_rsi_gate_promote_pass_json(self) -> None:
        """synapse rsi gate-promote --json with passing data."""
        import io
        import sys

        from synapse.cli import main_synapse

        old = sys.stdout
        sys.stdout = buf = io.StringIO()
        try:
            code = main_synapse(
                [
                    "--json",
                    "rsi",
                    "gate-promote",
                    "--baseline-overall",
                    "0.7",
                    "--candidate-overall",
                    "0.8",
                    "--baseline-geom",
                    "0.6",
                    "--candidate-geom",
                    "0.7",
                    "--baseline-temporal",
                    "0.65",
                    "--candidate-temporal",
                    "0.75",
                ]
            )
        finally:
            sys.stdout = old

        assert code == 0
        output = buf.getvalue()
        parsed = json.loads(output)
        assert parsed["status"] == "ok"
        assert parsed["promoted"] is True

    def test_rsi_gate_promote_fail_json(self) -> None:
        """synapse rsi gate-promote --json with failing data."""
        import io
        import sys

        from synapse.cli import main_synapse

        old = sys.stdout
        sys.stdout = buf = io.StringIO()
        try:
            code = main_synapse(
                [
                    "--json",
                    "rsi",
                    "gate-promote",
                    "--strict",
                    "--baseline-overall",
                    "0.8",
                    "--candidate-overall",
                    "0.7",
                    "--baseline-geom",
                    "0.8",
                    "--candidate-geom",
                    "0.6",
                    "--baseline-temporal",
                    "0.8",
                    "--candidate-temporal",
                    "0.6",
                ]
            )
        finally:
            sys.stdout = old

        assert code == 40
        output = buf.getvalue()
        parsed = json.loads(output)
        assert parsed["exit_code"] == 40
        assert "agent_fix_hint" in parsed


# -------------------------------------------------------------------
# CurriculumManager tests
# -------------------------------------------------------------------


class TestCurriculumManager:
    """Tests for CurriculumManager lifecycle orchestrator."""

    def test_plan_round_produces_scenarios(self) -> None:
        """plan_round returns challenge scenarios."""
        from synapse.rsi.curriculum import CurriculumConfig, CurriculumManager

        mgr = CurriculumManager(config=CurriculumConfig(num_scenarios=5))
        scenarios = mgr.plan_round({"lighting": 0.4, "occlusion": 0.9})
        assert len(scenarios) == 5
        assert mgr.round == 0
        assert len(mgr.history) == 1

    def test_quarantine_writes_manifest(self, tmp_path: Path) -> None:
        """record_quarantine writes a JSON manifest."""
        from synapse.rsi.curriculum import CurriculumManager

        mgr = CurriculumManager(quarantine_dir=tmp_path / "quarantine")
        entries = [{"scenario_id": "t01", "regression": 0.005}]
        path = mgr.record_quarantine(entries, lora_sha256="abc123")
        assert path is not None
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["round"] == 0
        assert len(data["quarantine"]) == 1

    def test_advance_round_increments(self) -> None:
        """advance_round increments the round counter."""
        from synapse.rsi.curriculum import CurriculumManager

        mgr = CurriculumManager()
        assert mgr.round == 0
        assert mgr.advance_round() == 1
        assert mgr.advance_round() == 2

    def test_quarantine_none_when_no_dir(self) -> None:
        """record_quarantine returns None when quarantine_dir is not set."""
        from synapse.rsi.curriculum import CurriculumManager

        mgr = CurriculumManager()
        result = mgr.record_quarantine([{"scenario_id": "t01"}])
        assert result is None

    def test_duplicate_scenarios_rejected(self) -> None:
        """Duplicate scenario IDs in BenchReport are rejected (anti-silent-dedup)."""
        from synapse.errors import ContractValidationError
        from synapse.rsi.promotion_gate import (
            BenchReport,
            BenchScenarioScore,
            evaluate_monotonic_promotion,
        )

        scenarios = [
            BenchScenarioScore(scenario_id="t01", overall=0.8),
            BenchScenarioScore(scenario_id="t01", overall=0.8),  # duplicate
        ]
        report = BenchReport(overall_score=0.8, scenarios=scenarios)
        with pytest.raises(ContractValidationError, match="Duplicate scenario_id"):
            evaluate_monotonic_promotion(baseline=report, candidate=report)

    def test_challenge_to_bench_scenario_and_bridge(self) -> None:
        """ChallengeScenario.to_bench_scenario and scenario_reports_to_bench_report bridge cleanly."""
        from synapse.rsi.curriculum import ChallengeScenario, scenario_reports_to_bench_report
        from synapse.rsi.promotion_gate import evaluate_monotonic_promotion

        challenge = ChallengeScenario(
            scenario_id="c01",
            factor="lighting",
            level="L3",
            description="Hard light",
        )
        bench_sc = challenge.to_bench_scenario()
        assert bench_sc.id == "c01"
        assert bench_sc.conditions == {"lighting": "L3"}

        mock_reports_base = [
            {
                "scenario_name": "c01",
                "metrics": {"f_score_1mm": 0.70, "temporal_consistency": 0.70},
            },
        ]
        mock_reports_cand = [
            {
                "scenario_name": "c01",
                "metrics": {"f_score_1mm": 0.85, "temporal_consistency": 0.85},
            },
        ]
        base_rep = scenario_reports_to_bench_report(mock_reports_base, lora_sha256="base")
        cand_rep = scenario_reports_to_bench_report(mock_reports_cand, lora_sha256="cand")

        assert len(base_rep.scenarios) == 1
        assert base_rep.overall_score < cand_rep.overall_score

        res = evaluate_monotonic_promotion(
            baseline=base_rep,
            candidate=cand_rep,
            min_scenarios=1,
        )
        assert res.promoted is True


class TestPR190BenchAndRsiIntegrity:
    """PR-190 regression tests: NaN fail-closed, report min_scenarios=30, proxy FVD, 30 scenarios."""

    def test_scenario_reports_to_bench_report_nan_and_missing_fail_closed(self) -> None:
        from synapse.rsi.curriculum import scenario_reports_to_bench_report

        rep = scenario_reports_to_bench_report(
            [{"scenario_name": "s1", "metrics": {"f_score_1mm": float("nan")}}],
            lora_sha256="x" * 64,
        )
        assert rep.overall_score == 0.0
        assert rep.geom_score == 0.0
        assert rep.temporal_score == 0.0
        assert rep.style_score == 0.0
        assert rep.fgpp_fidelity_score == 0.0

    def test_cli_report_files_enforce_min_scenarios_30(self, tmp_path: Path) -> None:
        from synapse.cli import main_synapse

        base = BenchReport(
            overall_score=0.7,
            geom_score=0.7,
            temporal_score=0.7,
            scenarios=_make_scenario_scores(3, 0.7),
        )
        cand = BenchReport(
            overall_score=0.8,
            geom_score=0.8,
            temporal_score=0.8,
            scenarios=_make_scenario_scores(3, 0.8),
        )
        bp = tmp_path / "base.json"
        cp = tmp_path / "cand.json"
        bp.write_text(base.model_dump_json(), encoding="utf-8")
        cp.write_text(cand.model_dump_json(), encoding="utf-8")

        code = main_synapse(
            [
                "--json",
                "rsi",
                "gate-promote",
                "--strict",
                "--baseline-report",
                str(bp),
                "--candidate-report",
                str(cp),
            ]
        )
        assert code == 40

    def test_aggregate_consistency_tolerance_1e_2(self) -> None:
        base = BenchReport(
            overall_score=0.75,  # diverges by 0.05 > 0.01 from mean 0.70
            geom_score=0.7,
            temporal_score=0.7,
            scenarios=_make_scenario_scores(30, 0.7),
        )
        with pytest.raises(ContractValidationError, match="Inconsistent overall_score"):
            evaluate_monotonic_promotion(baseline=base, candidate=base)

    def test_zero_light_dir_returns_nan_and_proxy_fvd_fails_gate(self) -> None:
        import math

        import numpy as np
        from synapse.metrics.profiles import evaluate_metrics_gate
        from synapse.metrics.style_consistency import light_dir_error_deg
        from synapse.metrics.temporal import FVDResult

        err = light_dir_error_deg(np.zeros(3), np.array([0.0, 1.0, 0.0]))
        assert math.isnan(err)

        verdict = evaluate_metrics_gate(
            measured={"fvd": FVDResult(value=5.0, is_proxy_metric=True)},  # type: ignore[dict-item]
            profile="rsi_promotion",
        )
        assert not verdict.passed

    def test_bench_runner_activates_t2_t3_t4_conditions(self) -> None:
        import numpy as np
        from synapse.bench.model_loader import load_mesh
        from synapse.bench.scenario import load_scenario
        from synapse.pipeline.bench_runner import (
            _build_rasterizer_kwargs,
            _build_scene_mesh,
            _deform_vertices,
        )

        # T4 styles produce distinct lighting configs
        kw_amb = _build_rasterizer_kwargs(load_scenario("t4_ambient_only_soft").conditions, 64, 64)
        kw_back = _build_rasterizer_kwargs(
            load_scenario("t4_backlit_silhouette").conditions, 64, 64
        )
        assert kw_amb["ambient"] == pytest.approx(1.0)
        assert np.allclose(kw_amb["light_color"], 0.0)
        assert kw_back["light_dir"][2] < -0.5

        # T2 animations produce distinct trajectories (fall vs rotate_y vs pendulum)
        cube = load_mesh("cube", normalize=True)
        v_fall = _deform_vertices(
            cube.vertices, 12, 24, "T2", conditions={"animation": "fall", "initial_height_m": 2.0}
        )
        v_rot = _deform_vertices(
            cube.vertices,
            12,
            24,
            "T2",
            conditions={"animation": "rotate_y", "rotation_speed_deg_per_s": 90.0},
        )
        assert not np.allclose(v_fall, v_rot)

        # T3 multi-object ring builds 8x vertices
        ring_sc = load_scenario("t3_ring_of_cubes")
        combined, slices = _build_scene_mesh(
            ring_sc, cube, lambda aid: load_mesh(aid, normalize=True)
        )
        assert len(slices) == 8
        assert len(combined.vertices) == 8 * len(cube.vertices)

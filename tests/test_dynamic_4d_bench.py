"""Tests for SYN-RFC-0076 / PR-EV08B: Dynamic4D-Bench coupled evaluation & NEG-HM01 inheritance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.bench.dynamic_4d_bench import run_dynamic_4d_bench
from synapse.errors import ContractValidationError, ExitCode, QualityGateError

from scripts.run_dynamic_4d_bench import main as dynamic_4d_cli


def test_dynamic_4d_fast_cli_passes_17_frames(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR-EV08B Done Definition: fast mode (17f T=4k+1) passes cleanly and writes baseline."""
    out_dir = tmp_path / "dyn4d"
    rc = dynamic_4d_cli(
        [
            "--mode",
            "fast",
            "--output-dir",
            str(out_dir),
            "--write-baseline",
            "--json",
        ]
    )
    assert rc == int(ExitCode.OK)
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["num_frames"] == 17
    assert payload["failed_gates"] == []
    assert payload["commercial_allowed"] is True
    assert payload["training_allowed"] is False
    assert (out_dir / "baseline_v1.json").is_file()


def test_dynamic_4d_detects_penetration_flicker_viseme_desync_and_renderer_drift() -> None:
    """Injecting cloth penetration, hair flicker, viseme desync, or renderer drift fails closed Exit 40."""
    # 1. Cloth penetration > 2.0mm
    with pytest.raises(QualityGateError) as exc_pen:
        run_dynamic_4d_bench(inject_cloth_penetration_mm=10.0, raise_on_fail=True)
    assert exc_pen.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # 2. Hair strobe flicker
    with pytest.raises(QualityGateError) as exc_hair:
        run_dynamic_4d_bench(inject_hair_flicker=True, raise_on_fail=True)
    assert exc_hair.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # 3. Viseme-jaw desynchronization
    with pytest.raises(QualityGateError) as exc_vis:
        run_dynamic_4d_bench(inject_viseme_desync=True, raise_on_fail=True)
    assert exc_vis.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # 4. Dual-renderer parity drift
    with pytest.raises(QualityGateError) as exc_ren:
        run_dynamic_4d_bench(inject_renderer_drift_de00=3.5, raise_on_fail=True)
    assert exc_ren.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # 5. Non-4k+1 frame length -> ContractValidationError (ExitCode 10)
    with pytest.raises(ContractValidationError) as exc_t:
        run_dynamic_4d_bench(num_frames=16)
    assert exc_t.value.exit_code == ExitCode.CONTRACT_ERROR


def test_dynamic_4d_inherits_neg_hm01_for_hymotion_sources() -> None:
    """NEG-HM01: HY-Motion derived scenes force commercial_allowed=False and training_allowed=False."""
    rep = run_dynamic_4d_bench(mode="fast", motion_source="hy_motion_1_0_lite")
    assert rep.passed is True
    assert rep.commercial_allowed is False
    assert rep.training_allowed is False
    assert rep.provenance["neg_hm01_inherited"] is True

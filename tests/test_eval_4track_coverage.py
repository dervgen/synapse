"""Tests for SYN-RFC-0076 / PR-EV01: 4-Track 14/14 coverage probes and strict gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.adapters.mock import MockVideoAdapter
from synapse.bench._four_track_probes import (
    MONOCULAR_PHOTOMETRIC_PROBE_MODE,
    SYNTHETIC_SELF_PROBE_MODE,
    evaluate_synthetic_kinematics_and_volume_probe,
    evaluate_track1_geometry_probe,
    evaluate_video_depth_probe,
)
from synapse.errors import ContractValidationError, ExitCode, QualityGateError

from scripts.run_4track_baseline import (
    _AdapterSpec,
    generate_four_track_baseline,
)
from scripts.run_4track_baseline import main as baseline_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_track1_geometry_probe_produces_monotonic_uv_stretch() -> None:
    """Track-1 geometry probe outputs exact unit uv_stretch when clean and > 1.0 when perturbed."""
    clean = evaluate_track1_geometry_probe(perturbation_m=0.0, seed=42)
    mild = evaluate_track1_geometry_probe(perturbation_m=0.005, seed=42)
    severe = evaluate_track1_geometry_probe(perturbation_m=0.02, seed=42)

    assert clean["geometry_probe_mode"] == SYNTHETIC_SELF_PROBE_MODE
    assert clean["uv_stretch"] == pytest.approx(1.0, abs=1e-4)
    assert clean["chamfer_mm"] == pytest.approx(0.0, abs=1e-4)
    assert clean["is_watertight"] == pytest.approx(1.0)
    assert mild["uv_stretch"] > clean["uv_stretch"]
    assert severe["uv_stretch"] > mild["uv_stretch"]
    assert severe["chamfer_mm"] > mild["chamfer_mm"] > clean["chamfer_mm"]

    with pytest.raises(ContractValidationError):
        evaluate_track1_geometry_probe(perturbation_m=-0.01, seed=42)


def test_kinematics_and_volume_probe_monotonic() -> None:
    """Synthetic kinematics/volume probe returns zero clean drift and strictly worse perturbed drift."""
    clean = evaluate_synthetic_kinematics_and_volume_probe(
        perturbation_m=0.0,
        num_frames=5,
        seed=42,
    )
    perturbed = evaluate_synthetic_kinematics_and_volume_probe(
        perturbation_m=0.012,
        num_frames=5,
        seed=42,
    )

    assert clean["kinematics_probe_mode"] == SYNTHETIC_SELF_PROBE_MODE
    assert clean["foot_sliding_cm"] == pytest.approx(0.0, abs=1e-6)
    assert clean["bone_length_drift_pct"] == pytest.approx(0.0, abs=1e-4)
    assert clean["volume_breathing_pct"] == pytest.approx(0.0, abs=1e-4)

    assert perturbed["foot_sliding_cm"] > clean["foot_sliding_cm"]
    assert perturbed["bone_length_drift_pct"] > clean["bone_length_drift_pct"]
    assert perturbed["volume_breathing_pct"] > clean["volume_breathing_pct"]

    with pytest.raises(ContractValidationError):
        evaluate_synthetic_kinematics_and_volume_probe(perturbation_m=0.0, num_frames=1)


def test_video_depth_probe_responds_to_spatial_shift_and_flicker() -> None:
    """Track-4 monocular photometric depth probe penalizes spatial misalignment and temporal flicker."""
    rng = np.random.default_rng(7)
    h, w, t_frames = 32, 32, 5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = w / 2.0, h / 2.0
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    mask = r2 <= 11.0**2

    # Smooth convex spherical foreground depth (closer at center, deeper at rim)
    gt_depth = np.where(mask, 2.0 + 0.004 * r2, 0.0)
    # Shaded RGB correlates smoothly with surface depth
    shading = np.clip(0.85 - 0.003 * r2, 0.1, 1.0)
    clean_frame = np.stack([shading, shading * 0.95, shading * 0.9], axis=-1)
    clean_seq = np.repeat(clean_frame[np.newaxis, ...], t_frames, axis=0)

    # Perturbed sequence: 2px spatial shift + temporal flicker + noise
    perturbed_seq = np.roll(clean_seq, shift=2, axis=2)
    flicker = np.array([0.0, 0.14, -0.14, 0.12, -0.10], dtype=np.float64)[:, None, None, None]
    perturbed_seq = np.clip(
        perturbed_seq + flicker + rng.normal(0.0, 0.04, size=perturbed_seq.shape),
        0.0,
        1.0,
    )

    gt_depths = [gt_depth for _ in range(t_frames)]
    masks = [mask for _ in range(t_frames)]

    clean_res = evaluate_video_depth_probe(clean_seq, gt_depths, valid_masks=masks)
    pert_res = evaluate_video_depth_probe(perturbed_seq, gt_depths, valid_masks=masks)

    assert clean_res["depth_probe_mode"] == MONOCULAR_PHOTOMETRIC_PROBE_MODE
    assert clean_res["depth_rmse_m"] >= 0.0
    assert pert_res["depth_rmse_m"] > clean_res["depth_rmse_m"]


def test_run_4track_baseline_achieves_full_14_of_14_coverage(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR-EV01 Done Definition: --limit 6 achieves 14/14 coverage and monotonic 5 restored metrics."""
    out_dir = tmp_path / "ev01_check"
    rc = baseline_main(
        [
            "--output-dir",
            str(out_dir),
            "--limit",
            "6",
            "--resolution",
            "32",
            "--num-frames",
            "5",
            "--json",
        ]
    )
    assert rc == int(ExitCode.OK)
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "ok"
    assert summary["strict_coverage"] is True
    assert summary["coverage_ratio"] == pytest.approx(1.0)
    assert summary["missing_metrics"] == []
    assert summary["incomplete"] is False
    assert len(summary["measured_metrics"]) == 14
    assert summary["geometry_probe_mode"] == SYNTHETIC_SELF_PROBE_MODE
    assert summary["kinematics_probe_mode"] == SYNTHETIC_SELF_PROBE_MODE
    assert summary["depth_probe_mode"] == MONOCULAR_PHOTOMETRIC_PROBE_MODE

    lb = json.loads((out_dir / "leaderboard.json").read_text(encoding="utf-8"))
    assert lb["coverage_ratio"] == pytest.approx(1.0)
    assert lb["missing_metrics"] == []
    assert lb["incomplete"] is False
    assert lb["strict_coverage"] is True
    assert lb["passed"] is True

    rows_by_name = {row["model_name"]: row for row in lb["rows"]}
    clean_raw = rows_by_name["mock_clean"]["raw_metrics"]
    pert_raw = rows_by_name["mock_perturbed_baseline"]["raw_metrics"]

    for metric_key in (
        "uv_stretch",
        "foot_sliding_cm",
        "bone_length_drift_pct",
        "volume_breathing_pct",
        "depth_rmse_m",
    ):
        assert metric_key in clean_raw, f"Missing {metric_key} in mock_clean"
        assert metric_key in pert_raw, f"Missing {metric_key} in mock_perturbed_baseline"
        assert pert_raw[metric_key] > clean_raw[metric_key], (
            f"Expected mock_perturbed_baseline {metric_key} ({pert_raw[metric_key]}) > "
            f"mock_clean ({clean_raw[metric_key]})"
        )


def test_strict_coverage_fails_closed_exit_40_and_allow_partial_permits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NEG-EV02: incomplete non-mock adapter triggers ExitCode 40 by default and 0 with --allow-partial."""
    import scripts.run_4track_baseline as mod

    orig_builder = mod._build_adapter_spec

    def _patched_builder(
        raw_name: str,
        *,
        wan_model_path: str | Path | None = None,
        serving_url: str | None = None,
    ) -> _AdapterSpec:
        if raw_name == "fake_real_rgb":
            return _AdapterSpec(
                label="fake_real_rgb",
                adapter=MockVideoAdapter(),
                is_mock=False,
                geom_noise_m=None,
            )
        return orig_builder(
            raw_name,
            wan_model_path=wan_model_path,
            serving_url=serving_url,
        )

    monkeypatch.setattr(mod, "_build_adapter_spec", _patched_builder)

    # 1. Direct API with default strict_coverage=True raises QualityGateError (Exit 40)
    with pytest.raises(QualityGateError) as exc_info:
        generate_four_track_baseline(
            output_dir=tmp_path / "strict_fail",
            limit=2,
            adapters=["mock_clean", "fake_real_rgb"],
        )
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER
    assert "coverage_ratio" in str(exc_info.value)

    # 2. CLI default returns ExitCode 40 with structured JSON + agent_fix_hint
    capsys.readouterr()
    rc_fail = baseline_main(
        [
            "--output-dir",
            str(tmp_path / "cli_strict_fail"),
            "--limit",
            "2",
            "--adapters",
            "mock_clean,fake_real_rgb",
            "--json",
        ]
    )
    assert rc_fail == int(ExitCode.CIRCUIT_BREAKER)
    err_payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert err_payload["exit_code"] == int(ExitCode.CIRCUIT_BREAKER)
    assert "agent_fix_hint" in err_payload

    # 3. CLI with --allow-partial succeeds (ExitCode 0) and honestly reports incomplete=True
    rc_partial = baseline_main(
        [
            "--output-dir",
            str(tmp_path / "cli_partial_ok"),
            "--limit",
            "2",
            "--adapters",
            "mock_clean,fake_real_rgb",
            "--allow-partial",
            "--json",
        ]
    )
    assert rc_partial == int(ExitCode.OK)
    ok_payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert ok_payload["strict_coverage"] is False
    assert ok_payload["incomplete"] is True
    assert ok_payload["coverage_ratio"] < 1.0
    assert len(ok_payload["missing_metrics"]) > 0


def test_bench_bundle_eval_line_budget_untouched() -> None:
    """RV-469-01 guard: _bench_bundle_eval.py stays strictly <= 550 LOC."""
    eval_path = REPO_ROOT / "python" / "synapse" / "pipeline" / "_bench_bundle_eval.py"
    line_count = len(eval_path.read_text(encoding="utf-8").splitlines())
    assert line_count <= 550, f"_bench_bundle_eval.py exceeded 550 LOC ({line_count})"


def test_supplement_track1_and_track3_cli_flags_pass_strict_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """F-05: --supplement-track1/track3-baseline enable 14/14 real suite runs with suite_composition."""
    import scripts.run_4track_baseline as mod

    orig_builder = mod._build_adapter_spec

    def _patched_builder(
        raw_name: str,
        *,
        wan_model_path: str | Path | None = None,
        serving_url: str | None = None,
    ) -> _AdapterSpec:
        if raw_name == "real_video_suite":
            return _AdapterSpec(
                label="real_video_suite",
                adapter=MockVideoAdapter(),
                is_mock=False,
                geom_noise_m=None,
            )
        return orig_builder(
            raw_name,
            wan_model_path=wan_model_path,
            serving_url=serving_url,
        )

    monkeypatch.setattr(mod, "_build_adapter_spec", _patched_builder)

    t1_json = tmp_path / "recon_bl.json"
    t1_json.write_text(
        json.dumps(
            {
                "aggregate_metrics": {
                    "chamfer_mm": 4.1,
                    "f_score_1mm": 0.81,
                    "watertight_rate": 0.95,
                    "uv_stretch": 1.05,
                }
            }
        ),
        encoding="utf-8",
    )
    t3_motion = tmp_path / "motion_bl.json"
    t3_motion.write_text(
        json.dumps(
            {
                "commercial_subset_v1": {
                    "aggregate_metrics": {
                        "foot_sliding_cm": 0.12,
                        "max_bone_length_drift_mm": 0.2,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    t3_dyn4d = tmp_path / "dyn4d_bl.json"
    t3_dyn4d.write_text(
        json.dumps({"metrics": {"volume_breathing_pct": 0.45}}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "supp_ok"
    rc = baseline_main(
        [
            "--output-dir",
            str(out_dir),
            "--limit",
            "2",
            "--adapters",
            "mock_clean,real_video_suite",
            "--supplement-track1-baseline",
            str(t1_json),
            "--supplement-track3-baseline",
            str(t3_motion),
            "--supplement-track3-baseline",
            str(t3_dyn4d),
            "--json",
        ]
    )
    assert rc == int(ExitCode.OK)
    res: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert res["coverage_ratio"] == pytest.approx(1.0)
    assert res["missing_metrics"] == []
    # CPU proxy / 0% gate pass rate run MUST NOT be crowned real_overall_winner (NEG-V8-04)
    assert res["real_overall_winner"] is None
    assert res["suite_composition"]["track1_3d_assets_supplements"] == [str(t1_json)]
    assert res["suite_composition"]["track3_kinematics_supplements"] == [
        str(t3_motion),
        str(t3_dyn4d),
    ]

    lb = json.loads((out_dir / "leaderboard.json").read_text(encoding="utf-8"))
    assert lb["suite_composition"]["track1_3d_assets_supplements"] == [str(t1_json)]

    # Missing supplement file fails closed with ExitCode 20
    rc_missing = baseline_main(
        [
            "--output-dir",
            str(tmp_path / "supp_missing"),
            "--limit",
            "1",
            "--adapters",
            "mock_clean,real_video_suite",
            "--supplement-track1-baseline",
            str(tmp_path / "does_not_exist.json"),
            "--json",
        ]
    )
    assert rc_missing == int(ExitCode.RESOURCE_MISSING)

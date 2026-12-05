"""Tests for PLAN-0160 PR-160-16: 6-step Tri-Domain RSI & Heterogeneous Dual-Judge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.cli._rsi import _cmd_rsi_gate_promote
from synapse.errors import ContractValidationError, ExitCode, QualityGateError
from synapse.inspect.jev_critic import EnsembleJevCritic, MockJevTransport, QuadJevCritic
from synapse.inspect.schemas import CalibrationProfileV1
from synapse.pipeline.rsi_quadforge import (
    JudgeIdentitySpec,
    QuadForgeRsiCandidate,
    run_quadforge_rsi_round,
)
from synapse.rsi.dual_verifier import MeshTriDomainPhysicsChecker
from synapse.rsi.promotion_gate import ReconTriDomainBenchReport, evaluate_recon_rsi_promotion


def _base_report() -> ReconTriDomainBenchReport:
    return ReconTriDomainBenchReport(
        round_id=0,
        s_quadflow=0.78,
        s_rig_stress=0.76,
        s_uv_bake=0.80,
        s_e2e=0.78,
        jev_macro_auroc=0.88,
        jev_ece=0.035,
        anchor_mix_ratio=0.35,
        per_task_scores={"task_knee": 0.77, "task_shoulder": 0.79},
        adapter_bundle_sha256="aaaa1111bbbb2222",
    )


def _improved_report() -> ReconTriDomainBenchReport:
    return ReconTriDomainBenchReport(
        round_id=1,
        s_quadflow=0.83,
        s_rig_stress=0.81,
        s_uv_bake=0.84,
        s_e2e=0.825,
        jev_macro_auroc=0.90,
        jev_ece=0.031,
        anchor_mix_ratio=0.40,
        per_task_scores={"task_knee": 0.82, "task_shoulder": 0.83},
        adapter_bundle_sha256="cccc3333dddd4444",
    )


def test_neg_105_08_physics_failure_always_maps_to_hard_negative() -> None:
    checker = MeshTriDomainPhysicsChecker()
    vd = checker.verify_mesh_candidate(
        "bad_mesh_high_jev",
        {
            "is_manifold": True,
            "scaled_jacobian_min": -0.04,
            "self_intersection_count": 0,
            "hausdorff_p95": 0.004,
            "quad_score_total": 0.62,
            "rig_stress_score": 0.58,
            "uv_bake_score": 0.85,
            "pole_on_deform_zone_count": 2.0,
        },
        jev_score=0.99,  # Even with near-perfect VLM score, physics veto forces HARD_NEGATIVE!
    )
    assert vd.physics_passed is False
    assert vd.verdict == "HARD_NEGATIVE"
    assert "NEGATIVE_SCALED_JACOBIAN" in vd.failure_attributions
    assert "Track A/B" in vd.target_lora_buckets


def test_adr_106_04_homogeneous_and_same_round_judges_rejected() -> None:
    cal_a = CalibrationProfileV1(
        model_id="qwen2.5-vl-7b",
        val_calib_sha256="1111222233334444",
        ece_10bin=0.03,
        macro_auroc=0.90,
        probe_temperatures={"mesh_crumple": 1.4},
    )
    c1 = QuadJevCritic(transport=MockJevTransport(), calibration_profile=cal_a)
    c2 = QuadJevCritic(transport=MockJevTransport(), calibration_profile=cal_a)
    with pytest.raises(ContractValidationError) as exc_info:
        EnsembleJevCritic([c1, c2], require_heterogeneous=True)
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

    same_round_a = JudgeIdentitySpec("qwen2.5-vl-7b", "sha_a", trained_round_id=1)
    same_round_b = JudgeIdentitySpec("internvl2.5-8b", "sha_b", trained_round_id=0)
    with pytest.raises(ContractValidationError):
        run_quadforge_rsi_round(
            round_id=1,
            primary_judge=same_round_a,
            secondary_judge=same_round_b,
            candidates=[],
            baseline_report=_base_report(),
            candidate_report=_improved_report(),
        )


def test_full_6_step_rsi_round_promotes_and_quarantines_on_regression(tmp_path: Path) -> None:
    j1 = JudgeIdentitySpec("qwen2.5-vl-7b", "sha_qwen_r0", trained_round_id=0)
    j2 = JudgeIdentitySpec("internvl2.5-8b", "sha_intern_r0", trained_round_id=0)
    candidates = [
        QuadForgeRsiCandidate(
            sample_id="anchor_ok_1",
            physics_metrics={
                "is_manifold": True,
                "scaled_jacobian_min": 0.45,
                "self_intersection_count": 0,
                "hausdorff_p95": 0.003,
                "quad_score_total": 0.88,
                "rig_stress_score": 0.86,
                "uv_bake_score": 0.87,
            },
            jev_score=0.91,
            is_anchor_sample=True,
        ),
        QuadForgeRsiCandidate(
            sample_id="gen_ok_2",
            physics_metrics={
                "is_manifold": True,
                "scaled_jacobian_min": 0.40,
                "self_intersection_count": 0,
                "hausdorff_p95": 0.004,
                "quad_score_total": 0.85,
                "rig_stress_score": 0.83,
                "uv_bake_score": 0.84,
            },
            jev_score=0.89,
            is_anchor_sample=False,
        ),
        QuadForgeRsiCandidate(
            sample_id="hard_neg_uv",
            physics_metrics={
                "is_manifold": True,
                "scaled_jacobian_min": 0.35,
                "self_intersection_count": 0,
                "hausdorff_p95": 0.004,
                "quad_score_total": 0.84,
                "rig_stress_score": 0.82,
                "uv_bake_score": 0.55,
            },
            jev_score=0.92,
            is_anchor_sample=False,
        ),
    ]

    res = run_quadforge_rsi_round(
        round_id=1,
        primary_judge=j1,
        secondary_judge=j2,
        candidates=candidates,
        baseline_report=_base_report(),
        candidate_report=_improved_report(),
    )
    assert res.promotion is not None and res.promotion.promoted is True
    assert res.accepted_sample_ids == ["anchor_ok_1", "gen_ok_2"]
    assert res.hard_negative_sample_ids == ["hard_neg_uv"]
    assert res.track_attribution_counts.get("Track U", 0) == 1
    assert res.anchor_mix_ratio >= 0.30

    # Regression on single task + ECE > 0.05 -> writes quarantine_manifest.json & raises QualityGateError(40)
    bad_cand = _improved_report().model_copy(
        update={
            "jev_ece": 0.072,
            "per_task_scores": {"task_knee": 0.70, "task_shoulder": 0.88},
        }
    )
    q_path = tmp_path / "quarantine_manifest.json"
    with pytest.raises(QualityGateError) as exc_info:
        evaluate_recon_rsi_promotion(
            baseline=_base_report(),
            candidate=bad_cand,
            quarantine_out_path=q_path,
            raise_on_reject=True,
        )
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER
    assert q_path.is_file()
    q_data = json.loads(q_path.read_text(encoding="utf-8"))
    assert q_data["promoted"] is False
    assert any(item["scenario_id"] == "task_knee" for item in q_data["quarantine"])

    # CLI gate-promote --profile recon_tridomain works cleanly
    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    base_p.write_text(_base_report().model_dump_json(), encoding="utf-8")
    cand_p.write_text(_improved_report().model_dump_json(), encoding="utf-8")
    ns = type(
        "Args",
        (),
        {
            "profile": "recon_tridomain",
            "baseline_report": str(base_p),
            "candidate_report": str(cand_p),
            "quarantine_out": None,
            "noise_tolerance": 0.002,
            "strict": True,
        },
    )()
    cli_out = _cmd_rsi_gate_promote(ns)  # type: ignore[arg-type]
    assert cli_out["promoted"] is True
    assert cli_out["profile"] == "recon_tridomain"

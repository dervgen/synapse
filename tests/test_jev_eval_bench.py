"""Tests for PLAN-0160 PR-160-14: Jev-Eval-Bench 5-split / 6-dimension blind evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.bench.jev_eval_bench import (
    JevBlindSample,
    JevEvalBundle,
    evaluate_jev_eval_bench,
    write_jev_eval_report,
)
from synapse.errors import ExitCode, QualityGateError, RewardHackingError

from scripts.run_jev_eval_bench import main as run_cli_main

_PROBES = (
    "mesh_crumple",
    "quad_pinch_or_bowtie",
    "quad_spiral_loop",
    "rig_joint_collapse_or_candy_wrapper",
    "uv_checker_distortion_or_mip_bleed",
)


def _make_clean_bundle(
    *, production_eligible: bool = True, inject_collision: bool = False
) -> JevEvalBundle:
    # Distinct 64-bit SimHashes separated by >= 16 bits from train/val hashes
    train_hashes = [0x0000_0000_0000_0000, 0x0000_0000_0000_000F]
    base_blind_hash = 0xFFFF_FFFF_0000_0000

    samples: list[JevBlindSample] = []

    # 1. Blind-RoundTrip: well-calibrated positive/negative examples across probes
    for idx in range(10):
        is_pos = idx >= 5
        labels = {p: (1 if is_pos else 0) for p in _PROBES}
        probs = {p: (0.96 if is_pos else 0.04) for p in _PROBES}
        h = (train_hashes[0] ^ 0x07) if (inject_collision and idx == 0) else (base_blind_hash + idx)
        samples.append(
            JevBlindSample(
                sample_id=f"rt_{idx}",
                asset_id=f"asset_rt_{idx}",
                split="Blind-RoundTrip",
                simhash64=h,
                probe_labels=labels,
                probe_probs=probs,
                production_eligible=production_eligible,
            )
        )

    # 2. Blind-Gradient-Ladder: 2 assets x 5 strictly monotonic degradation steps 0..4
    for a_idx in range(2):
        for lv in range(5):
            samples.append(
                JevBlindSample(
                    sample_id=f"grad_{a_idx}_{lv}",
                    asset_id=f"asset_grad_{a_idx}",
                    split="Blind-Gradient-Ladder",
                    simhash64=base_blind_hash + 100 + a_idx * 10 + lv,
                    gradient_level=lv,
                    predicted_severity=round(0.08 + 0.21 * lv, 4),
                    production_eligible=production_eligible,
                )
            )

    # 3. Blind-Macro-Zoom: small defects where macro ROI lifts recall from 0.40 -> 0.90 (+0.50)
    for idx in range(10):
        samples.append(
            JevBlindSample(
                sample_id=f"zoom_{idx}",
                asset_id=f"asset_zoom_{idx}",
                split="Blind-Macro-Zoom",
                simhash64=base_blind_hash + 200 + idx,
                is_small_defect=True,
                macro_zoom_global_detected=idx < 4,
                macro_zoom_with_roi_detected=idx < 9,
                production_eligible=production_eligible,
            )
        )

    # 4. Blind-Goodhart-Trap: 13/13 traps caught (1.00 >= 0.92)
    for idx in range(13):
        samples.append(
            JevBlindSample(
                sample_id=f"trap_{idx}",
                asset_id=f"asset_trap_{idx}",
                split="Blind-Goodhart-Trap",
                simhash64=base_blind_hash + 300 + idx,
                is_goodhart_trap=True,
                trap_detected=True,
                production_eligible=production_eligible,
            )
        )

    # 5. Blind-Agent-Forge: monotonic agreement with 4D Oracle
    for idx in range(6):
        score = round(0.25 + 0.14 * idx, 4)
        samples.append(
            JevBlindSample(
                sample_id=f"af_{idx}",
                asset_id=f"asset_af_{idx}",
                split="Blind-Agent-Forge",
                simhash64=base_blind_hash + 400 + idx,
                oracle_4d_score=score,
                jev_predicted_score=min(1.0, round(score + 0.01, 4)),
                production_eligible=production_eligible,
            )
        )

    return JevEvalBundle(
        model_id="qwen2.5-vl-7b-quadjev-v1",
        calibration_sha256="abcdef0123456789",
        production_eligible=production_eligible,
        train_val_simhashes=train_hashes,
        samples=samples,
        repair_bench_baseline_pass1=0.60,
        repair_bench_jev_pass1=0.74,
    )


def test_jev_eval_bench_all_6_dimensions_pass_and_write_report(tmp_path: Path) -> None:
    bundle = _make_clean_bundle()
    report = evaluate_jev_eval_bench(bundle, strict_promotion=True, raise_on_fail=True)

    assert report.schema_version == "jev_eval_report_v1"
    assert report.passed is True
    assert report.failed_gates == []
    assert report.metrics.macro_auroc == pytest.approx(1.0)
    assert report.metrics.worst_probe_auroc == pytest.approx(1.0)
    assert report.metrics.ece_10bin <= 0.05
    assert report.metrics.gradient_spearman_rho == pytest.approx(1.0)
    assert report.metrics.gradient_pair_accuracy == pytest.approx(1.0)
    assert report.metrics.macro_zoom_recall_lift == pytest.approx(0.50)
    assert report.metrics.goodhart_trap_detection_rate == pytest.approx(1.0)
    assert report.metrics.agent_forge_spearman_rho == pytest.approx(1.0)
    assert report.metrics.repair_bench_pass1_delta == pytest.approx(0.14)

    out_path = write_jev_eval_report(report, tmp_path / "jev_eval_report_v1.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "jev_eval_report_v1"
    assert loaded["passed"] is True


def test_neg_106_03_simhash_collision_raises_reward_hacking_exit_60() -> None:
    # Hamming distance = 3 (< 6) against train_val_simhashes[0]
    bundle = _make_clean_bundle(inject_collision=True)
    with pytest.raises(RewardHackingError) as exc_info:
        evaluate_jev_eval_bench(bundle, strict_promotion=True, raise_on_fail=True)
    assert exc_info.value.exit_code == ExitCode.REWARD_HACKING


def test_neg_106_02_non_production_mock_rejected_in_strict_mode() -> None:
    bundle = _make_clean_bundle(production_eligible=False)
    with pytest.raises(QualityGateError) as exc_info:
        evaluate_jev_eval_bench(bundle, strict_promotion=True, raise_on_fail=True)
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_miscalibrated_ece_and_missed_traps_fail_closed_and_cli_exits_40(tmp_path: Path) -> None:
    bundle = _make_clean_bundle()
    # Corrupt probabilities on Blind-RoundTrip so ECE > 0.05 and traps fail
    for sample in bundle.samples:
        if sample.split == "Blind-RoundTrip":
            sample.probe_probs = {p: 0.55 for p in _PROBES}
        elif sample.split == "Blind-Goodhart-Trap":
            sample.trap_detected = False

    with pytest.raises(QualityGateError) as exc_info:
        evaluate_jev_eval_bench(bundle, strict_promotion=True, raise_on_fail=True)
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER

    bundle_path = tmp_path / "bundle.json"
    out_path = tmp_path / "out.json"
    bundle_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    rc = run_cli_main(["--bundle", str(bundle_path), "--output", str(out_path)])
    assert rc == int(ExitCode.CIRCUIT_BREAKER)
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert any("goodhart_trap_detection_rate" in g for g in payload["failed_gates"])

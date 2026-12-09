"""Unit tests for RFC 0106 PR-160-11 Two-Stage Visual-JEV QLoRA Trainer & Per-Probe Calibrator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from synapse.errors import ContractValidationError
from synapse.inspect.jev_critic import _logsumexp
from synapse.inspect.schemas import CalibrationProfileV1
from synapse.training.jev_calibrator import (
    DEFAULT_PRIOR_TEMP,
    calibrate_jev_probes,
    compute_auroc,
    compute_ece_10bin,
    fit_probe_temperature,
    sigmoid_stable,
)
from synapse.training.jev_trainer import (
    JevPreferenceBatchItem,
    JevTrainBatchItem,
    JevTrainConfig,
    JevTwoStageTrainer,
    build_qlora_freeze_plan,
    compute_logsumexp_delta_logit,
    compute_stage_a_loss,
    compute_stage_b_loss,
)


def test_logsumexp_delta_logit_matches_inference_and_enforces_neg_106_01() -> None:
    vocab_logits = [-4.0, -0.8, -1.2, -2.5, -2.9, -5.0]
    yes_ids = (1, 2)
    no_ids = (3, 4)
    dz = compute_logsumexp_delta_logit(vocab_logits, yes_ids, no_ids)
    expected = _logsumexp([-0.8, -1.2]) - _logsumexp([-2.5, -2.9])
    assert dz == pytest.approx(expected, rel=1e-9)

    with pytest.raises(ContractValidationError, match="NEG-106-01"):
        compute_logsumexp_delta_logit([float("nan"), -1.0], (0,), (1,))
    with pytest.raises(ContractValidationError, match="NEG-106-01"):
        compute_logsumexp_delta_logit(vocab_logits, (), (3,))


def test_qlora_freeze_plan_and_two_stage_trainer_convergence() -> None:
    cfg = JevTrainConfig(stage_a_epochs=12, stage_b_epochs=12, learning_rate=0.6)
    assert cfg.max_new_tokens == 0
    assert cfg.lora_rank == 32
    assert cfg.lora_alpha == 64

    plan = build_qlora_freeze_plan(
        [
            "visual.blocks.0.attn.qkv.weight",
            "visual.merger.mlp.0.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
        ],
        cfg,
    )
    assert plan["frozen_vision"] == ["visual.blocks.0.attn.qkv.weight"]
    assert set(plan["qlora_trainable"]) == {
        "visual.merger.mlp.0.weight",
        "model.layers.0.self_attn.q_proj.weight",
    }

    train_items = [
        JevTrainBatchItem(f"pos_{i}", "quad_pinch_or_bowtie", (1.2, 0.8), 1.0, anchor_ce_loss=0.1)
        for i in range(6)
    ] + [
        JevTrainBatchItem(f"neg_{i}", "quad_pinch_or_bowtie", (-1.1, -0.7), 0.0, anchor_ce_loss=0.1)
        for i in range(6)
    ]
    pairs = [
        JevPreferenceBatchItem(worse_features=(1.5, 1.0), better_features=(-0.8, -0.5)),
        JevPreferenceBatchItem(worse_features=(0.9, 0.6), better_features=(-1.2, -0.9)),
    ]

    trainer = JevTwoStageTrainer(cfg)
    result = trainer.train(
        train_items,
        pairs,
        val_items=train_items[:4],
        experimental_linear_baseline=True,
    )
    assert result.max_new_tokens == 0
    assert result.stage_a_losses[-1] < result.stage_a_losses[0]
    assert result.stage_b_losses[-1] < result.stage_b_losses[0]
    assert len(result.val_delta_logits["quad_pinch_or_bowtie"]) == 4

    assert compute_stage_a_loss([2.0, -2.0], [1.0, 0.0]) < 0.2
    assert compute_stage_b_loss([2.0, -2.0], [1.0, 0.0], [2.0], [-1.0]) < 0.2


def test_per_probe_temperature_calibrator_reduces_nll_and_ece_below_005(tmp_path: Path) -> None:
    # Overconfident logits (true temperature T=3.0): raw sigmoid has high ECE, calibrated ECE <= 0.05
    logits: list[float] = []
    labels: list[float] = []
    for k in range(1, 200):
        p_true = k / 200.0
        true_logit = math.log(p_true / (1.0 - p_true))
        dz = 3.0 * true_logit  # 3x overconfident!
        logits.append(dz)
        labels.append(p_true)  # Exact soft calibration target -> optimal T == 3.0, ECE -> 0

    outcome = fit_probe_temperature(logits, labels, probe_id="quad_pinch_or_bowtie")
    assert not outcome.fallback_prior
    assert 2.8 <= outcome.temperature <= 3.2
    assert outcome.nll_calibrated < outcome.nll_prior
    assert outcome.ece_calibrated <= 0.05
    assert outcome.ece_calibrated < outcome.ece_prior
    assert compute_auroc([sigmoid_stable(z / outcome.temperature) for z in logits], labels) >= 0.85

    # Small sample (<10 per class) must safely fall back to prior 1.5
    small = fit_probe_temperature([1.0, -1.0, 0.5, -0.5], [1.0, 0.0, 1.0, 0.0], probe_id="small")
    assert small.fallback_prior is True
    assert small.temperature == DEFAULT_PRIOR_TEMP

    out_json = tmp_path / "calibration_profile.json"
    report = calibrate_jev_probes(
        {"quad_pinch_or_bowtie": (logits, labels), "small_probe": ([1.0, -1.0], [1.0, 0.0])},
        model_id="qwen2.5-vl-7b-jev-v1",
        val_calib_sha256="abc123",
        output_path=out_json,
    )
    assert out_json.is_file()
    loaded = CalibrationProfileV1.model_validate(json.loads(out_json.read_text(encoding="utf-8")))
    assert loaded.probe_temperatures["quad_pinch_or_bowtie"] == pytest.approx(
        outcome.temperature, abs=1e-5
    )
    assert loaded.probe_temperatures["small_probe"] == DEFAULT_PRIOR_TEMP
    assert "small_probe" in report.fallback_prior_probes
    assert (
        compute_ece_10bin([sigmoid_stable(z / outcome.temperature) for z in logits], labels) <= 0.05
    )

"""Regression tests for PR-M94-03: Real RSI data loop, auto_fix fail-closed, QuadJev actions, and honest tracks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.cli import main as main_synapse
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    NotImplementedStageError,
)
from synapse.inspect.auto_fix import build_mesh_auto_fix_callbacks, default_mesh_auto_fix
from synapse.inspect.flywheel_exporter import RoundtripGate, run_targeted_refinement
from synapse.rl.orchestrator import RLRSIClosedLoopOrchestrator, RLRSILoopConfig
from synapse.rl.schemas import RLRolloutSample
from synapse.rsi.pair_builder import PreferencePair
from synapse.rsi.promotion_gate import (
    ReconTriDomainBenchReport,
    evaluate_recon_rsi_promotion,
)
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
)
from synapse.training.jev_trainer import (
    JevTrainBatchItem,
    JevTrainConfig,
    JevTwoStageTrainer,
)
from synapse.training.quadforge_tracks import QuadForgeTrackTrainer


def _make_bench_report(score: float, *, n: int = 10) -> Any:
    from synapse.rsi.promotion_gate import BenchReport, BenchScenarioScore

    scenarios = [
        BenchScenarioScore(
            scenario_id=f"sc_{i:02d}",
            overall=score,
            geom=score,
            temporal=score,
            style=score,
            fgpp_fidelity=score,
        )
        for i in range(n)
    ]
    return BenchReport(
        overall_score=score,
        geom_score=score,
        temporal_score=score,
        style_score=score,
        fgpp_fidelity_score=score,
        scenarios=scenarios,
    )


def test_rl_mine_pairs_unified_schema_and_feature_store_ingest_to_dpo_orchestrator(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end: mine-pairs (single schema) -> feature_store.ingest_preference_pairs_jsonl -> orchestrator(dpo) + rollback."""
    pytest.importorskip("torch")
    import torch
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

    # 1. Create real .npy clip fixtures on disk
    chosen_npy = tmp_path / "chosen.npy"
    rejected_npy = tmp_path / "rejected.npy"
    rng = np.random.default_rng(42)
    np.save(chosen_npy, rng.integers(30, 225, size=(5, 16, 16, 3), dtype=np.uint8))
    np.save(rejected_npy, rng.integers(20, 210, size=(5, 16, 16, 3), dtype=np.uint8))

    groups = [
        [
            {
                "sample_id": "s_hi",
                "prompt": "hero shot",
                "seed": 1,
                "reward": 0.92,
                "layer0_passed": True,
                "metadata": {"uri": str(chosen_npy), "license_spdx": "MIT"},
            },
            {
                "sample_id": "s_lo",
                "prompt": "hero shot",
                "seed": 2,
                "reward": 0.35,
                "layer0_passed": True,
                "metadata": {"uri": str(rejected_npy), "license_spdx": "MIT"},
            },
        ]
    ]
    golden = [
        {
            "pair_id": "gold_01",
            "prompt": "golden hero shot",
            "chosen_uri": str(chosen_npy),
            "rejected_uri": str(rejected_npy),
            "condition_key": "k0",
            "asset_id": "a0",
            "source": "golden",
            "category": "style",
            "is_golden": True,
        }
    ]
    groups_path = tmp_path / "groups.json"
    golden_path = tmp_path / "golden.json"
    out_jsonl = tmp_path / "pairs.jsonl"
    groups_path.write_text(json.dumps(groups), encoding="utf-8")
    golden_path.write_text(json.dumps(golden), encoding="utf-8")

    rc = main_synapse(
        [
            "--json",
            "rl",
            "mine-pairs",
            "--groups-json",
            str(groups_path),
            "--golden-json",
            str(golden_path),
            "--output",
            str(out_jsonl),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mined_count"] == 1
    assert payload["golden_count"] == 1
    assert payload["total_pairs"] == 2

    # Every line in JSONL must conform to unified PreferencePair schema (has chosen_uri/rejected_uri)
    lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln]
    assert len(lines) == 2
    for rec in lines:
        assert "chosen_uri" in rec and "rejected_uri" in rec

    # 2. Ingest JSONL into real paired WebDataset shards
    builder = FeatureStoreBuilder(LinearProjectionEncoder(), LinearProjectionTextEncoder())
    shard_paths, ingest_summary = builder.ingest_preference_pairs_jsonl(
        out_jsonl, tmp_path / "dpo_shards"
    )
    assert ingest_summary["ingested_pairs"] == 2
    assert ingest_summary["golden_pairs"] == 1
    assert len(shard_paths) >= 1

    # 3. Run RLRSIClosedLoopOrchestrator in mode="dpo" with real checkpoint promote & rollback
    class _TinyVideoModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(16, 16)

        def forward(self, x: Any, t: Any = None) -> Any:
            _ = t
            return self.proj(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)

    model = _TinyVideoModel()
    dpo_trainer = StatelessLoRATrainer(LoRATrainConfig(category="style", rank=4, loss_mode="dpo"))
    dpo_trainer.inject_lora(model, target_patterns=["proj"])
    dpo_trainer.freeze_backbone(model)

    orch = RLRSIClosedLoopOrchestrator(
        RLRSILoopConfig(
            category="style",
            min_scenarios=10,
            pairs_output_dir=tmp_path / "mined_out",
            checkpoints_dir=tmp_path / "ckpts",
            dpo_steps_per_round=1,
        ),
        baseline_report=_make_bench_report(0.70),
        dpo_trainer=dpo_trainer,
    )
    rollouts = [
        [
            RLRolloutSample(sample_id="r1", prompt="p", seed=1, reward=0.9, layer0_passed=True),
            RLRolloutSample(sample_id="r2", prompt="p", seed=2, reward=0.4, layer0_passed=True),
        ]
    ]
    # Round 0: PROMOTED
    r0 = orch.run_round(
        round_idx=0,
        mode="dpo",
        candidate_weights_id="cand_v1",
        candidate_report=_make_bench_report(0.80),
        rollout_groups=rollouts,
        golden_pairs=[PreferencePair.model_validate(golden[0])],
        module=model,
        dpo_shard_paths=shard_paths,
        neural_score=0.8,
        phys_geom_score=0.8,
    )
    assert r0.promoted is True
    assert r0.dpo_summary is not None and r0.dpo_summary["mode"] == "dpo"
    assert r0.mined_pairs_jsonl_path is not None and Path(r0.mined_pairs_jsonl_path).is_file()
    assert r0.active_checkpoint_path is not None and Path(r0.active_checkpoint_path).is_file()
    proj_mod: Any = model.proj
    promoted_lora_b = proj_mod.lora_B.detach().clone()

    # Round 1: REJECTED -> weights must physically roll back to Round 0 checkpoint!
    r1 = orch.run_round(
        round_idx=1,
        mode="dpo",
        candidate_weights_id="cand_v2_bad",
        candidate_report=_make_bench_report(0.50),
        module=model,
        dpo_shard_paths=shard_paths,
        neural_score=0.5,
        phys_geom_score=0.5,
    )
    assert r1.promoted is False and r1.rolled_back is True
    assert r1.active_weights_id == "cand_v1"
    assert torch.allclose(proj_mod.lora_B.detach(), promoted_lora_b)


def test_recon_rsi_promotion_gate_rejects_empty_tasks_and_non_finite() -> None:
    """evaluate_recon_rsi_promotion rejects empty per_task_scores and NaN/Inf values."""
    base_empty = ReconTriDomainBenchReport(
        round_id=0,
        s_quadflow=0.8,
        s_rig_stress=0.8,
        s_uv_bake=0.8,
        s_e2e=0.8,
        jev_macro_auroc=0.9,
        jev_ece=0.03,
        anchor_mix_ratio=0.35,
        per_task_scores={},
        adapter_bundle_sha256="12345678",
    )
    cand_empty = base_empty.model_copy(update={"round_id": 1, "s_e2e": 0.85})
    with pytest.raises(ContractValidationError, match="non-empty"):
        evaluate_recon_rsi_promotion(baseline=base_empty, candidate=cand_empty)

    base_nan = base_empty.model_copy(update={"per_task_scores": {"t1": float("nan")}})
    cand_ok = base_empty.model_copy(
        update={"round_id": 1, "s_e2e": 0.85, "per_task_scores": {"t1": 0.85}}
    )
    with pytest.raises(ContractValidationError, match="Non-finite"):
        evaluate_recon_rsi_promotion(baseline=base_nan, candidate=cand_ok)


def test_flywheel_dispatches_quadjev_actions_and_autofix_strict_fails_closed(
    tmp_path: Path,
) -> None:
    """QuadJev 3 actions dispatch cleanly (never 'skipped'); strict auto_fix fails closed."""
    dispatched: list[str] = []
    report = {
        "defects": [
            {
                "defect_id": "d1",
                "category": "quad_pinch_or_bowtie",
                "suggested_action": "mesh_edit_quad_flow",
            },
            {
                "defect_id": "d2",
                "category": "uv_checker_distortion_or_mip_bleed",
                "suggested_action": "re_cut_uv_seam",
            },
            {
                "defect_id": "d3",
                "category": "rig_joint_collapse_or_candy_wrapper",
                "suggested_action": "adjust_rig_weights",
            },
        ]
    }

    def _record_fix(_d: dict[str, Any], action: str) -> dict[str, Any]:
        dispatched.append(action)
        return {"ok": True}

    res = run_targeted_refinement(
        report=report,
        auto_fix_fn=_record_fix,
        manifold_check_fn=lambda: {
            "non_manifold_edges": 0,
            "volume_change_pct": 0.1,
            "fscore_delta": 0.01,
        },
        gate=RoundtripGate(),
    )
    assert dispatched == ["mesh_edit_quad_flow", "re_cut_uv_seam", "adjust_rig_weights"]
    assert all(item["status"] == "fixed" for item in res["defect_actions"])

    # Create a tiny valid cube .obj for auto_fix strict test + real point-cloud F-score
    cube_obj = tmp_path / "cube.obj"
    cube_obj.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3\nf 1 3 4\n",
        encoding="utf-8",
    )
    with pytest.raises(BackendUnavailableError):
        default_mesh_auto_fix(
            cube_obj,
            {"defect_id": "tex1", "category": "texture_seam"},
            tmp_path / "out",
            action="auto_inpaint_texture",
            strict=True,
        )

    _, check_fn = build_mesh_auto_fix_callbacks(cube_obj, tmp_path / "out_cb")
    check = check_fn()
    assert "fscore_1mm_before" in check and "fscore_1mm_after" in check
    assert np.isfinite(check["fscore_delta"])


def test_quadforge_and_jev_experimental_tracks_raise_exit_50_by_default() -> None:
    """Unwired 3D/VLM experimental tracks raise NotImplementedStageError(50) unless opted in."""
    pytest.importorskip("torch")
    import torch

    qf = QuadForgeTrackTrainer()
    assert qf.prepare_run_plan("a1", anchor_count=4, synthetic_count=6).recipe.experimental is True

    class _DummyTrack(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 8)

        def forward(self, x: Any) -> Any:
            return self.q_proj(x)

    with pytest.raises(NotImplementedStageError) as exc_qf:
        qf.train_track_qlora(
            "a1",
            _DummyTrack(),
            [{"inputs": torch.randn(2, 8), "targets": torch.randn(2, 8)}],
            anchor_count=4,
            synthetic_count=6,
        )
    assert exc_qf.value.exit_code == 50

    jev = JevTwoStageTrainer(JevTrainConfig())
    assert jev.config.experimental is True
    with pytest.raises(NotImplementedStageError) as exc_jev:
        jev.train([JevTrainBatchItem("s0", "quad_pinch_or_bowtie", (1.0, 0.5), 1.0)])
    assert exc_jev.value.exit_code == 50

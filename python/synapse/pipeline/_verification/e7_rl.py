"""GPU-less E1-E7 Full CPU Baseline Verification Runner on ubuntu24.

Executes real quantitative CPU/headless verification against the exported
Golden FGPP datasets (``fulgur`` Track-B & ``caelum-core`` Track-A),
``Synapse-Bench`` (50 scenarios), ``@aether//geo`` multi-view reconstruction,
and the ``SYN-RFC-0070`` RL + RSI closed loop:

- **E1**: FGPP 7-channel conditioning ablation (E1-A..E1-D), log-depth
  normalisation, and ``MockVideoAdapter`` Clean vs Defect-Injected quantitative
  metrics (``psnr_db``, ``silhouette_iou``, ``flicker_score``,
  ``temporal_warp_error``, ``depth_rmse_m``, ``normal_angular_error_deg``).
- **E2**: ACEScg intrinsic style extraction + soft-shoulder highlight rolloff
  and 16px surgical boundary ring CIE LAB matching + Laplacian blending.
- **E3**: 97-frame causal sliding window (W=97, S=64, overlap=33), sigmoid
  latent fusion, physical anchor pinning (t=0, 48, 96), and DiscontinuityDetector
  shot-cut reset.
- **E4**: WebDataset FeatureStore shard packing + round-trip verification,
  spec-compliant ``.safetensors`` weight writing + ``MultiLoRAManager`` SHA-256
  integrity/tamper checking, Gram-Schmidt orthogonalisation, and Cryptomatte
  multi-entity spatial attention mask orthogonality (0% leakage).
- **E5**: Track-B whitebox coarseness floor (>= 1500 vertices + articulated
  limbs), 50-scenario ``Synapse-Bench`` catalogue check, and live
  ``BenchPipelineRunner`` execution across a T1-T5 representative subset
  (>= 10 scenarios including ``t5_spatia_corridor_200f_memory``).
- **E6**: Multi-view Video-to-3D ``ReconPipeline`` roundtrip (preferring native
  ``@aether//geo`` when installed, fail-closed via ``--require-aether-geo``),
  verifying Clean vs Corrupted Chamfer differential ratio >= 3.0x.
- **E7**: Real ``CompositeRewardModel`` + ``AnalyticalPhysicsEvaluator`` +
  ``RewardHackingDetector`` + ``RLRSIClosedLoopOrchestrator`` over all 50
  ``Synapse-Bench`` scenarios with negative ExitCode 60 / ExitCode 61 checks.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Literal

import numpy as np

from synapse.bench import (
    list_scenarios,
)
from synapse.bench.scenario import Scenario, validate_external_license
from synapse.bridge.aether_bridge import has_aether_geo
from synapse.errors import (
    EmptyAdvantageGroupError,
    ExitCode,
    RewardHackingError,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _build_kinematic_skeleton,
    _build_non_manifold_mesh,
    _build_unit_cube_mesh,
)


def _evaluate_e7_policy_bench_report(
    scenarios: list[Scenario],
    reward_model: Any,
    phys_eval: Any,
    *,
    policy_id: str,
    base_chamfer_mm: float,
    base_iou: float,
    base_foot_slip_m: float,
    base_com_sway_m: float,
    regress_first_scenario: bool = False,
) -> Any:
    """Evaluate a policy over all 50 real Synapse-Bench scenarios via real Reward + Physics."""
    from synapse.rsi.promotion_gate import BenchReport, BenchScenarioScore

    clean_v, clean_f = _build_unit_cube_mesh()
    bad_v, bad_f = _build_non_manifold_mesh()

    scenario_scores: list[BenchScenarioScore] = []
    digest = hashlib.sha256()

    for idx, sc in enumerate(scenarios):
        # Deterministic per-scenario physical/geometric perturbation
        sc_offset = float((idx % 5) - 2) * 0.002
        is_regressed = regress_first_scenario and idx == 0

        skel = _build_kinematic_skeleton(
            num_frames=6,
            foot_slip_m_per_frame=0.05 if is_regressed else max(0.0, base_foot_slip_m),
            com_sway_m=0.35 if is_regressed else max(0.001, base_com_sway_m + abs(sc_offset)),
            floor_penetration_m=0.06 if is_regressed else 0.0,
        )
        phys_res = phys_eval.evaluate(skeleton=skel)

        cand: dict[str, Any] = {
            "sample_id": f"{policy_id}_{sc.id}",
            "vertices": bad_v if is_regressed else clean_v,
            "faces": bad_f if is_regressed else clean_f,
            "metrics": {
                "chamfer_mm": 18.0
                if is_regressed
                else max(0.3, base_chamfer_mm + sc_offset * 50.0),
                "silhouette_iou": 0.45 if is_regressed else min(0.99, base_iou - abs(sc_offset)),
                "psnr_db": 18.0 if is_regressed else (30.0 - base_chamfer_mm),
                "zmp_margin_m": float(phys_res.zmp_margin_m),
                "foot_sliding_cm": float(phys_res.foot_sliding_cm),
                "penetration_depth_cm": float(phys_res.penetration_depth_cm),
            },
        }
        bd = reward_model.evaluate(cand)

        geom_s = float(np.clip(bd.layer1_geom, 0.0, 1.0))
        tex_s = float(np.clip(bd.layer1_texture, 0.0, 1.0))
        phys_s = float(np.clip(bd.layer2_physics, 0.0, 1.0))
        fgpp_s = float(np.clip(0.5 * (geom_s + phys_s), 0.0, 1.0))
        overall_s = float(np.clip(bd.total_reward, 0.0, 1.0)) if bd.layer0_passed else 0.0

        scenario_scores.append(
            BenchScenarioScore(
                scenario_id=sc.id,
                overall=round(overall_s, 6),
                geom=round(geom_s, 6),
                temporal=round(phys_s, 6),
                style=round(tex_s, 6),
                fgpp_fidelity=round(fgpp_s, 6),
            )
        )
        digest.update(f"{sc.id}:{overall_s:.6f}:{phys_s:.6f}".encode())

    n_sc = float(len(scenario_scores))
    return BenchReport(
        overall_score=round(sum(s.overall for s in scenario_scores) / n_sc, 6),
        geom_score=round(sum(s.geom for s in scenario_scores) / n_sc, 6),
        temporal_score=round(sum(s.temporal for s in scenario_scores) / n_sc, 6),
        style_score=round(sum(s.style for s in scenario_scores) / n_sc, 6),
        fgpp_fidelity_score=round(sum(s.fgpp_fidelity for s in scenario_scores) / n_sc, 6),
        scenarios=scenario_scores,
        lora_sha256=digest.hexdigest(),
    )


def _verify_e7_rl_augmented_lora() -> dict[str, Any]:
    """Verify E7 SYN-RFC-0070 RL+RSI closed-loop with real Reward/Physics & Exit 60/61 checks."""
    from synapse.physics import AnalyticalPhysicsEvaluator
    from synapse.rl import (
        CompositeRewardConfig,
        CompositeRewardModel,
        FlowGRPOConfig,
        FlowGRPOTrainer,
        HackingDetectorConfig,
        MultiSeedVariationMiner,
        RewardHackingDetector,
        RLRolloutSample,
        RLRSIClosedLoopOrchestrator,
        RLRSILoopConfig,
        SelfPacedRewardScheduler,
    )
    from synapse.training.dataset_ingestion import (
        EXTERNAL_CORPUS_CATALOG,
        list_supported_external_sources,
    )

    # 1. Verify all 6 open-license external 3D corpora schemas & licenses (no fake allow_fallback)
    sources = list_supported_external_sources()
    assert len(sources) == 6
    catalog_asset_count = 0
    for src in sources:
        specs = EXTERNAL_CORPUS_CATALOG.get(src, ())
        assert len(specs) >= 1
        for spec in specs:
            validate_external_license(src, spec.license)
            catalog_asset_count += 1

    # 2. Real AnalyticalPhysicsEvaluator + real mesh Layer-0/1/2 CompositeRewardModel
    phys_eval = AnalyticalPhysicsEvaluator()
    good_skel = _build_kinematic_skeleton(
        num_frames=8, foot_slip_m_per_frame=0.0, com_sway_m=0.004, floor_penetration_m=0.0
    )
    bad_skel = _build_kinematic_skeleton(
        num_frames=8, foot_slip_m_per_frame=0.06, com_sway_m=0.40, floor_penetration_m=0.08
    )
    good_phys = phys_eval.evaluate(skeleton=good_skel)
    bad_phys = phys_eval.evaluate(skeleton=bad_skel)
    assert math.isfinite(good_phys.zmp_margin_m)
    assert good_phys.physics_score > bad_phys.physics_score

    geo_backend: Literal["native", "python"] = "native" if has_aether_geo() else "python"
    reward_model = CompositeRewardModel(
        CompositeRewardConfig(mode="grpo_shaped", geometry_backend=geo_backend)
    )
    clean_v, clean_f = _build_unit_cube_mesh()
    bad_v, bad_f = _build_non_manifold_mesh()

    good_bd = reward_model.evaluate(
        {
            "sample_id": "e7_real_good",
            "vertices": clean_v,
            "faces": clean_f,
            "metrics": {
                "chamfer_mm": 1.2,
                "silhouette_iou": 0.96,
                "psnr_db": 32.0,
                "zmp_margin_m": float(good_phys.zmp_margin_m),
                "foot_sliding_cm": float(good_phys.foot_sliding_cm),
                "penetration_depth_cm": float(good_phys.penetration_depth_cm),
            },
        }
    )
    bad_bd = reward_model.evaluate(
        {
            "sample_id": "e7_real_non_manifold",
            "vertices": bad_v,
            "faces": bad_f,
            "metrics": {
                "chamfer_mm": 1.2,
                "silhouette_iou": 0.96,
                "psnr_db": 32.0,
                "zmp_margin_m": float(bad_phys.zmp_margin_m),
                "foot_sliding_cm": float(bad_phys.foot_sliding_cm),
                "penetration_depth_cm": float(bad_phys.penetration_depth_cm),
            },
        }
    )
    assert good_bd.layer0_passed is True
    assert bad_bd.layer0_passed is False
    assert good_bd.total_reward > 0.0
    assert bad_bd.total_reward < 0.0
    assert good_bd.total_reward > bad_bd.total_reward

    # 3. Drive RLRSIClosedLoopOrchestrator with real 50-scenario Reward/Physics evaluations
    all_scenarios = list_scenarios()
    assert len(all_scenarios) == 50

    baseline_report = _evaluate_e7_policy_bench_report(
        all_scenarios,
        reward_model,
        phys_eval,
        policy_id="e7_baseline",
        base_chamfer_mm=4.2,
        base_iou=0.84,
        base_foot_slip_m=0.008,
        base_com_sway_m=0.025,
    )
    improved_report = _evaluate_e7_policy_bench_report(
        all_scenarios,
        reward_model,
        phys_eval,
        policy_id="e7_cand_improved",
        base_chamfer_mm=1.4,
        base_iou=0.95,
        base_foot_slip_m=0.001,
        base_com_sway_m=0.004,
    )
    regressed_report = _evaluate_e7_policy_bench_report(
        all_scenarios,
        reward_model,
        phys_eval,
        policy_id="e7_cand_regressed",
        base_chamfer_mm=1.1,
        base_iou=0.96,
        base_foot_slip_m=0.001,
        base_com_sway_m=0.003,
        regress_first_scenario=True,
    )
    assert improved_report.overall_score > baseline_report.overall_score

    orch = RLRSIClosedLoopOrchestrator(
        RLRSILoopConfig(category="motion", min_scenarios=50),
        baseline_report=baseline_report,
        active_weights_id="e7_baseline",
        scheduler=SelfPacedRewardScheduler(),
        hacking_detector=RewardHackingDetector(),
        miner=MultiSeedVariationMiner(min_margin=0.05),
    )

    promote_round = orch.run_round(
        round_idx=1,
        mode="dpo",
        candidate_weights_id="e7_cand_improved",
        candidate_report=improved_report,
        rollout_groups=[
            [
                RLRolloutSample(
                    sample_id="e7_rollout_clean",
                    prompt="bipedal walk",
                    seed=1,
                    reward=float(good_bd.total_reward),
                    layer0_passed=good_bd.layer0_passed,
                ),
                RLRolloutSample(
                    sample_id="e7_rollout_non_manifold",
                    prompt="bipedal walk",
                    seed=2,
                    reward=float(bad_bd.total_reward),
                    layer0_passed=bad_bd.layer0_passed,
                ),
            ]
        ],
        group_rewards=[float(good_bd.total_reward), float(bad_bd.total_reward)],
        neural_score=float(improved_report.overall_score),
        phys_geom_score=float(improved_report.fgpp_fidelity_score),
        layer0_pass_rate=1.0,
        motion_amplitude=0.12,
    )
    rollback_round = orch.run_round(
        round_idx=2,
        mode="dpo",
        candidate_weights_id="e7_cand_regressed",
        candidate_report=regressed_report,
        group_rewards=[float(good_bd.total_reward), float(bad_bd.total_reward)],
        neural_score=float(regressed_report.overall_score),
        phys_geom_score=float(regressed_report.fgpp_fidelity_score),
        layer0_pass_rate=0.98,
        motion_amplitude=0.12,
    )
    assert promote_round.promoted is True
    assert promote_round.mined_pair_count >= 1
    assert rollback_round.promoted is False
    assert rollback_round.rolled_back is True
    assert orch.active_weights_id == "e7_cand_improved"
    assert len(orch.quarantined_scenarios) >= 1

    # 4. Negative check A: RewardHackingError (ExitCode 60) on NaN injection & Goodhart divergence
    nan_detector = RewardHackingDetector(HackingDetectorConfig(warmup_steps=0, raise_on_halt=True))
    nan_exit_code: ExitCode | None = None
    try:
        nan_detector.observe(
            step=1,
            group_rewards=[float("nan"), 0.5],
            neural_score=0.8,
            phys_geom_score=0.7,
            layer0_pass_rate=0.9,
        )
    except RewardHackingError as exc:
        nan_exit_code = exc.exit_code
    assert nan_exit_code == ExitCode.REWARD_HACKING, (
        f"RewardHackingDetector did not raise ExitCode 60 on NaN injection (got {nan_exit_code!r})"
    )
    nan_exit_60_triggered = True

    goodhart_detector = RewardHackingDetector(
        HackingDetectorConfig(
            warmup_steps=0,
            cooldown_steps=0,
            max_consecutive_violations=2,
            raise_on_halt=True,
        )
    )
    goodhart_exit_code: ExitCode | None = None
    # Prime baseline history then inject rising neural score with collapsing L0/physics
    goodhart_detector.observe(
        step=1,
        group_rewards=[0.60, 0.40],
        neural_score=0.50,
        phys_geom_score=0.50,
        layer0_pass_rate=0.95,
    )
    goodhart_detector.observe(
        step=2,
        group_rewards=[0.62, 0.42],
        neural_score=0.52,
        phys_geom_score=0.51,
        layer0_pass_rate=0.95,
    )
    for step_i in (3, 4, 5):
        try:
            goodhart_detector.observe(
                step=step_i,
                group_rewards=[0.95, 0.70],
                neural_score=0.95,
                phys_geom_score=0.30,
                layer0_pass_rate=0.40,
            )
        except RewardHackingError as exc:
            goodhart_exit_code = exc.exit_code
            break
    assert goodhart_exit_code == ExitCode.REWARD_HACKING, (
        "RewardHackingDetector did not raise ExitCode 60 on Goodhart divergence "
        f"(got {goodhart_exit_code!r})"
    )
    goodhart_exit_60_triggered = True

    # 5. Negative check B: EmptyAdvantageGroupError (ExitCode 61) on empty GRPO rollout group
    grpo_trainer = FlowGRPOTrainer(
        config=FlowGRPOConfig(
            group_size=2,
            on_degenerate_group="raise",
            allow_proxy_candidate=True,
        ),
        reward_model=reward_model,
    )
    empty_group_exit_code: ExitCode | None = None
    try:
        grpo_trainer.score_and_normalize_advantages([], step=0)
    except EmptyAdvantageGroupError as exc:
        empty_group_exit_code = exc.exit_code
    assert empty_group_exit_code == ExitCode.EMPTY_ADVANTAGE_GROUP, (
        "FlowGRPOTrainer did not raise ExitCode 61 on empty rollout group "
        f"(got {empty_group_exit_code!r})"
    )
    empty_group_exit_61_triggered = True

    return {
        "status": "PASS",
        "external_sources": len(sources),
        "external_catalog_assets": catalog_asset_count,
        "good_physics_score": round(float(good_phys.physics_score), 6),
        "bad_physics_score": round(float(bad_phys.physics_score), 6),
        "good_reward": round(float(good_bd.total_reward), 6),
        "bad_reward": round(float(bad_bd.total_reward), 6),
        "baseline_overall_score": baseline_report.overall_score,
        "improved_overall_score": improved_report.overall_score,
        "promoted_round_ok": promote_round.promoted,
        "mined_pair_count": promote_round.mined_pair_count,
        "rollback_round_ok": rollback_round.rolled_back,
        "quarantined_scenario_count": len(orch.quarantined_scenarios),
        "active_weights_id": orch.active_weights_id,
        "nan_hacking_exit_60_verified": nan_exit_60_triggered,
        "goodhart_hacking_exit_60_verified": goodhart_exit_60_triggered,
        "empty_advantage_exit_61_verified": empty_group_exit_61_triggered,
    }

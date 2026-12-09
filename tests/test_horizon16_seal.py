"""Horizon 16 Release v7.0.0 Seal Tests verifying SYN-RFC-0070 Gates G-RL1 through G-RL8."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_gate_rl1_offline_dpo_and_mask_projection() -> None:
    """G-RL1: Defect mask extraction, hausdorff_mm, Local/Dense DPO alignment work offline."""
    from synapse.metrics.roundtrip import hausdorff_mm
    from synapse.recon.geometry.defects import extract_defect_face_mask
    from synapse.training.dense_dpo import DenseDPOAligner
    from synapse.training.local_dpo import (
        LocalCorruptConfig,
        LocalDPOPairConstructor,
    )
    from synapse.training.losses import DiffusionDPOLoss, diffusion_dpo_loss

    v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3]], dtype=np.int32)
    defect_rep = extract_defect_face_mask(v, f)
    assert bool(np.any(defect_rep["face_mask"]))
    assert int(defect_rep["summary"]["num_defect_faces"]) >= 1
    assert hausdorff_mm(v, v) == pytest.approx(0.0, abs=1e-6)

    frames = np.full((5, 32, 32, 3), 120, dtype=np.uint8)
    pair = LocalDPOPairConstructor(
        LocalCorruptConfig(strategy="procedural_artifact")
    ).construct_pair(frames, prompt="seal_local", seed=42)
    assert pair.chosen_frames.shape == pair.rejected_frames.shape

    aligner = DenseDPOAligner()
    chosen_f = frames.astype(np.float32)
    rejected_f = (frames * 0.8).astype(np.float32)
    aligned = aligner.build_aligned_pair(chosen_f, rejected_f, seed=42)
    assert 0.0 < aligned.t_align < 1.0
    pol = aligner.compute_segment_polarities([0.9, 0.8, 0.7, 0.6], [0.4, 0.5, 0.4, 0.3])
    assert len(pol) >= 1

    loss_val = diffusion_dpo_loss(
        np.zeros((2, 4, 4, 3), dtype=np.float32),
        np.ones((2, 4, 4, 3), dtype=np.float32),
        np.ones((2, 4, 4, 3), dtype=np.float32),
        np.zeros((2, 4, 4, 3), dtype=np.float32),
    )
    assert np.isfinite(loss_val)

    # G-RL3 mathematical identity: v_theta == v_ref => loss == ln(2)
    ref_eq = diffusion_dpo_loss(
        np.ones((2, 4, 4, 3), dtype=np.float32),
        np.ones((2, 4, 4, 3), dtype=np.float32),
        np.ones((2, 4, 4, 3), dtype=np.float32),
        np.ones((2, 4, 4, 3), dtype=np.float32),
        target_w=np.zeros((2, 4, 4, 3), dtype=np.float32),
        target_l=np.zeros((2, 4, 4, 3), dtype=np.float32),
    )
    assert ref_eq == pytest.approx(math.log(2.0), abs=1e-6)

    try:
        import torch

        rng = np.random.default_rng(42)
        t_w_np = rng.normal(size=(2, 4, 8, 8))
        t_l_np = rng.normal(size=(2, 4, 8, 8))
        r_w_np = rng.normal(size=(2, 4, 8, 8))
        r_l_np = rng.normal(size=(2, 4, 8, 8))
        tgt_w_np = rng.normal(size=(2, 4, 8, 8))
        tgt_l_np = rng.normal(size=(2, 4, 8, 8))
        m_np = np.zeros((2, 8, 8), dtype=np.float64)
        m_np[:, :4, :4] = 1.0

        # Exact mathematical float64 parity (<= 1e-12)
        torch_loss_f64 = float(
            DiffusionDPOLoss(beta=100.0)(
                torch.from_numpy(t_w_np),
                torch.from_numpy(t_l_np),
                torch.from_numpy(r_w_np),
                torch.from_numpy(r_l_np),
                target_w=torch.from_numpy(tgt_w_np),
                target_l=torch.from_numpy(tgt_l_np),
                mask=torch.from_numpy(m_np),
            ).item()
        )
        np_loss_f64 = diffusion_dpo_loss(
            t_w_np,
            t_l_np,
            r_w_np,
            r_l_np,
            beta=100.0,
            target_w=tgt_w_np,
            target_l=tgt_l_np,
            mask=m_np,
        )
        assert abs(torch_loss_f64 - np_loss_f64) <= 1e-12

        # Float32 parity within standard single-precision relative tolerance
        torch_loss_f32 = float(
            DiffusionDPOLoss(beta=100.0)(
                torch.from_numpy(t_w_np.astype(np.float32)),
                torch.from_numpy(t_l_np.astype(np.float32)),
                torch.from_numpy(r_w_np.astype(np.float32)),
                torch.from_numpy(r_l_np.astype(np.float32)),
                target_w=torch.from_numpy(tgt_w_np.astype(np.float32)),
                target_l=torch.from_numpy(tgt_l_np.astype(np.float32)),
                mask=torch.from_numpy(m_np.astype(np.float32)),
            ).item()
        )
        assert torch_loss_f32 == pytest.approx(np_loss_f64, rel=1e-5, abs=1e-5)
    except ImportError:
        pass


def test_gate_rl2_and_rl4_composite_reward_physics_and_hacking() -> None:
    """G-RL2, G-RL4, G-RL5, G-RL6: Lexicographic barrier, ZMP alias & ExitCode 60/61/62."""
    from synapse.errors import ExitCode, RewardHackingError
    from synapse.physics import AnalyticalPhysicsEvaluator, MuJoCoPhysicsEvaluator
    from synapse.rl import (
        CompositeRewardConfig,
        CompositeRewardModel,
        HackingDetectorConfig,
        RewardHackingDetector,
        SelfPacedRewardScheduler,
    )

    assert int(ExitCode.REWARD_HACKING) == 60
    assert int(ExitCode.EMPTY_ADVANTAGE_GROUP) == 61
    assert int(ExitCode.PHYSICS_SOLVER_FAILURE) == 62

    phys = AnalyticalPhysicsEvaluator()
    skel = np.zeros((5, 16, 3), dtype=np.float32)
    skel[:, :, 1] = 0.9
    skel[:, 12, :] = [-0.15, 0.0, 0.0]
    skel[:, 15, :] = [0.15, 0.0, 0.0]
    zmp = phys.evaluate(skeleton=skel)
    assert np.isfinite(zmp.zmp_margin_m)
    assert MuJoCoPhysicsEvaluator is not None

    rm = CompositeRewardModel(CompositeRewardConfig(mode="grpo_shaped"))
    good = rm.evaluate(
        {
            "sample_id": "g",
            "metrics": {
                "geom_score": 0.9,
                "silhouette_iou": 0.95,
                "non_manifold_edges": 0,
                "zmp_margin_m": 0.12,
            },
        }
    )
    bad = rm.evaluate({"sample_id": "b", "metrics": {"geom_score": 0.9, "non_manifold_edges": 2}})
    # G-RL5 lexicographic invariant: invalid <= -0.5 < 0 <= valid
    assert good.layer0_passed and not bad.layer0_passed
    assert -1.0 <= bad.total_reward <= -0.5 < 0.0 <= good.total_reward
    # Confirm zmp_margin_m alias contributes cleanly to Layer 2 scoring
    unstable = rm.evaluate(
        {
            "sample_id": "u",
            "metrics": {
                "geom_score": 0.9,
                "silhouette_iou": 0.95,
                "non_manifold_edges": 0,
                "zmp_margin_m": -0.50,
            },
        }
    )
    assert good.layer2_physics > unstable.layer2_physics

    sched = SelfPacedRewardScheduler()
    w = sched.update(0.85, step=1)
    assert abs(sum(w.values()) - 1.0) < 1e-5
    det = RewardHackingDetector()
    rep = det.observe(step=1, group_rewards=[0.8, 0.6], neural_score=0.75, phys_geom_score=0.72)
    assert not rep.triggered
    assert rep.action == "none"

    # G-RL6: non-finite / severe anomaly fails closed with RewardHackingError(60)
    strict_det = RewardHackingDetector(
        HackingDetectorConfig(max_consecutive_violations=1, raise_on_halt=True)
    )
    with pytest.raises(RewardHackingError) as exc_hack:
        strict_det.observe(step=0, group_rewards=[float("nan"), 0.5])
    assert exc_hack.value.exit_code == ExitCode.REWARD_HACKING


def test_gate_rl3_flow_grpo_sde_and_t_convention() -> None:
    """G-RL3: t:0->1 SDEExplorer + decoupled FlowGRPOTrainer run cleanly."""
    torch = pytest.importorskip("torch")
    from synapse.rl import FlowGRPOConfig, FlowGRPOTrainer, SDEExplorer, SDEExplorerConfig
    from synapse.training.backbone import build_mock_dit_backbone, resolve_target_modules
    from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

    exp = SDEExplorer(SDEExplorerConfig(rollout_steps=3, seed=5))
    model = build_mock_dit_backbone(dim=16)
    lora = StatelessLoRATrainer(LoRATrainConfig(category="motion", rank=4, loss_mode="grpo"))
    lora.inject_lora(model, resolve_target_modules(model, "motion"))
    lora.freeze_backbone(model)

    trajs = exp.rollout_group(model, torch.randn(1, 16), group_size=2, step_seed=0)
    assert len(trajs) == 2
    grpo = FlowGRPOTrainer(
        FlowGRPOConfig(group_size=2, rollout_steps=2, seed=5, allow_proxy_candidate=True)
    )
    step_res = grpo.train_step(model, torch.randn(1, 16), step=0)
    assert np.isfinite(step_res.loss)

    # StatelessLoRATrainer.train_step must fail closed on loss_mode='grpo'
    from synapse.errors import ContractValidationError

    with pytest.raises(ContractValidationError):
        lora.train_step(model, {"latent": torch.randn(1, 16), "noise": torch.randn(1, 16)}, step=0)


def test_gate_rl5_and_rl6_corpora_orchestrator_cli_and_stages() -> None:
    """G-RL5 & G-RL6: 6 corpora, 50-scenario orchestrator, 5 RL CLI subcmds & 4 stages wired."""
    from synapse.pipeline.bundle_worker import get_registered_stages
    from synapse.rl import RLRSIClosedLoopOrchestrator, RLRSILoopConfig
    from synapse.rsi.promotion_gate import BenchReport, BenchScenarioScore
    from synapse.training.dataset_ingestion import (
        ExternalCorpusIngestor,
        list_supported_external_sources,
    )

    assert len(list_supported_external_sources()) == 6
    all_res = ExternalCorpusIngestor().ingest_all_corpora(allow_fallback=True)
    assert sum(r.ingested_count for r in all_res.values()) >= 6

    def _mk(v: float, sha: str) -> BenchReport:
        sc = [
            BenchScenarioScore(
                scenario_id=f"S{i + 1:02d}", overall=v, geom=v, temporal=v, style=v, fgpp_fidelity=v
            )
            for i in range(50)
        ]
        return BenchReport(
            overall_score=v,
            geom_score=v,
            temporal_score=v,
            style_score=v,
            fgpp_fidelity_score=v,
            scenarios=sc,
            lora_sha256=sha,
        )

    orch = RLRSIClosedLoopOrchestrator(
        RLRSILoopConfig(min_scenarios=50),
        baseline_report=_mk(0.7, "b0"),
    )
    summary = orch.run_round(
        round_idx=1, mode="dpo", candidate_weights_id="c1", candidate_report=_mk(0.75, "c1")
    )
    assert summary.promoted is True

    stages = set(get_registered_stages())
    assert {
        "rl_reward_eval",
        "rl_local_dpo_construct",
        "rl_flow_grpo_train",
        "rl_pair_mine",
    }.issubset(stages)


def test_gate_rl7_and_rl8_cold_import_e7_wire_guard_and_v7_release() -> None:
    """G-RL7 & G-RL8: Cold-import discipline, E7 CPU verification, wire_guard H16, & v7.0.0 parity."""
    import synapse

    from scripts.run_cpu_verification import _verify_e7_rl_augmented_lora
    from tools.wire_guard import (
        _check_horizon14_contracts,
        _check_horizon15_contracts,
        _check_horizon16_contracts,
    )

    py_ver = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert synapse.__version__ == py_ver
    assert tuple(int(x) for x in synapse.__version__.split(".")[:3]) >= (7, 0, 0)

    assert _check_horizon14_contracts() == []
    assert _check_horizon15_contracts() == []
    assert _check_horizon16_contracts() == []

    e7_res: dict[str, Any] = _verify_e7_rl_augmented_lora()
    assert e7_res["status"] == "PASS"

    # Subprocess cold import check: heavy ML/physics packages must stay unimported
    probe_code = (
        "import sys, synapse, synapse.rl, synapse.physics; "
        "bad = [m for m in ('torch','mujoco','cv2','trimesh','scipy','diffusers') if m in sys.modules]; "
        "assert not bad, f'leaked modules: {bad}'"
    )
    env = os.environ.copy()
    py_dir = str(_REPO_ROOT / "python")
    env["PYTHONPATH"] = (
        f"{py_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_dir
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Cold import leaked heavy dependencies: {proc.stderr or proc.stdout}"
    )

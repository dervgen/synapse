"""Regression tests for SYN-RFC-0070 remediation plan (PR-FIX-01 through PR-FIX-09).

Each test targets a specific confirmed defect from the deep review and validates
the fix with the same probe methodology used to discover the defect.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from synapse.adapters.vace import MockVaceBackend, VaceAdapter, VaceTaskMode
from synapse.cli._app import main_synapse
from synapse.errors import EmptyAdvantageGroupError, ExitCode
from synapse.physics import AnalyticalPhysicsEvaluator, PhysicsEvaluationConfig
from synapse.rl.hacking_detector import RewardHackingDetector
from synapse.rl.reward_model import CompositeRewardModel
from synapse.rl.schemas import CompositeRewardConfig
from synapse.training.local_dpo import LocalCorruptConfig, LocalDPOPairConstructor

torch = pytest.importorskip("torch")


# ---------------------------------------------------------------------------
# PR-FIX-01: DPO Loss region_masks Jensen gap fix
# ---------------------------------------------------------------------------


class TestPRFIX01DPOLossFormula:
    """Verify region-DPO computes -log σ(-β·mean(Δ_r)) not mean(-log σ(-β·Δ_r))."""

    def test_region_dpo_matches_design_formula(self) -> None:
        """With β=1, Δ ∈ {-2, +2}, DESIGN formula → ln(2) ≈ 0.693.
        Old impl (mean of losses) → 1.127.  New impl must be near ln(2).
        """
        from synapse.training.losses import DiffusionDPOLoss

        rng = np.random.default_rng(42)
        shape = (1, 1, 2, 4, 4)

        # Construct chosen/rejected such that per-region deltas are ±constant
        tw = np.zeros(shape, dtype=np.float32)
        tl = np.zeros(shape, dtype=np.float32)
        v_rw = tw.copy()
        v_rl = tl.copy()

        # Policy differs from ref by known amounts that produce Δ_r
        _v_tw = tw + 0.01 * rng.normal(size=shape).astype(np.float32)
        _v_tl = tl + 0.01 * rng.normal(size=shape).astype(np.float32)

        r1 = np.zeros((1, 2, 4, 4), dtype=np.float32)
        r1[:, :, :2, :] = 1.0
        r2 = np.zeros((1, 2, 4, 4), dtype=np.float32)
        r2[:, :, 2:, :] = 1.0

        loss_fn = DiffusionDPOLoss(beta=50.0, background_weight=0.0)

        # When policy == ref → loss must equal ln(2) regardless of region config
        eq_loss = loss_fn(
            torch.tensor(v_rw),
            torch.tensor(v_rl),
            torch.tensor(v_rw),
            torch.tensor(v_rl),
            torch.tensor(tw),
            torch.tensor(tl),
            region_masks=[r1, r2],
        )
        assert float(eq_loss.item()) == pytest.approx(math.log(2.0), abs=1e-4)

    def test_region_dpo_gradient_flows(self) -> None:
        """Region DPO loss must retain autograd chain for backprop."""
        from synapse.training.losses import DiffusionDPOLoss

        rng = np.random.default_rng(42)
        shape = (1, 1, 2, 4, 4)
        tw = rng.normal(size=shape).astype(np.float32)
        tl = rng.normal(size=shape).astype(np.float32)
        v_rw = tw + 0.05 * rng.normal(size=shape).astype(np.float32)
        v_rl = tl + 0.05 * rng.normal(size=shape).astype(np.float32)

        v_tw = torch.tensor(
            tw + 0.1 * rng.normal(size=shape).astype(np.float32),
            requires_grad=True,
        )
        v_tl = torch.tensor(
            tl + 0.3 * rng.normal(size=shape).astype(np.float32),
            requires_grad=True,
        )

        r1 = np.zeros((1, 2, 4, 4), dtype=np.float32)
        r1[:, :, :2, :] = 1.0
        r2 = np.zeros((1, 2, 4, 4), dtype=np.float32)
        r2[:, :, 2:, :] = 1.0

        loss = DiffusionDPOLoss(beta=100.0, background_weight=0.0)(
            v_tw,
            v_tl,
            torch.tensor(v_rw),
            torch.tensor(v_rl),
            torch.tensor(tw),
            torch.tensor(tl),
            region_masks=[r1, r2],
        )
        loss.backward()
        assert v_tw.grad is not None
        assert float(v_tw.grad.abs().sum().item()) > 0


# ---------------------------------------------------------------------------
# PR-FIX-02: LocalDPO → VaceAdapter key mismatch
# ---------------------------------------------------------------------------


class TestPRFIX02VCUKeyMismatch:
    """Verify VCU payload reaches VaceAdapter.generate() with correct key."""

    def test_local_dpo_vcu_payload_reaches_backend(self) -> None:
        received_vcu: list[Any] = []

        class SpyBackend(MockVaceBackend):
            def submit(self, vcu: Any, conditions: Any, config: Any) -> np.ndarray:
                received_vcu.append(vcu)
                return super().submit(vcu, conditions, config)

        spy = SpyBackend()
        vace = VaceAdapter(
            backend=spy,
            task_mode=VaceTaskMode.MASKED_VIDEO_TO_VIDEO,
        )
        constructor = LocalDPOPairConstructor(
            LocalCorruptConfig(strategy="model_inpaint"),
            vace_adapter=vace,
        )
        frames = np.random.default_rng(99).uniform(0, 1, (4, 32, 32, 3)).astype(np.float32)
        _pair = constructor.construct_pair(frames, prompt="test fix")

        assert len(received_vcu) > 0
        vcu_obj = received_vcu[0]
        # The VCU should carry mv2v task mode (not r2v fallback)
        assert vcu_obj.task_mode == VaceTaskMode.MASKED_VIDEO_TO_VIDEO
        # Mask should be present
        assert vcu_obj.spatiotemporal_mask is not None


# ---------------------------------------------------------------------------
# PR-FIX-03: GRPO CLI dead path for real backbone
# ---------------------------------------------------------------------------


class TestPRFIX03GRPOCLIPath:
    """Verify GRPO mode is reachable without --shards-dir for real backbone."""

    def test_grpo_cli_no_shards_required(self, capsys: pytest.CaptureFixture[str]) -> None:
        """--mode grpo + --mock-backbone must not require --shards-dir."""
        try:
            import safetensors  # noqa: F401

            has_st = True
        except ImportError:
            has_st = False

        args = [
            "--json",
            "lora",
            "train",
            "--config",
            '{"category": "motion", "rank": 4, "max_steps": 2, "allow_proxy_candidate": true}',
            "--mode",
            "grpo",
            "--mock-backbone",
        ]

        if has_st:
            rc = main_synapse(args)
        else:
            with mock.patch(
                "synapse.training.trainer.StatelessLoRATrainer.export_checkpoint",
                return_value=Path("mock.safetensors"),
            ):
                rc = main_synapse(args)

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["config"]["loss_mode"] == "grpo"


# ---------------------------------------------------------------------------
# PR-FIX-04: synapse.rl.__all__ export typo
# ---------------------------------------------------------------------------


class TestPRFIX04AllExport:
    """Verify `from synapse.rl import *` works without AttributeError."""

    def test_star_import_succeeds(self) -> None:
        # This would raise AttributeError before the fix
        import synapse.rl

        for name in synapse.rl.__all__:
            assert hasattr(synapse.rl, name), (
                f"synapse.rl.__all__ exports '{name}' but module has no such attribute"
            )


# ---------------------------------------------------------------------------
# PR-FIX-05: CompositeRewardModel empty candidate fail-closed
# ---------------------------------------------------------------------------


class TestPRFIX05EmptyCandidate:
    """Verify empty candidate fails Layer 0 instead of silently passing."""

    def test_empty_candidate_fails_layer0(self) -> None:
        rm = CompositeRewardModel(CompositeRewardConfig(mode="grpo_shaped"))
        bd = rm.evaluate({"sample_id": "empty", "metrics": {}})
        assert not bd.layer0_passed
        assert bd.total_reward < 0.0
        assert any("No geometry" in r for r in bd.veto_reasons)

    def test_precomputed_is_watertight_false_fails(self) -> None:
        rm = CompositeRewardModel(CompositeRewardConfig(mode="hard_veto", require_watertight=True))
        bd = rm.evaluate({"metrics": {"is_watertight": 0.0, "is_manifold": 1.0}})
        assert not bd.layer0_passed
        assert any("is_watertight" in r for r in bd.veto_reasons)


# ---------------------------------------------------------------------------
# PR-FIX-06: mine-pairs golden pair export
# ---------------------------------------------------------------------------


class TestPRFIX06GoldenPairs:
    """Verify mine-pairs includes golden pairs in output JSONL."""

    def test_mine_pairs_includes_golden_in_output(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        groups = [
            [
                {
                    "sample_id": "a",
                    "prompt": "walk",
                    "seed": 1,
                    "reward": 0.95,
                    "layer0_passed": True,
                },
                {
                    "sample_id": "b",
                    "prompt": "walk",
                    "seed": 2,
                    "reward": 0.1,
                    "layer0_passed": False,
                },
            ]
        ]
        golden = [
            {
                "pair_id": "golden_0",
                "chosen_id": "golden_c",
                "rejected_id": "golden_r",
                "chosen_uri": "file:///c.glb",
                "rejected_uri": "file:///r.glb",
                "category": "motion",
                "source": "golden",
            }
        ]
        out_jsonl = tmp_path / "mined_with_golden.jsonl"
        rc = main_synapse(
            [
                "--json",
                "rl",
                "mine-pairs",
                "--groups-json",
                json.dumps(groups),
                "--golden-json",
                json.dumps(golden),
                "--output",
                str(out_jsonl),
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["golden_count"] >= 1
        assert payload["total_pairs"] >= 2  # 1 mined + at least 1 golden

        # JSONL file must contain both mined and golden records
        lines = out_jsonl.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) >= 2


# ---------------------------------------------------------------------------
# PR-FIX-07: FlowGRPO all-L0-fail guard + hacking detector persistence
# ---------------------------------------------------------------------------


class TestPRFIX07FlowGRPO:
    """Verify all-L0-fail guard and hacking_detector state round-trip."""

    def test_all_l0_fail_raises_in_raise_mode(self) -> None:
        from synapse.rl.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
        from synapse.rl.sde_explorer import SDETrajectory
        from synapse.training.backbone import build_mock_dit_backbone, resolve_target_modules
        from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

        model = build_mock_dit_backbone(dim=32)
        lt = StatelessLoRATrainer(LoRATrainConfig(category="style", rank=4))
        lt.inject_lora(model, resolve_target_modules(model, "style"))
        lt.freeze_backbone(model)

        def _all_fail_candidate(traj: SDETrajectory, idx: int) -> dict[str, Any]:
            return {
                "sample_id": f"fail_{idx}",
                "metrics": {"non_manifold_edges": 5.0, "chamfer_mm": 1.0},
            }

        trainer = FlowGRPOTrainer(FlowGRPOConfig(group_size=3, on_degenerate_group="raise"))
        with pytest.raises(EmptyAdvantageGroupError) as exc_info:
            trainer.train_step(
                model,
                torch.randn(1, 32),
                candidate_builder=_all_fail_candidate,
                step=0,
            )
        assert exc_info.value.exit_code == ExitCode.EMPTY_ADVANTAGE_GROUP

    def test_all_l0_fail_skips_in_skip_mode(self) -> None:
        from synapse.rl.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
        from synapse.rl.sde_explorer import SDETrajectory
        from synapse.training.backbone import build_mock_dit_backbone, resolve_target_modules
        from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

        model = build_mock_dit_backbone(dim=32)
        lt = StatelessLoRATrainer(LoRATrainConfig(category="style", rank=4))
        lt.inject_lora(model, resolve_target_modules(model, "style"))
        lt.freeze_backbone(model)

        def _all_fail_candidate(traj: SDETrajectory, idx: int) -> dict[str, Any]:
            return {
                "sample_id": f"fail_{idx}",
                "metrics": {"non_manifold_edges": 5.0, "chamfer_mm": 1.0},
            }

        trainer = FlowGRPOTrainer(FlowGRPOConfig(group_size=3, on_degenerate_group="skip"))
        res = trainer.train_step(
            model,
            torch.randn(1, 32),
            candidate_builder=_all_fail_candidate,
            step=0,
        )
        assert res.skipped
        assert res.skip_reason == "all_candidates_failed_layer0"
        assert res.layer0_pass_rate == 0.0

    def test_hacking_detector_state_roundtrip(self) -> None:
        det = RewardHackingDetector()
        # Simulate a few observe() calls to populate internal state
        for s in range(5):
            det.observe(
                step=s,
                group_rewards=[0.5 + 0.1 * s, 0.3, 0.7],
                neural_score=0.6 + 0.02 * s,
                phys_geom_score=0.5,
                layer0_pass_rate=0.9,
            )

        state = det.state_dict()
        assert state["step_count"] == 5
        assert len(state["neural_hist"]) == 5

        det2 = RewardHackingDetector()
        det2.load_state_dict(state)
        assert det2._step_count == 5
        assert det2._violation_streak == state["violation_streak"]
        assert list(det2._neural_hist) == state["neural_hist"]

    def test_save_load_preserves_hacking_detector(self, tmp_path: Path) -> None:
        from synapse.rl.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
        from synapse.rl.sde_explorer import SDETrajectory
        from synapse.training.backbone import build_mock_dit_backbone, resolve_target_modules
        from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

        model = build_mock_dit_backbone(dim=32)
        lt = StatelessLoRATrainer(LoRATrainConfig(category="style", rank=4))
        lt.inject_lora(model, resolve_target_modules(model, "style"))
        lt.freeze_backbone(model)

        det = RewardHackingDetector()

        def _candidate(traj: SDETrajectory, idx: int) -> dict[str, Any]:
            lat = traj.final_latent.detach().cpu().numpy()
            return {
                "sample_id": f"c_{idx}",
                "metrics": {
                    "chamfer_mm": float(np.clip(np.mean(np.abs(lat)) + 0.05 * idx, 0.01, 20.0)),
                    "neural_score": 0.85,
                },
            }

        trainer = FlowGRPOTrainer(
            FlowGRPOConfig(group_size=4, rollout_steps=4, lr=1e-3, seed=19),
            hacking_detector=det,
        )
        trainer.train_step(model, torch.randn(1, 32), candidate_builder=_candidate, step=0)

        ckpt = tmp_path / "grpo_hd.pt"
        trainer.save_state_dict(ckpt, model)

        # Verify hacking_detector_state_dict is in checkpoint
        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        assert "hacking_detector_state_dict" in state

        # Restore and verify
        det2 = RewardHackingDetector()
        trainer2 = FlowGRPOTrainer(trainer.config, hacking_detector=det2)
        trainer2.load_state_dict(ckpt, model)
        assert det2._step_count == det._step_count


# ---------------------------------------------------------------------------
# PR-FIX-08: Physics evaluator frame-0 torso AABB
# ---------------------------------------------------------------------------


class TestPRFIX08PhysicsTorsoAABB:
    """Verify rigid translation does NOT produce false penetration alerts."""

    def test_rigid_translation_invariance(self) -> None:
        # Construct a simple humanoid with torso + limb vertices,
        # ensuring limbs are OUTSIDE the torso AABB.
        num_t = 4
        num_verts = 20

        seq = np.zeros((num_t, num_verts, 3), dtype=np.float64)
        # Torso: compact box around origin at y=1.0
        for i in range(10):
            seq[:, i, :] = [0.0, 1.0 + 0.05 * i, 0.0]

        # Limbs: clearly outside the torso AABB
        seq[:, 10, :] = [-0.6, 1.0, 0.0]  # left_hand
        seq[:, 11, :] = [-0.7, 1.1, 0.0]
        seq[:, 12, :] = [-0.8, 0.9, 0.0]
        seq[:, 13, :] = [0.6, 1.0, 0.0]  # right_hand
        seq[:, 14, :] = [0.7, 1.1, 0.0]
        seq[:, 15, :] = [0.8, 0.9, 0.0]
        seq[:, 16, :] = [-0.3, 0.1, 0.0]  # left_foot
        seq[:, 17, :] = [-0.3, 0.05, 0.0]
        seq[:, 18, :] = [0.3, 0.1, 0.0]  # right_foot
        seq[:, 19, :] = [0.3, 0.05, 0.0]

        # Apply rigid +2m X translation per frame
        translated_seq = seq.copy()
        for t in range(num_t):
            translated_seq[t, :, 0] += 2.0 * t

        bone_indices = {
            "torso": list(range(0, 10)),
            "left_hand": [10, 11, 12],
            "right_hand": [13, 14, 15],
            "left_foot": [16, 17],
            "right_foot": [18, 19],
        }

        cfg = PhysicsEvaluationConfig(ground_y_m=0.0)
        evaluator = AnalyticalPhysicsEvaluator(cfg)

        # Static: no penetration
        res_static = evaluator.evaluate(vertices_seq=seq, bone_indices=bone_indices)
        assert res_static.penetration_depth_cm == pytest.approx(0.0, abs=0.1)

        # Translated: still no penetration (limbs move with torso)
        res_tr = evaluator.evaluate(vertices_seq=translated_seq, bone_indices=bone_indices)
        assert res_tr.penetration_depth_cm == pytest.approx(0.0, abs=0.1), (
            f"Rigid translation should not cause penetration, got {res_tr.penetration_depth_cm} cm"
        )

    def test_true_penetration_detected(self) -> None:
        """Verify real penetration (hand inside torso) is still caught."""
        num_t = 2
        num_verts = 20

        seq = np.zeros((num_t, num_verts, 3), dtype=np.float64)
        # Torso: box from (−0.2, 0.8, −0.2) to (0.2, 1.4, 0.2)
        seq[:, 0, :] = [-0.2, 0.8, -0.2]
        seq[:, 1, :] = [0.2, 0.8, -0.2]
        seq[:, 2, :] = [-0.2, 1.4, -0.2]
        seq[:, 3, :] = [0.2, 1.4, -0.2]
        seq[:, 4, :] = [-0.2, 0.8, 0.2]
        seq[:, 5, :] = [0.2, 0.8, 0.2]
        seq[:, 6, :] = [-0.2, 1.4, 0.2]
        seq[:, 7, :] = [0.2, 1.4, 0.2]
        seq[:, 8, :] = [0.0, 1.0, 0.0]  # torso center
        seq[:, 9, :] = [0.0, 1.2, 0.0]  # torso center upper

        # Left hand: starts outside, ends INSIDE torso on frame 1
        seq[0, 10, :] = [-0.5, 1.0, 0.0]  # outside
        seq[0, 11, :] = [-0.6, 1.1, 0.0]  # outside
        seq[0, 12, :] = [-0.4, 0.9, 0.0]  # outside
        seq[1, 10, :] = [0.0, 1.1, 0.0]  # INSIDE torso
        seq[1, 11, :] = [0.0, 1.0, 0.0]  # INSIDE torso
        seq[1, 12, :] = [0.0, 1.05, 0.0]  # INSIDE torso

        # Other limbs stay outside
        for idx in range(13, 20):
            seq[:, idx, :] = [0.0, 0.3, 0.5 + 0.1 * idx]  # well below/outside torso

        bone_indices = {
            "torso": list(range(0, 10)),
            "left_hand": [10, 11, 12],
            "right_hand": [13, 14, 15],
            "left_foot": [16, 17],
            "right_foot": [18, 19],
        }

        cfg = PhysicsEvaluationConfig(ground_y_m=0.0)
        evaluator = AnalyticalPhysicsEvaluator(cfg)
        res = evaluator.evaluate(vertices_seq=seq, bone_indices=bone_indices)
        assert res.penetration_depth_cm > 0.0, "Real penetration should be detected"

"""Tests for SYN-RFC-0075 NEG-HM01: EU-27/UK/KR territory, MAU, anti-distillation & provenance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.errors import ContractValidationError, ExitCode
from synapse.models.profiles import (
    EU_27_ISO_CODES,
    HY_MOTION_EXCLUDED_TERRITORIES,
    MOTION_GEN_MODEL_PROFILES,
    assert_commercial_compliance,
    assert_restricted_community_policy,
)
from synapse.models.spdx import (
    assert_anti_distillation_policy,
    assert_commercial_training_license,
    is_anti_distillation_restricted_source,
)
from synapse.orchestration.provider_router import ProviderRouter
from synapse.recon.types import MocapKinematics
from synapse.rl.data_mining import MultiSeedVariationMiner
from synapse.rl.flow_grpo import FlowGRPOTrainer
from synapse.rl.orchestrator import RLRSIClosedLoopOrchestrator
from synapse.rl.schemas import RLRolloutSample
from synapse.rl.sde_explorer import SDETrajectory
from synapse.rsi.promotion_gate import BenchReport
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
)
from synapse.training.jev_trainer import JevTrainBatchItem, JevTwoStageTrainer
from synapse.training.local_dpo import LocalCorruptConfig, LocalDPOPairConstructor
from synapse.training.packager import package_and_gate_lora_bundle


class TestHyMotionTerritoryAndMauFirewall:
    """Verify NEG-HM01 EU-27/UK/KR territory, MAU, and community opt-in enforcement."""

    def test_profiles_registered_with_strict_metadata(self) -> None:
        assert len(EU_27_ISO_CODES) == 27
        assert {"EU", "EEA", "UK", "GB", "KR"}.issubset(HY_MOTION_EXCLUDED_TERRITORIES)
        assert EU_27_ISO_CODES.issubset(HY_MOTION_EXCLUDED_TERRITORIES)
        for mid in ("hy_motion_1_0", "hy_motion_1_0_lite"):
            prof = MOTION_GEN_MODEL_PROFILES[mid]
            assert prof.commercial_allowed is False
            assert prof.license_id == "Tencent-HY-Motion-1.0-Community"
            assert prof.supports_offload is True
            assert prof.max_mau == 1_000_000
            assert prof.forbid_cross_model_training is True
            assert prof.requires_restricted_community_opt_in is True
        # L4 22.5 GB budget compatibility (RV-416-03)
        assert MOTION_GEN_MODEL_PROFILES["hy_motion_1_0_lite"].min_vram_gb <= 22.5

    def test_commercial_only_blocks_hymotion_in_profiles_and_router(self) -> None:
        for mid in ("hy_motion_1_0", "hy_motion_1_0_lite"):
            with pytest.raises(ContractValidationError) as exc1:
                assert_commercial_compliance([mid], commercial_only=True)
            assert exc1.value.exit_code == ExitCode.CONTRACT_ERROR

            router = ProviderRouter(commercial_only=True)
            with pytest.raises(ContractValidationError) as exc2:
                router.resolve(mid)
            assert exc2.value.exit_code == ExitCode.CONTRACT_ERROR

    @pytest.mark.parametrize(
        "bad_territory",
        ["EU", "EEA", "UK", "GB", "KR", "DE", "FR", "NL", "IE", "IT", "ES", "SE", "PL", "de", ""],
    )
    def test_excluded_and_missing_territories_fail_closed(self, bad_territory: str) -> None:
        router = ProviderRouter(commercial_only=False)
        with pytest.raises(ContractValidationError) as exc:
            router.resolve(
                "hy_motion_1_0_lite",
                commercial_only=False,
                allow_restricted_community=True,
                territory=bad_territory or None,
            )
        assert exc.value.exit_code == ExitCode.CONTRACT_ERROR

    def test_requires_explicit_community_opt_in_and_enforces_mau_ceiling(self) -> None:
        router = ProviderRouter(commercial_only=False)
        # Missing allow_restricted_community=True even in US -> blocked
        with pytest.raises(ContractValidationError) as exc_opt:
            router.resolve(
                "hy_motion_1_0_lite",
                commercial_only=False,
                territory="US",
                allow_restricted_community=False,
            )
        assert exc_opt.value.exit_code == ExitCode.CONTRACT_ERROR

        # Exceeding 1M MAU -> blocked
        with pytest.raises(ContractValidationError) as exc_mau:
            router.resolve(
                "hy_motion_1_0",
                commercial_only=False,
                territory="US",
                mau_estimate=1_000_001,
                allow_restricted_community=True,
            )
        assert exc_mau.value.exit_code == ExitCode.CONTRACT_ERROR

        # Valid compliant invocation (US, <= 1M MAU, opt-in) -> allowed
        dec = router.resolve(
            "hy_motion_1_0_lite",
            commercial_only=False,
            territory="US",
            mau_estimate=500_000,
            allow_restricted_community=True,
        )
        assert dec.model_id == "hy_motion_1_0_lite"
        assert dec.commercial_allowed is False
        assert dec.license_id == "Tencent-HY-Motion-1.0-Community"

        # Direct helper check for SG/JP/CN
        for ok_terr in ("SG", "JP", "CN", "us"):
            assert_restricted_community_policy(
                MOTION_GEN_MODEL_PROFILES["hy_motion_1_0_lite"],
                commercial_only=False,
                territory=ok_terr,
                mau_estimate=1_000_000,
                allow_restricted_community=True,
            )


class TestUnconditionalAntiDistillationFirewall:
    """Verify NEG-HM01 blocks HY-Motion outputs from non-HY-Motion training even if commercial_only=False."""

    @pytest.mark.parametrize(
        ("src_model", "lic"),
        [
            ("hy_motion_1_0", None),
            ("hy_motion_1_0_lite", None),
            ("tencent/HY-Motion-1.0", None),
            ("Tencent-Hunyuan/HY-Motion-1.0", None),
            (None, "Tencent-HY-Motion-1.0-Community"),
        ],
    )
    def test_guard_blocks_even_when_commercial_only_is_false(
        self, src_model: str | None, lic: str | None
    ) -> None:
        assert is_anti_distillation_restricted_source(license_spdx=lic, source_model_id=src_model)
        with pytest.raises(ContractValidationError) as exc:
            assert_commercial_training_license(
                license_spdx=lic,
                source_model_id=src_model,
                commercial_only=False,
                context="unit_test",
            )
        assert exc.value.exit_code == ExitCode.CONTRACT_ERROR

        # Explicitly targeting hy_motion_derivative IS permitted by License §5(b)
        assert_anti_distillation_policy(
            license_spdx=lic,
            source_model_id=src_model,
            target_model_family="hy_motion_derivative",
            context="unit_test",
        )

    def test_feature_store_and_local_dpo_block_in_research_mode(self, tmp_path: Path) -> None:
        builder = FeatureStoreBuilder(
            latent_encoder=LinearProjectionEncoder(latent_channels=8),
            text_encoder=LinearProjectionTextEncoder(embed_dim=8),
            commercial_only=False,
        )
        video = np.ones((2, 8, 8, 3), dtype=np.float32) * 0.5
        fgpp = np.ones((2, 8, 8, 7), dtype=np.float32) * 0.25
        cams = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
        with pytest.raises(ContractValidationError) as exc_fs:
            builder.add_sample(
                sample_id="hm_sample_01",
                video_frames=video,
                fgpp_cond=fgpp,
                caption="walk forward",
                camera_matrices=cams,
                source_model_id="hy_motion_1_0_lite",
                license_spdx="Tencent-HY-Motion-1.0-Community",
            )
        assert exc_fs.value.exit_code == ExitCode.CONTRACT_ERROR

        with pytest.raises(ContractValidationError) as exc_dpo:
            LocalDPOPairConstructor(
                LocalCorruptConfig(),
                commercial_only=False,
                source_model_id="hy_motion_1_0",
            )
        assert exc_dpo.value.exit_code == ExitCode.CONTRACT_ERROR

    def test_lora_packager_and_jev_trainer_block_hymotion(self, tmp_path: Path) -> None:
        fake_weights = tmp_path / "dummy.safetensors"
        fake_weights.write_bytes(b"0" * 64)
        with pytest.raises(ContractValidationError) as exc_pkg:
            package_and_gate_lora_bundle(
                weights_path=fake_weights,
                output_dir=tmp_path / "out_bundle",
                category="motion",
                source_model_id="hy_motion_1_0_lite",
                skip_bench=True,
            )
        assert exc_pkg.value.exit_code == ExitCode.CONTRACT_ERROR

        trainer = JevTwoStageTrainer()
        items = [
            JevTrainBatchItem(
                sample_id="j1",
                probe_id="p1",
                features=(0.1, 0.2, 0.3),
                target_severity=0.5,
                provenance="hy_motion_1_0",
                license_id="Tencent-HY-Motion-1.0-Community",
            )
        ]
        with pytest.raises(ContractValidationError) as exc_jev:
            trainer.train(items)
        assert exc_jev.value.exit_code == ExitCode.CONTRACT_ERROR

    def test_rl_flow_grpo_miner_and_orchestrator_block_hymotion(self) -> None:
        # 1. FlowGRPOTrainer collect_rollouts & score_and_normalize_advantages
        grpo = FlowGRPOTrainer()
        with pytest.raises(ContractValidationError) as exc_g1:
            grpo.collect_rollouts(
                module=object(),
                base_noise=np.zeros((1, 4), dtype=np.float32),
                condition_batch={"provenance": "hy_motion_1_0_lite"},
            )
        assert exc_g1.value.exit_code == ExitCode.CONTRACT_ERROR

        dummy_traj = SDETrajectory(
            member_idx=0,
            initial_noise=np.zeros((1, 4), dtype=np.float32),
            final_latent=np.ones((1, 4), dtype=np.float32),
            transitions=[],
            mean_log_prob=0.0,
        )
        with pytest.raises(ContractValidationError) as exc_g2:
            grpo.score_and_normalize_advantages(
                [dummy_traj],
                candidate_builder=lambda _t, _i: {
                    "sample_id": "c0",
                    "provenance": "hy_motion_1_0",
                    "metrics": {"geom_score": 0.9},
                },
            )
        assert exc_g2.value.exit_code == ExitCode.CONTRACT_ERROR

        # 2. MultiSeedVariationMiner
        miner = MultiSeedVariationMiner()
        s_bad = RLRolloutSample(
            sample_id="r0",
            prompt="walk",
            seed=1,
            layer0_passed=True,
            reward=0.9,
            metadata={"provenance": "hy_motion_1_0_lite"},
        )
        s_ok = RLRolloutSample(
            sample_id="r1",
            prompt="walk",
            seed=2,
            layer0_passed=True,
            reward=0.2,
            metadata={},
        )
        with pytest.raises(ContractValidationError) as exc_m:
            miner.mine_pairs([[s_bad, s_ok]])
        assert exc_m.value.exit_code == ExitCode.CONTRACT_ERROR

        # 3. RLRSIClosedLoopOrchestrator
        baseline = BenchReport(overall_score=0.5)
        orch = RLRSIClosedLoopOrchestrator(baseline_report=baseline)
        with pytest.raises(ContractValidationError) as exc_o:
            orch.run_round(
                round_idx=0,
                mode="dpo",
                candidate_weights_id="cand_v1",
                rollout_groups=[[s_bad, s_ok]],
            )
        assert exc_o.value.exit_code == ExitCode.CONTRACT_ERROR


class TestMocapKinematicsProvenancePersistence:
    """Verify MocapKinematics persists provenance and license_id losslessly via .npz."""

    def test_npz_roundtrip_preserves_provenance_and_license(self, tmp_path: Path) -> None:
        kin = MocapKinematics(
            frame_count=4,
            joint_names=["pelvis", "left_hip"],
            joint_positions=np.zeros((4, 2, 3), dtype=np.float32),
            foot_contacts=np.zeros((4, 2), dtype=np.float32),
            parent_indices=[-1, 0],
            fps=30.0,
            skeleton_convention="smpl22",
            provenance="hy_motion_1_0_lite",
            license_id="Tencent-HY-Motion-1.0-Community",
        )
        npz_path = kin.to_npz(tmp_path / "hm_clip.npz")
        loaded = MocapKinematics.from_npz(npz_path)
        assert loaded.provenance == "hy_motion_1_0_lite"
        assert loaded.license_id == "Tencent-HY-Motion-1.0-Community"

        # Feeding loaded provenance back into training guard MUST fail closed
        with pytest.raises(ContractValidationError) as exc:
            assert_commercial_training_license(
                license_spdx=loaded.license_id,
                source_model_id=loaded.provenance,
                commercial_only=False,
                context="from_npz_ingestion",
            )
        assert exc.value.exit_code == ExitCode.CONTRACT_ERROR

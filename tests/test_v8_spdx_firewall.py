# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""NEG-V8-02 single-SSOT SPDX & commercial/anti-distillation firewall tests (PLAN-M92-M96 PR-M92-02)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import AdapterMetadata, BaseServingAdapter, build_default_adapters
from dervgen_serving.server import ServingEngine
from synapse.bench.scenario import ALLOWED_EXTERNAL_LICENSES
from synapse.couture.bench import COMMERCIAL_SAFE_SPDX_IDS
from synapse.errors import ContractValidationError, ExitCode
from synapse.mocap.mocap_library import COMMERCIAL_MOCAP_LICENSES
from synapse.models.profiles import (
    COMMERCIAL_SAFE_ALTERNATIVE_PROFILES,
    DOMAIN_AND_LEGACY_MODEL_PROFILES,
    assert_commercial_compliance,
)
from synapse.models.spdx import (
    COMMERCIAL_SPDX_ALLOWLIST,
    assert_commercial_training_license,
    is_commercial_spdx_license,
)
from synapse.models.spdx import (
    COMMERCIAL_SPDX_ALLOWLIST as GUARD_ALLOWLIST,
)
from synapse.recon.domains.base import ALLOWED_COMMERCIAL_SPDX
from synapse.recon.donor_probe_router import COMMERCIAL_SAFE_SPDX
from synapse.rl.data_mining import MultiSeedVariationMiner
from synapse.rl.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
from synapse.rl.schemas import RLRolloutSample
from synapse.training.backbone import prepare_lora_training_batch
from synapse.training.jev_trainer import JevTrainBatchItem, JevTrainConfig, JevTwoStageTrainer
from synapse.training.packager import package_and_gate_lora_bundle
from synapse.training.quad_corpus_ingestor import (
    COMMERCIAL_SPDX_ALLOWLIST as QUAD_ALLOWLIST,
)
from synapse.training.quadforge_tracks import (
    QUADFORGE_TRACK_RECIPES,
    validate_track_commercial_safety,
)


def test_neg_v8_02_single_ssot_spdx_allowlist_across_all_modules() -> None:
    """All 7 consumer modules derive their commercial SPDX allowlist from synapse.models.spdx."""
    assert GUARD_ALLOWLIST is COMMERCIAL_SPDX_ALLOWLIST
    assert QUAD_ALLOWLIST is COMMERCIAL_SPDX_ALLOWLIST
    assert ALLOWED_COMMERCIAL_SPDX is COMMERCIAL_SPDX_ALLOWLIST
    assert COMMERCIAL_SPDX_ALLOWLIST.issubset(ALLOWED_EXTERNAL_LICENSES)
    assert COMMERCIAL_SPDX_ALLOWLIST.issubset(COMMERCIAL_SAFE_SPDX_IDS)
    assert COMMERCIAL_SPDX_ALLOWLIST.issubset(COMMERCIAL_SAFE_SPDX)
    assert {s.lower() for s in COMMERCIAL_SPDX_ALLOWLIST} == COMMERCIAL_MOCAP_LICENSES

    assert is_commercial_spdx_license("Apache-2.0") is True
    assert is_commercial_spdx_license("CC-BY-NC-4.0") is False
    assert is_commercial_spdx_license("GPL-3.0") is False


def test_neg_v8_02_unlabeled_sample_fails_closed_under_commercial_only() -> None:
    """NEG-V8-02: missing license_spdx fails closed (ExitCode 10) under default commercial_only=True."""
    with pytest.raises(ContractValidationError) as exc_info:
        assert_commercial_training_license(license_spdx=None, commercial_only=True)
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ContractValidationError) as exc_empty:
        assert_commercial_training_license(license_spdx="   ", commercial_only=True)
    assert exc_empty.value.exit_code == ExitCode.CONTRACT_ERROR

    # Explicit commercial_only=False still allows unlabeled research runs unless anti-distillation trips
    assert_commercial_training_license(license_spdx=None, commercial_only=False)


def test_neg_v8_02_models_profiles_covers_domain_and_legacy_models() -> None:
    """assert_commercial_compliance covers 100% of merged Studio + FaceTex + MotionGen + Domain/Legacy profiles."""
    assert "wham_comm" in COMMERCIAL_SAFE_ALTERNATIVE_PROFILES
    assert "gvhmr" in DOMAIN_AND_LEGACY_MODEL_PROFILES
    assert "hairstep_strand_v1" in DOMAIN_AND_LEGACY_MODEL_PROFILES

    # Commercial-safe legacy/domain models pass
    assert_commercial_compliance(["sam2", "wham_comm", "delight_open", "trellis2"])

    # Non-commercial legacy/domain models fail with ExitCode 10
    for nc_model in (
        "wham",
        "multi_hmr",
        "buddi",
        "gvhmr",
        "hamer",
        "smirk",
        "decloth",
        "hairstep_strand_v1",
        "hunyuan3d_part",
    ):
        with pytest.raises(ContractValidationError) as exc_info:
            assert_commercial_compliance([nc_model], commercial_only=True)
        assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR


def test_neg_v8_02_all_non_commercial_serving_adapters_enforce_firewall(tmp_path: Path) -> None:
    """Every commercial_allowed=False adapter MUST have enforce_commercial_firewall=True."""
    adapters = build_default_adapters(cas_dir=tmp_path / "cas", allow_mock=True)
    nc_adapters = [adp for adp in adapters.values() if not adp.commercial_allowed]
    assert len(nc_adapters) >= 13
    for adp in nc_adapters:
        assert adp.enforce_commercial_firewall is True, (
            f"Adapter '{adp.meta.service_name}' has commercial_allowed=False but "
            "enforce_commercial_firewall=False!"
        )

    # Startup/registration invariant rejects rogue NC adapter that disables enforce_commercial_firewall
    class _RogueNCAdapter(BaseServingAdapter):
        meta = AdapterMetadata(
            service_name="rogue_nc",
            model_repo="rogue/nc",
            role="test",
            min_vram_gb=1,
        )
        commercial_allowed = False
        enforce_commercial_firewall = False

        def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
            return {}

        def _infer_synthetic(
            self, inputs: dict[str, Any], params: dict[str, Any]
        ) -> dict[str, Any]:
            return {}

    rogue = _RogueNCAdapter(cas_dir=tmp_path / "cas", allow_mock=True)
    rogue.enforce_commercial_firewall = False
    with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_FIREWALL_DISABLED"):
        ServingEngine(adapters={"rogue_nc": rogue}, cas_dir=tmp_path / "cas", allow_mock=True)


def test_neg_v8_02_prepare_lora_training_batch_propagates_shard_license_and_provenance() -> None:
    """prepare_lora_training_batch propagates license_spdx & source_model_id from shard meta."""

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.ndim = arr.ndim

        def unsqueeze(self, axis: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self.arr, axis=axis))

    class _FakeTorch:
        float32 = np.float32

        @staticmethod
        def as_tensor(x: Any, dtype: Any = None) -> _FakeTensor:
            return _FakeTensor(np.asarray(x, dtype=dtype or np.float32))

        @staticmethod
        def randn_like(t: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.zeros_like(t.arr))

    sample = {
        "latent": np.zeros((4, 4), dtype=np.float32),
        "meta": {
            "license_spdx": "CC-BY-NC-4.0",
            "source_model_id": "hy_motion_1_0",
            "provenance": "nano_banana_3_web",
        },
    }
    batch = prepare_lora_training_batch(sample, _FakeTorch())
    assert batch["license_spdx"] == "CC-BY-NC-4.0"
    assert batch["source_model_id"] == "hy_motion_1_0"
    assert batch["provenance"] == "nano_banana_3_web"
    assert batch["meta"]["license_spdx"] == "CC-BY-NC-4.0"

    # Passing propagated fields into commercial license guard MUST fail closed (ExitCode 10)
    with pytest.raises(ContractValidationError) as exc_info:
        assert_commercial_training_license(
            license_spdx=batch["license_spdx"],
            source_model_id=batch["source_model_id"],
            commercial_only=True,
        )
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR


def test_neg_v8_02_rl_and_training_entrypoints_block_non_commercial_spdx(tmp_path: Path) -> None:
    """FlowGRPOTrainer, MultiSeedVariationMiner, JevTwoStageTrainer, packager & QuadForge block NC SPDX."""
    # 1. FlowGRPOTrainer blocks CC-BY-NC-4.0 & gvhmr on collect_rollouts
    grpo = FlowGRPOTrainer(config=FlowGRPOConfig(group_size=2, allow_proxy_candidate=True))
    for bad_batch in (
        {"license_spdx": "CC-BY-NC-4.0"},
        {"source_model_id": "gvhmr_motion"},
        {"provenance": "nano_banana_3_web"},
        {"source_model_id": "hy_motion_1_0"},
    ):
        with pytest.raises(ContractValidationError) as exc_grpo:
            grpo.collect_rollouts(object(), None, condition_batch=bad_batch, step=0)
        assert exc_grpo.value.exit_code == ExitCode.CONTRACT_ERROR

    # 2. MultiSeedVariationMiner blocks CC-BY-NC-4.0
    miner = MultiSeedVariationMiner()
    bad_sample = RLRolloutSample(
        sample_id="s1",
        prompt="walk",
        seed=1,
        reward=0.9,
        layer0_passed=True,
        metadata={"license_spdx": "CC-BY-NC-4.0"},
    )
    with pytest.raises(ContractValidationError) as exc_miner:
        miner.mine_pairs([[bad_sample]])
    assert exc_miner.value.exit_code == ExitCode.CONTRACT_ERROR

    # 3. JevTwoStageTrainer blocks CC-BY-NC-4.0
    jev = JevTwoStageTrainer(JevTrainConfig())
    bad_item = JevTrainBatchItem(
        sample_id="j1",
        probe_id="surface_noise",
        features=(0.1, 0.2),
        target_severity=1.0,
        license_id="CC-BY-NC-4.0",
        provenance="gvhmr",
    )
    with pytest.raises(ContractValidationError) as exc_jev:
        jev.train([bad_item])
    assert exc_jev.value.exit_code == ExitCode.CONTRACT_ERROR

    # 4. package_and_gate_lora_bundle blocks CC-BY-NC-4.0 & gvhmr
    weights = tmp_path / "lora.safetensors"
    weights.write_bytes(b"weights")
    with pytest.raises(ContractValidationError) as exc_pkg:
        package_and_gate_lora_bundle(
            weights_path=weights,
            output_dir=tmp_path / "bundle",
            license_spdx="CC-BY-NC-4.0",
            skip_bench=True,
        )
    assert exc_pkg.value.exit_code == ExitCode.CONTRACT_ERROR

    # 5. QuadForge tracks block anti-distillation sources even on Tier-R
    recipe = QUADFORGE_TRACK_RECIPES["a1"]
    with pytest.raises(ContractValidationError) as exc_qf:
        validate_track_commercial_safety(
            recipe, target_tier="Tier-R", base_model_override="hy_motion_1_0"
        )
    assert exc_qf.value.exit_code == ExitCode.CONTRACT_ERROR

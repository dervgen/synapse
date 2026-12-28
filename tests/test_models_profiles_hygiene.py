# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0236 / PR-M106-04 model registry hygiene and service-name parity tests (NEG-M106-04)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from dervgen_serving.adapters import build_default_adapters
from dervgen_serving.server import ServingEngine
from synapse.bridge._foundary_models import MockFoundaryTransport
from synapse.errors import (
    AntiDistillationViolationError,
    ContractValidationError,
    ExitCode,
)
from synapse.models.profiles import (
    DOMAIN_AND_LEGACY_MODEL_PROFILES,
    MOTION_GEN_MODEL_PROFILES,
    STUDIO_MODEL_PROFILES,
    assert_commercial_compliance,
)
from synapse.models.spdx import (
    assert_commercial_training_license,
    assert_sidecar_training_allowed,
)
from synapse.orchestration.provider_router import CLOUD_CLOSED_PROVIDERS, ProviderRouter
from synapse.recon.domains.orchestrator import _resolve_domain_serving_endpoint
from synapse.training.quadforge_tracks import QUADFORGE_TRACK_RECIPES

_REPO_ROOT = Path(__file__).resolve().parent.parent

_BLACKLISTED_401_REPOS: tuple[str, ...] = (
    "microsoft/TRELLIS.2-large",
    "Tencent-Hunyuan/HY-Motion-1.0",
    "Wan-AI/Wan4-Open",
    "nvidia/DiffusionRenderer",
    "nvidia/DiffusionRenderer-Cosmos-7B",
    "buaacyw/MeshAnythingV2",
)


def test_neg_m106_04_zero_401_repo_ids_and_zero_orphan_services() -> None:
    """NEG-M106-04: Registry files contain 0 HTTP-401 repo IDs and 0 retired/orphan services."""
    for rel in (
        "python/synapse/models/profiles.py",
        "python/synapse/models/_plan0236_profiles.py",
        "python/synapse/training/quadforge_tracks.py",
        "workenv/google-colab/models.json",
    ):
        text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        for bad_repo in _BLACKLISTED_401_REPOS:
            assert bad_repo not in text, f"Blacklisted 401 repo {bad_repo!r} remains in {rel}"

    assert STUDIO_MODEL_PROFILES["trellis2"].model_repo == "microsoft/TRELLIS.2-4B"
    assert STUDIO_MODEL_PROFILES["wan4_open"].model_repo == "Wan-AI/Wan2.1-T2V-14B"
    assert (
        STUDIO_MODEL_PROFILES["diffusion_renderer"].model_repo
        == "nvidia/Diffusion_Renderer_Inverse_Cosmos_7B"
    )
    assert (
        DOMAIN_AND_LEGACY_MODEL_PROFILES["diffusion_renderer_cosmos_7b"].model_repo
        == "nvidia/Diffusion_Renderer_Inverse_Cosmos_7B"
    )
    assert (
        DOMAIN_AND_LEGACY_MODEL_PROFILES["meshanything_v2"].model_repo == "VAST-AI/MeshAnythingV2"
    )
    assert MOTION_GEN_MODEL_PROFILES["hy_motion_1_0"].model_repo == "tencent/HY-Motion-1.0"
    assert MOTION_GEN_MODEL_PROFILES["hy_motion_1_0_lite"].model_repo == "tencent/HY-Motion-1.0"
    assert QUADFORGE_TRACK_RECIPES["a2"].base_model_id == "microsoft/TRELLIS.2-4B"

    # Retired cotracker3 removed from Foundary catalog
    recipes = MockFoundaryTransport().list_serving_recipes(rfc="RFC-0060")
    assert "cotracker3" not in {str(r["id"]) for r in recipes}

    # Orphan hair_strand_comm replaced by canonical registered couture_synth
    orch_src = (_REPO_ROOT / "python/synapse/recon/domains/orchestrator.py").read_text(
        encoding="utf-8"
    )
    assert "hair_strand_comm" not in orch_src
    registered = set(build_default_adapters().keys())
    _, svc_comm = _resolve_domain_serving_endpoint("http://127.0.0.1:8080", "hair_groom_strand")
    assert svc_comm == "couture_synth"
    assert svc_comm in registered

    # models.json bumped to v2.0.0 with commercial vs Track-R separation
    catalog = json.loads((_REPO_ROOT / "workenv/google-colab/models.json").read_text("utf-8"))
    assert catalog["version"] == "2.0.0"
    by_id = {m.get("id"): m for m in catalog["required_models"] if m.get("id")}
    assert by_id["trellis2_4b"]["commercial_allowed"] is True
    assert by_id["hy_motion_1_0"]["commercial_allowed"] is False
    assert by_id["hy_motion_1_0"]["track"] == "track_r_non_commercial"


def test_neg_0236_02_track_r_isolation_blocks_wham_multi_hmr_buddi_with_exit_10(
    tmp_path: Path,
) -> None:
    """NEG-0236-02: wham, multi_hmr, and buddi stay Track-R NC (ExitCode 10 / HTTP 403)."""
    router = ProviderRouter(commercial_only=True)
    engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=True, commercial_only=True)
    try:
        for track_r_id in ("wham", "multi_hmr", "buddi"):
            prof = DOMAIN_AND_LEGACY_MODEL_PROFILES[track_r_id]
            assert prof.commercial_allowed is False

            with pytest.raises(ContractValidationError) as exc_comp:
                assert_commercial_compliance([track_r_id], commercial_only=True)
            assert exc_comp.value.exit_code == ExitCode.CONTRACT_ERROR

            with pytest.raises(ContractValidationError) as exc_train:
                assert_commercial_training_license(
                    license_spdx="Apache-2.0",
                    source_model_id=track_r_id,
                    commercial_only=True,
                )
            assert exc_train.value.exit_code == ExitCode.CONTRACT_ERROR

            with pytest.raises(ContractValidationError) as exc_route:
                router.resolve(track_r_id)
            assert exc_route.value.exit_code == ExitCode.CONTRACT_ERROR

            code, resp = engine.infer(track_r_id, {"inputs": {}, "params": {}})
            assert code == 403, f"Expected HTTP 403 for {track_r_id}, got {code}: {resp}"
            assert resp["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
            assert resp["exit_code"] == int(ExitCode.CONTRACT_ERROR)
    finally:
        engine.close()


def test_neg_0236_04_wave2_cloud_zero_gpu_anti_distillation_and_minimax_track_r() -> None:
    """NEG-0236-04: qwen4-max/minimax-m4 enforce 0-GPU & Exit 42; MiniMax Track-R blocks comm."""
    router = ProviderRouter(commercial_only=True)

    # 1. Closed Cloud-HTTP providers allocate 0 GPUs, block require_gpu_slot=True (Exit 10),
    #    and unconditionally block training/distillation with ExitCode 42 (even in research mode).
    for cloud_id in ("qwen4-max", "minimax-m4"):
        assert cloud_id in CLOUD_CLOSED_PROVIDERS
        dec = router.resolve(cloud_id, require_gpu_slot=False)
        assert dec.execution_plane == "cloud_http"
        assert dec.gpu_slots_allocated == 0
        assert dec.min_vram_gb == 0.0
        assert dec.commercial_allowed is True
        assert dec.endpoint_hint == "env:DERVGEN_AI_GATEWAY_URL"

        with pytest.raises(ContractValidationError) as exc_gpu:
            router.resolve(cloud_id, require_gpu_slot=True)
        assert exc_gpu.value.exit_code == ExitCode.CONTRACT_ERROR

        with pytest.raises(AntiDistillationViolationError) as exc_distill:
            assert_commercial_training_license(
                license_spdx="Apache-2.0",
                source_model_id=cloud_id,
                commercial_only=False,
            )
        assert exc_distill.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION

        with pytest.raises(AntiDistillationViolationError) as exc_sidecar:
            assert_sidecar_training_allowed({"source_provider": cloud_id})
        assert exc_sidecar.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION

    # 2. MiniMax-Community open-weight models stay strictly in Track-R (commercial_allowed=False).
    for nc_id in (
        "minimax_m3",
        "minimax_m3_1_flash",
        "minimax_h3",
        "minimax_h3_image",
        "minimax-m3",
        "minimax-m3.1-flash",
        "minimax-h3",
        "minimax-h3-image",
    ):
        with pytest.raises(ContractValidationError) as exc_comp:
            assert_commercial_compliance([nc_id], commercial_only=True)
        assert exc_comp.value.exit_code == ExitCode.CONTRACT_ERROR

        with pytest.raises(ContractValidationError) as exc_route:
            router.resolve(nc_id)
        assert exc_route.value.exit_code == ExitCode.CONTRACT_ERROR

        with pytest.raises(ContractValidationError) as exc_train:
            assert_commercial_training_license(
                license_spdx="Apache-2.0",
                source_model_id=nc_id,
                commercial_only=True,
            )
        assert exc_train.value.exit_code == ExitCode.CONTRACT_ERROR

    # 3. Commercial Wave 2 open-weight profiles resolve cleanly on foundary_gpu.
    for comm_id in (
        "qwen4_35b_a3b",
        "qwen4_35b_a3b_fp8",
        "qwen4-35b-a3b-fp8",
        "qwen3_vl_8b",
        "qwen3_vl_30b_a3b",
        "deepseek_v4_1_flash",
        "deepseek-v4.1-flash",
        "deepseek_v4_flash_vision_exp",
        "deepseek_v4_pro",
        "deepseek_ocr_2",
        "wan2_2_ti2v_5b",
        "wan2_2_t2v_a14b",
        "wan2_2_i2v_a14b",
        "wan2_2_s2v_14b",
        "wan2_2_animate_2_14b",
        "wan2_2_dancer_14b",
        "lingbot_world",
        "direct3d_v3",
        "kimodo",
        "alltracker",
        "z_image_turbo",
    ):
        dec_comm = router.resolve(comm_id)
        assert dec_comm.execution_plane == "foundary_gpu"
        assert dec_comm.gpu_slots_allocated == 1
        assert dec_comm.commercial_allowed is True

    # BiRefNet-v2 carries MIT commercial inference + DIS5K-TR cross-model training provenance flag
    biref = DOMAIN_AND_LEGACY_MODEL_PROFILES["birefnet_v2"]
    assert biref.commercial_allowed is True
    assert biref.forbid_cross_model_training is True

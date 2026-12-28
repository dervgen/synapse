# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0236 / PR-M106-04 model registry hygiene and service-name parity tests (NEG-M106-04)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from dervgen_serving.adapters import build_default_adapters
from dervgen_serving.server import ServingEngine
from synapse.bridge._foundary_models import MockFoundaryTransport
from synapse.errors import ContractValidationError, ExitCode
from synapse.models.profiles import (
    DOMAIN_AND_LEGACY_MODEL_PROFILES,
    MOTION_GEN_MODEL_PROFILES,
    STUDIO_MODEL_PROFILES,
    assert_commercial_compliance,
)
from synapse.models.spdx import assert_commercial_training_license
from synapse.orchestration.provider_router import ProviderRouter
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
        DOMAIN_AND_LEGACY_MODEL_PROFILES["meshanything_v2"].model_repo
        == "VAST-AI/MeshAnythingV2"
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

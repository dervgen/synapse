# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0236 / PR-M106-04 model registry hygiene and service-name parity tests (NEG-M106-04)."""

from __future__ import annotations

import json
from pathlib import Path

from dervgen_serving.adapters import build_default_adapters
from synapse.bridge._foundary_models import MockFoundaryTransport
from synapse.models.profiles import MOTION_GEN_MODEL_PROFILES, STUDIO_MODEL_PROFILES
from synapse.recon.domains.orchestrator import _resolve_domain_serving_endpoint
from synapse.training.quadforge_tracks import QUADFORGE_TRACK_RECIPES

_REPO_ROOT = Path(__file__).resolve().parent.parent

_BLACKLISTED_401_REPOS: tuple[str, ...] = (
    "microsoft/TRELLIS.2-large",
    "Tencent-Hunyuan/HY-Motion-1.0",
    "Wan-AI/Wan4-Open",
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

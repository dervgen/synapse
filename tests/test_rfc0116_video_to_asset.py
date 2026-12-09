"""RFC 0116 (PLAN-0186 PR-186-02) unit & CLI contract tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from dervgen_serving.postprocess import STUDIO_MESH_OPT_RECIPES, optimize_studio_mesh
from synapse.cli import main_synapse
from synapse.errors import ContractValidationError, ExitCode
from synapse.models.profiles import STUDIO_MODEL_PROFILES
from synapse.orchestration.provider_router import ProviderRouter
from synapse.recon.donor_probe_router import (
    EMBEDDING_DIM,
    DonorCandidate,
    MorphDistortionReport,
    extract_8view_clay_probe,
    route_donor_initialization,
)


def test_rfc0116_studio_profiles_and_postprocess_lockstep() -> None:
    """G186-02: 1:1 lockstep between STUDIO_MODEL_PROFILES and STUDIO_MESH_OPT_RECIPES."""
    assert set(STUDIO_MODEL_PROFILES.keys()) == set(STUDIO_MESH_OPT_RECIPES.keys())
    for model_id in ("wan4_open", "diffusion_renderer", "gvhmr_motion", "vdm_upscaler_8k"):
        assert model_id in STUDIO_MODEL_PROFILES
        assert STUDIO_MESH_OPT_RECIPES[model_id].route.startswith("bypass_")


def test_rfc0116_new_profiles_bypass_mesh_opt(tmp_path: Path) -> None:
    for model_id, expected_route in (
        ("wan4_open", "bypass_video"),
        ("diffusion_renderer", "bypass_intrinsic"),
        ("gvhmr_motion", "bypass_mocap"),
        ("vdm_upscaler_8k", "bypass_upscale"),
    ):
        res = optimize_studio_mesh(tmp_path / "dummy.glb", tmp_path / "out", model_id=model_id)
        assert res["bypassed"] is True
        assert res["route"] == expected_route
        assert res["passed"] is True


def test_provider_router_zero_gpu_slots_for_cloud_and_neg18601_neg18602() -> None:
    """G186-02 / NEG-186-01 / NEG-186-02: cloud HTTP uses 0 GPU slots; rejects GPU binding & NC models."""
    router = ProviderRouter()
    decisions, commercial_ok = router.plan_pipeline(
        ["gemini-4-hydrogen", "wan4_open", "trellis2", "vdm_upscaler_8k"],
        commercial_only=True,
    )
    assert commercial_ok is True
    cloud_dec = decisions[0]
    assert cloud_dec.execution_plane == "cloud_http"
    assert cloud_dec.gpu_slots_allocated == 0
    assert decisions[1].execution_plane == "foundary_gpu"
    assert decisions[1].gpu_slots_allocated == 1

    # NEG-186-02: closed cloud API cannot claim a local GPU slot
    with pytest.raises(ContractValidationError) as exc_gpu:
        router.resolve("gemini-4-hydrogen", require_gpu_slot=True)
    assert exc_gpu.value.exit_code == ExitCode.CONTRACT_ERROR

    # NEG-186-01: commercial_only rejects non-commercial models (hunyuan3d / diffusion_renderer)
    for nc_model in ("hunyuan3d", "diffusion_renderer", "gvhmr_motion"):
        with pytest.raises(ContractValidationError) as exc_nc:
            router.plan_pipeline(["gemini-4-hydrogen", nc_model], commercial_only=True)
        assert exc_nc.value.exit_code == ExitCode.CONTRACT_ERROR
        assert exc_nc.value.details.get("commercial_allowed") is False

    # Research mode computes logical-AND commercial_allowed = False
    _, research_ok = router.plan_pipeline(
        ["gemini-4-hydrogen", "diffusion_renderer"],
        commercial_only=False,
    )
    assert research_ok is False


def test_donor_probe_lazy_import_and_three_way_arap_routing() -> None:
    """G186-02: 8-view clay 768-dim probe without top-level torch + 3-way ARAP + distortion guard."""
    # AST check: donor_probe_router.py must have zero module-level torch/transformers imports
    tree = ast.parse(Path("python/synapse/recon/donor_probe_router.py").read_text(encoding="utf-8"))
    top_imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    for imp in top_imports:
        if isinstance(imp, ast.Import):
            assert all(
                alias.name.split(".")[0] not in {"torch", "transformers"} for alias in imp.names
            )
        elif imp.module:
            assert imp.module.split(".")[0] not in {"torch", "transformers"}
    views = [np.full((16, 16, 3), fill_value=0.1 * (i + 1), dtype=np.float32) for i in range(8)]
    vec = extract_8view_clay_probe(views, backend="cpu_deterministic")
    assert vec.shape == (EMBEDDING_DIM,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4

    # High similarity (>= 0.85) -> DONOR_ARAP_DIRECT
    d_direct = route_donor_initialization(
        [DonorCandidate("donor_head_01", "human_head", 0.91, "CC0-1.0")],
        probe_embedding=vec,
    )
    assert d_direct.route == "DONOR_ARAP_DIRECT"
    assert d_direct.selected_donor_id == "donor_head_01"
    assert d_direct.commercial_allowed is True

    # Medium similarity (0.65..0.85) -> DONOR_HYBRID_REFINE
    d_hybrid = route_donor_initialization(
        [DonorCandidate("donor_prop_02", "prop", 0.74, "Apache-2.0")],
        probe_embedding=vec,
    )
    assert d_hybrid.route == "DONOR_HYBRID_REFINE"

    # Low similarity (< 0.65) -> FROM_SCRATCH_RECON
    d_scratch = route_donor_initialization(
        [DonorCandidate("donor_far_03", "prop", 0.42, "MIT")],
        probe_embedding=vec,
    )
    assert d_scratch.route == "FROM_SCRATCH_RECON"
    assert d_scratch.selected_donor_id is None

    # MorphDistortionGuard tripped -> automatic fallback to FROM_SCRATCH_RECON
    d_guard = route_donor_initialization(
        [DonorCandidate("donor_head_01", "human_head", 0.93, "CC0-1.0")],
        distortion_report=MorphDistortionReport(
            max_jacobian_ratio=6.2,
            inverted_face_count=2,
            loop_guard_passed=False,
        ),
        probe_embedding=vec,
    )
    assert d_guard.route == "FROM_SCRATCH_RECON"
    assert d_guard.fallback_reason is not None
    assert "morph_distortion_guard_tripped" in d_guard.fallback_reason

    # NEG-186-01: Research-NC donor rejected in commercial_only mode with ExitCode 10
    with pytest.raises(ContractValidationError) as exc_spdx:
        route_donor_initialization(
            [DonorCandidate("donor_nc_99", "human_head", 0.95, "Research-NC")],
            commercial_only=True,
            probe_embedding=vec,
        )
    assert exc_spdx.value.exit_code == ExitCode.CONTRACT_ERROR
    assert exc_spdx.value.details.get("commercial_allowed") is False


def test_video_to_asset_cli_exit_codes_and_json_contract(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify video-to-asset CLI --json output, agent_fix_hint, and exit codes 0/10/20/30/40/50."""
    video_file = tmp_path / "shot.mp4"
    video_file.write_bytes(b"mock-video")

    # ExitCode 0 (OK — explicit offline partial skip)
    rc0 = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(video_file),
            "--similarity",
            "0.89",
            "--donor-license",
            "CC0-1.0",
            "--allow-partial-skip",
            "--json",
        ]
    )
    assert rc0 == int(ExitCode.OK)
    payload0 = json.loads(capsys.readouterr().out)
    assert payload0["status"] == "ok"
    assert payload0["probe"]["route"] == "DONOR_ARAP_DIRECT"
    assert payload0["commercial_allowed"] is True

    # ExitCode 10 (NEG-186-01 commercial contract violation)
    rc10 = main_synapse(
        [
            "video-to-asset",
            "plan",
            "--models",
            "gemini-4-hydrogen,diffusion_renderer",
            "--commercial-only",
            "--json",
        ]
    )
    assert rc10 == int(ExitCode.CONTRACT_ERROR)
    payload10 = json.loads(capsys.readouterr().out)
    assert payload10["exit_code"] == 10
    assert payload10["agent_fix_hint"]

    # ExitCode 20 (missing input)
    rc20 = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(tmp_path / "nonexistent.mp4"),
            "--json",
        ]
    )
    assert rc20 == int(ExitCode.RESOURCE_MISSING)
    payload20 = json.loads(capsys.readouterr().out)
    assert payload20["exit_code"] == 20
    assert payload20["agent_fix_hint"]

    # ExitCode 30 (backend unavailable)
    rc30 = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(video_file),
            "--require-live-gpu",
            "--json",
        ]
    )
    assert rc30 == int(ExitCode.BACKEND_UNAVAILABLE)
    payload30 = json.loads(capsys.readouterr().out)
    assert payload30["exit_code"] == 30
    assert payload30["agent_fix_hint"]

    # ExitCode 40 (Stage 2 15-min circuit breaker)
    rc40 = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(video_file),
            "--stage2-elapsed-s",
            "905",
            "--json",
        ]
    )
    assert rc40 == int(ExitCode.CIRCUIT_BREAKER)
    payload40 = json.loads(capsys.readouterr().out)
    assert payload40["exit_code"] == 40
    assert payload40["agent_fix_hint"]

    # ExitCode 50 (not implemented stage)
    rc50 = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(video_file),
            "--stage",
            "experimental_neural_relight",
            "--json",
        ]
    )
    assert rc50 == int(ExitCode.NOT_IMPLEMENTED)
    payload50 = json.loads(capsys.readouterr().out)
    assert payload50["exit_code"] == 50
    assert payload50["agent_fix_hint"]

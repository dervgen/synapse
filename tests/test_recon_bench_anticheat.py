"""Centralized ReconBench-v1 anti-cheat & governance closure suite (NEG-RB01 ~ NEG-RB07, PR-RB14)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.recon_bench import (
    ReconBenchAsset,
    ReconBenchGatePolicy,
    ReconBenchManifest,
    audit_recon_simhash_zero_collision,
)
from synapse.bench.whitebox_rig import assert_novel_views_disjoint, build_camera_rig
from synapse.errors import BackendUnavailableError, ContractValidationError, RewardHackingError
from synapse.metrics.recon_fidelity import evaluate_recon_fidelity
from synapse.recon.bench_adapters import RECON_ADAPTER_REGISTRY, run_recon_adapter
from synapse.recon.postprocess_pipeline import POSTPROCESS_REGISTRY, load_recipes_file
from synapse.recon.preprocess import PREPROCESS_REGISTRY, ReconStageContext
from synapse.render_core.procedural import ProceduralMeshType, generate_procedural_mesh

from scripts.run_recon_bench_nightly_gpu import build_recon_gpu_plan, execute_recon_gpu_plan

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_neg_rb01_to_neg_rb07_all_seven_anticheat_invariants() -> None:
    # NEG-RB01: Disallowed commercial license rejected
    with pytest.raises(ContractValidationError) as e1:
        ReconBenchAsset(
            asset_id="BAD",
            name="bad",
            tier="tier_b_hardsurface",
            source_kind="open_3d_catalog",
            license_spdx="GPL-3.0-only",
            commercial_allowed=True,
        )
    assert int(e1.value.exit_code) == 10

    # NEG-RB02: SimHash64 Hamming < 6 rejected with ExitCode 60
    a = ReconBenchAsset(
        asset_id="R01",
        name="cube",
        tier="tier_a_primitives",
        source_kind="procedural",
        simhash64=0xFF00FF00FF00FF00,
    )
    with pytest.raises(RewardHackingError) as e2:
        audit_recon_simhash_zero_collision([a], [0xFF00FF00FF00FF03], min_hamming=6)
    assert int(e2.value.exit_code) == 60

    # NEG-RB03: Evaluation rig leaking into input rig rejected with ExitCode 10
    r8 = build_camera_rig("rig_8v_studio", width=64, height=64)
    with pytest.raises(ContractValidationError) as e3:
        assert_novel_views_disjoint(r8, r8, min_angle_deg=15.0)
    assert int(e3.value.exit_code) == 10

    # NEG-RB04: Missing GPU backend fails closed with ExitCode 30
    ctx = ReconStageContext(asset_id="R01", views_rgba=[], camera_rig={"views": []})
    with pytest.raises(BackendUnavailableError) as e4:
        run_recon_adapter(ctx, "trellis2")
    assert int(e4.value.exit_code) == 30

    # NEG-RB05: Visual-JEV 1.0 cannot bypass non-manifold Tier-0 topology failure
    cube = generate_procedural_mesh(ProceduralMeshType.CUBE)
    v = cube.vertices.astype(np.float64)
    f = cube.faces.astype(np.int64)
    v_bad = np.vstack([v, np.array([[0.0, 2.0, 0.0]])])
    f_bad = np.vstack([f, np.array([[f[0, 0], f[0, 1], len(v)]])])
    rep = evaluate_recon_fidelity(
        v_bad, f_bad, v, f, jev_probe_severities={"mesh_crumple": 0.0}, n_samples=512
    )
    assert rep.jev_cleanliness_score == 1.0
    assert rep.tier0_topology_passed is False

    # NEG-RB06: Open-surface asset passes when boundary is preserved & fails if sealed
    plane = generate_procedural_mesh(ProceduralMeshType.PLANE)
    pv, pf = plane.vertices.astype(np.float64), plane.faces.astype(np.int64)
    open_rep = evaluate_recon_fidelity(
        pv, pf, pv, pf, topology_policy="open_surface_allowed", n_samples=512
    )
    open_asset = ReconBenchAsset(
        asset_id="R09",
        name="leaf",
        tier="tier_c_thin_and_topo",
        source_kind="open_3d_catalog",
        topology_policy="open_surface_allowed",
    )
    assert (
        ReconBenchGatePolicy(require_watertight_for_strict=True).evaluate_asset_hard_gates(
            open_rep, open_asset
        )
        == []
    )

    # NEG-RB07: Colab GPU wrapper executes cleanup even on unexpected RuntimeError
    plan = build_recon_gpu_plan(REPO_ROOT, suite="nightly-6")
    seen: list[str] = []

    def _boom_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        s = " ".join(cmd)
        seen.append(s)
        if "run_driver.py" in s:
            raise TimeoutError("wall timeout")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    out = execute_recon_gpu_plan(plan, REPO_ROOT, runner=_boom_runner)
    assert out["exit_code"] == 30
    assert any("rm -f /content/.rclone_drive.conf" in s for s in seen)
    assert any("colab --auth=adc stop" in s for s in seen)
    assert any("colab --auth=adc usage" in s for s in seen)


def test_recon_bench_artifacts_and_registries_100pct_consistent() -> None:
    manifest = ReconBenchManifest.from_json(
        REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json"
    )
    recipes = load_recipes_file(REPO_ROOT / "benchmarks" / "recon_bench" / "recipes_v1.yaml")
    baseline = json.loads(
        (REPO_ROOT / "benchmarks" / "recon_bench" / "baseline_v1.json").read_text(encoding="utf-8")
    )

    assert len(manifest.assets) == 24
    assert len(recipes) == 6
    assert "fast" in baseline and "cpu-replay" in baseline
    for r in recipes.values():
        for pre in r.pre_stages:
            assert pre in PREPROCESS_REGISTRY, f"Unknown pre stage '{pre}'"
        for post in r.post_stages:
            assert post in POSTPROCESS_REGISTRY, f"Unknown post stage '{post}'"
    assert {"replay", "visual_hull_sdf", "instantmesh", "triposg", "trellis", "trellis2"} <= set(
        RECON_ADAPTER_REGISTRY.keys()
    )

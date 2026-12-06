"""Unit tests for ReconBench-v1 manifest schema, SPDX/SimHash guards, and gate policies (PR-RB01)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from synapse.bench.recon_bench import (
    AssetEvalOutcome,
    ReconBenchAsset,
    ReconBenchGatePolicy,
    ReconBenchManifest,
    ReconBenchScorecard,
    audit_recon_simhash_zero_collision,
    compare_recon_scorecard_to_baseline,
)
from synapse.errors import AssetNotFoundError, ContractValidationError, RewardHackingError
from synapse.metrics.recon_fidelity import ReconFidelityReport


def _sample_asset(
    asset_id: str = "R01",
    tier: str = "tier_a_primitives",
    topology_policy: str = "strict",
    is_humanoid: bool = False,
    simhash64: int = 0x123456789ABCDEF0,
) -> ReconBenchAsset:
    return ReconBenchAsset(
        asset_id=asset_id,
        name=f"asset_{asset_id}",
        tier=tier,  # type: ignore[arg-type]
        source_kind="procedural",
        topology_policy=topology_policy,  # type: ignore[arg-type]
        gt_mesh_relpath=f"gt/{asset_id}.glb",
        views_dir_relpath=f"views/{asset_id}",
        simhash64=simhash64,
        is_humanoid=is_humanoid,
        is_symmetric_x=is_humanoid,
        suites=("fast", "cpu-replay", "gpu-weekly-all"),
        license_spdx="Apache-2.0",
        commercial_allowed=True,
    )


def test_neg_rb01_spdx_commercial_whitelist_enforced() -> None:
    with pytest.raises(ContractValidationError) as exc_info:
        ReconBenchAsset(
            asset_id="R99",
            name="gpl_illegal",
            tier="tier_b_hardsurface",
            source_kind="open_3d_catalog",
            license_spdx="GPL-3.0-only",
            commercial_allowed=True,
        )
    assert int(exc_info.value.exit_code) == 10

    # Non-commercial research tier is allowed when explicitly flagged commercial_allowed=False
    research = ReconBenchAsset(
        asset_id="R98",
        name="research_only",
        tier="tier_b_hardsurface",
        source_kind="open_3d_catalog",
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
    )
    assert not research.commercial_allowed


def test_neg_rb02_simhash_zero_collision_guard() -> None:
    asset = _sample_asset("R15", tier="tier_e_humanoid", simhash64=0xAAAAAAAAAAAAAAAA)
    # Identical or Hamming < 6 triggers RewardHackingError (exit 60)
    near_collision = 0xAAAAAAAAAAAAAAAA ^ 0b111  # Hamming = 3 < 6
    with pytest.raises(RewardHackingError) as exc_info:
        audit_recon_simhash_zero_collision([asset], [near_collision], min_hamming=6)
    assert int(exc_info.value.exit_code) == 60

    # Distant hash passes cleanly (Hamming = 16 >= 6)
    far_hash = 0xAAAAAAAAAAAAAAAA ^ 0xFFFF
    audit_recon_simhash_zero_collision([asset], [far_hash], min_hamming=6)


def test_manifest_roundtrip_selection_and_sha256_verification(tmp_path: Path) -> None:
    gt_file = tmp_path / "gt" / "R01.glb"
    gt_file.parent.mkdir(parents=True)
    gt_file.write_bytes(b"glTF-mock-bytes")
    views_dir = tmp_path / "views" / "R01"
    views_dir.mkdir(parents=True)
    digest = hashlib.sha256(gt_file.read_bytes()).hexdigest()

    a1 = ReconBenchAsset(
        asset_id="R01",
        name="chamfer_cube",
        tier="tier_a_primitives",
        source_kind="procedural",
        gt_mesh_relpath="gt/R01.glb",
        gt_mesh_sha256=digest,
        views_dir_relpath="views/R01",
        suites=("fast", "cpu-replay"),
        license_spdx="Apache-2.0",
    )
    a2 = ReconBenchAsset(
        asset_id="R15",
        name="human_apose",
        tier="tier_e_humanoid",
        source_kind="humanoid_rig",
        is_humanoid=True,
        suites=("gpu-nightly", "gpu-weekly-all"),
        license_spdx="CC0-1.0",
    )
    manifest = ReconBenchManifest(
        version="1.0.0",
        drive_root="gdrive:dervgen/data/benchmarks/recon_bench_v1",
        default_renderer="fulgur",
        default_shading="clay_matte",
        assets=(a1, a2),
    )

    mpath = manifest.to_json(tmp_path / "manifest_v1.json")
    loaded = ReconBenchManifest.from_json(mpath)
    assert len(loaded.assets) == 2
    assert [a.asset_id for a in loaded.select_assets("fast")] == ["R01"]
    assert [a.asset_id for a in loaded.select_assets("gpu-weekly-all")] == ["R01", "R15"]
    assert [
        a.asset_id for a in loaded.select_assets("gpu-weekly-all", tiers=["tier_e_humanoid"])
    ] == ["R15"]

    assert loaded.verify_local_assets(tmp_path, suite_mode="fast") == []

    # Corrupt file to verify SHA256 mismatch detection
    gt_file.write_bytes(b"corrupted")
    errs = loaded.verify_local_assets(tmp_path, suite_mode="fast")
    assert any("sha256 mismatch" in e for e in errs)

    with pytest.raises(AssetNotFoundError) as missing_exc:
        ReconBenchManifest.from_json(tmp_path / "missing.json")
    assert int(missing_exc.value.exit_code) == 20


def test_hard_gate_and_neg_rb06_open_surface_policy() -> None:
    policy = ReconBenchGatePolicy(require_watertight_for_strict=True)
    open_asset = _sample_asset(
        "R09", tier="tier_c_thin_and_topo", topology_policy="open_surface_allowed"
    )
    rep_open_ok = ReconFidelityReport(
        sim3_chamfer_mm=6.0,
        hd95_bbox_pct=2.0,
        f_score_1pct=0.80,
        normal_consistency_cos=0.92,
        novel_silhouette_iou=0.91,
        is_manifold=1.0,
        is_watertight=0.0,
        open_boundary_preserved=1.0,
        glb_export_contract_pass=1.0,
        composite_score=88.0,
        tier0_topology_passed=True,
    )
    assert policy.evaluate_asset_hard_gates(rep_open_ok, open_asset) == []

    # Sealing an open surface violates NEG-RB06
    rep_open_sealed = ReconFidelityReport(
        sim3_chamfer_mm=6.0,
        is_manifold=1.0,
        is_watertight=1.0,
        open_boundary_preserved=0.0,
        glb_export_contract_pass=1.0,
        composite_score=85.0,
        tier0_topology_passed=False,
    )
    viols = policy.evaluate_asset_hard_gates(rep_open_sealed, open_asset)
    assert any("open_boundary_preserved" in v for v in viols)


def test_scorecard_baseline_delta_gate_pass_and_regress() -> None:
    rep = ReconFidelityReport(
        sim3_chamfer_mm=5.0,
        f_score_1pct=0.85,
        novel_silhouette_iou=0.92,
        is_manifold=1.0,
        is_watertight=1.0,
        glb_export_contract_pass=1.0,
        pillar_scores={"3D Geometry": 90.0},
        composite_score=88.0,
        tier0_topology_passed=True,
    )
    sc = ReconBenchScorecard(
        manifest_version="1.0.0",
        suite_mode="fast",
        model_id="visual_hull_sdf",
        recipe_id="raw_baseline",
        renderer="fulgur",
        shading_mode="clay_matte",
        git_sha="abc1234",
        timestamp_utc="2026-12-07T00:00:00Z",
        outcomes=[
            AssetEvalOutcome(
                asset_id="R01",
                asset_name="cube",
                tier="tier_a_primitives",
                report=rep,
            )
        ],
    )
    sc.recompute_aggregates()
    assert sc.passed

    # Baseline matching -> exit 0
    ok_cmp = compare_recon_scorecard_to_baseline(
        sc,
        {"sim3_chamfer_mm": 5.2, "f_score_1pct": 0.84, "composite_score": 87.5},
    )
    assert ok_cmp.passed and ok_cmp.exit_code == 0

    # Regressed Chamfer (+3.5 mm > tol 1.5 mm) -> exit 40
    bad_cmp = compare_recon_scorecard_to_baseline(
        sc,
        {"sim3_chamfer_mm": 1.5, "composite_score": 95.0},
    )
    assert not bad_cmp.passed
    assert bad_cmp.exit_code == 40
    assert any("sim3_chamfer_mm" in r for r in bad_cmp.delta_regressions)

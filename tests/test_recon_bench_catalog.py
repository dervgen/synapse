"""Unit tests for 24-asset 6-tier ReconBench-v1 GT catalog and fetcher (PR-RB04)."""

from __future__ import annotations

from pathlib import Path

from synapse.bench.recon_bench import ALLOWED_RECON_BENCH_SPDX, ReconBenchManifest

from scripts.fetch_recon_bench_assets import stage_recon_bench_assets

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gt_catalog_and_manifest_have_24_assets_across_6_tiers() -> None:
    manifest_path = REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json"
    manifest = ReconBenchManifest.from_json(manifest_path)
    assert len(manifest.assets) == 24

    tiers = {a.tier for a in manifest.assets}
    assert tiers == {
        "tier_a_primitives",
        "tier_b_hardsurface",
        "tier_c_thin_and_topo",
        "tier_d_organic_sculpt",
        "tier_e_humanoid",
        "tier_f_adversarial",
    }

    humanoids = [a for a in manifest.assets if a.tier == "tier_e_humanoid"]
    assert len(humanoids) == 7
    for h in humanoids:
        assert h.is_humanoid is True
        assert set(h.anatomy_rois.keys()) >= {"head", "left_hand", "right_hand", "feet"}

    for a in manifest.assets:
        assert a.license_spdx in ALLOWED_RECON_BENCH_SPDX
        assert a.commercial_allowed is True

    assert len(manifest.select_assets("fast")) == 4
    assert len(manifest.select_assets("gpu-nightly")) == 6
    assert len(manifest.select_assets("cpu-replay")) == 24


def test_procedural_only_fetcher_stages_verified_meshes_with_simhash(tmp_path: Path) -> None:
    catalog_path = REPO_ROOT / "benchmarks" / "recon_bench" / "gt_asset_catalog.json"
    staged = stage_recon_bench_assets(catalog_path, tmp_path, procedural_only=True)
    assert len(staged.assets) == 24
    for a in staged.assets:
        assert (tmp_path / a.gt_mesh_relpath).is_file()
        assert len(a.gt_mesh_sha256) == 64
        assert a.simhash64 != 0

    assert (
        staged.verify_local_assets(
            tmp_path, suite_mode="fast", require_views=False, require_gt_mesh=True
        )
        == []
    )


def test_source_root_stages_external_meshes_without_procedural_overwrite(tmp_path: Path) -> None:
    catalog_path = REPO_ROOT / "benchmarks" / "recon_bench" / "gt_asset_catalog.json"
    manifest = ReconBenchManifest.from_json(catalog_path)
    src_dir = tmp_path / "src_hires"
    src_dir.mkdir()
    marker = "# sentinel high-res real mesh\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    for a in manifest.assets:
        p = src_dir / a.gt_mesh_relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(marker, encoding="utf-8")

    out_dir = tmp_path / "staged"
    staged = stage_recon_bench_assets(
        catalog_path, out_dir, procedural_only=False, source_root=src_dir
    )
    assert len(staged.assets) == 24
    for a in staged.assets:
        content = (out_dir / a.gt_mesh_relpath).read_text(encoding="utf-8")
        assert content.startswith("# sentinel high-res real mesh")

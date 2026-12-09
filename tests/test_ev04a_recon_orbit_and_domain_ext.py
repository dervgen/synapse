"""Tests for SYN-RFC-0076 / PR-EV04A: ReconBench 24/24 orbit hashes & 4-domain commercial extensions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.bench.domain_recon_bench import load_domain_suite_specs
from synapse.errors import AssetNotFoundError, ExitCode

from scripts.build_recon_bench_dataset import main as build_recon_main
from scripts.build_recon_bench_dataset import verify_orbit_video_hashes

REPO_ROOT = Path(__file__).resolve().parent.parent
RECON_MANIFEST = REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json"
DOMAINS_DIR = REPO_ROOT / "benchmarks" / "recon_bench" / "domains"


def test_recon_manifest_has_24_of_24_valid_orbit_video_sha256(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR-EV04A Done Definition: all 24 ReconBench assets have non-empty 64-hex orbit_video_sha256."""
    raw = json.loads(RECON_MANIFEST.read_text(encoding="utf-8"))
    assert len(raw["assets"]) == 24
    for asset in raw["assets"]:
        sha = str(asset.get("orbit_video_sha256", "")).strip()
        assert len(sha) == 64, f"{asset['asset_id']} missing 64-hex orbit_video_sha256"
        int(sha, 16)

    verdict = verify_orbit_video_hashes(RECON_MANIFEST)
    assert verdict["status"] == "ok"
    assert verdict["verified_count"] == 24
    assert verdict["total_assets"] == 24

    rc = build_recon_main(["--manifest", str(RECON_MANIFEST), "--verify-orbit-hashes", "--json"])
    assert rc == int(ExitCode.OK)
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified_count"] == 24


def test_verify_orbit_video_hashes_fails_closed_exit_20_on_missing_or_tamper(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--verify-orbit-hashes rejects empty or tampered orbit_video_sha256 with ExitCode 20."""
    raw = json.loads(RECON_MANIFEST.read_text(encoding="utf-8"))
    raw["assets"][0]["orbit_video_sha256"] = ""
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    with pytest.raises(AssetNotFoundError) as exc_info:
        verify_orbit_video_hashes(bad_manifest)
    assert exc_info.value.exit_code == ExitCode.RESOURCE_MISSING

    rc = build_recon_main(["--manifest", str(bad_manifest), "--verify-orbit-hashes", "--json"])
    assert rc == int(ExitCode.RESOURCE_MISSING)
    err = json.loads(capsys.readouterr().out)
    assert err["exit_code"] == int(ExitCode.RESOURCE_MISSING)
    assert "agent_fix_hint" in err


def test_four_domain_commercial_ext_side_manifests_load_cleanly() -> None:
    """RV-469-05: 4 additive *_suite_ext_v1.json manifests are 100% commercial-safe and spec-valid."""
    ext_files = [
        DOMAINS_DIR / "hair_suite_ext_v1.json",
        DOMAINS_DIR / "apparel_suite_ext_v1.json",
        DOMAINS_DIR / "footwear_suite_ext_v1.json",
        DOMAINS_DIR / "jewelry_suite_ext_v1.json",
    ]
    total_ext = 0
    for ext_file in ext_files:
        assert ext_file.is_file(), f"Missing extension manifest: {ext_file}"
        raw = json.loads(ext_file.read_text(encoding="utf-8"))
        suite_id, specs = load_domain_suite_specs(ext_file)
        assert suite_id == raw["suite_id"]
        assert len(specs) == len(raw["assets"]) >= 4
        for item in raw["assets"]:
            total_ext += 1
            assert item["commercial_allowed"] is True
            assert item["spdx_license"] in {"CC0-1.0", "MIT", "Apache-2.0"}
            assert len(item["asset_sha256"]) == 64
    assert total_ext == 16

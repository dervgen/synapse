"""Tests for PR-M95-06: external asset search/audit, 2D decontam lock, NB3 pilot, and hygiene."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from synapse.bench.face_tex_ablation import FaceTexBenchManifestV2
from synapse.bench.registry import BUILTIN_EXTERNAL_ASSET_SPECS, AssetRegistry
from synapse.errors import ExitCode

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_tetrahedron_obj(name: str) -> str:
    return (
        f"# {name}\n"
        "v 0.0 0.0 0.0\n"
        "v 1.0 0.0 0.0\n"
        "v 0.0 1.0 0.0\n"
        "v 0.0 0.0 1.0\n"
        "f 1 3 2\n"
        "f 1 2 4\n"
        "f 2 3 4\n"
        "f 1 4 3\n"
    )


def test_asset_registry_search_roots_include_cache_external_and_audit_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AssetRegistry checks $SYNAPSE_ASSET_CACHE/external and never falls back to cubes in audit."""
    monkeypatch.delenv("SYNAPSE_EXTERNAL_DATASETS_DIR", raising=False)
    monkeypatch.delenv("DERVGEN_OPEN_DATA", raising=False)
    cache_dir = tmp_path / "cache"
    reg = AssetRegistry(cache_dir=cache_dir)

    roots = reg._build_local_search_roots(None)
    assert (cache_dir / "external") in roots
    assert (REPO_ROOT / "data" / "fixtures" / "external") in roots

    # Unstaged local root fails closed with 0 procedural fallbacks
    empty_root = tmp_path / "empty_ext"
    empty_root.mkdir()
    audit_empty = reg.audit_external_assets(local_root=empty_root)
    assert audit_empty["total_count"] == 10
    assert audit_empty["all_staged"] is False
    assert audit_empty["missing_count"] == 10
    assert all(a["fallback_used"] is False for a in audit_empty["assets"])

    # Staging all 10 external assets under cache_dir/external resolves 10/10 cleanly
    for asset_id, source, _lic, _fb in BUILTIN_EXTERNAL_ASSET_SPECS:
        target = cache_dir / "external" / source.value / f"{asset_id}.obj"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_tiny_tetrahedron_obj(asset_id), encoding="utf-8")

    audit_full = reg.audit_external_assets()
    assert audit_full["all_staged"] is True
    assert audit_full["resolved_count"] == 10
    assert audit_full["missing_ids"] == []
    assert all(a["staged"] is True and a["fallback_used"] is False for a in audit_full["assets"])


def test_verify_decontam_lock_cli_has_both_3d_and_2d_spaces() -> None:
    """verify_decontam_lock.py --require-2d-space --json passes with 3D + 2D perceptual hashes."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_decontam_lock.py"),
            "--require-2d-space",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == int(ExitCode.OK), proc.stderr + proc.stdout
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["has_image_perceptual_2d"] is True
    assert report["hash_spaces"].get("geometry_3d", 0) >= 52
    assert report["hash_spaces"].get("image_perceptual_2d", 0) >= 4
    assert report["benchmarks"].get("web-nb3-v1", 0) >= 4


def test_web_eval_nb3_pilot_manifest_and_probes_provenance_honesty() -> None:
    """NB3 pilot manifest enforces training_allowed=False; probes & Track B carry honest provenance."""
    nb3_path = REPO_ROOT / "data" / "manifests" / "web_eval_nb3_pilot_v1.json"
    assert nb3_path.is_file()
    nb3 = json.loads(nb3_path.read_text(encoding="utf-8"))
    assert nb3["training_allowed"] is False
    assert nb3["eval_allowed"] is True
    assert nb3["sample_count"] >= 4
    assert nb3["provenance_tier"] in {"Tier-S", "Tier-C", "Tier-G"}

    probes_path = REPO_ROOT / "benchmarks" / "motion_bench" / "manifest_probes_v1.json"
    probes = json.loads(probes_path.read_text(encoding="utf-8"))
    if probes["execution_mode"] == "dry_run_offline":
        assert probes["provenance_tier"] == "Tier-S"
        assert all(c["provenance_tier"] == "Tier-S" for c in probes["clips"])

    # FaceTexBench-v2 Track B remains strictly eval_only_nc with consent release IDs
    ft_manifest = FaceTexBenchManifestV2.load(
        REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json"
    )
    track_b = [a for a in ft_manifest.assets if a.track == "track_b_real_capture"]
    assert len(track_b) == 8
    for asset in track_b:
        assert asset.eval_only_nc is True
        assert asset.commercial_allowed is False
        assert asset.consent_release_id.strip() != ""


def test_gitignore_excludes_sessions_and_staging() -> None:
    """Session artifacts and staging directories are excluded in .gitignore."""
    lines = {
        ln.strip()
        for ln in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }
    assert "data/sessions/" in lines
    assert "data/benchmarks_staging/" in lines
    assert "outputs/" in lines

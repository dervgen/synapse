# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PR-M89-05 tests: FaceTexBench-v2 real SimHash64, Track B capture/consent tiering & --verify fetcher."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.face_tex_ablation import FaceTexBenchAssetV2, FaceTexBenchManifestV2
from synapse.bench.face_tex_bench import (
    FaceTexBenchAsset,
    compute_face_asset_simhash64,
    face_tex_asset_seed,
    is_dummy_simhash64,
    simhash64_hamming_distance,
)
from synapse.bench.face_tex_rig import build_gt_facial_head
from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode
from synapse.training.quad_corpus_ingestor import load_decontam_lock

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST_V2_PATH = _REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json"
_DECONTAM_LOCK_PATH = _REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"
_FETCH_SCRIPT = _REPO_ROOT / "scripts" / "fetch_face_tex_bench_assets.py"

_TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x00" * 32
_DUMMY_SEQ_RE = re.compile(r"^0x0{12}[0-9a-f]{4}$", re.IGNORECASE)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stage_complete_fixture_and_manifest(tmp_path: Path) -> tuple[Path, Path]:
    """Create a complete staged Track A + Track B fixture dir + manifest with locked SHA-256s."""
    raw = json.loads(_MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    data_root = tmp_path / "staged_face_tex_v2"
    data_root.mkdir(parents=True, exist_ok=True)

    for item in raw["assets"]:
        aid = str(item["asset_id"])
        shas = dict(item.get("capture_sha256s", {}))
        for rel in item["capture_relpaths"]:
            target = data_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith(".png"):
                payload = _TINY_PNG + f":{aid}:{rel}".encode()
            elif rel.endswith(".mp4"):
                payload = b"\x00\x00\x00\x18ftypmp42" + f":{aid}:{rel}".encode()
            else:
                payload = json.dumps({"asset_id": aid, "relpath": rel}, indent=2).encode("utf-8")
            target.write_bytes(payload)
            shas[rel] = _sha256_bytes(payload)
        item["capture_sha256s"] = shas

    fixture_manifest = tmp_path / "manifest_v2_fixture.json"
    fixture_manifest.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return fixture_manifest, data_root


# ---------------------------------------------------------------------------
# 1. Zero Dummy Sequential SimHash64 + Separation + Decontam Lock Sync
# ---------------------------------------------------------------------------


def test_manifest_v2_real_simhash64_zero_placeholders_and_decontam_lock_sync() -> None:
    manifest = FaceTexBenchManifestV2.load(_MANIFEST_V2_PATH)
    assert len(manifest.assets) == 28

    hashes: list[tuple[str, str]] = []
    for asset in manifest.assets:
        sh = asset.simhash64
        assert re.fullmatch(r"0x[0-9a-f]{16}", sh), (
            f"Bad simhash64 format for {asset.asset_id}: {sh}"
        )
        assert not _DUMMY_SEQ_RE.match(sh), (
            f"Sequential dummy simhash64 found for {asset.asset_id}: {sh}"
        )
        assert not is_dummy_simhash64(sh), (
            f"Placeholder simhash64 detected for {asset.asset_id}: {sh}"
        )
        hashes.append((asset.asset_id, sh))

    # Pairwise Hamming separation >= 6 bits across all 28 distinct identities
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            dist = simhash64_hamming_distance(hashes[i][1], hashes[j][1])
            assert dist >= 6, (
                f"Hamming separation {dist} < 6 between {hashes[i][0]} and {hashes[j][0]}"
            )

    # All 28 FaceTexBench-v2 fingerprints are locked in decontam_simhash.lock.json
    # while preserving all 24 ReconBench-v1 fingerprints.
    lock = load_decontam_lock(_DECONTAM_LOCK_PATH)
    assert "recon-bench-v1" in lock.locked_benchmarks
    assert "face-tex-bench-v2" in lock.locked_benchmarks

    recon_entries = [e for e in lock.entries if e.benchmark == "recon-bench-v1"]
    ftb_entries = [e for e in lock.entries if e.benchmark == "face-tex-bench-v2"]
    assert len(recon_entries) == 24
    assert len(ftb_entries) == 28

    ftb_by_id = {e.task_id: e for e in ftb_entries}
    for aid, sh in hashes:
        assert aid in ftb_by_id, f"Missing {aid} in decontam_simhash.lock.json"
        assert ftb_by_id[aid].geometry_simhash64 == sh

    # Near-duplicate (Hamming distance 2 < 6) triggers decontamination collision quarantine
    rb01_int = int(ftb_by_id["RB01"].geometry_simhash64, 16)
    near_rb01 = f"0x{(rb01_int ^ 0x3):016x}"
    hit = lock.find_collision(geometry_simhash64=near_rb01)
    assert hit is not None
    assert hit[0].benchmark == "face-tex-bench-v2"
    assert hit[0].task_id == "RB01"


def test_compute_face_asset_simhash64_is_deterministic_and_locality_sensitive() -> None:
    gt = build_gt_facial_head(
        "FT01", skin_profile="fitz_i", resolution=128, seed=face_tex_asset_seed("FT01")
    )
    verts = gt.template.deform(id_coeffs=gt.id_coeffs)
    wrinkle = gt.gt_pack.wrinkle_bank.normal_deltas.get("brow_raise")

    h1 = compute_face_asset_simhash64(
        verts,
        gt.template.faces,
        base_vertices=gt.template.vertices,
        albedo=gt.gt_pack.albedo,
        roughness=gt.gt_pack.roughness,
        wrinkle_delta=wrinkle,
    )
    h2 = compute_face_asset_simhash64(
        verts,
        gt.template.faces,
        base_vertices=gt.template.vertices,
        albedo=gt.gt_pack.albedo,
        roughness=gt.gt_pack.roughness,
        wrinkle_delta=wrinkle,
    )
    assert h1 == h2
    assert not is_dummy_simhash64(h1)

    # Slight perturbation remains within Hamming < 6 (locality-sensitive)
    rng = np.random.default_rng(123)
    noisy_albedo = np.clip(
        gt.gt_pack.albedo + rng.normal(0.0, 1.5e-3, gt.gt_pack.albedo.shape), 0.0, 1.0
    )
    h_noisy = compute_face_asset_simhash64(
        verts + rng.normal(0.0, 1e-4, verts.shape),
        gt.template.faces,
        base_vertices=gt.template.vertices,
        albedo=noisy_albedo,
        roughness=gt.gt_pack.roughness,
        wrinkle_delta=wrinkle,
    )
    assert simhash64_hamming_distance(h1, h_noisy) < 6


# ---------------------------------------------------------------------------
# 2. Track B Capture Schema, Consent Tracking & Fail-Closed Legal Tiering
# ---------------------------------------------------------------------------


def test_track_b_capture_schema_consent_and_legal_tier_consistency() -> None:
    manifest = FaceTexBenchManifestV2.load(_MANIFEST_V2_PATH)
    track_a = [a for a in manifest.assets if a.track == "track_a_3d_gt"]
    track_b = [a for a in manifest.assets if a.track == "track_b_real_capture"]
    assert len(track_a) == 20
    assert len(track_b) == 8

    for asset in track_a:
        assert len(asset.capture_relpaths) >= 2
        assert any(r.startswith(f"track_a/{asset.asset_id}/") for r in asset.capture_relpaths)
        assert f"track_a/{asset.asset_id}/bundle_meta.json" in asset.capture_sha256s
        assert asset.eval_only_nc is False
        assert asset.commercial_allowed is True

    for asset in track_b:
        assert len(asset.capture_relpaths) >= 2, (
            f"Track B {asset.asset_id} missing capture_relpaths"
        )
        assert all(r.startswith(f"captures/{asset.asset_id}/") for r in asset.capture_relpaths)
        assert asset.consent_release_id.strip() != "", (
            f"Track B {asset.asset_id} missing consent_release_id"
        )
        assert asset.eval_only_nc is True
        assert asset.commercial_allowed is False

    # Commercial pool filtering physically excludes all Track B eval-only human captures
    commercial_pool = manifest.select_assets(commercial_only=True)
    assert len(commercial_pool) == 20
    assert all(a.track == "track_a_3d_gt" for a in commercial_pool)
    assert all(a.commercial_allowed and not a.eval_only_nc for a in commercial_pool)


def test_fail_closed_legal_tier_and_dummy_simhash_rejection(tmp_path: Path) -> None:
    # FaceTexBenchAsset (v1) rejects eval_only_nc=True with commercial_allowed=True
    with pytest.raises(ContractValidationError, match="NEG-M89-05") as exc_v1:
        FaceTexBenchAsset(
            asset_id="BAD_V1",
            name="Bad Legal Tier V1",
            tier="tier_f1_procedural_gt",
            modality="single_image",
            eval_only_nc=True,
            commercial_allowed=True,
        )
    assert exc_v1.value.exit_code == ExitCode.CONTRACT_ERROR

    # FaceTexBenchAssetV2 rejects eval_only_nc=True with commercial_allowed=True
    with pytest.raises(ContractValidationError, match="NEG-M89-05") as exc_v2:
        FaceTexBenchAssetV2(
            asset_id="BAD_RB",
            name="Bad Legal Tier V2",
            track="track_b_real_capture",
            tier="tier_b1_cross_light_pair",
            modality="single_image",
            consent_release_id="pending_studio_release_BAD_RB",
            eval_only_nc=True,
            commercial_allowed=True,
        )
    assert exc_v2.value.exit_code == ExitCode.CONTRACT_ERROR

    # FaceTexBenchManifestV2.load rejects sequential placeholder simhash64
    bad_manifest = tmp_path / "bad_dummy_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "schema_version": "face_tex_bench.v2",
                "assets": [
                    {
                        "asset_id": "FT01",
                        "name": "Dummy Hash",
                        "track": "track_a_3d_gt",
                        "tier": "tier_f1_procedural_gt",
                        "modality": "multi_view",
                        "license_spdx": "Apache-2.0",
                        "simhash64": "0x0000000000001001",
                        "suites": ["fast"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractValidationError, match="NEG-M89-05"):
        FaceTexBenchManifestV2.load(bad_manifest)


# ---------------------------------------------------------------------------
# 3. NEG-M89-05: Read-Only --verify, --source-root, --drive-root & Offline Stage
# ---------------------------------------------------------------------------


def test_neg_m89_05_verify_cli_passes_complete_and_exits_20_on_missing_or_tampered_track_b(
    tmp_path: Path,
) -> None:
    fixture_manifest, data_root = _stage_complete_fixture_and_manifest(tmp_path)

    # 1. Complete staged Track A + Track B fixture -> Exit 0
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(_FETCH_SCRIPT),
            "--manifest",
            str(fixture_manifest),
            "--output-dir",
            str(data_root),
            "--verify",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"Expected Exit 0, got {proc_ok.returncode}: {proc_ok.stdout}"
    ok_json = json.loads(proc_ok.stdout)
    assert ok_json["status"] == "verified"
    assert ok_json["verification"]["ok"] is True
    assert ok_json["verification"]["checked_assets"] == 28
    assert ok_json["verification"]["issues"] == []

    # 2. Tamper 1 byte in Track B real capture (captures/RB01/light_left.png) -> Exit 20
    rb01_left = data_root / "captures" / "RB01" / "light_left.png"
    original_bytes = rb01_left.read_bytes()
    tampered = bytearray(original_bytes)
    tampered[-1] ^= 0xFF
    rb01_left.write_bytes(bytes(tampered))

    proc_tamper = subprocess.run(
        [
            sys.executable,
            str(_FETCH_SCRIPT),
            "--manifest",
            str(fixture_manifest),
            "--output-dir",
            str(data_root),
            "--verify",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tamper.returncode == int(ExitCode.RESOURCE_MISSING)
    tamper_json = json.loads(proc_tamper.stdout)
    assert tamper_json["status"] == "error"
    assert tamper_json["exit_code"] == 20
    assert any(
        i["asset_id"] == "RB01" and i["reason"] == "sha256_mismatch"
        for i in tamper_json["verification"]["issues"]
    )
    assert "agent_fix_hint" in tamper_json
    # Verify read-only: tampered bytes were NOT overwritten by --verify
    assert rb01_left.read_bytes() == bytes(tampered)

    # 3. Missing Track B real capture file -> Exit 20
    rb01_left.unlink()
    proc_missing = subprocess.run(
        [
            sys.executable,
            str(_FETCH_SCRIPT),
            "--manifest",
            str(fixture_manifest),
            "--output-dir",
            str(data_root),
            "--track",
            "track_b",
            "--verify",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == int(ExitCode.RESOURCE_MISSING)
    miss_json = json.loads(proc_missing.stdout)
    assert miss_json["status"] == "error"
    assert any(
        i["asset_id"] == "RB01" and i["reason"] == "missing_file"
        for i in miss_json["verification"]["issues"]
    )

    # 4. Programmatic verify_local_assets raises AssetNotFoundError (ExitCode 20)
    loaded = FaceTexBenchManifestV2.load(fixture_manifest)
    with pytest.raises(AssetNotFoundError) as exc_verify:
        loaded.verify_local_assets(data_root, track="track_b", require_track_b_captures=True)
    assert exc_verify.value.exit_code == ExitCode.RESOURCE_MISSING

    # Restore RB01 and verify Track A only still passes even when Track B is absent
    rb01_left.write_bytes(original_bytes)
    report_ok = loaded.verify_local_assets(data_root, track="all", raise_on_error=True)
    assert report_ok.ok is True


def test_source_root_stage_offline_and_drive_root_rclone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture_manifest, src_root = _stage_complete_fixture_and_manifest(tmp_path)

    # 1. --source-root copies Track B captures and passes --verify
    dst_root = tmp_path / "copied_from_source"
    proc_copy = subprocess.run(
        [
            sys.executable,
            str(_FETCH_SCRIPT),
            "--manifest",
            str(fixture_manifest),
            "--source-root",
            str(src_root),
            "--output-dir",
            str(dst_root),
            "--track",
            "track_b",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_copy.returncode == 0, proc_copy.stdout + proc_copy.stderr
    copy_json = json.loads(proc_copy.stdout)
    assert copy_json["mode"] == "source_root"
    assert len(copy_json["staged_ids"]) == 8

    proc_ver = subprocess.run(
        [
            sys.executable,
            str(_FETCH_SCRIPT),
            "--manifest",
            str(fixture_manifest),
            "--output-dir",
            str(dst_root),
            "--track",
            "track_b",
            "--verify",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ver.returncode == 0

    # 2. --stage-offline-bundles stages Track A fast suite & passes real manifest_v2.json --verify
    offline_root = tmp_path / "offline_track_a"
    proc_off = subprocess.run(
        [
            sys.executable,
            str(_FETCH_SCRIPT),
            "--manifest",
            str(_MANIFEST_V2_PATH),
            "--output-dir",
            str(offline_root),
            "--suite",
            "fast",
            "--stage-offline-bundles",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_off.returncode == 0, proc_off.stdout + proc_off.stderr
    off_json = json.loads(proc_off.stdout)
    assert off_json["staged_ids"] == ["FT01", "FT02", "FT03", "FT04"]

    proc_off_ver = subprocess.run(
        [
            sys.executable,
            str(_FETCH_SCRIPT),
            "--manifest",
            str(_MANIFEST_V2_PATH),
            "--output-dir",
            str(offline_root),
            "--track",
            "track_a",
            "--suite",
            "fast",
            "--verify",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_off_ver.returncode == 0, proc_off_ver.stdout + proc_off_ver.stderr
    off_ver_json = json.loads(proc_off_ver.stdout)
    assert off_ver_json["verification"]["verified_sha256s"] == 4

    # 3. --drive-root calls rclone copyto with expected remote URIs (mocked rclone)
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    fetch_mod: Any = importlib.import_module("fetch_face_tex_bench_assets")

    rclone_calls: list[list[str]] = []

    def _fake_which(name: str) -> str | None:
        return "/usr/bin/rclone" if name == "rclone" else None

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        rclone_calls.append(list(cmd))
        remote_uri = cmd[-2]
        dest_part = Path(cmd[-1])
        rel = remote_uri.split("face_tex_bench_v2/", 1)[1]
        dest_part.write_bytes((src_root / rel).read_bytes())
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(fetch_mod.shutil, "which", _fake_which)
    monkeypatch.setattr(fetch_mod.subprocess, "run", _fake_run)

    drive_dst = tmp_path / "from_drive"
    rc = fetch_mod.main(
        [
            "--manifest",
            str(fixture_manifest),
            "--drive-root",
            "gdrive:dervgen/data/benchmarks/face_tex_bench_v2",
            "--output-dir",
            str(drive_dst),
            "--track",
            "track_b",
            "--json",
        ]
    )
    assert rc == 0
    drive_payload = json.loads(capsys.readouterr().out)
    assert drive_payload["mode"] == "drive_root"
    assert len(drive_payload["staged_ids"]) == 8
    assert any(
        "gdrive:dervgen/data/benchmarks/face_tex_bench_v2/captures/RB01/light_left.png" in c
        for c in rclone_calls
    )

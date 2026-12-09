"""Unit & NEG-M89-04 regression tests for PR-M89-04.

Covers:
1. ReconBench-v1 60f orbit video rendering (``render_orbit_video`` &
   ``build_dataset_for_manifest``) and manifest/catalog ``orbit_video_relpath`` sync.
2. Strictly read-only ``fetch_recon_bench_assets.py --verify`` + ``--include-views``
   + ``--include-videos`` with ExitCode 20 on 1-byte tamper and zero catalog mutation.
3. Extended 4-domain suite manifests (``hair``, ``apparel``, ``footwear``, ``jewelry``)
   and ``scripts/fetch_domain_recon_assets.py`` staging + read-only ``--verify``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from synapse.bench.domain_recon_bench import load_domain_suite_specs
from synapse.bench.recon_bench import ReconBenchManifest
from synapse.bench.whitebox_rig import generate_recon_bench_procedural_mesh
from synapse.errors import BackendUnavailableError, ExitCode

from scripts import build_recon_bench_dataset as build_ds_mod
from scripts import fetch_domain_recon_assets as domain_fetch_mod
from scripts import fetch_recon_bench_assets as recon_fetch_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
RECON_DIR = REPO_ROOT / "benchmarks" / "recon_bench"
DOMAINS_DIR = RECON_DIR / "domains"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 1. ReconBench-v1 Manifest Sync & Orbit Video Rendering
# ---------------------------------------------------------------------------


def test_manifest_and_catalog_synced_with_canonical_orbit_video_relpaths() -> None:
    manifest_raw = json.loads((RECON_DIR / "manifest_v1.json").read_text(encoding="utf-8"))
    catalog_raw = json.loads((RECON_DIR / "gt_asset_catalog.json").read_text(encoding="utf-8"))
    assert manifest_raw == catalog_raw
    assert len(manifest_raw["assets"]) == 24
    for entry in manifest_raw["assets"]:
        aid = entry["asset_id"]
        assert entry["orbit_video_relpath"] == f"videos/{aid}_orbit_60f.mp4"


def test_render_orbit_video_produces_nonempty_mp4_and_handles_encoder_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh = generate_recon_bench_procedural_mesh("chamfer_cube", metric_height_m=1.0)
    out_mp4 = tmp_path / "videos" / "R01_orbit_60f.mp4"
    info = build_ds_mod.render_orbit_video(
        mesh,
        "R01",
        out_mp4,
        num_frames=12,
        width=64,
        height=64,
        fps=24.0,
        shading_mode="clay_matte",
    )
    video_path = Path(info["video_path"])
    assert video_path.is_file()
    assert video_path.stat().st_size > 0
    assert info["num_frames"] == 12
    assert len(info["orbit_video_sha256"]) == 64
    assert info["orbit_video_sha256"] == _sha256_bytes(video_path.read_bytes())

    # If OpenCV/ffmpeg are unavailable, require_mp4=True fails closed with ExitCode 30,
    # whereas require_mp4=False falls back deterministically to .npz frame sequence.
    monkeypatch.setattr(build_ds_mod, "_encode_frames_to_mp4_opencv", lambda *a, **kw: None)
    monkeypatch.setattr(build_ds_mod, "_encode_frames_to_mp4_ffmpeg", lambda *a, **kw: None)

    with pytest.raises(BackendUnavailableError) as exc_info:
        build_ds_mod.render_orbit_video(
            mesh,
            "R01",
            tmp_path / "videos" / "R01_strict.mp4",
            num_frames=4,
            width=32,
            height=32,
            require_mp4=True,
        )
    assert int(exc_info.value.exit_code) == int(ExitCode.BACKEND_UNAVAILABLE)

    npz_info = build_ds_mod.render_orbit_video(
        mesh,
        "R01",
        tmp_path / "videos" / "R01_fallback.mp4",
        num_frames=4,
        width=32,
        height=32,
        require_mp4=False,
    )
    assert npz_info["encoder"] == "npz_sequence"
    npz_path = Path(npz_info["video_path"])
    assert npz_path.suffix == ".npz" and npz_path.is_file() and npz_path.stat().st_size > 0
    assert npz_info["orbit_video_sha256"] == _sha256_bytes(npz_path.read_bytes())


def test_build_recon_bench_dataset_fast_emits_orbit_videos_and_sha256(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = build_ds_mod.main(
        [
            "--manifest",
            str(RECON_DIR / "manifest_v1.json"),
            "--output-dir",
            str(tmp_path),
            "--mode",
            "fast",
            "--resolution",
            "64",
            "--orbit-frames",
            "8",
            "--allow-software-fast",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["asset_count"] == 4
    assert payload["orbit_video_count"] == 4

    built = ReconBenchManifest.from_json(tmp_path / "manifest_v1.json")
    assert len(built.assets) == 4
    for asset in built.assets:
        assert asset.orbit_video_relpath.startswith(f"videos/{asset.asset_id}_orbit_60f.")
        assert len(asset.orbit_video_sha256) == 64
        vpath = tmp_path / asset.orbit_video_relpath
        assert vpath.is_file() and vpath.stat().st_size > 0
        assert _sha256_bytes(vpath.read_bytes()) == asset.orbit_video_sha256
    assert built.verify_local_assets(tmp_path, suite_mode="fast") == []


# ---------------------------------------------------------------------------
# 2. Read-Only fetch_recon_bench_assets.py --verify & --include-views/videos
# ---------------------------------------------------------------------------


def test_fetch_recon_bench_verify_is_read_only_and_catches_1byte_tamper_neg_m89_04(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    built_dir = tmp_path / "built"
    manifest = ReconBenchManifest.from_json(RECON_DIR / "manifest_v1.json")
    build_ds_mod.build_dataset_for_manifest(
        manifest,
        built_dir,
        suite_mode="fast",
        resolution=64,
        allow_software_fast=True,
        emit_orbit_video=True,
        orbit_frames=8,
    )

    manifest_file = built_dir / "manifest_v1.json"
    manifest_bytes_before = manifest_file.read_bytes()

    # 1. Valid staged directory passes --verify --include-views --include-videos with Exit 0
    rc_ok = recon_fetch_mod.main(
        [
            "--output-dir",
            str(built_dir),
            "--mode",
            "fast",
            "--include-views",
            "--include-videos",
            "--verify",
            "--json",
        ]
    )
    assert rc_ok == int(ExitCode.OK)
    ok_out = json.loads(capsys.readouterr().out)
    assert ok_out["passed"] is True
    assert ok_out["read_only"] is True
    assert ok_out["checked_assets"] == 4
    assert manifest_file.read_bytes() == manifest_bytes_before

    # 2. External --source-root staging copies meshes + views + videos and passes --verify
    restaged_dir = tmp_path / "restaged"
    rc_stage = recon_fetch_mod.main(
        [
            "--catalog",
            str(manifest_file),
            "--source-root",
            str(built_dir),
            "--output-dir",
            str(restaged_dir),
            "--include-views",
            "--include-videos",
            "--json",
        ]
    )
    assert rc_stage == int(ExitCode.OK)
    capsys.readouterr()
    rc_restaged_ok = recon_fetch_mod.main(
        [
            "--output-dir",
            str(restaged_dir),
            "--include-views",
            "--include-videos",
            "--verify",
            "--json",
        ]
    )
    assert rc_restaged_ok == int(ExitCode.OK)
    capsys.readouterr()

    # 3. NEG-M89-04: 1-byte tamper in GT mesh returns ExitCode 20 & NEVER mutates manifest
    built_manifest = ReconBenchManifest.from_json(manifest_file)
    first_asset = built_manifest.assets[0]
    gt_path = built_dir / first_asset.gt_mesh_relpath
    orig_gt_bytes = gt_path.read_bytes()
    tampered = bytearray(orig_gt_bytes)
    tampered[-1] ^= 0x01
    gt_path.write_bytes(bytes(tampered))

    rc_tamper = recon_fetch_mod.main(
        [
            "--output-dir",
            str(built_dir),
            "--verify",
            "--json",
        ]
    )
    assert rc_tamper == int(ExitCode.RESOURCE_MISSING)
    err_out = json.loads(capsys.readouterr().out)
    assert err_out["passed"] is False
    assert err_out["exit_code"] == 20
    assert "agent_fix_hint" in err_out
    assert any("gt_mesh_sha256 mismatch" in e for e in err_out["errors"])
    # Strictly read-only: manifest SHA-256 was NOT overwritten
    assert manifest_file.read_bytes() == manifest_bytes_before

    # 4. Restore GT mesh, tamper 1 byte of orbit video -> ExitCode 20 with --include-videos
    gt_path.write_bytes(orig_gt_bytes)
    vid_path = built_dir / first_asset.orbit_video_relpath
    vid_bytes = bytearray(vid_path.read_bytes())
    vid_bytes[-1] ^= 0x01
    vid_path.write_bytes(bytes(vid_bytes))

    rc_vid_tamper = recon_fetch_mod.main(
        [
            "--output-dir",
            str(built_dir),
            "--include-videos",
            "--verify",
            "--json",
        ]
    )
    assert rc_vid_tamper == int(ExitCode.RESOURCE_MISSING)
    vid_err = json.loads(capsys.readouterr().out)
    assert vid_err["passed"] is False
    assert any("orbit_video_sha256 mismatch" in e for e in vid_err["errors"])
    assert manifest_file.read_bytes() == manifest_bytes_before


# ---------------------------------------------------------------------------
# 3. Domain Recon 4-Domain Suite Manifests & Fetcher (--stage-procedural-pack & --verify)
# ---------------------------------------------------------------------------


def test_four_domain_suite_manifests_have_staging_metadata_and_remain_spec_compatible() -> None:
    suite_files = [
        DOMAINS_DIR / "hair_suite_v1.json",
        DOMAINS_DIR / "apparel_suite_v1.json",
        DOMAINS_DIR / "footwear_suite_v1.json",
        DOMAINS_DIR / "jewelry_suite_v1.json",
    ]
    total_assets = 0
    for sf in suite_files:
        raw = json.loads(sf.read_text(encoding="utf-8"))
        assert raw.get("drive_root", "").startswith(
            "gdrive:dervgen/data/benchmarks/domain_recon_v1/"
        )
        suite_id, specs = load_domain_suite_specs(sf)
        assert suite_id == raw["suite_id"]
        assert len(specs) == len(raw["assets"]) == 8
        for item in raw["assets"]:
            total_assets += 1
            assert item["drive_root"].startswith("gdrive:dervgen/data/benchmarks/domain_recon_v1/")
            assert item["gt_asset_relpath"].endswith(".obj")
            assert item["views_dir_relpath"]
            assert len(item["asset_sha256"]) == 64
            assert item["commercial_allowed"] is True
    assert total_assets == 32


def test_fetch_domain_recon_assets_stages_all_4_domains_verifies_and_fails_on_tamper(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    staged_dir = tmp_path / "domain_staged"
    rc_stage = domain_fetch_mod.main(
        [
            "--suite",
            "all",
            "--stage-procedural-pack",
            "--output-dir",
            str(staged_dir),
            "--json",
        ]
    )
    assert rc_stage == int(ExitCode.OK)
    stage_out = json.loads(capsys.readouterr().out)
    assert stage_out["status"] == "ok"
    assert stage_out["total_assets"] == 32
    assert len(stage_out["suites"]) == 4

    # Verify domain-specific procedural pack structures
    hair_strand_obj = (staged_dir / "hair_groom" / "gt" / "H01_short_bob_strands.obj").read_text(
        encoding="utf-8"
    )
    assert "g hair_strand_curves" in hair_strand_obj
    assert "\nl " in hair_strand_obj
    assert (staged_dir / "hair_groom" / "gt" / "H01_short_bob_strands.abc_meta.json").is_file()

    hair_cards_obj = (staged_dir / "hair_groom" / "gt" / "H03_wavy_layers_cards.obj").read_text(
        encoding="utf-8"
    )
    assert "g hair_cards" in hair_cards_obj and "\nf " in hair_cards_obj

    apparel_obj = (staged_dir / "apparel" / "gt" / "A03_biker_leather_jacket_zip.obj").read_text(
        encoding="utf-8"
    )
    assert "g primary_fabric_shell" in apparel_obj and "g zipper_hardware" in apparel_obj

    footwear_obj = (staged_dir / "footwear" / "gt" / "F01_crystal_stiletto_108mm.obj").read_text(
        encoding="utf-8"
    )
    assert (
        "g shoe_left" in footwear_obj
        and "g shoe_right" in footwear_obj
        and "g shoe_last" in footwear_obj
    )

    jewelry_obj = (staged_dir / "jewelry" / "gt" / "J02_diamond_solitaire_ring.obj").read_text(
        encoding="utf-8"
    )
    assert "g precious_metal_setting" in jewelry_obj and "g faceted_gemstones" in jewelry_obj

    # 1. Verify against staged manifests AND repo manifests (read-only) -> Exit 0
    staged_jewelry_manifest = staged_dir / "jewelry_suite_v1.json"
    jewelry_manifest_before = staged_jewelry_manifest.read_bytes()

    rc_verify = domain_fetch_mod.main(
        [
            "--suite",
            "all",
            "--output-dir",
            str(staged_dir),
            "--include-views",
            "--commercial-only",
            "--verify",
            "--json",
        ]
    )
    assert rc_verify == int(ExitCode.OK)
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["passed"] is True
    assert verify_out["read_only"] is True
    assert verify_out["checked_assets"] == 32

    rc_verify_repo = domain_fetch_mod.main(
        [
            "--suite",
            "all",
            "--suites-dir",
            str(DOMAINS_DIR),
            "--output-dir",
            str(staged_dir),
            "--verify",
            "--json",
        ]
    )
    assert rc_verify_repo == int(ExitCode.OK)
    capsys.readouterr()

    # 2. Tamper 1 byte of a jewelry asset -> ExitCode 20, manifest strictly unmodified
    ring_path = staged_dir / "jewelry" / "gt" / "J02_diamond_solitaire_ring.obj"
    ring_bytes = bytearray(ring_path.read_bytes())
    ring_bytes[-1] ^= 0x01
    ring_path.write_bytes(bytes(ring_bytes))

    rc_tamper = domain_fetch_mod.main(
        [
            "--suite",
            "jewelry",
            "--output-dir",
            str(staged_dir),
            "--verify",
            "--json",
        ]
    )
    assert rc_tamper == int(ExitCode.RESOURCE_MISSING)
    tamper_out = json.loads(capsys.readouterr().out)
    assert tamper_out["passed"] is False
    assert tamper_out["exit_code"] == 20
    assert "agent_fix_hint" in tamper_out
    assert any("asset_sha256 mismatch" in e for e in tamper_out["errors"])
    assert staged_jewelry_manifest.read_bytes() == jewelry_manifest_before

    # 3. Missing hair asset -> ExitCode 20
    (staged_dir / "hair_groom" / "gt" / "H01_short_bob_strands.obj").unlink()
    rc_missing = domain_fetch_mod.main(
        [
            "--suite",
            "hair",
            "--output-dir",
            str(staged_dir),
            "--verify",
            "--json",
        ]
    )
    assert rc_missing == int(ExitCode.RESOURCE_MISSING)
    missing_out = json.loads(capsys.readouterr().out)
    assert missing_out["passed"] is False
    assert any("missing or empty GT asset" in e for e in missing_out["errors"])

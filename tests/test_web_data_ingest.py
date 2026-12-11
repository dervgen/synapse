"""Tests for SYN-RFC-0076 / PR-EV06A: NB3 Web ingest, pure-stdlib PNG, checkerboard, and ToS guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.web_data_ingest import (
    check_alpha_halo_bleed,
    check_tileable_seam_continuity,
    decode_png_strict,
    detect_fake_alpha_checkerboard,
    encode_png_stdlib,
    ingest_web_eval_staging,
)
from synapse.errors import ContractValidationError, ExitCode, RewardHackingError
from synapse.models.decontam import (
    DecontamLock,
    DecontamLockEntry,
    compute_image_simhash64,
    save_decontam_lock,
)
from synapse.models.spdx import (
    assert_anti_distillation_policy,
    assert_commercial_training_license,
)

from scripts.ingest_web_eval_assets import main as ingest_cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_studio_portrait(h: int = 64, w: int = 64, *, bg_grey: int = 128) -> np.ndarray:
    """Create a realistic solid-backdrop studio portrait RGB array (#808080 or #181818)."""
    img = np.full((h, w, 3), bg_grey, dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2) <= (min(h, w) * 0.28) ** 2
    img[mask, 0] = 195
    img[mask, 1] = 148
    img[mask, 2] = 120
    return img


def _make_checkerboard_rgba(h: int = 96, w: int = 96, *, block: int = 8) -> np.ndarray:
    """Create a fake transparency PNG with baked grey/white checkerboard pixels."""
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = ((xx // block) + (yy // block)) % 2
    grey = np.where(pattern == 0, 204, 250).astype(np.uint8)
    rgba = np.stack([grey, grey, grey, np.full((h, w), 255, dtype=np.uint8)], axis=-1)
    # Put a centered garment patch
    rgba[28:68, 28:68, :3] = [180, 40, 60]
    return rgba


def _make_native_rgba(h: int = 96, w: int = 96) -> np.ndarray:
    """Create a genuine native RGBA PNG with transparent background (alpha=0)."""
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[24:72, 24:72, :3] = [210, 175, 95]
    rgba[24:72, 24:72, 3] = 255
    return rgba


def test_gitignore_blocks_staging_and_outputs() -> None:
    """RV-469-06: .gitignore explicitly excludes data/benchmarks_staging/ and outputs/."""
    lines = [
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert "data/benchmarks_staging/" in lines
    assert "outputs/" in lines


def test_pure_stdlib_png_decode_and_fake_jpeg_rejection(tmp_path: Path) -> None:
    """RV-469-10: Pure-stdlib PNG decoder handles RGB/RGBA cleanly and rejects renamed JPEG (Exit 10)."""
    rgb = _make_studio_portrait(64, 64, bg_grey=128)
    png_path = tmp_path / "studio.png"
    png_path.write_bytes(encode_png_stdlib(rgb))

    decoded = decode_png_strict(png_path, force_stdlib=True)
    assert decoded.width == 64
    assert decoded.height == 64
    assert decoded.color_type == 2
    assert np.array_equal(decoded.pixels, rgb)

    # Resolution tier enforcement: 64x64 rejected under 2k (min 1536)
    with pytest.raises(ContractValidationError) as exc_res:
        decode_png_strict(png_path, resolution_tier="2k", enforce_min_resolution=True)
    assert exc_res.value.exit_code == ExitCode.CONTRACT_ERROR

    # Renamed JPEG rejected by magic check
    fake_jpg = tmp_path / "fake.png"
    fake_jpg.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 64)
    with pytest.raises(ContractValidationError) as exc_jpg:
        decode_png_strict(fake_jpg, force_stdlib=True)
    assert exc_jpg.value.exit_code == ExitCode.CONTRACT_ERROR


def test_checkerboard_zero_fp_on_solid_backdrops_and_catches_fake_alpha() -> None:
    """RV-469-10: Solid #808080/#181818 backdrops pass (0% FP); fake checkerboard & opaque RGBA fail (10)."""
    # Solid neutral #808080 and dark #181818 studio backdrops (has_alpha=False) -> 0% FP
    for grey in (128, 24):
        res = detect_fake_alpha_checkerboard(
            _make_studio_portrait(64, 64, bg_grey=grey),
            require_alpha=False,
        )
        assert res.passed is True

    # Native RGBA with transparent background -> passes
    res_ok = detect_fake_alpha_checkerboard(_make_native_rgba(), require_alpha=True)
    assert res_ok.passed is True
    assert res_ok.transparent_ratio >= 0.50

    # Fake baked checkerboard -> ExitCode 10
    with pytest.raises(ContractValidationError) as exc_cb:
        detect_fake_alpha_checkerboard(_make_checkerboard_rgba(), require_alpha=True)
    assert exc_cb.value.exit_code == ExitCode.CONTRACT_ERROR

    # Opaque RGBA (alpha == 255 everywhere) -> ExitCode 10
    opaque = np.full((64, 64, 4), 255, dtype=np.uint8)
    with pytest.raises(ContractValidationError) as exc_op:
        detect_fake_alpha_checkerboard(opaque, require_alpha=True)
    assert exc_op.value.exit_code == ExitCode.CONTRACT_ERROR


def test_web_ingest_blocks_track_b_spoof_training_true_and_simhash_collision(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NEG-WEB01/04/05: CLI rejects Track-B spoof (10), training_allowed=True (10), and 2D SimHash collision (60)."""
    lock_file = tmp_path / "decontam.lock.json"
    portrait = _make_studio_portrait(64, 64, bg_grey=128)
    save_decontam_lock(
        DecontamLock(hamming_threshold=6, locked_benchmarks=["recon-bench-v1"], entries=[]),
        lock_file,
    )

    # 1. Valid staging batch succeeds (Exit 0) and writes 2D lock entry
    ok_dir = tmp_path / "staging_ok" / "WEB_FT01"
    ok_dir.mkdir(parents=True)
    (ok_dir / "even_diffuse.png").write_bytes(encode_png_stdlib(portrait))
    (ok_dir / "sample_meta.json").write_text(
        json.dumps(
            {
                "schema_version": "web_synth_sample.v1",
                "sample_id": "WEB_FT01",
                "target_benchmark": "gen_tex_bench",
                "category": "face_cross_light",
                "source_provenance": "ai_generated_web",
                "generator_model": "nano_banana_3_web",
                "generator_ui": "google_ai_studio_web",
                "is_synthetic_web": True,
                "eval_allowed": True,
                "training_allowed": False,
                "resolution_tier": "2k",
                "has_alpha": False,
                "paired_files": {"even_diffuse": "even_diffuse.png"},
            }
        ),
        encoding="utf-8",
    )
    out_manifest = tmp_path / "web_manifest.json"
    rc_ok = ingest_cli_main(
        [
            "--staging-dir",
            str(tmp_path / "staging_ok"),
            "--lock-path",
            str(lock_file),
            "--out-manifest",
            str(out_manifest),
            "--write-lock",
            "--no-min-resolution",
            "--json",
        ]
    )
    assert rc_ok == int(ExitCode.OK)
    out_json: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert out_json["sample_count"] == 1
    assert out_json["training_allowed"] is False

    # 2. Re-ingesting identical/near-identical image against updated lock -> ExitCode 60 (NEG-WEB04)
    with pytest.raises(RewardHackingError) as exc_col:
        ingest_web_eval_staging(
            tmp_path / "staging_ok",
            lock_path=lock_file,
            enforce_min_resolution=False,
        )
    assert exc_col.value.exit_code == ExitCode.REWARD_HACKING

    # Also test perceptual near-duplicate (different SHA-256, same 2D SimHash64 -> dist < 6 -> ExitCode 60)
    near_dir = tmp_path / "staging_near" / "WEB_FT02"
    near_dir.mkdir(parents=True)
    tinted = np.clip(portrait.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    (near_dir / "even_diffuse.png").write_bytes(encode_png_stdlib(tinted))
    (near_dir / "sample_meta.json").write_text(
        (ok_dir / "sample_meta.json").read_text(encoding="utf-8").replace("WEB_FT01", "WEB_FT02"),
        encoding="utf-8",
    )
    rc_col = ingest_cli_main(
        [
            "--staging-dir",
            str(tmp_path / "staging_near"),
            "--lock-path",
            str(lock_file),
            "--no-min-resolution",
            "--json",
        ]
    )
    assert rc_col == int(ExitCode.REWARD_HACKING)
    col_err = json.loads(capsys.readouterr().out)
    assert col_err["exit_code"] == int(ExitCode.REWARD_HACKING)
    assert "agent_fix_hint" in col_err

    # 3. Track-B real capture spoofing -> ExitCode 10 (NEG-WEB01)
    spoof_dir = tmp_path / "staging_spoof" / "WEB_SPOOF"
    spoof_dir.mkdir(parents=True)
    (spoof_dir / "even_diffuse.png").write_bytes(encode_png_stdlib(portrait))
    (spoof_dir / "sample_meta.json").write_text(
        (ok_dir / "sample_meta.json")
        .read_text(encoding="utf-8")
        .replace("gen_tex_bench", "track_b_real_capture"),
        encoding="utf-8",
    )
    rc_spoof = ingest_cli_main(
        [
            "--staging-dir",
            str(tmp_path / "staging_spoof"),
            "--lock-path",
            str(lock_file),
            "--no-min-resolution",
            "--json",
        ]
    )
    assert rc_spoof == int(ExitCode.CONTRACT_ERROR)
    capsys.readouterr()

    # 4. training_allowed=True in sidecar -> ExitCode 10
    train_dir = tmp_path / "staging_train" / "WEB_TRAIN"
    train_dir.mkdir(parents=True)
    (train_dir / "even_diffuse.png").write_bytes(encode_png_stdlib(portrait))
    (train_dir / "sample_meta.json").write_text(
        (ok_dir / "sample_meta.json")
        .read_text(encoding="utf-8")
        .replace('"training_allowed": false', '"training_allowed": true'),
        encoding="utf-8",
    )
    rc_train = ingest_cli_main(
        [
            "--staging-dir",
            str(tmp_path / "staging_train"),
            "--lock-path",
            str(lock_file),
            "--no-min-resolution",
            "--json",
        ]
    )
    assert rc_train == int(ExitCode.CONTRACT_ERROR)
    capsys.readouterr()

    # Sanity check that 3D geometry lock entry with same hex never falsely collides with 2D web ingest
    sim_hex = compute_image_simhash64(portrait)
    lock_3d_only = tmp_path / "lock_3d.json"
    save_decontam_lock(
        DecontamLock(
            hamming_threshold=6,
            locked_benchmarks=["recon-bench-v1"],
            entries=[
                DecontamLockEntry(
                    benchmark="recon-bench-v1",
                    task_id="R01",
                    sha256="e" * 64,
                    geometry_simhash64=sim_hex,
                    hash_space="geometry_3d",
                )
            ],
        ),
        lock_3d_only,
    )
    ok_3d_res = ingest_web_eval_staging(
        tmp_path / "staging_ok",
        lock_path=lock_3d_only,
        enforce_min_resolution=False,
    )
    assert ok_3d_res["status"] == "ok"


def test_license_guard_unconditionally_blocks_web_ai_training_distillation() -> None:
    """RV-469-06 / NEG-EV03: _license_guard unconditionally blocks nano_banana_3_web & ai_generated_web."""
    for src in (
        "nano_banana_3_web",
        "ai_generated_web",
        "google_ai_studio_web",
        "gemini_web",
    ):
        for commercial_only in (True, False):
            with pytest.raises(ContractValidationError) as exc_info:
                assert_commercial_training_license(
                    license_spdx="Apache-2.0",
                    source_model_id=src,
                    commercial_only=commercial_only,
                    context="lora_trainer",
                )
            assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

        with pytest.raises(ContractValidationError) as exc_anti:
            assert_anti_distillation_policy(
                license_spdx="CC0-1.0",
                source_model_id=src,
                target_model_family="hy_motion_derivative",
                context="dpo_builder",
            )
        assert exc_anti.value.exit_code == ExitCode.CONTRACT_ERROR


def test_web_data_ingest_and_png_stdlib_within_line_budget() -> None:
    """F-06: both web_data_ingest.py and consolidated synapse/io/png.py remain strictly <= 600 LOC."""
    repo_root = Path(__file__).resolve().parent.parent
    for rel in (
        "python/synapse/bench/web_data_ingest.py",
        "python/synapse/bench/_web_ingest_guards.py",
        "python/synapse/io/png.py",
    ):
        lines = len((repo_root / rel).read_text(encoding="utf-8").splitlines())
        assert lines <= 600, f"{rel} exceeded 600 LOC ({lines})"


def test_png_ancillary_text_provenance_chunks_roundtrip(tmp_path: Path) -> None:
    """NB3-OPT-07: pure-stdlib PNG decoder parses tEXt chunks and flags provenance hints."""
    rgb = _make_studio_portrait(32, 32, bg_grey=128)
    png_path = tmp_path / "with_meta.png"
    png_path.write_bytes(
        encode_png_stdlib(
            rgb,
            text_chunks={
                "Software": "Google Gemini Nano Banana 3",
                "DigitalSourceType": "trainedAlgorithmicMedia",
            },
        )
    )
    decoded = decode_png_strict(png_path, force_stdlib=True)
    assert "tEXt" in decoded.ancillary_chunks
    assert decoded.text_chunks["Software"] == "Google Gemini Nano Banana 3"
    assert decoded.has_c2pa_or_provenance_hint is True
    assert decoded.has_exif is False


def test_alpha_halo_bleed_strict_clean_vs_degraded_control_probe(tmp_path: Path) -> None:
    """NB3-FIX-03 / RQ-03: Alpha Halo fails clean GT (Exit 10) but passes expected_clean=False."""
    # 1. Clean native RGBA with matching semi-transparent edge RGB -> passes
    clean_rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    clean_rgba[16:48, 16:48, :3] = [180, 45, 55]
    clean_rgba[16:48, 16:48, 3] = 255
    clean_rgba[14:16, 16:48, :3] = [180, 45, 55]
    clean_rgba[14:16, 16:48, 3] = 128
    clean_res = check_alpha_halo_bleed(clean_rgba, fail_on_violation=True)
    assert clean_res.passed is True
    assert clean_res.halo_bleed_ratio == 0.0

    # 2. White/grey halo edge bleed on dark crimson foreground -> fails when expected_clean=True
    halo_rgba = clean_rgba.copy()
    halo_rgba[14:16, 16:48, :3] = [245, 245, 245]  # white halo fringe
    halo_rgba[48:50, 16:48, :3] = [128, 128, 128]  # #808080 mannequin bleed
    halo_rgba[48:50, 16:48, 3] = 120
    with pytest.raises(ContractValidationError) as exc_halo:
        check_alpha_halo_bleed(halo_rgba, fail_on_violation=True)
    assert exc_halo.value.exit_code == ExitCode.CONTRACT_ERROR

    # 3. Same halo image ingested as intentional degraded probe (expected_clean=False) -> passes with report
    probe_dir = tmp_path / "staging_halo" / "WEB_HALO_PROBE"
    probe_dir.mkdir(parents=True)
    (probe_dir / "cutout.png").write_bytes(encode_png_stdlib(halo_rgba))
    (probe_dir / "sample_meta.json").write_text(
        json.dumps(
            {
                "schema_version": "web_synth_sample.v1",
                "sample_id": "WEB_HALO_PROBE",
                "target_benchmark": "couture_bench",
                "category": "couture_alpha_halo_probe",
                "has_alpha": True,
                "expected_clean": False,
                "paired_files": {"front": "cutout.png"},
            }
        ),
        encoding="utf-8",
    )
    ing = ingest_web_eval_staging(tmp_path / "staging_halo", enforce_min_resolution=False)
    assert ing["status"] == "ok"
    halo_diag = ing["manifest"]["samples"][0]["files"]["front"]["alpha_halo"]
    assert halo_diag["passed"] is False
    assert halo_diag["halo_bleed_ratio"] > 0.5


def test_tileable_seam_continuity_strict_vs_degraded_and_staging_hook(tmp_path: Path) -> None:
    """NB3-OPT-04 / RQ-03: periodic seamless PBR passes; hard border seam fails clean GT (Exit 10)."""
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # Smooth periodic tileable pattern (identical top/bottom & left/right borders)
    wave = 0.5 + 0.15 * np.cos(2.0 * np.pi * xx / w) * np.cos(2.0 * np.pi * yy / h)
    seamless = np.clip(np.stack([wave, wave * 0.85, wave * 0.7], axis=-1) * 255.0, 0, 255).astype(
        np.uint8
    )
    ok_res = check_tileable_seam_continuity(seamless, fail_on_violation=True)
    assert ok_res.passed is True
    assert ok_res.max_seam_delta_e00 < 1.0

    # Non-seamless gradient ramp across X (strong left-vs-right step)
    ramp = np.linspace(40, 220, w, dtype=np.float64)[None, :, None]
    seamed = np.broadcast_to(ramp, (h, w, 3)).astype(np.uint8).copy()
    with pytest.raises(ContractValidationError) as exc_seam:
        check_tileable_seam_continuity(seamed, fail_on_violation=True)
    assert exc_seam.value.exit_code == ExitCode.CONTRACT_ERROR

    # Ingesting clean seamless texture under tileable_pbr_4k category populates tileable_seam report
    t_dir = tmp_path / "staging_tile" / "WEB_MAT01"
    t_dir.mkdir(parents=True)
    (t_dir / "albedo.png").write_bytes(encode_png_stdlib(seamless))
    (t_dir / "sample_meta.json").write_text(
        json.dumps(
            {
                "schema_version": "web_synth_sample.v1",
                "sample_id": "WEB_MAT01",
                "target_benchmark": "couture_bench",
                "category": "tileable_pbr_4k",
                "has_alpha": False,
                "expected_clean": True,
                "paired_files": {"albedo": "albedo.png"},
            }
        ),
        encoding="utf-8",
    )
    res = ingest_web_eval_staging(tmp_path / "staging_tile", enforce_min_resolution=False)
    assert res["status"] == "ok"
    assert res["manifest"]["samples"][0]["files"]["albedo"]["tileable_seam"]["passed"] is True


def test_grayscale_mask_png_roundtrip_and_default_reject(tmp_path: Path) -> None:
    """P0 fix: 2D grayscale mask PNG (color_type=0) round-trips with allow_grayscale=True."""
    from synapse.recon.blueprint.nb3_helpers import build_toroidal_roll_seam_mask

    tex = np.full((32, 32, 3), 120, dtype=np.uint8)
    _, mask_2d = build_toroidal_roll_seam_mask(tex, seam_band_px=6)
    mask_path = tmp_path / "seam_mask.png"
    mask_path.write_bytes(encode_png_stdlib(mask_2d))

    # Default strict RGB/RGBA mode still rejects grayscale PNG
    with pytest.raises(ContractValidationError) as exc_def:
        decode_png_strict(mask_path, enforce_min_resolution=False)
    assert exc_def.value.exit_code == ExitCode.CONTRACT_ERROR

    # allow_grayscale=True succeeds identically on both stdlib and PIL paths
    dec_std = decode_png_strict(
        mask_path, enforce_min_resolution=False, force_stdlib=True, allow_grayscale=True
    )
    dec_pil = decode_png_strict(
        mask_path, enforce_min_resolution=False, force_stdlib=False, allow_grayscale=True
    )
    assert dec_std.color_type == 0
    assert dec_std.pixels.shape == (32, 32, 1)
    assert np.array_equal(dec_std.pixels[..., 0], mask_2d)
    assert np.array_equal(dec_pil.pixels, dec_std.pixels)


def test_png_ancillary_ztxt_itxt_and_exif_chunk_parsing(tmp_path: Path) -> None:
    """P2 fix: decode_png_strict parses zTXt, compressed/uncompressed iTXt, and eXIf chunks safely."""
    import struct
    import zlib

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        raw = ctype + payload
        return (
            struct.pack(">I", len(payload)) + raw + struct.pack(">I", zlib.crc32(raw) & 0xFFFFFFFF)
        )

    base_png = encode_png_stdlib(_make_studio_portrait(16, 16, bg_grey=128))
    # Inject eXIf, zTXt, and compressed iTXt right before IEND (last 12 bytes)
    exif_chunk = _chunk(b"eXIf", b"II*\x00\x08\x00\x00\x00")
    ztxt_chunk = _chunk(b"zTXt", b"Comment\x00\x00" + zlib.compress(b"Nano Banana 3 export"))
    itxt_chunk = _chunk(
        b"iTXt",
        b"XML:com.adobe.xmp\x00\x01\x00en\x00\x00"
        + zlib.compress(b"<xmp>c2pa:trainedAlgorithmicMedia</xmp>"),
    )
    patched = base_png[:-12] + exif_chunk + ztxt_chunk + itxt_chunk + base_png[-12:]
    p = tmp_path / "ancillary.png"
    p.write_bytes(patched)

    dec = decode_png_strict(p, enforce_min_resolution=False, force_stdlib=True)
    assert dec.has_exif is True
    assert dec.has_c2pa_or_provenance_hint is True
    assert "eXIf" in dec.ancillary_chunks
    assert "zTXt" in dec.ancillary_chunks
    assert "iTXt" in dec.ancillary_chunks
    assert dec.text_chunks["Comment"] == "Nano Banana 3 export"
    assert "trainedAlgorithmicMedia" in dec.text_chunks["XML:com.adobe.xmp"]


def test_alpha_halo_zero_fp_on_multicolor_black_and_white_garment() -> None:
    """P1-2 fix: local 5x5 opaque foreground prevents FP on white collar of dark couture dress."""
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    # Dark black gown body (bottom 2/3)
    rgba[24:56, 16:48, :3] = [20, 20, 25]
    rgba[24:56, 16:48, 3] = 255
    # Bright white silk collar (top 1/3)
    rgba[12:24, 20:44, :3] = [248, 248, 248]
    rgba[12:24, 20:44, 3] = 255
    # Clean semi-transparent anti-aliased edge around white collar (bright white RGB)
    rgba[10:12, 20:44, :3] = [246, 246, 246]
    rgba[10:12, 20:44, 3] = 128
    # Clean semi-transparent edge around black hem (dark RGB matching local black dress)
    rgba[56:58, 16:48, :3] = [22, 22, 28]
    rgba[56:58, 16:48, 3] = 128

    clean_res = check_alpha_halo_bleed(rgba, fail_on_violation=True)
    assert clean_res.passed is True
    assert clean_res.halo_bleed_ratio == 0.0

    # Inject genuine white halo bleed around the dark hem -> must fail closed (Exit 10)
    bad_rgba = rgba.copy()
    bad_rgba[56:58, 16:48, :3] = [248, 248, 248]
    with pytest.raises(ContractValidationError) as exc_halo:
        check_alpha_halo_bleed(bad_rgba, fail_on_violation=True)
    assert exc_halo.value.exit_code == ExitCode.CONTRACT_ERROR


def test_web_ingest_mask_relpath_wiring_dimension_check_and_drift(tmp_path: Path) -> None:
    """P1-1 fix: mask_relpath enforces containment, grayscale decode, dim match, and unmasked ΔE00."""
    # 1. Valid paired clean_ref + defect_sample + 2D grayscale mask_relpath
    ok_dir = tmp_path / "staging_mask_ok" / "WEB_JEV01"
    ok_dir.mkdir(parents=True)
    clean = _make_studio_portrait(48, 48, bg_grey=128)
    defect = np.clip(clean.astype(np.int16) + np.array([18, 0, 0]), 0, 255).astype(np.uint8)
    defect[16:32, 16:32] = [140, 100, 80]
    mask_2d = np.zeros((48, 48), dtype=np.uint8)
    mask_2d[16:32, 16:32] = 255
    (ok_dir / "clean_ref.png").write_bytes(encode_png_stdlib(clean))
    (ok_dir / "defect_sample.png").write_bytes(encode_png_stdlib(defect))
    (ok_dir / "mask.png").write_bytes(encode_png_stdlib(mask_2d))
    (ok_dir / "sample_meta.json").write_text(
        json.dumps(
            {
                "schema_version": "web_synth_sample.v1",
                "sample_id": "WEB_JEV01",
                "target_benchmark": "jev_eval_bench",
                "category": "jev_hard_negatives",
                "expected_clean": False,
                "mask_relpath": "mask.png",
                "paired_files": {
                    "clean_ref": "clean_ref.png",
                    "defect_sample": "defect_sample.png",
                },
            }
        ),
        encoding="utf-8",
    )
    res = ingest_web_eval_staging(tmp_path / "staging_mask_ok", enforce_min_resolution=False)
    assert res["status"] == "ok"
    mask_audit = res["manifest"]["samples"][0]["mask_audit"]
    assert mask_audit["color_type"] == 0
    assert mask_audit["width"] == 48 and mask_audit["height"] == 48
    assert mask_audit["edit_pixel_ratio"] == pytest.approx((16 * 16) / (48 * 48), abs=1e-4)
    assert mask_audit["unmasked_drift_delta_e00"] > 2.0

    # 2. Mismatched mask dimensions (32x32 vs 48x48) -> ExitCode 10
    bad_dim_dir = tmp_path / "staging_mask_dim" / "WEB_JEV02"
    bad_dim_dir.mkdir(parents=True)
    (bad_dim_dir / "clean_ref.png").write_bytes(encode_png_stdlib(clean))
    (bad_dim_dir / "mask_small.png").write_bytes(
        encode_png_stdlib(np.zeros((32, 32), dtype=np.uint8))
    )
    (bad_dim_dir / "sample_meta.json").write_text(
        json.dumps(
            {
                "schema_version": "web_synth_sample.v1",
                "sample_id": "WEB_JEV02",
                "target_benchmark": "jev_eval_bench",
                "category": "jev_hard_negatives",
                "mask_relpath": "mask_small.png",
                "paired_files": {"clean_ref": "clean_ref.png"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractValidationError) as exc_dim:
        ingest_web_eval_staging(tmp_path / "staging_mask_dim", enforce_min_resolution=False)
    assert exc_dim.value.exit_code == ExitCode.CONTRACT_ERROR

    # 3. Path traversal in mask_relpath -> ExitCode 10
    bad_path_dir = tmp_path / "staging_mask_esc" / "WEB_JEV03"
    bad_path_dir.mkdir(parents=True)
    (bad_path_dir / "clean_ref.png").write_bytes(encode_png_stdlib(clean))
    (bad_path_dir / "sample_meta.json").write_text(
        json.dumps(
            {
                "schema_version": "web_synth_sample.v1",
                "sample_id": "WEB_JEV03",
                "target_benchmark": "jev_eval_bench",
                "category": "jev_hard_negatives",
                "mask_relpath": "../escape.png",
                "paired_files": {"clean_ref": "clean_ref.png"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractValidationError) as exc_esc:
        ingest_web_eval_staging(tmp_path / "staging_mask_esc", enforce_min_resolution=False)
    assert exc_esc.value.exit_code == ExitCode.CONTRACT_ERROR
